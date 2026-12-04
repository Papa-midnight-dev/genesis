// Clean-sheet NVIDIA Blackwell (sm_120a) CUDA kernels for Inkling 2 Mini Lazy Vision Encoder
// (`inkling2_vision`: 23-layer ViT, hidden=1024, 16 heads x 64 dim, patch=20x20 HWC, merge=2x2,
//  projector 4096 -> 4096 -> 2304). Zero register spills!

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

// 1. Standard LayerNorm: y = ((x - mean) / sqrt(var + eps)) * weight + bias
// Grid: (N, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void vision_layernorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,      // [N, D]
    const __nv_bfloat16* __restrict__ weight, // [D]
    const __nv_bfloat16* __restrict__ bias,   // [D]
    __nv_bfloat16* __restrict__ out,          // [N, D]
    int N,
    int D,
    float eps
) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int lane = tid & 31;
    const int warp = tid >> 5;                     // 0..7
    if (row >= N) return;

    const __nv_bfloat16* xr = x + static_cast<int64_t>(row) * D;
    __nv_bfloat16* yr = out + static_cast<int64_t>(row) * D;

    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int c = tid; c < D; c += 256) {
        const float v = __bfloat162float(xr[c]);
        sum += v;
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum = warp_reduce_sum(sum);
    sum_sq = warp_reduce_sum(sum_sq);

    __shared__ float s_sum[8];
    __shared__ float s_sq[8];
    if (lane == 0) {
        s_sum[warp] = sum;
        s_sq[warp] = sum_sq;
    }
    __syncthreads();

    __shared__ float s_mean;
    __shared__ float s_inv_std;
    if (warp == 0) {
        float bs = (lane < 8) ? s_sum[lane] : 0.0f;
        float bq = (lane < 8) ? s_sq[lane] : 0.0f;
        bs = warp_reduce_sum(bs);
        bq = warp_reduce_sum(bq);
        if (lane == 0) {
            const float inv_d = 1.0f / static_cast<float>(D);
            const float mean = bs * inv_d;
            const float var = fmaxf(0.0f, bq * inv_d - mean * mean);
            s_mean = mean;
            s_inv_std = rsqrtf(var + eps);
        }
    }
    __syncthreads();

    const float mean = s_mean;
    const float inv_std = s_inv_std;
    for (int c = tid; c < D; c += 256) {
        const float v = (__bfloat162float(xr[c]) - mean) * inv_std;
        const float w = __bfloat162float(weight[c]);
        const float b = __bfloat162float(bias[c]);
        yr[c] = __float2bfloat16_rn(fmaf(v, w, b));
    }
}

// 2. Add 1D bias [N_out] to [M, N_out] BF16 matrix in-place.
// Grid: (ceil(M*N_out/256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void vision_add_bias_bf16_kernel(
    __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ bias,
    int M,
    int N_out
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(M) * N_out;
    if (idx >= total) return;
    const int col = static_cast<int>(idx % N_out);
    y[idx] = __float2bfloat16_rn(__bfloat162float(y[idx]) + __bfloat162float(bias[col]));
}

// 3. Exact GELU activation in-place on BF16 tensor.
// Grid: (ceil(total/256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void vision_gelu_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    int total
) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= total) return;
    const float v = __bfloat162float(x[idx]);
    const float g = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    x[idx] = __float2bfloat16_rn(g);
}

// 4. LayerScale residual update in-place: x[r, d] += gamma[d] * y[r, d].
// Grid: (ceil(M*D/256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void vision_layerscale_resid_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ gamma,
    int M,
    int D
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(M) * D;
    if (idx >= total) return;
    const int d = static_cast<int>(idx % D);
    const float xv = __bfloat162float(x[idx]);
    const float yv = __bfloat162float(y[idx]);
    const float gv = __bfloat162float(gamma[d]);
    x[idx] = __float2bfloat16_rn(fmaf(gv, yv, xv));
}

// 5. Prepend CLS token + add 2D bilinear-interpolated position_embedding [grid, grid, D] to patch embeddings.
// Grid: (1 + gh*gw, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void vision_prepend_cls_pos_bf16_kernel(
    const __nv_bfloat16* __restrict__ patch_proj, // [gh*gw, D]
    const __nv_bfloat16* __restrict__ cls_emb,    // [D]
    const __nv_bfloat16* __restrict__ cls_pos,    // [D]
    const __nv_bfloat16* __restrict__ pos_emb,    // [base_grid*base_grid, D]
    __nv_bfloat16* __restrict__ out,              // [1 + gh*gw, D]
    int gh,
    int gw,
    int base_grid,
    int D
) {
    const int seq_i = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int total_seq = 1 + gh * gw;
    if (seq_i >= total_seq) return;

    __nv_bfloat16* dst = out + static_cast<int64_t>(seq_i) * D;
    if (seq_i == 0) {
        for (int d = tid; d < D; d += 256) {
            dst[d] = __float2bfloat16_rn(__bfloat162float(cls_emb[d]) + __bfloat162float(cls_pos[d]));
        }
        return;
    }

    const int p_idx = seq_i - 1;
    const int r = p_idx / gw;
    const int c = p_idx - r * gw;
    const __nv_bfloat16* src = patch_proj + static_cast<int64_t>(p_idx) * D;

    if (gh == base_grid && gw == base_grid) {
        const __nv_bfloat16* pe = pos_emb + static_cast<int64_t>(p_idx) * D;
        for (int d = tid; d < D; d += 256) {
            dst[d] = __float2bfloat16_rn(__bfloat162float(src[d]) + __bfloat162float(pe[d]));
        }
        return;
    }

    // Standard PyTorch align_corners=False bilinear interpolation from [base_grid, base_grid] -> [gh, gw]
    float fy = (static_cast<float>(r) + 0.5f) * (static_cast<float>(base_grid) / static_cast<float>(gh)) - 0.5f;
    float fx = (static_cast<float>(c) + 0.5f) * (static_cast<float>(base_grid) / static_cast<float>(gw)) - 0.5f;
    fy = fminf(fmaxf(fy, 0.0f), static_cast<float>(base_grid - 1));
    fx = fminf(fmaxf(fx, 0.0f), static_cast<float>(base_grid - 1));
    const int y0 = static_cast<int>(floorf(fy));
    const int x0 = static_cast<int>(floorf(fx));
    const int y1 = min(y0 + 1, base_grid - 1);
    const int x1 = min(x0 + 1, base_grid - 1);
    const float wy = fy - static_cast<float>(y0);
    const float wx = fx - static_cast<float>(x0);
    const float w00 = (1.0f - wy) * (1.0f - wx);
    const float w01 = (1.0f - wy) * wx;
    const float w10 = wy * (1.0f - wx);
    const float w11 = wy * wx;

    const __nv_bfloat16* p00 = pos_emb + static_cast<int64_t>(y0 * base_grid + x0) * D;
    const __nv_bfloat16* p01 = pos_emb + static_cast<int64_t>(y0 * base_grid + x1) * D;
    const __nv_bfloat16* p10 = pos_emb + static_cast<int64_t>(y1 * base_grid + x0) * D;
    const __nv_bfloat16* p11 = pos_emb + static_cast<int64_t>(y1 * base_grid + x1) * D;

    for (int d = tid; d < D; d += 256) {
        const float pe = w00 * __bfloat162float(p00[d])
                       + w01 * __bfloat162float(p01[d])
                       + w10 * __bfloat162float(p10[d])
                       + w11 * __bfloat162float(p11[d]);
        dst[d] = __float2bfloat16_rn(__bfloat162float(src[d]) + pe);
    }
}

// 6. Online-Softmax Bidirectional Multi-Head Self-Attention (16 heads x head_dim=64, scale=0.125)
// Zero O(S^2) scratch buffer!
// Grid: (S, num_heads, 1), Block: (128, 1, 1) -> 4 warps
extern "C" __global__ void vision_sdpa_bidirectional_bf16_kernel(
    const __nv_bfloat16* __restrict__ q, // [S, num_heads * 64]
    const __nv_bfloat16* __restrict__ k, // [S, num_heads * 64]
    const __nv_bfloat16* __restrict__ v, // [S, num_heads * 64]
    __nv_bfloat16* __restrict__ out,     // [S, num_heads * 64]
    int S,
    int num_heads
) {
    constexpr int HD = 64;
    constexpr int BK = 32;
    const int qi = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;                     // 0..3
    const int lane = tid & 31;                     // 0..31
    if (qi >= S || head >= num_heads) return;

    const int hidden = num_heads * HD;
    const int h_off = head * HD;
    constexpr float scale = 0.125f; // 1 / sqrt(64)

    __shared__ float s_q[HD];
    __shared__ __nv_bfloat16 s_k[BK][HD];
    __shared__ __nv_bfloat16 s_v[BK][HD];
    __shared__ float s_score[BK];
    __shared__ float s_p[BK];
    __shared__ float s_alpha;
    __shared__ float s_inv_l;

    if (tid < HD) {
        s_q[tid] = __bfloat162float(q[static_cast<int64_t>(qi) * hidden + h_off + tid]) * scale;
    }
    __syncthreads();

    float m_run = -1e30f;
    float l_run = 0.0f;
    float o_val = 0.0f; // active for tid < 64

    const float q_lo = s_q[lane];
    const float q_hi = s_q[lane + 32];

    for (int k0 = 0; k0 < S; k0 += BK) {
        const int tk = min(BK, S - k0);
        // Cooperatively load K & V tile [tk, 64] (128 threads x 16 iters = 2048 elements)
        for (int idx = tid; idx < tk * HD; idx += 128) {
            const int kr = idx >> 6;
            const int kd = idx & 63;
            const int64_t g_off = static_cast<int64_t>(k0 + kr) * hidden + h_off + kd;
            s_k[kr][kd] = k[g_off];
            s_v[kr][kd] = v[g_off];
        }
        __syncthreads();

        // 4 warps compute up to 32 Q*K^T dot products (each warp handles 8 keys, 0 barriers!)
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            const int kr = warp + step * 4;
            if (kr < tk) {
                const float prod = fmaf(q_lo, __bfloat162float(s_k[kr][lane]),
                                        q_hi * __bfloat162float(s_k[kr][lane + 32]));
                const float dot = warp_reduce_sum(prod);
                if (lane == 0) s_score[kr] = dot;
            } else if (kr < BK && lane == 0) {
                s_score[kr] = -1e30f;
            }
        }
        __syncthreads();

        // Warp 0 updates online softmax across BK=32 keys
        if (warp == 0) {
            const float sc = (lane < tk) ? s_score[lane] : -1e30f;
            const float m_tile = warp_reduce_max(sc);
            const float m_new = fmaxf(m_run, m_tile);
            const float alpha = (k0 == 0) ? 0.0f : __expf(m_run - m_new);
            const float p = (lane < tk) ? __expf(sc - m_new) : 0.0f;
            const float l_tile = warp_reduce_sum(p);
            l_run = l_run * alpha + l_tile;
            m_run = m_new;
            s_p[lane] = p;
            if (lane == 0) s_alpha = alpha;
        }
        __syncthreads();

        // Threads 0..63 accumulate P * V for their output dimension `tid`
        if (tid < HD) {
            float acc = o_val * s_alpha;
            for (int kr = 0; kr < tk; ++kr) {
                acc = fmaf(s_p[kr], __bfloat162float(s_v[kr][tid]), acc);
            }
            o_val = acc;
        }
        if (k0 + BK < S) __syncthreads();
    }

    if (warp == 0 && lane == 0) {
        s_inv_l = 1.0f / l_run;
    }
    __syncthreads();

    if (tid < HD) {
        out[static_cast<int64_t>(qi) * hidden + h_off + tid] = __float2bfloat16_rn(o_val * s_inv_l);
    }
}

// 7. Spatial 2x2 patch merger: drop CLS (row 0) and pack [gh, gw, 1024] -> [gh/2 * gw/2, 4096].
// Grid: (mh * mw, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void vision_merge2x2_bf16_kernel(
    const __nv_bfloat16* __restrict__ vit_out, // [1 + gh*gw, D]
    __nv_bfloat16* __restrict__ merged,        // [mh*mw, 4*D]
    int gh,
    int gw,
    int D
) {
    const int m_idx = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int mh = gh >> 1;
    const int mw = gw >> 1;
    if (m_idx >= mh * mw) return;

    const int my = m_idx / mw;
    const int mx = m_idx - my * mw;
    __nv_bfloat16* dst_row = merged + static_cast<int64_t>(m_idx) * (4 * D);

    #pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        const int dy = sub >> 1;
        const int dx = sub & 1;
        const int src_row = 1 + (my * 2 + dy) * gw + (mx * 2 + dx);
        const __nv_bfloat16* src = vit_out + static_cast<int64_t>(src_row) * D;
        __nv_bfloat16* dst = dst_row + static_cast<int64_t>(sub) * D;
        for (int d = tid; d < D; d += 256) {
            dst[d] = src[d];
        }
    }
}

// 8. Inject projected Vision embeddings [N_img, H] into LLM initial hidden state `h_f32 [T, H]`
// at positions where `img_slot_map[t] >= 0` (optionally applying LLM `embed_norm`!).
// Grid: (T, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void vision_inject_embeds_f32_kernel(
    float* __restrict__ h_f32,                    // [T, H]
    const int32_t* __restrict__ img_slot_map,     // [T] (-1 for text, >=0 index into img_embeds)
    const __nv_bfloat16* __restrict__ img_embeds, // [N_img, H]
    const __nv_bfloat16* __restrict__ embed_norm, // [H] (used if apply_embed_norm != 0)
    int T,
    int H,
    int apply_embed_norm,
    float eps
) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (t >= T) return;

    const int slot = img_slot_map[t];
    if (slot < 0) return;

    const __nv_bfloat16* src = img_embeds + static_cast<int64_t>(slot) * H;
    float* dst = h_f32 + static_cast<int64_t>(t) * H;

    if (apply_embed_norm == 0) {
        for (int d = tid; d < H; d += 256) {
            dst[d] = __bfloat162float(src[d]);
        }
        return;
    }

    float sq = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float v = __bfloat162float(src[d]);
        sq = fmaf(v, v, sq);
    }
    sq = warp_reduce_sum(sq);
    __shared__ float s_sq[8];
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();

    __shared__ float s_inv;
    if (warp == 0) {
        float b = (lane < 8) ? s_sq[lane] : 0.0f;
        b = warp_reduce_sum(b);
        if (lane == 0) s_inv = rsqrtf(b / static_cast<float>(H) + eps);
    }
    __syncthreads();

    const float inv = s_inv;
    for (int d = tid; d < H; d += 256) {
        dst[d] = __bfloat162float(src[d]) * inv * __bfloat162float(embed_norm[d]);
    }
}
