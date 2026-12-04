// Clean-sheet NVIDIA Blackwell (sm_120a) 27-Layer Qwen 4 Vision Encoder Kernels.
// Architecture: Qwen4MoeVisionModel
//   - depth=27, hidden_size=1152, intermediate_size=4304, num_heads=16, head_dim=72
//   - patch_size=16, temporal_patch_size=2, spatial_merge_size=2, out_hidden_size=2048
//   - num_position_embeddings=2304 (48x48 bilinear align_corners=True), 2D axial RoPE (theta=10000)
//   - Zero register spills (0 bytes stack frame, 0 spill stores, 0 spill loads)!

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float vis_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float vis_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float vis_gelu_tanh(float x) {
    // Exact PyTorch F.gelu(x, approximate="tanh")
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    const float inner = kSqrt2OverPi * (x + kCoeff * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

__device__ __forceinline__ float vis_gelu_exact(float x) {
    // Exact PyTorch F.gelu(x, approximate="none")
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    return 0.5f * x * (1.0f + erff(x * kInvSqrt2));
}

__device__ __forceinline__ void vis_mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// ============================================================================
// 1. Tensor-Core BF16->FP32 GEMM + Bias + Optional Activation + Optional Residual!
//    Supports ANY K % 8 == 0 (including K=4304 where K % 32 == 16!).
//    Tile: BM=64, BN=64, BK=32 | Block: 128 threads (2x2 warps) | SMEM: 10 KiB
//    Grid: (ceil(N/64), ceil(M/64), 1) | 0 spills!
//    act_mode: 0 = none, 1 = gelu_pytorch_tanh, 2 = gelu_exact
// ============================================================================
extern "C" __global__ void __launch_bounds__(128, 4) qwen4_vis_gemm_bias_act_bf16_kernel(
    const __nv_bfloat16* __restrict__ A,        // [M, K]
    const __nv_bfloat16* __restrict__ B,        // [N, K]
    const __nv_bfloat16* __restrict__ bias_opt, // [N] or nullptr
    const __nv_bfloat16* res_opt,               // [M, N] or nullptr (may alias C for in-place residual!)
    __nv_bfloat16* C,                           // [M, N]
    int M,
    int N,
    int K,
    int act_mode
) {
    const int n0 = static_cast<int>(blockIdx.x) * 64;
    const int m0 = static_cast<int>(blockIdx.y) * 64;
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;                     // 0..3
    const int lane = tid & 31;
    const int warp_m = warp >> 1;                  // 0..1 -> 32 M-rows
    const int warp_n = warp & 1;                   // 0..1 -> 32 N-cols
    const int g = lane >> 2;                       // 0..7
    const int lt = lane & 3;                       // 0..3

    __shared__ __nv_bfloat16 s_A[64][40];          // 5,120 B (bank-conflict-free)
    __shared__ __nv_bfloat16 s_B[64][40];          // 5,120 B

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    const int ld_r = tid >> 2;        // 0..31
    const int ld_c = (tid & 3) * 8;   // 0, 8, 16, 24

    for (int k0 = 0; k0 < K; k0 += 32) {
        const bool k_valid = (k0 + ld_c + 8 <= K);
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int r = ld_r + s * 32;
            const int gm = m0 + r;
            const int gn = n0 + r;
            if (gm < M && k_valid) {
                *reinterpret_cast<uint4*>(&s_A[r][ld_c]) =
                    *reinterpret_cast<const uint4*>(A + static_cast<int64_t>(gm) * K + k0 + ld_c);
            } else {
                *reinterpret_cast<uint4*>(&s_A[r][ld_c]) = make_uint4(0u, 0u, 0u, 0u);
            }
            if (gn < N && k_valid) {
                *reinterpret_cast<uint4*>(&s_B[r][ld_c]) =
                    *reinterpret_cast<const uint4*>(B + static_cast<int64_t>(gn) * K + k0 + ld_c);
            } else {
                *reinterpret_cast<uint4*>(&s_B[r][ld_c]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            uint32_t a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int rm = warp_m * 32 + mi * 16 + g;
                a0[mi] = *reinterpret_cast<const uint32_t*>(&s_A[rm][ks + 2 * lt]);
                a1[mi] = *reinterpret_cast<const uint32_t*>(&s_A[rm + 8][ks + 2 * lt]);
                a2[mi] = *reinterpret_cast<const uint32_t*>(&s_A[rm][ks + 8 + 2 * lt]);
                a3[mi] = *reinterpret_cast<const uint32_t*>(&s_A[rm + 8][ks + 8 + 2 * lt]);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int rn = warp_n * 32 + ni * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_B[rn][ks + 2 * lt]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_B[rn][ks + 8 + 2 * lt]);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    vis_mma_m16n8k16_bf16_f32(
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                        a0[mi], a1[mi], a2[mi], a3[mi], b0, b1
                    );
                }
            }
        }
        __syncthreads();
    }

    auto apply_epilogue = [&](float v, int gm, int gn) -> __nv_bfloat16 {
        if (bias_opt != nullptr) {
            v += __bfloat162float(__ldg(bias_opt + gn));
        }
        if (act_mode == 1) {
            v = vis_gelu_tanh(v);
        } else if (act_mode == 2) {
            v = vis_gelu_exact(v);
        }
        if (res_opt != nullptr) {
            // Exact BF16 residual add matching PyTorch `x = x + linear(...)`
            v = __bfloat162float(__float2bfloat16_rn(v))
              + __bfloat162float(res_opt[static_cast<int64_t>(gm) * N + gn]);
        }
        return __float2bfloat16_rn(v);
    };

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int gm0 = m0 + warp_m * 32 + mi * 16 + g;
        const int gm1 = gm0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int gn0 = n0 + warp_n * 32 + ni * 8 + 2 * lt;
            const int gn1 = gn0 + 1;
            if (gm0 < M) {
                if (gn0 < N) C[static_cast<int64_t>(gm0) * N + gn0] = apply_epilogue(acc[mi][ni][0], gm0, gn0);
                if (gn1 < N) C[static_cast<int64_t>(gm0) * N + gn1] = apply_epilogue(acc[mi][ni][1], gm0, gn1);
            }
            if (gm1 < M) {
                if (gn0 < N) C[static_cast<int64_t>(gm1) * N + gn0] = apply_epilogue(acc[mi][ni][2], gm1, gn0);
                if (gn1 < N) C[static_cast<int64_t>(gm1) * N + gn1] = apply_epilogue(acc[mi][ni][3], gm1, gn1);
            }
        }
    }
}

// ============================================================================
// 2. Bilinear 48x48 Position Embedding Interpolation + Add (2x2 Merge-Block Order!)
//    Grid: (N_patches, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) qwen4_vis_add_pos_embed_kernel(
    __nv_bfloat16* hidden,                       // [N_patches, 1152] in-place
    const __nv_bfloat16* __restrict__ pos_table, // [2304, 1152]
    int gh,
    int gw,
    int dim,
    int num_grid_side
) {
    const int p = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int merged_idx = p >> 2;
    const int sub = p & 3;
    const int gw2 = gw >> 1;
    const int bh = merged_idx / gw2;
    const int bw = merged_idx - bh * gw2;
    const int h = (bh << 1) + (sub >> 1);
    const int w = (bw << 1) + (sub & 1);

    const float scale_h = (gh > 1) ? (static_cast<float>(num_grid_side - 1) / static_cast<float>(gh - 1)) : 0.0f;
    const float scale_w = (gw > 1) ? (static_cast<float>(num_grid_side - 1) / static_cast<float>(gw - 1)) : 0.0f;
    const float h_idx = static_cast<float>(h) * scale_h;
    const float w_idx = static_cast<float>(w) * scale_w;
    const int h0 = min(num_grid_side - 1, max(0, static_cast<int>(floorf(h_idx))));
    const int w0 = min(num_grid_side - 1, max(0, static_cast<int>(floorf(w_idx))));
    const int h1 = min(num_grid_side - 1, h0 + 1);
    const int w1 = min(num_grid_side - 1, w0 + 1);
    const float dh = h_idx - static_cast<float>(h0);
    const float dw = w_idx - static_cast<float>(w0);
    const float w00 = (1.0f - dh) * (1.0f - dw);
    const float w01 = (1.0f - dh) * dw;
    const float w10 = dh * (1.0f - dw);
    const float w11 = dh * dw;

    const __nv_bfloat16* p00 = pos_table + static_cast<int64_t>(h0 * num_grid_side + w0) * dim;
    const __nv_bfloat16* p01 = pos_table + static_cast<int64_t>(h0 * num_grid_side + w1) * dim;
    const __nv_bfloat16* p10 = pos_table + static_cast<int64_t>(h1 * num_grid_side + w0) * dim;
    const __nv_bfloat16* p11 = pos_table + static_cast<int64_t>(h1 * num_grid_side + w1) * dim;
    __nv_bfloat16* dst = hidden + static_cast<int64_t>(p) * dim;

    for (int d = tid; d < dim; d += 256) {
        const float pe = w00 * __bfloat162float(p00[d])
                       + w01 * __bfloat162float(p01[d])
                       + w10 * __bfloat162float(p10[d])
                       + w11 * __bfloat162float(p11[d]);
        const float pe_bf16 = __bfloat162float(__float2bfloat16_rn(pe));
        dst[d] = __float2bfloat16_rn(__bfloat162float(dst[d]) + pe_bf16);
    }
}

// ============================================================================
// 3. Exact FP32 LayerNorm (with weight + bias, eps=1e-6) -> BF16
//    Grid: (N, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) qwen4_vis_layernorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_in,   // [N, dim]
    const __nv_bfloat16* __restrict__ weight, // [dim]
    const __nv_bfloat16* __restrict__ bias,   // [dim]
    __nv_bfloat16* __restrict__ y_out,        // [N, dim]
    int dim,
    float eps
) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* src = x_in + static_cast<int64_t>(row) * dim;
    __nv_bfloat16* dst = y_out + static_cast<int64_t>(row) * dim;

    __shared__ float s_w[8];
    __shared__ float s_mean;
    __shared__ float s_inv_std;

    float sum = 0.0f;
    for (int d = tid; d < dim; d += 256) {
        sum += __bfloat162float(src[d]);
    }
    sum = vis_warp_sum(sum);
    if (lane == 0) s_w[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
        s_mean = tot / static_cast<float>(dim);
    }
    __syncthreads();
    const float mean = s_mean;

    float var = 0.0f;
    for (int d = tid; d < dim; d += 256) {
        const float diff = __bfloat162float(src[d]) - mean;
        var = fmaf(diff, diff, var);
    }
    var = vis_warp_sum(var);
    if (lane == 0) s_w[warp] = var;
    __syncthreads();
    if (tid == 0) {
        float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
        s_inv_std = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv_std = s_inv_std;

    for (int d = tid; d < dim; d += 256) {
        const float norm = (__bfloat162float(src[d]) - mean) * inv_std;
        const float out = norm * __bfloat162float(weight[d]) + __bfloat162float(bias[d]);
        dst[d] = __float2bfloat16_rn(out);
    }
}

// ============================================================================
// 4. QKV Split + 2D Axial RoPE (head_dim=72, spatial_dim=36, theta=10000.0)
//    Reads qkv [N, 3, 16, 72] -> writes Q, K, V [16, N, 72] BF16!
//    Grid: (N, 16, 1), Block: (36, 1, 1) -> 1 thread per (d, d+36) pair!
// ============================================================================
extern "C" __global__ void __launch_bounds__(64) qwen4_vis_rope2d_qkv_split_kernel(
    const __nv_bfloat16* __restrict__ qkv, // [N, 3456] = [N, 3, 16, 72]
    __nv_bfloat16* __restrict__ q_out,     // [16, N, 72]
    __nv_bfloat16* __restrict__ k_out,     // [16, N, 72]
    __nv_bfloat16* __restrict__ v_out,     // [16, N, 72]
    int N,
    int gw
) {
    const int p = static_cast<int>(blockIdx.x);
    const int h_id = static_cast<int>(blockIdx.y); // 0..15
    const int d = static_cast<int>(threadIdx.x);   // 0..35
    if (p >= N || d >= 36) return;

    const int merged_idx = p >> 2;
    const int sub = p & 3;
    const int gw2 = gw >> 1;
    const int bh = merged_idx / gw2;
    const int bw = merged_idx - bh * gw2;
    const int ph = (bh << 1) + (sub >> 1);
    const int pw = (bw << 1) + (sub & 1);

    const int fi = (d < 18) ? d : (d - 18);
    const float inv_freq = 1.0f / powf(10000.0f, static_cast<float>(2 * fi) / 36.0f);
    const float angle = static_cast<float>((d < 18) ? ph : pw) * inv_freq;
    float s, c;
    sincosf(angle, &s, &c);

    const int64_t row_base = static_cast<int64_t>(p) * 3456;
    const __nv_bfloat16* q_src = qkv + row_base + h_id * 72;
    const __nv_bfloat16* k_src = qkv + row_base + 1152 + h_id * 72;
    const __nv_bfloat16* v_src = qkv + row_base + 2304 + h_id * 72;

    const float q0 = __bfloat162float(q_src[d]);
    const float q1 = __bfloat162float(q_src[d + 36]);
    const float k0 = __bfloat162float(k_src[d]);
    const float k1 = __bfloat162float(k_src[d + 36]);

    const int64_t dst_off = (static_cast<int64_t>(h_id) * N + p) * 72;
    q_out[dst_off + d]      = __float2bfloat16_rn(q0 * c - q1 * s);
    q_out[dst_off + d + 36] = __float2bfloat16_rn(q1 * c + q0 * s);
    k_out[dst_off + d]      = __float2bfloat16_rn(k0 * c - k1 * s);
    k_out[dst_off + d + 36] = __float2bfloat16_rn(k1 * c + k0 * s);
    v_out[dst_off + d]      = v_src[d];
    v_out[dst_off + d + 36] = v_src[d + 36];
}

// ============================================================================
// 5. Bidirectional Full Self-Attention (16 heads, head_dim=72, scale=1/sqrt(72))
//    Exact FP32 online softmax, 1 register accumulator per thread, 0 spills!
//    Grid: (N, 16, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(128, 4) qwen4_vis_bidir_attn_bf16_kernel(
    const __nv_bfloat16* __restrict__ Q,   // [16, N, 72]
    const __nv_bfloat16* __restrict__ K,   // [16, N, 72]
    const __nv_bfloat16* __restrict__ V,   // [16, N, 72]
    __nv_bfloat16* __restrict__ attn_out,  // [N, 1152]
    int N
) {
    const int q_idx = static_cast<int>(blockIdx.x);
    const int h_id  = static_cast<int>(blockIdx.y);
    const int tid   = static_cast<int>(threadIdx.x); // 0..127
    if (q_idx >= N) return;

    constexpr float SCALE = 0.11785113019775793f; // 1.0 / sqrt(72.0)

    __shared__ float s_q[72];
    __shared__ __nv_bfloat16 s_kv[32][76]; // reused for K then V (4,864 B!)
    __shared__ float s_p[32];
    __shared__ float s_alpha;
    __shared__ float s_m;
    __shared__ float s_l;

    const int64_t head_base = static_cast<int64_t>(h_id) * N * 72;
    if (tid < 72) {
        s_q[tid] = __bfloat162float(Q[head_base + static_cast<int64_t>(q_idx) * 72 + tid]) * SCALE;
    }
    if (tid == 0) {
        s_m = -INFINITY;
        s_l = 0.0f;
        s_alpha = 0.0f;
    }
    __syncthreads();

    float o_reg = 0.0f; // tid < 72 owns exactly 1 output dim -> 0 spills!

    const int k_loc = tid >> 2;  // 0..31 (1 key per 4 threads!)
    const int sub4  = tid & 3;   // 0..3  -> 18 dims each (4 * 18 = 72!)

    for (int k0 = 0; k0 < N; k0 += 32) {
        const int tk = min(32, N - k0);
        // 1. Load K[k0..k0+tk, 72] into s_kv
        for (int idx = tid; idx < tk * 72; idx += 128) {
            const int r = idx / 72;
            const int c = idx - r * 72;
            s_kv[r][c] = K[head_base + static_cast<int64_t>(k0 + r) * 72 + c];
        }
        __syncthreads();

        // 2. Compute 32 QK^T dot products (4 threads per key, 18 FMAs/thread!)
        float dot = 0.0f;
        if (k_loc < tk) {
            const int d_start = sub4 * 18;
            #pragma unroll
            for (int i = 0; i < 18; ++i) {
                dot = fmaf(s_q[d_start + i], __bfloat162float(s_kv[k_loc][d_start + i]), dot);
            }
        }
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        if (sub4 == 0) {
            s_p[k_loc] = (k_loc < tk) ? dot : -INFINITY;
        }
        __syncthreads();

        // 3. Exact online softmax update on warp 0 (32 threads = 32 keys!)
        if (tid < 32) {
            const float sc = s_p[tid];
            const float tile_m = vis_warp_max(sc);
            const float m_old = s_m;
            const float m_new = fmaxf(m_old, tile_m);
            const float alpha = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
            const float p = (tid < tk) ? expf(sc - m_new) : 0.0f;
            const float tile_l = vis_warp_sum(p);
            s_p[tid] = p;
            __syncwarp();
            if (tid == 0) {
                s_alpha = alpha;
                s_m = m_new;
                s_l = s_l * alpha + tile_l;
            }
        }
        __syncthreads();

        // 4. Load V[k0..k0+tk, 72] into s_kv
        for (int idx = tid; idx < tk * 72; idx += 128) {
            const int r = idx / 72;
            const int c = idx - r * 72;
            s_kv[r][c] = V[head_base + static_cast<int64_t>(k0 + r) * 72 + c];
        }
        __syncthreads();

        // 5. Rescale & accumulate O[d] += sum_{j=0..tk-1} P[j] * V[j, d]
        if (tid < 72) {
            o_reg *= s_alpha;
            for (int j = 0; j < tk; ++j) {
                o_reg = fmaf(s_p[j], __bfloat162float(s_kv[j][tid]), o_reg);
            }
        }
        __syncthreads();
    }

    if (tid < 72) {
        const float inv_l = (s_l > 0.0f) ? (1.0f / s_l) : 0.0f;
        attn_out[static_cast<int64_t>(q_idx) * 1152 + h_id * 72 + tid] =
            __float2bfloat16_rn(o_reg * inv_l);
    }
}
