#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = (static_cast<int>(blockDim.x) + 31) >> 5;

    val = warp_reduce_sum(val);
    if (lane == 0) {
        smem[warp_id] = val;
    }
    __syncthreads();

    float total = 0.0f;
    if (warp_id == 0) {
        total = (lane < num_warps) ? smem[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) {
            smem[0] = total;
        }
    }
    __syncthreads();
    const float res = smem[0];
    __syncthreads();
    return res;
}

} // namespace

// Unified Block Attention Residual (`Inkling2LoopBlockAttentionResidual`) &
// Cross-Pass Message Attention Residual (`Inkling2LoopMessageAttentionResidual`).
//
// Exact Inkling 2 Mini math:
//   Let V_0..V_{B-1} = block_states[j, t, :], V_B = partial_state[t, :]  (total N = B + 1 <= 8)
//   S_j = UnweightedRMSNorm(V_j, eps)  in FP32
//   For each query m in 0..num_queries (num_queries <= 4):
//     score[m, j] = dot(queries[m], S_j) * rsqrtf((float)hidden_size)
//     alpha[m, :] = softmax(score[m, :])
//     out[m, t, c] = sum_{j=0..B} alpha[m, j] * S_j[c]
//
// block_states:  [num_blocks, num_tokens, hidden_size] (FP32; may be nullptr if num_blocks == 0)
// partial_state: [num_tokens, hidden_size] (FP32)
// queries:       [num_queries, hidden_size] (FP32)
// out:           [num_queries, num_tokens, hidden_size] (FP32)
// Grid:  (num_tokens, 1, 1)
// Block: (256, 1, 1)
template <bool OUT_F16>
__device__ __forceinline__ void block_attn_res_impl(
    const float* __restrict__ block_states,
    const float* __restrict__ partial_state,
    const float* __restrict__ queries,
    void* __restrict__ out,
    int num_tokens,
    int hidden_size,
    int num_blocks,
    int num_queries,
    float eps
) {
    constexpr int MAX_STATES = 16;
    constexpr int MAX_QUERIES = 4;

    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int nthreads = static_cast<int>(blockDim.x);
    if (t >= num_tokens) {
        return;
    }

    const int n_states = num_blocks + 1;
    __shared__ float smem_red[32];
    __shared__ float inv_rms[MAX_STATES];
    __shared__ float weights[MAX_QUERIES][MAX_STATES];

    const int64_t tok_stride = static_cast<int64_t>(num_tokens) * hidden_size;
    const float scale = rsqrtf(static_cast<float>(hidden_size));

    // Pass 1: single-pass sum_sq AND all query dots per state j (cuts HBM traffic 2x-3x!)
    // Since dot(q_m, S_j) = dot(q_m, src) * irms, irms factors out cleanly.
    const bool vec4 = ((hidden_size & 3) == 0);
    const int h4 = hidden_size >> 2;
    for (int j = 0; j < n_states; ++j) {
        const float* src = (j < num_blocks)
            ? (block_states + static_cast<int64_t>(j) * tok_stride + static_cast<int64_t>(t) * hidden_size)
            : (partial_state + static_cast<int64_t>(t) * hidden_size);

        float sum_sq = 0.0f;
        float dots[MAX_QUERIES];
        #pragma unroll
        for (int m = 0; m < MAX_QUERIES; ++m) dots[m] = 0.0f;

        if (vec4) {
            const float4* src4 = reinterpret_cast<const float4*>(src);
            for (int i = tid; i < h4; i += nthreads) {
                const float4 v = src4[i];
                sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
                #pragma unroll
                for (int m = 0; m < MAX_QUERIES; ++m) {
                    if (m < num_queries) {
                        const float4 qv = reinterpret_cast<const float4*>(queries + static_cast<int64_t>(m) * hidden_size)[i];
                        dots[m] = fmaf(qv.x, v.x, fmaf(qv.y, v.y, fmaf(qv.z, v.z, fmaf(qv.w, v.w, dots[m]))));
                    }
                }
            }
        } else {
            for (int c = tid; c < hidden_size; c += nthreads) {
                const float v = src[c];
                sum_sq = fmaf(v, v, sum_sq);
                #pragma unroll
                for (int m = 0; m < MAX_QUERIES; ++m) {
                    if (m < num_queries) {
                        dots[m] = fmaf(queries[static_cast<int64_t>(m) * hidden_size + c], v, dots[m]);
                    }
                }
            }
        }

        const float total_sq = block_reduce_sum(sum_sq, smem_red);
        const float irms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
        if (tid == 0) {
            inv_rms[j] = irms;
        }
        #pragma unroll
        for (int m = 0; m < MAX_QUERIES; ++m) {
            if (m < num_queries) {
                const float total_dot = block_reduce_sum(dots[m], smem_red);
                if (tid == 0) {
                    weights[m][j] = total_dot * irms * scale;
                }
            }
        }
        __syncthreads();
    }

    // Softmax per query m (thread 0)
    if (tid == 0) {
        for (int m = 0; m < num_queries; ++m) {
            float max_v = weights[m][0];
            for (int j = 1; j < n_states; ++j) {
                max_v = fmaxf(max_v, weights[m][j]);
            }
            float sum_e = 0.0f;
            for (int j = 0; j < n_states; ++j) {
                float e = expf(weights[m][j] - max_v);
                weights[m][j] = e;
                sum_e += e;
            }
            const float inv_sum = 1.0f / sum_e;
            for (int j = 0; j < n_states; ++j) {
                weights[m][j] *= inv_sum;
            }
        }
    }
    __syncthreads();

    // Pass 2: weighted sum of normalized states S_j -> out[m, t, c]
    if (vec4) {
        for (int i = tid; i < h4; i += nthreads) {
            float4 acc[MAX_QUERIES];
            #pragma unroll
            for (int m = 0; m < MAX_QUERIES; ++m) {
                acc[m] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            for (int j = 0; j < n_states; ++j) {
                const float* src = (j < num_blocks)
                    ? (block_states + static_cast<int64_t>(j) * tok_stride + static_cast<int64_t>(t) * hidden_size)
                    : (partial_state + static_cast<int64_t>(t) * hidden_size);
                const float4 v = reinterpret_cast<const float4*>(src)[i];
                const float ir = inv_rms[j];
                const float4 sv = make_float4(v.x * ir, v.y * ir, v.z * ir, v.w * ir);
                #pragma unroll
                for (int m = 0; m < MAX_QUERIES; ++m) {
                    if (m < num_queries) {
                        const float wm = weights[m][j];
                        acc[m].x = fmaf(wm, sv.x, acc[m].x);
                        acc[m].y = fmaf(wm, sv.y, acc[m].y);
                        acc[m].z = fmaf(wm, sv.z, acc[m].z);
                        acc[m].w = fmaf(wm, sv.w, acc[m].w);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < MAX_QUERIES; ++m) {
                if (m < num_queries) {
                    const int64_t off_t = static_cast<int64_t>(m) * tok_stride + static_cast<int64_t>(t) * hidden_size;
                    if constexpr (OUT_F16) {
                        const __half2 h0 = __float22half2_rn(make_float2(acc[m].x, acc[m].y));
                        const __half2 h1 = __float22half2_rn(make_float2(acc[m].z, acc[m].w));
                        uint2 u;
                        u.x = *reinterpret_cast<const uint32_t*>(&h0);
                        u.y = *reinterpret_cast<const uint32_t*>(&h1);
                        reinterpret_cast<uint2*>(reinterpret_cast<__half*>(out) + off_t)[i] = u;
                    } else {
                        reinterpret_cast<float4*>(reinterpret_cast<float*>(out) + off_t)[i] = acc[m];
                    }
                }
            }
        }
    } else {
        for (int c = tid; c < hidden_size; c += nthreads) {
            float acc[MAX_QUERIES];
            #pragma unroll
            for (int m = 0; m < MAX_QUERIES; ++m) {
                acc[m] = 0.0f;
            }
            for (int j = 0; j < n_states; ++j) {
                const float* src = (j < num_blocks)
                    ? (block_states + static_cast<int64_t>(j) * tok_stride + static_cast<int64_t>(t) * hidden_size)
                    : (partial_state + static_cast<int64_t>(t) * hidden_size);
                const float s_val = src[c] * inv_rms[j];
                #pragma unroll
                for (int m = 0; m < MAX_QUERIES; ++m) {
                    if (m < num_queries) {
                        acc[m] = fmaf(weights[m][j], s_val, acc[m]);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < MAX_QUERIES; ++m) {
                if (m < num_queries) {
                    const int64_t idx = static_cast<int64_t>(m) * tok_stride + static_cast<int64_t>(t) * hidden_size + c;
                    if constexpr (OUT_F16) {
                        reinterpret_cast<__half*>(out)[idx] = __float2half_rn(acc[m]);
                    } else {
                        reinterpret_cast<float*>(out)[idx] = acc[m];
                    }
                }
            }
        }
    }
}

extern "C" __global__ void block_attn_res_f32_kernel(
    const float* __restrict__ block_states,
    const float* __restrict__ partial_state,
    const float* __restrict__ queries,
    float* __restrict__ out,
    int num_tokens,
    int hidden_size,
    int num_blocks,
    int num_queries,
    float eps
) {
    block_attn_res_impl<false>(block_states, partial_state, queries, out, num_tokens, hidden_size, num_blocks, num_queries, eps);
}

extern "C" __global__ void block_attn_res_f32_to_f16_kernel(
    const float* __restrict__ block_states,
    const float* __restrict__ partial_state,
    const float* __restrict__ queries,
    __half* __restrict__ out_f16,
    int num_tokens,
    int hidden_size,
    int num_blocks,
    int num_queries,
    float eps
) {
    block_attn_res_impl<true>(block_states, partial_state, queries, out_f16, num_tokens, hidden_size, num_blocks, num_queries, eps);
}

// Recurrent Core Message Gate (`Inkling2LoopMessageGate` = controllers.{attn,k,v,mlp}) — Stage 1:
// Computes `z[t, r] = dot([UnweightedRMSNorm(h[t]), UnweightedRMSNorm(msg[t])], down_weight[r])`
// where `h` and `msg` are FP32 `[T, H]`, `down_weight` is BF16 `[rank, 2*H]`, `z` is FP32 `[T, rank]`.
// Note: rounds normalized `h` and `msg` to BF16 before `down_weight` dot product to match HF spec
// (`gate_hidden_states.to(self.down_proj.weight.dtype)`).
//
// Grid:  (num_tokens, 1, 1)
// Block: (256, 1, 1)
extern "C" __global__ void message_gate_down_f32_kernel(
    const float* __restrict__ h,
    const float* __restrict__ msg,
    const __nv_bfloat16* __restrict__ down_weight,
    float* __restrict__ z_out,
    int num_tokens,
    int hidden_size,
    int rank,
    float eps
) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int nthreads = static_cast<int>(blockDim.x);
    if (t >= num_tokens) {
        return;
    }

    const float* ht = h + static_cast<int64_t>(t) * hidden_size;
    const float* mt = msg + static_cast<int64_t>(t) * hidden_size;

    __shared__ float smem_red[32];
    // Dynamic shared memory holds normalized BF16-rounded [h_norm (H) || m_norm (H)] = 2 * H * 2 bytes (9216 B for H=2304).
    extern __shared__ __nv_bfloat16 s_concat[];

    float h_sq = 0.0f;
    float m_sq = 0.0f;
    for (int c = tid; c < hidden_size; c += nthreads) {
        const float hv = ht[c];
        const float mv = mt[c];
        h_sq = fmaf(hv, hv, h_sq);
        m_sq = fmaf(mv, mv, m_sq);
    }
    const float h_irms = rsqrtf(block_reduce_sum(h_sq, smem_red) / static_cast<float>(hidden_size) + eps);
    const float m_irms = rsqrtf(block_reduce_sum(m_sq, smem_red) / static_cast<float>(hidden_size) + eps);

    for (int c = tid; c < hidden_size; c += nthreads) {
        s_concat[c] = __float2bfloat16_rn(ht[c] * h_irms);
        s_concat[hidden_size + c] = __float2bfloat16_rn(mt[c] * m_irms);
    }
    __syncthreads();

    // 8 warps compute 64 output rows of `z[t, 0..rank)` (each warp handles rank/8 = 8 rows).
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int num_warps = nthreads >> 5;
    const int two_h = hidden_size * 2;
    const int two_h_vec = two_h >> 1;
    const __nv_bfloat162* s_vec = reinterpret_cast<const __nv_bfloat162*>(s_concat);

    for (int r = warp_id; r < rank; r += num_warps) {
        const __nv_bfloat162* w_vec = reinterpret_cast<const __nv_bfloat162*>(
            down_weight + static_cast<int64_t>(r) * two_h
        );
        float acc = 0.0f;
        for (int i = lane; i < two_h_vec; i += 32) {
            const float2 xv = __bfloat1622float2(s_vec[i]);
            const float2 wv = __bfloat1622float2(w_vec[i]);
            acc = fmaf(xv.x, wv.x, acc);
            acc = fmaf(xv.y, wv.y, acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            z_out[static_cast<int64_t>(t) * rank + r] = acc;
        }
    }
}

// Recurrent Core Message Gate — Stage 2 (fused up-projection + tanh + blend):
//   f = tanh(z[t] @ forget_weight[c]^T)
//   g = tanh(z[t] @ gain_weight[c]^T)
//   out[t, c] = (1 - f) * h[t, c] + g * msg[t, c]
//
// h, msg, out: [num_tokens, hidden_size] (FP32)
// z:           [num_tokens, rank] (FP32, rank <= 128)
// forget_w:    [hidden_size, rank] (BF16)
// gain_w:      [hidden_size, rank] (BF16)
// Grid:  (ceil(hidden_size / 256), num_tokens, 1)
// Block: (256, 1, 1)
extern "C" __global__ void message_gate_apply_f32_kernel(
    const float* __restrict__ h,
    const float* __restrict__ msg,
    const float* __restrict__ z,
    const __nv_bfloat16* __restrict__ forget_w,
    const __nv_bfloat16* __restrict__ gain_w,
    float* __restrict__ out,
    int num_tokens,
    int hidden_size,
    int rank
) {
    constexpr int MAX_RANK = 128;
    __shared__ float s_z[MAX_RANK];

    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;
    if (t >= num_tokens) {
        return;
    }

    if (tid < rank) {
        s_z[tid] = z[static_cast<int64_t>(t) * rank + tid];
    }
    __syncthreads();

    if (c >= hidden_size) {
        return;
    }

    const __nv_bfloat16* fw = forget_w + static_cast<int64_t>(c) * rank;
    const __nv_bfloat16* gw = gain_w + static_cast<int64_t>(c) * rank;
    float df = 0.0f;
    float dg = 0.0f;
    for (int r = 0; r < rank; ++r) {
        const float zr = s_z[r];
        df = fmaf(zr, __bfloat162float(fw[r]), df);
        dg = fmaf(zr, __bfloat162float(gw[r]), dg);
    }

    const float f = tanhf(df);
    const float g = tanhf(dg);
    const int64_t idx = static_cast<int64_t>(t) * hidden_size + c;
    out[idx] = (1.0f - f) * h[idx] + g * msg[idx];
}

// RMSNorm reading FP32 input and writing BF16 output (matches `input_layernorm(attn_res_f32).to(bf16)`).
// Grid:  (num_rows, 1, 1)
// Block: (256, 1, 1)
extern "C" __global__ void rmsnorm_f32_to_bf16_kernel(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int hidden_size,
    float eps
) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int nthreads = static_cast<int>(blockDim.x);

    const float* row_x = x + static_cast<int64_t>(row) * hidden_size;
    __nv_bfloat16* row_out = out + static_cast<int64_t>(row) * hidden_size;

    __shared__ float smem_red[32];
    float sum_sq = 0.0f;
    if ((hidden_size & 3) == 0) {
        const int h4 = hidden_size >> 2;
        const float4* rx4 = reinterpret_cast<const float4*>(row_x);
        for (int i = tid; i < h4; i += nthreads) {
            const float4 v = rx4[i];
            sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
        }
        const float inv_rms = rsqrtf(block_reduce_sum(sum_sq, smem_red) / static_cast<float>(hidden_size) + eps);
        const uint2* w4 = reinterpret_cast<const uint2*>(weight);
        uint2* ro4 = reinterpret_cast<uint2*>(row_out);
        for (int i = tid; i < h4; i += nthreads) {
            const float4 v = rx4[i];
            const uint2 wu = w4[i];
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wu);
            const float2 wf0 = __bfloat1622float2(wb[0]);
            const float2 wf1 = __bfloat1622float2(wb[1]);
            const __nv_bfloat162 o0 = __float22bfloat162_rn(make_float2(v.x * inv_rms * wf0.x, v.y * inv_rms * wf0.y));
            const __nv_bfloat162 o1 = __float22bfloat162_rn(make_float2(v.z * inv_rms * wf1.x, v.w * inv_rms * wf1.y));
            uint2 ou;
            ou.x = *reinterpret_cast<const uint32_t*>(&o0);
            ou.y = *reinterpret_cast<const uint32_t*>(&o1);
            ro4[i] = ou;
        }
    } else {
        for (int c = tid; c < hidden_size; c += nthreads) {
            const float v = row_x[c];
            sum_sq = fmaf(v, v, sum_sq);
        }
        const float inv_rms = rsqrtf(block_reduce_sum(sum_sq, smem_red) / static_cast<float>(hidden_size) + eps);

        for (int c = tid; c < hidden_size; c += nthreads) {
            row_out[c] = __float2bfloat16_rn(row_x[c] * inv_rms * __bfloat162float(weight[c]));
        }
    }
}

// Unweighted RMSNorm FP32 -> BF16 (for split-down MessageGate: norms h ONCE across q/k/v and eliminates [T, 4608] concat!).
// Grid:  (num_rows, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void rmsnorm_f32_to_bf16_unweighted_kernel(
    const float* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int hidden_size,
    float eps
) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int nthreads = static_cast<int>(blockDim.x);

    const int h4 = hidden_size >> 2;
    const float4* rx4 = reinterpret_cast<const float4*>(x + static_cast<int64_t>(row) * hidden_size);
    uint2* ro4 = reinterpret_cast<uint2*>(out + static_cast<int64_t>(row) * hidden_size);

    __shared__ float smem_red[32];
    float sum_sq = 0.0f;
    for (int i = tid; i < h4; i += nthreads) {
        const float4 v = rx4[i];
        sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
    }
    const float inv_rms = rsqrtf(block_reduce_sum(sum_sq, smem_red) / static_cast<float>(hidden_size) + eps);
    for (int i = tid; i < h4; i += nthreads) {
        const float4 v = rx4[i];
        const __nv_bfloat162 o0 = __float22bfloat162_rn(make_float2(v.x * inv_rms, v.y * inv_rms));
        const __nv_bfloat162 o1 = __float22bfloat162_rn(make_float2(v.z * inv_rms, v.w * inv_rms));
        uint2 ou;
        ou.x = *reinterpret_cast<const uint32_t*>(&o0);
        ou.y = *reinterpret_cast<const uint32_t*>(&o1);
        ro4[i] = ou;
    }
}

// Single-Pass Weighted RMSNorm FP32 -> BF16 using deterministic per-tile partial sum_sq!
// Halves FP32 HBM reads after message_gate_apply_tiled64 (-7.25 GB/8K chunk, 0 atomics, 100% deterministic!).
// Grid:  (num_rows, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void rmsnorm_f32_to_bf16_presum_kernel(
    const float* __restrict__ x,
    const float* __restrict__ row_partial_sq, // [num_rows, num_tiles_n] (num_tiles_n <= 32)
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int hidden_size,
    int num_tiles_n,
    float eps
) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int nthreads = static_cast<int>(blockDim.x);

    __shared__ float s_inv_rms;
    if (tid < 32) {
        float val = (tid < num_tiles_n)
            ? row_partial_sq[static_cast<int64_t>(row) * num_tiles_n + tid]
            : 0.0f;
        val = warp_reduce_sum(val);
        if (tid == 0) {
            s_inv_rms = rsqrtf(val / static_cast<float>(hidden_size) + eps);
        }
    }
    __syncthreads();

    const float inv_rms = s_inv_rms;
    const int h4 = hidden_size >> 2;
    const float4* rx4 = reinterpret_cast<const float4*>(x + static_cast<int64_t>(row) * hidden_size);
    const uint2* w4 = reinterpret_cast<const uint2*>(weight);
    uint2* ro4 = reinterpret_cast<uint2*>(out + static_cast<int64_t>(row) * hidden_size);
    for (int i = tid; i < h4; i += nthreads) {
        const float4 v = rx4[i];
        const uint2 wu = w4[i];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wu);
        const float2 wf0 = __bfloat1622float2(wb[0]);
        const float2 wf1 = __bfloat1622float2(wb[1]);
        const __nv_bfloat162 o0 = __float22bfloat162_rn(make_float2(v.x * inv_rms * wf0.x, v.y * inv_rms * wf0.y));
        const __nv_bfloat162 o1 = __float22bfloat162_rn(make_float2(v.z * inv_rms * wf1.x, v.w * inv_rms * wf1.y));
        uint2 ou;
        ou.x = *reinterpret_cast<const uint32_t*>(&o0);
        ou.y = *reinterpret_cast<const uint32_t*>(&o1);
        ro4[i] = ou;
    }
}

// Unweighted RMSNorm FP16 -> BF16 (halves cross-pass msg HBM reads!)
extern "C" __global__ void rmsnorm_f16_to_bf16_unweighted_kernel(
    const __half* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int hidden_size,
    float eps
) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int nthreads = static_cast<int>(blockDim.x);

    const int h4 = hidden_size >> 2;
    const uint2* rx4 = reinterpret_cast<const uint2*>(x + static_cast<int64_t>(row) * hidden_size);
    uint2* ro4 = reinterpret_cast<uint2*>(out + static_cast<int64_t>(row) * hidden_size);

    __shared__ float smem_red[32];
    float sum_sq = 0.0f;
    for (int i = tid; i < h4; i += nthreads) {
        const uint2 hu = rx4[i];
        const __half2* hb = reinterpret_cast<const __half2*>(&hu);
        const float2 v0 = __half22float2(hb[0]);
        const float2 v1 = __half22float2(hb[1]);
        sum_sq = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, sum_sq))));
    }
    const float inv_rms = rsqrtf(block_reduce_sum(sum_sq, smem_red) / static_cast<float>(hidden_size) + eps);
    for (int i = tid; i < h4; i += nthreads) {
        const uint2 hu = rx4[i];
        const __half2* hb = reinterpret_cast<const __half2*>(&hu);
        const float2 v0 = __half22float2(hb[0]);
        const float2 v1 = __half22float2(hb[1]);
        const __nv_bfloat162 o0 = __float22bfloat162_rn(make_float2(v0.x * inv_rms, v0.y * inv_rms));
        const __nv_bfloat162 o1 = __float22bfloat162_rn(make_float2(v1.x * inv_rms, v1.y * inv_rms));
        uint2 ou;
        ou.x = *reinterpret_cast<const uint32_t*>(&o0);
        ou.y = *reinterpret_cast<const uint32_t*>(&o1);
        ro4[i] = ou;
    }
}

// Single-Pass Weighted RMSNorm FP16 -> BF16 using deterministic per-tile partial sum_sq!
// Halves mg_tmp_prefill HBM reads again (total 4x less than original 2-pass FP32)!
extern "C" __global__ void rmsnorm_f16_to_bf16_presum_kernel(
    const __half* __restrict__ x,
    const float* __restrict__ row_partial_sq,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int hidden_size,
    int num_tiles_n,
    float eps
) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int nthreads = static_cast<int>(blockDim.x);

    __shared__ float s_inv_rms;
    if (tid < 32) {
        float val = (tid < num_tiles_n)
            ? row_partial_sq[static_cast<int64_t>(row) * num_tiles_n + tid]
            : 0.0f;
        val = warp_reduce_sum(val);
        if (tid == 0) {
            s_inv_rms = rsqrtf(val / static_cast<float>(hidden_size) + eps);
        }
    }
    __syncthreads();

    const float inv_rms = s_inv_rms;
    const int h4 = hidden_size >> 2;
    const uint2* rx4 = reinterpret_cast<const uint2*>(x + static_cast<int64_t>(row) * hidden_size);
    const uint2* w4 = reinterpret_cast<const uint2*>(weight);
    uint2* ro4 = reinterpret_cast<uint2*>(out + static_cast<int64_t>(row) * hidden_size);
    for (int i = tid; i < h4; i += nthreads) {
        const uint2 hu = rx4[i];
        const __half2* hb = reinterpret_cast<const __half2*>(&hu);
        const float2 v0 = __half22float2(hb[0]);
        const float2 v1 = __half22float2(hb[1]);
        const uint2 wu = w4[i];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wu);
        const float2 wf0 = __bfloat1622float2(wb[0]);
        const float2 wf1 = __bfloat1622float2(wb[1]);
        const __nv_bfloat162 o0 = __float22bfloat162_rn(make_float2(v0.x * inv_rms * wf0.x, v0.y * inv_rms * wf0.y));
        const __nv_bfloat162 o1 = __float22bfloat162_rn(make_float2(v1.x * inv_rms * wf1.x, v1.y * inv_rms * wf1.y));
        uint2 ou;
        ou.x = *reinterpret_cast<const uint32_t*>(&o0);
        ou.y = *reinterpret_cast<const uint32_t*>(&o1);
        ro4[i] = ou;
    }
}

// Fused Block Attention Residual (nq == 1) + Weighted RMSNorm -> BF16 (ZERO attn_res_out HBM traffic!).
// Uses 9 KiB SMEM s_out[2304] -> 10 CTAs/SM, saves 7.25 GB per 8K prefill chunk!
// Grid:  (num_tokens, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void block_attn_res_rmsnorm_f32_to_bf16_kernel(
    const float* __restrict__ block_states,
    const float* __restrict__ partial_state,
    const float* __restrict__ query,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out_bf16,
    int num_tokens,
    int hidden_size,
    int num_blocks,
    float eps
) {
    constexpr int MAX_STATES = 16;
    constexpr int MAX_H = 2304;

    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int nthreads = static_cast<int>(blockDim.x);
    if (t >= num_tokens) return;

    const int n_states = num_blocks + 1;
    __shared__ float smem_red[32];
    __shared__ float inv_rms[MAX_STATES];
    __shared__ float weights[MAX_STATES];
    __shared__ __align__(16) float s_out[MAX_H];

    const int64_t tok_stride = static_cast<int64_t>(num_tokens) * hidden_size;
    const float scale = rsqrtf(static_cast<float>(hidden_size));
    const int h4 = hidden_size >> 2;
    const float4* q4 = reinterpret_cast<const float4*>(query);

    for (int j = 0; j < n_states; ++j) {
        const float* src = (j < num_blocks)
            ? (block_states + static_cast<int64_t>(j) * tok_stride + static_cast<int64_t>(t) * hidden_size)
            : (partial_state + static_cast<int64_t>(t) * hidden_size);
        const float4* src4 = reinterpret_cast<const float4*>(src);

        float sum_sq = 0.0f;
        float dot = 0.0f;
        for (int i = tid; i < h4; i += nthreads) {
            const float4 v = src4[i];
            const float4 qv = q4[i];
            sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
            dot = fmaf(qv.x, v.x, fmaf(qv.y, v.y, fmaf(qv.z, v.z, fmaf(qv.w, v.w, dot))));
        }
        const float total_sq = block_reduce_sum(sum_sq, smem_red);
        const float irms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
        const float total_dot = block_reduce_sum(dot, smem_red);
        if (tid == 0) {
            inv_rms[j] = irms;
            weights[j] = total_dot * irms * scale;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float max_v = weights[0];
        for (int j = 1; j < n_states; ++j) max_v = fmaxf(max_v, weights[j]);
        float sum_e = 0.0f;
        for (int j = 0; j < n_states; ++j) {
            float e = expf(weights[j] - max_v);
            weights[j] = e;
            sum_e += e;
        }
        const float inv_sum = 1.0f / sum_e;
        for (int j = 0; j < n_states; ++j) weights[j] *= inv_sum;
    }
    __syncthreads();

    float4* s_out4 = reinterpret_cast<float4*>(s_out);
    float out_sq = 0.0f;
    for (int i = tid; i < h4; i += nthreads) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int j = 0; j < n_states; ++j) {
            const float* src = (j < num_blocks)
                ? (block_states + static_cast<int64_t>(j) * tok_stride + static_cast<int64_t>(t) * hidden_size)
                : (partial_state + static_cast<int64_t>(t) * hidden_size);
            const float4 v = reinterpret_cast<const float4*>(src)[i];
            const float w_ir = weights[j] * inv_rms[j];
            acc.x = fmaf(w_ir, v.x, acc.x);
            acc.y = fmaf(w_ir, v.y, acc.y);
            acc.z = fmaf(w_ir, v.z, acc.z);
            acc.w = fmaf(w_ir, v.w, acc.w);
        }
        s_out4[i] = acc;
        out_sq = fmaf(acc.x, acc.x, fmaf(acc.y, acc.y, fmaf(acc.z, acc.z, fmaf(acc.w, acc.w, out_sq))));
    }

    const float out_irms = rsqrtf(block_reduce_sum(out_sq, smem_red) / static_cast<float>(hidden_size) + eps);
    const uint2* w4 = reinterpret_cast<const uint2*>(norm_w);
    uint2* ro4 = reinterpret_cast<uint2*>(out_bf16 + static_cast<int64_t>(t) * hidden_size);
    for (int i = tid; i < h4; i += nthreads) {
        const float4 v = s_out4[i];
        const uint2 wu = w4[i];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wu);
        const float2 wf0 = __bfloat1622float2(wb[0]);
        const float2 wf1 = __bfloat1622float2(wb[1]);
        const __nv_bfloat162 o0 = __float22bfloat162_rn(make_float2(v.x * out_irms * wf0.x, v.y * out_irms * wf0.y));
        const __nv_bfloat162 o1 = __float22bfloat162_rn(make_float2(v.z * out_irms * wf1.x, v.w * out_irms * wf1.y));
        uint2 ou;
        ou.x = *reinterpret_cast<const uint32_t*>(&o0);
        ou.y = *reinterpret_cast<const uint32_t*>(&o1);
        ro4[i] = ou;
    }
}
