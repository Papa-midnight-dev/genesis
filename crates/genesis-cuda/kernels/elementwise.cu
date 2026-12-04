#include <cuda_bf16.h>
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
    if (lane == 0) smem[warp_id] = val;
    __syncthreads();
    float total = 0.0f;
    if (warp_id == 0) {
        total = (lane < num_warps) ? smem[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    return smem[0];
}

} // namespace

// Embedding lookup + embed_norm (RMSNorm) -> FP32 [T, H].
// Grid:  (num_tokens, 1, 1)
// Block: (256, 1, 1)
extern "C" __global__ void embed_norm_lookup_f32_kernel(
    const uint32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ embed_table,
    const __nv_bfloat16* __restrict__ embed_norm_w,
    float* __restrict__ out_f32,
    int num_tokens,
    int hidden_size,
    float eps
) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int nthreads = static_cast<int>(blockDim.x);
    if (t >= num_tokens) return;

    const uint32_t tok = token_ids[t];
    const __nv_bfloat16* emb = embed_table + static_cast<int64_t>(tok) * hidden_size;
    float* dst = out_f32 + static_cast<int64_t>(t) * hidden_size;

    __shared__ float smem[32];
    float sum_sq = 0.0f;
    for (int c = tid; c < hidden_size; c += nthreads) {
        const float v = __bfloat162float(emb[c]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    const float inv_rms = rsqrtf(block_reduce_sum(sum_sq, smem) / static_cast<float>(hidden_size) + eps);
    for (int c = tid; c < hidden_size; c += nthreads) {
        const float v = __bfloat162float(emb[c]) * inv_rms * __bfloat162float(embed_norm_w[c]);
        // Round through BF16 to match HF `self.embed_tokens(input_ids)` BF16 output stored into FP32 residual
        dst[c] = __bfloat162float(__float2bfloat16_rn(v));
    }
}

// Residual add: out_f32[i] = a_f32[i] + bf16(b_bf16[i])
extern "C" __global__ void add_f32_bf16_kernel(
    const float* __restrict__ a_f32,
    const __nv_bfloat16* __restrict__ b_bf16,
    float* __restrict__ out_f32,
    int64_t n
) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        out_f32[i] = a_f32[i] + __bfloat162float(b_bf16[i]);
    }
}

extern "C" __global__ void bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ dst,
    int64_t n
) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __bfloat162float(src[i]);
    }
}

// Softcap in-place: x[i] = cap * tanhf(x[i] / cap)
extern "C" __global__ void softcap_f32_inplace_kernel(
    float* __restrict__ x,
    int64_t n,
    float cap
) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = cap * tanhf(x[i] / cap);
    }
}

// Gated attention output mul: out[i] = attn_out[i] * sigmoid(gate[i]) (BF16 -> BF16, FP32 math)
extern "C" __global__ void gated_attn_mul_bf16_kernel(
    const __nv_bfloat16* __restrict__ attn_out,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int64_t n
) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float a = __bfloat162float(attn_out[i]);
        const float g = __bfloat162float(gate[i]);
        const float sig = 1.0f / (1.0f + expf(-g));
        out[i] = __float2bfloat16_rn(a * sig);
    }
}

// Per-head Scaled L2 Clip + optional LogScale (for Q [T, 24, 128] and R [T, 24, 16]).
// Exact Inkling 2 Mini math:
//   v = x[t, h, d] * scale[h, d]
//   v = v * min(1.0, threshold / (||v||_2 + 1e-6))
//   if apply_log_scale:
//     v = bf16_round(v) * (1.0 + alpha * log(max((pos_id + 1) / n_floor, 1.0)))
// Grid:  (num_heads, num_tokens, 1)
// Block: (128, 1, 1)  (covers head_dim <= 128)
extern "C" __global__ void scaled_l2_clip_logscale_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ scale,
    const int32_t* __restrict__ pos_ids,
    int num_tokens,
    int num_heads,
    int head_dim,
    float threshold,
    int apply_log_scale,
    float log_alpha,
    float log_n_floor
) {
    const int h = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (h >= num_heads || t >= num_tokens) return;

    __shared__ float smem[32];
    const int64_t idx = (static_cast<int64_t>(t) * num_heads + h) * head_dim + d;

    float v = 0.0f;
    if (d < head_dim) {
        v = __bfloat162float(x[idx]) * __bfloat162float(scale[h * head_dim + d]);
    }
    const float sum_sq = block_reduce_sum(v * v, smem);
    const float norm = sqrtf(sum_sq);
    const float clip_factor = fminf(1.0f, threshold / (norm + 1e-6f));

    if (d < head_dim) {
        float y = v * clip_factor;
        if (apply_log_scale) {
            y = __bfloat162float(__float2bfloat16_rn(y));
            const float pos = static_cast<float>(pos_ids[t] + 1);
            const float ratio = fmaxf(pos / log_n_floor, 1.0f);
            const float tau = 1.0f + log_alpha * logf(ratio);
            y *= tau;
        }
        x[idx] = __float2bfloat16_rn(y);
    }
}

// Per-head Unscaled L2 Clip (for K [T, 8, 128], threshold = 22.627417).
// Grid:  (num_heads, num_tokens, 1)
// Block: (128, 1, 1)
extern "C" __global__ void l2_clip_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    int num_tokens,
    int num_heads,
    int head_dim,
    float threshold
) {
    const int h = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (h >= num_heads || t >= num_tokens) return;

    __shared__ float smem[32];
    const int64_t idx = (static_cast<int64_t>(t) * num_heads + h) * head_dim + d;
    const float v = (d < head_dim) ? __bfloat162float(x[idx]) : 0.0f;
    const float norm = sqrtf(block_reduce_sum(v * v, smem));
    const float factor = fminf(1.0f, threshold / (norm + 1e-6f));
    if (d < head_dim) {
        x[idx] = __float2bfloat16_rn(v * factor);
    }
}

// Per-head Unweighted RMSNorm (for V [T, 8, 128], use_value_norm_no_gamma = true, eps = 1e-6).
// Grid:  (num_heads, num_tokens, 1)
// Block: (128, 1, 1)
extern "C" __global__ void rmsnorm_no_gamma_head_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    int num_tokens,
    int num_heads,
    int head_dim,
    float eps
) {
    const int h = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (h >= num_heads || t >= num_tokens) return;

    __shared__ float smem[32];
    const int64_t idx = (static_cast<int64_t>(t) * num_heads + h) * head_dim + d;
    const float v = (d < head_dim) ? __bfloat162float(x[idx]) : 0.0f;
    const float inv_rms = rsqrtf(block_reduce_sum(v * v, smem) / static_cast<float>(head_dim) + eps);
    if (d < head_dim) {
        x[idx] = __float2bfloat16_rn(v * inv_rms);
    }
}

// Fast zero-SMEM, zero-syncthreads warp-per-head (D=128) & half-warp-per-head (D=16) kernels!
//   D == 128: 1 warp (32 thr) x 4 BF16 (uint2) = 128 elems/head; 8 heads/CTA (256 thr).
//   D == 16:  16 thr x 1 BF16 = 16 elems/head; 16 heads/CTA (256 thr).
extern "C" __global__ void scaled_l2_clip_logscale_fast_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ scale,
    const int32_t* __restrict__ pos_ids,
    int num_tokens,
    int num_heads,
    int head_dim,
    float threshold,
    int apply_log_scale,
    float log_alpha,
    float log_n_floor
) {
    const int tid_g = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int total_heads = num_tokens * num_heads;

    if (head_dim == 128) {
        const int h_g = tid_g >> 5;
        const int lane = tid_g & 31;
        if (h_g >= total_heads) return;
        const int t = h_g / num_heads;
        const int h = h_g - t * num_heads;
        const int d4 = lane << 2;

        const int64_t base = static_cast<int64_t>(h_g) * 128 + d4;
        const uint2 xu = *reinterpret_cast<const uint2*>(x + base);
        const uint2 su = *reinterpret_cast<const uint2*>(scale + h * 128 + d4);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xu);
        const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&su);
        const float2 x0 = __bfloat1622float2(xb[0]);
        const float2 x1 = __bfloat1622float2(xb[1]);
        const float2 s0 = __bfloat1622float2(sb[0]);
        const float2 s1 = __bfloat1622float2(sb[1]);

        const float v0 = x0.x * s0.x;
        const float v1 = x0.y * s0.y;
        const float v2 = x1.x * s1.x;
        const float v3 = x1.y * s1.y;
        float sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3)));
        sq = warp_reduce_sum(sq);
        const float cf = fminf(1.0f, threshold / (sqrtf(sq) + 1e-6f));

        float y0 = v0 * cf;
        float y1 = v1 * cf;
        float y2 = v2 * cf;
        float y3 = v3 * cf;
        if (apply_log_scale) {
            const float pos = static_cast<float>(pos_ids[t] + 1);
            const float tau = 1.0f + log_alpha * logf(fmaxf(pos / log_n_floor, 1.0f));
            y0 = __bfloat162float(__float2bfloat16_rn(y0)) * tau;
            y1 = __bfloat162float(__float2bfloat16_rn(y1)) * tau;
            y2 = __bfloat162float(__float2bfloat16_rn(y2)) * tau;
            y3 = __bfloat162float(__float2bfloat16_rn(y3)) * tau;
        }
        const __nv_bfloat162 o0 = __float22bfloat162_rn(make_float2(y0, y1));
        const __nv_bfloat162 o1 = __float22bfloat162_rn(make_float2(y2, y3));
        uint2 ou;
        ou.x = *reinterpret_cast<const uint32_t*>(&o0);
        ou.y = *reinterpret_cast<const uint32_t*>(&o1);
        *reinterpret_cast<uint2*>(x + base) = ou;
    } else if (head_dim == 16) {
        const int h_g = tid_g >> 4;
        const int d = tid_g & 15;
        if (h_g >= total_heads) return;
        const int t = h_g / num_heads;
        const int h = h_g - t * num_heads;
        const int64_t idx = static_cast<int64_t>(h_g) * 16 + d;

        const float v = __bfloat162float(x[idx]) * __bfloat162float(scale[h * 16 + d]);
        float sq = v * v;
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 2);
        sq += __shfl_xor_sync(0xffffffffu, sq, 1);
        const float cf = fminf(1.0f, threshold / (sqrtf(sq) + 1e-6f));

        float y = v * cf;
        if (apply_log_scale) {
            const float pos = static_cast<float>(pos_ids[t] + 1);
            const float tau = 1.0f + log_alpha * logf(fmaxf(pos / log_n_floor, 1.0f));
            y = __bfloat162float(__float2bfloat16_rn(y)) * tau;
        }
        x[idx] = __float2bfloat16_rn(y);
    }
}
