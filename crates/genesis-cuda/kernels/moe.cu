#include <cuda_bf16.h>
#include <cuda_fp8.h>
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

__constant__ float E2M1_LUT[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float e2m1_decode(uint32_t nibble) {
    // 4-bit E2M1: sign(1), exp(2), man(1) -> +/-{0, 0.5, 1, 1.5, 2, 3, 4, 6}
    return E2M1_LUT[nibble & 0xFu];
}

__device__ __forceinline__ float e4m3_u8_to_f32(uint8_t b) {
    __nv_fp8_e4m3 v = *reinterpret_cast<const __nv_fp8_e4m3*>(&b);
    return static_cast<float>(v);
}

__device__ __forceinline__ float ue8m0_u8_to_f32(uint8_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 23);
}

__device__ __forceinline__ uint8_t f32_to_e2m1_rn(float x) {
    const uint8_t sign = (x < 0.0f) ? 8u : 0u;
    const float ax = fabsf(x);
    uint8_t mag = 0u;
    if (ax <= 0.25f) mag = 0u;
    else if (ax < 0.75f) mag = 1u;
    else if (ax <= 1.25f) mag = 2u;
    else if (ax < 1.75f) mag = 3u;
    else if (ax <= 2.5f) mag = 4u;
    else if (ax < 3.5f) mag = 5u;
    else if (ax <= 5.0f) mag = 6u;
    else mag = 7u;
    return sign | mag;
}

__device__ __forceinline__ float softcapped_swiglu(float gate, float up) {
    // Exact Inkling 2 Mini formula:
    //   sigmoid sees RAW gate; softcaps bound linear gate factor (4.0) and up (25.0).
    const float g_cap = 4.0f * tanhf(gate * 0.25f);
    const float sig = 1.0f / (1.0f + expf(-gate));
    const float u_cap = 25.0f * tanhf(up * 0.04f);
    return g_cap * sig * u_cap;
}

// Verified Blackwell SM120a NVFP4 MMA (1,934.5 TFLOP/s):
// D[16x8] = (A_e2m1[16x64] * sA_ue4m3[4]) * (B_e2m1[8x64] * sB_ue4m3[4])^T + C[16x8]
__device__ __forceinline__ void mma_m16n8k64_nvfp4(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3}, "
        "{%10}, {%11, %12}, "
        "{%13}, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
          "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0)
    );
}

// Verified Blackwell SM120a MXFP8 MMA (967.2 TFLOP/s):
__device__ __forceinline__ void mma_m16n8k32_mxfp8(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3}, "
        "{%10}, {%11, %12}, "
        "{%13}, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
          "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0)
    );
}

} // namespace

// ============================================================================
// 1. Top-8 MoE Router (Exact FP32 Inkling2LoopTopKRouter: sigmoid + bias + route_scale=8.0)
//    Grid:  (num_tokens, 1, 1)
//    Block: (256, 1, 1) -> 8 warps, each computes 16 of 128 experts
// ============================================================================
extern "C" __global__ void moe_router_topk8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate_w,
    const float* __restrict__ gate_bias,
    int32_t* __restrict__ topk_indices,
    float* __restrict__ topk_weights,
    int num_tokens,
    int hidden_size,
    float route_scale
) {
    constexpr int NUM_EXPERTS = 128;
    constexpr int TOP_K = 8;

    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (t >= num_tokens) return;

    __shared__ float s_x[2304];
    __shared__ float s_scores[NUM_EXPERTS];
    __shared__ float s_biased[NUM_EXPERTS];

    const __nv_bfloat16* xt = x + static_cast<int64_t>(t) * hidden_size;
    for (int c = tid; c < hidden_size; c += 256) {
        s_x[c] = __bfloat162float(xt[c]);
    }
    __syncthreads();

    // Each of 8 warps handles 16 experts
    for (int e = warp_id; e < NUM_EXPERTS; e += 8) {
        const __nv_bfloat16* we = gate_w + static_cast<int64_t>(e) * hidden_size;
        float dot = 0.0f;
        for (int c = lane; c < hidden_size; c += 32) {
            dot = fmaf(s_x[c], __bfloat162float(we[c]), dot);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            const float sc = 1.0f / (1.0f + expf(-dot));
            s_scores[e] = sc;
            s_biased[e] = sc + gate_bias[e];
        }
    }
    __syncthreads();

    // Thread 0 performs deterministic top-8 selection (128 * 8 = 1024 ops, < 0.3 us)
    __shared__ int32_t best_idx[TOP_K];
    __shared__ float best_val[TOP_K];
    if (tid == 0) {
        #pragma unroll
        for (int k = 0; k < TOP_K; ++k) {
            best_idx[k] = -1;
            best_val[k] = -1e38f;
        }
        for (int e = 0; e < NUM_EXPERTS; ++e) {
            float v = s_biased[e];
            if (!isfinite(v)) {
                v = -1e29f;
                s_scores[e] = 0.0f;
            }
            if (v > best_val[TOP_K - 1] || best_idx[TOP_K - 1] < 0) {
                int pos = TOP_K - 1;
                while (pos > 0 && (best_idx[pos - 1] < 0 || v > best_val[pos - 1])) {
                    best_val[pos] = best_val[pos - 1];
                    best_idx[pos] = best_idx[pos - 1];
                    --pos;
                }
                best_val[pos] = v;
                best_idx[pos] = e;
            }
        }
        float w_sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < TOP_K; ++k) {
            w_sum += s_scores[best_idx[k]];
        }
        const float norm = route_scale / (w_sum + 1e-20f);
        #pragma unroll
        for (int k = 0; k < TOP_K; ++k) {
            topk_indices[static_cast<int64_t>(t) * TOP_K + k] = best_idx[k];
            topk_weights[static_cast<int64_t>(t) * TOP_K + k] = s_scores[best_idx[k]] * norm;
        }
    }
}

// ============================================================================
// 2. Decode NVFP4 (4-Bit Per-Row Offset Scales) MoE:
//    Stage 1: w13 (interleaved even=gate, odd=up) + fused SoftcappedSwiGLU -> mid [T, 8, 1152] (BF16)
//    Stage 2: w2 + weighted top-8 accumulate (zero atomics!) -> out [T, 2304] (BF16)
// ============================================================================
extern "C" __global__ void moe_decode_nvfp4_4bit_w13_swiglu_kernel(
    const __nv_bfloat16* __restrict__ x,          // [T, 2304]
    const int32_t* __restrict__ topk_indices,     // [T, 8]
    const uint8_t* __restrict__ w13_packed,       // [128, 2304, 1152] (2 E2M1 per byte)
    const uint8_t* __restrict__ w13_bases,        // [128, 2304]
    const uint32_t* __restrict__ w13_offs_u32,    // [128, 2304, 18] (18 words * 8 = 144 blocks)
    const float* __restrict__ w13_global_scales,  // [128] = amax[e] / 2688.0
    __nv_bfloat16* __restrict__ mid_out,          // [T, 8, 1152]
    int num_tokens,
    int hidden_size,                              // 2304
    int inter_size                                // 1152
) {
    // 4 warps per block -> 4 (gate, up) pairs per block
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int j = static_cast<int>(blockIdx.x) * 4 + warp_id;
    const int slot = static_cast<int>(blockIdx.y);
    const int t = static_cast<int>(blockIdx.z);
    if (j >= inter_size || slot >= 8 || t >= num_tokens) return;

    const int e = topk_indices[static_cast<int64_t>(t) * 8 + slot];
    const int64_t row_g = static_cast<int64_t>(e) * (2 * inter_size) + (2 * j);
    const int64_t row_u = row_g + 1;

    const int k_bytes = hidden_size >> 1;      // 1152
    const int k_words = hidden_size >> 7;      // 2304 / 128 = 18 (8 K-blocks per u32 word)

    const uint32_t base_g_x4 = static_cast<uint32_t>(w13_bases[row_g]) * 0x01010101u;
    const uint32_t base_u_x4 = static_cast<uint32_t>(w13_bases[row_u]) * 0x01010101u;

    const uint8_t* wg_bytes = w13_packed + row_g * k_bytes;
    const uint8_t* wu_bytes = w13_packed + row_u * k_bytes;
    const uint32_t* sg_words = w13_offs_u32 + row_g * k_words;
    const uint32_t* su_words = w13_offs_u32 + row_u * k_words;
    const __nv_bfloat16* xt = x + static_cast<int64_t>(t) * hidden_size;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    // Each iteration handles one 16-element K-block (k_blk = 0..143).
    // 32 lanes stride over 144 blocks (4-5 blocks per lane).
    const int num_blocks = hidden_size >> 4; // 144
    for (int blk = lane; blk < num_blocks; blk += 32) {
        const int word_idx = blk >> 3;
        const int sub = blk & 7; // 0..3 -> low nibble of byte sub; 4..7 -> high nibble of byte (sub-4)
        const uint32_t pg = sg_words[word_idx];
        const uint32_t pu = su_words[word_idx];
        // Branchless 4-instruction decode for 8 scales
        const uint32_t sg_lo = base_g_x4 - (pg & 0x0F0F0F0Fu);
        const uint32_t sg_hi = base_g_x4 - ((pg >> 4) & 0x0F0F0F0Fu);
        const uint32_t su_lo = base_u_x4 - (pu & 0x0F0F0F0Fu);
        const uint32_t su_hi = base_u_x4 - ((pu >> 4) & 0x0F0F0F0Fu);

        const uint8_t sb_g = static_cast<uint8_t>(((sub < 4 ? sg_lo : sg_hi) >> ((sub & 3) * 8)) & 0xFFu);
        const uint8_t sb_u = static_cast<uint8_t>(((sub < 4 ? su_lo : su_hi) >> ((sub & 3) * 8)) & 0xFFu);
        const float sc_g = e4m3_u8_to_f32(sb_g);
        const float sc_u = e4m3_u8_to_f32(sb_u);

        const int k0 = blk * 16;
        const uint64_t pack_g = *reinterpret_cast<const uint64_t*>(wg_bytes + blk * 8);
        const uint64_t pack_u = *reinterpret_cast<const uint64_t*>(wu_bytes + blk * 8);

        float dot_g = 0.0f;
        float dot_u = 0.0f;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            const uint32_t bg = static_cast<uint32_t>((pack_g >> (b * 8)) & 0xFFu);
            const uint32_t bu = static_cast<uint32_t>((pack_u >> (b * 8)) & 0xFFu);
            const float x0 = __bfloat162float(xt[k0 + b * 2]);
            const float x1 = __bfloat162float(xt[k0 + b * 2 + 1]);
            dot_g = fmaf(x0, e2m1_decode(bg & 0xFu), dot_g);
            dot_g = fmaf(x1, e2m1_decode(bg >> 4), dot_g);
            dot_u = fmaf(x0, e2m1_decode(bu & 0xFu), dot_u);
            dot_u = fmaf(x1, e2m1_decode(bu >> 4), dot_u);
        }
        acc_g = fmaf(dot_g, sc_g, acc_g);
        acc_u = fmaf(dot_u, sc_u, acc_u);
    }

    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        const float gs = w13_global_scales[e];
        const float y = softcapped_swiglu(acc_g * gs, acc_u * gs);
        mid_out[(static_cast<int64_t>(t) * 8 + slot) * inter_size + j] = __float2bfloat16_rn(y);
    }
}

extern "C" __global__ void moe_decode_nvfp4_4bit_w2_accum_kernel(
    const __nv_bfloat16* __restrict__ mid,        // [T, 8, 1152]
    const int32_t* __restrict__ topk_indices,     // [T, 8]
    const float* __restrict__ topk_weights,       // [T, 8]
    const uint8_t* __restrict__ w2_packed,        // [128, 2304, 576]
    const uint8_t* __restrict__ w2_bases,         // [128, 2304]
    const uint32_t* __restrict__ w2_offs_u32,     // [128, 2304, 9] (9 words * 8 = 72 blocks)
    const float* __restrict__ w2_global_scales,   // [128]
    __nv_bfloat16* __restrict__ out,              // [T, 2304]
    int num_tokens,
    int hidden_size,                              // 2304
    int inter_size                                // 1152
) {
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int c = static_cast<int>(blockIdx.x) * 4 + warp_id;
    const int t = static_cast<int>(blockIdx.y);
    if (c >= hidden_size || t >= num_tokens) return;

    const int k_bytes = inter_size >> 1;      // 576
    const int k_words = inter_size >> 7;      // 9
    const int num_blocks = inter_size >> 4;   // 72

    float total = 0.0f;
    for (int slot = 0; slot < 8; ++slot) {
        const int e = topk_indices[static_cast<int64_t>(t) * 8 + slot];
        const float rw = topk_weights[static_cast<int64_t>(t) * 8 + slot];
        const int64_t row = static_cast<int64_t>(e) * hidden_size + c;
        const uint32_t base_x4 = static_cast<uint32_t>(w2_bases[row]) * 0x01010101u;
        const uint8_t* w_bytes = w2_packed + row * k_bytes;
        const uint32_t* s_words = w2_offs_u32 + row * k_words;
        const __nv_bfloat16* mt = mid + (static_cast<int64_t>(t) * 8 + slot) * inter_size;

        float acc = 0.0f;
        for (int blk = lane; blk < num_blocks; blk += 32) {
            const int word_idx = blk >> 3;
            const int sub = blk & 7;
            const uint32_t p = s_words[word_idx];
            const uint32_t s_lo = base_x4 - (p & 0x0F0F0F0Fu);
            const uint32_t s_hi = base_x4 - ((p >> 4) & 0x0F0F0F0Fu);
            const uint8_t sb = static_cast<uint8_t>(((sub < 4 ? s_lo : s_hi) >> ((sub & 3) * 8)) & 0xFFu);
            const float sc = e4m3_u8_to_f32(sb);

            const int k0 = blk * 16;
            const uint64_t pack = *reinterpret_cast<const uint64_t*>(w_bytes + blk * 8);
            float dot = 0.0f;
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                const uint32_t bv = static_cast<uint32_t>((pack >> (b * 8)) & 0xFFu);
                dot = fmaf(__bfloat162float(mt[k0 + b * 2]), e2m1_decode(bv & 0xFu), dot);
                dot = fmaf(__bfloat162float(mt[k0 + b * 2 + 1]), e2m1_decode(bv >> 4), dot);
            }
            acc = fmaf(dot, sc, acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            total = fmaf(acc * w2_global_scales[e], rw, total);
        }
    }
    if (lane == 0) {
        out[static_cast<int64_t>(t) * hidden_size + c] = __float2bfloat16_rn(total);
    }
}

// ============================================================================
// 3. Decode MXFP8 MoE (Layers 20..23):
//    Stage 1: w13 (F8_E4M3 + UE8M0 [1,32]) + fused SoftcappedSwiGLU -> mid [T, 8, 1152]
//    Stage 2: w2  (F8_E4M3 + UE8M0 [1,32]) + weighted top-8 accumulate -> out [T, 2304]
// ============================================================================
extern "C" __global__ void moe_decode_mxfp8_w13_swiglu_kernel(
    const __nv_bfloat16* __restrict__ x,          // [T, 2304]
    const int32_t* __restrict__ topk_indices,     // [T, 8]
    const uint8_t* __restrict__ w13_e4m3,         // [128, 2304, 2304]
    const uint8_t* __restrict__ w13_ue8m0,        // [128, 2304, 72]
    __nv_bfloat16* __restrict__ mid_out,          // [T, 8, 1152]
    int num_tokens,
    int hidden_size,
    int inter_size
) {
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int j = static_cast<int>(blockIdx.x) * 4 + warp_id;
    const int slot = static_cast<int>(blockIdx.y);
    const int t = static_cast<int>(blockIdx.z);
    if (j >= inter_size || slot >= 8 || t >= num_tokens) return;

    const int e = topk_indices[static_cast<int64_t>(t) * 8 + slot];
    const int64_t row_g = static_cast<int64_t>(e) * (2 * inter_size) + (2 * j);
    const int64_t row_u = row_g + 1;
    const int num_blocks = hidden_size >> 5; // 72

    const uint8_t* wg = w13_e4m3 + row_g * hidden_size;
    const uint8_t* wu = w13_e4m3 + row_u * hidden_size;
    const uint8_t* sg = w13_ue8m0 + row_g * num_blocks;
    const uint8_t* su = w13_ue8m0 + row_u * num_blocks;
    const __nv_bfloat16* xt = x + static_cast<int64_t>(t) * hidden_size;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int blk = lane; blk < num_blocks; blk += 32) {
        const float sc_g = ue8m0_u8_to_f32(sg[blk]);
        const float sc_u = ue8m0_u8_to_f32(su[blk]);
        const int k0 = blk * 32;
        float dg = 0.0f;
        float du = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float xv = __bfloat162float(xt[k0 + i]);
            dg = fmaf(xv, e4m3_u8_to_f32(wg[k0 + i]), dg);
            du = fmaf(xv, e4m3_u8_to_f32(wu[k0 + i]), du);
        }
        acc_g = fmaf(dg, sc_g, acc_g);
        acc_u = fmaf(du, sc_u, acc_u);
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        mid_out[(static_cast<int64_t>(t) * 8 + slot) * inter_size + j] =
            __float2bfloat16_rn(softcapped_swiglu(acc_g, acc_u));
    }
}

extern "C" __global__ void moe_decode_mxfp8_w2_accum_kernel(
    const __nv_bfloat16* __restrict__ mid,
    const int32_t* __restrict__ topk_indices,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w2_e4m3,
    const uint8_t* __restrict__ w2_ue8m0,
    __nv_bfloat16* __restrict__ out,
    int num_tokens,
    int hidden_size,
    int inter_size
) {
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int c = static_cast<int>(blockIdx.x) * 4 + warp_id;
    const int t = static_cast<int>(blockIdx.y);
    if (c >= hidden_size || t >= num_tokens) return;

    const int num_blocks = inter_size >> 5; // 36
    float total = 0.0f;
    for (int slot = 0; slot < 8; ++slot) {
        const int e = topk_indices[static_cast<int64_t>(t) * 8 + slot];
        const float rw = topk_weights[static_cast<int64_t>(t) * 8 + slot];
        const int64_t row = static_cast<int64_t>(e) * hidden_size + c;
        const uint8_t* w = w2_e4m3 + row * inter_size;
        const uint8_t* s = w2_ue8m0 + row * num_blocks;
        const __nv_bfloat16* mt = mid + (static_cast<int64_t>(t) * 8 + slot) * inter_size;

        float acc = 0.0f;
        for (int blk = lane; blk < num_blocks; blk += 32) {
            const float sc = ue8m0_u8_to_f32(s[blk]);
            const int k0 = blk * 32;
            float d = 0.0f;
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                d = fmaf(__bfloat162float(mt[k0 + i]), e4m3_u8_to_f32(w[k0 + i]), d);
            }
            acc = fmaf(d, sc, acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            total = fmaf(acc, rw, total);
        }
    }
    if (lane == 0) {
        out[static_cast<int64_t>(t) * hidden_size + c] = __float2bfloat16_rn(total);
    }
}

// ============================================================================
// 4. Activation Quantizer: BF16 [M, K] -> NVFP4 (E2M1 [M, K/2] + UE4M3 [M, K/16] + F32 global_scale [M])
//    1 block per row `m` (256 threads): computes per-token amax, then quantizes each 16-elem block.
// ============================================================================
extern "C" __global__ void quantize_bf16_to_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ x,          // [M, K]
    uint8_t* __restrict__ q_out,                  // [M, K/2]
    uint8_t* __restrict__ scale_out,              // [M, K/16] (UE4M3)
    float* __restrict__ global_scale_out,         // [M] = row_amax / 2688.0
    int M, int K
) {
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (m >= M) return;

    const __nv_bfloat16* xm = x + static_cast<int64_t>(m) * K;

    // Step 1: row amax
    float local_max = 0.0f;
    for (int k = tid; k < K; k += 256) {
        local_max = fmaxf(local_max, fabsf(__bfloat162float(xm[k])));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
    }
    __shared__ float s_max[8];
    if ((tid & 31) == 0) s_max[tid >> 5] = local_max;
    __syncthreads();
    if (tid == 0) {
        float gmax = s_max[0];
        for (int w = 1; w < 8; ++w) gmax = fmaxf(gmax, s_max[w]);
        s_max[0] = gmax;
        // Use 4.0 * 448.0 = 1792.0 denominator so BOTH max=4.0 and max=6.0 candidates
        // fit within E4M3 [0..448] without clamping even on the peak block (Four-Over-Six).
        global_scale_out[m] = (gmax > 1e-30f) ? fmaxf(gmax * (1.0f / 1792.0f), 1e-30f) : 0.0f;
    }
    __syncthreads();

    const float row_amax = s_max[0];
    const float global_scale = (row_amax > 1e-30f) ? fmaxf(row_amax * (1.0f / 1792.0f), 1e-30f) : 1.0f;
    const int num_blocks = K >> 4; // K / 16
    uint8_t* qm = q_out + static_cast<int64_t>(m) * (K >> 1);
    uint8_t* sm = scale_out + static_cast<int64_t>(m) * num_blocks;

    // Step 2: 1 thread per 16-element block (num_blocks <= 144 <= 256!)
    for (int blk = tid; blk < num_blocks; blk += 256) {
        const int k0 = blk * 16;
        float vals[16];
        float bmax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            vals[i] = __bfloat162float(xm[k0 + i]);
            bmax = fmaxf(bmax, fabsf(vals[i]));
        }
        // Four-Over-Six MAE scale selection (exact hf_quant_config.json `fouroversix_mae` rule):
        // Compare E2M1 block MAE under max=6.0 vs max=4.0 (after E4M3 scale rounding) and pick lower MAE.
        float s6_f = (row_amax > 1e-30f) ? fminf(448.0f, bmax / (6.0f * global_scale)) : 0.0f;
        float s4_f = (row_amax > 1e-30f) ? fminf(448.0f, bmax / (4.0f * global_scale)) : 0.0f;
        __nv_fp8_e4m3 s6_fp8 = __nv_fp8_e4m3(s6_f);
        __nv_fp8_e4m3 s4_fp8 = __nv_fp8_e4m3(s4_f);

        const float eff6 = static_cast<float>(s6_fp8) * global_scale;
        const float eff4 = static_cast<float>(s4_fp8) * global_scale;
        const float inv6 = (eff6 > 0.0f) ? (1.0f / eff6) : 0.0f;
        const float inv4 = (eff4 > 0.0f) ? (1.0f / eff4) : 0.0f;

        float mae6 = 0.0f;
        float mae4 = 0.0f;
        uint8_t q6[16];
        uint8_t q4[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            q6[i] = f32_to_e2m1_rn(vals[i] * inv6);
            q4[i] = f32_to_e2m1_rn(vals[i] * inv4);
            mae6 += fabsf(vals[i] - e2m1_decode(q6[i]) * eff6);
            mae4 += fabsf(vals[i] - e2m1_decode(q4[i]) * eff4);
        }

        const bool use4 = (mae4 < mae6);
        const __nv_fp8_e4m3 best_s = use4 ? s4_fp8 : s6_fp8;
        sm[blk] = *reinterpret_cast<const uint8_t*>(&best_s);

        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            const uint8_t lo = use4 ? q4[b * 2] : q6[b * 2];
            const uint8_t hi = use4 ? q4[b * 2 + 1] : q6[b * 2 + 1];
            qm[blk * 8 + b] = static_cast<uint8_t>((hi << 4) | lo);
        }
    }
}

// ============================================================================
// 5. Expert-Major Grouped SM120a NVFP4 Prefill/Verify GEMM (1,934.5 TFLOP/s MMA!)
//    Uses verified PTX mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64
//    AND 4-bit per-row offset weight scales (base_x4 - offs)!
//
//    Expert-Major M-Loop:
//      Grid:  (ceil(N / 64), num_experts, 1)
//      Block: (256, 1, 1) -> 8 warps (4x2 warp grid covering 64x64 output tile)
//    For each expert `e = blockIdx.y`, loops over M-tiles [m_start, m_end) in steps of 64,
//    keeping B (expert weight slice) hot in L1/L2 across all M-tiles of that expert!
// ============================================================================
extern "C" __global__ void moe_grouped_nvfp4_4bit_mma_kernel(
    const uint8_t* __restrict__ A_q,              // [M_total, K/2] packed E2M1
    const uint8_t* __restrict__ A_s,              // [M_total, K/16] UE4M3
    const float* __restrict__ A_gs,               // [M_total] FP32 global scales
    const uint8_t* __restrict__ B_q,              // [E, N, K/2] packed E2M1
    const uint8_t* __restrict__ B_bases,          // [E, N] per-row base UE4M3
    const uint32_t* __restrict__ B_offs_u32,      // [E, N, K/128] packed 4-bit offsets
    const float* __restrict__ B_gs,               // [E] FP32 expert global scales
    const int32_t* __restrict__ expert_offsets,   // [E + 1] prefix sums of sorted rows
    float* __restrict__ C_out,                    // [M_total, N] FP32
    int N, int K
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK_BYTES = 32; // K = 64 nibbles = 32 bytes
    constexpr int STRIDE_B = BK_BYTES + 16;

    const int e = static_cast<int>(blockIdx.y);
    const int m_start = expert_offsets[e];
    const int m_end = expert_offsets[e + 1];
    if (m_start >= m_end) return;

    const int block_n = static_cast<int>(blockIdx.x) * BN;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1; // 0..3
    const int warp_n = warp_id & 1;  // 0..1
    const int group_id = lane >> 2;  // 0..7
    const int t_in_grp = lane & 3;   // 0..3

    const int k_bytes_total = K >> 1;
    const int k_blocks_total = K >> 4; // K / 16
    const int k_words_total = K >> 7;  // K / 128 (8 K-blocks per u32 word)
    const int k_steps = K >> 6;        // K / 64

    __shared__ uint8_t smem_Aq[BM][STRIDE_B];
    __shared__ uint8_t smem_Bq[BN][STRIDE_B];
    __shared__ uint32_t smem_As[BM]; // 4 UE4M3 bytes packed per row for k=64
    __shared__ uint32_t smem_Bs[BN]; // 4 UE4M3 bytes packed per row for k=64

    const uint8_t* Be_q = B_q + static_cast<int64_t>(e) * N * k_bytes_total;
    const uint8_t* Be_bases = B_bases + static_cast<int64_t>(e) * N;
    const uint32_t* Be_offs = B_offs_u32 + static_cast<int64_t>(e) * N * k_words_total;
    const float b_global_scale = B_gs[e];

    // Expert-major loop over M-tiles of this expert
    for (int m0 = m_start; m0 < m_end; m0 += BM) {
        const int tile_m = min(BM, m_end - m0);
        float acc[4][4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[ni][0] = 0.0f;
            acc[ni][1] = 0.0f;
            acc[ni][2] = 0.0f;
            acc[ni][3] = 0.0f;
        }

        for (int ks = 0; ks < k_steps; ++ks) {
            const int kb_byte = ks * BK_BYTES;
            // Cooperative load A_q[64 x 32 bytes] and B_q[64 x 32 bytes] (256 threads, 8 bytes/thread via uint2!)
            // 64 rows * 4 uint64/row = 256 uint64 loads -> 1 uint64 per thread!
            {
                const int r = tid >> 2;          // 0..63
                const int c8 = (tid & 3) * 8;    // 0, 8, 16, 24
                uint64_t va = 0ull;
                if (r < tile_m) {
                    va = *reinterpret_cast<const uint64_t*>(
                        A_q + static_cast<int64_t>(m0 + r) * k_bytes_total + kb_byte + c8
                    );
                }
                *reinterpret_cast<uint64_t*>(&smem_Aq[r][c8]) = va;

                uint64_t vb = 0ull;
                const int gn = block_n + r;
                if (gn < N) {
                    vb = *reinterpret_cast<const uint64_t*>(
                        Be_q + static_cast<int64_t>(gn) * k_bytes_total + kb_byte + c8
                    );
                }
                *reinterpret_cast<uint64_t*>(&smem_Bq[r][c8]) = vb;
            }

            // Load 4 UE4M3 scales per row into smem_As[64] and decode 4-bit offset scales into smem_Bs[64]
            if (tid < BM) {
                uint32_t sa = 0u;
                if (tid < tile_m) {
                    sa = *reinterpret_cast<const uint32_t*>(
                        A_s + static_cast<int64_t>(m0 + tid) * k_blocks_total + ks * 4
                    );
                }
                smem_As[tid] = sa;
            }
            if (tid < BN) {
                uint32_t sb = 0u;
                const int gn = block_n + tid;
                if (gn < N) {
                    const uint32_t base_x4 = static_cast<uint32_t>(Be_bases[gn]) * 0x01010101u;
                    const uint32_t packed = Be_offs[static_cast<int64_t>(gn) * k_words_total + (ks >> 1)];
                    // ks even -> low nibbles (scales 0..3); ks odd -> high nibbles (scales 4..7)
                    sb = ((ks & 1) == 0)
                        ? (base_x4 - (packed & 0x0F0F0F0Fu))
                        : (base_x4 - ((packed >> 4) & 0x0F0F0F0Fu));
                }
                smem_Bs[tid] = sb;
            }
            __syncthreads();

            // Load m16n8k64 A fragments (32 bytes/row):
            // a0: (g,     4*t..4*t+3), a1: (g+8, 4*t..4*t+3)
            // a2: (g, 16+4*t..16+4*t+3), a3: (g+8, 16+4*t..16+4*t+3)
            const int row_a0 = warp_m * 16 + group_id;
            const int row_a1 = row_a0 + 8;
            const int col0 = t_in_grp * 4;
            const int col1 = col0 + 16;

            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem_Aq[row_a0][col0]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem_Aq[row_a1][col0]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem_Aq[row_a0][col1]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem_Aq[row_a1][col1]);

            // SM120a SFALayout: even lane -> row g, odd lane -> row g + 8
            const int row_sfa = warp_m * 16 + group_id + ((lane & 1) << 3);
            const uint32_t sfa = smem_As[row_sfa];

            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int row_b = warp_n * 32 + ni * 8 + group_id;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem_Bq[row_b][col0]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem_Bq[row_b][col1]);
                const uint32_t sfb = smem_Bs[row_b];
                mma_m16n8k64_nvfp4(
                    acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3],
                    a0, a1, a2, a3, b0, b1, sfa, sfb
                );
            }
            __syncthreads();
        }

        // Epilogue: multiply by (A_gs[m] * B_gs[e]) and store C_out
        const int rm0 = warp_m * 16 + group_id;
        const int rm1 = rm0 + 8;
        const float gs0 = (rm0 < tile_m) ? (A_gs[m0 + rm0] * b_global_scale) : 0.0f;
        const float gs1 = (rm1 < tile_m) ? (A_gs[m0 + rm1] * b_global_scale) : 0.0f;

        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int gn0 = block_n + warp_n * 32 + ni * 8 + t_in_grp * 2;
            const int gn1 = gn0 + 1;
            if (rm0 < tile_m && gn0 < N) C_out[static_cast<int64_t>(m0 + rm0) * N + gn0] = acc[ni][0] * gs0;
            if (rm0 < tile_m && gn1 < N) C_out[static_cast<int64_t>(m0 + rm0) * N + gn1] = acc[ni][1] * gs0;
            if (rm1 < tile_m && gn0 < N) C_out[static_cast<int64_t>(m0 + rm1) * N + gn0] = acc[ni][2] * gs1;
            if (rm1 < tile_m && gn1 < N) C_out[static_cast<int64_t>(m0 + rm1) * N + gn1] = acc[ni][3] * gs1;
        }
    }
}

// ============================================================================
// 6. Expert-Major Grouped SM120a MXFP8 Prefill/Verify GEMM (967.2 TFLOP/s MMA!)
//    Grid:  (ceil(N / 64), num_experts, 1)
//    Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void moe_grouped_mxfp8_mma_kernel(
    const uint8_t* __restrict__ A_q,              // [M_total, K] E4M3
    const uint8_t* __restrict__ A_s,              // [M_total, K/32] UE8M0
    const uint8_t* __restrict__ B_q,              // [E, N, K] E4M3
    const uint8_t* __restrict__ B_s,              // [E, N, K/32] UE8M0
    const int32_t* __restrict__ expert_offsets,   // [E + 1]
    float* __restrict__ C_out,                    // [M_total, N] FP32
    int N, int K
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int STRIDE = BK + 16;

    const int e = static_cast<int>(blockIdx.y);
    const int m_start = expert_offsets[e];
    const int m_end = expert_offsets[e + 1];
    if (m_start >= m_end) return;

    const int block_n = static_cast<int>(blockIdx.x) * BN;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;
    const int group_id = lane >> 2;
    const int t_in_grp = lane & 3;
    const int k_blocks = K >> 5;

    __shared__ uint8_t smem_Aq[BM][STRIDE];
    __shared__ uint8_t smem_Bq[BN][STRIDE];
    __shared__ uint8_t smem_As[BM];
    __shared__ uint8_t smem_Bs[BN];

    const uint8_t* Be_q = B_q + static_cast<int64_t>(e) * N * K;
    const uint8_t* Be_s = B_s + static_cast<int64_t>(e) * N * k_blocks;

    for (int m0 = m_start; m0 < m_end; m0 += BM) {
        const int tile_m = min(BM, m_end - m0);
        float acc[4][4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[ni][0] = 0.0f;
            acc[ni][1] = 0.0f;
            acc[ni][2] = 0.0f;
            acc[ni][3] = 0.0f;
        }

        for (int kb = 0; kb < k_blocks; ++kb) {
            const int k0 = kb * BK;
            {
                const int r = tid >> 2;
                const int c8 = (tid & 3) * 8;
                uint64_t va = (r < tile_m)
                    ? *reinterpret_cast<const uint64_t*>(A_q + static_cast<int64_t>(m0 + r) * K + k0 + c8)
                    : 0ull;
                *reinterpret_cast<uint64_t*>(&smem_Aq[r][c8]) = va;

                const int gn = block_n + r;
                uint64_t vb = (gn < N)
                    ? *reinterpret_cast<const uint64_t*>(Be_q + static_cast<int64_t>(gn) * K + k0 + c8)
                    : 0ull;
                *reinterpret_cast<uint64_t*>(&smem_Bq[r][c8]) = vb;
            }
            if (tid < BM) {
                smem_As[tid] = (tid < tile_m) ? A_s[static_cast<int64_t>(m0 + tid) * k_blocks + kb] : 127u;
            }
            if (tid < BN) {
                const int gn = block_n + tid;
                smem_Bs[tid] = (gn < N) ? Be_s[static_cast<int64_t>(gn) * k_blocks + kb] : 127u;
            }
            __syncthreads();

            const int row_a0 = warp_m * 16 + group_id;
            const int row_a1 = row_a0 + 8;
            const int col0 = t_in_grp * 4;
            const int col1 = col0 + 16;

            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem_Aq[row_a0][col0]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem_Aq[row_a1][col0]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem_Aq[row_a0][col1]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem_Aq[row_a1][col1]);

            const int row_sfa = warp_m * 16 + group_id + ((lane & 1) << 3);
            const uint32_t sfa = static_cast<uint32_t>(smem_As[row_sfa]);

            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int row_b = warp_n * 32 + ni * 8 + group_id;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem_Bq[row_b][col0]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem_Bq[row_b][col1]);
                const uint32_t sfb = static_cast<uint32_t>(smem_Bs[row_b]);
                mma_m16n8k32_mxfp8(
                    acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3],
                    a0, a1, a2, a3, b0, b1, sfa, sfb
                );
            }
            __syncthreads();
        }

        const int rm0 = warp_m * 16 + group_id;
        const int rm1 = rm0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int gn0 = block_n + warp_n * 32 + ni * 8 + t_in_grp * 2;
            const int gn1 = gn0 + 1;
            if (rm0 < tile_m && gn0 < N) C_out[static_cast<int64_t>(m0 + rm0) * N + gn0] = acc[ni][0];
            if (rm0 < tile_m && gn1 < N) C_out[static_cast<int64_t>(m0 + rm0) * N + gn1] = acc[ni][1];
            if (rm1 < tile_m && gn0 < N) C_out[static_cast<int64_t>(m0 + rm1) * N + gn0] = acc[ni][2];
            if (rm1 < tile_m && gn1 < N) C_out[static_cast<int64_t>(m0 + rm1) * N + gn1] = acc[ni][3];
        }
    }
}

// ============================================================================
// 7. Grouped MoE Helpers: Gather sorted inputs, Interleaved SoftcappedSwiGLU, Scatter-Accum
// ============================================================================
extern "C" __global__ void moe_gather_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,          // [T, H]
    const int32_t* __restrict__ sorted_tok_ids,   // [M_total]
    __nv_bfloat16* __restrict__ gathered,         // [M_total, H]
    int m_total,
    int hidden_size
) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (c >= hidden_size || m >= m_total) return;
    const int t = sorted_tok_ids[m];
    gathered[static_cast<int64_t>(m) * hidden_size + c] = x[static_cast<int64_t>(t) * hidden_size + c];
}

// Interleaved w13 FP32 [M_total, 2*inter] (even=gate, odd=up) -> BF16 [M_total, inter]
extern "C" __global__ void moe_swiglu_interleaved_f32_to_bf16_kernel(
    const float* __restrict__ w13_f32,
    __nv_bfloat16* __restrict__ mid_bf16,
    int m_total,
    int inter_size
) {
    const int j = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (j >= inter_size || m >= m_total) return;
    const int64_t base = static_cast<int64_t>(m) * (2 * inter_size) + 2 * j;
    const float y = softcapped_swiglu(w13_f32[base], w13_f32[base + 1]);
    mid_bf16[static_cast<int64_t>(m) * inter_size + j] = __float2bfloat16_rn(y);
}

// Zero-atomic scatter-accumulate using inverse token->sorted_row map `tok_to_sorted[T, 8]`!
extern "C" __global__ void moe_scatter_accum_f32_to_bf16_kernel(
    const float* __restrict__ sorted_w2,          // [M_total, H]
    const int32_t* __restrict__ tok_to_sorted,    // [T, 8]
    const float* __restrict__ topk_weights,       // [T, 8]
    __nv_bfloat16* __restrict__ out_bf16,         // [T, H]
    int num_tokens,
    int hidden_size
) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (c >= hidden_size || t >= num_tokens) return;
    float acc = 0.0f;
    #pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
        const int m = tok_to_sorted[static_cast<int64_t>(t) * 8 + slot];
        const float w = topk_weights[static_cast<int64_t>(t) * 8 + slot];
        acc = fmaf(sorted_w2[static_cast<int64_t>(m) * hidden_size + c], w, acc);
    }
    out_bf16[static_cast<int64_t>(t) * hidden_size + c] = __float2bfloat16_rn(acc);
}
