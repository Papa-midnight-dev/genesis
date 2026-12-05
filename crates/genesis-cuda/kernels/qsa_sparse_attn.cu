// ============================================================================
// Qwen4-GENESIS — QSA (Qwen Sparse Attention) Kernels (sm_120a, RTX 5090)
// ============================================================================
// Clean-sheet implementation of Qwen4 QSA (10 full_attention layers + MTP):
//   - 16 Q heads / 2 KV heads (GQA 8:1), head_dim = 256, scale = 1/16
//   - Interleaved q_proj [T, 16, 512] -> [q(256) | gate(256)] (zero-copy)
//   - Gemma offset (1+w) q_norm[256] / k_norm[256] / q_layernorm[128] / k_layernorm[128]
//   - FP64 range-reduced partial RoPE-64 (theta = 1e7, 1M context phase-exact)
//   - Transactional 3-slot tail_raw_k (SGLang #46125 immune)
//   - Zero-sort 3-level SMEM radix histogram Top-512 Indexer (< 16 KiB SMEM,
//     exact 32-bit FP32 threshold + deterministic lowest-block-ID tie break,
//     ascending bitonic sort of 512 winners)
//   - Multi-dtype KV cache:
//       mode 0: BF16 [2, max_seq, 256] (512 B/head/tok)
//       mode 1: FP8 E4M3 + per-16 BF16 scale (288 B/head/tok)
//       mode 2: Native Qwen4 fp4_e4m3_block16 (128B nibbles + 16B E4M3 scale = 144 B/head/tok)
//   - Coherent loads on mutable KV/indexer/scratch, homogeneous clusterDim=(1,1,1) PDL.
// ============================================================================

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

namespace {

__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Exact FP64 inv_freq[j] = 1.0 / pow(1e7, (2.0 * j) / 64.0) for j in 0..31.
// Computed once at compile time so 1M-context RoPE has zero FP64 pow() overhead.
__constant__ double QSA_ROPE_INV_FREQ[32] = {
    1.000000000000000000e+00, 6.042963902381328311e-01, 3.651741272548376912e-01, 2.206734069084589624e-01,
    1.333521432163324041e-01, 8.058421877614818873e-02, 4.869675251658630789e-02, 2.942727176209281762e-02,
    1.778279410038922801e-02, 1.074607828321317471e-02, 6.493816315762113479e-03, 3.924189758484535432e-03,
    2.371373705661655249e-03, 1.433012570236962724e-03, 8.659643233600653520e-04, 5.232991146814946493e-04,
    3.162277660168379332e-04, 1.910952974970440615e-04, 1.154781984689458152e-04, 6.978305848598663890e-05,
    4.216965034285822592e-05, 2.548296747979346583e-05, 1.539926526059491982e-05, 9.305720409296989620e-06,
    5.623413251903490804e-06, 3.398208328942559017e-06, 2.053525026457146121e-06, 1.240937760751719528e-06,
    7.498942093324558266e-07, 4.531583637600818007e-07, 2.738419634264361369e-07, 1.654817099943181506e-07
};

__device__ __forceinline__ void qsa_rope_cos_sin_fp64(int pos, int j, float& c, float& s) {
    constexpr double TWO_PI = 6.28318530717958647692528676655904523536;
    double angle = fmod(static_cast<double>(pos) * QSA_ROPE_INV_FREQ[j], TWO_PI);
    sincosf(static_cast<float>(angle), &s, &c);
}

__device__ __forceinline__ float e4m3_byte_to_f32(uint8_t b) {
    uint16_t packed = static_cast<uint16_t>(b);
    uint32_t h2;
    asm("{ cvt.rn.f16x2.e4m3x2 %0, %1; }\n" : "=r"(h2) : "h"(packed));
    __half2 hh = *reinterpret_cast<const __half2*>(&h2);
    return __half2float(__low2half(hh));
}

__device__ __forceinline__ __half2 e2m1x2_to_f16x2(uint8_t byte_val) {
    uint16_t two_bytes = static_cast<uint16_t>(byte_val);
    uint32_t h0;
    asm("{ .reg .b8 __t0, __t1;\n"
        "  mov.b16 {__t0, __t1}, %1;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, __t0; }\n"
        : "=r"(h0) : "h"(two_bytes));
    return *reinterpret_cast<const __half2*>(&h0);
}

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2_rn(float lo, float hi) {
    uint16_t out;
    // PTX: cvt.rn.satfinite.e4m3x2.f32 d, a, b -> b in low byte, a in high byte
    asm("{ cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2; }\n" : "=h"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ uint8_t f32_to_e4m3_rn(float x) {
    return static_cast<uint8_t>(f32x2_to_e4m3x2_rn(x, 0.0f) & 0xFFu);
}

// Exact IEEE round-to-nearest-even FP32 -> E2M1 nibble (bit3=sign, bits2..0=mag idx).
// Representable magnitudes: 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0
// Midpoints (ties round to even idx):
//   0.25 -> 0 (even)
//   0.75 -> 2 (even, 1.0)
//   1.25 -> 2 (even, 1.0)
//   1.75 -> 4 (even, 2.0)
//   2.50 -> 4 (even, 2.0)
//   3.50 -> 6 (even, 4.0)
//   5.00 -> 6 (even, 4.0)
__device__ __forceinline__ uint8_t f32_to_e2m1_nibble(float x) {
    uint8_t sign = (x < 0.0f) ? 8u : 0u;
    float ax = fabsf(x);
    uint8_t idx;
    if (ax <= 0.25f) {
        idx = 0u;
    } else if (ax < 0.75f) {
        idx = 1u;
    } else if (ax <= 1.25f) {
        idx = 2u;
    } else if (ax < 1.75f) {
        idx = 3u;
    } else if (ax <= 2.5f) {
        idx = 4u;
    } else if (ax < 3.5f) {
        idx = 5u;
    } else if (ax <= 5.0f) {
        idx = 6u;
    } else {
        idx = 7u;
    }
    return sign | idx;
}

__device__ __forceinline__ float qsa_ue8m0_to_f32(uint8_t s) {
    return __uint_as_float(static_cast<uint32_t>(s) << 23);
}

__device__ __forceinline__ void qsa_compute_ue8m0(float amax, uint8_t& ue8m0, float& inv_scale) {
    ue8m0 = 127u;
    inv_scale = 1.0f;
    if (amax > 0.0f) {
        const float needed = amax * (1.0f / 448.0f);
        const uint32_t bits = __float_as_uint(needed);
        int exp_unbiased = static_cast<int>((bits >> 23) & 0xFF) - 127;
        if ((bits & 0x7FFFFFu) != 0) exp_unbiased += 1;
        int biased = exp_unbiased + 127;
        if (biased < 1) biased = 1;
        if (biased > 254) biased = 254;
        ue8m0 = static_cast<uint8_t>(biased);
        inv_scale = __uint_as_float(static_cast<uint32_t>(254 - biased) << 23);
    }
}

// Store 128-dim compressed indexer key s_vec[128] into either BF16 (k_bar_s == nullptr)
// or MXFP8 E4M3 + UE8M0 per-32 (k_bar_s != nullptr) using 128 threads (1 warp = 1 32-elem block!).
__device__ __forceinline__ void qsa_store_kbar_128(
    const float* s_vec,
    void* k_bar_data,
    uint8_t* k_bar_s,
    int b,
    int tid
) {
    if (k_bar_s != nullptr) {
        const float v = s_vec[tid];
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        uint8_t ue8m0;
        float inv_sc;
        qsa_compute_ue8m0(amax, ue8m0, inv_sc);
        reinterpret_cast<uint8_t*>(k_bar_data)[static_cast<int64_t>(b) * 128 + tid] = f32_to_e4m3_rn(v * inv_sc);
        if ((tid & 31) == 0) {
            k_bar_s[static_cast<int64_t>(b) * 4 + (tid >> 5)] = ue8m0;
        }
    } else {
        reinterpret_cast<__nv_bfloat16*>(k_bar_data)[static_cast<int64_t>(b) * 128 + tid] = __float2bfloat16(s_vec[tid]);
    }
}

__device__ __forceinline__ void qsa_mma_m16n8k32_mxfp8(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
          "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0)
    );
}

__device__ __forceinline__ void qsa_mma_m16n8k16_bf16_f32(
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

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float subwarp8_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4, 8));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2, 8));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1, 8));
    return v;
}

// Store 256 FP32 values (in smem[256], 128 threads, 2 elems/thread) to KV cache slot (kv_h, pos).
// kv_mode:
//   0: BF16          -> data: [2, max_seq, 256] bf16 (512 B/head/tok), scale: unused
//   1: FP8+BF16scale -> data: [2, max_seq, 256] u8   (256 B/head/tok), scale: [2, max_seq, 16] bf16 (32 B)
//   2: FP4_E4M3_b16  -> data: [2, max_seq, 128] u8   (128 B/head/tok), scale: [2, max_seq, 16] u8   (16 B)
__device__ __forceinline__ void store_kv_256(
    const float* __restrict__ smem,
    void* __restrict__ cache_data,
    void* __restrict__ cache_scale,
    int kv_h,
    int pos,
    int max_seq,
    int kv_mode,
    int tid
) {
    const int64_t slot = static_cast<int64_t>(kv_h) * max_seq + pos;
    const int c0 = tid * 2;
    const float v0 = smem[c0];
    const float v1 = smem[c0 + 1];

    if (kv_mode == 0) {
        __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(cache_data) + slot * 256;
        dst[c0]     = __float2bfloat16(v0);
        dst[c0 + 1] = __float2bfloat16(v1);
    } else if (kv_mode == 1) {
        float amax = subwarp8_reduce_max(fmaxf(fabsf(v0), fabsf(v1)));
        float sc_f = (amax > 0.0f) ? (amax / 448.0f) : 0.0f;
        __nv_bfloat16 sc_bf = __float2bfloat16(sc_f);
        float sc_q = __bfloat162float(sc_bf);
        float inv_sc = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
        uint16_t packed = f32x2_to_e4m3x2_rn(v0 * inv_sc, v1 * inv_sc);
        uint16_t* dst = reinterpret_cast<uint16_t*>(cache_data) + slot * 128;
        dst[tid] = packed;
        if ((tid & 7) == 0) {
            __nv_bfloat16* sdst = reinterpret_cast<__nv_bfloat16*>(cache_scale) + slot * 16;
            sdst[tid >> 3] = sc_bf;
        }
    } else {
        // Native Qwen4 fp4_e4m3_block16: per-16 E4M3 scale, E2M1 nibbles (lo=even, hi=odd), no global scale
        float amax = subwarp8_reduce_max(fmaxf(fabsf(v0), fabsf(v1)));
        float sc_f = (amax > 0.0f) ? fminf(amax / 6.0f, 448.0f) : 0.0f;
        uint8_t sc_b = f32_to_e4m3_rn(sc_f);
        float sc_q = e4m3_byte_to_f32(sc_b);
        float inv_sc = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
        uint8_t n0 = f32_to_e2m1_nibble(v0 * inv_sc);
        uint8_t n1 = f32_to_e2m1_nibble(v1 * inv_sc);
        uint8_t* dst = reinterpret_cast<uint8_t*>(cache_data) + slot * 128;
        dst[tid] = static_cast<uint8_t>(n0 | (n1 << 4));
        if ((tid & 7) == 0) {
            uint8_t* sdst = reinterpret_cast<uint8_t*>(cache_scale) + slot * 16;
            sdst[tid >> 3] = sc_b;
        }
    }
}

// Cooperatively load & dequantize 1 KV token (256 dims) into smem[256] using 256 threads (1 elem/thread).
__device__ __forceinline__ void load_kv_256_to_smem(
    const void* cache_data,
    const void* cache_scale,
    int kv_h,
    int pos,
    int max_seq,
    int kv_mode,
    int tid,
    float* __restrict__ smem_dst
) {
    const int64_t slot = static_cast<int64_t>(kv_h) * max_seq + pos;
    if (kv_mode == 0) {
        const __nv_bfloat16* src = reinterpret_cast<const __nv_bfloat16*>(cache_data) + slot * 256;
        smem_dst[tid] = __bfloat162float(src[tid]);
    } else if (kv_mode == 1) {
        const uint8_t* src = reinterpret_cast<const uint8_t*>(cache_data) + slot * 256;
        const __nv_bfloat16* ssrc = reinterpret_cast<const __nv_bfloat16*>(cache_scale) + slot * 16;
        float sc = __bfloat162float(ssrc[tid >> 4]);
        smem_dst[tid] = e4m3_byte_to_f32(src[tid]) * sc;
    } else {
        // Native fp4_e4m3_block16: tid < 128 unpacks 2 elements each -> 256 elems!
        if (tid < 128) {
            const uint8_t* src = reinterpret_cast<const uint8_t*>(cache_data) + slot * 128;
            const uint8_t* ssrc = reinterpret_cast<const uint8_t*>(cache_scale) + slot * 16;
            float sc = e4m3_byte_to_f32(ssrc[tid >> 3]);
            __half2 h2 = e2m1x2_to_f16x2(src[tid]);
            smem_dst[tid * 2]     = __half2float(__low2half(h2)) * sc;
            smem_dst[tid * 2 + 1] = __half2float(__high2half(h2)) * sc;
        }
    }
}

// Cooperatively load & dequantize 4 contiguous KV tokens (1 full QSA block) into s_k[4][256] & s_v[4][256]
// using 256 threads with 128-bit uint4 vectorized loads (zero scalar byte loads!).
__device__ __forceinline__ void load_kv_4tok_to_smem(
    const void* k_data,
    const void* k_scale,
    const void* v_data,
    const void* v_scale,
    int kv_h,
    int base_tok,
    int max_seq,
    int kv_mode,
    int tid,
    float s_k[4][256],
    float s_v[4][256]
) {
    const int64_t slot0 = static_cast<int64_t>(kv_h) * max_seq + base_tok;
    if (kv_mode == 2) {
        // Native fp4_e4m3_block16: 4 tokens = 512 B nibbles (128 uint32) + 64 B scales!
        // ALL 256 threads active: 0..127 unpack K (4 B = 8 FP4/thr), 128..255 unpack V (4 B = 8 FP4/thr) -> 4x faster!
        const bool is_v = (tid >= 128);
        const int lt = tid & 127;              // 0..127 -> 32 threads per token, 4 bytes (8 FP4 vals) per thread!
        const int tk = lt >> 5;                // 0..3
        const int seg = lt & 31;               // 0..31 -> 8 elems (seg >> 1 = 16-elem scale block 0..15!)
        const uint32_t wd = *reinterpret_cast<const uint32_t*>(
            reinterpret_cast<const uint8_t*>(is_v ? v_data : k_data) + (slot0 + tk) * 128 + seg * 4
        );
        const uint8_t sc_b = *(reinterpret_cast<const uint8_t*>(is_v ? v_scale : k_scale) + (slot0 + tk) * 16 + (seg >> 1));
        const float sc = e4m3_byte_to_f32(sc_b);
        float* dst = (is_v ? s_v[tk] : s_k[tk]) + seg * 8;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            __half2 h2 = e2m1x2_to_f16x2(static_cast<uint8_t>((wd >> (b * 8)) & 0xFFu));
            float2 f2 = __half22float2(h2);
            dst[b * 2]     = f2.x * sc;
            dst[b * 2 + 1] = f2.y * sc;
        }
    } else if (kv_mode == 1) {
        // FP8 + per-16 BF16 scale: 4 tokens = 1024 B (64 uint4)
        // Warps 0..1 (tid 0..63) load K; Warps 2..3 (tid 64..127) load V IN PARALLEL!
        if (tid < 128) {
            const bool is_v = (tid >= 64);
            const int lt = tid & 63;           // 16 threads per token -> 16 bytes (16 FP8 vals) per thread!
            const int tk = lt >> 4;            // 0..3
            const int blk = lt & 15;           // 0..15 (exact 16-elem scale block!)
            const uint4* src_u4 = reinterpret_cast<const uint4*>(
                reinterpret_cast<const uint8_t*>(is_v ? v_data : k_data) + (slot0 + tk) * 256
            );
            const __nv_bfloat16* ssrc = reinterpret_cast<const __nv_bfloat16*>(is_v ? v_scale : k_scale) + (slot0 + tk) * 16;
            const uint4 raw = src_u4[blk];
            const float sc = __bfloat162float(ssrc[blk]);
            float* dst = (is_v ? s_v[tk] : s_k[tk]) + blk * 16;
            const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t wd = words[w];
                uint32_t h_lo, h_hi;
                asm("{ cvt.rn.f16x2.e4m3x2 %0, %1; }\n" : "=r"(h_lo) : "h"(static_cast<uint16_t>(wd & 0xFFFFu)));
                asm("{ cvt.rn.f16x2.e4m3x2 %0, %1; }\n" : "=r"(h_hi) : "h"(static_cast<uint16_t>(wd >> 16)));
                float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h_lo));
                float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h_hi));
                dst[w * 4 + 0] = f0.x * sc;
                dst[w * 4 + 1] = f0.y * sc;
                dst[w * 4 + 2] = f1.x * sc;
                dst[w * 4 + 3] = f1.y * sc;
            }
        }
    } else {
        // BF16: 4 tokens = 2048 B (128 uint4)
        // Threads 0..127 load K; Threads 128..255 load V IN PARALLEL!
        const bool is_v = (tid >= 128);
        const int lt = tid & 127;              // 32 threads per token -> 1 uint4 (8 BF16 vals) per thread!
        const int tk = lt >> 5;                // 0..3
        const int seg = lt & 31;               // 0..31 -> 8 elems
        const uint4* src_u4 = reinterpret_cast<const uint4*>(
            reinterpret_cast<const __nv_bfloat16*>(is_v ? v_data : k_data) + (slot0 + tk) * 256
        );
        const uint4 raw = src_u4[seg];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float* dst = (is_v ? s_v[tk] : s_k[tk]) + seg * 8;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f2 = __bfloat1622float2(b2[i]);
            dst[i * 2]     = f2.x;
            dst[i * 2 + 1] = f2.y;
        }
    }
}

} // namespace

// ============================================================================
// Kernel 1: qsa_qk_norm_rope_kv_write_kernel
// ============================================================================
// Grid:  (20, T, 1)  -- 0..15: Q heads, 16..17: K heads, 18..19: V heads
// Block: (128, 1, 1) -- 2 elements per thread across d = 256
// Zero-copy interleaved q_proj_buf [T, 16, 512]: reads [0..255], leaves gate [256..511] untouched.
// ============================================================================
extern "C" __global__ void __launch_bounds__(128) qsa_qk_norm_rope_kv_write_kernel(
    const __nv_bfloat16* q_proj_buf,                // [T, q_row_stride] (default 8192; 9856 fused)
    const __nv_bfloat16* k_proj_buf,                // [T, kv_row_stride] (default 512; 9856 fused)
    const __nv_bfloat16* v_proj_buf,                // [T, kv_row_stride] (default 512; 9856 fused)
    const __nv_bfloat16* __restrict__ q_norm_w,     // [256] Gemma (1+w)
    const __nv_bfloat16* __restrict__ k_norm_w,     // [256] Gemma (1+w)
    __nv_bfloat16* q_out,                           // [T, 16, 256]
    void* k_cache_data,
    void* k_cache_scale,
    void* v_cache_data,
    void* v_cache_scale,
    const int* start_pos_ptr,                       // optional device ptr for graphed decode
    int start_pos_scalar,
    int max_seq,
    int kv_mode,
    float eps,
    int use_pdl,
    int q_row_stride,
    int kv_row_stride
) {
    (void)use_pdl;
    pdl_wait();
    pdl_launch_dependents();

    const int head_slot = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int start_pos = start_pos_ptr ? *start_pos_ptr : start_pos_scalar;
    const int pos = start_pos + t;
    const int q_str  = (q_row_stride > 0) ? q_row_stride : 8192;
    const int kv_str = (kv_row_stride > 0) ? kv_row_stride : 512;

    __shared__ float s_vec[256];
    __shared__ float s_warp_sq[4];

    const int c0 = tid * 2;
    const int c1 = c0 + 1;

    if (head_slot >= 18) {
        // V head: no norm, no RoPE -> write directly to V cache
        const int kv_h = head_slot - 18;
        const __nv_bfloat16* v_in = v_proj_buf + static_cast<int64_t>(t) * kv_str + kv_h * 256;
        s_vec[c0] = __bfloat162float(v_in[c0]);
        s_vec[c1] = __bfloat162float(v_in[c1]);
        __syncthreads();
        store_kv_256(s_vec, v_cache_data, v_cache_scale, kv_h, pos, max_seq, kv_mode, tid);
        __syncthreads();
        return;
    }

    const bool is_q = (head_slot < 16);
    const __nv_bfloat16* src;
    const __nv_bfloat16* nw;
    if (is_q) {
        src = q_proj_buf + static_cast<int64_t>(t) * q_str + head_slot * 512;
        nw = q_norm_w;
    } else {
        const int kv_h = head_slot - 16;
        src = k_proj_buf + static_cast<int64_t>(t) * kv_str + kv_h * 256;
        nw = k_norm_w;
    }

    float x0 = __bfloat162float(src[c0]);
    float x1 = __bfloat162float(src[c1]);
    float sq = x0 * x0 + x1 * x1;
    sq = warp_reduce_sum(sq);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) s_warp_sq[warp] = sq;
    __syncthreads();

    float total_sq = s_warp_sq[0] + s_warp_sq[1] + s_warp_sq[2] + s_warp_sq[3];
    float inv_rms = rsqrtf(total_sq * (1.0f / 256.0f) + eps);

    // Match PyTorch rmsnorm_gemma: FP32 norm * (1 + w) -> BF16
    float w0 = 1.0f + __bfloat162float(nw[c0]);
    float w1 = 1.0f + __bfloat162float(nw[c1]);
    float y0 = __bfloat162float(__float2bfloat16(x0 * inv_rms * w0));
    float y1 = __bfloat162float(__float2bfloat16(x1 * inv_rms * w1));
    s_vec[c0] = y0;
    s_vec[c1] = y1;
    __syncthreads();

    // FP64 range-reduced partial RoPE-64 on channels [0..63]
    if (tid < 32) {
        float c_r, s_r;
        qsa_rope_cos_sin_fp64(pos, tid, c_r, s_r);
        // Match PyTorch bf16 cos/sin casting precision (tiny diff, negligible, keep FP32 here for 1M exactness)
        float a = s_vec[tid];
        float b = s_vec[tid + 32];
        float r0 = a * c_r - b * s_r;
        float r1 = b * c_r + a * s_r;
        s_vec[tid]      = r0;
        s_vec[tid + 32] = r1;
    }
    __syncthreads();

    if (is_q) {
        __nv_bfloat16* dst = q_out + (static_cast<int64_t>(t) * 16 + head_slot) * 256;
        dst[c0] = __float2bfloat16(s_vec[c0]);
        dst[c1] = __float2bfloat16(s_vec[c1]);
    } else {
        const int kv_h = head_slot - 16;
        store_kv_256(s_vec, k_cache_data, k_cache_scale, kv_h, pos, max_seq, kv_mode, tid);
    }

    __syncthreads();
}

// ============================================================================
// Kernel 2: qsa_indexer_update_and_compress_kernel
// ============================================================================
// Transactional (SGLang #46125 immune):
//   - Reads tail_raw_k[0..rem0-1] READ-ONLY (never mutates tail_raw_k!)
//   - Writes compressed k_bar ONLY at b >= b0 = start_pos / 4
//   - Computes normalized + FP64-RoPEd iq_out[T, 4, 128]
// Grid:  (4 + max_new_blocks_grid, T_or_1, 1) -> simpler:
//   Let's split Grid.x into:
//     blockIdx.x < 4 * T: indexer Q head (t = blockIdx.x / 4, h = blockIdx.x % 4)
//     blockIdx.x >= 4 * T: compressed block nb = blockIdx.x - 4 * T (for nb < n_new_blocks)
//   Since rem0 <= 3, n_new_blocks <= (3 + T) / 4 <= T.
//   So launching Grid = (4 * T + (T + 3) / 4 + 1, 1, 1), Block = (128, 1, 1) covers ALL
//   indexer Q heads AND ALL newly completed 4-token blocks in ONE single kernel launch!
// ============================================================================
extern "C" __global__ void __launch_bounds__(128) qsa_indexer_update_and_compress_kernel(
    const __nv_bfloat16* index_qk_buf,              // [T, idx_row_stride] (default 640; 9856 fused)
    const __nv_bfloat16* __restrict__ q_ln_w,       // [128] Gemma (1+w)
    const __nv_bfloat16* __restrict__ k_ln_w,       // [128] Gemma (1+w)
    const __nv_bfloat16* tail_raw_k,                // [3, 128] READ-ONLY
    __nv_bfloat16* iq_out,                          // [T, 4, 128]
    void* k_bar_cache,                              // [max_blocks, 128] BF16 (if k_bar_s==0) or E4M3 (if k_bar_s!=0)
    uint8_t* k_bar_s,                               // optional [max_blocks, 4] UE8M0
    const int* start_pos_ptr,
    int start_pos_scalar,
    int T,
    float eps,
    int use_pdl,
    int idx_row_stride,
    __nv_bfloat16* save_idx_qk_opt                  // optional [T, 640] saves raw k at +512 for lazy commit!
) {
    (void)use_pdl;
    pdl_wait();
    pdl_launch_dependents();

    const int bid = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int start_pos = start_pos_ptr ? *start_pos_ptr : start_pos_scalar;
    const int rem0 = start_pos & 3;
    const int b0 = start_pos >> 2;
    const int n_new_blocks = (rem0 + T) >> 2;
    const int idx_str = (idx_row_stride > 0) ? idx_row_stride : 640;

    __shared__ float s_vec[128];
    __shared__ float s_warp_sq[4];

    const int q_ctas = 4 * T;
    if (bid < q_ctas) {
        const int t = bid >> 2;
        const int h = bid & 3;
        const int pos = start_pos + t;
        if (h == 0 && save_idx_qk_opt != nullptr) {
            save_idx_qk_opt[static_cast<int64_t>(t) * 640 + 512 + tid] =
                index_qk_buf[static_cast<int64_t>(t) * idx_str + 512 + tid];
        }
        float x = __bfloat162float(index_qk_buf[static_cast<int64_t>(t) * idx_str + h * 128 + tid]);
        float sq = warp_reduce_sum(x * x);
        if ((tid & 31) == 0) s_warp_sq[tid >> 5] = sq;
        __syncthreads();
        float inv_rms = rsqrtf((s_warp_sq[0] + s_warp_sq[1] + s_warp_sq[2] + s_warp_sq[3]) * (1.0f / 128.0f) + eps);
        float y = __bfloat162float(__float2bfloat16(x * inv_rms * (1.0f + __bfloat162float(q_ln_w[tid]))));
        s_vec[tid] = y;
        __syncthreads();
        if (tid < 32) {
            float c_r, s_r;
            qsa_rope_cos_sin_fp64(pos, tid, c_r, s_r);
            float a = s_vec[tid];
            float b = s_vec[tid + 32];
            s_vec[tid]      = a * c_r - b * s_r;
            s_vec[tid + 32] = b * c_r + a * s_r;
        }
        __syncthreads();
        iq_out[(static_cast<int64_t>(t) * 4 + h) * 128 + tid] = __float2bfloat16(s_vec[tid]);
    } else {
        const int nb = bid - q_ctas;
        if (nb < n_new_blocks) {
            const int b = b0 + nb;
            const int base_v = nb * 4;
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int v_idx = base_v + k;
                __nv_bfloat16 raw_val = (v_idx < rem0)
                    ? tail_raw_k[v_idx * 128 + tid]
                    : index_qk_buf[static_cast<int64_t>(v_idx - rem0) * idx_str + 512 + tid];
                sum += __bfloat162float(raw_val);
            }
            // Exact spec: FP32 mean -> BF16 -> Gemma (1+w) k_layernorm -> FP64 RoPE at pos = 4*b
            float m_bf = __bfloat162float(__float2bfloat16(sum * 0.25f));
            float sq = warp_reduce_sum(m_bf * m_bf);
            if ((tid & 31) == 0) s_warp_sq[tid >> 5] = sq;
            __syncthreads();
            float inv_rms = rsqrtf((s_warp_sq[0] + s_warp_sq[1] + s_warp_sq[2] + s_warp_sq[3]) * (1.0f / 128.0f) + eps);
            float y = __bfloat162float(__float2bfloat16(m_bf * inv_rms * (1.0f + __bfloat162float(k_ln_w[tid]))));
            s_vec[tid] = y;
            __syncthreads();
            if (tid < 32) {
                float c_r, s_r;
                qsa_rope_cos_sin_fp64(b * 4, tid, c_r, s_r);
                float a = s_vec[tid];
                float b_v = s_vec[tid + 32];
                s_vec[tid]      = a * c_r - b_v * s_r;
                s_vec[tid + 32] = b_v * c_r + a * s_r;
            }
            __syncthreads();
            qsa_store_kbar_128(s_vec, k_bar_cache, k_bar_s, b, tid);
        }
    }

}

// ============================================================================
// Kernel 3: qsa_indexer_commit_tail_kernel
// ============================================================================
// Transactional commit of pending tail_raw_k[0..2] AFTER n_acc tokens are accepted.
// Safe even when n_acc < 3 (stages into registers before writing back to tail_raw_k).
// Grid: (1, 1, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(128) qsa_indexer_commit_tail_kernel(
    const __nv_bfloat16* index_qk_buf,              // [W, 640]
    __nv_bfloat16* tail_raw_k,                      // [3, 128]
    const int* start_pos_ptr,
    int start_pos_scalar,
    const int* n_acc_ptr,
    int n_acc_scalar,
    int use_pdl
) {
    (void)use_pdl;
    pdl_wait();
    pdl_launch_dependents();

    const int tid = static_cast<int>(threadIdx.x);
    const int start_pos = start_pos_ptr ? *start_pos_ptr : start_pos_scalar;
    const int n_acc = n_acc_ptr ? *n_acc_ptr : n_acc_scalar;
    if (n_acc <= 0) {
        return;
    }
    const int rem0 = start_pos & 3;
    const int total = rem0 + n_acc;
    const int new_rem = total & 3;
    const int base_v = total - new_rem;

    __nv_bfloat16 staged[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        if (k < new_rem) {
            int v_idx = base_v + k;
            staged[k] = (v_idx < rem0)
                ? tail_raw_k[v_idx * 128 + tid]
                : index_qk_buf[static_cast<int64_t>(v_idx - rem0) * 640 + 512 + tid];
        }
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        if (k < new_rem) {
            tail_raw_k[k * 128 + tid] = staged[k];
        }
    }

}

// ============================================================================
// Kernel 4A: qsa_indexer_topk_stage1_kernel
// ============================================================================
// Computes indexer scores s_{t,b} = (1/sqrt(128)) * sum_{h=0..3} ReLU(q_h · k_bar_b)
// and builds 11-bit IEEE-754 FP32 top-bit histogram in SMEM (8 KiB) -> global_hist[T, 2048].
// Short-circuits immediately when N_comp <= 512!
// Grid:  (num_tiles, T, 1)   (e.g., num_tiles = 68 for T=1)
// Block: (256, 1, 1)         (8 warps, each warp scores 1 compressed block per iter)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) qsa_indexer_topk_stage1_kernel(
    const __nv_bfloat16* iq_buf,                    // [T, 4, 128]
    const void* k_bar_cache,                        // [max_blocks, 128] BF16 or E4M3
    const uint8_t* k_bar_s,                         // optional [max_blocks, 4] UE8M0
    float* scores_out,                              // [T, scores_stride]
    uint32_t* global_hist,                          // [T, 2048] (must be zero-initialized)
    const int* start_pos_ptr,
    int start_pos_scalar,
    int scores_stride,
    int use_pdl
) {
    (void)use_pdl;
    pdl_wait();
    pdl_launch_dependents();

    const int t = static_cast<int>(blockIdx.y);
    const int start_pos = start_pos_ptr ? *start_pos_ptr : start_pos_scalar;
    const int vis = start_pos + t + 1;
    const int n_comp = vis >> 2;
    if (n_comp <= 512) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_q[4][128];     // 2 KiB
    __shared__ uint32_t s_hist[2048]; // 8 KiB

    // Load 4 indexer Q heads into SMEM (512 floats, 2 per thread)
    const __nv_bfloat16* iq_t = iq_buf + static_cast<int64_t>(t) * 512;
    s_q[tid >> 7][tid & 127] = __bfloat162float(iq_t[tid]);
    s_q[(tid + 256) >> 7][(tid + 256) & 127] = __bfloat162float(iq_t[tid + 256]);

    // Zero SMEM histogram
    #pragma unroll
    for (int i = tid; i < 2048; i += 256) {
        s_hist[i] = 0u;
    }
    __syncthreads();

    const float inv_sqrt128 = 0.08838834764831845f;
    float* sc_t = scores_out + static_cast<int64_t>(t) * scores_stride;

    const int b_start = static_cast<int>(blockIdx.x) * 8 + warp;
    const int b_step = static_cast<int>(gridDim.x) * 8;
    const int c0 = lane * 4;

    for (int b = b_start; b < n_comp; b += b_step) {
        float k0, k1, k2, k3;
        if (k_bar_s != nullptr) {
            // Coherent 32-bit load of 4 E4M3 bytes (128 B/warp = 1 single cache line -> 2x faster at 1M!)
            const uint32_t raw = *reinterpret_cast<const uint32_t*>(
                reinterpret_cast<const uint8_t*>(k_bar_cache) + static_cast<int64_t>(b) * 128 + c0
            );
            const float sc = qsa_ue8m0_to_f32(k_bar_s[static_cast<int64_t>(b) * 4 + (lane >> 3)]);
            uint32_t h_lo, h_hi;
            asm("{ cvt.rn.f16x2.e4m3x2 %0, %1; }\n" : "=r"(h_lo) : "h"(static_cast<uint16_t>(raw & 0xFFFFu)));
            asm("{ cvt.rn.f16x2.e4m3x2 %0, %1; }\n" : "=r"(h_hi) : "h"(static_cast<uint16_t>(raw >> 16)));
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h_lo));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h_hi));
            k0 = f0.x * sc; k1 = f0.y * sc; k2 = f1.x * sc; k3 = f1.y * sc;
        } else {
            const uint64_t raw = *reinterpret_cast<const uint64_t*>(
                reinterpret_cast<const __nv_bfloat16*>(k_bar_cache) + static_cast<int64_t>(b) * 128 + c0
            );
            __nv_bfloat162 b01 = *reinterpret_cast<const __nv_bfloat162*>(&raw);
            uint32_t hi32 = static_cast<uint32_t>(raw >> 32);
            __nv_bfloat162 b23 = *reinterpret_cast<const __nv_bfloat162*>(&hi32);
            k0 = __bfloat162float(b01.x);
            k1 = __bfloat162float(b01.y);
            k2 = __bfloat162float(b23.x);
            k3 = __bfloat162float(b23.y);
        }

        float d0 = s_q[0][c0] * k0 + s_q[0][c0 + 1] * k1 + s_q[0][c0 + 2] * k2 + s_q[0][c0 + 3] * k3;
        float d1 = s_q[1][c0] * k0 + s_q[1][c0 + 1] * k1 + s_q[1][c0 + 2] * k2 + s_q[1][c0 + 3] * k3;
        float d2 = s_q[2][c0] * k0 + s_q[2][c0 + 1] * k1 + s_q[2][c0 + 2] * k2 + s_q[2][c0 + 3] * k3;
        float d3 = s_q[3][c0] * k0 + s_q[3][c0 + 1] * k1 + s_q[3][c0 + 2] * k2 + s_q[3][c0 + 3] * k3;

        d0 = warp_reduce_sum(d0);
        d1 = warp_reduce_sum(d1);
        d2 = warp_reduce_sum(d2);
        d3 = warp_reduce_sum(d3);

        if (lane == 0) {
            float score = (fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f)) * inv_sqrt128;
            if (!(score >= 0.0f)) score = 0.0f; // guard NaN / -0.0
            sc_t[b] = score;
            uint32_t bits = __float_as_uint(score);
            uint32_t bin = (bits >> 20) & 0x7FFu;
            atomicAdd(&s_hist[bin], 1u);
        }
    }
    __syncthreads();

    uint32_t* g_hist_t = global_hist + static_cast<int64_t>(t) * 2048;
    #pragma unroll
    for (int i = tid; i < 2048; i += 256) {
        uint32_t c = s_hist[i];
        if (c != 0u) {
            atomicAdd(&g_hist_t[i], c);
        }
    }

    __syncthreads();
}

// ============================================================================
// Kernel 4B: qsa_indexer_topk_stage2_kernel
// ============================================================================
// Exact 3-level SMEM radix selection (11 + 10 + 10 = 31 non-sign IEEE-754 FP32 bits)
// with deterministic lowest-block-ID tie break + ascending 512-element bitonic sort!
// Total SMEM: 8 KiB (hist) + 2 KiB (winners) + 2 KiB (prefix) = 12 KiB (< 36 KiB).
// Grid:  (1, T, 1)
// Block: (512, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(512) qsa_indexer_topk_stage2_kernel(
    const float* scores_in,                         // [T, scores_stride]
    uint32_t* global_hist,                          // [T, 2048] (reset to 0 inside kernel!)
    int* selected_blocks,                           // [T, 512]
    int* num_selected,                              // [T]
    const int* start_pos_ptr,
    int start_pos_scalar,
    int scores_stride,
    int use_pdl
) {
    (void)use_pdl;
    pdl_wait();
    pdl_launch_dependents();

    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int start_pos = start_pos_ptr ? *start_pos_ptr : start_pos_scalar;
    const int vis = start_pos + t + 1;
    const int n_comp = vis >> 2;

    int* dst_blocks = selected_blocks + static_cast<int64_t>(t) * 512;

    if (n_comp <= 512) {
        if (tid < n_comp) dst_blocks[tid] = tid;
        if (tid == 0) num_selected[t] = n_comp;
        __syncthreads();
        return;
    }

    __shared__ uint32_t s_hist[2048];
    __shared__ int s_winners[512];
    __shared__ uint32_t s_scan[512];
    __shared__ uint32_t s_shared_meta[8];
    // s_shared_meta:
    //   [0] = bin1_star (11-bit)
    //   [1] = bin2_star (10-bit)
    //   [2] = bin3_star (10-bit)
    //   [3] = exact_thresh_bits
    //   [4] = winner_count
    //   [5] = gt_count_level1
    //   [6] = gt_count_level2

    uint32_t* g_hist_t = global_hist + static_cast<int64_t>(t) * 2048;
    const float* sc_t = scores_in + static_cast<int64_t>(t) * scores_stride;

    // Load global_hist and immediately clear it so next step requires zero memset
    #pragma unroll
    for (int i = tid; i < 2048; i += 512) {
        s_hist[i] = g_hist_t[i];
        g_hist_t[i] = 0u;
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    // Helper lambda: 512-thread parallel descending histogram threshold finder (16x faster than 1-thread loop!)
    auto find_thresh_desc = [&](int n_bins, uint32_t target, int out_bin_slot, int out_gt_slot) {
        const int bpt = n_bins >> 9; // 4 for 2048, 2 for 1024
        const int b_top = (n_bins - 1) - tid * bpt;
        uint32_t my_sum = 0u;
        for (int j = 0; j < bpt; ++j) {
            my_sum += s_hist[b_top - j];
        }
        uint32_t w_incl = my_sum;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t up = __shfl_up_sync(0xFFFFFFFFu, w_incl, off);
            if (lane_id >= off) w_incl += up;
        }
        uint32_t w_excl = w_incl - my_sum;
        if (lane_id == 31) s_scan[warp_id] = w_incl;
        __syncthreads();
        if (tid == 0) {
            uint32_t acc = 0u;
            #pragma unroll
            for (int w = 0; w < 16; ++w) {
                uint32_t c = s_scan[w];
                s_scan[w] = acc;
                acc += c;
            }
        }
        __syncthreads();
        uint32_t g_excl = s_scan[warp_id] + w_excl;
        uint32_t g_incl = s_scan[warp_id] + w_incl;
        if (g_excl < target && g_incl >= target) {
            uint32_t a = g_excl;
            for (int j = 0; j < bpt; ++j) {
                uint32_t c = s_hist[b_top - j];
                if (a + c >= target) {
                    s_shared_meta[out_bin_slot] = static_cast<uint32_t>(b_top - j);
                    s_shared_meta[out_gt_slot] = a;
                    break;
                }
                a += c;
            }
        }
        __syncthreads();
    };

    if (tid == 0) s_shared_meta[4] = 0u;

    // Level 1: Find 11-bit bin1_star (bits 30..20) in parallel
    find_thresh_desc(2048, 512u, 0, 5);

    const uint32_t bin1_star = s_shared_meta[0];
    const uint32_t need_l2 = 512u - s_shared_meta[5];

    // Level 2: 10-bit histogram over bits [19..10] for scores with (bits >> 20) == bin1_star
    #pragma unroll
    for (int i = tid; i < 1024; i += 512) {
        s_hist[i] = 0u;
    }
    __syncthreads();

    for (int b = tid; b < n_comp; b += 512) {
        uint32_t bits = __float_as_uint(sc_t[b]);
        if (((bits >> 20) & 0x7FFu) == bin1_star) {
            uint32_t sub = (bits >> 10) & 0x3FFu;
            atomicAdd(&s_hist[sub], 1u);
        }
    }
    __syncthreads();

    find_thresh_desc(1024, need_l2, 1, 6);

    const uint32_t bin2_star = s_shared_meta[1];
    const uint32_t need_l3 = need_l2 - s_shared_meta[6];
    const uint32_t prefix21 = (bin1_star << 10) | bin2_star;

    // Level 3: 10-bit histogram over bits [9..0] for scores matching prefix21
    #pragma unroll
    for (int i = tid; i < 1024; i += 512) {
        s_hist[i] = 0u;
    }
    __syncthreads();

    for (int b = tid; b < n_comp; b += 512) {
        uint32_t bits = __float_as_uint(sc_t[b]);
        if (((bits >> 10) & 0x1FFFFFu) == prefix21) {
            uint32_t sub = bits & 0x3FFu;
            atomicAdd(&s_hist[sub], 1u);
        }
    }
    __syncthreads();

    find_thresh_desc(1024, need_l3, 2, 7);

    const uint32_t exact_thresh = (bin1_star << 20) | (bin2_star << 10) | s_shared_meta[2];

    // Pass A: Collect all strictly greater blocks (bits > exact_thresh) — guaranteed < 512
    for (int b = tid; b < n_comp; b += 512) {
        uint32_t bits = __float_as_uint(sc_t[b]);
        if (bits > exact_thresh) {
            uint32_t idx = atomicAdd(&s_shared_meta[4], 1u);
            if (idx < 512u) s_winners[idx] = b;
        }
    }
    __syncthreads();

    // Pass B: Deterministic lowest-block-ID tie-break for bits == exact_thresh
    // Fast 1-barrier warp-ballot + 16-warp prefix sum
    for (int chunk_base = 0; chunk_base < n_comp; chunk_base += 512) {
        uint32_t cur_cnt = s_shared_meta[4];
        if (cur_cnt >= 512u) break;

        int b = chunk_base + tid;
        int match = (b < n_comp && __float_as_uint(sc_t[b]) == exact_thresh) ? 1 : 0;
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, match);
        uint32_t lane_rank = __popc(mask & ((1u << lane_id) - 1u));
        if (lane_id == 0) {
            s_scan[warp_id] = __popc(mask);
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t acc = 0u;
            #pragma unroll
            for (int w = 0; w < 16; ++w) {
                uint32_t c = s_scan[w];
                s_scan[w] = acc;
                acc += c;
            }
            uint32_t next_cnt = cur_cnt + acc;
            s_shared_meta[4] = (next_cnt > 512u) ? 512u : next_cnt;
        }
        __syncthreads();

        if (match) {
            uint32_t dst_idx = cur_cnt + s_scan[warp_id] + lane_rank;
            if (dst_idx < 512u) {
                s_winners[dst_idx] = b;
            }
        }
        __syncthreads();
    }

    // 512-element warp-shuffle + SMEM bitonic sort (only 10 barriers instead of 45!)
    int val = s_winners[tid];
    // Stages k = 2..32 run 100% in registers via warp shuffles (0 barriers!)
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool asc = ((tid & k) == 0);
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            int other = __shfl_xor_sync(0xFFFFFFFFu, val, j);
            bool want_max = (((tid & j) != 0) == asc);
            val = want_max ? max(val, other) : min(val, other);
        }
    }
    // Stages k = 64..512: cross-warp j >= 32 via SMEM, intra-warp j = 16..1 in registers!
    for (int k = 64; k <= 512; k <<= 1) {
        const bool asc = ((tid & k) == 0);
        for (int j = k >> 1; j >= 32; j >>= 1) {
            s_winners[tid] = val;
            __syncthreads();
            int other = s_winners[tid ^ j];
            bool want_max = (((tid & j) != 0) == asc);
            val = want_max ? max(val, other) : min(val, other);
            __syncthreads();
        }
        #pragma unroll
        for (int j = 16; j > 0; j >>= 1) {
            int other = __shfl_xor_sync(0xFFFFFFFFu, val, j);
            bool want_max = (((tid & j) != 0) == asc);
            val = want_max ? max(val, other) : min(val, other);
        }
    }

    dst_blocks[tid] = val;
    if (tid == 0) num_selected[t] = 512;

    __syncthreads();
}

// ============================================================================
// Kernel 5A: qsa_sparse_attn_decode_splitk_kernel
// ============================================================================
// Operand-shared 8-Q-head per KV-head Split-K sparse attention!
// Works identically for T=1 decode AND T=64 prefill (exact W=1 == W=64 parity).
// Grid:  (2 * num_splits, T, 1)  -- kv_h = blockIdx.x / num_splits, split = blockIdx.x % num_splits
// Block: (256, 1, 1)             -- 8 warps = 8 Q heads sharing KV head kv_h; 32 lanes x 8 dims = 256
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) qsa_sparse_attn_decode_splitk_kernel(
    const __nv_bfloat16* q_buf,                     // [T, 16, 256]
    const void* k_cache_data,
    const void* k_cache_scale,
    const void* v_cache_data,
    const void* v_cache_scale,
    const int* selected_blocks,                     // [T, 512]
    const int* num_selected,                        // [T]
    float* part_o,                                  // [T, 16, num_splits, 256]
    float* part_m,                                  // [T, 16, num_splits]
    float* part_l,                                  // [T, 16, num_splits]
    const int* start_pos_ptr,
    int start_pos_scalar,
    int max_seq,
    int num_splits,
    int kv_mode,
    int use_pdl
) {
    (void)use_pdl;
    pdl_wait();
    pdl_launch_dependents();

    const int kv_h = static_cast<int>(blockIdx.x) / num_splits;
    const int split_id = static_cast<int>(blockIdx.x) % num_splits;
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..7 -> Q head offset inside KV group
    const int lane = tid & 31;   // 0..31 -> 8 dims: lane * 8 + 0..7
    const int q_h = kv_h * 8 + warp;

    const int start_pos = start_pos_ptr ? *start_pos_ptr : start_pos_scalar;
    const int vis = start_pos + t + 1;
    const int n_comp = vis >> 2;
    const int n_sel = num_selected[t];
    const int n_tail = vis & 3;
    const int tail_start = n_comp * 4;

    // Total work items: n_sel selected 4-token blocks + (n_tail > 0 ? 1 : 0) tail block
    const int total_items = n_sel + (n_tail > 0 ? 1 : 0);
    const int items_per_split = (total_items + num_splits - 1) / num_splits;
    const int item_begin = split_id * items_per_split;
    const int item_end = min(item_begin + items_per_split, total_items);

    const int64_t pm_idx = (static_cast<int64_t>(t) * 16 + q_h) * num_splits + split_id;
    if (item_begin >= item_end) {
        if (lane == 0) {
            part_m[pm_idx] = -1e30f;
            part_l[pm_idx] = 0.0f;
        }
        float* po = part_o + pm_idx * 256 + lane * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) po[i] = 0.0f;
        __syncthreads();
        return;
    }

    // Load Q head into registers (8 FP32 dims per lane), pre-scaled by 1/16 = 0.0625f
    const uint4 q_raw = *reinterpret_cast<const uint4*>(
        q_buf + (static_cast<int64_t>(t) * 16 + q_h) * 256 + lane * 8
    );
    const __nv_bfloat162* q_b2 = reinterpret_cast<const __nv_bfloat162*>(&q_raw);
    float q_reg[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(q_b2[i]);
        q_reg[i * 2]     = f.x * 0.0625f;
        q_reg[i * 2 + 1] = f.y * 0.0625f;
    }

    float o_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_reg = -1e30f;
    float l_reg = 0.0f;

    __shared__ float s_k[4][256]; // 4 KiB (exact FP32, avoids FP16 outlier overflow!)
    __shared__ float s_v[4][256]; // 4 KiB

    const int* sel_t = selected_blocks + static_cast<int64_t>(t) * 512;
    const int c8_base = lane * 8;

    for (int item = item_begin; item < item_end; ++item) {
        if (item < n_sel) {
            const int base_tok = sel_t[item] * 4;
            load_kv_4tok_to_smem(
                k_cache_data, k_cache_scale, v_cache_data, v_cache_scale,
                kv_h, base_tok, max_seq, kv_mode, tid, s_k, s_v
            );
            __syncthreads();

            #pragma unroll
            for (int k_off = 0; k_off < 4; ++k_off) {
                const float4 k0 = *reinterpret_cast<const float4*>(&s_k[k_off][c8_base]);
                const float4 k1 = *reinterpret_cast<const float4*>(&s_k[k_off][c8_base + 4]);
                float dot = q_reg[0] * k0.x;
                dot = fmaf(q_reg[1], k0.y, dot);
                dot = fmaf(q_reg[2], k0.z, dot);
                dot = fmaf(q_reg[3], k0.w, dot);
                dot = fmaf(q_reg[4], k1.x, dot);
                dot = fmaf(q_reg[5], k1.y, dot);
                dot = fmaf(q_reg[6], k1.z, dot);
                dot = fmaf(q_reg[7], k1.w, dot);
                dot = warp_reduce_sum(dot);

                float new_m = fmaxf(m_reg, dot);
                float scale_old = (l_reg > 0.0f) ? expf(m_reg - new_m) : 0.0f;
                float p = expf(dot - new_m);
                l_reg = l_reg * scale_old + p;
                m_reg = new_m;

                const float4 v0 = *reinterpret_cast<const float4*>(&s_v[k_off][c8_base]);
                const float4 v1 = *reinterpret_cast<const float4*>(&s_v[k_off][c8_base + 4]);
                o_reg[0] = fmaf(p, v0.x, o_reg[0] * scale_old);
                o_reg[1] = fmaf(p, v0.y, o_reg[1] * scale_old);
                o_reg[2] = fmaf(p, v0.z, o_reg[2] * scale_old);
                o_reg[3] = fmaf(p, v0.w, o_reg[3] * scale_old);
                o_reg[4] = fmaf(p, v1.x, o_reg[4] * scale_old);
                o_reg[5] = fmaf(p, v1.y, o_reg[5] * scale_old);
                o_reg[6] = fmaf(p, v1.z, o_reg[6] * scale_old);
                o_reg[7] = fmaf(p, v1.w, o_reg[7] * scale_old);
            }
            __syncthreads();
        } else {
            for (int k_off = 0; k_off < n_tail; ++k_off) {
                const int kv_pos = tail_start + k_off;
                load_kv_256_to_smem(k_cache_data, k_cache_scale, kv_h, kv_pos, max_seq, kv_mode, tid, s_k[0]);
                load_kv_256_to_smem(v_cache_data, v_cache_scale, kv_h, kv_pos, max_seq, kv_mode, tid, s_v[0]);
                __syncthreads();

                const float4 k0 = *reinterpret_cast<const float4*>(&s_k[0][c8_base]);
                const float4 k1 = *reinterpret_cast<const float4*>(&s_k[0][c8_base + 4]);
                float dot = q_reg[0] * k0.x;
                dot = fmaf(q_reg[1], k0.y, dot);
                dot = fmaf(q_reg[2], k0.z, dot);
                dot = fmaf(q_reg[3], k0.w, dot);
                dot = fmaf(q_reg[4], k1.x, dot);
                dot = fmaf(q_reg[5], k1.y, dot);
                dot = fmaf(q_reg[6], k1.z, dot);
                dot = fmaf(q_reg[7], k1.w, dot);
                dot = warp_reduce_sum(dot);

                float new_m = fmaxf(m_reg, dot);
                float scale_old = (l_reg > 0.0f) ? expf(m_reg - new_m) : 0.0f;
                float p = expf(dot - new_m);
                l_reg = l_reg * scale_old + p;
                m_reg = new_m;

                const float4 v0 = *reinterpret_cast<const float4*>(&s_v[0][c8_base]);
                const float4 v1 = *reinterpret_cast<const float4*>(&s_v[0][c8_base + 4]);
                o_reg[0] = fmaf(p, v0.x, o_reg[0] * scale_old);
                o_reg[1] = fmaf(p, v0.y, o_reg[1] * scale_old);
                o_reg[2] = fmaf(p, v0.z, o_reg[2] * scale_old);
                o_reg[3] = fmaf(p, v0.w, o_reg[3] * scale_old);
                o_reg[4] = fmaf(p, v1.x, o_reg[4] * scale_old);
                o_reg[5] = fmaf(p, v1.y, o_reg[5] * scale_old);
                o_reg[6] = fmaf(p, v1.z, o_reg[6] * scale_old);
                o_reg[7] = fmaf(p, v1.w, o_reg[7] * scale_old);
                __syncthreads();
            }
        }
    }

    if (lane == 0) {
        part_m[pm_idx] = m_reg;
        part_l[pm_idx] = l_reg;
    }
    float* po = part_o + pm_idx * 256 + lane * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        po[i] = o_reg[i];
    }

    __syncthreads();
}

// ============================================================================
// Kernel 5B: qsa_sparse_attn_reduce_gate_kernel (64 CTAs = 4 CTAs/head, SMEM weights!)
// ============================================================================
// Reduces Split-K partials and fuses O_final * sigmoid(gate) reading gate
// zero-copy from interleaved q_proj_buf [T, 16, 512] at offset +256!
// Grid:  (64, T, 1)  -- 16 Q heads x 4 chunks of 64 dims -> 4x more SMs reading part_o!
// Block: (64, 1, 1)  -- 2 warps cooperatively precompute s_w[num_splits] ONCE in SMEM!
// ============================================================================
extern "C" __global__ void __launch_bounds__(64) qsa_sparse_attn_reduce_gate_kernel(
    const float* part_o,                            // [T, 16, num_splits, 256]
    const float* part_m,                            // [T, 16, num_splits]
    const float* part_l,                            // [T, 16, num_splits]
    const __nv_bfloat16* q_proj_buf,                // [T, q_row_stride] -> gate at q_h*512 + 256 + c
    __nv_bfloat16* attn_out,                        // [T, 16, 256] = [T, 4096]
    int num_splits,
    int use_pdl,
    int q_row_stride,
    uint8_t* act_q_opt,                             // optional [T, 4096] E4M3 (fuses o_proj quant!)
    uint8_t* act_s_opt                              // optional [T, 128]  UE8M0
) {
    (void)use_pdl;
    pdl_wait();
    pdl_launch_dependents();

    const int q_h = static_cast<int>(blockIdx.x) >> 2; // 0..15
    const int d_chunk = static_cast<int>(blockIdx.x) & 3; // 0..3
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x); // 0..63
    const int c = d_chunk * 64 + tid;              // 0..255
    const int q_str = (q_row_stride > 0) ? q_row_stride : 8192;

    const int64_t base_s = (static_cast<int64_t>(t) * 16 + q_h) * num_splits;

    __shared__ float s_m[96];
    __shared__ float s_l[96];
    __shared__ float s_w[96];
    __shared__ float s_wr[2];
    __shared__ float s_m_max;
    __shared__ float s_inv_l;

    // Step 1: Cooperatively load part_m & part_l into SMEM and find m_max (1 pass, ZERO redundant expf!)
    float local_m = -1e30f;
    for (int s = tid; s < num_splits; s += 64) {
        float ls = part_l[base_s + s];
        float ms = (ls > 0.0f) ? part_m[base_s + s] : -1e30f;
        s_l[s] = ls;
        s_m[s] = ms;
        local_m = fmaxf(local_m, ms);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_m = fmaxf(local_m, __shfl_xor_sync(0xFFFFFFFFu, local_m, off));
    }
    if ((tid & 31) == 0) s_wr[tid >> 5] = local_m;
    __syncthreads();
    if (tid == 0) s_m_max = fmaxf(s_wr[0], s_wr[1]);
    __syncthreads();

    // Step 2: Cooperatively compute s_w[s] = exp(m_s - m_max) and l_sum ONCE per CTA!
    const float m_max = s_m_max;
    float local_l = 0.0f;
    for (int s = tid; s < num_splits; s += 64) {
        float ls = s_l[s];
        float w = (ls > 0.0f) ? expf(s_m[s] - m_max) : 0.0f;
        s_w[s] = w;
        local_l += ls * w;
    }
    local_l = warp_reduce_sum(local_l);
    if ((tid & 31) == 0) s_wr[tid >> 5] = local_l;
    __syncthreads();
    if (tid == 0) {
        float l_tot = s_wr[0] + s_wr[1];
        s_inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    }
    __syncthreads();

    // Step 3: Pure branchless FMA reduction across splits!
    const float inv_l = s_inv_l;
    float o_sum = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        o_sum = fmaf(part_o[(base_s + s) * 256 + c], s_w[s], o_sum);
    }

    float o_final = o_sum * inv_l;
    float gate = __bfloat162float(q_proj_buf[static_cast<int64_t>(t) * q_str + q_h * 512 + 256 + c]);
    float sig_g = 1.0f / (1.0f + expf(-gate));
    const __nv_bfloat16 out_bf = __float2bfloat16(o_final * sig_g);
    const int64_t out_idx = (static_cast<int64_t>(t) * 16 + q_h) * 256 + c;
    attn_out[out_idx] = out_bf;

    if (act_q_opt != nullptr && act_s_opt != nullptr) {
        // Each warp (32 threads) owns ONE exact 32-channel MXFP8 block -> 0 extra barriers!
        const float v = __bfloat162float(out_bf);
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        uint8_t ue8m0 = 127u;
        float inv_scale = 1.0f;
        if (amax > 0.0f) {
            const float needed = amax * (1.0f / 448.0f);
            const uint32_t bits = __float_as_uint(needed);
            int exp_u = static_cast<int>((bits >> 23) & 0xFFu) - 127;
            if ((bits & 0x7FFFFFu) != 0u) exp_u += 1;
            int biased = exp_u + 127;
            if (biased < 1) biased = 1;
            if (biased > 254) biased = 254;
            ue8m0 = static_cast<uint8_t>(biased);
            inv_scale = __uint_as_float(static_cast<uint32_t>(254 - biased) << 23);
        }
        const __nv_fp8_e4m3 q = __nv_fp8_e4m3(v * inv_scale);
        act_q_opt[out_idx] = *reinterpret_cast<const uint8_t*>(&q);
        if ((tid & 31) == 0) {
            act_s_opt[out_idx >> 5] = ue8m0;
        }
    }

    __syncthreads();
}

// ============================================================================
// Kernel 6: qsa_prep_and_indexer_t1_kernel (T == 1 SUPER-FUSION: 3 kernels -> 1!)
// ============================================================================
// Fuses qsa_qk_norm_rope_kv_write (CTAs 0..19) + qsa_indexer_update_and_compress
// (CTAs 20..24) + qsa_indexer_commit_tail (inside CTA 24, ZERO race!) into ONE
// 25-CTA kernel launch for T == 1 decode (-20 launches/step)!
// Grid:  (25, 1, 1)
// Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(128) qsa_prep_and_indexer_t1_kernel(
    const __nv_bfloat16* qkv_idx_buf,               // [9856] = [q_proj(8192) | k(512) | v(512) | idx_qk(640)]
    const __nv_bfloat16* __restrict__ q_norm_w,     // [256]
    const __nv_bfloat16* __restrict__ k_norm_w,     // [256]
    const __nv_bfloat16* __restrict__ idx_q_ln_w,   // [128]
    const __nv_bfloat16* __restrict__ idx_k_ln_w,   // [128]
    __nv_bfloat16* q_out,                           // [16, 256]
    void* k_cache_data,
    void* k_cache_scale,
    void* v_cache_data,
    void* v_cache_scale,
    __nv_bfloat16* tail_raw_k,                      // [3, 128]
    __nv_bfloat16* iq_out,                          // [4, 128]
    void* k_bar_cache,                              // [max_blocks, 128] BF16 or E4M3
    uint8_t* k_bar_s,                               // optional [max_blocks, 4] UE8M0
    const int* start_pos_ptr,
    int start_pos_scalar,
    int max_seq,
    int kv_mode,
    float eps
) {
    pdl_wait();
    pdl_launch_dependents();

    const int bid = static_cast<int>(blockIdx.x); // 0..24
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int pos = start_pos_ptr ? *start_pos_ptr : start_pos_scalar;

    __shared__ float s_vec[256];
    __shared__ float s_warp_sq[4];

    if (bid < 20) {
        const int c0 = tid * 2;
        const int c1 = c0 + 1;
        if (bid >= 18) {
            const int kv_h = bid - 18;
            const __nv_bfloat16* v_in = qkv_idx_buf + 8704 + kv_h * 256;
            s_vec[c0] = __bfloat162float(v_in[c0]);
            s_vec[c1] = __bfloat162float(v_in[c1]);
            __syncthreads();
            store_kv_256(s_vec, v_cache_data, v_cache_scale, kv_h, pos, max_seq, kv_mode, tid);
        } else {
            const bool is_q = (bid < 16);
            const __nv_bfloat16* src = is_q ? (qkv_idx_buf + bid * 512) : (qkv_idx_buf + 8192 + (bid - 16) * 256);
            const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;
            float x0 = __bfloat162float(src[c0]);
            float x1 = __bfloat162float(src[c1]);
            float sq = warp_reduce_sum(x0 * x0 + x1 * x1);
            if ((tid & 31) == 0) s_warp_sq[tid >> 5] = sq;
            __syncthreads();
            float inv_rms = rsqrtf((s_warp_sq[0] + s_warp_sq[1] + s_warp_sq[2] + s_warp_sq[3]) * (1.0f / 256.0f) + eps);
            s_vec[c0] = __bfloat162float(__float2bfloat16(x0 * inv_rms * (1.0f + __bfloat162float(__ldg(nw + c0)))));
            s_vec[c1] = __bfloat162float(__float2bfloat16(x1 * inv_rms * (1.0f + __bfloat162float(__ldg(nw + c1)))));
            __syncthreads();
            if (tid < 32) {
                float c_r, s_r;
                qsa_rope_cos_sin_fp64(pos, tid, c_r, s_r);
                float a = s_vec[tid];
                float b = s_vec[tid + 32];
                s_vec[tid]      = a * c_r - b * s_r;
                s_vec[tid + 32] = b * c_r + a * s_r;
            }
            __syncthreads();
            if (is_q) {
                __nv_bfloat16* dst = q_out + bid * 256;
                dst[c0] = __float2bfloat16(s_vec[c0]);
                dst[c1] = __float2bfloat16(s_vec[c1]);
            } else {
                store_kv_256(s_vec, k_cache_data, k_cache_scale, bid - 16, pos, max_seq, kv_mode, tid);
            }
        }
    } else if (bid < 24) {
        // Indexer Q head h = bid - 20
        const int h = bid - 20;
        float x = __bfloat162float(qkv_idx_buf[9216 + h * 128 + tid]);
        float sq = warp_reduce_sum(x * x);
        if ((tid & 31) == 0) s_warp_sq[tid >> 5] = sq;
        __syncthreads();
        float inv_rms = rsqrtf((s_warp_sq[0] + s_warp_sq[1] + s_warp_sq[2] + s_warp_sq[3]) * (1.0f / 128.0f) + eps);
        s_vec[tid] = __bfloat162float(__float2bfloat16(x * inv_rms * (1.0f + __bfloat162float(__ldg(idx_q_ln_w + tid)))));
        __syncthreads();
        if (tid < 32) {
            float c_r, s_r;
            qsa_rope_cos_sin_fp64(pos, tid, c_r, s_r);
            float a = s_vec[tid];
            float b = s_vec[tid + 32];
            s_vec[tid]      = a * c_r - b * s_r;
            s_vec[tid + 32] = b * c_r + a * s_r;
        }
        __syncthreads();
        iq_out[h * 128 + tid] = __float2bfloat16(s_vec[tid]);
    } else {
        // CTA 24: Either compress completed 4-token block (rem0 == 3) OR append raw ik to tail_raw_k[rem0] (rem0 < 3)!
        const int rem0 = pos & 3;
        const __nv_bfloat16 raw_cur = qkv_idx_buf[9216 + 512 + tid];
        if (rem0 == 3) {
            const int b = pos >> 2;
            float sum = __bfloat162float(tail_raw_k[0 * 128 + tid])
                      + __bfloat162float(tail_raw_k[1 * 128 + tid])
                      + __bfloat162float(tail_raw_k[2 * 128 + tid])
                      + __bfloat162float(raw_cur);
            float m_bf = __bfloat162float(__float2bfloat16(sum * 0.25f));
            float sq = warp_reduce_sum(m_bf * m_bf);
            if ((tid & 31) == 0) s_warp_sq[tid >> 5] = sq;
            __syncthreads();
            float inv_rms = rsqrtf((s_warp_sq[0] + s_warp_sq[1] + s_warp_sq[2] + s_warp_sq[3]) * (1.0f / 128.0f) + eps);
            s_vec[tid] = __bfloat162float(__float2bfloat16(m_bf * inv_rms * (1.0f + __bfloat162float(__ldg(idx_k_ln_w + tid)))));
            __syncthreads();
            if (tid < 32) {
                float c_r, s_r;
                qsa_rope_cos_sin_fp64(b * 4, tid, c_r, s_r);
                float a = s_vec[tid];
                float b_v = s_vec[tid + 32];
                s_vec[tid]      = a * c_r - b_v * s_r;
                s_vec[tid + 32] = b_v * c_r + a * s_r;
            }
            __syncthreads();
            qsa_store_kbar_128(s_vec, k_bar_cache, k_bar_s, b, tid);
        } else {
            tail_raw_k[rem0 * 128 + tid] = raw_cur;
        }
    }

    __syncthreads();
}

// ============================================================================
// Kernel 7 (Phase 3): qsa_indexer_prefill_qmmaf_scores_kernel
// ============================================================================
// Tiled QMMA.SF (m16n8k32, 838-967 TFLOPS) QSA Indexer Scoring for Prefill (4K -> 1M)!
//   - Processes a query strip of strip_len <= 32 tokens (<= 128 Q-head rows = 1 BM=128 tile)
//     against BN = 128 compressed MXFP8 K-blocks per CTA!
//   - Reduces 4 heads with ReLU IN REGISTERS via 2 warp shuffles (0 SMEM for reduction!)
//   - Applies exact causal mask (b < (pos_q + 1) >> 2), writes scores_out[q_loc, b]
//     (<= 32 MiB @ 1M!), and accumulates 11-bit FP32 histogram directly into global_hist!
//   - Grid:  (ceil(n_comp_max / 128), 1, 1)
//   - Block: (256, 1, 1)  -- 8 warps (4x2: 32 Q-rows x 64 K-blocks/warp)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 2) qsa_indexer_prefill_qmmaf_scores_kernel(
    const uint8_t* __restrict__ iq_q,               // [strip_len * 4, 128] E4M3
    const uint8_t* __restrict__ iq_s,               // [strip_len * 4, 4]   UE8M0
    const uint8_t* __restrict__ k_bar_q,            // [max_blocks, 128]    E4M3
    const uint8_t* __restrict__ k_bar_s,            // [max_blocks, 4]      UE8M0
    uint16_t* __restrict__ scores_fp16_out,         // [strip_len, scores_stride] FP16 bits (ZERO global atomics!)
    int strip_start_pos,
    int strip_len,                                  // 1..512 (gridDim.y = ceil(strip_len/32) shares k_bar_q in L2!)
    int n_comp_max,                                 // (strip_start_pos + strip_len) >> 2
    int scores_stride,
    int k_block_base                                // 0 for full-row mode, tile_idx * K_TILE for L2-tiled streaming mode
) {
    const int b_local = static_cast<int>(blockIdx.x) * 128;
    const int b0 = k_block_base + b_local;
    const int q_sub_base = static_cast<int>(blockIdx.y) * 32;
    const int sub_len = min(32, strip_len - q_sub_base);
    if (b0 >= n_comp_max || b_local >= scores_stride || sub_len <= 0) return;

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                     // 0..7
    const int lane = tid & 31;
    const int warp_m = warp >> 1;                  // 0..3 -> 32 Q-rows (8 tokens x 4 heads)
    const int warp_n = warp & 1;                   // 0..1 -> 64 K-blocks
    const int g = lane >> 2;                       // 0..7
    const int lt = lane & 3;                       // 0..3

    const int q_rows = sub_len * 4;
    const int valid_k = min(128, min(n_comp_max - b0, scores_stride - b_local));
    const uint8_t* iq_q_sub = iq_q + static_cast<int64_t>(q_sub_base) * 4 * 128;
    const uint8_t* iq_s_sub = iq_s + static_cast<int64_t>(q_sub_base) * 4 * 4;

    __shared__ uint8_t s_Q[128][128]; // 16 KiB
    __shared__ uint8_t s_K[128][128]; // 16 KiB
    __shared__ uint8_t s_Qs[128][4];  // 512 B
    __shared__ uint8_t s_Ks[128][4];  // 512 B

    // Vectorized 16-byte cooperative loads (256 threads x 4 uint4 = 16 KiB each!)
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx16 = tid + i * 256;
        const int r = idx16 >> 3;
        const int c16 = (idx16 & 7) * 16;
        if (r < q_rows) {
            *reinterpret_cast<uint4*>(&s_Q[r][c16]) = *reinterpret_cast<const uint4*>(iq_q_sub + static_cast<int64_t>(r) * 128 + c16);
        } else {
            *reinterpret_cast<uint4*>(&s_Q[r][c16]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (r < valid_k) {
            *reinterpret_cast<uint4*>(&s_K[r][c16]) = *reinterpret_cast<const uint4*>(k_bar_q + static_cast<int64_t>(b0 + r) * 128 + c16);
        } else {
            *reinterpret_cast<uint4*>(&s_K[r][c16]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (tid < 128) {
        *reinterpret_cast<uint32_t*>(&s_Qs[tid][0]) = (tid < q_rows)
            ? *reinterpret_cast<const uint32_t*>(iq_s_sub + static_cast<int64_t>(tid) * 4)
            : 0x7F7F7F7Fu;
        *reinterpret_cast<uint32_t*>(&s_Ks[tid][0]) = (tid < valid_k)
            ? *reinterpret_cast<const uint32_t*>(k_bar_s + static_cast<int64_t>(b0 + tid) * 4)
            : 0x7F7F7F7Fu;
    }
    __syncthreads();

    float acc[2][8][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
        }
    }

    // 4 k_steps of 32 = 128 dims -> full-rate Blackwell QMMA.SF!
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int k0 = ks * 32;
        uint32_t a0[2], a1[2], a2[2], a3[2], sfa[2];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r_base = warp_m * 32 + mi * 16;
            a0[mi] = *reinterpret_cast<const uint32_t*>(&s_Q[r_base + g][k0 + 4 * lt]);
            a1[mi] = *reinterpret_cast<const uint32_t*>(&s_Q[r_base + g + 8][k0 + 4 * lt]);
            a2[mi] = *reinterpret_cast<const uint32_t*>(&s_Q[r_base + g][k0 + 16 + 4 * lt]);
            a3[mi] = *reinterpret_cast<const uint32_t*>(&s_Q[r_base + g + 8][k0 + 16 + 4 * lt]);
            sfa[mi] = static_cast<uint32_t>(s_Qs[r_base + g + ((lane & 1) << 3)][ks]);
        }
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c_base = warp_n * 64 + ni * 8;
            const uint32_t b0_w = *reinterpret_cast<const uint32_t*>(&s_K[c_base + g][k0 + 4 * lt]);
            const uint32_t b1_w = *reinterpret_cast<const uint32_t*>(&s_K[c_base + g][k0 + 16 + 4 * lt]);
            const uint32_t sfb = static_cast<uint32_t>(s_Ks[c_base + g][ks]);
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                qsa_mma_m16n8k32_mxfp8(
                    acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                    a0[mi], a1[mi], a2[mi], a3[mi], b0_w, b1_w, sfa[mi], sfb
                );
            }
        }
    }

    const float inv_sqrt128 = 0.08838834764831845f;
    const bool is_head0 = ((g & 3) == 0);

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r_base = warp_m * 32 + mi * 16;
        const int q0 = q_sub_base + ((r_base + g) >> 2);
        const int q1 = q_sub_base + ((r_base + g + 8) >> 2);
        const int n_comp_q0 = (q0 < strip_len) ? ((strip_start_pos + q0 + 1) >> 2) : 0;
        const int n_comp_q1 = (q1 < strip_len) ? ((strip_start_pos + q1 + 1) >> 2) : 0;

        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int loc0 = b_local + warp_n * 64 + ni * 8 + 2 * lt;
            const int blk0 = k_block_base + loc0;
            const int blk1 = blk0 + 1;

            float s00 = fmaxf(acc[mi][ni][0], 0.0f);
            float s01 = fmaxf(acc[mi][ni][1], 0.0f);
            float s10 = fmaxf(acc[mi][ni][2], 0.0f);
            float s11 = fmaxf(acc[mi][ni][3], 0.0f);

            s00 += __shfl_xor_sync(0xFFFFFFFFu, s00, 4);
            s00 += __shfl_xor_sync(0xFFFFFFFFu, s00, 8);
            s01 += __shfl_xor_sync(0xFFFFFFFFu, s01, 4);
            s01 += __shfl_xor_sync(0xFFFFFFFFu, s01, 8);
            s10 += __shfl_xor_sync(0xFFFFFFFFu, s10, 4);
            s10 += __shfl_xor_sync(0xFFFFFFFFu, s10, 8);
            s11 += __shfl_xor_sync(0xFFFFFFFFu, s11, 4);
            s11 += __shfl_xor_sync(0xFFFFFFFFu, s11, 8);

            if (is_head0 && loc0 < scores_stride) {
                auto pack_fp16 = [&](float raw_sum) -> uint16_t {
                    float sc = fminf(fmaxf(raw_sum * inv_sqrt128, 0.0f), 65504.0f);
                    return __half_as_ushort(__float2half_rn(sc));
                };
                if (q0 < strip_len && n_comp_q0 > 512 && blk0 < n_comp_q0) {
                    if (blk1 < n_comp_q0 && (loc0 + 1) < scores_stride) {
                        const uint32_t pair = static_cast<uint32_t>(pack_fp16(s00))
                            | (static_cast<uint32_t>(pack_fp16(s01)) << 16);
                        *reinterpret_cast<uint32_t*>(
                            scores_fp16_out + static_cast<int64_t>(q0) * scores_stride + loc0
                        ) = pair;
                    } else {
                        scores_fp16_out[static_cast<int64_t>(q0) * scores_stride + loc0] = pack_fp16(s00);
                    }
                }
                if (q1 < strip_len && n_comp_q1 > 512 && blk0 < n_comp_q1) {
                    if (blk1 < n_comp_q1 && (loc0 + 1) < scores_stride) {
                        const uint32_t pair = static_cast<uint32_t>(pack_fp16(s10))
                            | (static_cast<uint32_t>(pack_fp16(s11)) << 16);
                        *reinterpret_cast<uint32_t*>(
                            scores_fp16_out + static_cast<int64_t>(q1) * scores_stride + loc0
                        ) = pair;
                    } else {
                        scores_fp16_out[static_cast<int64_t>(q1) * scores_stride + loc0] = pack_fp16(s10);
                    }
                }
            }
        }
    }
}

// Stage 2B (Phase 5A Fast 512-Thread Zero-Skip FP16 Top-512 Selector!):
// Builds private 2048-bin histogram in SMEM with register zero_cnt (eliminates 90%+
// s_hist[0] SMEM atomic collisions!), parallel 512-thread descending scan, and Pass 2 zero-skip!
// Grid: (strip_len, 1, 1), Block: (512, 1, 1)
extern "C" __global__ void __launch_bounds__(512, 2) qsa_indexer_topk_stage2_fp16_kernel(
    const uint16_t* __restrict__ scores_fp16, // [strip_len, scores_stride]
    int* __restrict__ selected_blocks,        // [strip_len, 512]
    int* __restrict__ num_selected,           // [strip_len]
    int strip_start_pos,
    int scores_stride
) {
    const int q = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..511
    const int warp = tid >> 5;                     // 0..15
    const int lane = tid & 31;
    const int n_comp = (strip_start_pos + q + 1) >> 2;

    int* dst = selected_blocks + static_cast<int64_t>(q) * 512;
    if (n_comp <= 512) {
        if (tid < n_comp) dst[tid] = tid;
        if (tid == 0) num_selected[q] = n_comp;
        return;
    }

    __shared__ union {
        uint32_t hist[2048];
        uint32_t tb_cand[2048];
    } s_buf;
    __shared__ uint32_t s_sub[16];
    __shared__ uint32_t s_scan[16];
    __shared__ uint32_t s_meta[8];
    // s_meta: [0]=tb11, [1]=gt1_cnt, [2]=tb_cnt/sub_tb, [3]=exact_h15, [4]=wr_gt, [5]=rem_exact, [6]=tb_wr, [7]=chunk_hits
    __shared__ int s_sel[512];

    #pragma unroll
    for (int i = tid; i < 2048; i += 512) s_buf.hist[i] = 0u;
    if (tid < 16) s_sub[tid] = 0u;
    __syncthreads();

    const uint16_t* row = scores_fp16 + static_cast<int64_t>(q) * scores_stride;
    const int vec8_end = n_comp & ~7;
    uint32_t zero_cnt = 0u;
    for (int b = tid * 8; b < vec8_end; b += 512 * 8) {
        const uint4 raw = *reinterpret_cast<const uint4*>(row + b);
        const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (w[i] == 0u) {
                zero_cnt += 2u;
            } else {
                const uint32_t b0 = ((w[i] & 0xFFFFu) >> 4) & 0x7FFu;
                const uint32_t b1 = (w[i] >> 20) & 0x7FFu;
                if (b0 == 0u) zero_cnt += 1u; else atomicAdd(&s_buf.hist[b0], 1u);
                if (b1 == 0u) zero_cnt += 1u; else atomicAdd(&s_buf.hist[b1], 1u);
            }
        }
    }
    for (int b = vec8_end + tid; b < n_comp; b += 512) {
        const uint32_t bin = (row[b] >> 4) & 0x7FFu;
        if (bin == 0u) zero_cnt += 1u;
        else atomicAdd(&s_buf.hist[bin], 1u);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        zero_cnt += __shfl_xor_sync(0xFFFFFFFFu, zero_cnt, off);
    }
    if (lane == 0 && zero_cnt > 0u) {
        atomicAdd(&s_buf.hist[0], zero_cnt);
    }
    __syncthreads();

    // Parallel descending scan over 2048 bins (512 threads x 4 bins/thread!)
    {
        const int b_top = 2047 - tid * 4;
        const uint32_t my_sum = s_buf.hist[b_top] + s_buf.hist[b_top - 1] + s_buf.hist[b_top - 2] + s_buf.hist[b_top - 3];
        uint32_t wi = my_sum;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t up = __shfl_up_sync(0xFFFFFFFFu, wi, off);
            if (lane >= off) wi += up;
        }
        const uint32_t we = wi - my_sum;
        if (lane == 31) s_scan[warp] = wi;
        __syncthreads();
        if (tid == 0) {
            uint32_t run = 0u;
            for (int w = 0; w < 16; ++w) {
                uint32_t v = s_scan[w];
                s_scan[w] = run;
                run += v;
            }
        }
        __syncthreads();
        const uint32_t base = s_scan[warp] + we;
        if (base < 512u && base + my_sum >= 512u) {
            uint32_t acc = base;
            for (int j = 0; j < 4; ++j) {
                uint32_t c = s_buf.hist[b_top - j];
                if (acc + c >= 512u) {
                    s_meta[0] = static_cast<uint32_t>(b_top - j);
                    s_meta[1] = acc;
                    s_meta[2] = c;
                    s_meta[4] = 0u;
                    s_meta[6] = 0u;
                    break;
                }
                acc += c;
            }
        }
    }
    __syncthreads();

    // Wave 1A-2A: Exact 15-bit FP16 score refinement + deterministic ascending block-ID tie-break!
    // Fast path (tb_cnt <= 2048, 99.99%+ of queries): collect composite keys ((15 - sub) << 24) | b
    // into s_buf.tb_cand during Pass 2 and resolve in SMEM (0 extra HBM passes, 0 tie-break HBM scans!).
    const uint32_t tb11 = s_meta[0];
    const uint32_t gt1_cnt = s_meta[1];
    const uint32_t tb_cnt = s_meta[2];
    const bool use_smem_tb = (tb_cnt <= 2048u) && (n_comp < (1 << 24));

    auto pass2_elem = [&](int b, uint16_t h) {
        const uint32_t bin = (h >> 4) & 0x7FFu;
        if (bin > tb11) {
            uint32_t idx = atomicAdd(&s_meta[4], 1u);
            if (idx < 512u) s_sel[idx] = b;
        } else if (bin == tb11) {
            if (use_smem_tb) {
                uint32_t idx = atomicAdd(&s_meta[6], 1u);
                if (idx < 2048u) {
                    s_buf.tb_cand[idx] = ((15u - (static_cast<uint32_t>(h) & 15u)) << 24) | static_cast<uint32_t>(b);
                }
            } else {
                atomicAdd(&s_sub[h & 15u], 1u);
            }
        }
    };
    for (int b = tid * 8; b < vec8_end; b += 512 * 8) {
        const uint4 raw = *reinterpret_cast<const uint4*>(row + b);
        const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (tb11 > 0u && w[i] == 0u) continue;
            pass2_elem(b + i * 2, static_cast<uint16_t>(w[i] & 0xFFFFu));
            pass2_elem(b + i * 2 + 1, static_cast<uint16_t>(w[i] >> 16));
        }
    }
    for (int b = vec8_end + tid; b < n_comp; b += 512) {
        pass2_elem(b, row[b]);
    }
    __syncthreads();

    if (gt1_cnt < 512u) {
        const uint32_t need = 512u - gt1_cnt;
        if (use_smem_tb) {
            if (tb_cnt <= 512u) {
                uint32_t key = (static_cast<uint32_t>(tid) < tb_cnt) ? s_buf.tb_cand[tid] : 0xFFFFFFFFu;
                #pragma unroll
                for (int k = 2; k <= 32; k <<= 1) {
                    const bool asc = ((tid & k) == 0);
                    #pragma unroll
                    for (int j = k >> 1; j > 0; j >>= 1) {
                        const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, key, j);
                        const bool want_max = (((tid & j) != 0) == asc);
                        key = want_max ? max(key, other) : min(key, other);
                    }
                }
                for (int k = 64; k <= 512; k <<= 1) {
                    const bool asc = ((tid & k) == 0);
                    for (int j = k >> 1; j >= 32; j >>= 1) {
                        s_buf.tb_cand[tid] = key;
                        __syncthreads();
                        const uint32_t other = s_buf.tb_cand[tid ^ j];
                        const bool want_max = (((tid & j) != 0) == asc);
                        key = want_max ? max(key, other) : min(key, other);
                        __syncthreads();
                    }
                    #pragma unroll
                    for (int j = 16; j > 0; j >>= 1) {
                        const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, key, j);
                        const bool want_max = (((tid & j) != 0) == asc);
                        key = want_max ? max(key, other) : min(key, other);
                    }
                }
                if (static_cast<uint32_t>(tid) < need) {
                    s_sel[gt1_cnt + static_cast<uint32_t>(tid)] = static_cast<int>(key & 0x00FFFFFFu);
                }
            } else {
                const uint32_t sort_n = (tb_cnt <= 1024u) ? 1024u : 2048u;
                for (uint32_t i = tb_cnt + static_cast<uint32_t>(tid); i < sort_n; i += 512u) {
                    s_buf.tb_cand[i] = 0xFFFFFFFFu;
                }
                __syncthreads();
                const uint32_t half_n = sort_n >> 1;
                for (uint32_t k = 2u; k <= sort_n; k <<= 1) {
                    for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                        for (uint32_t p = static_cast<uint32_t>(tid); p < half_n; p += 512u) {
                            const uint32_t lo = ((p & ~(j - 1u)) << 1) | (p & (j - 1u));
                            const uint32_t hi = lo | j;
                            const bool asc = ((lo & k) == 0u);
                            const uint32_t v0 = s_buf.tb_cand[lo];
                            const uint32_t v1 = s_buf.tb_cand[hi];
                            if ((asc && v0 > v1) || (!asc && v0 < v1)) {
                                s_buf.tb_cand[lo] = v1;
                                s_buf.tb_cand[hi] = v0;
                            }
                        }
                        __syncthreads();
                    }
                }
                if (static_cast<uint32_t>(tid) < need) {
                    s_sel[gt1_cnt + static_cast<uint32_t>(tid)] = static_cast<int>(s_buf.tb_cand[tid] & 0x00FFFFFFu);
                }
            }
        } else {
            // Rare fallback (tb_cnt > 2048, e.g., massive tie at 0): exact sub-bin + 8x-wider vectorized tie-break!
            if (tid == 0) {
                uint32_t acc = gt1_cnt;
                uint32_t stb = 0u;
                for (int sb = 15; sb >= 0; --sb) {
                    uint32_t c = s_sub[sb];
                    if (acc + c >= 512u) {
                        stb = static_cast<uint32_t>(sb);
                        break;
                    }
                    acc += c;
                }
                s_meta[2] = stb;
                s_meta[3] = (tb11 << 4) | stb;
                s_meta[5] = 512u - acc;
            }
            __syncthreads();

            const uint32_t exact_h15 = s_meta[3];
            const uint32_t rem_exact = s_meta[5];

            // Step 3A: strictly > exact_h15 within tb11
            for (int b = tid * 8; b < vec8_end; b += 512 * 8) {
                const uint4 raw = *reinterpret_cast<const uint4*>(row + b);
                const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (tb11 > 0u && w[i] == 0u) continue;
                    const uint32_t h0 = w[i] & 0x7FFFu;
                    const uint32_t h1 = (w[i] >> 16) & 0x7FFFu;
                    if (h0 > exact_h15 && (h0 >> 4) == tb11) {
                        uint32_t idx = atomicAdd(&s_meta[4], 1u);
                        if (idx < 512u) s_sel[idx] = b + i * 2;
                    }
                    if (h1 > exact_h15 && (h1 >> 4) == tb11) {
                        uint32_t idx = atomicAdd(&s_meta[4], 1u);
                        if (idx < 512u) s_sel[idx] = b + i * 2 + 1;
                    }
                }
            }
            for (int b = vec8_end + tid; b < n_comp; b += 512) {
                const uint32_t h0 = row[b] & 0x7FFFu;
                if (h0 > exact_h15 && (h0 >> 4) == tb11) {
                    uint32_t idx = atomicAdd(&s_meta[4], 1u);
                    if (idx < 512u) s_sel[idx] = b;
                }
            }
            __syncthreads();

            // Step 3B: 8x-wider vectorized deterministic lowest-block-ID tie-break (4096 elems/iter)
            if (rem_exact > 0u) {
                uint32_t taken = 0u;
                for (int base = 0; base < n_comp; base += 512 * 8) {
                    const int b0 = base + tid * 8;
                    uint32_t mask = 0u;
                    if (b0 + 8 <= vec8_end) {
                        const uint4 raw = *reinterpret_cast<const uint4*>(row + b0);
                        const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            if ((w[i] & 0x7FFFu) == exact_h15) mask |= (1u << (i * 2));
                            if (((w[i] >> 16) & 0x7FFFu) == exact_h15) mask |= (1u << (i * 2 + 1));
                        }
                    } else {
                        for (int k = 0; k < 8; ++k) {
                            if (b0 + k < n_comp && ((row[b0 + k] & 0x7FFFu) == exact_h15)) {
                                mask |= (1u << k);
                            }
                        }
                    }
                    const uint32_t cnt = static_cast<uint32_t>(__popc(mask));
                    uint32_t wi = cnt;
                    #pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        uint32_t up = __shfl_up_sync(0xFFFFFFFFu, wi, off);
                        if (lane >= off) wi += up;
                    }
                    const uint32_t we = wi - cnt;
                    if (lane == 31) s_scan[warp] = wi;
                    __syncthreads();
                    if (tid == 0) {
                        uint32_t run = 0u;
                        for (int w = 0; w < 16; ++w) {
                            uint32_t v = s_scan[w];
                            s_scan[w] = run;
                            run += v;
                        }
                        s_meta[7] = run;
                    }
                    __syncthreads();
                    if (mask != 0u) {
                        uint32_t rank = taken + s_scan[warp] + we;
                        for (int k = 0; k < 8; ++k) {
                            if ((mask >> k) & 1u) {
                                if (rank < rem_exact) {
                                    s_sel[(512u - rem_exact) + rank] = b0 + k;
                                }
                                rank += 1u;
                            }
                        }
                    }
                    taken += s_meta[7];
                    if (taken >= rem_exact) break;
                    __syncthreads();
                }
            }
        }
    }
    __syncthreads();

    // Parallel 512-element bitonic sort ascending in registers/SMEM (512 threads = 1 elem/thread!)
    int val = s_sel[tid];
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool asc = ((tid & k) == 0);
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int other = __shfl_xor_sync(0xFFFFFFFFu, val, j);
            const bool want_max = (((tid & j) != 0) == asc);
            val = want_max ? max(val, other) : min(val, other);
        }
    }
    for (int k = 64; k <= 512; k <<= 1) {
        const bool asc = ((tid & k) == 0);
        for (int j = k >> 1; j >= 32; j >>= 1) {
            s_sel[tid] = val;
            __syncthreads();
            const int other = s_sel[tid ^ j];
            const bool want_max = (((tid & j) != 0) == asc);
            val = want_max ? max(val, other) : min(val, other);
            __syncthreads();
        }
        #pragma unroll
        for (int j = 16; j > 0; j >>= 1) {
            const int other = __shfl_xor_sync(0xFFFFFFFFu, val, j);
            const bool want_max = (((tid & j) != 0) == asc);
            val = want_max ? max(val, other) : min(val, other);
        }
    }

    dst[tid] = val;
    if (tid == 0) num_selected[q] = 512;
}

// ============================================================================
// Wave 2 Step 5B: K-Tiled Streaming QSA Indexer Top-512 (<= 48 MiB Working Set)
// ============================================================================
// Bounds the combined [512, 16384] FP16 score tile (16 MiB) and [512, <=16*512]
// packed uint64_t candidate table (<= 32 MiB) to <= 48 MiB (within RTX 5090's
// 96 MiB L2 capacity), avoiding full-context score materialization while
// preserving 100% bit-exact top-512 block selection parity!
//
// Packed candidate encoding (strictly monotonic with (score DESC, block_id ASC)):
//   valid:   (((uint64_t)(score_fp16 & 0x7FFFu) + 1ULL) << 32) | (0xFFFFFFFFu - (uint32_t)block_id)
//   invalid: 0ULL
// And each tile outputs its 512 candidates sorted strictly ascending by block_id so
// the entire [0..num_tiles*512) array is strictly ascending by block_id!

extern "C" __global__ void __launch_bounds__(512, 2) qsa_indexer_topk_stage2_fp16_tile_kernel(
    const uint16_t* __restrict__ scores_fp16, // [strip_len, scores_stride] (L2-resident!)
    uint64_t* __restrict__ cand_out,          // [strip_len, max_cands]     (L2-resident!)
    int strip_start_pos,
    int scores_stride,
    int k_block_base,
    int k_tile_len,
    int tile_idx,
    int max_cands
) {
    const int q = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..511
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_comp = (strip_start_pos + q + 1) >> 2;

    uint64_t* cdst = cand_out + static_cast<int64_t>(q) * max_cands + static_cast<int64_t>(tile_idx) * 512;
    const int tile_n = min(k_tile_len, max(0, n_comp - k_block_base));
    if (n_comp <= 512 || tile_n <= 0) {
        cdst[tid] = 0ULL;
        return;
    }

    const uint16_t* row = scores_fp16 + static_cast<int64_t>(q) * scores_stride;
    if (tile_n <= 512) {
        if (tid < tile_n) {
            const uint32_t h15 = static_cast<uint32_t>(row[tid]) & 0x7FFFu;
            const uint32_t gb = static_cast<uint32_t>(k_block_base + tid);
            cdst[tid] = (static_cast<uint64_t>(h15 + 1u) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - gb);
        } else {
            cdst[tid] = 0ULL;
        }
        return;
    }

    __shared__ union {
        uint32_t hist[2048];
        uint32_t tb_cand[2048];
    } s_buf;
    __shared__ uint32_t s_sub[16];
    __shared__ uint32_t s_scan[16];
    __shared__ uint32_t s_meta[8];
    __shared__ int s_sel[512];

    #pragma unroll
    for (int i = tid; i < 2048; i += 512) s_buf.hist[i] = 0u;
    if (tid < 16) s_sub[tid] = 0u;
    __syncthreads();

    const int vec8_end = tile_n & ~7;
    uint32_t zero_cnt = 0u;
    for (int b = tid * 8; b < vec8_end; b += 512 * 8) {
        const uint4 raw = *reinterpret_cast<const uint4*>(row + b);
        const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (w[i] == 0u) {
                zero_cnt += 2u;
            } else {
                const uint32_t b0 = ((w[i] & 0xFFFFu) >> 4) & 0x7FFu;
                const uint32_t b1 = (w[i] >> 20) & 0x7FFu;
                if (b0 == 0u) zero_cnt += 1u; else atomicAdd(&s_buf.hist[b0], 1u);
                if (b1 == 0u) zero_cnt += 1u; else atomicAdd(&s_buf.hist[b1], 1u);
            }
        }
    }
    for (int b = vec8_end + tid; b < tile_n; b += 512) {
        const uint32_t bin = (row[b] >> 4) & 0x7FFu;
        if (bin == 0u) zero_cnt += 1u;
        else atomicAdd(&s_buf.hist[bin], 1u);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        zero_cnt += __shfl_xor_sync(0xFFFFFFFFu, zero_cnt, off);
    }
    if (lane == 0 && zero_cnt > 0u) {
        atomicAdd(&s_buf.hist[0], zero_cnt);
    }
    __syncthreads();

    {
        const int b_top = 2047 - tid * 4;
        const uint32_t my_sum = s_buf.hist[b_top] + s_buf.hist[b_top - 1] + s_buf.hist[b_top - 2] + s_buf.hist[b_top - 3];
        uint32_t wi = my_sum;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t up = __shfl_up_sync(0xFFFFFFFFu, wi, off);
            if (lane >= off) wi += up;
        }
        const uint32_t we = wi - my_sum;
        if (lane == 31) s_scan[warp] = wi;
        __syncthreads();
        if (tid == 0) {
            uint32_t run = 0u;
            for (int w = 0; w < 16; ++w) {
                uint32_t v = s_scan[w];
                s_scan[w] = run;
                run += v;
            }
        }
        __syncthreads();
        const uint32_t base = s_scan[warp] + we;
        if (base < 512u && base + my_sum >= 512u) {
            uint32_t acc = base;
            for (int j = 0; j < 4; ++j) {
                uint32_t c = s_buf.hist[b_top - j];
                if (acc + c >= 512u) {
                    s_meta[0] = static_cast<uint32_t>(b_top - j);
                    s_meta[1] = acc;
                    s_meta[2] = c;
                    s_meta[4] = 0u;
                    s_meta[6] = 0u;
                    break;
                }
                acc += c;
            }
        }
    }
    __syncthreads();

    const uint32_t tb11 = s_meta[0];
    const uint32_t gt1_cnt = s_meta[1];
    const uint32_t tb_cnt = s_meta[2];
    const bool use_smem_tb = (tb_cnt <= 2048u);

    auto pass2_elem = [&](int b, uint16_t h) {
        const uint32_t bin = (h >> 4) & 0x7FFu;
        if (bin > tb11) {
            uint32_t idx = atomicAdd(&s_meta[4], 1u);
            if (idx < 512u) s_sel[idx] = b;
        } else if (bin == tb11) {
            if (use_smem_tb) {
                uint32_t idx = atomicAdd(&s_meta[6], 1u);
                if (idx < 2048u) {
                    s_buf.tb_cand[idx] = ((15u - (static_cast<uint32_t>(h) & 15u)) << 24) | static_cast<uint32_t>(b);
                }
            } else {
                atomicAdd(&s_sub[h & 15u], 1u);
            }
        }
    };
    for (int b = tid * 8; b < vec8_end; b += 512 * 8) {
        const uint4 raw = *reinterpret_cast<const uint4*>(row + b);
        const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (tb11 > 0u && w[i] == 0u) continue;
            pass2_elem(b + i * 2, static_cast<uint16_t>(w[i] & 0xFFFFu));
            pass2_elem(b + i * 2 + 1, static_cast<uint16_t>(w[i] >> 16));
        }
    }
    for (int b = vec8_end + tid; b < tile_n; b += 512) {
        pass2_elem(b, row[b]);
    }
    __syncthreads();

    if (gt1_cnt < 512u) {
        const uint32_t need = 512u - gt1_cnt;
        if (use_smem_tb) {
            if (tb_cnt <= 512u) {
                uint32_t key = (static_cast<uint32_t>(tid) < tb_cnt) ? s_buf.tb_cand[tid] : 0xFFFFFFFFu;
                #pragma unroll
                for (int k = 2; k <= 32; k <<= 1) {
                    const bool asc = ((tid & k) == 0);
                    #pragma unroll
                    for (int j = k >> 1; j > 0; j >>= 1) {
                        const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, key, j);
                        const bool want_max = (((tid & j) != 0) == asc);
                        key = want_max ? max(key, other) : min(key, other);
                    }
                }
                for (int k = 64; k <= 512; k <<= 1) {
                    const bool asc = ((tid & k) == 0);
                    for (int j = k >> 1; j >= 32; j >>= 1) {
                        s_buf.tb_cand[tid] = key;
                        __syncthreads();
                        const uint32_t other = s_buf.tb_cand[tid ^ j];
                        const bool want_max = (((tid & j) != 0) == asc);
                        key = want_max ? max(key, other) : min(key, other);
                        __syncthreads();
                    }
                    #pragma unroll
                    for (int j = 16; j > 0; j >>= 1) {
                        const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, key, j);
                        const bool want_max = (((tid & j) != 0) == asc);
                        key = want_max ? max(key, other) : min(key, other);
                    }
                }
                if (static_cast<uint32_t>(tid) < need) {
                    s_sel[gt1_cnt + static_cast<uint32_t>(tid)] = static_cast<int>(key & 0x00FFFFFFu);
                }
            } else {
                const uint32_t sort_n = (tb_cnt <= 1024u) ? 1024u : 2048u;
                for (uint32_t i = tb_cnt + static_cast<uint32_t>(tid); i < sort_n; i += 512u) {
                    s_buf.tb_cand[i] = 0xFFFFFFFFu;
                }
                __syncthreads();
                const uint32_t half_n = sort_n >> 1;
                for (uint32_t k = 2u; k <= sort_n; k <<= 1) {
                    for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                        for (uint32_t p = static_cast<uint32_t>(tid); p < half_n; p += 512u) {
                            const uint32_t lo = ((p & ~(j - 1u)) << 1) | (p & (j - 1u));
                            const uint32_t hi = lo | j;
                            const bool asc = ((lo & k) == 0u);
                            const uint32_t v0 = s_buf.tb_cand[lo];
                            const uint32_t v1 = s_buf.tb_cand[hi];
                            if ((asc && v0 > v1) || (!asc && v0 < v1)) {
                                s_buf.tb_cand[lo] = v1;
                                s_buf.tb_cand[hi] = v0;
                            }
                        }
                        __syncthreads();
                    }
                }
                if (static_cast<uint32_t>(tid) < need) {
                    s_sel[gt1_cnt + static_cast<uint32_t>(tid)] = static_cast<int>(s_buf.tb_cand[tid] & 0x00FFFFFFu);
                }
            }
        } else {
            if (tid == 0) {
                uint32_t acc = gt1_cnt;
                uint32_t stb = 0u;
                for (int sb = 15; sb >= 0; --sb) {
                    uint32_t c = s_sub[sb];
                    if (acc + c >= 512u) {
                        stb = static_cast<uint32_t>(sb);
                        break;
                    }
                    acc += c;
                }
                s_meta[2] = stb;
                s_meta[3] = (tb11 << 4) | stb;
                s_meta[5] = 512u - acc;
            }
            __syncthreads();

            const uint32_t exact_h15 = s_meta[3];
            const uint32_t rem_exact = s_meta[5];

            for (int b = tid * 8; b < vec8_end; b += 512 * 8) {
                const uint4 raw = *reinterpret_cast<const uint4*>(row + b);
                const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (tb11 > 0u && w[i] == 0u) continue;
                    const uint32_t h0 = w[i] & 0x7FFFu;
                    const uint32_t h1 = (w[i] >> 16) & 0x7FFFu;
                    if (h0 > exact_h15 && (h0 >> 4) == tb11) {
                        uint32_t idx = atomicAdd(&s_meta[4], 1u);
                        if (idx < 512u) s_sel[idx] = b + i * 2;
                    }
                    if (h1 > exact_h15 && (h1 >> 4) == tb11) {
                        uint32_t idx = atomicAdd(&s_meta[4], 1u);
                        if (idx < 512u) s_sel[idx] = b + i * 2 + 1;
                    }
                }
            }
            for (int b = vec8_end + tid; b < tile_n; b += 512) {
                const uint32_t h0 = row[b] & 0x7FFFu;
                if (h0 > exact_h15 && (h0 >> 4) == tb11) {
                    uint32_t idx = atomicAdd(&s_meta[4], 1u);
                    if (idx < 512u) s_sel[idx] = b;
                }
            }
            __syncthreads();

            if (rem_exact > 0u) {
                uint32_t taken = 0u;
                for (int base = 0; base < tile_n; base += 512 * 8) {
                    const int b0 = base + tid * 8;
                    uint32_t mask = 0u;
                    if (b0 + 8 <= vec8_end) {
                        const uint4 raw = *reinterpret_cast<const uint4*>(row + b0);
                        const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            if ((w[i] & 0x7FFFu) == exact_h15) mask |= (1u << (i * 2));
                            if (((w[i] >> 16) & 0x7FFFu) == exact_h15) mask |= (1u << (i * 2 + 1));
                        }
                    } else {
                        for (int k = 0; k < 8; ++k) {
                            if (b0 + k < tile_n && ((row[b0 + k] & 0x7FFFu) == exact_h15)) {
                                mask |= (1u << k);
                            }
                        }
                    }
                    const uint32_t cnt = static_cast<uint32_t>(__popc(mask));
                    uint32_t wi = cnt;
                    #pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        uint32_t up = __shfl_up_sync(0xFFFFFFFFu, wi, off);
                        if (lane >= off) wi += up;
                    }
                    const uint32_t we = wi - cnt;
                    if (lane == 31) s_scan[warp] = wi;
                    __syncthreads();
                    if (tid == 0) {
                        uint32_t run = 0u;
                        for (int w = 0; w < 16; ++w) {
                            uint32_t v = s_scan[w];
                            s_scan[w] = run;
                            run += v;
                        }
                        s_meta[7] = run;
                    }
                    __syncthreads();
                    if (mask != 0u) {
                        uint32_t rank = taken + s_scan[warp] + we;
                        for (int k = 0; k < 8; ++k) {
                            if ((mask >> k) & 1u) {
                                if (rank < rem_exact) {
                                    s_sel[(512u - rem_exact) + rank] = b0 + k;
                                }
                                rank += 1u;
                            }
                        }
                    }
                    taken += s_meta[7];
                    if (taken >= rem_exact) break;
                    __syncthreads();
                }
            }
        }
    }
    __syncthreads();

    // Sort tile's 512 local indices ascending so cand_out across all tiles is strictly ascending by global block_id!
    int val = s_sel[tid];
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool asc = ((tid & k) == 0);
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int other = __shfl_xor_sync(0xFFFFFFFFu, val, j);
            const bool want_max = (((tid & j) != 0) == asc);
            val = want_max ? max(val, other) : min(val, other);
        }
    }
    for (int k = 64; k <= 512; k <<= 1) {
        const bool asc = ((tid & k) == 0);
        for (int j = k >> 1; j >= 32; j >>= 1) {
            s_sel[tid] = val;
            __syncthreads();
            const int other = s_sel[tid ^ j];
            const bool want_max = (((tid & j) != 0) == asc);
            val = want_max ? max(val, other) : min(val, other);
            __syncthreads();
        }
        #pragma unroll
        for (int j = 16; j > 0; j >>= 1) {
            const int other = __shfl_xor_sync(0xFFFFFFFFu, val, j);
            const bool want_max = (((tid & j) != 0) == asc);
            val = want_max ? max(val, other) : min(val, other);
        }
    }

    const uint32_t h15 = static_cast<uint32_t>(row[val]) & 0x7FFFu;
    const uint32_t gb = static_cast<uint32_t>(k_block_base + val);
    cdst[tid] = (static_cast<uint64_t>(h15 + 1u) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - gb);
}

// Stage 3 Merge: merges <= 16 tiles x 512 L2-resident packed candidates -> exact bit-identical Top-512!
// Grid: (strip_len, 1, 1), Block: (512, 1, 1)
extern "C" __global__ void __launch_bounds__(512, 2) qsa_indexer_topk_stage3_merge_kernel(
    const uint64_t* __restrict__ cand_in,     // [strip_len, max_cands] (L2-resident, strictly ascending by block_id!)
    int* __restrict__ selected_blocks,        // [strip_len, 512]
    int* __restrict__ num_selected,           // [strip_len]
    int strip_start_pos,
    int max_cands,
    int total_cands
) {
    const int q = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_comp = (strip_start_pos + q + 1) >> 2;

    int* dst = selected_blocks + static_cast<int64_t>(q) * 512;
    if (n_comp <= 512) {
        if (tid < n_comp) dst[tid] = tid;
        if (tid == 0) num_selected[q] = n_comp;
        return;
    }

    __shared__ union {
        uint32_t hist[2048];
        uint32_t tb_cand[2048];
    } s_buf;
    __shared__ uint32_t s_sub[16];
    __shared__ uint32_t s_scan[16];
    __shared__ uint32_t s_meta[8];
    __shared__ int s_sel[512];

    #pragma unroll
    for (int i = tid; i < 2048; i += 512) s_buf.hist[i] = 0u;
    if (tid < 16) s_sub[tid] = 0u;
    __syncthreads();

    const uint64_t* row = cand_in + static_cast<int64_t>(q) * max_cands;
    uint32_t zero_cnt = 0u;
    for (int i = tid; i < total_cands; i += 512) {
        const uint64_t key = row[i];
        if (key == 0ULL) continue;
        const uint32_t h15 = static_cast<uint32_t>(key >> 32) - 1u;
        const uint32_t bin = (h15 >> 4) & 0x7FFu;
        if (bin == 0u) zero_cnt += 1u;
        else atomicAdd(&s_buf.hist[bin], 1u);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        zero_cnt += __shfl_xor_sync(0xFFFFFFFFu, zero_cnt, off);
    }
    if (lane == 0 && zero_cnt > 0u) {
        atomicAdd(&s_buf.hist[0], zero_cnt);
    }
    __syncthreads();

    {
        const int b_top = 2047 - tid * 4;
        const uint32_t my_sum = s_buf.hist[b_top] + s_buf.hist[b_top - 1] + s_buf.hist[b_top - 2] + s_buf.hist[b_top - 3];
        uint32_t wi = my_sum;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t up = __shfl_up_sync(0xFFFFFFFFu, wi, off);
            if (lane >= off) wi += up;
        }
        const uint32_t we = wi - my_sum;
        if (lane == 31) s_scan[warp] = wi;
        __syncthreads();
        if (tid == 0) {
            uint32_t run = 0u;
            for (int w = 0; w < 16; ++w) {
                uint32_t v = s_scan[w];
                s_scan[w] = run;
                run += v;
            }
        }
        __syncthreads();
        const uint32_t base = s_scan[warp] + we;
        if (base < 512u && base + my_sum >= 512u) {
            uint32_t acc = base;
            for (int j = 0; j < 4; ++j) {
                uint32_t c = s_buf.hist[b_top - j];
                if (acc + c >= 512u) {
                    s_meta[0] = static_cast<uint32_t>(b_top - j);
                    s_meta[1] = acc;
                    s_meta[2] = c;
                    s_meta[4] = 0u;
                    s_meta[6] = 0u;
                    break;
                }
                acc += c;
            }
        }
    }
    __syncthreads();

    const uint32_t tb11 = s_meta[0];
    const uint32_t gt1_cnt = s_meta[1];
    const uint32_t tb_cnt = s_meta[2];
    const bool use_smem_tb = (tb_cnt <= 2048u) && (n_comp < (1 << 24));

    for (int i = tid; i < total_cands; i += 512) {
        const uint64_t key = row[i];
        if (key == 0ULL) continue;
        const uint32_t h15 = static_cast<uint32_t>(key >> 32) - 1u;
        const uint32_t bin = (h15 >> 4) & 0x7FFu;
        const uint32_t gb = 0xFFFFFFFFu - static_cast<uint32_t>(key & 0xFFFFFFFFu);
        if (bin > tb11) {
            uint32_t idx = atomicAdd(&s_meta[4], 1u);
            if (idx < 512u) s_sel[idx] = static_cast<int>(gb);
        } else if (bin == tb11) {
            if (use_smem_tb) {
                uint32_t idx = atomicAdd(&s_meta[6], 1u);
                if (idx < 2048u) {
                    s_buf.tb_cand[idx] = ((15u - (h15 & 15u)) << 24) | gb;
                }
            } else {
                atomicAdd(&s_sub[h15 & 15u], 1u);
            }
        }
    }
    __syncthreads();

    if (gt1_cnt < 512u) {
        const uint32_t need = 512u - gt1_cnt;
        if (use_smem_tb) {
            if (tb_cnt <= 512u) {
                uint32_t key = (static_cast<uint32_t>(tid) < tb_cnt) ? s_buf.tb_cand[tid] : 0xFFFFFFFFu;
                #pragma unroll
                for (int k = 2; k <= 32; k <<= 1) {
                    const bool asc = ((tid & k) == 0);
                    #pragma unroll
                    for (int j = k >> 1; j > 0; j >>= 1) {
                        const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, key, j);
                        const bool want_max = (((tid & j) != 0) == asc);
                        key = want_max ? max(key, other) : min(key, other);
                    }
                }
                for (int k = 64; k <= 512; k <<= 1) {
                    const bool asc = ((tid & k) == 0);
                    for (int j = k >> 1; j >= 32; j >>= 1) {
                        s_buf.tb_cand[tid] = key;
                        __syncthreads();
                        const uint32_t other = s_buf.tb_cand[tid ^ j];
                        const bool want_max = (((tid & j) != 0) == asc);
                        key = want_max ? max(key, other) : min(key, other);
                        __syncthreads();
                    }
                    #pragma unroll
                    for (int j = 16; j > 0; j >>= 1) {
                        const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, key, j);
                        const bool want_max = (((tid & j) != 0) == asc);
                        key = want_max ? max(key, other) : min(key, other);
                    }
                }
                if (static_cast<uint32_t>(tid) < need) {
                    s_sel[gt1_cnt + static_cast<uint32_t>(tid)] = static_cast<int>(key & 0x00FFFFFFu);
                }
            } else {
                const uint32_t sort_n = (tb_cnt <= 1024u) ? 1024u : 2048u;
                for (uint32_t i = tb_cnt + static_cast<uint32_t>(tid); i < sort_n; i += 512u) {
                    s_buf.tb_cand[i] = 0xFFFFFFFFu;
                }
                __syncthreads();
                const uint32_t half_n = sort_n >> 1;
                for (uint32_t k = 2u; k <= sort_n; k <<= 1) {
                    for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                        for (uint32_t p = static_cast<uint32_t>(tid); p < half_n; p += 512u) {
                            const uint32_t lo = ((p & ~(j - 1u)) << 1) | (p & (j - 1u));
                            const uint32_t hi = lo | j;
                            const bool asc = ((lo & k) == 0u);
                            const uint32_t v0 = s_buf.tb_cand[lo];
                            const uint32_t v1 = s_buf.tb_cand[hi];
                            if ((asc && v0 > v1) || (!asc && v0 < v1)) {
                                s_buf.tb_cand[lo] = v1;
                                s_buf.tb_cand[hi] = v0;
                            }
                        }
                        __syncthreads();
                    }
                }
                if (static_cast<uint32_t>(tid) < need) {
                    s_sel[gt1_cnt + static_cast<uint32_t>(tid)] = static_cast<int>(s_buf.tb_cand[tid] & 0x00FFFFFFu);
                }
            }
        } else {
            if (tid == 0) {
                uint32_t acc = gt1_cnt;
                uint32_t stb = 0u;
                for (int sb = 15; sb >= 0; --sb) {
                    uint32_t c = s_sub[sb];
                    if (acc + c >= 512u) {
                        stb = static_cast<uint32_t>(sb);
                        break;
                    }
                    acc += c;
                }
                s_meta[2] = stb;
                s_meta[3] = (tb11 << 4) | stb;
                s_meta[5] = 512u - acc;
            }
            __syncthreads();

            const uint32_t exact_h15 = s_meta[3];
            const uint32_t rem_exact = s_meta[5];

            for (int i = tid; i < total_cands; i += 512) {
                const uint64_t key = row[i];
                if (key == 0ULL) continue;
                const uint32_t h15 = static_cast<uint32_t>(key >> 32) - 1u;
                if (h15 > exact_h15 && (h15 >> 4) == tb11) {
                    const uint32_t gb = 0xFFFFFFFFu - static_cast<uint32_t>(key & 0xFFFFFFFFu);
                    uint32_t idx = atomicAdd(&s_meta[4], 1u);
                    if (idx < 512u) s_sel[idx] = static_cast<int>(gb);
                }
            }
            __syncthreads();

            if (rem_exact > 0u) {
                uint32_t taken = 0u;
                // Because each tile emitted its 512 candidates sorted strictly ascending by block_id,
                // scanning `row[0..total_cands)` in index order visits matches in exact ascending block_id order!
                for (int base = 0; base < total_cands; base += 512) {
                    const int i = base + tid;
                    uint32_t match = 0u;
                    uint32_t gb = 0u;
                    if (i < total_cands) {
                        const uint64_t key = row[i];
                        if (key != 0ULL && (static_cast<uint32_t>(key >> 32) - 1u) == exact_h15) {
                            match = 1u;
                            gb = 0xFFFFFFFFu - static_cast<uint32_t>(key & 0xFFFFFFFFu);
                        }
                    }
                    uint32_t wi = match;
                    #pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        uint32_t up = __shfl_up_sync(0xFFFFFFFFu, wi, off);
                        if (lane >= off) wi += up;
                    }
                    const uint32_t we = wi - match;
                    if (lane == 31) s_scan[warp] = wi;
                    __syncthreads();
                    if (tid == 0) {
                        uint32_t run = 0u;
                        for (int w = 0; w < 16; ++w) {
                            uint32_t v = s_scan[w];
                            s_scan[w] = run;
                            run += v;
                        }
                        s_meta[7] = run;
                    }
                    __syncthreads();
                    if (match != 0u) {
                        const uint32_t rank = taken + s_scan[warp] + we;
                        if (rank < rem_exact) {
                            s_sel[(512u - rem_exact) + rank] = static_cast<int>(gb);
                        }
                    }
                    taken += s_meta[7];
                    if (taken >= rem_exact) break;
                    __syncthreads();
                }
            }
        }
    }
    __syncthreads();

    int val = s_sel[tid];
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool asc = ((tid & k) == 0);
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int other = __shfl_xor_sync(0xFFFFFFFFu, val, j);
            const bool want_max = (((tid & j) != 0) == asc);
            val = want_max ? max(val, other) : min(val, other);
        }
    }
    for (int k = 64; k <= 512; k <<= 1) {
        const bool asc = ((tid & k) == 0);
        for (int j = k >> 1; j >= 32; j >>= 1) {
            s_sel[tid] = val;
            __syncthreads();
            const int other = s_sel[tid ^ j];
            const bool want_max = (((tid & j) != 0) == asc);
            val = want_max ? max(val, other) : min(val, other);
            __syncthreads();
        }
        #pragma unroll
        for (int j = 16; j > 0; j >>= 1) {
            const int other = __shfl_xor_sync(0xFFFFFFFFu, val, j);
            const bool want_max = (((tid & j) != 0) == asc);
            val = want_max ? max(val, other) : min(val, other);
        }
    }

    dst[tid] = val;
    if (tid == 0) num_selected[q] = 512;
}

// ============================================================================
// Kernel 8 (Phase 3): qsa_prefill_union_sparse_fa_kernel
// ============================================================================
// Unified Dense + Union-Block Grouped Sparse d=256 FlashAttention Prefill!
//   - Groups 8 consecutive tokens x 8 GQA Q-heads = 64 Q-rows sharing 1 KV-head (8x KV reuse!)
//   - Streaming 8-way union merge over sorted top-512 selected_blocks in SMEM (0 extra global mem!)
//   - Exact per-token 1-bit block membership mask + exact causal tail tile (100% math parity!)
//   - Uses m16n8k16 BF16->FP32 Tensor Cores on BOTH Q@K^T and P@V with BF16/FP8/Native-FP4 KV!
//   - Fuses O_final * sigmoid(gate) reading gate zero-copy from q_proj_buf!
//   - Grid:  (2, ceil(T / 8), 1)
//   - Block: (256, 1, 1)  -- 8 warps (4x2: warp_m=0..3 owns 16 Q-rows, warp_d=0..1 owns 128 dims!)
//   - Dynamic SMEM: 60,416 B (59.0 KiB <= 99 KiB)
// ============================================================================

__device__ __forceinline__ void qsa_mma_m16n8k16_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// Phase 5A Direct FP4/FP8/BF16 -> FP16 unpack (ZERO BF16 round-trip, pure __hmul2!)
__device__ __forceinline__ void qsa_load_kv_tok_to_f16_row(
    const void* data,
    const void* scale,
    int kv_h,
    int pos,
    int max_seq,
    int kv_mode,
    int lane8, // 0..7 -> 32 elems per thread!
    __half* dst_row
) {
    const int64_t slot = static_cast<int64_t>(kv_h) * max_seq + pos;
    const int c0 = lane8 * 32;
    if (kv_mode == 0) {
        const uint4* src = reinterpret_cast<const uint4*>(
            reinterpret_cast<const __nv_bfloat16*>(data) + slot * 256 + c0
        );
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint4 raw = src[u];
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            __half2 h[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(b2[i]);
                h[i] = __floats2half2_rn(f.x, f.y);
            }
            *reinterpret_cast<uint4*>(dst_row + c0 + u * 8) = *reinterpret_cast<const uint4*>(h);
        }
    } else if (kv_mode == 1) {
        const uint4* src = reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint8_t*>(data) + slot * 256 + c0
        );
        const __nv_bfloat16* ssrc = reinterpret_cast<const __nv_bfloat16*>(scale) + slot * 16 + lane8 * 2;
        #pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            const uint4 raw = src[blk];
            const __half2 sc_h2 = __float2half2_rn(__bfloat162float(ssrc[blk]));
            const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
            __half2 out8[8];
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t h_lo, h_hi;
                asm("{ cvt.rn.f16x2.e4m3x2 %0, %1; }\n" : "=r"(h_lo) : "h"(static_cast<uint16_t>(words[w] & 0xFFFFu)));
                asm("{ cvt.rn.f16x2.e4m3x2 %0, %1; }\n" : "=r"(h_hi) : "h"(static_cast<uint16_t>(words[w] >> 16)));
                out8[w * 2 + 0] = __hmul2(*reinterpret_cast<const __half2*>(&h_lo), sc_h2);
                out8[w * 2 + 1] = __hmul2(*reinterpret_cast<const __half2*>(&h_hi), sc_h2);
            }
            *reinterpret_cast<uint4*>(dst_row + c0 + blk * 16 + 0) = *reinterpret_cast<const uint4*>(&out8[0]);
            *reinterpret_cast<uint4*>(dst_row + c0 + blk * 16 + 8) = *reinterpret_cast<const uint4*>(&out8[4]);
        }
    } else {
        // Native fp4_e4m3_block16: 32 elems = 16 bytes (1 uint4) + 2 E4M3 scales -> direct __hmul2!
        const uint4 raw = *reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint8_t*>(data) + slot * 128 + lane8 * 16
        );
        const uint8_t* ssrc = reinterpret_cast<const uint8_t*>(scale) + slot * 16 + lane8 * 2;
        const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            const __half2 sc_h2 = __float2half2_rn(e4m3_byte_to_f32(ssrc[blk]));
            __half2 out8[8];
            #pragma unroll
            for (int w = 0; w < 2; ++w) {
                const uint32_t wd = words[blk * 2 + w];
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    out8[w * 4 + b] = __hmul2(e2m1x2_to_f16x2(static_cast<uint8_t>((wd >> (b * 8)) & 0xFFu)), sc_h2);
                }
            }
            *reinterpret_cast<uint4*>(dst_row + c0 + blk * 16 + 0) = *reinterpret_cast<const uint4*>(&out8[0]);
            *reinterpret_cast<uint4*>(dst_row + c0 + blk * 16 + 8) = *reinterpret_cast<const uint4*>(&out8[4]);
        }
    }
}

__device__ __forceinline__ void qsa_load_kv_tok_to_f16_col(
    const void* data,
    const void* scale,
    int kv_h,
    int pos,
    int max_seq,
    int kv_mode,
    int lane8,
    int col_t,
    __half s_VT[256][40]
) {
    const int64_t slot = static_cast<int64_t>(kv_h) * max_seq + pos;
    const int c0 = lane8 * 32;
    if (kv_mode == 0) {
        const uint4* src = reinterpret_cast<const uint4*>(
            reinterpret_cast<const __nv_bfloat16*>(data) + slot * 256 + c0
        );
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint4 raw = src[u];
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(p[i]);
                s_VT[c0 + u * 8 + i * 2 + 0][col_t] = __float2half_rn(f.x);
                s_VT[c0 + u * 8 + i * 2 + 1][col_t] = __float2half_rn(f.y);
            }
        }
    } else if (kv_mode == 1) {
        const uint4* src = reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint8_t*>(data) + slot * 256 + c0
        );
        const __nv_bfloat16* ssrc = reinterpret_cast<const __nv_bfloat16*>(scale) + slot * 16 + lane8 * 2;
        #pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            const uint4 raw = src[blk];
            const __half2 sc_h2 = __float2half2_rn(__bfloat162float(ssrc[blk]));
            const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t h_lo, h_hi;
                asm("{ cvt.rn.f16x2.e4m3x2 %0, %1; }\n" : "=r"(h_lo) : "h"(static_cast<uint16_t>(words[w] & 0xFFFFu)));
                asm("{ cvt.rn.f16x2.e4m3x2 %0, %1; }\n" : "=r"(h_hi) : "h"(static_cast<uint16_t>(words[w] >> 16)));
                const __half2 v0 = __hmul2(*reinterpret_cast<const __half2*>(&h_lo), sc_h2);
                const __half2 v1 = __hmul2(*reinterpret_cast<const __half2*>(&h_hi), sc_h2);
                const int d = c0 + blk * 16 + w * 4;
                s_VT[d + 0][col_t] = __low2half(v0);
                s_VT[d + 1][col_t] = __high2half(v0);
                s_VT[d + 2][col_t] = __low2half(v1);
                s_VT[d + 3][col_t] = __high2half(v1);
            }
        }
    } else {
        const uint4 raw = *reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint8_t*>(data) + slot * 128 + lane8 * 16
        );
        const uint8_t* ssrc = reinterpret_cast<const uint8_t*>(scale) + slot * 16 + lane8 * 2;
        const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            const __half2 sc_h2 = __float2half2_rn(e4m3_byte_to_f32(ssrc[blk]));
            #pragma unroll
            for (int w = 0; w < 2; ++w) {
                const uint32_t wd = words[blk * 2 + w];
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const __half2 v = __hmul2(e2m1x2_to_f16x2(static_cast<uint8_t>((wd >> (b * 8)) & 0xFFu)), sc_h2);
                    const int d = c0 + blk * 16 + w * 8 + b * 2;
                    s_VT[d + 0][col_t] = __low2half(v);
                    s_VT[d + 1][col_t] = __high2half(v);
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 3) qsa_prefill_union_sparse_fa_kernel(
    const __nv_bfloat16* __restrict__ q_buf,        // [T, 16, 256]
    const __nv_bfloat16* __restrict__ q_proj_buf,   // [T, 16, 512] -> gate at [256..511]
    const void* __restrict__ k_cache_data,
    const void* __restrict__ k_cache_scale,
    const void* __restrict__ v_cache_data,
    const void* __restrict__ v_cache_scale,
    const int* __restrict__ selected_blocks,        // [T, 512] (sorted ascending per token!)
    const int* __restrict__ num_selected,           // [T]
    __nv_bfloat16* __restrict__ attn_out,           // [T, 16, 256]
    int start_pos,
    int T,
    int max_seq,
    int kv_mode
) {
    // Phase 5A: 419 TFLOPS FP16 m16n8k16 (2x BF16!) + direct FP4->FP16 __hmul2 + __expf!
    const int kv_h = static_cast<int>(blockIdx.x);   // 0..1
    const int q_grp = static_cast<int>(blockIdx.y);  // 0..ceil(T/2)-1
    const int t0 = q_grp * 2;
    const int valid_toks = min(2, T - t0);
    if (valid_toks <= 0) return;

    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;                     // 0..3 -> 8 KV-cols in QK^T, 64 V-dims in PV!
    const int lane = tid & 31;
    const int g = lane >> 2;                       // 0..7 (Q head offset within KV group!)
    const int lt = lane & 3;                       // 0..3

    // Dynamic SMEM (30,848 B = 30.1 KiB -> 3 CTAs/SM!):
    extern __shared__ __align__(16) uint8_t smem_raw[];
    __half (*s_Q)[264]  = reinterpret_cast<__half (*)[264]>(smem_raw);
    __half (*s_K)[264]  = reinterpret_cast<__half (*)[264]>(smem_raw + 8448);
    __half (*s_VT)[40]  = reinterpret_cast<__half (*)[40]>(smem_raw + 8448);
    __half (*s_P)[40]   = reinterpret_cast<__half (*)[40]>(smem_raw + 28928);
    float (*s_ml)[8]    = reinterpret_cast<float (*)[8]>(smem_raw + 30208);
    int* s_meta         = reinterpret_cast<int*>(smem_raw + 30720);

    // Cooperatively load s_Q[16][256] FP16 (pre-scaled by 0.0625f)
    {
        const int r = tid >> 3;       // 0..15
        const int lane8 = tid & 7;    // 0..7
        const int tok_loc = r >> 3;   // 0..1
        const int qh_loc = r & 7;     // 0..7
        const int c0 = lane8 * 32;
        if (tok_loc < valid_toks) {
            const int q_h = kv_h * 8 + qh_loc;
            const uint4* src = reinterpret_cast<const uint4*>(
                q_buf + (static_cast<int64_t>(t0 + tok_loc) * 16 + q_h) * 256 + c0
            );
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint4 raw = src[u];
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                __half2 out4[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f = __bfloat1622float2(b2[i]);
                    out4[i] = __floats2half2_rn(f.x * 0.0625f, f.y * 0.0625f);
                }
                *reinterpret_cast<uint4*>(&s_Q[r][c0 + u * 8]) = *reinterpret_cast<const uint4*>(out4);
            }
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                *reinterpret_cast<uint4*>(&s_Q[r][c0 + u * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }

    const int max_comp = (start_pos + t0 + valid_toks) >> 2;
    const bool is_dense = (max_comp <= 512);
    int merge_ptr = 0;
    int merge_nsel = 0;
    int merge_cur_b = 0x7FFFFFFF;
    if (tid < 2) {
        merge_nsel = (tid < valid_toks)
            ? (is_dense ? ((start_pos + t0 + tid + 1) >> 2) : num_selected[t0 + tid])
            : 0;
        if (!is_dense && merge_nsel > 0) {
            merge_cur_b = selected_blocks[static_cast<int64_t>(t0 + tid) * 512];
        }
        s_meta[tid] = merge_nsel;
    }
    int dense_cursor = 0;
    __syncthreads();

    float o_reg[8][4];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        o_reg[ni][0] = 0.0f; o_reg[ni][1] = 0.0f;
        o_reg[ni][2] = 0.0f; o_reg[ni][3] = 0.0f;
    }
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    const int rm0 = g;      // token 0, head g
    const int rm1 = g + 8;  // token 1, head g

    while (true) {
        if (is_dense) {
            if (tid == 0) {
                int n_blks = 0;
                int cur = dense_cursor;
                const int n0 = s_meta[0];
                const int n1 = s_meta[1];
                while (n_blks < 8 && cur < max_comp) {
                    int msk = (cur < n0 ? 1 : 0) | (cur < n1 ? 2 : 0);
                    s_meta[8 + n_blks] = cur;
                    s_meta[16 + n_blks] = msk;
                    ++cur;
                    ++n_blks;
                }
                dense_cursor = cur;
                s_meta[24] = n_blks;
            }
        } else if (tid < 2) {
            int n_blks = 0;
            while (n_blks < 8) {
                const int min_b = __reduce_min_sync(0x3u, merge_cur_b);
                if (min_b == 0x7FFFFFFF) break;
                const unsigned msk = __ballot_sync(0x3u, merge_cur_b == min_b);
                if (tid == 0) {
                    s_meta[8 + n_blks] = min_b;
                    s_meta[16 + n_blks] = static_cast<int>(msk);
                }
                if (merge_cur_b == min_b) {
                    ++merge_ptr;
                    merge_cur_b = (merge_ptr < merge_nsel)
                        ? selected_blocks[static_cast<int64_t>(t0 + tid) * 512 + merge_ptr]
                        : 0x7FFFFFFF;
                }
                ++n_blks;
            }
            if (tid == 0) s_meta[24] = n_blks;
        }
        __syncthreads();

        const int n_blks = s_meta[24];
        if (n_blks == 0) break;

        // 1. Load up to 32 K tokens into s_K[32][264] FP16
        {
            const int tk = tid >> 2;
            const int lane4 = tid & 3;
            const int bj = tk >> 2;
            const int koff = tk & 3;
            if (bj < n_blks) {
                const int kv_pos = s_meta[8 + bj] * 4 + koff;
                qsa_load_kv_tok_to_f16_row(k_cache_data, k_cache_scale, kv_h, kv_pos, max_seq, kv_mode, lane4 * 2, s_K[tk]);
                qsa_load_kv_tok_to_f16_row(k_cache_data, k_cache_scale, kv_h, kv_pos, max_seq, kv_mode, lane4 * 2 + 1, s_K[tk]);
            } else {
                uint4* dst = reinterpret_cast<uint4*>(s_K[tk] + lane4 * 64);
                #pragma unroll
                for (int u = 0; u < 8; ++u) dst[u] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 2. S[16, 32] = Q[16, 256] @ K^T[256, 32] via 419 TFLOPS FP16 m16n8k16!
        float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
        const int c_base = warp * 8;
        #pragma unroll
        for (int k0 = 0; k0 < 256; k0 += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[rm0][k0 + 2 * lt]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[rm1][k0 + 2 * lt]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[rm0][k0 + 8 + 2 * lt]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[rm1][k0 + 8 + 2 * lt]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_K[c_base + g][k0 + 2 * lt]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_K[c_base + g][k0 + 8 + 2 * lt]);
            qsa_mma_m16n8k16_f16_f32(sc0, sc1, sc2, sc3, a0, a1, a2, a3, b0, b1);
        }

        // 3. Per-token 1-bit block mask + 4-warp cooperative online softmax (__expf!)
        const int col0 = c_base + 2 * lt;
        const int bj = col0 >> 2;
        const bool v_blk = (bj < n_blks);
        const int msk = v_blk ? s_meta[16 + bj] : 0;
        if (!(v_blk && ((msk & 1) != 0))) { sc0 = -1e30f; sc1 = -1e30f; }
        if (!(v_blk && ((msk & 2) != 0))) { sc2 = -1e30f; sc3 = -1e30f; }

        float wm0 = fmaxf(sc0, sc1);
        float wm1 = fmaxf(sc2, sc3);
        wm0 = fmaxf(wm0, __shfl_xor_sync(0xFFFFFFFFu, wm0, 1));
        wm0 = fmaxf(wm0, __shfl_xor_sync(0xFFFFFFFFu, wm0, 2));
        wm1 = fmaxf(wm1, __shfl_xor_sync(0xFFFFFFFFu, wm1, 1));
        wm1 = fmaxf(wm1, __shfl_xor_sync(0xFFFFFFFFu, wm1, 2));
        if (lt == 0) {
            s_ml[rm0][warp] = wm0;
            s_ml[rm1][warp] = wm1;
        }
        __syncthreads();

        const float row_m0 = fmaxf(fmaxf(s_ml[rm0][0], s_ml[rm0][1]), fmaxf(s_ml[rm0][2], s_ml[rm0][3]));
        const float row_m1 = fmaxf(fmaxf(s_ml[rm1][0], s_ml[rm1][1]), fmaxf(s_ml[rm1][2], s_ml[rm1][3]));
        const float new_m0 = fmaxf(m0, row_m0);
        const float new_m1 = fmaxf(m1, row_m1);
        const float scale_old0 = (l0 > 0.0f) ? expf(m0 - new_m0) : 0.0f;
        const float scale_old1 = (l1 > 0.0f) ? expf(m1 - new_m1) : 0.0f;

        const float p00 = (sc0 > -1e29f) ? expf(sc0 - new_m0) : 0.0f;
        const float p01 = (sc1 > -1e29f) ? expf(sc1 - new_m0) : 0.0f;
        const float p10 = (sc2 > -1e29f) ? expf(sc2 - new_m1) : 0.0f;
        const float p11 = (sc3 > -1e29f) ? expf(sc3 - new_m1) : 0.0f;
        s_P[rm0][col0]     = __float2half_rn(p00);
        s_P[rm0][col0 + 1] = __float2half_rn(p01);
        s_P[rm1][col0]     = __float2half_rn(p10);
        s_P[rm1][col0 + 1] = __float2half_rn(p11);

        float wl0 = p00 + p01;
        float wl1 = p10 + p11;
        wl0 += __shfl_xor_sync(0xFFFFFFFFu, wl0, 1);
        wl0 += __shfl_xor_sync(0xFFFFFFFFu, wl0, 2);
        wl1 += __shfl_xor_sync(0xFFFFFFFFu, wl1, 1);
        wl1 += __shfl_xor_sync(0xFFFFFFFFu, wl1, 2);
        if (lt == 0) {
            s_ml[rm0][4 + warp] = wl0;
            s_ml[rm1][4 + warp] = wl1;
        }
        __syncthreads();

        l0 = l0 * scale_old0 + (s_ml[rm0][4] + s_ml[rm0][5] + s_ml[rm0][6] + s_ml[rm0][7]);
        l1 = l1 * scale_old1 + (s_ml[rm1][4] + s_ml[rm1][5] + s_ml[rm1][6] + s_ml[rm1][7]);
        m0 = new_m0;
        m1 = new_m1;

        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            o_reg[ni][0] *= scale_old0;
            o_reg[ni][1] *= scale_old0;
            o_reg[ni][2] *= scale_old1;
            o_reg[ni][3] *= scale_old1;
        }

        // 4. Load up to 32 V tokens transposed into s_VT[256][40] FP16
        {
            const int tk = tid >> 2;
            const int lane4 = tid & 3;
            const int bj = tk >> 2;
            const int koff = tk & 3;
            if (bj < n_blks) {
                const int kv_pos = s_meta[8 + bj] * 4 + koff;
                qsa_load_kv_tok_to_f16_col(v_cache_data, v_cache_scale, kv_h, kv_pos, max_seq, kv_mode, lane4 * 2, tk, s_VT);
                qsa_load_kv_tok_to_f16_col(v_cache_data, v_cache_scale, kv_h, kv_pos, max_seq, kv_mode, lane4 * 2 + 1, tk, s_VT);
            } else {
                const int d0 = lane4 * 64;
                #pragma unroll
                for (int i = 0; i < 64; ++i) s_VT[d0 + i][tk] = __float2half_rn(0.0f);
            }
        }
        __syncthreads();

        // 5. Accumulate O[16, 64] += P[16, 32] @ V[32, 64] via 419 TFLOPS FP16 m16n8k16!
        #pragma unroll
        for (int k0 = 0; k0 < 32; k0 += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_P[rm0][k0 + 2 * lt]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_P[rm1][k0 + 2 * lt]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_P[rm0][k0 + 8 + 2 * lt]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_P[rm1][k0 + 8 + 2 * lt]);
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int d_base = warp * 64 + ni * 8;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_VT[d_base + g][k0 + 2 * lt]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_VT[d_base + g][k0 + 8 + 2 * lt]);
                qsa_mma_m16n8k16_f16_f32(o_reg[ni][0], o_reg[ni][1], o_reg[ni][2], o_reg[ni][3], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    // --- Final Causal Tail Tile ---
    const int tail_base = ((start_pos + t0 + 1) >> 2) * 4;
    const int pos_last = start_pos + t0 + valid_toks - 1;
    const int n_tail_span = pos_last - tail_base + 1;
    if (n_tail_span > 0) {
        {
            const int tk = tid >> 2;
            const int lane4 = tid & 3;
            if (tk < n_tail_span) {
                qsa_load_kv_tok_to_f16_row(k_cache_data, k_cache_scale, kv_h, tail_base + tk, max_seq, kv_mode, lane4 * 2, s_K[tk]);
                qsa_load_kv_tok_to_f16_row(k_cache_data, k_cache_scale, kv_h, tail_base + tk, max_seq, kv_mode, lane4 * 2 + 1, s_K[tk]);
            } else {
                uint4* dst = reinterpret_cast<uint4*>(s_K[tk] + lane4 * 64);
                #pragma unroll
                for (int u = 0; u < 8; ++u) dst[u] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
        const int c_base = warp * 8;
        #pragma unroll
        for (int k0 = 0; k0 < 256; k0 += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[rm0][k0 + 2 * lt]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[rm1][k0 + 2 * lt]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[rm0][k0 + 8 + 2 * lt]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[rm1][k0 + 8 + 2 * lt]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_K[c_base + g][k0 + 2 * lt]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_K[c_base + g][k0 + 8 + 2 * lt]);
            qsa_mma_m16n8k16_f16_f32(sc0, sc1, sc2, sc3, a0, a1, a2, a3, b0, b1);
        }

        const int qpos0 = start_pos + t0;
        const int qpos1 = start_pos + t0 + 1;
        const int tlo0 = ((qpos0 + 1) >> 2) * 4;
        const int tlo1 = ((qpos1 + 1) >> 2) * 4;
        const int col0 = c_base + 2 * lt;
        const int kvp0 = tail_base + col0;
        const int kvp1 = kvp0 + 1;
        if (!(col0 < n_tail_span && kvp0 >= tlo0 && kvp0 <= qpos0)) sc0 = -1e30f;
        if (!((col0 + 1) < n_tail_span && kvp1 >= tlo0 && kvp1 <= qpos0)) sc1 = -1e30f;
        if (!(valid_toks > 1 && col0 < n_tail_span && kvp0 >= tlo1 && kvp0 <= qpos1)) sc2 = -1e30f;
        if (!(valid_toks > 1 && (col0 + 1) < n_tail_span && kvp1 >= tlo1 && kvp1 <= qpos1)) sc3 = -1e30f;

        float wm0 = fmaxf(sc0, sc1);
        float wm1 = fmaxf(sc2, sc3);
        wm0 = fmaxf(wm0, __shfl_xor_sync(0xFFFFFFFFu, wm0, 1));
        wm0 = fmaxf(wm0, __shfl_xor_sync(0xFFFFFFFFu, wm0, 2));
        wm1 = fmaxf(wm1, __shfl_xor_sync(0xFFFFFFFFu, wm1, 1));
        wm1 = fmaxf(wm1, __shfl_xor_sync(0xFFFFFFFFu, wm1, 2));
        if (lt == 0) {
            s_ml[rm0][warp] = wm0;
            s_ml[rm1][warp] = wm1;
        }
        __syncthreads();

        const float row_m0 = fmaxf(fmaxf(s_ml[rm0][0], s_ml[rm0][1]), fmaxf(s_ml[rm0][2], s_ml[rm0][3]));
        const float row_m1 = fmaxf(fmaxf(s_ml[rm1][0], s_ml[rm1][1]), fmaxf(s_ml[rm1][2], s_ml[rm1][3]));
        const float new_m0 = fmaxf(m0, row_m0);
        const float new_m1 = fmaxf(m1, row_m1);
        const float scale_old0 = (l0 > 0.0f) ? expf(m0 - new_m0) : 0.0f;
        const float scale_old1 = (l1 > 0.0f) ? expf(m1 - new_m1) : 0.0f;

        const float p00 = (sc0 > -1e29f) ? expf(sc0 - new_m0) : 0.0f;
        const float p01 = (sc1 > -1e29f) ? expf(sc1 - new_m0) : 0.0f;
        const float p10 = (sc2 > -1e29f) ? expf(sc2 - new_m1) : 0.0f;
        const float p11 = (sc3 > -1e29f) ? expf(sc3 - new_m1) : 0.0f;
        s_P[rm0][col0]     = __float2half_rn(p00);
        s_P[rm0][col0 + 1] = __float2half_rn(p01);
        s_P[rm1][col0]     = __float2half_rn(p10);
        s_P[rm1][col0 + 1] = __float2half_rn(p11);

        float wl0 = p00 + p01;
        float wl1 = p10 + p11;
        wl0 += __shfl_xor_sync(0xFFFFFFFFu, wl0, 1);
        wl0 += __shfl_xor_sync(0xFFFFFFFFu, wl0, 2);
        wl1 += __shfl_xor_sync(0xFFFFFFFFu, wl1, 1);
        wl1 += __shfl_xor_sync(0xFFFFFFFFu, wl1, 2);
        if (lt == 0) {
            s_ml[rm0][4 + warp] = wl0;
            s_ml[rm1][4 + warp] = wl1;
        }
        __syncthreads();

        l0 = l0 * scale_old0 + (s_ml[rm0][4] + s_ml[rm0][5] + s_ml[rm0][6] + s_ml[rm0][7]);
        l1 = l1 * scale_old1 + (s_ml[rm1][4] + s_ml[rm1][5] + s_ml[rm1][6] + s_ml[rm1][7]);
        m0 = new_m0;
        m1 = new_m1;

        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            o_reg[ni][0] *= scale_old0;
            o_reg[ni][1] *= scale_old0;
            o_reg[ni][2] *= scale_old1;
            o_reg[ni][3] *= scale_old1;
        }

        {
            const int tk = tid >> 2;
            const int lane4 = tid & 3;
            if (tk < n_tail_span) {
                qsa_load_kv_tok_to_f16_col(v_cache_data, v_cache_scale, kv_h, tail_base + tk, max_seq, kv_mode, lane4 * 2, tk, s_VT);
                qsa_load_kv_tok_to_f16_col(v_cache_data, v_cache_scale, kv_h, tail_base + tk, max_seq, kv_mode, lane4 * 2 + 1, tk, s_VT);
            } else {
                const int d0 = lane4 * 64;
                #pragma unroll
                for (int i = 0; i < 64; ++i) s_VT[d0 + i][tk] = __float2half_rn(0.0f);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int k0 = 0; k0 < 32; k0 += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_P[rm0][k0 + 2 * lt]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_P[rm1][k0 + 2 * lt]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_P[rm0][k0 + 8 + 2 * lt]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_P[rm1][k0 + 8 + 2 * lt]);
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int d_base = warp * 64 + ni * 8;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_VT[d_base + g][k0 + 2 * lt]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_VT[d_base + g][k0 + 8 + 2 * lt]);
                qsa_mma_m16n8k16_f16_f32(o_reg[ni][0], o_reg[ni][1], o_reg[ni][2], o_reg[ni][3], a0, a1, a2, a3, b0, b1);
            }
        }
    }

    // --- Epilogue: O_final * sigmoid(gate) -> attn_out [T, 16, 256] BF16 ---
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const int qh = kv_h * 8 + g;

    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        const int col0 = warp * 64 + ni * 8 + 2 * lt;
        {
            const int64_t g_base = (static_cast<int64_t>(t0) * 16 + qh) * 512 + 256 + col0;
            const __nv_bfloat162 gb = *reinterpret_cast<const __nv_bfloat162*>(q_proj_buf + g_base);
            const float2 gf = __bfloat1622float2(gb);
            const float y0 = (o_reg[ni][0] * inv_l0) / (1.0f + expf(-gf.x));
            const float y1 = (o_reg[ni][1] * inv_l0) / (1.0f + expf(-gf.y));
            *reinterpret_cast<__nv_bfloat162*>(
                attn_out + (static_cast<int64_t>(t0) * 16 + qh) * 256 + col0
            ) = __float22bfloat162_rn(make_float2(y0, y1));
        }
        if (valid_toks > 1) {
            const int64_t g_base = (static_cast<int64_t>(t0 + 1) * 16 + qh) * 512 + 256 + col0;
            const __nv_bfloat162 gb = *reinterpret_cast<const __nv_bfloat162*>(q_proj_buf + g_base);
            const float2 gf = __bfloat1622float2(gb);
            const float y0 = (o_reg[ni][2] * inv_l1) / (1.0f + expf(-gf.x));
            const float y1 = (o_reg[ni][3] * inv_l1) / (1.0f + expf(-gf.y));
            *reinterpret_cast<__nv_bfloat162*>(
                attn_out + (static_cast<int64_t>(t0 + 1) * 16 + qh) * 256 + col0
            ) = __float22bfloat162_rn(make_float2(y0, y1));
        }
    }
}

// ============================================================================
// Phase 4 Kernel 9A: qsa_indexer_topk_mxfp8_fast_stage1_kernel
// ============================================================================
// 256-CTA LDG.256 streaming MXFP8 k_bar scorer for W=1..16 simultaneously!
//   - Reads k_bar_q (322 MiB @ 1M) ONCE across ALL W tokens via 100%-coalesced
//     1024 B/warp LDG.256 (4 lanes = 1 block of 128 B E4M3 + 4 B UE8M0)!
//   - ZERO global atomics: writes compact FP16 scores [W, scores_stride] (512 KiB/tok
//     @ 1M -> stays 100% L2-resident for Stage 2!).
//   - Short-circuits immediately when max_comp <= 512 (dense regime <= 2048).
//   - Grid: (256, 1, 1), Block: (256, 1, 1), Static PDL CUDA Graph safe!
// ============================================================================
struct __align__(32) qsa_u64x4 {
    uint64_t a, b, c, d;
};

__device__ __forceinline__ qsa_u64x4 qsa_ldg256_nc(const void* ptr) {
    qsa_u64x4 out;
    asm volatile(
        "ld.global.nc.v4.u64 {%0, %1, %2, %3}, [%4];\n"
        : "=l"(out.a), "=l"(out.b), "=l"(out.c), "=l"(out.d)
        : "l"(ptr)
    );
    return out;
}

extern "C" __global__ void __launch_bounds__(256, 3) qsa_indexer_topk_mxfp8_fast_stage1_kernel(
    const __nv_bfloat16* __restrict__ iq_buf,       // [W, 4, 128] BF16
    const uint8_t* __restrict__ k_bar_q,            // [max_blocks, 128] E4M3
    const uint8_t* __restrict__ k_bar_s,            // [max_blocks, 4]   UE8M0
    uint16_t* __restrict__ scores_fp16_out,         // [W, scores_stride] FP16 bits
    const int* start_pos_ptr,
    int start_pos_scalar,
    int W,                                          // 1..16
    int scores_stride
) {
    pdl_wait();
    pdl_launch_dependents();

    const int start_pos = start_pos_ptr ? *start_pos_ptr : start_pos_scalar;
    const int max_comp = (start_pos + W) >> 2;
    if (max_comp <= 512) return;

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                     // 0..7
    const int lane = tid & 31;                     // 0..31
    const int blk_in_warp = lane >> 2;             // 0..7 (8 blocks/warp!)
    const int seg = lane & 3;                      // 0..3 (32 dims/lane = 1 LDG.256!)

    // Cache all W x 4 x 128 query heads in SMEM as FP16 (<= 16 KiB for W=16!)
    __shared__ __half2 s_q[16][4][64]; // [W][head][64 half2 = 128 dims]
    const int total_h2 = W * 256;      // W * 4 * 64 half2
    for (int idx = tid; idx < total_h2; idx += 256) {
        const int t = idx >> 8;
        const int rem = idx & 255;
        const int h = rem >> 6;
        const int c2 = rem & 63;
        const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(
            iq_buf + (static_cast<int64_t>(t) * 4 + h) * 128 + c2 * 2
        );
        const float2 f2 = __bfloat1622float2(b2);
        s_q[t][h][c2] = __floats2half2_rn(f2.x, f2.y);
    }
    __syncthreads();

    const float inv_sqrt128 = 0.08838834764831845f;
    const int b_start = (static_cast<int>(blockIdx.x) * 8 + warp) * 8 + blk_in_warp;
    const int b_step = static_cast<int>(gridDim.x) * 64; // 256 * 64 = 16,384 blocks/iter!
    const int c2_base = seg * 16; // 16 half2 = 32 dims

    for (int b = b_start; b < max_comp; b += b_step) {
        // 1x LDG.256 (32 E4M3 bytes = 32 dims) + 1 UE8M0 scale byte!
        const qsa_u64x4 raw = qsa_ldg256_nc(k_bar_q + static_cast<int64_t>(b) * 128 + seg * 32);
        const float sc = qsa_ue8m0_to_f32(__ldg(k_bar_s + static_cast<int64_t>(b) * 4 + seg));
        const uint32_t words[8] = {
            static_cast<uint32_t>(raw.a), static_cast<uint32_t>(raw.a >> 32),
            static_cast<uint32_t>(raw.b), static_cast<uint32_t>(raw.b >> 32),
            static_cast<uint32_t>(raw.c), static_cast<uint32_t>(raw.c >> 32),
            static_cast<uint32_t>(raw.d), static_cast<uint32_t>(raw.d >> 32),
        };
        __half2 k_h2[16];
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            uint32_t h_lo, h_hi;
            asm("{ cvt.rn.f16x2.e4m3x2 %0, %1; }\n" : "=r"(h_lo) : "h"(static_cast<uint16_t>(words[w] & 0xFFFFu)));
            asm("{ cvt.rn.f16x2.e4m3x2 %0, %1; }\n" : "=r"(h_hi) : "h"(static_cast<uint16_t>(words[w] >> 16)));
            k_h2[w * 2]     = *reinterpret_cast<const __half2*>(&h_lo);
            k_h2[w * 2 + 1] = *reinterpret_cast<const __half2*>(&h_hi);
        }

        // Reuse this dequantized K-block across ALL W tokens!
        for (int t = 0; t < W; ++t) {
            const int n_comp_t = (start_pos + t + 1) >> 2;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            if (b < n_comp_t) {
                __half2 a0 = __floats2half2_rn(0.0f, 0.0f);
                __half2 a1 = __floats2half2_rn(0.0f, 0.0f);
                __half2 a2 = __floats2half2_rn(0.0f, 0.0f);
                __half2 a3 = __floats2half2_rn(0.0f, 0.0f);
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const __half2 kv = k_h2[i];
                    a0 = __hfma2(s_q[t][0][c2_base + i], kv, a0);
                    a1 = __hfma2(s_q[t][1][c2_base + i], kv, a1);
                    a2 = __hfma2(s_q[t][2][c2_base + i], kv, a2);
                    a3 = __hfma2(s_q[t][3][c2_base + i], kv, a3);
                }
                const float2 f0 = __half22float2(a0);
                const float2 f1 = __half22float2(a1);
                const float2 f2 = __half22float2(a2);
                const float2 f3 = __half22float2(a3);
                d0 = (f0.x + f0.y) * sc;
                d1 = (f1.x + f1.y) * sc;
                d2 = (f2.x + f2.y) * sc;
                d3 = (f3.x + f3.y) * sc;
            }
            // Reduce 4 lanes (128 dims = 1 compressed block)
            d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, 1);
            d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, 2);
            d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, 1);
            d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, 2);
            d2 += __shfl_xor_sync(0xFFFFFFFFu, d2, 1);
            d2 += __shfl_xor_sync(0xFFFFFFFFu, d2, 2);
            d3 += __shfl_xor_sync(0xFFFFFFFFu, d3, 1);
            d3 += __shfl_xor_sync(0xFFFFFFFFu, d3, 2);

            if (seg == 0 && b < n_comp_t) {
                float score = (fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f)) * inv_sqrt128;
                if (!(score >= 0.0f)) score = 0.0f;
                const __half h = __float2half_rn(fminf(score, 65504.0f));
                scores_fp16_out[static_cast<int64_t>(t) * scores_stride + b] =
                    *reinterpret_cast<const uint16_t*>(&h);
            }
        }
    }
}

// ============================================================================
// Phase 4 Kernel 9B: qsa_indexer_topk_fp16_fast_stage2_kernel
// ============================================================================
// Deterministic 2-level FP16 (11-bit + 4-bit = exact 15-bit) SMEM Radix Top-512
// with deterministic lowest-block-ID tie-break + 512-element ascending bitonic sort!
// Reads L2-resident scores_fp16 via uint4 (8 FP16s/thread x 512 threads = 4096/iter).
// Grid: (1, W, 1), Block: (512, 1, 1), Static PDL CUDA Graph safe!
// ============================================================================
extern "C" __global__ void __launch_bounds__(512, 2) qsa_indexer_topk_fp16_fast_stage2_kernel(
    const uint16_t* __restrict__ scores_fp16,       // [W, scores_stride]
    int* __restrict__ selected_blocks,              // [W, 512]
    int* __restrict__ num_selected,                 // [W]
    const int* start_pos_ptr,
    int start_pos_scalar,
    int scores_stride
) {
    pdl_wait();
    pdl_launch_dependents();

    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x); // 0..511
    const int start_pos = start_pos_ptr ? *start_pos_ptr : start_pos_scalar;
    const int n_comp = (start_pos + t + 1) >> 2;

    int* dst = selected_blocks + static_cast<int64_t>(t) * 512;
    if (n_comp <= 512) {
        if (tid < n_comp) dst[tid] = tid;
        if (tid == 0) num_selected[t] = n_comp;
        return;
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ union {
        uint32_t hist[2048];
        uint32_t tb_cand[2048];
    } s_buf;
    __shared__ uint32_t s_sub[16];
    __shared__ uint32_t s_scan[16];
    __shared__ int s_sel[512];
    __shared__ uint32_t s_meta[8];
    // s_meta: [0]=tb11, [1]=gt1_cnt, [2]=tb_cnt/sub_tb, [3]=exact_h15, [4]=wr_gt, [5]=rem_exact, [6]=tb_wr, [7]=chunk_hits

    #pragma unroll
    for (int i = tid; i < 2048; i += 512) s_buf.hist[i] = 0u;
    if (tid < 16) s_sub[tid] = 0u;
    __syncthreads();

    const uint16_t* row = scores_fp16 + static_cast<int64_t>(t) * scores_stride;
    const int vec8_end = n_comp & ~7;

    // Pass 1: 11-bit top-bits histogram with register zero-counter
    uint32_t zero_cnt = 0u;
    for (int b = tid * 8; b < vec8_end; b += 512 * 8) {
        const uint4 raw = *reinterpret_cast<const uint4*>(row + b);
        const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (w[i] == 0u) {
                zero_cnt += 2u;
            } else {
                const uint32_t b0 = ((w[i] & 0xFFFFu) >> 4) & 0x7FFu;
                const uint32_t b1 = (w[i] >> 20) & 0x7FFu;
                if (b0 == 0u) zero_cnt += 1u; else atomicAdd(&s_buf.hist[b0], 1u);
                if (b1 == 0u) zero_cnt += 1u; else atomicAdd(&s_buf.hist[b1], 1u);
            }
        }
    }
    for (int b = vec8_end + tid; b < n_comp; b += 512) {
        const uint32_t bin = (row[b] >> 4) & 0x7FFu;
        if (bin == 0u) zero_cnt += 1u;
        else atomicAdd(&s_buf.hist[bin], 1u);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        zero_cnt += __shfl_xor_sync(0xFFFFFFFFu, zero_cnt, off);
    }
    if (lane == 0 && zero_cnt > 0u) {
        atomicAdd(&s_buf.hist[0], zero_cnt);
    }
    __syncthreads();

    // Parallel descending scan over 2048 bins (512 threads x 4 bins/thread)
    {
        const int b_top = 2047 - tid * 4;
        const uint32_t my_sum = s_buf.hist[b_top] + s_buf.hist[b_top - 1] + s_buf.hist[b_top - 2] + s_buf.hist[b_top - 3];
        uint32_t wi = my_sum;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t up = __shfl_up_sync(0xFFFFFFFFu, wi, off);
            if (lane >= off) wi += up;
        }
        const uint32_t we = wi - my_sum;
        if (lane == 31) s_scan[warp] = wi;
        __syncthreads();
        if (tid == 0) {
            uint32_t run = 0u;
            for (int w = 0; w < 16; ++w) {
                uint32_t v = s_scan[w];
                s_scan[w] = run;
                run += v;
            }
        }
        __syncthreads();
        const uint32_t base = s_scan[warp] + we;
        if (base < 512u && base + my_sum >= 512u) {
            uint32_t acc = base;
            for (int j = 0; j < 4; ++j) {
                uint32_t c = s_buf.hist[b_top - j];
                if (acc + c >= 512u) {
                    s_meta[0] = static_cast<uint32_t>(b_top - j);
                    s_meta[1] = acc;
                    s_meta[2] = c;
                    s_meta[4] = 0u;
                    s_meta[6] = 0u;
                    break;
                }
                acc += c;
            }
        }
    }
    __syncthreads();

    const uint32_t tb11 = s_meta[0];
    const uint32_t gt1_cnt = s_meta[1];
    const uint32_t tb_cnt = s_meta[2];
    const bool use_smem_tb = (tb_cnt <= 2048u) && (n_comp < (1 << 24));

    // Pass 2: Collect strictly-greater (bin > tb11) + composite keys ((15-sub)<<24)|b for bin == tb11
    auto pass2_elem = [&](int b, uint16_t h) {
        const uint32_t bin = (h >> 4) & 0x7FFu;
        if (bin > tb11) {
            uint32_t idx = atomicAdd(&s_meta[4], 1u);
            if (idx < 512u) s_sel[idx] = b;
        } else if (bin == tb11) {
            if (use_smem_tb) {
                uint32_t idx = atomicAdd(&s_meta[6], 1u);
                if (idx < 2048u) {
                    s_buf.tb_cand[idx] = ((15u - (static_cast<uint32_t>(h) & 15u)) << 24) | static_cast<uint32_t>(b);
                }
            } else {
                atomicAdd(&s_sub[h & 15u], 1u);
            }
        }
    };
    for (int b = tid * 8; b < vec8_end; b += 512 * 8) {
        const uint4 raw = *reinterpret_cast<const uint4*>(row + b);
        const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (tb11 > 0u && w[i] == 0u) continue;
            pass2_elem(b + i * 2, static_cast<uint16_t>(w[i] & 0xFFFFu));
            pass2_elem(b + i * 2 + 1, static_cast<uint16_t>(w[i] >> 16));
        }
    }
    for (int b = vec8_end + tid; b < n_comp; b += 512) {
        pass2_elem(b, row[b]);
    }
    __syncthreads();

    if (gt1_cnt < 512u) {
        const uint32_t need = 512u - gt1_cnt;
        if (use_smem_tb) {
            if (tb_cnt <= 512u) {
                uint32_t key = (static_cast<uint32_t>(tid) < tb_cnt) ? s_buf.tb_cand[tid] : 0xFFFFFFFFu;
                #pragma unroll
                for (int k = 2; k <= 32; k <<= 1) {
                    const bool asc = ((tid & k) == 0);
                    #pragma unroll
                    for (int j = k >> 1; j > 0; j >>= 1) {
                        const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, key, j);
                        const bool want_max = (((tid & j) != 0) == asc);
                        key = want_max ? max(key, other) : min(key, other);
                    }
                }
                for (int k = 64; k <= 512; k <<= 1) {
                    const bool asc = ((tid & k) == 0);
                    for (int j = k >> 1; j >= 32; j >>= 1) {
                        s_buf.tb_cand[tid] = key;
                        __syncthreads();
                        const uint32_t other = s_buf.tb_cand[tid ^ j];
                        const bool want_max = (((tid & j) != 0) == asc);
                        key = want_max ? max(key, other) : min(key, other);
                        __syncthreads();
                    }
                    #pragma unroll
                    for (int j = 16; j > 0; j >>= 1) {
                        const uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, key, j);
                        const bool want_max = (((tid & j) != 0) == asc);
                        key = want_max ? max(key, other) : min(key, other);
                    }
                }
                if (static_cast<uint32_t>(tid) < need) {
                    s_sel[gt1_cnt + static_cast<uint32_t>(tid)] = static_cast<int>(key & 0x00FFFFFFu);
                }
            } else {
                const uint32_t sort_n = (tb_cnt <= 1024u) ? 1024u : 2048u;
                for (uint32_t i = tb_cnt + static_cast<uint32_t>(tid); i < sort_n; i += 512u) {
                    s_buf.tb_cand[i] = 0xFFFFFFFFu;
                }
                __syncthreads();
                const uint32_t half_n = sort_n >> 1;
                for (uint32_t k = 2u; k <= sort_n; k <<= 1) {
                    for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                        for (uint32_t p = static_cast<uint32_t>(tid); p < half_n; p += 512u) {
                            const uint32_t lo = ((p & ~(j - 1u)) << 1) | (p & (j - 1u));
                            const uint32_t hi = lo | j;
                            const bool asc = ((lo & k) == 0u);
                            const uint32_t v0 = s_buf.tb_cand[lo];
                            const uint32_t v1 = s_buf.tb_cand[hi];
                            if ((asc && v0 > v1) || (!asc && v0 < v1)) {
                                s_buf.tb_cand[lo] = v1;
                                s_buf.tb_cand[hi] = v0;
                            }
                        }
                        __syncthreads();
                    }
                }
                if (static_cast<uint32_t>(tid) < need) {
                    s_sel[gt1_cnt + static_cast<uint32_t>(tid)] = static_cast<int>(s_buf.tb_cand[tid] & 0x00FFFFFFu);
                }
            }
        } else {
            if (tid == 0) {
                uint32_t acc = gt1_cnt;
                uint32_t stb = 0u;
                for (int sb = 15; sb >= 0; --sb) {
                    uint32_t c = s_sub[sb];
                    if (acc + c >= 512u) {
                        stb = static_cast<uint32_t>(sb);
                        break;
                    }
                    acc += c;
                }
                s_meta[2] = stb;
                s_meta[3] = (tb11 << 4) | stb;
                s_meta[5] = 512u - acc;
            }
            __syncthreads();

            const uint32_t exact_h15 = s_meta[3];
            const uint32_t rem_exact = s_meta[5];

            // Step 3A: collect strictly > exact_h15 within tb11
            for (int b = tid * 8; b < vec8_end; b += 512 * 8) {
                const uint4 raw = *reinterpret_cast<const uint4*>(row + b);
                const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (tb11 > 0u && w[i] == 0u) continue;
                    const uint32_t h0 = w[i] & 0x7FFFu;
                    const uint32_t h1 = (w[i] >> 16) & 0x7FFFu;
                    if (h0 > exact_h15 && (h0 >> 4) == tb11) {
                        uint32_t idx = atomicAdd(&s_meta[4], 1u);
                        if (idx < 512u) s_sel[idx] = b + i * 2;
                    }
                    if (h1 > exact_h15 && (h1 >> 4) == tb11) {
                        uint32_t idx = atomicAdd(&s_meta[4], 1u);
                        if (idx < 512u) s_sel[idx] = b + i * 2 + 1;
                    }
                }
            }
            for (int b = vec8_end + tid; b < n_comp; b += 512) {
                const uint32_t h0 = row[b] & 0x7FFFu;
                if (h0 > exact_h15 && (h0 >> 4) == tb11) {
                    uint32_t idx = atomicAdd(&s_meta[4], 1u);
                    if (idx < 512u) s_sel[idx] = b;
                }
            }
            __syncthreads();

            // Step 3B: 8x-wider vectorized deterministic lowest-block-ID tie-break (4096 elems/iter)
            if (rem_exact > 0u) {
                uint32_t taken = 0u;
                for (int base = 0; base < n_comp; base += 512 * 8) {
                    const int b0 = base + tid * 8;
                    uint32_t mask = 0u;
                    if (b0 + 8 <= vec8_end) {
                        const uint4 raw = *reinterpret_cast<const uint4*>(row + b0);
                        const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            if ((w[i] & 0x7FFFu) == exact_h15) mask |= (1u << (i * 2));
                            if (((w[i] >> 16) & 0x7FFFu) == exact_h15) mask |= (1u << (i * 2 + 1));
                        }
                    } else {
                        for (int k = 0; k < 8; ++k) {
                            if (b0 + k < n_comp && ((row[b0 + k] & 0x7FFFu) == exact_h15)) {
                                mask |= (1u << k);
                            }
                        }
                    }
                    const uint32_t cnt = static_cast<uint32_t>(__popc(mask));
                    uint32_t wi = cnt;
                    #pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        uint32_t up = __shfl_up_sync(0xFFFFFFFFu, wi, off);
                        if (lane >= off) wi += up;
                    }
                    const uint32_t we = wi - cnt;
                    if (lane == 31) s_scan[warp] = wi;
                    __syncthreads();
                    if (tid == 0) {
                        uint32_t run = 0u;
                        for (int w = 0; w < 16; ++w) {
                            uint32_t v = s_scan[w];
                            s_scan[w] = run;
                            run += v;
                        }
                        s_meta[7] = run;
                    }
                    __syncthreads();
                    if (mask != 0u) {
                        uint32_t rank = taken + s_scan[warp] + we;
                        for (int k = 0; k < 8; ++k) {
                            if ((mask >> k) & 1u) {
                                if (rank < rem_exact) {
                                    s_sel[(512u - rem_exact) + rank] = b0 + k;
                                }
                                rank += 1u;
                            }
                        }
                    }
                    taken += s_meta[7];
                    if (taken >= rem_exact) break;
                    __syncthreads();
                }
            }
        }
    }
    __syncthreads();

    // Parallel 512-element warp-shuffle bitonic sort ascending!
    int val = s_sel[tid];
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool asc = ((tid & k) == 0);
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int other = __shfl_xor_sync(0xFFFFFFFFu, val, j);
            const bool want_max = (((tid & j) != 0) == asc);
            val = want_max ? max(val, other) : min(val, other);
        }
    }
    for (int k = 64; k <= 512; k <<= 1) {
        const bool asc = ((tid & k) == 0);
        for (int j = k >> 1; j >= 32; j >>= 1) {
            s_sel[tid] = val;
            __syncthreads();
            const int other = s_sel[tid ^ j];
            const bool want_max = (((tid & j) != 0) == asc);
            val = want_max ? max(val, other) : min(val, other);
            __syncthreads();
        }
        #pragma unroll
        for (int j = 16; j > 0; j >>= 1) {
            const int other = __shfl_xor_sync(0xFFFFFFFFu, val, j);
            const bool want_max = (((tid & j) != 0) == asc);
            val = want_max ? max(val, other) : min(val, other);
        }
    }

    dst[tid] = val;
    if (tid == 0) num_selected[t] = 512;
}

// ============================================================================
// Phase 4 Kernel 10A: qsa_build_union_blocks_kernel
// ============================================================================
// Single-warp hardware union merge of W <= 16 sorted top-512 block lists!
// Grid: (1, 1, 1), Block: (32, 1, 1), Static PDL CUDA Graph safe (< 3 us!)
// ============================================================================
extern "C" __global__ void __launch_bounds__(32) qsa_build_union_blocks_kernel(
    const int* __restrict__ selected_blocks,        // [W, 512]
    const int* __restrict__ num_selected,           // [W]
    int* __restrict__ union_blocks_out,             // [W * 512]
    uint16_t* __restrict__ union_masks_out,         // [W * 512] (bit t = tok t selects block)
    int* __restrict__ n_union_out,                  // [1]
    const int* start_pos_ptr,
    int start_pos_scalar,
    int W                                           // 1..16
) {
    pdl_wait();
    pdl_launch_dependents();

    const int lane = static_cast<int>(threadIdx.x); // 0..31
    const int start_pos = start_pos_ptr ? *start_pos_ptr : start_pos_scalar;
    const int max_comp = (start_pos + W) >> 2;

    if (max_comp <= 512) {
        // Dense regime (ctx <= 2048): direct parallel emit of 0..max_comp-1!
        for (int b = lane; b < max_comp; b += 32) {
            uint16_t msk = 0u;
            for (int t = 0; t < W; ++t) {
                if (b < ((start_pos + t + 1) >> 2)) {
                    msk |= static_cast<uint16_t>(1u << t);
                }
            }
            union_blocks_out[b] = b;
            union_masks_out[b] = msk;
        }
        if (lane == 0) n_union_out[0] = max_comp;
        return;
    }

    // Sparse regime (> 2048): 16-lane hardware __reduce_min_sync + __ballot_sync merge!
    int ptr = 0;
    int nsel = (lane < W) ? num_selected[lane] : 0;
    int cur_b = (lane < W && nsel > 0) ? selected_blocks[static_cast<int64_t>(lane) * 512] : 0x7FFFFFFF;
    int n_u = 0;
    while (true) {
        const int min_b = __reduce_min_sync(0xFFFFFFFFu, cur_b);
        if (min_b == 0x7FFFFFFF) break;
        const unsigned msk = __ballot_sync(0xFFFFFFFFu, cur_b == min_b);
        if (lane == 0) {
            union_blocks_out[n_u] = min_b;
            union_masks_out[n_u] = static_cast<uint16_t>(msk & 0xFFFFu);
        }
        if (cur_b == min_b) {
            ++ptr;
            cur_b = (ptr < nsel) ? selected_blocks[static_cast<int64_t>(lane) * 512 + ptr] : 0x7FFFFFFF;
        }
        ++n_u;
    }
    if (lane == 0) n_union_out[0] = n_u;
}

// ============================================================================
// Phase 4 Kernel 10B: qsa_verify_union_sparse_attn_splitk_kernel
// ============================================================================
// Split-K Union-Block Grouped Sparse d=256 Attention for W=1..16 Verify!
//   - Reads each shared FP4/FP8/BF16 KV block ONCE across ALL 8 Q-heads x W tokens
//     (64x KV reuse @ W=8!) using exact FP32 SMEM K/V (zero outlier precision loss!).
//   - Processes W in tiles of <= 8 tokens (register-tiled o[8][8] -> 0 spills for all W=1..16!).
//   - Writes standard (part_o, part_m, part_l) consumed directly by qsa_sparse_attn_reduce_gate_kernel!
//   - Grid: (num_splits, 2, 1) (e.g. num_splits = 64 -> 128 CTAs!), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 2) qsa_verify_union_sparse_attn_splitk_kernel(
    const __nv_bfloat16* __restrict__ q_in,         // [W, 16, 256]
    const void* __restrict__ k_cache_data,
    const void* __restrict__ k_cache_scale,
    const void* __restrict__ v_cache_data,
    const void* __restrict__ v_cache_scale,
    const int* __restrict__ union_blocks,           // [max_union]
    const uint16_t* __restrict__ union_masks,       // [max_union]
    const int* __restrict__ n_union_ptr,            // [1]
    float* __restrict__ part_o,                     // [W, 16, num_splits, 256]
    float* __restrict__ part_m,                     // [W, 16, num_splits]
    float* __restrict__ part_l,                     // [W, 16, num_splits]
    const int* start_pos_ptr,
    int start_pos_scalar,
    int W,                                          // 1..16
    int max_seq,
    int kv_mode,
    int num_splits
) {
    pdl_wait();
    pdl_launch_dependents();

    const int split_id = static_cast<int>(blockIdx.x); // 0..num_splits-1
    const int kv_h     = static_cast<int>(blockIdx.y); // 0..1
    const int tid      = static_cast<int>(threadIdx.x); // 0..255
    const int warp     = tid >> 5;                     // 0..7 -> Q-head kv_h*8 + warp!
    const int lane     = tid & 31;                     // 0..31 -> dims lane*8 .. lane*8+7!
    const int q_h      = kv_h * 8 + warp;
    const int d0       = lane * 8;

    const int start_pos = start_pos_ptr ? *start_pos_ptr : start_pos_scalar;
    const int n_union = n_union_ptr[0];

    __shared__ float s_k[4][256];      // 4 KiB FP32 (exact Silicon Law #4!)
    __shared__ float s_v[4][256];      // 4 KiB FP32
    __shared__ __nv_bfloat16 s_q[8][8][256]; // 32 KiB BF16 ([tile<=8][8 Q-heads][256])

    const float scale = 0.0625f; // 1 / sqrt(256)

    for (int t0 = 0; t0 < W; t0 += 8) {
        const int tb = min(8, W - t0);
        // Load Q[t0..t0+tb-1, kv_h*8..+7, 256] into SMEM
        for (int tl = 0; tl < tb; ++tl) {
            const uint4 qraw = *reinterpret_cast<const uint4*>(
                q_in + (static_cast<int64_t>(t0 + tl) * 16 + q_h) * 256 + d0
            );
            *reinterpret_cast<uint4*>(&s_q[tl][warp][d0]) = qraw;
        }
        __syncthreads();

        float o_acc[8][8];
        float m_acc[8];
        float l_acc[8];
        #pragma unroll
        for (int tl = 0; tl < 8; ++tl) {
            m_acc[tl] = -1e30f;
            l_acc[tl] = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) o_acc[tl][j] = 0.0f;
        }

        // Main loop over union blocks assigned to this split via W-invariant `(b % num_splits) == split_id`!
        // Guarantees 0-ULP identical split reduction across W=1 == W=4 == W=8 == W=16!
        for (int u = 0; u < n_union; ++u) {
            const int b = union_blocks[u];
            if ((b % num_splits) != split_id) continue;
            const unsigned msk_all = (static_cast<unsigned>(union_masks[u]) >> t0) & ((1u << tb) - 1u);
            if (msk_all == 0u) continue;
            load_kv_4tok_to_smem(
                k_cache_data, k_cache_scale, v_cache_data, v_cache_scale,
                kv_h, b * 4, max_seq, kv_mode, tid, s_k, s_v
            );
            __syncthreads();

            #pragma unroll
            for (int tl = 0; tl < 8; ++tl) {
                if ((msk_all & (1u << tl)) == 0u) continue;
                const uint4 qraw = *reinterpret_cast<const uint4*>(&s_q[tl][warp][d0]);
                const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qraw);
                float qf[8];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f2 = __bfloat1622float2(qb[i]);
                    qf[2 * i]     = f2.x * scale;
                    qf[2 * i + 1] = f2.y * scale;
                }

                #pragma unroll
                for (int koff = 0; koff < 4; ++koff) {
                    const float4 k0 = *reinterpret_cast<const float4*>(s_k[koff] + d0);
                    const float4 k1 = *reinterpret_cast<const float4*>(s_k[koff] + d0 + 4);
                    float dot = fmaf(qf[0], k0.x, fmaf(qf[1], k0.y, fmaf(qf[2], k0.z, qf[3] * k0.w)));
                    dot = fmaf(qf[4], k1.x, fmaf(qf[5], k1.y, fmaf(qf[6], k1.z, fmaf(qf[7], k1.w, dot))));
                    const float score = warp_reduce_sum(dot);

                    const float m_old = m_acc[tl];
                    const float m_new = fmaxf(m_old, score);
                    const float alpha = (l_acc[tl] > 0.0f) ? expf(m_old - m_new) : 0.0f;
                    const float p     = expf(score - m_new);
                    l_acc[tl] = l_acc[tl] * alpha + p;
                    m_acc[tl] = m_new;

                    const float4 v0 = *reinterpret_cast<const float4*>(s_v[koff] + d0);
                    const float4 v1 = *reinterpret_cast<const float4*>(s_v[koff] + d0 + 4);
                    o_acc[tl][0] = fmaf(p, v0.x, o_acc[tl][0] * alpha);
                    o_acc[tl][1] = fmaf(p, v0.y, o_acc[tl][1] * alpha);
                    o_acc[tl][2] = fmaf(p, v0.z, o_acc[tl][2] * alpha);
                    o_acc[tl][3] = fmaf(p, v0.w, o_acc[tl][3] * alpha);
                    o_acc[tl][4] = fmaf(p, v1.x, o_acc[tl][4] * alpha);
                    o_acc[tl][5] = fmaf(p, v1.y, o_acc[tl][5] * alpha);
                    o_acc[tl][6] = fmaf(p, v1.z, o_acc[tl][6] * alpha);
                    o_acc[tl][7] = fmaf(p, v1.w, o_acc[tl][7] * alpha);
                }
            }
            __syncthreads();
        }

        // Split 0 handles uncompressed causal tail tokens [tail_base .. start_pos + t0 + tb - 1]!
        if (split_id == 0) {
            const int tail_base = ((start_pos + t0 + 1) >> 2) * 4;
            const int pos_last  = start_pos + t0 + tb - 1;
            for (int kv_pos = tail_base; kv_pos <= pos_last; ++kv_pos) {
                load_kv_256_to_smem(k_cache_data, k_cache_scale, kv_h, kv_pos, max_seq, kv_mode, tid, s_k[0]);
                load_kv_256_to_smem(v_cache_data, v_cache_scale, kv_h, kv_pos, max_seq, kv_mode, tid, s_v[0]);
                __syncthreads();

                const float4 k0 = *reinterpret_cast<const float4*>(s_k[0] + d0);
                const float4 k1 = *reinterpret_cast<const float4*>(s_k[0] + d0 + 4);
                const float4 v0 = *reinterpret_cast<const float4*>(s_v[0] + d0);
                const float4 v1 = *reinterpret_cast<const float4*>(s_v[0] + d0 + 4);

                #pragma unroll
                for (int tl = 0; tl < 8; ++tl) {
                    if (tl >= tb) continue;
                    const int q_pos = start_pos + t0 + tl;
                    const int t_lo  = ((q_pos + 1) >> 2) * 4;
                    if (kv_pos < t_lo || kv_pos > q_pos) continue;

                    const uint4 qraw = *reinterpret_cast<const uint4*>(&s_q[tl][warp][d0]);
                    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qraw);
                    float qf[8];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 f2 = __bfloat1622float2(qb[i]);
                        qf[2 * i]     = f2.x * scale;
                        qf[2 * i + 1] = f2.y * scale;
                    }
                    float dot = fmaf(qf[0], k0.x, fmaf(qf[1], k0.y, fmaf(qf[2], k0.z, qf[3] * k0.w)));
                    dot = fmaf(qf[4], k1.x, fmaf(qf[5], k1.y, fmaf(qf[6], k1.z, fmaf(qf[7], k1.w, dot))));
                    const float score = warp_reduce_sum(dot);

                    const float m_old = m_acc[tl];
                    const float m_new = fmaxf(m_old, score);
                    const float alpha = (l_acc[tl] > 0.0f) ? expf(m_old - m_new) : 0.0f;
                    const float p     = expf(score - m_new);
                    l_acc[tl] = l_acc[tl] * alpha + p;
                    m_acc[tl] = m_new;

                    o_acc[tl][0] = fmaf(p, v0.x, o_acc[tl][0] * alpha);
                    o_acc[tl][1] = fmaf(p, v0.y, o_acc[tl][1] * alpha);
                    o_acc[tl][2] = fmaf(p, v0.z, o_acc[tl][2] * alpha);
                    o_acc[tl][3] = fmaf(p, v0.w, o_acc[tl][3] * alpha);
                    o_acc[tl][4] = fmaf(p, v1.x, o_acc[tl][4] * alpha);
                    o_acc[tl][5] = fmaf(p, v1.y, o_acc[tl][5] * alpha);
                    o_acc[tl][6] = fmaf(p, v1.z, o_acc[tl][6] * alpha);
                    o_acc[tl][7] = fmaf(p, v1.w, o_acc[tl][7] * alpha);
                }
                __syncthreads();
            }
        }

        // Write partial (O, m, l) for all tb tokens!
        #pragma unroll
        for (int tl = 0; tl < 8; ++tl) {
            if (tl >= tb) continue;
            const int64_t slot = (static_cast<int64_t>(t0 + tl) * 16 + q_h) * num_splits + split_id;
            *reinterpret_cast<float4*>(part_o + slot * 256 + d0) =
                make_float4(o_acc[tl][0], o_acc[tl][1], o_acc[tl][2], o_acc[tl][3]);
            *reinterpret_cast<float4*>(part_o + slot * 256 + d0 + 4) =
                make_float4(o_acc[tl][4], o_acc[tl][5], o_acc[tl][6], o_acc[tl][7]);
            if (lane == 0) {
                part_m[slot] = m_acc[tl];
                part_l[slot] = l_acc[tl];
            }
        }
        __syncthreads();
    }
}
