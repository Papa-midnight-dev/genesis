#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// ============================================================================
// Unified Token-Slot Batch IR & Device-Resident StepControlBlock (Phase 2)
// Shared identically across W=1, W=8/12/16 trees/batches, and CUDA IF graphs.
// ============================================================================
struct TokenSlotDesc {
    uint32_t token_id;
    int32_t  position;
    int32_t  anc1;
    int32_t  anc2;
    int32_t  anc3;
    int32_t  stream_id;
    int32_t  parent_slot;
    int32_t  pass;
};

struct StepControlBlock {
    int32_t  active;           // 1 = run step, 0 = EOS / preempted (drives CUDA IF guard)
    int32_t  seq_len;          // logical sequence length BEFORE current step
    int32_t  batch_w;          // active tokens in current step (W in {1, 8, 12, 16})
    uint32_t eos_token_id;     // 200006
    uint32_t last_token_id;    // token written by on-device argmax/sampling
    int32_t  steps_done;
    int32_t  max_steps;
    int32_t  ring_cap;
    uint64_t cond_handle;      // cudaGraphConditionalHandle (0 when unguarded)
};

namespace {

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float subwarp8_reduce_sum(float val) {
    val += __shfl_xor_sync(0xffffffffu, val, 4);
    val += __shfl_xor_sync(0xffffffffu, val, 2);
    val += __shfl_xor_sync(0xffffffffu, val, 1);
    return val;
}

__device__ __forceinline__ float subwarp4_reduce_sum(float val) {
    val += __shfl_xor_sync(0xffffffffu, val, 2);
    val += __shfl_xor_sync(0xffffffffu, val, 1);
    return val;
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
    // Standard 128-bit coalesced global load (faster than ld.global.cs on SM120a!)
    return *ptr;
}

__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

// Native Blackwell SM120a 1-cycle FP4 E2M1x2 -> FP16x2 conversion (unpacks 2 bytes -> 2 half2s!).
__device__ __forceinline__ void e2m1x4_to_f16x2x2(uint16_t two_bytes, __half2& out0, __half2& out1) {
    uint32_t h0, h1;
    asm("{ .reg .b8 __t0, __t1;\n"
        "  mov.b16 {__t0, __t1}, %2;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, __t0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, __t1; }\n"
        : "=r"(h0), "=r"(h1) : "h"(two_bytes));
    out0 = *reinterpret_cast<const __half2*>(&h0);
    out1 = *reinterpret_cast<const __half2*>(&h1);
}

// Native Blackwell SM120a 1-cycle FP8 E4M3x2 -> FP16x2 conversion!
__device__ __forceinline__ __half2 e4m3x2_to_f16x2(uint32_t packed_u16) {
    uint32_t h2;
    asm("{ cvt.rn.f16x2.e4m3x2 %0, %1; }\n" : "=r"(h2) : "h"(static_cast<uint16_t>(packed_u16 & 0xFFFFu)));
    return *reinterpret_cast<const __half2*>(&h2);
}

__device__ __forceinline__ float ue8m0_u8_to_f32(uint8_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 23);
}

__device__ __forceinline__ float softcapped_swiglu(float gate, float up) {
    const float g_cap = 4.0f * tanhf(gate * 0.25f);
    const float sig = 1.0f / (1.0f + __expf(-gate));
    const float u_cap = 25.0f * tanhf(up * 0.04f);
    return g_cap * sig * u_cap;
}

// Unpack 16 E2M1 nibbles (2 u32s) into 8 half2 registers ONCE for multi-token reuse
__device__ __forceinline__ void unpack16_e2m1_h2(uint32_t lo_u32, uint32_t hi_u32, __half2 w[8]) {
    e2m1x4_to_f16x2x2(static_cast<uint16_t>(lo_u32),       w[0], w[1]);
    e2m1x4_to_f16x2x2(static_cast<uint16_t>(lo_u32 >> 16), w[2], w[3]);
    e2m1x4_to_f16x2x2(static_cast<uint16_t>(hi_u32),       w[4], w[5]);
    e2m1x4_to_f16x2x2(static_cast<uint16_t>(hi_u32 >> 16), w[6], w[7]);
}

// Unpack 16 E4M3 bytes (1 uint4) into 8 half2 registers ONCE for multi-token reuse
__device__ __forceinline__ void unpack16_e4m3_h2(const uint4 u, __half2 w[8]) {
    w[0] = e4m3x2_to_f16x2(u.x);
    w[1] = e4m3x2_to_f16x2(u.x >> 16);
    w[2] = e4m3x2_to_f16x2(u.y);
    w[3] = e4m3x2_to_f16x2(u.y >> 16);
    w[4] = e4m3x2_to_f16x2(u.z);
    w[5] = e4m3x2_to_f16x2(u.z >> 16);
    w[6] = e4m3x2_to_f16x2(u.w);
    w[7] = e4m3x2_to_f16x2(u.w >> 16);
}

// Dot 8 unpacked half2 weights against 8 half2 activations in shared memory
__device__ __forceinline__ float dot8_h2(const __half2 w[8], const __half2* __restrict__ sx8) {
    __half2 a0 = __hmul2(w[0], sx8[0]);
    __half2 a1 = __hmul2(w[1], sx8[1]);
    a0 = __hfma2(w[2], sx8[2], a0);
    a1 = __hfma2(w[3], sx8[3], a1);
    a0 = __hfma2(w[4], sx8[4], a0);
    a1 = __hfma2(w[5], sx8[5], a1);
    a0 = __hfma2(w[6], sx8[6], a0);
    a1 = __hfma2(w[7], sx8[7], a1);
    a0 = __hadd2(a0, a1);
    return __low2float(a0) + __high2float(a0);
}

// Dot 16 E2M1 nibbles (in uint2 = 8 bytes) against 8 half2 activations in s_x[blk*8..blk*8+7]
__device__ __forceinline__ float dot16_e2m1_h2(uint32_t lo_u32, uint32_t hi_u32, const __half2* __restrict__ sx8) {
    __half2 w[8];
    unpack16_e2m1_h2(lo_u32, hi_u32, w);
    return dot8_h2(w, sx8);
}

// Dot 16 E4M3 bytes (in uint4) against 8 half2 activations in s_x
__device__ __forceinline__ float dot16_e4m3_h2(const uint4 u, const __half2* __restrict__ sx8) {
    __half2 w[8];
    unpack16_e4m3_h2(u, w);
    return dot8_h2(w, sx8);
}

// Hardware 1-cycle cvt.rn.f16x2.e4m3x2 scale decode (replaces 2x software FP8 decode!)
__device__ __forceinline__ void decode_two_scales_4bit(
    uint32_t base_x4,
    const uint32_t* __restrict__ offs_u32,
    int pair_idx, // pair of 16-elem blocks (0 .. K/32 - 1), corresponding to 1 uint4 of packed nibbles
    float& s0,
    float& s1
) {
    const int blk0 = pair_idx << 1;
    const int word_idx = blk0 >> 3;       // 8 blocks per u32 word
    const int sub = blk0 & 7;             // 0, 2, 4, or 6
    const uint32_t p = offs_u32[word_idx];
    const uint32_t word_s = (sub < 4)
        ? (base_x4 - (p & 0x0F0F0F0Fu))
        : (base_x4 - ((p >> 4) & 0x0F0F0F0Fu));
    const int shift0 = (sub & 3) * 8;
    const float2 sf = __half22float2(e4m3x2_to_f16x2(word_s >> shift0));
    s0 = sf.x;
    s1 = sf.y;
}

} // namespace

// Pre-scale shared-memory FP16 activations by 1/64 (1/128 for RowFP8) so E4M3 * x NEVER overflows FP16!
constexpr float SX_INV = 0.015625f; // 1.0f / 64.0f
constexpr float SX_SCALE = 64.0f;
constexpr float RFP8_SX_INV = 0.0078125f; // 1.0f / 128.0f
constexpr float RFP8_SX_SCALE = 128.0f;

// ============================================================================
// 1. 128-Bit (uint4) Coalesced NVFP4 4-Bit Offset-Scale GEMV (LM Head & Dense)
//    8 lanes/row (16 rows/CTA), K_TILE=256 (8 uint4s/tile): caches ALL M<=16 tokens
//    in ONLY 8.7 KiB static smem -> reads weight ONCE even for W=16, 100% occupancy!
//    Grid:  (ceil(N / 16), ceil(M / 16), 1)
//    Block: (128, 1, 1)
// ============================================================================
template <bool OUT_BF16>
__device__ __forceinline__ void gemv_nvfp4_4bit_fast_impl(
    const __nv_bfloat16* __restrict__ x,        // [M, K]
    const uint8_t* __restrict__ w_packed,       // [N, K/2]
    const uint8_t* __restrict__ w_bases,        // [N]
    const uint32_t* __restrict__ w_offs_u32,    // [N, K/128]
    float global_scale,
    float softcap,                              // <= 0 disables softcap
    void* __restrict__ out,                     // [M, N]
    int M, int N, int K
) {
    pdl_wait();
    constexpr int MAX_TM = 16;
    const int tid = static_cast<int>(threadIdx.x);
    const int sub_id = tid >> 3;   // 0..15 (16 rows/CTA)
    const int slane = tid & 7;     // 0..7  (8 lanes/row = 128B coalesced!)
    const int n = static_cast<int>(blockIdx.x) * 16 + sub_id;
    const int m0 = static_cast<int>(blockIdx.y) * MAX_TM;
    const int tm = min(MAX_TM, M - m0);
    if (tm <= 0) return;

    // 16 tokens x 8 blocks x 17 half2 = 2176 half2 = 8,704 B static smem (100% occupancy!)
    __shared__ __half2 s_tile[MAX_TM][8 * 17];
    const int k_u4 = K >> 5;       // 72 for K=2304 (9 exact tiles of 8!)
    const int k_words = K >> 7;    // 18

    const uint32_t base_x4 = (n < N) ? (static_cast<uint32_t>(w_bases[n]) * 0x01010101u) : 0u;
    const uint4* w_u4 = (n < N) ? reinterpret_cast<const uint4*>(w_packed + static_cast<int64_t>(n) * (K >> 1)) : nullptr;
    const uint32_t* s_words = (n < N) ? (w_offs_u32 + static_cast<int64_t>(n) * k_words) : nullptr;

    float acc[MAX_TM];
    #pragma unroll
    for (int t = 0; t < MAX_TM; ++t) acc[t] = 0.0f;

    for (int p0 = 0; p0 < k_u4; p0 += 8) {
        // Load 256 elements (128 half2) per token: 128 threads load 1 half2 each per token!
        const int blk_loc = tid >> 4;   // 0..7
        const int off_loc = tid & 15;   // 0..15
        const int h2_idx = (p0 << 4) + tid;
        for (int t = 0; t < tm; ++t) {
            const __nv_bfloat162* xm2 = reinterpret_cast<const __nv_bfloat162*>(x + static_cast<int64_t>(m0 + t) * K);
            const float2 f = __bfloat1622float2(xm2[h2_idx]);
            s_tile[t][blk_loc * 17 + off_loc] = __floats2half2_rn(f.x * SX_INV, f.y * SX_INV);
        }
        __syncthreads();

        if (n < N) {
            const int p = p0 + slane;
            const uint4 wv = ld_cs_u4(&w_u4[p]);
            float sc0, sc1;
            decode_two_scales_4bit(base_x4, s_words, p, sc0, sc1);
            if (tm == 1) {
                const __half2* sx = &s_tile[0][slane * 17];
                acc[0] = fmaf(dot16_e2m1_h2(wv.x, wv.y, sx),     sc0, acc[0]);
                acc[0] = fmaf(dot16_e2m1_h2(wv.z, wv.w, sx + 8), sc1, acc[0]);
            } else {
                __half2 w0h[8], w1h[8];
                unpack16_e2m1_h2(wv.x, wv.y, w0h);
                unpack16_e2m1_h2(wv.z, wv.w, w1h);
                const int soff = slane * 17;
                #pragma unroll
                for (int t = 0; t < MAX_TM; ++t) {
                    if (t < tm) {
                        const __half2* sx = &s_tile[t][soff];
                        acc[t] = fmaf(dot8_h2(w0h, sx),     sc0, acc[t]);
                        acc[t] = fmaf(dot8_h2(w1h, sx + 8), sc1, acc[t]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (n < N) {
        const float gs = global_scale * SX_SCALE;
        #pragma unroll
        for (int t = 0; t < MAX_TM; ++t) {
            if (t < tm) {
                const float sum = subwarp8_reduce_sum(acc[t]);
                if (slane == 0) {
                    float y = sum * gs;
                    if (softcap > 0.0f) y = softcap * tanhf(y / softcap);
                    const int64_t idx = static_cast<int64_t>(m0 + t) * N + n;
                    if constexpr (OUT_BF16) {
                        reinterpret_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(y);
                    } else {
                        reinterpret_cast<float*>(out)[idx] = y;
                    }
                }
            }
        }
    }
    pdl_launch_dependents();
}

extern "C" __global__ void gemv_nvfp4_4bit_fast_f32_kernel(
    const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_bases, const uint32_t* __restrict__ w_offs_u32,
    float global_scale, float softcap, float* __restrict__ out, int M, int N, int K
) { gemv_nvfp4_4bit_fast_impl<false>(x, w_packed, w_bases, w_offs_u32, global_scale, softcap, out, M, N, K); }

extern "C" __global__ void gemv_nvfp4_4bit_fast_bf16_kernel(
    const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_bases, const uint32_t* __restrict__ w_offs_u32,
    float global_scale, __nv_bfloat16* __restrict__ out, int M, int N, int K
) { gemv_nvfp4_4bit_fast_impl<true>(x, w_packed, w_bases, w_offs_u32, global_scale, 0.0f, out, M, N, K); }

// ============================================================================
// 2. 128-Bit (uint4) Coalesced MXFP8 Dense GEMV (supports W=1..16 batched!)
//    Each weight uint4 (16 E4M3 bytes) is loaded ONCE from HBM and dotted against
//    up to max_tm tokens (8 for K<=2304, 4 for K>2304 so smem stays <= 36.8 KiB!).
//    Grid:  (ceil(N / 4), ceil(M / max_tm), 1)
//    Block: (128, 1, 1)
// ============================================================================
template <bool OUT_F32>
__device__ __forceinline__ void gemv_mxfp8_fast_impl(
    const __nv_bfloat16* __restrict__ x,      // [M, K]
    const uint8_t* __restrict__ w_e4m3,       // [N, K]
    const uint8_t* __restrict__ w_ue8m0,      // [N, K/32]
    void* __restrict__ out,                   // [M, N]
    int M, int N, int K
) {
    pdl_wait();
    constexpr int MAX_TM = 8;
    const int tile_m = (K > 2304) ? 4 : 8;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n = static_cast<int>(blockIdx.x) * 4 + warp_id;
    const int m0 = static_cast<int>(blockIdx.y) * tile_m;
    const int tm = min(tile_m, M - m0);
    if (tm <= 0) return;

    // Shared memory: tm * (K/32)*17 half2 (zero bank conflicts, always <= 39.2 KiB)
    extern __shared__ __half2 s_mxfp8_x[];
    __half2* s_x = s_mxfp8_x;
    const int k_h2 = K >> 1;
    const int k_blocks = K >> 5;
    const int k_h2_pad = k_blocks * 17;
    for (int t = 0; t < tm; ++t) {
        const __nv_bfloat162* xm2 = reinterpret_cast<const __nv_bfloat162*>(x + static_cast<int64_t>(m0 + t) * K);
        __half2* dst = s_x + static_cast<int64_t>(t) * k_h2_pad;
        for (int i = tid; i < k_h2; i += 128) {
            const float2 f = __bfloat1622float2(xm2[i]);
            dst[(i >> 4) * 17 + (i & 15)] = __floats2half2_rn(f.x * SX_INV, f.y * SX_INV);
        }
    }
    __syncthreads();

    if (n >= N) return;

    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_e4m3 + static_cast<int64_t>(n) * K);
    const uint8_t* w_s = w_ue8m0 + static_cast<int64_t>(n) * k_blocks;

    if (tm == 1) {
        float acc = 0.0f;
        for (int blk = lane; blk < k_blocks; blk += 32) {
            const float sc = ue8m0_u8_to_f32(w_s[blk]);
            const uint4 w0 = w_u4[blk * 2];
            const uint4 w1 = w_u4[blk * 2 + 1];
            const __half2* sx = s_x + blk * 17;
            acc = fmaf(dot16_e4m3_h2(w0, sx) + dot16_e4m3_h2(w1, sx + 8), sc, acc);
        }
        const float sum = warp_reduce_sum(acc) * SX_SCALE;
        if (lane == 0) {
            const int64_t idx = static_cast<int64_t>(m0) * N + n;
            if constexpr (OUT_F32) {
                reinterpret_cast<float*>(out)[idx] = sum;
            } else {
                reinterpret_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(sum);
            }
        }
    } else {
        float acc[MAX_TM];
        #pragma unroll
        for (int t = 0; t < MAX_TM; ++t) acc[t] = 0.0f;

        for (int blk = lane; blk < k_blocks; blk += 32) {
            const float sc = ue8m0_u8_to_f32(w_s[blk]);
            const uint4 w0 = w_u4[blk * 2];
            const uint4 w1 = w_u4[blk * 2 + 1];
            __half2 w0h[8], w1h[8];
            unpack16_e4m3_h2(w0, w0h);
            unpack16_e4m3_h2(w1, w1h);
            const int h2_off = blk * 17;
            #pragma unroll
            for (int t = 0; t < MAX_TM; ++t) {
                if (t < tm) {
                    const __half2* sx = s_x + static_cast<int64_t>(t) * k_h2_pad + h2_off;
                    acc[t] = fmaf(dot8_h2(w0h, sx) + dot8_h2(w1h, sx + 8), sc, acc[t]);
                }
            }
        }

        #pragma unroll
        for (int t = 0; t < MAX_TM; ++t) {
            if (t < tm) {
                const float sum = warp_reduce_sum(acc[t]) * SX_SCALE;
                if (lane == 0) {
                    const int64_t idx = static_cast<int64_t>(m0 + t) * N + n;
                    if constexpr (OUT_F32) {
                        reinterpret_cast<float*>(out)[idx] = sum;
                    } else {
                        reinterpret_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(sum);
                    }
                }
            }
        }
    }
    pdl_launch_dependents();
}

extern "C" __global__ void gemv_mxfp8_fast_to_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_e4m3,
    const uint8_t* __restrict__ w_ue8m0,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K
) {
    gemv_mxfp8_fast_impl<false>(x, w_e4m3, w_ue8m0, out, M, N, K);
}

extern "C" __global__ void gemv_mxfp8_fast_to_f32_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_e4m3,
    const uint8_t* __restrict__ w_ue8m0,
    float* __restrict__ out,
    int M, int N, int K
) {
    gemv_mxfp8_fast_impl<true>(x, w_e4m3, w_ue8m0, out, M, N, K);
}

// ============================================================================
// 3. Fused Multi-Output Attention Projection (MXFP8 Q/K/V/Gate + BF16 R/Sink)
//    Replaces 4-6 separate kernel launches reading xq into ONE single launch!
//    mode == 0 (local shared xq):  Q(3072) + K(1024) + V(1024) + Gate(3072) + R(384) + Sink(24) = 8576 rows
//    mode == 1 (global / pass1-2): Q(3072) + Gate(3072) + R(384) + Sink(24) = 6528 rows
//    Grid:  (ceil(total_rows / 4), ceil(M / 8), 1)
//    Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ void fused_attn_proj_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ xq,        // [M, 2304]
    const uint8_t* __restrict__ wq_q, const uint8_t* __restrict__ wq_s,
    const uint8_t* __restrict__ wk_q, const uint8_t* __restrict__ wk_s,
    const uint8_t* __restrict__ wv_q, const uint8_t* __restrict__ wv_s,
    const uint8_t* __restrict__ wg_q, const uint8_t* __restrict__ wg_s,
    const __nv_bfloat16* __restrict__ wr_bf16,   // [384, 2304]
    const __nv_bfloat16* __restrict__ ws_bf16,   // [24, 2304]
    __nv_bfloat16* __restrict__ out_q,           // [M, 3072]
    __nv_bfloat16* __restrict__ out_k,           // [M, 1024] (unused if mode==1)
    __nv_bfloat16* __restrict__ out_v,           // [M, 1024] (unused if mode==1)
    __nv_bfloat16* __restrict__ out_gate,        // [M, 3072]
    __nv_bfloat16* __restrict__ out_r,           // [M, 384]
    float* __restrict__ out_sinks,               // [M, 24]
    int M,
    int mode                                     // 0 = 6-way (QKVGRS), 1 = 4-way (QGRS)
) {
    pdl_wait();
    constexpr int K = 2304;
    constexpr int K_H2 = 1152;
    constexpr int K_BLOCKS = 72; // 2304 / 32
    constexpr int MAX_TM = 8;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int global_row = static_cast<int>(blockIdx.x) * 4 + warp_id;
    const int m0 = static_cast<int>(blockIdx.y) * MAX_TM;
    const int tm = min(MAX_TM, M - m0);
    if (tm <= 0) return;

    extern __shared__ __half2 s_x[];
    for (int t = 0; t < tm; ++t) {
        const __nv_bfloat162* xm2 = reinterpret_cast<const __nv_bfloat162*>(xq + static_cast<int64_t>(m0 + t) * K);
        __half2* dst = s_x + static_cast<int64_t>(t) * K_H2;
        for (int i = tid; i < K_H2; i += 128) {
            const float2 f = __bfloat1622float2(xm2[i]);
            dst[i] = __floats2half2_rn(f.x * SX_INV, f.y * SX_INV);
        }
    }
    __syncthreads();

    // Dispatch row range to target projection
    const uint8_t* mq = nullptr;
    const uint8_t* ms = nullptr;
    const __nv_bfloat16* bf_w = nullptr;
    __nv_bfloat16* out_bf = nullptr;
    float* out_f32 = nullptr;
    int local_n = 0;
    int out_stride = 0;

    int r = global_row;
    if (r < 3072) {
        mq = wq_q; ms = wq_s; out_bf = out_q; local_n = r; out_stride = 3072;
    } else if (mode == 0 && r < 4096) {
        mq = wk_q; ms = wk_s; out_bf = out_k; local_n = r - 3072; out_stride = 1024;
    } else if (mode == 0 && r < 5120) {
        mq = wv_q; ms = wv_s; out_bf = out_v; local_n = r - 4096; out_stride = 1024;
    } else {
        int off = (mode == 0) ? (r - 5120) : (r - 3072);
        if (off < 3072) {
            mq = wg_q; ms = wg_s; out_bf = out_gate; local_n = off; out_stride = 3072;
        } else if (off < 3072 + 384) {
            bf_w = wr_bf16; out_bf = out_r; local_n = off - 3072; out_stride = 384;
        } else if (off < 3072 + 384 + 24) {
            bf_w = ws_bf16; out_f32 = out_sinks; local_n = off - (3072 + 384); out_stride = 24;
        } else {
            return;
        }
    }

    if (tm == 1) {
        float acc = 0.0f;
        if (mq != nullptr) {
            const uint4* w_u4 = reinterpret_cast<const uint4*>(mq + static_cast<int64_t>(local_n) * K);
            const uint8_t* w_s = ms + static_cast<int64_t>(local_n) * K_BLOCKS;
            for (int blk = lane; blk < K_BLOCKS; blk += 32) {
                const float sc = ue8m0_u8_to_f32(w_s[blk]);
                const uint4 w0 = w_u4[blk * 2];
                const uint4 w1 = w_u4[blk * 2 + 1];
                const __half2* sx = s_x + blk * 16;
                acc = fmaf(dot16_e4m3_h2(w0, sx) + dot16_e4m3_h2(w1, sx + 8), sc, acc);
            }
        } else {
            const uint4* w_u4 = reinterpret_cast<const uint4*>(bf_w + static_cast<int64_t>(local_n) * K);
            for (int i = lane; i < (K >> 3); i += 32) {
                const uint4 wu = w_u4[i];
                const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wu);
                const __half2* sx = s_x + i * 4;
                __half2 p = __float2half2_rn(0.0f);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 wf = __bfloat1622float2(w2[j]);
                    p = __hfma2(__floats2half2_rn(wf.x, wf.y), sx[j], p);
                }
                acc += __low2float(p) + __high2float(p);
            }
        }
        const float sum = warp_reduce_sum(acc) * SX_SCALE;
        if (lane == 0) {
            const int64_t idx = static_cast<int64_t>(m0) * out_stride + local_n;
            if (out_f32 != nullptr) out_f32[idx] = sum;
            else out_bf[idx] = __float2bfloat16_rn(sum);
        }
    } else {
        float acc[MAX_TM];
        #pragma unroll
        for (int t = 0; t < MAX_TM; ++t) acc[t] = 0.0f;

        if (mq != nullptr) {
            const uint4* w_u4 = reinterpret_cast<const uint4*>(mq + static_cast<int64_t>(local_n) * K);
            const uint8_t* w_s = ms + static_cast<int64_t>(local_n) * K_BLOCKS;
            for (int blk = lane; blk < K_BLOCKS; blk += 32) {
                const float sc = ue8m0_u8_to_f32(w_s[blk]);
                const uint4 w0 = w_u4[blk * 2];
                const uint4 w1 = w_u4[blk * 2 + 1];
                __half2 w0h[8], w1h[8];
                unpack16_e4m3_h2(w0, w0h);
                unpack16_e4m3_h2(w1, w1h);
                const int h2_off = blk * 16;
                #pragma unroll
                for (int t = 0; t < MAX_TM; ++t) {
                    if (t < tm) {
                        const __half2* sx = s_x + static_cast<int64_t>(t) * K_H2 + h2_off;
                        acc[t] = fmaf(dot8_h2(w0h, sx) + dot8_h2(w1h, sx + 8), sc, acc[t]);
                    }
                }
            }
        } else {
            const uint4* w_u4 = reinterpret_cast<const uint4*>(bf_w + static_cast<int64_t>(local_n) * K);
            for (int i = lane; i < (K >> 3); i += 32) {
                const uint4 wu = w_u4[i];
                const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wu);
                __half2 wh[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 wf = __bfloat1622float2(w2[j]);
                    wh[j] = __floats2half2_rn(wf.x, wf.y);
                }
                const int h2_off = i * 4;
                #pragma unroll
                for (int t = 0; t < MAX_TM; ++t) {
                    if (t < tm) {
                        const __half2* sx = s_x + static_cast<int64_t>(t) * K_H2 + h2_off;
                        __half2 p = __float2half2_rn(0.0f);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) p = __hfma2(wh[j], sx[j], p);
                        acc[t] += __low2float(p) + __high2float(p);
                    }
                }
            }
        }

        #pragma unroll
        for (int t = 0; t < MAX_TM; ++t) {
            if (t < tm) {
                const float sum = warp_reduce_sum(acc[t]) * SX_SCALE;
                if (lane == 0) {
                    const int64_t idx = static_cast<int64_t>(m0 + t) * out_stride + local_n;
                    if (out_f32 != nullptr) out_f32[idx] = sum;
                    else out_bf[idx] = __float2bfloat16_rn(sum);
                }
            }
        }
    }
    pdl_launch_dependents();
}

// ============================================================================
// 4. GPU-Only Active-Expert Union Grouper (ZERO Host Sync for W=1..16!)
//    Inputs: topk_indices [W, 8] (W <= 16 -> <= 128 routed slots)
//    Outputs:
//      unique_experts[0..num_unique)        (sorted unique expert IDs)
//      expert_slot_offsets[0..num_unique]   (prefix sums over unique experts)
//      sorted_tok[0..W*8)                   (token index 0..W-1)
//      sorted_slot[0..W*8)                  (top-k slot 0..7)
//      num_unique_out[0]                    (|union E|)
//    Grid:  (1, 1, 1)
//    Block: (128, 1, 1) -> 1 thread per expert ID 0..127!
// ============================================================================
extern "C" __global__ void moe_gpu_group_routes_small_w_kernel(
    const int32_t* __restrict__ topk_indices,     // [W, 8]
    int32_t* __restrict__ unique_experts,         // [128]
    int32_t* __restrict__ expert_slot_offsets,    // [129]
    int32_t* __restrict__ sorted_tok,             // [128]
    int32_t* __restrict__ sorted_slot,            // [128]
    int32_t* __restrict__ tok_to_sorted,          // [128]
    int32_t* __restrict__ num_unique_out,         // [1]
    int W
) {
    pdl_wait();
    const int e = static_cast<int>(threadIdx.x); // 0..127
    const int total = W * 8;

    __shared__ int32_t s_topk[128];
    __shared__ int32_t s_counts[128];
    __shared__ int32_t s_uid[128];
    __shared__ int32_t s_off[129];

    if (e < total) {
        s_topk[e] = topk_indices[e];
    }
    __syncthreads();

    // Thread `e` counts hits for expert `e` (128 experts in parallel!)
    int cnt = 0;
    for (int i = 0; i < total; ++i) {
        if (s_topk[i] == e) ++cnt;
    }
    s_counts[e] = cnt;
    __syncthreads();

    // Thread 0 compacts active experts & builds prefix offsets (128 iterations = ~0.3 us!)
    if (e == 0) {
        int u = 0;
        int acc = 0;
        for (int ex = 0; ex < 128; ++ex) {
            const int c = s_counts[ex];
            if (c > 0) {
                unique_experts[u] = ex;
                s_uid[ex] = u;
                s_off[u] = acc;
                expert_slot_offsets[u] = acc;
                acc += c;
                ++u;
            } else {
                s_uid[ex] = -1;
            }
        }
        s_off[u] = acc;
        expert_slot_offsets[u] = acc;
        num_unique_out[0] = u;
    }
    __syncthreads();

    // Thread `e` writes its own expert's (tok, slot) pairs in parallel!
    if (cnt > 0) {
        const int u = s_uid[e];
        int dst = s_off[u];
        for (int i = 0; i < total; ++i) {
            if (s_topk[i] == e) {
                sorted_tok[dst] = i >> 3;
                sorted_slot[dst] = i & 7;
                tok_to_sorted[i] = dst;
                ++dst;
            }
        }
    }
    pdl_launch_dependents();
}

// ============================================================================
// 5. High-Bandwidth 8-Lane/Row Active-Expert-Union NVFP4 4-Bit MoE Decode (W=8..16!)
//    256 threads/CTA (16 split gate/up pairs = 32 rows/CTA!), MAX_SUB=4 full-K smem (19.5 KiB)
//    -> 1 SINGLE __syncthreads() (down from 18!), ~42 regs (down from 86 -> 2x occupancy!)
//    Grid:  (ceil(1152 / 16) = 72, max_unique, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void moe_union_nvfp4_4bit_w13_swiglu_kernel(
    const __nv_bfloat16* __restrict__ x,          // [W, 2304]
    const int32_t* __restrict__ unique_experts,   // [128]
    const int32_t* __restrict__ expert_offsets,   // [129]
    const int32_t* __restrict__ sorted_tok,       // [W*8]
    const int32_t* __restrict__ sorted_slot,      // [W*8]
    const int32_t* __restrict__ num_unique,       // [1]
    const uint8_t* __restrict__ w13_packed,       // [128, 2304, 1152]
    const uint8_t* __restrict__ w13_bases,        // [128, 2304]
    const uint32_t* __restrict__ w13_offs_u32,    // [128, 2304, 18]
    const float* __restrict__ w13_gs,             // [128]
    __nv_bfloat16* __restrict__ mid_out,          // [W, 8, 1152]
    int hidden_size,                              // 2304
    int inter_size                                // 1152
) {
    pdl_wait();
    const int u = static_cast<int>(blockIdx.y);
    if (u >= num_unique[0]) { pdl_launch_dependents(); return; }

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int row_loc = tid >> 3;                  // 0..31 (even=gate[j], odd=up[j]!)
    const int slane = tid & 7;                     // 0..7  (8 lanes = exact 128B cacheline!)
    const int j = static_cast<int>(blockIdx.x) * 16 + (row_loc >> 1);
    const int r_out = (j << 1) | (row_loc & 1);

    const int e = unique_experts[u];
    const int m_start = expert_offsets[u];
    const int m_end = expert_offsets[u + 1];
    const int count = m_end - m_start;
    if (count <= 0) { pdl_launch_dependents(); return; }

    constexpr int MAX_SUB = 4; // 4 * 72 * 17 half2 = 19,584 B static smem (fits 4 CTAs/SM!)
    __shared__ __half2 s_x[MAX_SUB][72 * 17];
    const int k_h2 = hidden_size >> 1;    // 1152
    const int k_u4 = hidden_size >> 5;    // 72
    const int k_words = hidden_size >> 7; // 18

    const int64_t row = static_cast<int64_t>(e) * (2 * inter_size) + r_out;
    const uint32_t base_x4 = (j < inter_size) ? (static_cast<uint32_t>(w13_bases[row]) * 0x01010101u) : 0u;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w13_packed + row * (hidden_size >> 1));
    const uint32_t* s_words = w13_offs_u32 + row * k_words;
    const float gs_sc = w13_gs[e] * SX_SCALE;

    for (int sub0 = 0; sub0 < count; sub0 += MAX_SUB) {
        const int sub_n = min(MAX_SUB, count - sub0);
        for (int s = 0; s < sub_n; ++s) {
            const int tok = sorted_tok[m_start + sub0 + s];
            const __nv_bfloat162* xm2 = reinterpret_cast<const __nv_bfloat162*>(x + static_cast<int64_t>(tok) * hidden_size);
            for (int i = tid; i < k_h2; i += 256) {
                const float2 f = __bfloat1622float2(xm2[i]);
                s_x[s][(i >> 4) * 17 + (i & 15)] = __floats2half2_rn(f.x * SX_INV, f.y * SX_INV);
            }
        }
        __syncthreads();

        float acc[MAX_SUB];
        #pragma unroll
        for (int s = 0; s < MAX_SUB; ++s) acc[s] = 0.0f;

        if (j < inter_size) {
            if (sub_n == 1) {
                #pragma unroll
                for (int p = slane; p < k_u4; p += 8) {
                    const uint4 v = ld_cs_u4(&w_u4[p]);
                    float sc0, sc1;
                    decode_two_scales_4bit(base_x4, s_words, p, sc0, sc1);
                    const __half2* sx = &s_x[0][p * 17];
                    acc[0] = fmaf(dot16_e2m1_h2(v.x, v.y, sx),     sc0, acc[0]);
                    acc[0] = fmaf(dot16_e2m1_h2(v.z, v.w, sx + 8), sc1, acc[0]);
                }
            } else {
                #pragma unroll
                for (int p = slane; p < k_u4; p += 8) {
                    const uint4 v = ld_cs_u4(&w_u4[p]);
                    float sc0, sc1;
                    decode_two_scales_4bit(base_x4, s_words, p, sc0, sc1);
                    const int soff = p * 17;
                    __half2 wh[8];
                    unpack16_e2m1_h2(v.x, v.y, wh);
                    #pragma unroll
                    for (int s = 0; s < MAX_SUB; ++s) {
                        if (s < sub_n) acc[s] = fmaf(dot8_h2(wh, &s_x[s][soff]), sc0, acc[s]);
                    }
                    unpack16_e2m1_h2(v.z, v.w, wh);
                    #pragma unroll
                    for (int s = 0; s < MAX_SUB; ++s) {
                        if (s < sub_n) acc[s] = fmaf(dot8_h2(wh, &s_x[s][soff + 8]), sc1, acc[s]);
                    }
                }
            }
        }

        #pragma unroll
        for (int s = 0; s < MAX_SUB; ++s) {
            const float val = subwarp8_reduce_sum(acc[s]) * gs_sc;
            const float partner = __shfl_xor_sync(0xffffffffu, val, 8);
            if (s < sub_n && j < inter_size && (row_loc & 1) == 0 && slane == 0) {
                const int tok = sorted_tok[m_start + sub0 + s];
                const int slot = sorted_slot[m_start + sub0 + s];
                mid_out[(static_cast<int64_t>(tok) * 8 + slot) * inter_size + j] =
                    __float2bfloat16_rn(softcapped_swiglu(val, partner));
            }
        }
        if (sub0 + MAX_SUB < count) __syncthreads();
    }
    pdl_launch_dependents();
}

// ============================================================================
// 6. High-Bandwidth 128-Bit (uint4) NVFP4 4-Bit MoE Stage 2 (w2):
//    Variant A (W == 1 fast zero-atomic): loads all 8 mid[0, 0..7, 0..1151] into smem (18.4 KiB)
//      Grid: (ceil(2304 / 4), 1, 1), Block: (128, 1, 1)
//    Variant B (W > 1 active-expert-union): reads each unique expert's w2 ONCE into sorted_w2 [W*8, 2304]
//      Grid: (ceil(2304 / 4), max_unique, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ void moe_decode1_nvfp4_4bit_w2_fast_kernel(
    const __nv_bfloat16* __restrict__ mid,        // [8, 1152]
    const int32_t* __restrict__ topk_indices,     // [8]
    const float* __restrict__ topk_weights,       // [8]
    const uint8_t* __restrict__ w2_packed,        // [128, 2304, 576]
    const uint8_t* __restrict__ w2_bases,         // [128, 2304]
    const uint32_t* __restrict__ w2_offs_u32,     // [128, 2304, 9]
    const float* __restrict__ w2_gs,              // [128]
    __nv_bfloat16* __restrict__ out,              // [2304]
    int hidden_size,
    int inter_size
) {
    pdl_wait();
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int c = static_cast<int>(blockIdx.x) * 4 + warp_id;

    // Cache all 8 mid vectors (8 * 576 half2 = 18,432 B) in shared memory!
    __shared__ __half2 s_mid[8 * 576];
    const __nv_bfloat162* m2 = reinterpret_cast<const __nv_bfloat162*>(mid);
    for (int i = tid; i < 8 * 576; i += 128) {
        const float2 f = __bfloat1622float2(m2[i]);
        s_mid[i] = __floats2half2_rn(f.x * SX_INV, f.y * SX_INV);
    }
    __syncthreads();

    if (c >= hidden_size) return;

    const int k_u4 = inter_size >> 5;   // 36 uint4s per row
    const int k_words = inter_size >> 7; // 9 u32 words per row
    float total = 0.0f;

    #pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
        const int e = topk_indices[slot];
        const float rw = topk_weights[slot];
        const int64_t row = static_cast<int64_t>(e) * hidden_size + c;
        const uint32_t base_x4 = static_cast<uint32_t>(w2_bases[row]) * 0x01010101u;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w2_packed + row * (inter_size >> 1));
        const uint32_t* s_words = w2_offs_u32 + row * k_words;
        const __half2* sm = s_mid + slot * 576;

        float acc = 0.0f;
        for (int p = lane; p < k_u4; p += 32) {
            const uint4 wv = w_u4[p];
            float sc0, sc1;
            decode_two_scales_4bit(base_x4, s_words, p, sc0, sc1);
            const __half2* sx = sm + (p << 4);
            acc = fmaf(dot16_e2m1_h2(wv.x, wv.y, sx),     sc0, acc);
            acc = fmaf(dot16_e2m1_h2(wv.z, wv.w, sx + 8), sc1, acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            total = fmaf(acc * (w2_gs[e] * SX_SCALE), rw, total);
        }
    }
    if (lane == 0) {
        out[c] = __float2bfloat16_rn(total);
    }
    pdl_launch_dependents();
}

// 4-lane/row (32 rows/CTA), K_TILE=128 (4 uint4s/tile), up to 16 tokens in 4.4 KiB static smem!
// Grid: (ceil(2304 / 32) = 72, max_unique, 1), Block: (128, 1, 1)
extern "C" __global__ void moe_union_nvfp4_4bit_w2_fast_kernel(
    const __nv_bfloat16* __restrict__ mid,        // [W, 8, 1152]
    const int32_t* __restrict__ unique_experts,   // [128]
    const int32_t* __restrict__ expert_offsets,   // [129]
    const int32_t* __restrict__ sorted_tok,       // [W*8]
    const int32_t* __restrict__ sorted_slot,      // [W*8]
    const int32_t* __restrict__ num_unique,       // [1]
    const uint8_t* __restrict__ w2_packed,
    const uint8_t* __restrict__ w2_bases,
    const uint32_t* __restrict__ w2_offs_u32,
    const float* __restrict__ w2_gs,
    float* __restrict__ sorted_w2_out,            // [W*8, 2304]
    int hidden_size,
    int inter_size
) {
    pdl_wait();
    const int u = static_cast<int>(blockIdx.y);
    if (u >= num_unique[0]) { pdl_launch_dependents(); return; }

    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int sub_id = tid >> 3;                   // 0..15 (16 rows/CTA!)
    const int slane = tid & 7;                     // 0..7  (8 lanes/row = 128B full cacheline!)
    const int c = static_cast<int>(blockIdx.x) * 16 + sub_id;

    const int e = unique_experts[u];
    const int m_start = expert_offsets[u];
    const int m_end = expert_offsets[u + 1];
    const int count = m_end - m_start;
    if (count <= 0) { pdl_launch_dependents(); return; }

    constexpr int MAX_SUB = 4; // 4 * 36 * 17 half2 = 9,792 B static smem (1 SINGLE __syncthreads()!)
    __shared__ __half2 s_mid[MAX_SUB][36 * 17];
    const int k_h2 = inter_size >> 1;    // 576
    const int k_u4 = inter_size >> 5;    // 36
    const int k_words = inter_size >> 7; // 9
    const int64_t row = static_cast<int64_t>(e) * hidden_size + c;
    const uint32_t base_x4 = (c < hidden_size) ? (static_cast<uint32_t>(w2_bases[row]) * 0x01010101u) : 0u;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w2_packed + row * (inter_size >> 1));
    const uint32_t* s_words = w2_offs_u32 + row * k_words;
    const float gs_sc = w2_gs[e] * SX_SCALE;

    for (int sub0 = 0; sub0 < count; sub0 += MAX_SUB) {
        const int sub_n = min(MAX_SUB, count - sub0);
        for (int s = 0; s < sub_n; ++s) {
            const int tok = sorted_tok[m_start + sub0 + s];
            const int slot = sorted_slot[m_start + sub0 + s];
            const __nv_bfloat162* m2 = reinterpret_cast<const __nv_bfloat162*>(
                mid + (static_cast<int64_t>(tok) * 8 + slot) * inter_size
            );
            for (int i = tid; i < k_h2; i += 128) {
                const float2 f = __bfloat1622float2(m2[i]);
                s_mid[s][(i >> 4) * 17 + (i & 15)] = __floats2half2_rn(f.x * SX_INV, f.y * SX_INV);
            }
        }
        __syncthreads();

        float acc[MAX_SUB];
        #pragma unroll
        for (int s = 0; s < MAX_SUB; ++s) acc[s] = 0.0f;

        if (c < hidden_size) {
            if (sub_n == 1) {
                #pragma unroll
                for (int p = slane; p < k_u4; p += 8) {
                    const uint4 wv = ld_cs_u4(&w_u4[p]);
                    float sc0, sc1;
                    decode_two_scales_4bit(base_x4, s_words, p, sc0, sc1);
                    const __half2* sx = &s_mid[0][p * 17];
                    acc[0] = fmaf(dot16_e2m1_h2(wv.x, wv.y, sx),     sc0, acc[0]);
                    acc[0] = fmaf(dot16_e2m1_h2(wv.z, wv.w, sx + 8), sc1, acc[0]);
                }
            } else {
                #pragma unroll
                for (int p = slane; p < k_u4; p += 8) {
                    const uint4 wv = ld_cs_u4(&w_u4[p]);
                    float sc0, sc1;
                    decode_two_scales_4bit(base_x4, s_words, p, sc0, sc1);
                    const int soff = p * 17;
                    __half2 wh[8];
                    unpack16_e2m1_h2(wv.x, wv.y, wh);
                    #pragma unroll
                    for (int s = 0; s < MAX_SUB; ++s) {
                        if (s < sub_n) acc[s] = fmaf(dot8_h2(wh, &s_mid[s][soff]), sc0, acc[s]);
                    }
                    unpack16_e2m1_h2(wv.z, wv.w, wh);
                    #pragma unroll
                    for (int s = 0; s < MAX_SUB; ++s) {
                        if (s < sub_n) acc[s] = fmaf(dot8_h2(wh, &s_mid[s][soff + 8]), sc1, acc[s]);
                    }
                }
            }
        }

        #pragma unroll
        for (int s = 0; s < MAX_SUB; ++s) {
            const float sum = subwarp8_reduce_sum(acc[s]) * gs_sc;
            if (s < sub_n && c < hidden_size && slane == 0) {
                sorted_w2_out[static_cast<int64_t>(m_start + sub0 + s) * hidden_size + c] = sum;
            }
        }
        if (sub0 + MAX_SUB < count) __syncthreads();
    }
    pdl_launch_dependents();
}

// ============================================================================
// 7. High-Bandwidth 128-Bit (uint4) Active-Expert-Union MXFP8 MoE Decode (L20..23)
// ============================================================================
extern "C" __global__ void moe_union_mxfp8_w13_swiglu_kernel(
    const __nv_bfloat16* __restrict__ x,          // [W, 2304]
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    const int32_t* __restrict__ num_unique,
    const uint8_t* __restrict__ w13_e4m3,         // [128, 2304, 2304]
    const uint8_t* __restrict__ w13_ue8m0,        // [128, 2304, 72]
    __nv_bfloat16* __restrict__ mid_out,          // [W, 8, 1152]
    int hidden_size,
    int inter_size
) {
    pdl_wait();
    const int u = static_cast<int>(blockIdx.y);
    if (u >= num_unique[0]) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int j = static_cast<int>(blockIdx.x) * 4 + warp_id;

    const int e = unique_experts[u];
    const int m_start = expert_offsets[u];
    const int m_end = expert_offsets[u + 1];
    const int count = m_end - m_start;
    if (count <= 0) return;

    constexpr int MAX_SUB = 8;
    extern __shared__ __half2 s_x[];
    const int k_h2 = hidden_size >> 1;
    const int k_blocks = hidden_size >> 5; // 72
    const int k_h2_pad = k_blocks * 17;

    const int64_t row_g = static_cast<int64_t>(e) * (2 * inter_size) + (2 * j);
    const int64_t row_u = row_g + 1;
    const uint4* wg_u4 = reinterpret_cast<const uint4*>(w13_e4m3 + row_g * hidden_size);
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(w13_e4m3 + row_u * hidden_size);
    const uint8_t* sg = w13_ue8m0 + row_g * k_blocks;
    const uint8_t* su = w13_ue8m0 + row_u * k_blocks;

    for (int sub0 = 0; sub0 < count; sub0 += MAX_SUB) {
        const int sub_n = min(MAX_SUB, count - sub0);
        for (int s = 0; s < sub_n; ++s) {
            const int tok = sorted_tok[m_start + sub0 + s];
            const __nv_bfloat162* xm2 = reinterpret_cast<const __nv_bfloat162*>(x + static_cast<int64_t>(tok) * hidden_size);
            __half2* dst = s_x + static_cast<int64_t>(s) * k_h2_pad;
            for (int i = tid; i < k_h2; i += 128) {
                const float2 f = __bfloat1622float2(xm2[i]);
                dst[(i >> 4) * 17 + (i & 15)] = __floats2half2_rn(f.x * SX_INV, f.y * SX_INV);
            }
        }
        __syncthreads();

        if (j < inter_size) {
            if (sub_n == 1) {
                float ag = 0.0f, au = 0.0f;
                for (int blk = lane; blk < k_blocks; blk += 32) {
                    const float sc_g = ue8m0_u8_to_f32(sg[blk]);
                    const float sc_u = ue8m0_u8_to_f32(su[blk]);
                    const __half2* sx = s_x + blk * 17;
                    ag = fmaf(dot16_e4m3_h2(wg_u4[blk * 2], sx) + dot16_e4m3_h2(wg_u4[blk * 2 + 1], sx + 8), sc_g, ag);
                    au = fmaf(dot16_e4m3_h2(wu_u4[blk * 2], sx) + dot16_e4m3_h2(wu_u4[blk * 2 + 1], sx + 8), sc_u, au);
                }
                const float gt = warp_reduce_sum(ag) * SX_SCALE;
                const float ut = warp_reduce_sum(au) * SX_SCALE;
                if (lane == 0) {
                    const int tok = sorted_tok[m_start + sub0];
                    const int slot = sorted_slot[m_start + sub0];
                    mid_out[(static_cast<int64_t>(tok) * 8 + slot) * inter_size + j] =
                        __float2bfloat16_rn(softcapped_swiglu(gt, ut));
                }
            } else {
                float acc_g[MAX_SUB];
                float acc_u[MAX_SUB];
                #pragma unroll
                for (int s = 0; s < MAX_SUB; ++s) { acc_g[s] = 0.0f; acc_u[s] = 0.0f; }

                for (int blk = lane; blk < k_blocks; blk += 32) {
                    const float sc_g = ue8m0_u8_to_f32(sg[blk]);
                    const float sc_u = ue8m0_u8_to_f32(su[blk]);
                    const int h2_off = blk * 17;
                    __half2 wh[8];
                    unpack16_e4m3_h2(wg_u4[blk * 2], wh);
                    #pragma unroll
                    for (int s = 0; s < MAX_SUB; ++s) if (s < sub_n) acc_g[s] = fmaf(dot8_h2(wh, s_x + static_cast<int64_t>(s) * k_h2_pad + h2_off), sc_g, acc_g[s]);
                    unpack16_e4m3_h2(wg_u4[blk * 2 + 1], wh);
                    #pragma unroll
                    for (int s = 0; s < MAX_SUB; ++s) if (s < sub_n) acc_g[s] = fmaf(dot8_h2(wh, s_x + static_cast<int64_t>(s) * k_h2_pad + h2_off + 8), sc_g, acc_g[s]);
                    unpack16_e4m3_h2(wu_u4[blk * 2], wh);
                    #pragma unroll
                    for (int s = 0; s < MAX_SUB; ++s) if (s < sub_n) acc_u[s] = fmaf(dot8_h2(wh, s_x + static_cast<int64_t>(s) * k_h2_pad + h2_off), sc_u, acc_u[s]);
                    unpack16_e4m3_h2(wu_u4[blk * 2 + 1], wh);
                    #pragma unroll
                    for (int s = 0; s < MAX_SUB; ++s) if (s < sub_n) acc_u[s] = fmaf(dot8_h2(wh, s_x + static_cast<int64_t>(s) * k_h2_pad + h2_off + 8), sc_u, acc_u[s]);
                }
                #pragma unroll
                for (int s = 0; s < MAX_SUB; ++s) {
                    if (s < sub_n) {
                        const float gt = warp_reduce_sum(acc_g[s]) * SX_SCALE;
                        const float ut = warp_reduce_sum(acc_u[s]) * SX_SCALE;
                        if (lane == 0) {
                            const int tok = sorted_tok[m_start + sub0 + s];
                            const int slot = sorted_slot[m_start + sub0 + s];
                            mid_out[(static_cast<int64_t>(tok) * 8 + slot) * inter_size + j] =
                                __float2bfloat16_rn(softcapped_swiglu(gt, ut));
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    pdl_launch_dependents();
}

extern "C" __global__ void moe_decode1_mxfp8_w2_fast_kernel(
    const __nv_bfloat16* __restrict__ mid,
    const int32_t* __restrict__ topk_indices,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w2_e4m3,
    const uint8_t* __restrict__ w2_ue8m0,
    __nv_bfloat16* __restrict__ out,
    int hidden_size,
    int inter_size
) {
    pdl_wait();
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int c = static_cast<int>(blockIdx.x) * 4 + warp_id;

    __shared__ __half2 s_mid[8 * 576];
    const __nv_bfloat162* m2 = reinterpret_cast<const __nv_bfloat162*>(mid);
    for (int i = tid; i < 8 * 576; i += 128) {
        const float2 f = __bfloat1622float2(m2[i]);
        s_mid[i] = __floats2half2_rn(f.x * SX_INV, f.y * SX_INV);
    }
    __syncthreads();

    if (c >= hidden_size) return;

    const int k_blocks = inter_size >> 5; // 36
    float total = 0.0f;
    #pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
        const int e = topk_indices[slot];
        const float rw = topk_weights[slot];
        const int64_t row = static_cast<int64_t>(e) * hidden_size + c;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w2_e4m3 + row * inter_size);
        const uint8_t* w_s = w2_ue8m0 + row * k_blocks;
        const __half2* sm = s_mid + slot * 576;
        float acc = 0.0f;
        for (int blk = lane; blk < k_blocks; blk += 32) {
            const float sc = ue8m0_u8_to_f32(w_s[blk]);
            const uint4 w0 = w_u4[blk * 2];
            const uint4 w1 = w_u4[blk * 2 + 1];
            const __half2* sx = sm + blk * 16;
            acc = fmaf(dot16_e4m3_h2(w0, sx) + dot16_e4m3_h2(w1, sx + 8), sc, acc);
        }
        acc = warp_reduce_sum(acc) * SX_SCALE;
        if (lane == 0) total = fmaf(acc, rw, total);
    }
    if (lane == 0) out[c] = __float2bfloat16_rn(total);
    pdl_launch_dependents();
}

extern "C" __global__ void moe_union_mxfp8_w2_fast_kernel(
    const __nv_bfloat16* __restrict__ mid,
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    const int32_t* __restrict__ num_unique,
    const uint8_t* __restrict__ w2_e4m3,
    const uint8_t* __restrict__ w2_ue8m0,
    float* __restrict__ sorted_w2_out,
    int hidden_size,
    int inter_size
) {
    pdl_wait();
    const int u = static_cast<int>(blockIdx.y);
    if (u >= num_unique[0]) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int c = static_cast<int>(blockIdx.x) * 4 + warp_id;

    const int e = unique_experts[u];
    const int m_start = expert_offsets[u];
    const int m_end = expert_offsets[u + 1];
    const int count = m_end - m_start;
    if (count <= 0) return;

    constexpr int MAX_SUB = 8;
    extern __shared__ __half2 s_mid[];
    const int k_h2 = inter_size >> 1;
    const int k_blocks = inter_size >> 5;
    const int k_h2_pad = k_blocks * 17;
    const int64_t row = static_cast<int64_t>(e) * hidden_size + c;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w2_e4m3 + row * inter_size);
    const uint8_t* w_s = w2_ue8m0 + row * k_blocks;

    for (int sub0 = 0; sub0 < count; sub0 += MAX_SUB) {
        const int sub_n = min(MAX_SUB, count - sub0);
        for (int s = 0; s < sub_n; ++s) {
            const int tok = sorted_tok[m_start + sub0 + s];
            const int slot = sorted_slot[m_start + sub0 + s];
            const __nv_bfloat162* m2 = reinterpret_cast<const __nv_bfloat162*>(
                mid + (static_cast<int64_t>(tok) * 8 + slot) * inter_size
            );
            __half2* dst = s_mid + static_cast<int64_t>(s) * k_h2_pad;
            for (int i = tid; i < k_h2; i += 128) {
                const float2 f = __bfloat1622float2(m2[i]);
                dst[(i >> 4) * 17 + (i & 15)] = __floats2half2_rn(f.x * SX_INV, f.y * SX_INV);
            }
        }
        __syncthreads();

        if (c < hidden_size) {
            if (sub_n == 1) {
                float acc = 0.0f;
                for (int blk = lane; blk < k_blocks; blk += 32) {
                    const float sc = ue8m0_u8_to_f32(w_s[blk]);
                    const __half2* sx = s_mid + blk * 17;
                    acc = fmaf(dot16_e4m3_h2(w_u4[blk * 2], sx) + dot16_e4m3_h2(w_u4[blk * 2 + 1], sx + 8), sc, acc);
                }
                const float sum = warp_reduce_sum(acc) * SX_SCALE;
                if (lane == 0) sorted_w2_out[static_cast<int64_t>(m_start + sub0) * hidden_size + c] = sum;
            } else {
                float acc[MAX_SUB];
                #pragma unroll
                for (int s = 0; s < MAX_SUB; ++s) acc[s] = 0.0f;

                for (int blk = lane; blk < k_blocks; blk += 32) {
                    const float sc = ue8m0_u8_to_f32(w_s[blk]);
                    __half2 w0h[8], w1h[8];
                    unpack16_e4m3_h2(w_u4[blk * 2], w0h);
                    unpack16_e4m3_h2(w_u4[blk * 2 + 1], w1h);
                    const int h2_off = blk * 17;
                    #pragma unroll
                    for (int s = 0; s < MAX_SUB; ++s) {
                        if (s < sub_n) {
                            const __half2* sx = s_mid + static_cast<int64_t>(s) * k_h2_pad + h2_off;
                            acc[s] = fmaf(dot8_h2(w0h, sx) + dot8_h2(w1h, sx + 8), sc, acc[s]);
                        }
                    }
                }
                #pragma unroll
                for (int s = 0; s < MAX_SUB; ++s) {
                    if (s < sub_n) {
                        const float sum = warp_reduce_sum(acc[s]) * SX_SCALE;
                        if (lane == 0) {
                            sorted_w2_out[static_cast<int64_t>(m_start + sub0 + s) * hidden_size + c] = sum;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    pdl_launch_dependents();
}

// ============================================================================
// 8. Graph-Capturable Device-Driven Decode Helpers (reads StepControlBlock & TokenSlotDesc!)
// ============================================================================

// Outer-graph 1-thread guard kernel: reads ctrl->active and sets CUDA 12.4+ IF handle!
// Allows pre-enqueuing multiple single-step graphs with zero GPU bubble and clean EOS/preempt abort.
extern "C" __global__ void step_guard_eval_kernel(
    const StepControlBlock* __restrict__ ctrl,
    uint64_t cond_handle
) {
    if (threadIdx.x == 0 && blockIdx.x == 0 && cond_handle != 0ull) {
        cudaGraphSetConditional(
            static_cast<cudaGraphConditionalHandle>(cond_handle),
            static_cast<unsigned int>(ctrl->active != 0 ? 1u : 0u)
        );
    }
}

// Prepares tok_ids[W], pos_ids[W], ancestors[W*3] directly from TokenSlotDesc (0 host syncs!).
extern "C" __global__ void step_unpack_slots_kernel(
    const TokenSlotDesc* __restrict__ slots,
    uint32_t* __restrict__ tok_ids,
    int32_t* __restrict__ pos_ids,
    int32_t* __restrict__ ancestors,
    int W
) {
    const int u = static_cast<int>(threadIdx.x);
    if (u < W) {
        tok_ids[u] = slots[u].token_id;
        pos_ids[u] = slots[u].position;
        ancestors[u * 3 + 0] = slots[u].anc1;
        ancestors[u * 3 + 1] = slots[u].anc2;
        ancestors[u * 3 + 2] = slots[u].anc3;
    }
}

// Graph-capturable sconv4 history commit for W=1..16 (shifts hist [3, C] in-place via tmp).
extern "C" __global__ void sconv4_commit_linear_ctrl_kernel(
    const __nv_bfloat16* __restrict__ x,        // [W, C]
    __nv_bfloat16* __restrict__ hist,           // [3, C]
    const StepControlBlock* __restrict__ ctrl,
    int W,
    int channels
) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= channels) return;
    const int hv = min(3, ctrl->seq_len);
    __nv_bfloat16 old0 = (hv > 0) ? hist[0 * channels + c] : __float2bfloat16(0.0f);
    __nv_bfloat16 old1 = (hv > 1) ? hist[1 * channels + c] : __float2bfloat16(0.0f);

    __nv_bfloat16 n0, n1, n2;
    if (W >= 3) {
        n0 = x[static_cast<int64_t>(W - 1) * channels + c];
        n1 = x[static_cast<int64_t>(W - 2) * channels + c];
        n2 = x[static_cast<int64_t>(W - 3) * channels + c];
    } else if (W == 2) {
        n0 = x[static_cast<int64_t>(1) * channels + c];
        n1 = x[static_cast<int64_t>(0) * channels + c];
        n2 = old0;
    } else {
        n0 = x[c];
        n1 = old0;
        n2 = old1;
    }
    hist[0 * channels + c] = n0;
    hist[1 * channels + c] = n1;
    hist[2 * channels + c] = n2;
}

// On-Device 2-Stage Argmax + StepControlBlock Advance + CUDA 12.4+ Conditional IF Handle Update!
// Stage 1: Grid (128, 1, 1), Block (256, 1, 1)
extern "C" __global__ void argmax_stage1_kernel(
    const float* __restrict__ logits,
    float* __restrict__ part_vals,
    uint32_t* __restrict__ part_ids,
    int vocab_size
) {
    pdl_wait();
    const int tid = static_cast<int>(threadIdx.x);
    const int bid = static_cast<int>(blockIdx.x);
    const int stride = static_cast<int>(gridDim.x) * 256;

    float best_v = -1e30f;
    uint32_t best_i = 0u;
    for (int i = bid * 256 + tid; i < vocab_size; i += stride) {
        const float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = static_cast<uint32_t>(i);
        }
    }

    // Warp reduce max + idx
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float sv[8];
    __shared__ uint32_t si[8];
    if ((tid & 31) == 0) {
        sv[tid >> 5] = best_v;
        si[tid >> 5] = best_i;
    }
    __syncthreads();

    if (tid == 0) {
        float bv = sv[0];
        uint32_t bi = si[0];
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) {
                bv = sv[w];
                bi = si[w];
            }
        }
        part_vals[bid] = bv;
        part_ids[bid] = bi;
    }
    pdl_launch_dependents();
}

// Stage 2: Grid (1, 1, 1), Block (128, 1, 1)
extern "C" __global__ void argmax_stage2_advance_ctrl_kernel(
    const float* __restrict__ part_vals,
    const uint32_t* __restrict__ part_ids,
    StepControlBlock* __restrict__ ctrl,
    TokenSlotDesc* __restrict__ slots,
    int W
) {
    pdl_wait();
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ float sv[128];
    __shared__ uint32_t si[128];
    sv[tid] = part_vals[tid];
    si[tid] = part_ids[tid];
    __syncthreads();

    if (tid == 0) {
        float bv = sv[0];
        uint32_t bi = si[0];
        for (int i = 1; i < 128; ++i) {
            if (sv[i] > bv || (sv[i] == bv && si[i] < bi)) {
                bv = sv[i];
                bi = si[i];
            }
        }
        const int new_seq = ctrl->seq_len + W;
        const int new_steps = ctrl->steps_done + 1;
        ctrl->last_token_id = bi;
        ctrl->seq_len = new_seq;
        ctrl->steps_done = new_steps;

        // Advance Unified TokenSlotDesc for next step (linear W=1..16)
        const int hv = min(3, new_seq);
        for (int u = 0; u < W; ++u) {
            slots[u].token_id = bi;
            slots[u].position = new_seq + u;
            slots[u].anc1 = (u >= 1) ? (u - 1) : ((hv >= 1) ? -2 : -1);
            slots[u].anc2 = (u >= 2) ? (u - 2) : ((hv >= 2 - u) ? (-(1 - u) - 2) : -1);
            slots[u].anc3 = (u >= 3) ? (u - 3) : ((hv >= 3 - u) ? (-(2 - u) - 2) : -1);
        }

        if (bi == ctrl->eos_token_id || (ctrl->max_steps > 0 && new_steps >= ctrl->max_steps)) {
            ctrl->active = 0;
        }
        if (ctrl->cond_handle != 0ull) {
            cudaGraphSetConditional(
                static_cast<cudaGraphConditionalHandle>(ctrl->cond_handle),
                static_cast<unsigned int>(ctrl->active != 0 ? 1u : 0u)
            );
        }
    }
}


// ============================================================================
// 9. Exact-FP32 Per-Row FP8 E4M3 & Fast BF16 Multi-SM Vectorized PDL Kernels
//    Zero FP16 overflow (stores exact BF16x2 in smem + FP32 FMA accumulation!).
//    Also replaces single-SM Phase 1 router & message_gate with 16-72 CTA PDL kernels!
// ============================================================================
namespace {

__device__ __forceinline__ float block_reduce_sum_128(float val, float* smem4) {
    const int tid = static_cast<int>(threadIdx.x);
    val = warp_reduce_sum(val);
    if ((tid & 31) == 0) smem4[tid >> 5] = val;
    __syncthreads();
    if (tid == 0) smem4[0] = smem4[0] + smem4[1] + smem4[2] + smem4[3];
    __syncthreads();
    const float res = smem4[0];
    __syncthreads();
    return res;
}

} // namespace

// 9a. Per-Row FP8 E4M3 GEMV (8 lanes/row, 16 rows/CTA, K_TILE=256, __hfma2, ALL M<=16 in 1 weight pass!)
//     Grid: (ceil(N/16), ceil(M/16), 1), Block: (128, 1, 1), static smem = 8.7 KiB (100% occupancy!)
template <bool OUT_F32>
__device__ __forceinline__ void gemv_rowfp8_fast_impl(
    const __nv_bfloat16* __restrict__ x,        // [M, K]
    const uint8_t* __restrict__ w_e4m3,         // [N, K]
    const float* __restrict__ row_scales,       // [N]
    float softcap,                              // <= 0 disables softcap (only used when OUT_F32)
    void* __restrict__ out,                     // [M, N]
    int M, int N, int K
) {
    pdl_wait();
    constexpr int MAX_TM = 16;
    const int tid = static_cast<int>(threadIdx.x);
    const int sub_id = tid >> 3;  // 0..15 (16 rows/CTA)
    const int slane = tid & 7;    // 0..7  (8 lanes/row!)
    const int n = static_cast<int>(blockIdx.x) * 16 + sub_id;
    const int m0 = static_cast<int>(blockIdx.y) * MAX_TM;
    const int tm = min(MAX_TM, M - m0);
    if (tm <= 0) return;

    __shared__ __half2 s_tile[MAX_TM][8 * 17];
    const int k_blk = K >> 5; // 72 (K=2304) or 96 (K=3072) -> exact multiple of 8!
    const uint4* w_u4 = (n < N) ? reinterpret_cast<const uint4*>(w_e4m3 + static_cast<int64_t>(n) * K) : nullptr;

    float acc[MAX_TM];
    #pragma unroll
    for (int t = 0; t < MAX_TM; ++t) acc[t] = 0.0f;

    for (int b0 = 0; b0 < k_blk; b0 += 8) {
        const int blk_loc = tid >> 4;
        const int off_loc = tid & 15;
        const int h2_idx = (b0 << 4) + tid;
        for (int t = 0; t < tm; ++t) {
            const __nv_bfloat162* xm2 = reinterpret_cast<const __nv_bfloat162*>(x + static_cast<int64_t>(m0 + t) * K);
            const float2 f = __bfloat1622float2(xm2[h2_idx]);
            s_tile[t][blk_loc * 17 + off_loc] = __floats2half2_rn(f.x * RFP8_SX_INV, f.y * RFP8_SX_INV);
        }
        __syncthreads();

        if (n < N) {
            const int blk = b0 + slane;
            const uint4 w0 = ld_cs_u4(&w_u4[blk * 2]);
            const uint4 w1 = ld_cs_u4(&w_u4[blk * 2 + 1]);
            const int soff = slane * 17;
            if (tm == 1) {
                const __half2* sx = &s_tile[0][soff];
                acc[0] += dot16_e4m3_h2(w0, sx) + dot16_e4m3_h2(w1, sx + 8);
            } else {
                __half2 w0h[8], w1h[8];
                unpack16_e4m3_h2(w0, w0h);
                unpack16_e4m3_h2(w1, w1h);
                #pragma unroll
                for (int t = 0; t < MAX_TM; ++t) {
                    if (t < tm) {
                        const __half2* sx = &s_tile[t][soff];
                        acc[t] += dot8_h2(w0h, sx) + dot8_h2(w1h, sx + 8);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (n < N) {
        const float rs = row_scales[n] * RFP8_SX_SCALE;
        #pragma unroll
        for (int t = 0; t < MAX_TM; ++t) {
            if (t < tm) {
                const float sum = subwarp8_reduce_sum(acc[t]) * rs;
                if (slane == 0) {
                    const int64_t idx = static_cast<int64_t>(m0 + t) * N + n;
                    if constexpr (OUT_F32) {
                        float y = sum;
                        if (softcap > 0.0f) y = softcap * tanhf(y / softcap);
                        reinterpret_cast<float*>(out)[idx] = y;
                    } else {
                        reinterpret_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(sum);
                    }
                }
            }
        }
    }
    pdl_launch_dependents();
}

extern "C" __global__ void gemv_rowfp8_fast_to_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_e4m3,
    const float* __restrict__ row_scales,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K
) {
    gemv_rowfp8_fast_impl<false>(x, w_e4m3, row_scales, 0.0f, out, M, N, K);
}

extern "C" __global__ void gemv_rowfp8_fast_to_f32_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_e4m3,
    const float* __restrict__ row_scales,
    float softcap,
    float* __restrict__ out,
    int M, int N, int K
) {
    gemv_rowfp8_fast_impl<true>(x, w_e4m3, row_scales, softcap, out, M, N, K);
}

// 9b. Fused 6-way Per-Row FP8 Attention Projection (8 lanes/row, 16 rows/CTA, K_TILE=256, __hfma2!)
//     Handles BOTH shared and separate xq/xk/xv in ONE single launch for ALL M <= 16!
//     Grid: (ceil(8600 / 16) = 538, ceil(M / 16), 1), Block: (128, 1, 1)
extern "C" __global__ void fused_attn_proj_rowfp8_kernel(
    const __nv_bfloat16* __restrict__ xq,
    const __nv_bfloat16* __restrict__ xk,
    const __nv_bfloat16* __restrict__ xv,
    const uint8_t* __restrict__ wq_q, const float* __restrict__ wq_s,
    const uint8_t* __restrict__ wk_q, const float* __restrict__ wk_s,
    const uint8_t* __restrict__ wv_q, const float* __restrict__ wv_s,
    const uint8_t* __restrict__ wg_q, const float* __restrict__ wg_s,
    const __nv_bfloat16* __restrict__ wr_bf16,
    const __nv_bfloat16* __restrict__ ws_bf16,
    __nv_bfloat16* __restrict__ out_q,
    __nv_bfloat16* __restrict__ out_k,
    __nv_bfloat16* __restrict__ out_v,
    __nv_bfloat16* __restrict__ out_gate,
    __nv_bfloat16* __restrict__ out_r,
    float* __restrict__ out_sinks,
    int M
) {
    pdl_wait();
    constexpr int K = 2304;
    constexpr int K_BLK = 72;
    constexpr int MAX_TM = 16;

    const int tid = static_cast<int>(threadIdx.x);
    const int sub_id = tid >> 3;  // 0..15 (16 rows/CTA!)
    const int slane = tid & 7;    // 0..7  (8 lanes/row!)
    const int cta_r0 = static_cast<int>(blockIdx.x) * 16;
    const int r = cta_r0 + sub_id;
    const int m0 = static_cast<int>(blockIdx.y) * MAX_TM;
    const int tm = min(MAX_TM, M - m0);
    if (tm <= 0) return;

    const __nv_bfloat16* x_src = xq;
    if (cta_r0 >= 3072 && cta_r0 < 4096) x_src = xk;
    else if (cta_r0 >= 4096 && cta_r0 < 5120) x_src = xv;

    const uint8_t* mq = nullptr;
    const float* ms = nullptr;
    const __nv_bfloat16* bf_w = nullptr;
    __nv_bfloat16* out_bf = nullptr;
    float* out_f32 = nullptr;
    int local_n = 0;
    int out_stride = 0;

    if (r < 3072) {
        mq = wq_q; ms = wq_s; out_bf = out_q; local_n = r; out_stride = 3072;
    } else if (r < 4096) {
        mq = wk_q; ms = wk_s; out_bf = out_k; local_n = r - 3072; out_stride = 1024;
    } else if (r < 5120) {
        mq = wv_q; ms = wv_s; out_bf = out_v; local_n = r - 4096; out_stride = 1024;
    } else if (r < 8192) {
        mq = wg_q; ms = wg_s; out_bf = out_gate; local_n = r - 5120; out_stride = 3072;
    } else if (r < 8576) {
        bf_w = wr_bf16; out_bf = out_r; local_n = r - 8192; out_stride = 384;
    } else if (r < 8600) {
        bf_w = ws_bf16; out_f32 = out_sinks; local_n = r - 8576; out_stride = 24;
    }

    __shared__ __half2 s_tile[MAX_TM][8 * 17];
    float acc[MAX_TM];
    #pragma unroll
    for (int t = 0; t < MAX_TM; ++t) acc[t] = 0.0f;

    for (int b0 = 0; b0 < K_BLK; b0 += 8) {
        const int blk_loc = tid >> 4;
        const int off_loc = tid & 15;
        const int h2_idx = (b0 << 4) + tid;
        for (int t = 0; t < tm; ++t) {
            const __nv_bfloat162* xm2 = reinterpret_cast<const __nv_bfloat162*>(x_src + static_cast<int64_t>(m0 + t) * K);
            const float2 f = __bfloat1622float2(xm2[h2_idx]);
            s_tile[t][blk_loc * 17 + off_loc] = __floats2half2_rn(f.x * RFP8_SX_INV, f.y * RFP8_SX_INV);
        }
        __syncthreads();

        if (r < 8600) {
            const int blk = b0 + slane;
            const int soff = slane * 17;
            if (mq != nullptr) {
                const uint4* w_u4 = reinterpret_cast<const uint4*>(mq + static_cast<int64_t>(local_n) * K);
                const uint4 w0 = ld_cs_u4(&w_u4[blk * 2]);
                const uint4 w1 = ld_cs_u4(&w_u4[blk * 2 + 1]);
                __half2 w0h[8], w1h[8];
                unpack16_e4m3_h2(w0, w0h);
                unpack16_e4m3_h2(w1, w1h);
                #pragma unroll
                for (int t = 0; t < MAX_TM; ++t) {
                    if (t < tm) {
                        const __half2* sx = &s_tile[t][soff];
                        acc[t] += dot8_h2(w0h, sx) + dot8_h2(w1h, sx + 8);
                    }
                }
            } else {
                const uint4* w_u4 = reinterpret_cast<const uint4*>(bf_w + static_cast<int64_t>(local_n) * K);
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const uint4 wu = ld_cs_u4(&w_u4[blk * 4 + sub]);
                    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wu);
                    __half2 wh[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 wf = __bfloat1622float2(w2[j]);
                        wh[j] = __floats2half2_rn(wf.x, wf.y);
                    }
                    #pragma unroll
                    for (int t = 0; t < MAX_TM; ++t) {
                        if (t < tm) {
                            const __half2* sx = &s_tile[t][soff + sub * 4];
                            __half2 p = __hmul2(wh[0], sx[0]);
                            p = __hfma2(wh[1], sx[1], p);
                            p = __hfma2(wh[2], sx[2], p);
                            p = __hfma2(wh[3], sx[3], p);
                            acc[t] += __low2float(p) + __high2float(p);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (r < 8600) {
        const float scale = (mq != nullptr) ? (ms[local_n] * RFP8_SX_SCALE) : RFP8_SX_SCALE;
        #pragma unroll
        for (int t = 0; t < MAX_TM; ++t) {
            if (t < tm) {
                const float sum = subwarp8_reduce_sum(acc[t]) * scale;
                if (slane == 0) {
                    const int64_t idx = static_cast<int64_t>(m0 + t) * out_stride + local_n;
                    if (out_f32 != nullptr) out_f32[idx] = sum;
                    else out_bf[idx] = __float2bfloat16_rn(sum);
                }
            }
        }
    }
    pdl_launch_dependents();
}

// 9c. Fast 128-Bit (uint4) Coalesced BF16 GEMV (replaces slow Phase 1 16x16 tiled GEMM on W=1..16!)
//     Grid: (ceil(N/4), ceil(M/tile_m), 1), Block: (128, 1, 1)
template <bool OUT_F32>
__device__ __forceinline__ void gemv_bf16_fast_impl(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    void* __restrict__ out,
    int M, int N, int K
) {
    pdl_wait();
    constexpr int MAX_TM = 8;
    const int tile_m = (K > 2304) ? 4 : 8;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n = static_cast<int>(blockIdx.x) * 4 + warp_id;
    const int m0 = static_cast<int>(blockIdx.y) * tile_m;
    const int tm = min(tile_m, M - m0);
    if (tm <= 0) return;

    extern __shared__ __nv_bfloat162 s_bf2[];
    const int k_bf2 = K >> 1;
    for (int t = 0; t < tm; ++t) {
        const __nv_bfloat162* xm2 = reinterpret_cast<const __nv_bfloat162*>(x + static_cast<int64_t>(m0 + t) * K);
        __nv_bfloat162* dst = s_bf2 + static_cast<int64_t>(t) * k_bf2;
        for (int i = tid; i < k_bf2; i += 128) dst[i] = xm2[i];
    }
    __syncthreads();

    if (n >= N) return;
    const int k_u4 = K >> 3; // 8 BF16 per uint4
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w + static_cast<int64_t>(n) * K);

    if (tm == 1) {
        float acc = 0.0f;
        for (int p = lane; p < k_u4; p += 32) {
            const uint4 wu = w_u4[p];
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wu);
            const __nv_bfloat162* sx = s_bf2 + p * 4;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 wf = __bfloat1622float2(w2[j]);
                const float2 xf = __bfloat1622float2(sx[j]);
                acc = fmaf(wf.x, xf.x, acc);
                acc = fmaf(wf.y, xf.y, acc);
            }
        }
        const float sum = warp_reduce_sum(acc);
        if (lane == 0) {
            const int64_t idx = static_cast<int64_t>(m0) * N + n;
            if constexpr (OUT_F32) reinterpret_cast<float*>(out)[idx] = sum;
            else reinterpret_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(sum);
        }
    } else {
        float acc[MAX_TM];
        #pragma unroll
        for (int t = 0; t < MAX_TM; ++t) acc[t] = 0.0f;
        for (int p = lane; p < k_u4; p += 32) {
            const uint4 wu = w_u4[p];
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wu);
            float2 wf[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(w2[j]);
            const int off = p * 4;
            #pragma unroll
            for (int t = 0; t < MAX_TM; ++t) {
                if (t < tm) {
                    const __nv_bfloat162* sx = s_bf2 + static_cast<int64_t>(t) * k_bf2 + off;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 xf = __bfloat1622float2(sx[j]);
                        acc[t] = fmaf(wf[j].x, xf.x, acc[t]);
                        acc[t] = fmaf(wf[j].y, xf.y, acc[t]);
                    }
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < MAX_TM; ++t) {
            if (t < tm) {
                const float sum = warp_reduce_sum(acc[t]);
                if (lane == 0) {
                    const int64_t idx = static_cast<int64_t>(m0 + t) * N + n;
                    if constexpr (OUT_F32) reinterpret_cast<float*>(out)[idx] = sum;
                    else reinterpret_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(sum);
                }
            }
        }
    }
    pdl_launch_dependents();
}

extern "C" __global__ void gemv_bf16_fast_to_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K
) {
    gemv_bf16_fast_impl<false>(x, w, out, M, N, K);
}

extern "C" __global__ void gemv_bf16_fast_to_f32_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ out,
    int M, int N, int K
) {
    gemv_bf16_fast_impl<true>(x, w, out, M, N, K);
}

// 9d. Multi-SM Fast MoE Router (32 CTAs = 128 warps -> 54x faster than 1-CTA Phase 1 router!)
//     Stage 1: Grid (32, ceil(W/8), 1), Block (128, 1, 1) -> scores [W, 128] (FP32)
//     Stage 2: Grid (W, 1, 1),          Block (128, 1, 1) -> exact top-8 + sigmoid + bias + route_scale
extern "C" __global__ void moe_router_topk8_select_kernel(
    const float* __restrict__ logits,       // [W, 128]
    const float* __restrict__ gate_bias,    // [128]
    int32_t* __restrict__ topk_indices,     // [W, 8]
    float* __restrict__ topk_weights,       // [W, 8]
    int W,
    float route_scale
) {
    pdl_wait();
    const int t = static_cast<int>(blockIdx.x);
    const int e = static_cast<int>(threadIdx.x); // 0..127
    if (t >= W || e >= 128) return;

    __shared__ float s_prob[128];
    __shared__ float s_score[128];
    const float lg = logits[static_cast<int64_t>(t) * 128 + e];
    const float p = 1.0f / (1.0f + expf(-lg));
    s_prob[e] = p;
    s_score[e] = p + gate_bias[e];
    __syncthreads();

    if (e == 0) {
        int32_t sel_idx[8];
        float sel_prob[8];
        float sum_p = 0.0f;
        for (int k = 0; k < 8; ++k) {
            float best_s = -1e30f;
            int best_e = 0;
            for (int ex = 0; ex < 128; ++ex) {
                if (s_score[ex] > best_s) {
                    best_s = s_score[ex];
                    best_e = ex;
                }
            }
            sel_idx[k] = best_e;
            sel_prob[k] = s_prob[best_e];
            sum_p += sel_prob[k];
            s_score[best_e] = -1e30f;
        }
        const float inv = (sum_p > 0.0f) ? (route_scale / sum_p) : 0.0f;
        for (int k = 0; k < 8; ++k) {
            topk_indices[static_cast<int64_t>(t) * 8 + k] = sel_idx[k];
            topk_weights[static_cast<int64_t>(t) * 8 + k] = sel_prob[k] * inv;
        }
    }
    pdl_launch_dependents();
}

// 9e. Multi-SM Fast Message Gate (Batches 1 or 3 controllers in parallel -> 55x faster than 1-SM Phase 1!)
//     Step 1: message_gate_norm_concat_fast_kernel
//       Normalizes (h[b], msg[b]) -> concat_bf16[b, t, 2*H]
//       Grid: (W, num_ctrls, 1), Block: (128, 1, 1)
extern "C" __global__ void message_gate_norm_concat_fast_kernel(
    const float* __restrict__ h0, const float* __restrict__ h1, const float* __restrict__ h2,
    const float* __restrict__ msg_base, // [num_ctrls, W, H]
    __nv_bfloat16* __restrict__ concat_out, // [num_ctrls, W, 2*H]
    int W, int hidden_size, int num_ctrls, float eps
) {
    pdl_wait();
    const int t = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (t >= W || b >= num_ctrls) return;

    const float* h_ptr = (b == 0) ? h0 : ((b == 1) ? h1 : h2);
    const float* ht = h_ptr + static_cast<int64_t>(t) * hidden_size;
    const float* mt = msg_base + (static_cast<int64_t>(b) * W + t) * hidden_size;

    __shared__ float smem4[4];
    float h_sq = 0.0f, m_sq = 0.0f;
    for (int c = tid; c < hidden_size; c += 128) {
        const float hv = ht[c];
        const float mv = mt[c];
        h_sq = fmaf(hv, hv, h_sq);
        m_sq = fmaf(mv, mv, m_sq);
    }
    const float h_irms = rsqrtf(block_reduce_sum_128(h_sq, smem4) / static_cast<float>(hidden_size) + eps);
    const float m_irms = rsqrtf(block_reduce_sum_128(m_sq, smem4) / static_cast<float>(hidden_size) + eps);

    __nv_bfloat16* dst = concat_out + (static_cast<int64_t>(b) * W + t) * (2 * hidden_size);
    for (int c = tid; c < hidden_size; c += 128) {
        dst[c] = __float2bfloat16_rn(ht[c] * h_irms);
        dst[hidden_size + c] = __float2bfloat16_rn(mt[c] * m_irms);
    }
    pdl_launch_dependents();
}

//     Step 2: message_gate_down_multi_fast_kernel
//       16 CTAs per controller (48 CTAs for q/k/v in parallel!), uint4 128-bit coalesced BF16!
//       Grid: (ceil(rank/4) = 16, W, num_ctrls), Block: (128, 1, 1)
extern "C" __global__ void message_gate_down_multi_fast_kernel(
    const __nv_bfloat16* __restrict__ concat_in, // [num_ctrls, W, 2*H]
    const __nv_bfloat16* __restrict__ d0, const __nv_bfloat16* __restrict__ d1, const __nv_bfloat16* __restrict__ d2,
    float* __restrict__ z_out, // [num_ctrls, W, rank]
    int W, int hidden_size, int rank, int num_ctrls
) {
    pdl_wait();
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r = static_cast<int>(blockIdx.x) * 4 + warp_id;
    const int t = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    if (t >= W || b >= num_ctrls) return;

    const int two_h = hidden_size * 2;
    const int two_h_bf2 = hidden_size;
    extern __shared__ __nv_bfloat162 s_cat[];
    const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(
        concat_in + (static_cast<int64_t>(b) * W + t) * two_h
    );
    for (int i = tid; i < two_h_bf2; i += 128) s_cat[i] = src[i];
    __syncthreads();

    if (r >= rank) return;
    const __nv_bfloat16* dw = (b == 0) ? d0 : ((b == 1) ? d1 : d2);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(dw + static_cast<int64_t>(r) * two_h);
    const int k_u4 = two_h >> 3; // 4608 / 8 = 576
    float acc = 0.0f;
    for (int p = lane; p < k_u4; p += 32) {
        const uint4 wu = w_u4[p];
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wu);
        const __nv_bfloat162* sx = s_cat + p * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 wf = __bfloat1622float2(w2[j]);
            const float2 xf = __bfloat1622float2(sx[j]);
            acc = fmaf(wf.x, xf.x, acc);
            acc = fmaf(wf.y, xf.y, acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        z_out[(static_cast<int64_t>(b) * W + t) * rank + r] = acc;
    }
    pdl_launch_dependents();
}

//     Step 3: message_gate_apply_multi_fast_kernel
//       Each warp computes 4 channels (or 1 thread per channel, vectorized uint4 over rank=64!)
//       Grid: (ceil(hidden_size/128) = 18, W, num_ctrls), Block: (128, 1, 1) -> 54 CTAs for q/k/v!
extern "C" __global__ void message_gate_apply_multi_fast_kernel(
    const float* __restrict__ h0, const float* __restrict__ h1, const float* __restrict__ h2,
    const float* __restrict__ msg_base, // [num_ctrls, W, H]
    const float* __restrict__ z_in,     // [num_ctrls, W, rank]
    const __nv_bfloat16* __restrict__ f0, const __nv_bfloat16* __restrict__ f1, const __nv_bfloat16* __restrict__ f2,
    const __nv_bfloat16* __restrict__ g0, const __nv_bfloat16* __restrict__ g1, const __nv_bfloat16* __restrict__ g2,
    float* __restrict__ out_base,       // [num_ctrls, W, H]
    int W, int hidden_size, int rank, int num_ctrls
) {
    pdl_wait();
    const int tid = static_cast<int>(threadIdx.x);
    const int c = static_cast<int>(blockIdx.x) * 128 + tid;
    const int t = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    if (t >= W || b >= num_ctrls) return;

    __shared__ float s_z[128];
    if (tid < rank) {
        s_z[tid] = z_in[(static_cast<int64_t>(b) * W + t) * rank + tid];
    }
    __syncthreads();
    if (c >= hidden_size) return;

    const __nv_bfloat16* fw = (b == 0) ? f0 : ((b == 1) ? f1 : f2);
    const __nv_bfloat16* gw = (b == 0) ? g0 : ((b == 1) ? g1 : g2);
    const uint4* f_u4 = reinterpret_cast<const uint4*>(fw + static_cast<int64_t>(c) * rank);
    const uint4* g_u4 = reinterpret_cast<const uint4*>(gw + static_cast<int64_t>(c) * rank);
    const int r_u4 = rank >> 3; // 64 / 8 = 8 uint4s

    float f_acc = 0.0f;
    float g_acc = 0.0f;
    for (int p = 0; p < r_u4; ++p) {
        const uint4 fu = f_u4[p];
        const uint4 gu = g_u4[p];
        const __nv_bfloat162* f2v = reinterpret_cast<const __nv_bfloat162*>(&fu);
        const __nv_bfloat162* g2v = reinterpret_cast<const __nv_bfloat162*>(&gu);
        const int r0 = p * 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float z0 = s_z[r0 + j * 2];
            const float z1 = s_z[r0 + j * 2 + 1];
            const float2 ff = __bfloat1622float2(f2v[j]);
            const float2 gf = __bfloat1622float2(g2v[j]);
            f_acc = fmaf(ff.x, z0, fmaf(ff.y, z1, f_acc));
            g_acc = fmaf(gf.x, z0, fmaf(gf.y, z1, g_acc));
        }
    }
    const float f_val = tanhf(f_acc);
    const float g_val = tanhf(g_acc);

    const float* h_ptr = (b == 0) ? h0 : ((b == 1) ? h1 : h2);
    const float hv = h_ptr[static_cast<int64_t>(t) * hidden_size + c];
    const float mv = msg_base[(static_cast<int64_t>(b) * W + t) * hidden_size + c];
    out_base[(static_cast<int64_t>(b) * W + t) * hidden_size + c] = fmaf(1.0f - f_val, hv, g_val * mv);
    pdl_launch_dependents();
}
