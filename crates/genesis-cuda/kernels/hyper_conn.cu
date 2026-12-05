// ============================================================================
// Qwen4-GENESIS — Hyper-Connection Kernels (sm_120a, RTX 5090)
// ============================================================================
// Clean-sheet implementation of Qwen4 Hyper-Connections (80 layer sites + 1 final mixer):
//   - Grouped Gemma (1+w) RMSNorm (group_size = 2048 over 8192, 4 streams)
//   - Offline BF16 algebraic (1+w) fold into concatenated [260, 8192] W'_down || W'_inj
//   - Exact factors:
//       a     = silu((W_down @ n) / 4.0)
//       inj   = 2.0 * sigmoid((W_inj @ n) / 4.0)
//       mixed = 0.25 * sum_{s=0..3} (sigmoid(W_up @ a)_s * n_s)
//       R'    = R + inj_s * y
//   - Zero-atomic deterministic 9-slot MoE combine fused with R injection & RMS stats
//   - CTA-local 4-stream W_up reduction (never materializes [T, 8192] gates!)
//   - Optional zero-extra-FLOP DFlash2 tap tee on layers [20, 24, 28, 32, 36]
//   - Supports both Layout B (MXFP8 HC) and Layout A / B-BF16HC (BF16 HC)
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

struct alignas(32) u64x4_t {
    uint64_t a, b, c, d;
};

__device__ __forceinline__ u64x4_t ldg256_nc(const void* ptr) {
    u64x4_t v;
    asm volatile("ld.global.nc.L1::evict_first.L2::evict_first.v4.u64 {%0,%1,%2,%3}, [%4];\n"
                 : "=l"(v.a), "=l"(v.b), "=l"(v.c), "=l"(v.d)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t s) {
    uint32_t bits = static_cast<uint32_t>(s) << 23;
    return __uint_as_float(bits);
}

__device__ __forceinline__ __half2 e4m3x2_to_f16x2(uint16_t packed) {
    uint32_t h2;
    asm("{ cvt.rn.f16x2.e4m3x2 %0, %1; }\n" : "=r"(h2) : "h"(packed));
    return *reinterpret_cast<const __half2*>(&h2);
}

constexpr float HC_SX_INV   = 0.0078125f; // 1 / 128 -> guarantees E4M3 * norm NEVER overflows FP16!
constexpr float HC_SX_SCALE = 128.0f;

__device__ __forceinline__ float dot16_e4m3_h2(uint64_t lo, uint64_t hi, const __half2* __restrict__ sx8) {
    __half2 a0 = __hmul2(e4m3x2_to_f16x2(static_cast<uint16_t>(lo)),        sx8[0]);
    __half2 a1 = __hmul2(e4m3x2_to_f16x2(static_cast<uint16_t>(lo >> 16)),  sx8[1]);
    a0 = __hfma2(e4m3x2_to_f16x2(static_cast<uint16_t>(lo >> 32)), sx8[2], a0);
    a1 = __hfma2(e4m3x2_to_f16x2(static_cast<uint16_t>(lo >> 48)), sx8[3], a1);
    a0 = __hfma2(e4m3x2_to_f16x2(static_cast<uint16_t>(hi)),       sx8[4], a0);
    a1 = __hfma2(e4m3x2_to_f16x2(static_cast<uint16_t>(hi >> 16)), sx8[5], a1);
    a0 = __hfma2(e4m3x2_to_f16x2(static_cast<uint16_t>(hi >> 32)), sx8[6], a0);
    a1 = __hfma2(e4m3x2_to_f16x2(static_cast<uint16_t>(hi >> 48)), sx8[7], a1);
    a0 = __hadd2(a0, a1);
    return __low2float(a0) + __high2float(a0);
}

__device__ __forceinline__ float dot32_e4m3_h2(const u64x4_t& w32, const __half2* __restrict__ sx16) {
    return dot16_e4m3_h2(w32.a, w32.b, sx16) + dot16_e4m3_h2(w32.c, w32.d, sx16 + 8);
}

__device__ __forceinline__ float subwarp8_reduce_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

} // namespace

// ============================================================================
// Kernel 1: hc_embed_broadcast_kernel
// ============================================================================
// Copies emb[T, 2048] into all 4 streams of R[T, 4, 2048] and writes inv_rms[T, 4].
// Grid: (1, T, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) hc_embed_broadcast_kernel(
    const __nv_bfloat16* emb,                 // [T, 2048]
    __nv_bfloat16* R,                         // [T, 4, 2048]
    float* inv_rms_out,                       // [T, 4]
    const __nv_bfloat16* __restrict__ next_w_norm, // optional [4, 2048]
    __half* n_norm_h2_out,                    // optional [T, 4, 2048] FP16 pre-scaled by HC_SX_INV
    float eps,
    int use_pdl
) {
    (void)use_pdl;
    pdl_wait();
    pdl_launch_dependents();

    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int c0 = tid * 8;
    const uint4 v_u4 = *reinterpret_cast<const uint4*>(emb + static_cast<int64_t>(t) * 2048 + c0);
    const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v_u4);

    float rf[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(v2[i]);
        rf[i * 2]     = f.x;
        rf[i * 2 + 1] = f.y;
        sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
    }

    __nv_bfloat16* dst = R + static_cast<int64_t>(t) * 8192 + c0;
    *reinterpret_cast<uint4*>(dst + 0 * 2048) = v_u4;
    *reinterpret_cast<uint4*>(dst + 1 * 2048) = v_u4;
    *reinterpret_cast<uint4*>(dst + 2 * 2048) = v_u4;
    *reinterpret_cast<uint4*>(dst + 3 * 2048) = v_u4;

    sq = warp_reduce_sum(sq);
    __shared__ float s_w[8];
    __shared__ float s_ir;
    if ((tid & 31) == 0) s_w[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
        float ir = rsqrtf(tot * (1.0f / 2048.0f) + eps);
        s_ir = ir;
        float* ir_dst = inv_rms_out + static_cast<int64_t>(t) * 4;
        ir_dst[0] = ir;
        ir_dst[1] = ir;
        ir_dst[2] = ir;
        ir_dst[3] = ir;
    }
    __syncthreads();

    if (n_norm_h2_out != nullptr) {
        if (next_w_norm != nullptr) {
            const float ir = s_ir;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                uint4 wn_u4 = __ldg(reinterpret_cast<const uint4*>(next_w_norm + s * 2048 + c0));
                const __nv_bfloat162* wn2 = reinterpret_cast<const __nv_bfloat162*>(&wn_u4);
                __half2 out_h2[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 wnf = __bfloat1622float2(wn2[i]);
                    float n0 = __bfloat162float(__float2bfloat16(rf[i * 2]     * ir * (1.0f + wnf.x))) * HC_SX_INV;
                    float n1 = __bfloat162float(__float2bfloat16(rf[i * 2 + 1] * ir * (1.0f + wnf.y))) * HC_SX_INV;
                    out_h2[i] = __floats2half2_rn(n0, n1);
                }
                *reinterpret_cast<uint4*>(n_norm_h2_out + (static_cast<int64_t>(t) * 4 + s) * 2048 + c0) =
                    *reinterpret_cast<const uint4*>(out_h2);
            }
        } else {
            // Raw pre-scaled R * HC_SX_INV for offline-folded W'_di!
            __half2 out_h2[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                out_h2[i] = __floats2half2_rn(rf[i * 2] * HC_SX_INV, rf[i * 2 + 1] * HC_SX_INV);
            }
            const uint4 out_u4 = *reinterpret_cast<const uint4*>(out_h2);
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                *reinterpret_cast<uint4*>(n_norm_h2_out + (static_cast<int64_t>(t) * 4 + s) * 2048 + c0) = out_u4;
            }
        }
    }

    __syncthreads();
}



// ============================================================================
// Kernel 2: hc_rms_stats_kernel
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) hc_rms_stats_kernel(
    const __nv_bfloat16* R,                   // [T, 4, 2048]
    float* inv_rms_out,                       // [T, 4]
    const __nv_bfloat16* __restrict__ next_w_norm, // optional [4, 2048]
    __half* n_norm_h2_out,                    // optional [T, 4, 2048] FP16 pre-scaled by HC_SX_INV
    float eps,
    int use_pdl
) {
    (void)use_pdl;
    pdl_wait();
    pdl_launch_dependents();

    const int s = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int c0 = tid * 8;
    const uint4 r_u4 = *reinterpret_cast<const uint4*>(R + (static_cast<int64_t>(t) * 4 + s) * 2048 + c0);
    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&r_u4);

    float rf[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(r2[i]);
        rf[i * 2]     = f.x;
        rf[i * 2 + 1] = f.y;
        sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
    }
    sq = warp_reduce_sum(sq);
    __shared__ float s_w[8];
    __shared__ float s_ir;
    if ((tid & 31) == 0) s_w[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
        float ir = rsqrtf(tot * (1.0f / 2048.0f) + eps);
        s_ir = ir;
        inv_rms_out[static_cast<int64_t>(t) * 4 + s] = ir;
    }
    __syncthreads();

    if (n_norm_h2_out != nullptr) {
        __half2 out_h2[4];
        if (next_w_norm != nullptr) {
            const float ir = s_ir;
            uint4 wn_u4 = __ldg(reinterpret_cast<const uint4*>(next_w_norm + s * 2048 + c0));
            const __nv_bfloat162* wn2 = reinterpret_cast<const __nv_bfloat162*>(&wn_u4);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 wnf = __bfloat1622float2(wn2[i]);
                float n0 = __bfloat162float(__float2bfloat16(rf[i * 2]     * ir * (1.0f + wnf.x))) * HC_SX_INV;
                float n1 = __bfloat162float(__float2bfloat16(rf[i * 2 + 1] * ir * (1.0f + wnf.y))) * HC_SX_INV;
                out_h2[i] = __floats2half2_rn(n0, n1);
            }
        } else {
            // Raw pre-scaled R * HC_SX_INV for offline-folded W'_di!
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                out_h2[i] = __floats2half2_rn(rf[i * 2] * HC_SX_INV, rf[i * 2 + 1] * HC_SX_INV);
            }
        }
        *reinterpret_cast<uint4*>(n_norm_h2_out + (static_cast<int64_t>(t) * 4 + s) * 2048 + c0) =
            *reinterpret_cast<const uint4*>(out_h2);
    }

    __syncthreads();
}



// ============================================================================
// Kernel 3: hc_inject_and_rms_stats_kernel (Vectorized uint4 + fused n_norm_h2!)
// ============================================================================
// Cross-site fusion:
//   - Vectorized 128-bit uint4 loads of y_in (1 slot or 9 MoE slots) & R
//   - Updates R[t, s, c] += inj[t, s] * y_c
//   - Computes inv_rms_out[t, s] AND pre-normalizes next site's n_norm_h2_out[t, s, c]
//     in ONE single L2-resident pass (eliminating 130x redundant norm math in hc_down_inj)!
// Grid: (4, T, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) hc_inject_and_rms_stats_kernel(
    __nv_bfloat16* R,                         // [T, 4, 2048] in-place
    const __nv_bfloat16* y_in,                // [T, num_slots, 2048]
    const float* inj,                         // [T, 4]
    float* inv_rms_out,                       // [T, 4] (optional, may be nullptr)
    const __nv_bfloat16* __restrict__ next_w_norm, // optional [4, 2048]
    __half* n_norm_h2_out,                    // optional [T, 4, 2048] FP16 pre-scaled by HC_SX_INV
    int num_slots,                            // 1 for attn/dense, 9 for MoE (8 routed + 1 shared)
    float eps,
    int use_pdl
) {
    (void)use_pdl;
    const int s = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int c0 = tid * 8;

    // Preload immutable next_w_norm BEFORE pdl_wait()!
    uint4 wn_u4 = make_uint4(0u, 0u, 0u, 0u);
    if (next_w_norm != nullptr) {
        wn_u4 = __ldg(reinterpret_cast<const uint4*>(next_w_norm + s * 2048 + c0));
    }

    pdl_wait();
    pdl_launch_dependents();

    __nv_bfloat16* r_ptr = R + (static_cast<int64_t>(t) * 4 + s) * 2048 + c0;
    const float scale = inj[static_cast<int64_t>(t) * 4 + s];

    float yc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (num_slots < 0) {
        const int n_f32 = -num_slots;
        const float* yf_base = reinterpret_cast<const float*>(y_in) + static_cast<int64_t>(t) * n_f32 * 2048 + c0;
        for (int k = 0; k < n_f32; ++k) {
            const float4 v0 = *reinterpret_cast<const float4*>(yf_base + k * 2048);
            const float4 v1 = *reinterpret_cast<const float4*>(yf_base + k * 2048 + 4);
            yc[0] += v0.x; yc[1] += v0.y; yc[2] += v0.z; yc[3] += v0.w;
            yc[4] += v1.x; yc[5] += v1.y; yc[6] += v1.z; yc[7] += v1.w;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            yc[i] = __bfloat162float(__float2bfloat16(yc[i]));
        }
    } else if (num_slots == 1) {
        const __nv_bfloat16* y_base = y_in + static_cast<int64_t>(t) * 2048 + c0;
        uint4 yv = *reinterpret_cast<const uint4*>(y_base);
        const __nv_bfloat162* y2 = reinterpret_cast<const __nv_bfloat162*>(&yv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(y2[i]);
            yc[i * 2]     = f.x;
            yc[i * 2 + 1] = f.y;
        }
    } else {
        const __nv_bfloat16* y_base = y_in + static_cast<int64_t>(t) * num_slots * 2048 + c0;
        for (int k = 0; k < num_slots; ++k) {
            uint4 yv = *reinterpret_cast<const uint4*>(y_base + k * 2048);
            const __nv_bfloat162* y2 = reinterpret_cast<const __nv_bfloat162*>(&yv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(y2[i]);
                yc[i * 2]     += f.x;
                yc[i * 2 + 1] += f.y;
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            yc[i] = __bfloat162float(__float2bfloat16(yc[i]));
        }
    }

    uint4 rv = *reinterpret_cast<const uint4*>(r_ptr);
    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rv);
    __nv_bfloat162 r_out2[4];
    float r_new[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 ro = __bfloat1622float2(r2[i]);
        __nv_bfloat16 b0 = __float2bfloat16(fmaf(scale, yc[i * 2],     ro.x));
        __nv_bfloat16 b1 = __float2bfloat16(fmaf(scale, yc[i * 2 + 1], ro.y));
        r_out2[i] = __nv_bfloat162(b0, b1);
        float f0 = __bfloat162float(b0);
        float f1 = __bfloat162float(b1);
        r_new[i * 2]     = f0;
        r_new[i * 2 + 1] = f1;
        sq = fmaf(f0, f0, fmaf(f1, f1, sq));
    }
    *reinterpret_cast<uint4*>(r_ptr) = *reinterpret_cast<const uint4*>(r_out2);

    if (inv_rms_out != nullptr) {
        sq = warp_reduce_sum(sq);
        __shared__ float s_w[8];
        __shared__ float s_ir;
        if ((tid & 31) == 0) s_w[tid >> 5] = sq;
        __syncthreads();
        if (tid == 0) {
            float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
            float ir = rsqrtf(tot * (1.0f / 2048.0f) + eps);
            s_ir = ir;
            inv_rms_out[static_cast<int64_t>(t) * 4 + s] = ir;
        }
        __syncthreads();
        if (n_norm_h2_out != nullptr) {
            const float ir = s_ir;
            __half2 out_h2[4];
            if (next_w_norm != nullptr) {
                const __nv_bfloat162* wn2 = reinterpret_cast<const __nv_bfloat162*>(&wn_u4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 wnf = __bfloat1622float2(wn2[i]);
                    float n0 = __bfloat162float(__float2bfloat16(r_new[i * 2]     * ir * (1.0f + wnf.x))) * HC_SX_INV;
                    float n1 = __bfloat162float(__float2bfloat16(r_new[i * 2 + 1] * ir * (1.0f + wnf.y))) * HC_SX_INV;
                    out_h2[i] = __floats2half2_rn(n0, n1);
                }
            } else {
                const float ir_sx = ir * HC_SX_INV;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    out_h2[i] = __floats2half2_rn(r_new[i * 2] * ir_sx, r_new[i * 2 + 1] * ir_sx);
                }
            }
            *reinterpret_cast<uint4*>(n_norm_h2_out + (static_cast<int64_t>(t) * 4 + s) * 2048 + c0) =
                *reinterpret_cast<const uint4*>(out_h2);
        }
    }

    __syncthreads();
}



// ============================================================================
// Kernel 4A: hc_down_inj_mxfp8_kernel (260 CTAs x 256 thr = 12.2 warps/SM!)
// ============================================================================
// Consumes UNFOLDED concatenated W_di [out_rows, 8192] in MXFP8 + L2-resident n_norm_h2:
//   - Grid: (out_rows, T, 1)  [260 CTAs -> 2,080 warps across 170 SMs = 12.2 warps/SM!]
//   - Block: (256, 1, 1)      [1 thread = 1 MXFP8 block (32 cols) = 1 LDG.256, ZERO loop!]
//   - Pre-issues 100% of W_di (2.16 MB) BEFORE pdl_wait() -> completely hides hc_inject!
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) hc_down_inj_mxfp8_kernel(
    const __nv_bfloat16* R,                    // [T, 8192]
    float* inv_rms,                            // [T, 4] (written by CTA 0 when hc_sq_in != nullptr!)
    const float* hc_sq_in,                     // optional [4] zero-fence atomic sum-of-sq (for T==1!)
    const __nv_bfloat16* __restrict__ w_norm,  // [8192] Gemma (1+w), or nullptr if offline-folded into W_di!
    const __half* n_norm_h2_in,                // optional [T, 8192] pre-normalized half2 (0 = fallback)
    const uint8_t* __restrict__ w_q,           // [out_rows, 8192] E4M3 (folded when w_norm==nullptr)
    const uint8_t* __restrict__ w_s,           // [out_rows, 256] UE8M0
    __nv_bfloat16* a_out,                      // [T, 256]
    float* inj_out,                            // [T, 4] (may be nullptr when out_rows == 256)
    int out_rows,
    int use_pdl
) {
    (void)use_pdl;
    (void)out_rows;
    const int row = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x); // 0..255 -> 1 MXFP8 block = 32 cols!

    // Pre-issue 100% of immutable W_di LDG.256 BEFORE pdl_wait() (overlaps with producer!)
    const u64x4_t w32 = ldg256_nc(w_q + static_cast<int64_t>(row) * 8192 + tid * 32);
    const float   sc  = ue8m0_to_f32(__ldg(w_s + static_cast<int64_t>(row) * 256 + tid));

    pdl_wait();
    pdl_launch_dependents();

    __half2 n_h2[16];
    float sc_eff = sc;
    if (n_norm_h2_in != nullptr) {
        // ZERO float conversions! Direct 4x uint4 load of L2-resident FP16 (pre-scaled by HC_SX_INV)!
        const uint4* n_u4 = reinterpret_cast<const uint4*>(n_norm_h2_in + static_cast<int64_t>(t) * 8192 + tid * 32);
        *reinterpret_cast<uint4*>(&n_h2[0])  = n_u4[0];
        *reinterpret_cast<uint4*>(&n_h2[4])  = n_u4[1];
        *reinterpret_cast<uint4*>(&n_h2[8])  = n_u4[2];
        *reinterpret_cast<uint4*>(&n_h2[12]) = n_u4[3];
        if (w_norm == nullptr) {
            // Folded W'_di + raw R_h16: scale dot product by ir[stream_id] in 1 scalar multiply!
            const int stream_id = tid >> 6;
            float ir;
            if (hc_sq_in != nullptr) {
                ir = rsqrtf(hc_sq_in[stream_id] * (1.0f / 2048.0f) + 1e-6f);
                if (row == 0 && (tid & 63) == 0) inv_rms[stream_id] = ir;
            } else {
                ir = inv_rms[static_cast<int64_t>(t) * 4 + stream_id];
            }
            sc_eff = sc * ir;
        }
    } else {
        const int stream_id = tid >> 6;
        float ir;
        if (hc_sq_in != nullptr) {
            ir = rsqrtf(hc_sq_in[stream_id] * (1.0f / 2048.0f) + 1e-6f);
            if (row == 0 && (tid & 63) == 0) {
                inv_rms[stream_id] = ir;
            }
        } else {
            ir = inv_rms[static_cast<int64_t>(t) * 4 + stream_id];
        }
        const uint4* r_u4 = reinterpret_cast<const uint4*>(R + static_cast<int64_t>(t) * 8192 + tid * 32);
        if (w_norm == nullptr) {
            // Fast path: (1 + w_norm) offline-folded from BF16 into W'_di -> ZERO w_norm reads!
            sc_eff = sc * ir;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                uint4 rv = r_u4[g];
                const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rv);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 rf = __bfloat1622float2(r2[i]);
                    n_h2[g * 4 + i] = __floats2half2_rn(rf.x * HC_SX_INV, rf.y * HC_SX_INV);
                }
            }
        } else {
            const uint4* wn_u4 = reinterpret_cast<const uint4*>(w_norm + tid * 32);
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                uint4 rv  = r_u4[g];
                uint4 wnv = __ldg(&wn_u4[g]);
                const __nv_bfloat162* r2  = reinterpret_cast<const __nv_bfloat162*>(&rv);
                const __nv_bfloat162* wn2 = reinterpret_cast<const __nv_bfloat162*>(&wnv);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 rf  = __bfloat1622float2(r2[i]);
                    float2 wnf = __bfloat1622float2(wn2[i]);
                    float n0 = __bfloat162float(__float2bfloat16(rf.x * ir * (1.0f + wnf.x))) * HC_SX_INV;
                    float n1 = __bfloat162float(__float2bfloat16(rf.y * ir * (1.0f + wnf.y))) * HC_SX_INV;
                    n_h2[g * 4 + i] = __floats2half2_rn(n0, n1);
                }
            }
        }
    }

    float acc = warp_reduce_sum(dot32_e4m3_h2(w32, n_h2) * sc_eff);
    __shared__ float s_w[8];
    if ((tid & 31) == 0) s_w[tid >> 5] = acc;
    __syncthreads();

    if (tid == 0) {
        float dot = (s_w[0] + s_w[1] + s_w[2] + s_w[3]
                   + s_w[4] + s_w[5] + s_w[6] + s_w[7]) * (0.25f * HC_SX_SCALE);
        float sig = 1.0f / (1.0f + expf(-dot));
        if (row < 256) {
            a_out[static_cast<int64_t>(t) * 256 + row] = __float2bfloat16(dot * sig);
        } else if (inj_out != nullptr) {
            inj_out[static_cast<int64_t>(t) * 4 + (row - 256)] = 2.0f * sig;
        }
    }
}



// ============================================================================
// Kernel 4B: hc_down_inj_bf16_kernel (Layout A / Layout B-BF16HC, 2 rows/CTA)
// ============================================================================
// Grid: ((out_rows + 1) / 2, T, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) hc_down_inj_bf16_kernel(
    const __nv_bfloat16* R,                    // [T, 8192]
    const float* inv_rms,                      // [T, 4]
    const __nv_bfloat16* __restrict__ w_norm,  // [8192] Gemma (1+w), 16 KiB L2 resident!
    const __nv_bfloat16* __restrict__ w_bf16,  // [out_rows, 8192] BF16 (unfolded)
    __nv_bfloat16* a_out,                      // [T, 256]
    float* inj_out,                            // [T, 4] (may be nullptr)
    int out_rows,
    int use_pdl
) {
    (void)use_pdl;
    pdl_wait();
    pdl_launch_dependents();

    const int row0 = static_cast<int>(blockIdx.x) * 2;
    const int row1 = row0 + 1;
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x); // 32 cols per thread
    const int stream_id = tid >> 6;
    const float ir = inv_rms[static_cast<int64_t>(t) * 4 + stream_id];
    const bool has_r1 = (row1 < out_rows);

    const __nv_bfloat16* w0_ptr = w_bf16 + static_cast<int64_t>(row0) * 8192 + tid * 32;
    const __nv_bfloat16* w1_ptr = w_bf16 + static_cast<int64_t>(row1) * 8192 + tid * 32;
    const uint4* r_u4  = reinterpret_cast<const uint4*>(R + static_cast<int64_t>(t) * 8192 + tid * 32);
    const uint4* wn_u4 = reinterpret_cast<const uint4*>(w_norm + tid * 32);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        u64x4_t wv0 = ldg256_nc(w0_ptr + p * 16);
        u64x4_t wv1;
        if (has_r1) wv1 = ldg256_nc(w1_ptr + p * 16);
        uint4 ra = r_u4[p * 2];
        uint4 rb = r_u4[p * 2 + 1];
        uint4 wna = __ldg(&wn_u4[p * 2]);
        uint4 wnb = __ldg(&wn_u4[p * 2 + 1]);
        const __nv_bfloat162* w0_2 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
        const __nv_bfloat162* w1_2 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
        const __nv_bfloat162* r2a  = reinterpret_cast<const __nv_bfloat162*>(&ra);
        const __nv_bfloat162* r2b  = reinterpret_cast<const __nv_bfloat162*>(&rb);
        const __nv_bfloat162* wn2a = reinterpret_cast<const __nv_bfloat162*>(&wna);
        const __nv_bfloat162* wn2b = reinterpret_cast<const __nv_bfloat162*>(&wnb);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float2 rf  = __bfloat1622float2(i < 4 ? r2a[i] : r2b[i - 4]);
            float2 wnf = __bfloat1622float2(i < 4 ? wn2a[i] : wn2b[i - 4]);
            float n0 = __bfloat162float(__float2bfloat16(rf.x * ir * (1.0f + wnf.x)));
            float n1 = __bfloat162float(__float2bfloat16(rf.y * ir * (1.0f + wnf.y)));
            float2 wf0 = __bfloat1622float2(w0_2[i]);
            acc0 = fmaf(wf0.x, n0, fmaf(wf0.y, n1, acc0));
            if (has_r1) {
                float2 wf1 = __bfloat1622float2(w1_2[i]);
                acc1 = fmaf(wf1.x, n0, fmaf(wf1.y, n1, acc1));
            }
        }
    }

    float v0 = warp_reduce_sum(acc0);
    float v1 = has_r1 ? warp_reduce_sum(acc1) : 0.0f;
    __shared__ float s_w[2][8];
    if ((tid & 31) == 0) {
        s_w[0][tid >> 5] = v0;
        s_w[1][tid >> 5] = v1;
    }
    __syncthreads();

    if (tid < 2) {
        const int r = row0 + tid;
        if (r < out_rows) {
            float dot = (s_w[tid][0] + s_w[tid][1] + s_w[tid][2] + s_w[tid][3]
                       + s_w[tid][4] + s_w[tid][5] + s_w[tid][6] + s_w[tid][7]) * 0.25f;
            float sig = 1.0f / (1.0f + expf(-dot));
            if (r < 256) {
                a_out[static_cast<int64_t>(t) * 256 + r] = __float2bfloat16(dot * sig);
            } else if (inj_out != nullptr) {
                inj_out[static_cast<int64_t>(t) * 4 + (r - 256)] = 2.0f * sig;
            }
        }
    }

    __syncthreads();
}



// ============================================================================
// Kernel 5A: hc_up_mix_mxfp8_kernel (256 CTAs x 128 thr, 100% W_up PDL-prefetched!)
// ============================================================================
// Channel-interleaved W_up [256_blk, 4_streams, 8_lc, 256_k] in MXFP8:
//   - Grid: (256, T, 1)  -- 8 channels/CTA (100% of 170 SMs active, 1,024 warps!)
//   - Block: (128, 1, 1) -- 4 warps (1 per stream); 4 subwarps x 8 lanes -> 2x LDG.256 BEFORE pdl_wait!
// ============================================================================
extern "C" __global__ void __launch_bounds__(128) hc_up_mix_mxfp8_kernel(
    const __nv_bfloat16* a_in,                    // [T, 256]
    const __nv_bfloat16* R,                       // [T, 4, 2048]
    const float* inv_rms,                         // [T, 4]
    float* hc_sq_zero_opt,                        // optional [4] zeroed by CTA 0 after pdl_wait!
    const __nv_bfloat16* __restrict__ w_norm,     // [4, 2048] Gemma (1+w)
    const __half* n_norm_h2_in,                   // optional [T, 4, 2048] pre-normalized half2 (0 = fallback)
    const uint8_t* __restrict__ w_up_q,           // [256, 4, 8, 256] E4M3
    const uint8_t* __restrict__ w_up_s,           // [256, 4, 8, 8]   UE8M0 (256/32 = 8 blocks)
    __nv_bfloat16* mixed_out,                     // [T, 2048]
    __nv_bfloat16* dflash_tap_out,                // optional [T, dflash_tap_stride]
    int dflash_tap_stride,                        // e.g. 10240
    int dflash_tap_col_offset,                    // tap_slot * 2048
    int use_pdl
) {
    (void)use_pdl;
    const int blk = static_cast<int>(blockIdx.x); // 0..255 -> 8 channels c0..c0+7 (256 CTAs -> 100% SMs!)
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int s = tid >> 5;                       // stream 0..3
    const int lane = tid & 31;
    const int sub_id = lane >> 3;                 // 0..3 -> 4 channels in parallel per warp!
    const int slane  = lane & 7;                  // 0..7 -> 32 cols = 1 MXFP8 block = 1 LDG.256!
    const int c0 = blk * 8;

    // Issue BOTH immutable LDG.256 weight loads (ch 0..3 and ch 4..7) BEFORE pdl_wait()!
    const int64_t r0 = static_cast<int64_t>(blk * 4 + s) * 8 + sub_id;
    const int64_t r1 = r0 + 4;
    const u64x4_t w0 = ldg256_nc(w_up_q + r0 * 256 + slane * 32);
    const float sc0 = ue8m0_to_f32(__ldg(w_up_s + r0 * 8 + slane));
    const u64x4_t w1 = ldg256_nc(w_up_q + r1 * 256 + slane * 32);
    const float sc1 = ue8m0_to_f32(__ldg(w_up_s + r1 * 8 + slane));

    pdl_wait();
    pdl_launch_dependents();

    if (hc_sq_zero_opt != nullptr && blk == 0 && t == 0 && tid < 4) {
        hc_sq_zero_opt[tid] = 0.0f;
    }

    __shared__ __half2 s_a[128];                  // 256 elements pre-scaled by HC_SX_INV (512 B!)
    __shared__ float s_stream_val[4][8];          // 128 B

    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(a_in + static_cast<int64_t>(t) * 256);
    float2 af = __bfloat1622float2(a2[tid]);
    s_a[tid] = __floats2half2_rn(af.x * HC_SX_INV, af.y * HC_SX_INV);
    __syncthreads();

    const __half* n_h_s = (n_norm_h2_in != nullptr)
        ? (n_norm_h2_in + (static_cast<int64_t>(t) * 4 + s) * 2048 + c0)
        : nullptr;
    const float ir = (n_h_s == nullptr) ? inv_rms[static_cast<int64_t>(t) * 4 + s] : 0.0f;
    const __nv_bfloat16* r_s  = R + (static_cast<int64_t>(t) * 4 + s) * 2048 + c0;
    const __nv_bfloat16* wn_s = w_norm + s * 2048 + c0;
    const __half2* sa_blk = s_a + slane * 16;

    float dot0 = subwarp8_reduce_sum(dot32_e4m3_h2(w0, sa_blk) * sc0) * HC_SX_SCALE;
    float dot1 = subwarp8_reduce_sum(dot32_e4m3_h2(w1, sa_blk) * sc1) * HC_SX_SCALE;
    if (slane == 0) {
        const int ch0 = sub_id;
        const int ch1 = sub_id + 4;
        float n0 = (n_h_s != nullptr)
            ? (__half2float(n_h_s[ch0]) * HC_SX_SCALE)
            : __bfloat162float(__float2bfloat16(__bfloat162float(r_s[ch0]) * ir * (1.0f + __bfloat162float(wn_s[ch0]))));
        float n1 = (n_h_s != nullptr)
            ? (__half2float(n_h_s[ch1]) * HC_SX_SCALE)
            : __bfloat162float(__float2bfloat16(__bfloat162float(r_s[ch1]) * ir * (1.0f + __bfloat162float(wn_s[ch1]))));
        s_stream_val[s][ch0] = (1.0f / (1.0f + expf(-dot0))) * n0;
        s_stream_val[s][ch1] = (1.0f / (1.0f + expf(-dot1))) * n1;
    }
    __syncthreads();

    if (tid < 8) {
        float mixed = 0.25f * (s_stream_val[0][tid] + s_stream_val[1][tid]
                             + s_stream_val[2][tid] + s_stream_val[3][tid]);
        __nv_bfloat16 out_bf = __float2bfloat16(mixed);
        mixed_out[static_cast<int64_t>(t) * 2048 + c0 + tid] = out_bf;
        if (dflash_tap_out != nullptr) {
            dflash_tap_out[static_cast<int64_t>(t) * dflash_tap_stride + dflash_tap_col_offset + c0 + tid] = out_bf;
        }
    }

    __syncthreads();
}

// ============================================================================
// Kernel 5B: hc_up_mix_bf16_kernel (Layout A / Layout B-BF16HC)
// ============================================================================
// Channel-interleaved W_up [256_blk, 4_streams, 8_lc, 256_k] in BF16.
// Grid: (256, T, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(128) hc_up_mix_bf16_kernel(
    const __nv_bfloat16* a_in,                    // [T, 256]
    const __nv_bfloat16* R,                       // [T, 4, 2048]
    const float* inv_rms,                         // [T, 4]
    const __nv_bfloat16* __restrict__ w_norm,     // [4, 2048] Gemma (1+w)
    const __nv_bfloat16* __restrict__ w_up_bf16,  // [256, 4, 8, 256] BF16
    __nv_bfloat16* mixed_out,                     // [T, 2048]
    __nv_bfloat16* dflash_tap_out,                // optional
    int dflash_tap_stride,
    int dflash_tap_col_offset,
    int use_pdl
) {
    pdl_wait();
    pdl_launch_dependents();

    const int blk = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int s = tid >> 5;
    const int lane = tid & 31;
    const int c0 = blk * 8;

    __shared__ float s_a[256];
    __shared__ float s_stream_val[4][8];

    const __nv_bfloat16* a_t = a_in + static_cast<int64_t>(t) * 256;
    s_a[tid]       = __bfloat162float(a_t[tid]);
    s_a[tid + 128] = __bfloat162float(a_t[tid + 128]);
    __syncthreads();

    const float ir = inv_rms[static_cast<int64_t>(t) * 4 + s];
    const __nv_bfloat16* r_s = R + (static_cast<int64_t>(t) * 4 + s) * 2048 + c0;
    const __nv_bfloat16* wn_s = w_norm + s * 2048 + c0;
    const int64_t row_base = static_cast<int64_t>(blk * 4 + s) * 8;

    #pragma unroll
    for (int lc = 0; lc < 8; ++lc) {
        const int64_t r_idx = row_base + lc;
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_up_bf16 + r_idx * 256 + lane * 8));
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 wf = __bfloat1622float2(w2[i]);
            dot = fmaf(wf.x, s_a[lane * 8 + i * 2], dot);
            dot = fmaf(wf.y, s_a[lane * 8 + i * 2 + 1], dot);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            float sig = 1.0f / (1.0f + expf(-dot));
            float n_val = __bfloat162float(__float2bfloat16(
                __bfloat162float(r_s[lc]) * ir * (1.0f + __bfloat162float(wn_s[lc]))
            ));
            s_stream_val[s][lc] = sig * n_val;
        }
    }
    __syncthreads();

    if (tid < 8) {
        float mixed = 0.25f * (s_stream_val[0][tid] + s_stream_val[1][tid]
                             + s_stream_val[2][tid] + s_stream_val[3][tid]);
        __nv_bfloat16 out_bf = __float2bfloat16(mixed);
        mixed_out[static_cast<int64_t>(t) * 2048 + c0 + tid] = out_bf;
        if (dflash_tap_out != nullptr) {
            dflash_tap_out[static_cast<int64_t>(t) * dflash_tap_stride + dflash_tap_col_offset + c0 + tid] = out_bf;
        }
    }

    __syncthreads();
}

__device__ __forceinline__ void hc_mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1)
    );
}

// ============================================================================
// Phase 5A Kernel 6A: Decode-Once + Pre-Normalized FP16 hc_down_inj_mxfp8_w_kernel!
// Decodes E4M3 weight vector w_u256 -> w_h2[16] ONCE before the W-token loop,
// and when n_norm_h2_in != nullptr, executes 16 pure __hfma2/tok (ZERO BF16->FP32->FP16)!
// Grid: (out_rows, 1, 1), Block: (256, 1, 1)
// ============================================================================
// Wave 1A-3C: 2-row/CTA hc_down_inj_mxfp8_w_kernel (130 CTAs = 1 single wave on 170 SMs,
// 2x lower L2 activation bandwidth on n_norm_h2_in, 100% bit-exact!).
extern "C" __global__ void __launch_bounds__(256, 2) hc_down_inj_mxfp8_w_kernel(
    const __nv_bfloat16* __restrict__ R,          // [W, 8192]
    const float* __restrict__ inv_rms,            // [W, 4]
    const __nv_bfloat16* __restrict__ w_norm,     // [8192] or nullptr if folded!
    const __half* __restrict__ n_norm_h2_in,      // optional [W, 8192] pre-scaled FP16 (from hc_inject!)
    const uint8_t* __restrict__ w_q,              // [out_rows, 8192] E4M3
    const uint8_t* __restrict__ w_s,              // [out_rows, 256]  UE8M0
    __nv_bfloat16* __restrict__ a_out,            // [W, 256]
    float* __restrict__ inj_out,                  // [W, 4] or nullptr when out_rows == 256
    int out_rows,
    int W                                         // 1..16
) {
    const int row0 = static_cast<int>(blockIdx.x) * 2;
    const int row1 = row0 + 1;
    const int tid  = static_cast<int>(threadIdx.x); // 0..255 -> 32 cols!
    if (row0 >= out_rows) return;
    const bool has_r1 = (row1 < out_rows);

    // Pre-issue 100% of BOTH rows' W'_di BEFORE pdl_wait() — decoded ONCE for all W tokens!
    const u64x4_t w0_u = ldg256_nc(w_q + static_cast<int64_t>(row0) * 8192 + tid * 32);
    const float sc0    = ue8m0_to_f32(__ldg(w_s + static_cast<int64_t>(row0) * 256 + tid));
    u64x4_t w1_u       = {0ull, 0ull, 0ull, 0ull};
    float sc1          = 0.0f;
    if (has_r1) {
        w1_u = ldg256_nc(w_q + static_cast<int64_t>(row1) * 8192 + tid * 32);
        sc1  = ue8m0_to_f32(__ldg(w_s + static_cast<int64_t>(row1) * 256 + tid));
    }
    const int stream_id = tid >> 6; // 0..3

    // Decode all 32 E4M3 weights per row to 16 half2 registers ONCE!
    __half2 w0_h2[16];
    w0_h2[0]  = e4m3x2_to_f16x2(static_cast<uint16_t>(w0_u.a));
    w0_h2[1]  = e4m3x2_to_f16x2(static_cast<uint16_t>(w0_u.a >> 16));
    w0_h2[2]  = e4m3x2_to_f16x2(static_cast<uint16_t>(w0_u.a >> 32));
    w0_h2[3]  = e4m3x2_to_f16x2(static_cast<uint16_t>(w0_u.a >> 48));
    w0_h2[4]  = e4m3x2_to_f16x2(static_cast<uint16_t>(w0_u.b));
    w0_h2[5]  = e4m3x2_to_f16x2(static_cast<uint16_t>(w0_u.b >> 16));
    w0_h2[6]  = e4m3x2_to_f16x2(static_cast<uint16_t>(w0_u.b >> 32));
    w0_h2[7]  = e4m3x2_to_f16x2(static_cast<uint16_t>(w0_u.b >> 48));
    w0_h2[8]  = e4m3x2_to_f16x2(static_cast<uint16_t>(w0_u.c));
    w0_h2[9]  = e4m3x2_to_f16x2(static_cast<uint16_t>(w0_u.c >> 16));
    w0_h2[10] = e4m3x2_to_f16x2(static_cast<uint16_t>(w0_u.c >> 32));
    w0_h2[11] = e4m3x2_to_f16x2(static_cast<uint16_t>(w0_u.c >> 48));
    w0_h2[12] = e4m3x2_to_f16x2(static_cast<uint16_t>(w0_u.d));
    w0_h2[13] = e4m3x2_to_f16x2(static_cast<uint16_t>(w0_u.d >> 16));
    w0_h2[14] = e4m3x2_to_f16x2(static_cast<uint16_t>(w0_u.d >> 32));
    w0_h2[15] = e4m3x2_to_f16x2(static_cast<uint16_t>(w0_u.d >> 48));

    __half2 w1_h2[16];
    w1_h2[0]  = e4m3x2_to_f16x2(static_cast<uint16_t>(w1_u.a));
    w1_h2[1]  = e4m3x2_to_f16x2(static_cast<uint16_t>(w1_u.a >> 16));
    w1_h2[2]  = e4m3x2_to_f16x2(static_cast<uint16_t>(w1_u.a >> 32));
    w1_h2[3]  = e4m3x2_to_f16x2(static_cast<uint16_t>(w1_u.a >> 48));
    w1_h2[4]  = e4m3x2_to_f16x2(static_cast<uint16_t>(w1_u.b));
    w1_h2[5]  = e4m3x2_to_f16x2(static_cast<uint16_t>(w1_u.b >> 16));
    w1_h2[6]  = e4m3x2_to_f16x2(static_cast<uint16_t>(w1_u.b >> 32));
    w1_h2[7]  = e4m3x2_to_f16x2(static_cast<uint16_t>(w1_u.b >> 48));
    w1_h2[8]  = e4m3x2_to_f16x2(static_cast<uint16_t>(w1_u.c));
    w1_h2[9]  = e4m3x2_to_f16x2(static_cast<uint16_t>(w1_u.c >> 16));
    w1_h2[10] = e4m3x2_to_f16x2(static_cast<uint16_t>(w1_u.c >> 32));
    w1_h2[11] = e4m3x2_to_f16x2(static_cast<uint16_t>(w1_u.c >> 48));
    w1_h2[12] = e4m3x2_to_f16x2(static_cast<uint16_t>(w1_u.d));
    w1_h2[13] = e4m3x2_to_f16x2(static_cast<uint16_t>(w1_u.d >> 16));
    w1_h2[14] = e4m3x2_to_f16x2(static_cast<uint16_t>(w1_u.d >> 32));
    w1_h2[15] = e4m3x2_to_f16x2(static_cast<uint16_t>(w1_u.d >> 48));

    pdl_wait();
    pdl_launch_dependents();

    __shared__ float s_wsum[2][16][8]; // 1 KiB SMEM -> 1 single barrier across all W tokens & 2 rows!

    if (n_norm_h2_in != nullptr && w_norm == nullptr) {
        // Fast path: 16 pure __hfma2/tok per row on L2-hot FP16 (loaded ONCE for both rows!)
        for (int t = 0; t < W; ++t) {
            __half2 a00 = __float2half2_rn(0.0f), a01 = __float2half2_rn(0.0f);
            __half2 a10 = __float2half2_rn(0.0f), a11 = __float2half2_rn(0.0f);
            const uint4* nh_u4 = reinterpret_cast<const uint4*>(n_norm_h2_in + static_cast<int64_t>(t) * 8192 + tid * 32);
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint4 nv = nh_u4[g];
                const __half2* n2 = reinterpret_cast<const __half2*>(&nv);
                a00 = __hfma2(w0_h2[g * 4 + 0], n2[0], a00);
                a01 = __hfma2(w0_h2[g * 4 + 1], n2[1], a01);
                a00 = __hfma2(w0_h2[g * 4 + 2], n2[2], a00);
                a01 = __hfma2(w0_h2[g * 4 + 3], n2[3], a01);
                a10 = __hfma2(w1_h2[g * 4 + 0], n2[0], a10);
                a11 = __hfma2(w1_h2[g * 4 + 1], n2[1], a11);
                a10 = __hfma2(w1_h2[g * 4 + 2], n2[2], a10);
                a11 = __hfma2(w1_h2[g * 4 + 3], n2[3], a11);
            }
            a00 = __hadd2(a00, a01);
            a10 = __hadd2(a10, a11);
            const float w_acc0 = warp_reduce_sum((__low2float(a00) + __high2float(a00)) * sc0);
            const float w_acc1 = warp_reduce_sum((__low2float(a10) + __high2float(a10)) * sc1);
            if ((tid & 31) == 0) {
                s_wsum[0][t][tid >> 5] = w_acc0;
                s_wsum[1][t][tid >> 5] = w_acc1;
            }
        }
    } else if (w_norm == nullptr) {
        for (int t = 0; t < W; ++t) {
            __half2 a00 = __float2half2_rn(0.0f), a01 = __float2half2_rn(0.0f);
            __half2 a10 = __float2half2_rn(0.0f), a11 = __float2half2_rn(0.0f);
            const float ir = inv_rms[static_cast<int64_t>(t) * 4 + stream_id];
            const uint4* r_u4 = reinterpret_cast<const uint4*>(R + static_cast<int64_t>(t) * 8192 + tid * 32);
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint4 rv = r_u4[g];
                const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rv);
                const float2 f0 = __bfloat1622float2(r2[0]);
                const float2 f1 = __bfloat1622float2(r2[1]);
                const float2 f2 = __bfloat1622float2(r2[2]);
                const float2 f3 = __bfloat1622float2(r2[3]);
                const __half2 n0 = __floats2half2_rn(f0.x * HC_SX_INV, f0.y * HC_SX_INV);
                const __half2 n1 = __floats2half2_rn(f1.x * HC_SX_INV, f1.y * HC_SX_INV);
                const __half2 n2 = __floats2half2_rn(f2.x * HC_SX_INV, f2.y * HC_SX_INV);
                const __half2 n3 = __floats2half2_rn(f3.x * HC_SX_INV, f3.y * HC_SX_INV);
                a00 = __hfma2(w0_h2[g * 4 + 0], n0, a00);
                a01 = __hfma2(w0_h2[g * 4 + 1], n1, a01);
                a00 = __hfma2(w0_h2[g * 4 + 2], n2, a00);
                a01 = __hfma2(w0_h2[g * 4 + 3], n3, a01);
                a10 = __hfma2(w1_h2[g * 4 + 0], n0, a10);
                a11 = __hfma2(w1_h2[g * 4 + 1], n1, a11);
                a10 = __hfma2(w1_h2[g * 4 + 2], n2, a10);
                a11 = __hfma2(w1_h2[g * 4 + 3], n3, a11);
            }
            a00 = __hadd2(a00, a01);
            a10 = __hadd2(a10, a11);
            const float w_acc0 = warp_reduce_sum((__low2float(a00) + __high2float(a00)) * (sc0 * ir));
            const float w_acc1 = warp_reduce_sum((__low2float(a10) + __high2float(a10)) * (sc1 * ir));
            if ((tid & 31) == 0) {
                s_wsum[0][t][tid >> 5] = w_acc0;
                s_wsum[1][t][tid >> 5] = w_acc1;
            }
        }
    } else {
        for (int t = 0; t < W; ++t) {
            __half2 a00 = __float2half2_rn(0.0f), a01 = __float2half2_rn(0.0f);
            __half2 a10 = __float2half2_rn(0.0f), a11 = __float2half2_rn(0.0f);
            const float ir = inv_rms[static_cast<int64_t>(t) * 4 + stream_id];
            const uint4* r_u4 = reinterpret_cast<const uint4*>(R + static_cast<int64_t>(t) * 8192 + tid * 32);
            const uint4* wn_u4 = reinterpret_cast<const uint4*>(w_norm + tid * 32);
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint4 rv = r_u4[g];
                const uint4 wv = wn_u4[g];
                const __nv_bfloat162* r2  = reinterpret_cast<const __nv_bfloat162*>(&rv);
                const __nv_bfloat162* wn2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 rf  = __bfloat1622float2(r2[i]);
                    const float2 wnf = __bfloat1622float2(wn2[i]);
                    const float n0 = __bfloat162float(__float2bfloat16(rf.x * ir * (1.0f + wnf.x)));
                    const float n1 = __bfloat162float(__float2bfloat16(rf.y * ir * (1.0f + wnf.y)));
                    const __half2 nh = __floats2half2_rn(n0 * HC_SX_INV, n1 * HC_SX_INV);
                    if (i & 1) {
                        a01 = __hfma2(w0_h2[g * 4 + i], nh, a01);
                        a11 = __hfma2(w1_h2[g * 4 + i], nh, a11);
                    } else {
                        a00 = __hfma2(w0_h2[g * 4 + i], nh, a00);
                        a10 = __hfma2(w1_h2[g * 4 + i], nh, a10);
                    }
                }
            }
            a00 = __hadd2(a00, a01);
            a10 = __hadd2(a10, a11);
            const float w_acc0 = warp_reduce_sum((__low2float(a00) + __high2float(a00)) * sc0);
            const float w_acc1 = warp_reduce_sum((__low2float(a10) + __high2float(a10)) * sc1);
            if ((tid & 31) == 0) {
                s_wsum[0][t][tid >> 5] = w_acc0;
                s_wsum[1][t][tid >> 5] = w_acc1;
            }
        }
    }
    __syncthreads();

    if (tid < 2 * W) {
        const int r_loc = (tid >= W) ? 1 : 0;
        const int t     = (tid >= W) ? (tid - W) : tid;
        const int row   = row0 + r_loc;
        if (row < out_rows) {
            const float dot = (s_wsum[r_loc][t][0] + s_wsum[r_loc][t][1] + s_wsum[r_loc][t][2] + s_wsum[r_loc][t][3]
                             + s_wsum[r_loc][t][4] + s_wsum[r_loc][t][5] + s_wsum[r_loc][t][6] + s_wsum[r_loc][t][7])
                            * (0.25f * HC_SX_SCALE);
            const float sig = 1.0f / (1.0f + expf(-dot));
            if (row < 256) {
                a_out[static_cast<int64_t>(t) * 256 + row] = __float2bfloat16(dot * sig);
            } else if (inj_out != nullptr) {
                inj_out[static_cast<int64_t>(t) * 4 + (row - 256)] = 2.0f * sig;
            }
        }
    }
}

// ============================================================================
// Phase 4B Kernel 6B: Decode-Once HMMA m16n8k16 hc_up_mix_mxfp8_w_kernel!
// Grid: (256, 1, 1), Block: (128, 1, 1) (4 warps = 2 stream-pairs x 2 K-halves!)
// ============================================================================
extern "C" __global__ void __launch_bounds__(128, 4) hc_up_mix_mxfp8_w_kernel(
    const __nv_bfloat16* __restrict__ a_in,       // [W, 256] (used when part_a_in == nullptr)
    const __nv_bfloat16* __restrict__ R,          // [W, 4, 2048]
    const float* __restrict__ inv_rms,            // [W, 4]
    const __nv_bfloat16* __restrict__ w_norm,     // [4, 2048] Gemma (1+w)
    const uint8_t* __restrict__ w_up_q,           // [256, 4, 8, 256] E4M3
    const uint8_t* __restrict__ w_up_s,           // [256, 4, 8, 8]   UE8M0
    __nv_bfloat16* __restrict__ mixed_out,        // [W, 2048]
    __nv_bfloat16* __restrict__ dflash_tap_out,   // optional [W, dflash_tap_stride]
    int dflash_tap_stride,
    int dflash_tap_col_offset,
    int W,                                        // 1..16
    const float* __restrict__ part_a_in,          // optional [W, part_row_stride, 8] from hc_down_inj_hmma_w8!
    float* __restrict__ inj_out,                  // optional [W, 4] reduced by blockIdx.x == 0!
    int part_row_stride,                          // 260 or 256
    __half* __restrict__ mixed_f16_out            // optional [W, 2048] pre-scaled __half (* HC_SX_INV) for MoE w13!
) {
    const int blk        = static_cast<int>(blockIdx.x); // 0..255 -> 8 channels c0..c0+7
    const int tid        = static_cast<int>(threadIdx.x); // 0..127
    const int warp       = tid >> 5;                      // 0..3
    const int s_pair     = warp >> 1;                     // 0 -> streams {0,1}; 1 -> streams {2,3}
    const int wk         = warp & 1;                      // 0 -> cols 0..127; 1 -> cols 128..255
    const int lane       = tid & 31;
    const int group_id   = lane >> 2;                     // 0..7 -> channel 0..7 (or token 0..7)
    const int tid_in_grp = lane & 3;                      // 0..3 -> 32 cols = 1 MXFP8 block = 1 LDG.256!
    const int c0         = blk * 8;
    const int col_base   = wk * 128 + tid_in_grp * 32;
    const int kb         = col_base >> 5;

    constexpr float HC_UP_BOOST   = 256.0f;
    constexpr float HC_UP_UNBOOST = (1.0f / 256.0f) * HC_SX_SCALE;

    const int64_t r0_idx = static_cast<int64_t>(blk * 4 + s_pair * 2) * 8 + group_id;
    const int64_t r1_idx = static_cast<int64_t>(blk * 4 + s_pair * 2 + 1) * 8 + group_id;
    const u64x4_t w0  = ldg256_nc(w_up_q + r0_idx * 256 + col_base);
    const u64x4_t w1  = ldg256_nc(w_up_q + r1_idx * 256 + col_base);
    const __half2 sc0 = __float2half2_rn(ue8m0_to_f32(__ldg(w_up_s + r0_idx * 8 + kb)) * HC_UP_BOOST);
    const __half2 sc1 = __float2half2_rn(ue8m0_to_f32(__ldg(w_up_s + r1_idx * 8 + kb)) * HC_UP_BOOST);

    pdl_wait();
    pdl_launch_dependents();

    __shared__ __half2 s_a[16][128]; // 8 KiB
    union UpReduceSmem {
        float s_kpart[2][16][16];    // 2 KiB (wk==1 -> wk==0)
        float s_sval[16][4][8];      // 2 KiB (4 streams -> avg)
    };
    __shared__ UpReduceSmem sm;

    const int total_h2 = W * 128;
    if (part_a_in != nullptr) {
        for (int idx = tid; idx < total_h2; idx += 128) {
            const int t   = idx >> 7;
            const int c2  = idx & 127;
            const int col = c2 * 2;
            const float* bp0 = part_a_in + (static_cast<int64_t>(t) * part_row_stride + col) * 8;
            const float4 p0a = __ldg(reinterpret_cast<const float4*>(bp0));
            const float4 p0b = __ldg(reinterpret_cast<const float4*>(bp0 + 4));
            const float4 p1a = __ldg(reinterpret_cast<const float4*>(bp0 + 8));
            const float4 p1b = __ldg(reinterpret_cast<const float4*>(bp0 + 12));
            const float d0 = ((p0a.x + p0a.y) + (p0a.z + p0a.w) + (p0b.x + p0b.y) + (p0b.z + p0b.w)) * 0.125f;
            const float d1 = ((p1a.x + p1a.y) + (p1a.z + p1a.w) + (p1b.x + p1b.y) + (p1b.z + p1b.w)) * 0.125f;
            const float a0 = __bfloat162float(__float2bfloat16(d0 / (1.0f + expf(-d0))));
            const float a1 = __bfloat162float(__float2bfloat16(d1 / (1.0f + expf(-d1))));
            s_a[t][c2] = __floats2half2_rn(a0 * HC_SX_INV, a1 * HC_SX_INV);
        }
        if (blk == 0 && inj_out != nullptr && tid < W * 4) {
            const int t = tid >> 2;
            const int s = tid & 3;
            const float* bp = part_a_in + (static_cast<int64_t>(t) * part_row_stride + 256 + s) * 8;
            const float4 pa = __ldg(reinterpret_cast<const float4*>(bp));
            const float4 pb = __ldg(reinterpret_cast<const float4*>(bp + 4));
            const float dot = ((pa.x + pa.y) + (pa.z + pa.w) + (pb.x + pb.y) + (pb.z + pb.w)) * 0.125f;
            inj_out[static_cast<int64_t>(t) * 4 + s] = 2.0f / (1.0f + expf(-dot));
        }
    } else {
        for (int idx = tid; idx < total_h2; idx += 128) {
            const int t  = idx >> 7;
            const int c2 = idx & 127;
            const __nv_bfloat162 ab = *reinterpret_cast<const __nv_bfloat162*>(
                a_in + static_cast<int64_t>(t) * 256 + c2 * 2
            );
            const float2 af = __bfloat1622float2(ab);
            s_a[t][c2] = __floats2half2_rn(af.x * HC_SX_INV, af.y * HC_SX_INV);
        }
    }
    __syncthreads();

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint64_t w0_q[4] = {w0.a, w0.b, w0.c, w0.d};
    const uint64_t w1_q[4] = {w1.a, w1.b, w1.c, w1.d};
    const __half2* sa0 = (group_id < W) ? &s_a[group_id][col_base >> 1] : nullptr;
    const __half2* sa1 = (W > 8 && (8 + group_id) < W) ? &s_a[8 + group_id][col_base >> 1] : nullptr;

    #pragma unroll
    for (int q8 = 0; q8 < 4; ++q8) {
        const uint64_t v0 = w0_q[q8];
        const uint64_t v1 = w1_q[q8];
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const uint32_t u0 = static_cast<uint32_t>(v0 >> (sub * 32));
            const uint32_t u1 = static_cast<uint32_t>(v1 >> (sub * 32));
            __half2 h0a = __hmul2(e4m3x2_to_f16x2(static_cast<uint16_t>(u0 & 0xFFFFu)), sc0);
            __half2 h0b = __hmul2(e4m3x2_to_f16x2(static_cast<uint16_t>(u0 >> 16)),     sc0);
            __half2 h1a = __hmul2(e4m3x2_to_f16x2(static_cast<uint16_t>(u1 & 0xFFFFu)), sc1);
            __half2 h1b = __hmul2(e4m3x2_to_f16x2(static_cast<uint16_t>(u1 >> 16)),     sc1);
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&h0a);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&h1a);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&h0b);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&h1b);

            const int off2 = q8 * 4 + sub * 2;
            uint32_t b0 = 0u, b1 = 0u;
            if (sa0 != nullptr) {
                b0 = *reinterpret_cast<const uint32_t*>(&sa0[off2]);
                b1 = *reinterpret_cast<const uint32_t*>(&sa0[off2 + 1]);
            }
            hc_mma_m16n8k16_f16(acc0[0], acc0[1], acc0[2], acc0[3], a0, a1, a2, a3, b0, b1);

            if (W > 8) {
                uint32_t b2 = 0u, b3 = 0u;
                if (sa1 != nullptr) {
                    b2 = *reinterpret_cast<const uint32_t*>(&sa1[off2]);
                    b3 = *reinterpret_cast<const uint32_t*>(&sa1[off2 + 1]);
                }
                hc_mma_m16n8k16_f16(acc1[0], acc1[1], acc1[2], acc1[3], a0, a1, a2, a3, b2, b3);
            }
        }
    }

    const int tl0 = tid_in_grp * 2;
    if (wk == 1) {
        sm.s_kpart[s_pair][group_id][tl0]         = acc0[0];
        sm.s_kpart[s_pair][group_id][tl0 + 1]     = acc0[1];
        sm.s_kpart[s_pair][group_id + 8][tl0]     = acc0[2];
        sm.s_kpart[s_pair][group_id + 8][tl0 + 1] = acc0[3];
        if (W > 8) {
            sm.s_kpart[s_pair][group_id][8 + tl0]         = acc1[0];
            sm.s_kpart[s_pair][group_id][8 + tl0 + 1]     = acc1[1];
            sm.s_kpart[s_pair][group_id + 8][8 + tl0]     = acc1[2];
            sm.s_kpart[s_pair][group_id + 8][8 + tl0 + 1] = acc1[3];
        }
    }
    __syncthreads();

    // Load combined dots into registers BEFORE overwriting union SMEM with s_sval!
    float d_lo0 = 0.0f, d_lo1 = 0.0f, d_hi0 = 0.0f, d_hi1 = 0.0f;
    float d2_lo0 = 0.0f, d2_lo1 = 0.0f, d2_hi0 = 0.0f, d2_hi1 = 0.0f;
    if (wk == 0) {
        d_lo0 = (acc0[0] + sm.s_kpart[s_pair][group_id][tl0])         * HC_UP_UNBOOST;
        d_lo1 = (acc0[1] + sm.s_kpart[s_pair][group_id][tl0 + 1])     * HC_UP_UNBOOST;
        d_hi0 = (acc0[2] + sm.s_kpart[s_pair][group_id + 8][tl0])     * HC_UP_UNBOOST;
        d_hi1 = (acc0[3] + sm.s_kpart[s_pair][group_id + 8][tl0 + 1]) * HC_UP_UNBOOST;
        if (W > 8) {
            d2_lo0 = (acc1[0] + sm.s_kpart[s_pair][group_id][8 + tl0])         * HC_UP_UNBOOST;
            d2_lo1 = (acc1[1] + sm.s_kpart[s_pair][group_id][8 + tl0 + 1])     * HC_UP_UNBOOST;
            d2_hi0 = (acc1[2] + sm.s_kpart[s_pair][group_id + 8][8 + tl0])     * HC_UP_UNBOOST;
            d2_hi1 = (acc1[3] + sm.s_kpart[s_pair][group_id + 8][8 + tl0 + 1]) * HC_UP_UNBOOST;
        }
    }
    __syncthreads();

    if (wk == 0) {
        const int s0 = s_pair * 2;
        const int s1 = s0 + 1;
        const float wn0 = 1.0f + __bfloat162float(__ldg(w_norm + s0 * 2048 + c0 + group_id));
        const float wn1 = 1.0f + __bfloat162float(__ldg(w_norm + s1 * 2048 + c0 + group_id));
        auto emit_pair = [&](int t, float dl, float dh) {
            if (t < W) {
                const float ir0 = inv_rms[static_cast<int64_t>(t) * 4 + s0];
                const float ir1 = inv_rms[static_cast<int64_t>(t) * 4 + s1];
                const float r0 = __bfloat162float(R[(static_cast<int64_t>(t) * 4 + s0) * 2048 + c0 + group_id]);
                const float r1 = __bfloat162float(R[(static_cast<int64_t>(t) * 4 + s1) * 2048 + c0 + group_id]);
                const float n0 = __bfloat162float(__float2bfloat16(r0 * ir0 * wn0));
                const float n1 = __bfloat162float(__float2bfloat16(r1 * ir1 * wn1));
                sm.s_sval[t][s0][group_id] = (1.0f / (1.0f + expf(-dl))) * n0;
                sm.s_sval[t][s1][group_id] = (1.0f / (1.0f + expf(-dh))) * n1;
            }
        };
        emit_pair(tl0,     d_lo0, d_hi0);
        emit_pair(tl0 + 1, d_lo1, d_hi1);
        if (W > 8) {
            emit_pair(8 + tl0,     d2_lo0, d2_hi0);
            emit_pair(8 + tl0 + 1, d2_lo1, d2_hi1);
        }
    }
    __syncthreads();

    if (tid < W * 8) {
        const int t  = tid >> 3;
        const int ch = tid & 7;
        const float mixed = 0.25f * (sm.s_sval[t][0][ch] + sm.s_sval[t][1][ch]
                                   + sm.s_sval[t][2][ch] + sm.s_sval[t][3][ch]);
        const __nv_bfloat16 out_bf = __float2bfloat16(mixed);
        mixed_out[static_cast<int64_t>(t) * 2048 + c0 + ch] = out_bf;
        if (mixed_f16_out != nullptr) {
            mixed_f16_out[static_cast<int64_t>(t) * 2048 + c0 + ch] =
                __float2half_rn(__bfloat162float(out_bf) * HC_SX_INV);
        }
        if (dflash_tap_out != nullptr) {
            dflash_tap_out[static_cast<int64_t>(t) * dflash_tap_stride + dflash_tap_col_offset + c0 + ch] = out_bf;
        }
    }
}

// ============================================================================
// Phase 4B Kernel 6C: Fused HMMA hc_up_mix_mxfp8_w + MXFP8 Activation Quantizer!
// Eliminates 41 standalone qwen4_quantize_bf16_to_mxfp8 launches (-41 graph nodes!)
// Grid: (64, 1, 1) (32 channels/CTA = 1 exact MXFP8 block!), Block: (512, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(512, 2) hc_up_mix_mxfp8_w_quant_kernel(
    const __nv_bfloat16* __restrict__ a_in,       // [W, 256] (used when part_a_in == nullptr)
    const __nv_bfloat16* __restrict__ R,          // [W, 4, 2048]
    const float* __restrict__ inv_rms,            // [W, 4]
    const __nv_bfloat16* __restrict__ w_norm,     // [4, 2048] Gemma (1+w)
    const uint8_t* __restrict__ w_up_q,           // [256, 4, 8, 256] E4M3
    const uint8_t* __restrict__ w_up_s,           // [256, 4, 8, 8]   UE8M0
    __nv_bfloat16* __restrict__ mixed_out,        // [W, 2048]
    uint8_t* __restrict__ mixed_q_out,            // [W, 2048] E4M3
    uint8_t* __restrict__ mixed_s_out,            // [W, 64]   UE8M0
    __nv_bfloat16* __restrict__ dflash_tap_out,   // optional [W, dflash_tap_stride]
    int dflash_tap_stride,
    int dflash_tap_col_offset,
    int W,                                        // 1..16
    const float* __restrict__ part_a_in,          // optional [W, part_row_stride, 8]
    float* __restrict__ inj_out,                  // optional [W, 4]
    int part_row_stride                           // 260 or 256
) {
    const int blk32      = static_cast<int>(blockIdx.x); // 0..63 -> 32 channels!
    const int tid        = static_cast<int>(threadIdx.x); // 0..511
    const int warp       = tid >> 5;                      // 0..15
    const int pair       = warp >> 1;                     // 0..7 (4 ch_blks x 2 s_pairs!)
    const int ch_blk     = pair >> 1;                     // 0..3 -> 8 channels each!
    const int s_pair     = pair & 1;                      // 0 -> streams {0,1}; 1 -> {2,3}
    const int wk         = warp & 1;                      // 0 -> cols 0..127; 1 -> 128..255
    const int lane       = tid & 31;
    const int group_id   = lane >> 2;                     // 0..7
    const int tid_in_grp = lane & 3;                      // 0..3
    const int blk8       = blk32 * 4 + ch_blk;
    const int c0_32      = blk32 * 32;
    const int ch32       = ch_blk * 8 + group_id;
    const int col_base   = wk * 128 + tid_in_grp * 32;
    const int kb         = col_base >> 5;

    constexpr float HC_UP_BOOST   = 256.0f;
    constexpr float HC_UP_UNBOOST = (1.0f / 256.0f) * HC_SX_SCALE;

    const int64_t r0_idx = static_cast<int64_t>(blk8 * 4 + s_pair * 2) * 8 + group_id;
    const int64_t r1_idx = static_cast<int64_t>(blk8 * 4 + s_pair * 2 + 1) * 8 + group_id;
    const u64x4_t w0  = ldg256_nc(w_up_q + r0_idx * 256 + col_base);
    const u64x4_t w1  = ldg256_nc(w_up_q + r1_idx * 256 + col_base);
    const __half2 sc0 = __float2half2_rn(ue8m0_to_f32(__ldg(w_up_s + r0_idx * 8 + kb)) * HC_UP_BOOST);
    const __half2 sc1 = __float2half2_rn(ue8m0_to_f32(__ldg(w_up_s + r1_idx * 8 + kb)) * HC_UP_BOOST);

    pdl_wait();
    pdl_launch_dependents();

    __shared__ __half2 s_a[16][128]; // 8 KiB
    union QuantUpSmem {
        float s_kpart[8][16][16];    // 8 KiB
        float s_sval[16][4][32];     // 8 KiB
    };
    __shared__ QuantUpSmem sm;

    const int total_h2 = W * 128;
    if (part_a_in != nullptr) {
        for (int idx = tid; idx < total_h2; idx += 512) {
            const int t   = idx >> 7;
            const int c2  = idx & 127;
            const int col = c2 * 2;
            const float* bp0 = part_a_in + (static_cast<int64_t>(t) * part_row_stride + col) * 8;
            const float4 p0a = __ldg(reinterpret_cast<const float4*>(bp0));
            const float4 p0b = __ldg(reinterpret_cast<const float4*>(bp0 + 4));
            const float4 p1a = __ldg(reinterpret_cast<const float4*>(bp0 + 8));
            const float4 p1b = __ldg(reinterpret_cast<const float4*>(bp0 + 12));
            const float d0 = ((p0a.x + p0a.y) + (p0a.z + p0a.w) + (p0b.x + p0b.y) + (p0b.z + p0b.w)) * 0.125f;
            const float d1 = ((p1a.x + p1a.y) + (p1a.z + p1a.w) + (p1b.x + p1b.y) + (p1b.z + p1b.w)) * 0.125f;
            const float a0 = __bfloat162float(__float2bfloat16(d0 / (1.0f + expf(-d0))));
            const float a1 = __bfloat162float(__float2bfloat16(d1 / (1.0f + expf(-d1))));
            s_a[t][c2] = __floats2half2_rn(a0 * HC_SX_INV, a1 * HC_SX_INV);
        }
        if (blk32 == 0 && inj_out != nullptr && tid < W * 4) {
            const int t = tid >> 2;
            const int s = tid & 3;
            const float* bp = part_a_in + (static_cast<int64_t>(t) * part_row_stride + 256 + s) * 8;
            const float4 pa = __ldg(reinterpret_cast<const float4*>(bp));
            const float4 pb = __ldg(reinterpret_cast<const float4*>(bp + 4));
            const float dot = ((pa.x + pa.y) + (pa.z + pa.w) + (pb.x + pb.y) + (pb.z + pb.w)) * 0.125f;
            inj_out[static_cast<int64_t>(t) * 4 + s] = 2.0f / (1.0f + expf(-dot));
        }
    } else {
        for (int idx = tid; idx < total_h2; idx += 512) {
            const int t  = idx >> 7;
            const int c2 = idx & 127;
            const __nv_bfloat162 ab = *reinterpret_cast<const __nv_bfloat162*>(
                a_in + static_cast<int64_t>(t) * 256 + c2 * 2
            );
            const float2 af = __bfloat1622float2(ab);
            s_a[t][c2] = __floats2half2_rn(af.x * HC_SX_INV, af.y * HC_SX_INV);
        }
    }
    __syncthreads();

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint64_t w0_q[4] = {w0.a, w0.b, w0.c, w0.d};
    const uint64_t w1_q[4] = {w1.a, w1.b, w1.c, w1.d};
    const __half2* sa0 = (group_id < W) ? &s_a[group_id][col_base >> 1] : nullptr;
    const __half2* sa1 = (W > 8 && (8 + group_id) < W) ? &s_a[8 + group_id][col_base >> 1] : nullptr;

    #pragma unroll
    for (int q8 = 0; q8 < 4; ++q8) {
        const uint64_t v0 = w0_q[q8];
        const uint64_t v1 = w1_q[q8];
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const uint32_t u0 = static_cast<uint32_t>(v0 >> (sub * 32));
            const uint32_t u1 = static_cast<uint32_t>(v1 >> (sub * 32));
            __half2 h0a = __hmul2(e4m3x2_to_f16x2(static_cast<uint16_t>(u0 & 0xFFFFu)), sc0);
            __half2 h0b = __hmul2(e4m3x2_to_f16x2(static_cast<uint16_t>(u0 >> 16)),     sc0);
            __half2 h1a = __hmul2(e4m3x2_to_f16x2(static_cast<uint16_t>(u1 & 0xFFFFu)), sc1);
            __half2 h1b = __hmul2(e4m3x2_to_f16x2(static_cast<uint16_t>(u1 >> 16)),     sc1);
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&h0a);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&h1a);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&h0b);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&h1b);

            const int off2 = q8 * 4 + sub * 2;
            uint32_t b0 = 0u, b1 = 0u;
            if (sa0 != nullptr) {
                b0 = *reinterpret_cast<const uint32_t*>(&sa0[off2]);
                b1 = *reinterpret_cast<const uint32_t*>(&sa0[off2 + 1]);
            }
            hc_mma_m16n8k16_f16(acc0[0], acc0[1], acc0[2], acc0[3], a0, a1, a2, a3, b0, b1);

            if (W > 8) {
                uint32_t b2 = 0u, b3 = 0u;
                if (sa1 != nullptr) {
                    b2 = *reinterpret_cast<const uint32_t*>(&sa1[off2]);
                    b3 = *reinterpret_cast<const uint32_t*>(&sa1[off2 + 1]);
                }
                hc_mma_m16n8k16_f16(acc1[0], acc1[1], acc1[2], acc1[3], a0, a1, a2, a3, b2, b3);
            }
        }
    }

    const int tl0 = tid_in_grp * 2;
    if (wk == 1) {
        sm.s_kpart[pair][group_id][tl0]         = acc0[0];
        sm.s_kpart[pair][group_id][tl0 + 1]     = acc0[1];
        sm.s_kpart[pair][group_id + 8][tl0]     = acc0[2];
        sm.s_kpart[pair][group_id + 8][tl0 + 1] = acc0[3];
        if (W > 8) {
            sm.s_kpart[pair][group_id][8 + tl0]         = acc1[0];
            sm.s_kpart[pair][group_id][8 + tl0 + 1]     = acc1[1];
            sm.s_kpart[pair][group_id + 8][8 + tl0]     = acc1[2];
            sm.s_kpart[pair][group_id + 8][8 + tl0 + 1] = acc1[3];
        }
    }
    __syncthreads();

    float d_lo0 = 0.0f, d_lo1 = 0.0f, d_hi0 = 0.0f, d_hi1 = 0.0f;
    float d2_lo0 = 0.0f, d2_lo1 = 0.0f, d2_hi0 = 0.0f, d2_hi1 = 0.0f;
    if (wk == 0) {
        d_lo0 = (acc0[0] + sm.s_kpart[pair][group_id][tl0])         * HC_UP_UNBOOST;
        d_lo1 = (acc0[1] + sm.s_kpart[pair][group_id][tl0 + 1])     * HC_UP_UNBOOST;
        d_hi0 = (acc0[2] + sm.s_kpart[pair][group_id + 8][tl0])     * HC_UP_UNBOOST;
        d_hi1 = (acc0[3] + sm.s_kpart[pair][group_id + 8][tl0 + 1]) * HC_UP_UNBOOST;
        if (W > 8) {
            d2_lo0 = (acc1[0] + sm.s_kpart[pair][group_id][8 + tl0])         * HC_UP_UNBOOST;
            d2_lo1 = (acc1[1] + sm.s_kpart[pair][group_id][8 + tl0 + 1])     * HC_UP_UNBOOST;
            d2_hi0 = (acc1[2] + sm.s_kpart[pair][group_id + 8][8 + tl0])     * HC_UP_UNBOOST;
            d2_hi1 = (acc1[3] + sm.s_kpart[pair][group_id + 8][8 + tl0 + 1]) * HC_UP_UNBOOST;
        }
    }
    __syncthreads();

    if (wk == 0) {
        const int s0 = s_pair * 2;
        const int s1 = s0 + 1;
        const float wn0 = 1.0f + __bfloat162float(__ldg(w_norm + s0 * 2048 + c0_32 + ch32));
        const float wn1 = 1.0f + __bfloat162float(__ldg(w_norm + s1 * 2048 + c0_32 + ch32));
        auto emit_pair = [&](int t, float dl, float dh) {
            if (t < W) {
                const float ir0 = inv_rms[static_cast<int64_t>(t) * 4 + s0];
                const float ir1 = inv_rms[static_cast<int64_t>(t) * 4 + s1];
                const float r0 = __bfloat162float(R[(static_cast<int64_t>(t) * 4 + s0) * 2048 + c0_32 + ch32]);
                const float r1 = __bfloat162float(R[(static_cast<int64_t>(t) * 4 + s1) * 2048 + c0_32 + ch32]);
                const float n0 = __bfloat162float(__float2bfloat16(r0 * ir0 * wn0));
                const float n1 = __bfloat162float(__float2bfloat16(r1 * ir1 * wn1));
                sm.s_sval[t][s0][ch32] = (1.0f / (1.0f + expf(-dl))) * n0;
                sm.s_sval[t][s1][ch32] = (1.0f / (1.0f + expf(-dh))) * n1;
            }
        };
        emit_pair(tl0,     d_lo0, d_hi0);
        emit_pair(tl0 + 1, d_lo1, d_hi1);
        if (W > 8) {
            emit_pair(8 + tl0,     d2_lo0, d2_hi0);
            emit_pair(8 + tl0 + 1, d2_lo1, d2_hi1);
        }
    }
    __syncthreads();

    // W warps (warp = t < W, lane = 0..31 = 1 exact MXFP8 block!) emit BF16 + tap + MXFP8!
    if (warp < W) {
        const int t = warp;
        const float mixed = 0.25f * (sm.s_sval[t][0][lane] + sm.s_sval[t][1][lane]
                                   + sm.s_sval[t][2][lane] + sm.s_sval[t][3][lane]);
        const __nv_bfloat16 out_bf = __float2bfloat16(mixed);
        const int col = c0_32 + lane;
        mixed_out[static_cast<int64_t>(t) * 2048 + col] = out_bf;
        if (dflash_tap_out != nullptr) {
            dflash_tap_out[static_cast<int64_t>(t) * dflash_tap_stride + dflash_tap_col_offset + col] = out_bf;
        }
        // Quantize exact BF16-rounded value -> MXFP8 (bit-identical to standalone quantizer!)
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
            int exp_unbiased = static_cast<int>((bits >> 23) & 0xFFu) - 127;
            if ((bits & 0x7FFFFFu) != 0u) exp_unbiased += 1;
            int biased = exp_unbiased + 127;
            if (biased < 1) biased = 1;
            if (biased > 254) biased = 254;
            ue8m0 = static_cast<uint8_t>(biased);
            inv_scale = __uint_as_float(static_cast<uint32_t>(254 - biased) << 23);
        }
        const __nv_fp8_e4m3 q = __nv_fp8_e4m3(v * inv_scale);
        mixed_q_out[static_cast<int64_t>(t) * 2048 + col] = *reinterpret_cast<const uint8_t*>(&q);
        if (lane == 0) {
            mixed_s_out[static_cast<int64_t>(t) * 64 + blk32] = ue8m0;
        }
    }
}

// ============================================================================
// Wave 2 Kernel 6A-HMMA: Split-K=8 HMMA m16n8k16 hc_down_inj_hmma_w8_kernel!
//   - Grid: (ceil(out_rows/16), 8, 1) = 136 CTAs (1 single wave on 170 SMs!)
//   - 8x less L2 activation traffic on n_norm_h2_in (2.08 MiB vs 16.6 MiB!)
//   - Last-CTA per tile_m reduces all 8 splits -> writes final a_out[W, 256] + inj_out[W, 4]
//     directly (ZERO extra kernel, keeps 256-CTA hc_up_mix at 2.8 us!)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 4) hc_down_inj_hmma_w8_kernel(
    const __half* __restrict__ n_norm_h2_in,      // [W, 8192] pre-scaled FP16 (r * ir * HC_SX_INV)
    const uint8_t* __restrict__ w_q,              // [out_rows, 8192] E4M3 (offline folded!)
    const uint8_t* __restrict__ w_s,              // [out_rows, 256]  UE8M0
    float* part_a_out,                            // [W, out_rows, 8] FP32 scratch
    int32_t* tile_done,                           // [17] I32 zero-init scratch (self-resetting!)
    __nv_bfloat16* __restrict__ a_out,            // [W, 256] BF16
    float* __restrict__ inj_out,                  // [W, 4] FP32 or nullptr
    int out_rows,                                 // 260 or 256
    int W                                         // 1..8
) {
    const int tile_m     = static_cast<int>(blockIdx.x);
    const int row0       = tile_m * 16;
    const int ks_id      = static_cast<int>(blockIdx.y); // 0..7 -> 1024 cols/split
    const int tid        = static_cast<int>(threadIdx.x); // 0..255
    const int warp       = tid >> 5;                      // 0..7 -> 128 cols/warp
    const int lane       = tid & 31;
    const int group_id   = lane >> 2;                     // 0..7
    const int tid_in_grp = lane & 3;                      // 0..3 -> 32 cols = 1 exact MXFP8 block!
    if (row0 >= out_rows) return;

    const int col_base = ks_id * 1024 + warp * 128 + tid_in_grp * 32;
    const int kb       = col_base >> 5; // 0..255
    const int r_lo     = row0 + group_id;
    const int r_hi     = r_lo + 8;

    constexpr float HC_DOWN_BOOST = 256.0f; // Exact pow2 -> net factor with HC_SX_INV (1/128) * 0.25 = 0.125f!

    u64x4_t w0 = {0ull, 0ull, 0ull, 0ull};
    u64x4_t w1 = {0ull, 0ull, 0ull, 0ull};
    __half2 sc0 = __float2half2_rn(0.0f);
    __half2 sc1 = __float2half2_rn(0.0f);
    if (r_lo < out_rows) {
        w0  = ldg256_nc(w_q + static_cast<int64_t>(r_lo) * 8192 + col_base);
        sc0 = __float2half2_rn(ue8m0_to_f32(__ldg(w_s + static_cast<int64_t>(r_lo) * 256 + kb)) * HC_DOWN_BOOST);
    }
    if (r_hi < out_rows) {
        w1  = ldg256_nc(w_q + static_cast<int64_t>(r_hi) * 8192 + col_base);
        sc1 = __float2half2_rn(ue8m0_to_f32(__ldg(w_s + static_cast<int64_t>(r_hi) * 256 + kb)) * HC_DOWN_BOOST);
    }

    pdl_wait();
    pdl_launch_dependents();

    const __half* np0 = (group_id < W) ? (n_norm_h2_in + static_cast<int64_t>(group_id) * 8192 + col_base) : nullptr;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint64_t w0_q[4] = {w0.a, w0.b, w0.c, w0.d};
    const uint64_t w1_q[4] = {w1.a, w1.b, w1.c, w1.d};

    #pragma unroll
    for (int q8 = 0; q8 < 4; ++q8) {
        const uint64_t v0 = w0_q[q8];
        const uint64_t v1 = w1_q[q8];
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const uint32_t u0 = static_cast<uint32_t>(v0 >> (sub * 32));
            const uint32_t u1 = static_cast<uint32_t>(v1 >> (sub * 32));
            __half2 h0a = __hmul2(e4m3x2_to_f16x2(static_cast<uint16_t>(u0 & 0xFFFFu)), sc0);
            __half2 h0b = __hmul2(e4m3x2_to_f16x2(static_cast<uint16_t>(u0 >> 16)),     sc0);
            __half2 h1a = __hmul2(e4m3x2_to_f16x2(static_cast<uint16_t>(u1 & 0xFFFFu)), sc1);
            __half2 h1b = __hmul2(e4m3x2_to_f16x2(static_cast<uint16_t>(u1 >> 16)),     sc1);
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&h0a);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&h1a);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&h0b);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&h1b);
            uint32_t b0 = 0u, b1 = 0u;
            if (np0 != nullptr) {
                const uint2 nv = __ldg(reinterpret_cast<const uint2*>(np0 + q8 * 8 + sub * 4));
                b0 = nv.x; b1 = nv.y;
            }
            hc_mma_m16n8k16_f16(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, b0, b1);
        }
    }

    __shared__ float s_out[8][16][8]; // 4 KiB SMEM -> 4 CTAs/SM!
    __shared__ int s_is_last;
    const int tl0 = tid_in_grp * 2;
    s_out[warp][group_id][tl0]         = acc[0];
    s_out[warp][group_id][tl0 + 1]     = acc[1];
    s_out[warp][group_id + 8][tl0]     = acc[2];
    s_out[warp][group_id + 8][tl0 + 1] = acc[3];
    __syncthreads();

    const int total_out = 16 * W;
    if (tid < total_out) {
        const int r = tid & 15;
        const int t = tid >> 4;
        const int g_row = row0 + r;
        if (g_row < out_rows) {
            const float sum = ((s_out[0][r][t] + s_out[1][r][t]) + (s_out[2][r][t] + s_out[3][r][t]))
                            + ((s_out[4][r][t] + s_out[5][r][t]) + (s_out[6][r][t] + s_out[7][r][t]));
            part_a_out[(static_cast<int64_t>(t) * out_rows + g_row) * 8 + ks_id] = sum;
        }
        if (a_out != nullptr) __threadfence();
    }
    // Atomic-free fast exit when downstream hc_up_mix reduces part_a_out directly!
    if (a_out == nullptr) return;
    __syncthreads();
    if (tid == 0) {
        int prev;
        asm volatile(
            "atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n"
            : "=r"(prev)
            : "l"(&tile_done[tile_m])
            : "memory"
        );
        s_is_last = (prev == 7) ? 1 : 0;
    }
    __syncthreads();

    if (s_is_last) {
        if (tid < total_out) {
            const int r = tid & 15;
            const int t = tid >> 4;
            const int g_row = row0 + r;
            if (g_row < out_rows) {
                const float* bp = part_a_out + (static_cast<int64_t>(t) * out_rows + g_row) * 8;
                float4 pa, pb;
                asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(pa.x),"=f"(pa.y),"=f"(pa.z),"=f"(pa.w) : "l"(bp));
                asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(pb.x),"=f"(pb.y),"=f"(pb.z),"=f"(pb.w) : "l"(bp + 4));
                const float dot = ((pa.x + pa.y) + (pa.z + pa.w) + (pb.x + pb.y) + (pb.z + pb.w)) * 0.125f;
                const float sig = 1.0f / (1.0f + expf(-dot));
                if (g_row < 256) {
                    a_out[static_cast<int64_t>(t) * 256 + g_row] = __float2bfloat16(dot * sig);
                } else if (inj_out != nullptr) {
                    inj_out[static_cast<int64_t>(t) * 4 + (g_row - 256)] = 2.0f * sig;
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            asm volatile(
                "st.release.gpu.global.s32 [%0], 0;\n"
                :
                : "l"(&tile_done[tile_m])
                : "memory"
            );
        }
    }
}

// ============================================================================
// Wave 2 Kernel 6B-64CTA: 64-CTA x 512-thr hc_up_mix_mxfp8_w_64cta_kernel!
//   - 4x lower L2 traffic on part_a_in vs 256-CTA hc_up_mix_mxfp8_w (4.2 MiB vs 16.9 MiB!)
//   - Optional fused mixed_f16_out (* HC_SX_INV) for zero-cost MoE w13_union_w8!
// Grid: (64, 1, 1), Block: (512, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(512, 2) hc_up_mix_mxfp8_w_64cta_kernel(
    const __nv_bfloat16* __restrict__ a_in,       // [W, 256] (used when part_a_in == nullptr)
    const __nv_bfloat16* __restrict__ R,          // [W, 4, 2048]
    const float* __restrict__ inv_rms,            // [W, 4]
    const __nv_bfloat16* __restrict__ w_norm,     // [4, 2048] Gemma (1+w)
    const uint8_t* __restrict__ w_up_q,           // [256, 4, 8, 256] E4M3
    const uint8_t* __restrict__ w_up_s,           // [256, 4, 8, 8]   UE8M0
    __nv_bfloat16* __restrict__ mixed_out,        // [W, 2048]
    __nv_bfloat16* __restrict__ dflash_tap_out,   // optional [W, dflash_tap_stride]
    int dflash_tap_stride,
    int dflash_tap_col_offset,
    int W,                                        // 1..16
    const float* __restrict__ part_a_in,          // optional [W, part_row_stride, 8]
    float* __restrict__ inj_out,                  // optional [W, 4]
    int part_row_stride,                          // 260 or 256
    __half* __restrict__ mixed_f16_out            // optional [W, 2048] pre-scaled __half (* HC_SX_INV)
) {
    const int blk32      = static_cast<int>(blockIdx.x); // 0..63 -> 32 channels!
    const int tid        = static_cast<int>(threadIdx.x); // 0..511
    const int warp       = tid >> 5;                      // 0..15
    const int pair       = warp >> 1;                     // 0..7
    const int ch_blk     = pair >> 1;                     // 0..3 -> 8 channels each!
    const int s_pair     = pair & 1;                      // 0 -> streams {0,1}; 1 -> {2,3}
    const int wk         = warp & 1;                      // 0 -> cols 0..127; 1 -> 128..255
    const int lane       = tid & 31;
    const int group_id   = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int blk8       = blk32 * 4 + ch_blk;
    const int c0_32      = blk32 * 32;
    const int ch32       = ch_blk * 8 + group_id;
    const int col_base   = wk * 128 + tid_in_grp * 32;
    const int kb         = col_base >> 5;

    constexpr float HC_UP_BOOST   = 256.0f;
    constexpr float HC_UP_UNBOOST = (1.0f / 256.0f) * HC_SX_SCALE;

    const int64_t r0_idx = static_cast<int64_t>(blk8 * 4 + s_pair * 2) * 8 + group_id;
    const int64_t r1_idx = static_cast<int64_t>(blk8 * 4 + s_pair * 2 + 1) * 8 + group_id;
    const u64x4_t w0  = ldg256_nc(w_up_q + r0_idx * 256 + col_base);
    const u64x4_t w1  = ldg256_nc(w_up_q + r1_idx * 256 + col_base);
    const __half2 sc0 = __float2half2_rn(ue8m0_to_f32(__ldg(w_up_s + r0_idx * 8 + kb)) * HC_UP_BOOST);
    const __half2 sc1 = __float2half2_rn(ue8m0_to_f32(__ldg(w_up_s + r1_idx * 8 + kb)) * HC_UP_BOOST);

    pdl_wait();
    pdl_launch_dependents();

    __shared__ __half2 s_a[16][128]; // 8 KiB
    union Up64Smem {
        float s_kpart[8][16][16];    // 8 KiB
        float s_sval[16][4][32];     // 8 KiB
    };
    __shared__ Up64Smem sm;

    const int total_h2 = W * 128;
    if (part_a_in != nullptr) {
        for (int idx = tid; idx < total_h2; idx += 512) {
            const int t   = idx >> 7;
            const int c2  = idx & 127;
            const int col = c2 * 2;
            const float* bp0 = part_a_in + (static_cast<int64_t>(t) * part_row_stride + col) * 8;
            const float4 p0a = __ldg(reinterpret_cast<const float4*>(bp0));
            const float4 p0b = __ldg(reinterpret_cast<const float4*>(bp0 + 4));
            const float4 p1a = __ldg(reinterpret_cast<const float4*>(bp0 + 8));
            const float4 p1b = __ldg(reinterpret_cast<const float4*>(bp0 + 12));
            const float d0 = ((p0a.x + p0a.y) + (p0a.z + p0a.w) + (p0b.x + p0b.y) + (p0b.z + p0b.w)) * 0.125f;
            const float d1 = ((p1a.x + p1a.y) + (p1a.z + p1a.w) + (p1b.x + p1b.y) + (p1b.z + p1b.w)) * 0.125f;
            const float a0 = __bfloat162float(__float2bfloat16(d0 / (1.0f + expf(-d0))));
            const float a1 = __bfloat162float(__float2bfloat16(d1 / (1.0f + expf(-d1))));
            s_a[t][c2] = __floats2half2_rn(a0 * HC_SX_INV, a1 * HC_SX_INV);
        }
        if (blk32 == 0 && inj_out != nullptr && tid < W * 4) {
            const int t = tid >> 2;
            const int s = tid & 3;
            const float* bp = part_a_in + (static_cast<int64_t>(t) * part_row_stride + 256 + s) * 8;
            const float4 pa = __ldg(reinterpret_cast<const float4*>(bp));
            const float4 pb = __ldg(reinterpret_cast<const float4*>(bp + 4));
            const float dot = ((pa.x + pa.y) + (pa.z + pa.w) + (pb.x + pb.y) + (pb.z + pb.w)) * 0.125f;
            inj_out[static_cast<int64_t>(t) * 4 + s] = 2.0f / (1.0f + expf(-dot));
        }
    } else {
        for (int idx = tid; idx < total_h2; idx += 512) {
            const int t  = idx >> 7;
            const int c2 = idx & 127;
            const __nv_bfloat162 ab = *reinterpret_cast<const __nv_bfloat162*>(
                a_in + static_cast<int64_t>(t) * 256 + c2 * 2
            );
            const float2 af = __bfloat1622float2(ab);
            s_a[t][c2] = __floats2half2_rn(af.x * HC_SX_INV, af.y * HC_SX_INV);
        }
    }
    __syncthreads();

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint64_t w0_q[4] = {w0.a, w0.b, w0.c, w0.d};
    const uint64_t w1_q[4] = {w1.a, w1.b, w1.c, w1.d};
    const __half2* sa0 = (group_id < W) ? &s_a[group_id][col_base >> 1] : nullptr;
    const __half2* sa1 = (W > 8 && (8 + group_id) < W) ? &s_a[8 + group_id][col_base >> 1] : nullptr;

    #pragma unroll
    for (int q8 = 0; q8 < 4; ++q8) {
        const uint64_t v0 = w0_q[q8];
        const uint64_t v1 = w1_q[q8];
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const uint32_t u0 = static_cast<uint32_t>(v0 >> (sub * 32));
            const uint32_t u1 = static_cast<uint32_t>(v1 >> (sub * 32));
            __half2 h0a = __hmul2(e4m3x2_to_f16x2(static_cast<uint16_t>(u0 & 0xFFFFu)), sc0);
            __half2 h0b = __hmul2(e4m3x2_to_f16x2(static_cast<uint16_t>(u0 >> 16)),     sc0);
            __half2 h1a = __hmul2(e4m3x2_to_f16x2(static_cast<uint16_t>(u1 & 0xFFFFu)), sc1);
            __half2 h1b = __hmul2(e4m3x2_to_f16x2(static_cast<uint16_t>(u1 >> 16)),     sc1);
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&h0a);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&h1a);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&h0b);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&h1b);
            const int off2 = q8 * 4 + sub * 2;
            uint32_t b0 = 0u, b1 = 0u;
            if (sa0 != nullptr) {
                b0 = *reinterpret_cast<const uint32_t*>(&sa0[off2]);
                b1 = *reinterpret_cast<const uint32_t*>(&sa0[off2 + 1]);
            }
            hc_mma_m16n8k16_f16(acc0[0], acc0[1], acc0[2], acc0[3], a0, a1, a2, a3, b0, b1);
            if (W > 8) {
                uint32_t b2 = 0u, b3 = 0u;
                if (sa1 != nullptr) {
                    b2 = *reinterpret_cast<const uint32_t*>(&sa1[off2]);
                    b3 = *reinterpret_cast<const uint32_t*>(&sa1[off2 + 1]);
                }
                hc_mma_m16n8k16_f16(acc1[0], acc1[1], acc1[2], acc1[3], a0, a1, a2, a3, b2, b3);
            }
        }
    }

    const int tl0 = tid_in_grp * 2;
    if (wk == 1) {
        sm.s_kpart[pair][group_id][tl0]         = acc0[0];
        sm.s_kpart[pair][group_id][tl0 + 1]     = acc0[1];
        sm.s_kpart[pair][group_id + 8][tl0]     = acc0[2];
        sm.s_kpart[pair][group_id + 8][tl0 + 1] = acc0[3];
        if (W > 8) {
            sm.s_kpart[pair][group_id][8 + tl0]         = acc1[0];
            sm.s_kpart[pair][group_id][8 + tl0 + 1]     = acc1[1];
            sm.s_kpart[pair][group_id + 8][8 + tl0]     = acc1[2];
            sm.s_kpart[pair][group_id + 8][8 + tl0 + 1] = acc1[3];
        }
    }
    __syncthreads();

    float d_lo0 = 0.0f, d_lo1 = 0.0f, d_hi0 = 0.0f, d_hi1 = 0.0f;
    float d2_lo0 = 0.0f, d2_lo1 = 0.0f, d2_hi0 = 0.0f, d2_hi1 = 0.0f;
    if (wk == 0) {
        d_lo0 = (acc0[0] + sm.s_kpart[pair][group_id][tl0])         * HC_UP_UNBOOST;
        d_lo1 = (acc0[1] + sm.s_kpart[pair][group_id][tl0 + 1])     * HC_UP_UNBOOST;
        d_hi0 = (acc0[2] + sm.s_kpart[pair][group_id + 8][tl0])     * HC_UP_UNBOOST;
        d_hi1 = (acc0[3] + sm.s_kpart[pair][group_id + 8][tl0 + 1]) * HC_UP_UNBOOST;
        if (W > 8) {
            d2_lo0 = (acc1[0] + sm.s_kpart[pair][group_id][8 + tl0])         * HC_UP_UNBOOST;
            d2_lo1 = (acc1[1] + sm.s_kpart[pair][group_id][8 + tl0 + 1])     * HC_UP_UNBOOST;
            d2_hi0 = (acc1[2] + sm.s_kpart[pair][group_id + 8][8 + tl0])     * HC_UP_UNBOOST;
            d2_hi1 = (acc1[3] + sm.s_kpart[pair][group_id + 8][8 + tl0 + 1]) * HC_UP_UNBOOST;
        }
    }
    __syncthreads();

    if (wk == 0) {
        const int s0 = s_pair * 2;
        const int s1 = s0 + 1;
        const float wn0 = 1.0f + __bfloat162float(__ldg(w_norm + s0 * 2048 + c0_32 + ch32));
        const float wn1 = 1.0f + __bfloat162float(__ldg(w_norm + s1 * 2048 + c0_32 + ch32));
        auto emit_pair = [&](int t, float dl, float dh) {
            if (t < W) {
                const float ir0 = inv_rms[static_cast<int64_t>(t) * 4 + s0];
                const float ir1 = inv_rms[static_cast<int64_t>(t) * 4 + s1];
                const float r0 = __bfloat162float(R[(static_cast<int64_t>(t) * 4 + s0) * 2048 + c0_32 + ch32]);
                const float r1 = __bfloat162float(R[(static_cast<int64_t>(t) * 4 + s1) * 2048 + c0_32 + ch32]);
                const float n0 = __bfloat162float(__float2bfloat16(r0 * ir0 * wn0));
                const float n1 = __bfloat162float(__float2bfloat16(r1 * ir1 * wn1));
                sm.s_sval[t][s0][ch32] = (1.0f / (1.0f + expf(-dl))) * n0;
                sm.s_sval[t][s1][ch32] = (1.0f / (1.0f + expf(-dh))) * n1;
            }
        };
        emit_pair(tl0,     d_lo0, d_hi0);
        emit_pair(tl0 + 1, d_lo1, d_hi1);
        if (W > 8) {
            emit_pair(8 + tl0,     d2_lo0, d2_hi0);
            emit_pair(8 + tl0 + 1, d2_lo1, d2_hi1);
        }
    }
    __syncthreads();

    if (warp < W) {
        const int t = warp;
        const float mixed = 0.25f * (sm.s_sval[t][0][lane] + sm.s_sval[t][1][lane]
                                   + sm.s_sval[t][2][lane] + sm.s_sval[t][3][lane]);
        const __nv_bfloat16 out_bf = __float2bfloat16(mixed);
        const int col = c0_32 + lane;
        mixed_out[static_cast<int64_t>(t) * 2048 + col] = out_bf;
        if (mixed_f16_out != nullptr) {
            mixed_f16_out[static_cast<int64_t>(t) * 2048 + col] =
                __float2half_rn(__bfloat162float(out_bf) * HC_SX_INV);
        }
        if (dflash_tap_out != nullptr) {
            dflash_tap_out[static_cast<int64_t>(t) * dflash_tap_stride + dflash_tap_col_offset + col] = out_bf;
        }
    }
}

// ============================================================================
// Wave 3 Kernel 6C-256CTA: Stream-Split 256-CTA hc_up_mix_mxfp8_w_quant!
//   - Fixes 64-CTA underutilization (62% of 170 SMs idle!) across all 40 Attn sites!
//   - Grid: (64, 4, 1) = 256 CTAs (1 stream/CTA, 32 channels/CTA, 0 duplicate weight reads!)
//   - Block: (128, 1, 1) (4 warps: 2 pairs of 16 ch x 2 K-halves of 128 cols)
//   - 4th stream CTA (atom.acq_rel == 3) combines all 4 streams from L2-hot sval_scratch,
//     writes mixed_out + optional dflash_tap + MXFP8 (mixed_q_out, mixed_s_out)!
// ============================================================================
extern "C" __global__ void __launch_bounds__(128, 4) hc_up_mix_mxfp8_w_quant_256cta_kernel(
    const __nv_bfloat16* __restrict__ a_in,       // [W, 256]
    const __nv_bfloat16* __restrict__ R,          // [W, 4, 2048]
    const float* __restrict__ inv_rms,            // [W, 4]
    const __nv_bfloat16* __restrict__ w_norm,     // [4, 2048] Gemma (1+w)
    const uint8_t* __restrict__ w_up_q,           // [256, 4, 8, 256] E4M3
    const uint8_t* __restrict__ w_up_s,           // [256, 4, 8, 8]   UE8M0
    float* sval_scratch,                          // [W, 4, 2048] FP32 scratch
    int32_t* tile_done,                           // [64] self-resetting I32 counter
    __nv_bfloat16* __restrict__ mixed_out,        // [W, 2048]
    uint8_t* __restrict__ mixed_q_out,            // [W, 2048] E4M3
    uint8_t* __restrict__ mixed_s_out,            // [W, 64]   UE8M0
    __nv_bfloat16* __restrict__ dflash_tap_out,   // optional [W, dflash_tap_stride]
    int dflash_tap_stride,
    int dflash_tap_col_offset,
    int W,                                        // 1..16
    const float* __restrict__ part_a_in,          // optional [W, part_row_stride, 8] (kills hc_down atomics!)
    float* __restrict__ inj_out,                  // optional [W, 4]
    int part_row_stride                           // 260 or 256
) {
    const int blk32      = static_cast<int>(blockIdx.x); // 0..63 -> 32 channels!
    const int s          = static_cast<int>(blockIdx.y); // 0..3  -> 1 stream/CTA!
    const int tid        = static_cast<int>(threadIdx.x); // 0..127
    const int warp       = tid >> 5;                      // 0..3
    const int pair       = warp >> 1;                     // 0..1 -> 2 pairs of 16 ch!
    const int wk         = warp & 1;                      // 0..1 -> cols 0..127 or 128..255
    const int lane       = tid & 31;
    const int group_id   = lane >> 2;                     // 0..7
    const int tid_in_grp = lane & 3;                      // 0..3
    const int blk8_lo    = blk32 * 4 + pair * 2;
    const int blk8_hi    = blk8_lo + 1;
    const int c0_32      = blk32 * 32;
    const int col_base   = wk * 128 + tid_in_grp * 32;
    const int kb         = col_base >> 5;

    constexpr float HC_UP_BOOST   = 256.0f;
    constexpr float HC_UP_UNBOOST = (1.0f / 256.0f) * HC_SX_SCALE;

    const int64_t r0_idx = static_cast<int64_t>(blk8_lo * 4 + s) * 8 + group_id;
    const int64_t r1_idx = static_cast<int64_t>(blk8_hi * 4 + s) * 8 + group_id;
    const u64x4_t w0  = ldg256_nc(w_up_q + r0_idx * 256 + col_base);
    const u64x4_t w1  = ldg256_nc(w_up_q + r1_idx * 256 + col_base);
    const __half2 sc0 = __float2half2_rn(ue8m0_to_f32(__ldg(w_up_s + r0_idx * 8 + kb)) * HC_UP_BOOST);
    const __half2 sc1 = __float2half2_rn(ue8m0_to_f32(__ldg(w_up_s + r1_idx * 8 + kb)) * HC_UP_BOOST);

    pdl_wait();
    pdl_launch_dependents();

    __shared__ __half2 s_a[16][128]; // 8 KiB
    __shared__ float   s_kpart[2][16][16]; // 2 KiB
    __shared__ int     s_is_last;

    const int total_h2 = W * 128;
    if (part_a_in != nullptr) {
        for (int idx = tid; idx < total_h2; idx += 128) {
            const int t   = idx >> 7;
            const int c2  = idx & 127;
            const int col = c2 * 2;
            const float* bp0 = part_a_in + (static_cast<int64_t>(t) * part_row_stride + col) * 8;
            const float4 p0a = __ldg(reinterpret_cast<const float4*>(bp0));
            const float4 p0b = __ldg(reinterpret_cast<const float4*>(bp0 + 4));
            const float4 p1a = __ldg(reinterpret_cast<const float4*>(bp0 + 8));
            const float4 p1b = __ldg(reinterpret_cast<const float4*>(bp0 + 12));
            const float d0 = ((p0a.x + p0a.y) + (p0a.z + p0a.w) + (p0b.x + p0b.y) + (p0b.z + p0b.w)) * 0.125f;
            const float d1 = ((p1a.x + p1a.y) + (p1a.z + p1a.w) + (p1b.x + p1b.y) + (p1b.z + p1b.w)) * 0.125f;
            const float a0 = __bfloat162float(__float2bfloat16(d0 / (1.0f + expf(-d0))));
            const float a1 = __bfloat162float(__float2bfloat16(d1 / (1.0f + expf(-d1))));
            s_a[t][c2] = __floats2half2_rn(a0 * HC_SX_INV, a1 * HC_SX_INV);
        }
        if (blk32 == 0 && s == 0 && inj_out != nullptr && part_row_stride >= 260 && tid < W * 4) {
            const int t  = tid >> 2;
            const int st = tid & 3;
            const float* bp = part_a_in + (static_cast<int64_t>(t) * part_row_stride + 256 + st) * 8;
            const float4 pa = __ldg(reinterpret_cast<const float4*>(bp));
            const float4 pb = __ldg(reinterpret_cast<const float4*>(bp + 4));
            const float dot = ((pa.x + pa.y) + (pa.z + pa.w) + (pb.x + pb.y) + (pb.z + pb.w)) * 0.125f;
            inj_out[static_cast<int64_t>(t) * 4 + st] = 2.0f / (1.0f + expf(-dot));
        }
    } else {
        for (int idx = tid; idx < total_h2; idx += 128) {
            const int t  = idx >> 7;
            const int c2 = idx & 127;
            const __nv_bfloat162 ab = *reinterpret_cast<const __nv_bfloat162*>(
                a_in + static_cast<int64_t>(t) * 256 + c2 * 2
            );
            const float2 af = __bfloat1622float2(ab);
            s_a[t][c2] = __floats2half2_rn(af.x * HC_SX_INV, af.y * HC_SX_INV);
        }
    }
    __syncthreads();

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint64_t w0_q[4] = {w0.a, w0.b, w0.c, w0.d};
    const uint64_t w1_q[4] = {w1.a, w1.b, w1.c, w1.d};
    const __half2* sa0 = (group_id < W) ? &s_a[group_id][col_base >> 1] : nullptr;
    const __half2* sa1 = (W > 8 && (8 + group_id) < W) ? &s_a[8 + group_id][col_base >> 1] : nullptr;

    #pragma unroll
    for (int q8 = 0; q8 < 4; ++q8) {
        const uint64_t v0 = w0_q[q8];
        const uint64_t v1 = w1_q[q8];
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const uint32_t u0 = static_cast<uint32_t>(v0 >> (sub * 32));
            const uint32_t u1 = static_cast<uint32_t>(v1 >> (sub * 32));
            __half2 h0a = __hmul2(e4m3x2_to_f16x2(static_cast<uint16_t>(u0 & 0xFFFFu)), sc0);
            __half2 h0b = __hmul2(e4m3x2_to_f16x2(static_cast<uint16_t>(u0 >> 16)),     sc0);
            __half2 h1a = __hmul2(e4m3x2_to_f16x2(static_cast<uint16_t>(u1 & 0xFFFFu)), sc1);
            __half2 h1b = __hmul2(e4m3x2_to_f16x2(static_cast<uint16_t>(u1 >> 16)),     sc1);
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&h0a);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&h1a);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&h0b);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&h1b);
            const int off2 = q8 * 4 + sub * 2;
            uint32_t b0 = 0u, b1 = 0u;
            if (sa0 != nullptr) {
                b0 = *reinterpret_cast<const uint32_t*>(&sa0[off2]);
                b1 = *reinterpret_cast<const uint32_t*>(&sa0[off2 + 1]);
            }
            hc_mma_m16n8k16_f16(acc0[0], acc0[1], acc0[2], acc0[3], a0, a1, a2, a3, b0, b1);
            if (W > 8) {
                uint32_t b2 = 0u, b3 = 0u;
                if (sa1 != nullptr) {
                    b2 = *reinterpret_cast<const uint32_t*>(&sa1[off2]);
                    b3 = *reinterpret_cast<const uint32_t*>(&sa1[off2 + 1]);
                }
                hc_mma_m16n8k16_f16(acc1[0], acc1[1], acc1[2], acc1[3], a0, a1, a2, a3, b2, b3);
            }
        }
    }

    const int tl0 = tid_in_grp * 2;
    if (wk == 1) {
        s_kpart[pair][group_id][tl0]         = acc0[0];
        s_kpart[pair][group_id][tl0 + 1]     = acc0[1];
        s_kpart[pair][group_id + 8][tl0]     = acc0[2];
        s_kpart[pair][group_id + 8][tl0 + 1] = acc0[3];
        if (W > 8) {
            s_kpart[pair][group_id][8 + tl0]         = acc1[0];
            s_kpart[pair][group_id][8 + tl0 + 1]     = acc1[1];
            s_kpart[pair][group_id + 8][8 + tl0]     = acc1[2];
            s_kpart[pair][group_id + 8][8 + tl0 + 1] = acc1[3];
        }
    }
    __syncthreads();

    if (wk == 0) {
        const int ch_lo = pair * 16 + group_id;
        const int ch_hi = ch_lo + 8;
        const int col_lo = c0_32 + ch_lo;
        const int col_hi = c0_32 + ch_hi;
        const float wn_lo = 1.0f + __bfloat162float(__ldg(w_norm + s * 2048 + col_lo));
        const float wn_hi = 1.0f + __bfloat162float(__ldg(w_norm + s * 2048 + col_hi));
        auto emit_ch = [&](int t, float dl, float dh) {
            if (t < W) {
                const float ir = inv_rms[static_cast<int64_t>(t) * 4 + s];
                const int64_t r_base = (static_cast<int64_t>(t) * 4 + s) * 2048;
                const float r_lo = __bfloat162float(R[r_base + col_lo]);
                const float r_hi = __bfloat162float(R[r_base + col_hi]);
                const float n_lo = __bfloat162float(__float2bfloat16(r_lo * ir * wn_lo));
                const float n_hi = __bfloat162float(__float2bfloat16(r_hi * ir * wn_hi));
                sval_scratch[r_base + col_lo] = (1.0f / (1.0f + expf(-dl))) * n_lo;
                sval_scratch[r_base + col_hi] = (1.0f / (1.0f + expf(-dh))) * n_hi;
            }
        };
        const float d_lo0 = (acc0[0] + s_kpart[pair][group_id][tl0])         * HC_UP_UNBOOST;
        const float d_lo1 = (acc0[1] + s_kpart[pair][group_id][tl0 + 1])     * HC_UP_UNBOOST;
        const float d_hi0 = (acc0[2] + s_kpart[pair][group_id + 8][tl0])     * HC_UP_UNBOOST;
        const float d_hi1 = (acc0[3] + s_kpart[pair][group_id + 8][tl0 + 1]) * HC_UP_UNBOOST;
        emit_ch(tl0,     d_lo0, d_hi0);
        emit_ch(tl0 + 1, d_lo1, d_hi1);
        if (W > 8) {
            const float d2_lo0 = (acc1[0] + s_kpart[pair][group_id][8 + tl0])         * HC_UP_UNBOOST;
            const float d2_lo1 = (acc1[1] + s_kpart[pair][group_id][8 + tl0 + 1])     * HC_UP_UNBOOST;
            const float d2_hi0 = (acc1[2] + s_kpart[pair][group_id + 8][8 + tl0])     * HC_UP_UNBOOST;
            const float d2_hi1 = (acc1[3] + s_kpart[pair][group_id + 8][8 + tl0 + 1]) * HC_UP_UNBOOST;
            emit_ch(8 + tl0,     d2_lo0, d2_hi0);
            emit_ch(8 + tl0 + 1, d2_lo1, d2_hi1);
        }
        __threadfence();
    }
    __syncthreads();

    if (tid == 0) {
        int prev;
        asm volatile(
            "atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n"
            : "=r"(prev)
            : "l"(&tile_done[blk32])
            : "memory"
        );
        s_is_last = (prev == 3) ? 1 : 0;
    }
    __syncthreads();

    if (s_is_last) {
        auto ld_cg_f32 = [](const float* p) -> float {
            float v;
            asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(p));
            return v;
        };
        const int col = c0_32 + lane;
        for (int t = warp; t < W; t += 4) {
            const int64_t b0 = (static_cast<int64_t>(t) * 4) * 2048 + col;
            const float mixed = 0.25f * (ld_cg_f32(sval_scratch + b0)
                                       + ld_cg_f32(sval_scratch + b0 + 2048)
                                       + ld_cg_f32(sval_scratch + b0 + 4096)
                                       + ld_cg_f32(sval_scratch + b0 + 6144));
            const __nv_bfloat16 out_bf = __float2bfloat16(mixed);
            mixed_out[static_cast<int64_t>(t) * 2048 + col] = out_bf;
            if (dflash_tap_out != nullptr) {
                dflash_tap_out[static_cast<int64_t>(t) * dflash_tap_stride + dflash_tap_col_offset + col] = out_bf;
            }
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
                int exp_unbiased = static_cast<int>((bits >> 23) & 0xFFu) - 127;
                if ((bits & 0x7FFFFFu) != 0u) exp_unbiased += 1;
                int biased = exp_unbiased + 127;
                if (biased < 1) biased = 1;
                if (biased > 254) biased = 254;
                ue8m0 = static_cast<uint8_t>(biased);
                inv_scale = __uint_as_float(static_cast<uint32_t>(254 - biased) << 23);
            }
            const __nv_fp8_e4m3 q = __nv_fp8_e4m3(v * inv_scale);
            mixed_q_out[static_cast<int64_t>(t) * 2048 + col] = *reinterpret_cast<const uint8_t*>(&q);
            if (lane == 0) {
                mixed_s_out[static_cast<int64_t>(t) * 64 + blk32] = ue8m0;
            }
        }
        __syncthreads();
        if (tid == 0) {
            asm volatile(
                "st.release.gpu.global.s32 [%0], 0;\n"
                :
                : "l"(&tile_done[blk32])
                : "memory"
            );
        }
    }
}
