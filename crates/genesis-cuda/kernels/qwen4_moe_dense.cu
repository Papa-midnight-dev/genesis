// ============================================================================
// Qwen4-GENESIS — ModelOpt NVFP4 MoE (w/ Virtual Expert #256) + Fast LDG.256
//                 MXFP8 / BF16 Dense & LM-Head Kernels (sm_120a, RTX 5090)
// ============================================================================
// Clean-sheet Blackwell sm_120a bandwidth engine:
//   1. qwen4_gemv_mxfp8_kernel:
//        Persistent 1D LDG.256 MXFP8 GEMV/GEMM (dense projections + lm_head)
//        Bank-conflict-free padded SMEM s_x, exact FP32 accumulation, BF16 or F32 out.
//   2. qwen4_gemv_bf16_kernel:
//        Persistent 1D LDG.256 BF16 GEMV/GEMM (Layout A dense, PLE proj, router, lm_head).
//   3. qwen4_router_topk8_select_kernel:
//        Exact FP32 softmax over experts 0..255 -> deterministic top-8 -> norm_topk_prob,
//        plus independent sigmoid(logits[256]) for shared_expert_gate.
//   4. qwen4_moe_w13_swiglu_kernel:
//        Persistent Grid<=680 Union MoE Stage 1:
//          - Slots 0..7: 8-row pair-interleaved ModelOpt NVFP4 [g0..g7, u0..u7]
//            preserving bit-identical E2M1 nibbles + E4M3 scales + INDEPENDENT
//            s2_gate[e] & s2_up[e] applied BEFORE SiLU(g) * u!
//          - Slot 8: Virtual Expert #256 (shared_expert) in MXFP8 (Layout B) or BF16 (Layout A)!
//   5. qwen4_moe_w2_kernel:
//        Persistent Grid<=680 Union MoE Stage 2:
//          - Slots 0..7: ModelOpt NVFP4 down_proj with s2_down[e] * topk_w[t, slot]
//          - Slot 8: Virtual Expert #256 shared_expert.down_proj with shared_gate[t]
//          - Writes deterministic y_moe_9[T, 9, 2048] (ZERO float atomics!).
//   6. qwen4_lm_head_top8_stage1/stage2 + qwen4_lm_head_strict_rescore_kernel:
//        On-device greedy argmax + Layout B-Strict top-8 BF16 exact rescore.
//   7. qwen4_deinterleave_slice_kernel:
//        Utility for slicing fused projections when T > 1 (never called for T == 1!).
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

constexpr float MOE_SX_INV   = 0.0078125f; // 1 / 128 -> guarantees E4M3/E2M1 * x NEVER overflows FP16!
constexpr float MOE_SX_SCALE = 128.0f;

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float dot16_e4m3_h2(uint64_t lo, uint64_t hi, const __half2* __restrict__ sx8) {
    __half2 a0 = __hmul2(e4m3x2_to_f16x2(static_cast<uint16_t>(lo)),       sx8[0]);
    __half2 a1 = __hmul2(e4m3x2_to_f16x2(static_cast<uint16_t>(lo >> 16)), sx8[1]);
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

// Dot product of 16 NVFP4 nibbles (packed in 8 bytes = uint64_t) with 8 half2 activations!
__device__ __forceinline__ float dot16_e2m1_h2(uint64_t q8, const __half2* __restrict__ sx8) {
    __half2 w0, w1, w2, w3;
    e2m1x4_to_f16x2x2(static_cast<uint16_t>(q8),       w0, w1);
    e2m1x4_to_f16x2x2(static_cast<uint16_t>(q8 >> 16), w2, w3);
    __half2 a0 = __hmul2(w0, sx8[0]);
    __half2 a1 = __hmul2(w1, sx8[1]);
    a0 = __hfma2(w2, sx8[2], a0);
    a1 = __hfma2(w3, sx8[3], a1);
    e2m1x4_to_f16x2x2(static_cast<uint16_t>(q8 >> 32), w0, w1);
    e2m1x4_to_f16x2x2(static_cast<uint16_t>(q8 >> 48), w2, w3);
    a0 = __hfma2(w0, sx8[4], a0);
    a1 = __hfma2(w1, sx8[5], a1);
    a0 = __hfma2(w2, sx8[6], a0);
    a1 = __hfma2(w3, sx8[7], a1);
    a0 = __hadd2(a0, a1);
    return __low2float(a0) + __high2float(a0);
}

__device__ __forceinline__ float subwarp16_reduce_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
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

// Warp argmax with deterministic lowest-ID tie break
__device__ __forceinline__ void warp_argmax_tie_lo(float& v, int& idx) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        int   oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
        if (ov > v || (ov == v && oi < idx)) {
            v = ov;
            idx = oi;
        }
    }
}

} // namespace

// ============================================================================
// Kernel 1: qwen4_gemv_mxfp8_kernel (LDG.256 + 2x prefetch + __hfma2!)
// ============================================================================
// Persistent 1D LDG.256 MXFP8 GEMV/GEMM for K <= 4096 (K multiple of 32):
//   - Fast path N==2048, K==4096 (gdn.out_proj + qsa.o_proj, 40x/step):
//       Grid: (512, T, 1), Block: (128, 1, 1) -> 4 rows/CTA, 32 lanes/row (12.05 warps/SM!)
//   - General path (in_proj_qkvz, qkv_idx_proj, lm_head):
//       Grid: (min(1020, (N+15)/16) + extra_ctas, T, 1), Block: (128, 1, 1) -> 16 rows/CTA
//       When extra_bf16_n > 0 (GDN in_proj_ab [64, 2048]), dedicated parallel CTAs
//       blockIdx.x >= n_ctas execute the BF16 rows in 100% parallel with ZERO tail wave!
// ============================================================================
extern "C" __global__ void __launch_bounds__(128) qwen4_gemv_mxfp8_kernel(
    const __nv_bfloat16* x_in,                // [T, K] BF16
    const uint8_t* __restrict__ w_q,          // [N, K] E4M3
    const uint8_t* __restrict__ w_s,          // [N, K/32] UE8M0
    void* out,                                // [T, N] BF16 (out_f32==0) or F32 (out_f32==1)
    int N,
    int K,
    int out_f32,
    // Optional parallel-CTA extra BF16 rows (e.g. GDN in_proj_ab [64, 2048], eliminates 30 launches!)
    const __nv_bfloat16* __restrict__ extra_bf16_w, // [extra_n, K] BF16 or nullptr
    __nv_bfloat16* extra_bf16_out,            // [T, extra_n] BF16 or nullptr
    int extra_bf16_n,
    // Optional ZERO-FENCE atomic HC inject+sq+R_h16 epilogue for N==2048, K==4096 (eliminates 40 launches!)
    __nv_bfloat16* hc_r_wide,                 // [4, 2048] in-place or nullptr
    __half* hc_r_h16,                         // optional [4, 2048] pre-scaled FP16 (R * MOE_SX_INV)
    const float* hc_inj,                      // [4] or nullptr
    float* hc_sq_buf,                         // [4] zeroed by next hc_up_mix CTA 0!
    int use_pdl
) {
    (void)use_pdl;

    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int k_blocks = K >> 5;  // K / 32 (<= 128)
    const int k_pairs  = K >> 1;  // K / 2  (<= 2048)

    // Padded half2 SMEM: stride 17 per 16-half2 block -> ZERO bank conflicts, 8,704 B max!
    __shared__ __half2 s_x[128 * 17];

    // ---- Fast path: N == 2048 && K == 4096 (gdn.out_proj + qsa.o_proj: 512 CTAs = 12.05 warps/SM!) ----
    if (N == 2048 && K == 4096 && extra_bf16_n == 0) {
        const int warp = tid >> 5; // 0..3 -> 4 rows/CTA
        const int lane = tid & 31; // 0..31 -> 4 MXFP8 blocks (128 cols) per lane!
        const int row = static_cast<int>(blockIdx.x) * 4 + warp;
        const uint8_t* wq_row = w_q + static_cast<int64_t>(row) * 4096;
        const uint8_t* ws_row = w_s + static_cast<int64_t>(row) * 128;

        // Pre-issue 1st LDG.256 BEFORE pdl_wait() (2.10 MB prefetched during gdn_rmsnorm/qsa_reduce!)
        u64x4_t w_cur = ldg256_nc(wq_row + lane * 32);
        float   s_cur = ue8m0_to_f32(__ldg(ws_row + lane));

        pdl_wait();
        pdl_launch_dependents();

        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x_in + static_cast<int64_t>(t) * 4096);
        #pragma unroll
        for (int i = tid; i < 2048; i += 128) {
            float2 f = __bfloat1622float2(x2[i]);
            s_x[(i >> 4) * 17 + (i & 15)] = __floats2half2_rn(f.x * MOE_SX_INV, f.y * MOE_SX_INV);
        }
        __syncthreads();

        float acc = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int blk = lane + p * 32;
            u64x4_t w_nxt;
            float s_nxt = 0.0f;
            if (p + 1 < 4) {
                const int nblk = lane + (p + 1) * 32;
                w_nxt = ldg256_nc(wq_row + nblk * 32);
                s_nxt = ue8m0_to_f32(__ldg(ws_row + nblk));
            }
            acc = fmaf(dot32_e4m3_h2(w_cur, s_x + blk * 17), s_cur, acc);
            w_cur = w_nxt;
            s_cur = s_nxt;
        }
        acc = warp_reduce_sum(acc) * MOE_SX_SCALE;
        if (lane == 0) {
            const int64_t idx = static_cast<int64_t>(t) * 2048 + row;
            if (out_f32) {
                reinterpret_cast<float*>(out)[idx] = acc;
            } else {
                reinterpret_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16(acc);
            }
        }
        // Optional ZERO-FENCE coalesced HC inject + R_h16 + sq epilogue (tid < 16 = 4 streams x 4 cols!)
        if (hc_r_wide != nullptr && hc_inj != nullptr && hc_sq_buf != nullptr && t == 0) {
            __shared__ float s_y4[4];
            __shared__ float s_row_sq[4][4];
            if (lane == 0) {
                s_y4[warp] = __bfloat162float(__float2bfloat16(acc));
            }
            __syncthreads();
            if (tid < 16) {
                const int s = tid >> 2;
                const int dw = tid & 3;
                const int col = static_cast<int>(blockIdx.x) * 4 + dw;
                const float ro = __bfloat162float(hc_r_wide[s * 2048 + col]);
                const __nv_bfloat16 b_new = __float2bfloat16(fmaf(hc_inj[s], s_y4[dw], ro));
                hc_r_wide[s * 2048 + col] = b_new;
                const float fn = __bfloat162float(b_new);
                if (hc_r_h16 != nullptr) {
                    hc_r_h16[s * 2048 + col] = __float2half_rn(fn * MOE_SX_INV);
                }
                s_row_sq[s][dw] = fn * fn;
            }
            __syncthreads();
            if (tid < 4) {
                float sum4 = s_row_sq[tid][0] + s_row_sq[tid][1] + s_row_sq[tid][2] + s_row_sq[tid][3];
                atomicAdd(&hc_sq_buf[tid], sum4);
            }
        }
        return;
    }

    const int sub_id = tid >> 3;  // 0..15 -> 16 rows/CTA
    const int slane  = tid & 7;   // 0..7  -> 8 lanes/row (256B coalesced per subwarp!)
    const int extra_ctas = (extra_bf16_n > 0) ? ((extra_bf16_n + 15) >> 4) : 0;
    const int main_grid_x = static_cast<int>(gridDim.x) - extra_ctas;
    const int bid = static_cast<int>(blockIdx.x);

    // Dedicated parallel CTAs for extra_bf16_w (e.g. GDN in_proj_ab [64, 2048])!
    if (extra_ctas > 0 && bid >= main_grid_x) {
        const int erow = (bid - main_grid_x) * 16 + sub_id;
        pdl_wait();
        pdl_launch_dependents();
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x_in + static_cast<int64_t>(t) * K);
        for (int i = tid; i < k_pairs; i += 128) {
            float2 f = __bfloat1622float2(x2[i]);
            s_x[(i >> 4) * 17 + (i & 15)] = __floats2half2_rn(f.x * MOE_SX_INV, f.y * MOE_SX_INV);
        }
        __syncthreads();
        if (erow < extra_bf16_n && extra_bf16_w != nullptr && extra_bf16_out != nullptr) {
            const __nv_bfloat16* w_row = extra_bf16_w + static_cast<int64_t>(erow) * K;
            float acc = 0.0f;
            for (int blk = slane; blk < k_blocks; blk += 8) {
                const __half2* sx = s_x + blk * 17;
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    u64x4_t wv = ldg256_nc(w_row + blk * 32 + p * 16);
                    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float2 wf = __bfloat1622float2(w2[i]);
                        float2 xf = __half22float2(sx[p * 8 + i]);
                        acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
                    }
                }
            }
            acc = subwarp8_reduce_sum(acc) * MOE_SX_SCALE;
            if (slane == 0) {
                extra_bf16_out[static_cast<int64_t>(t) * extra_bf16_n + erow] = __float2bfloat16(acc);
            }
        }
        __syncthreads();
        return;
    }

    const int row_start = bid * 16 + sub_id;
    const int row_step = main_grid_x * 16;

    // Pre-issue immutable weight LDG.256 for row_start BEFORE pdl_wait() (true Blackwell PDL overlap!)
    u64x4_t w_pre;
    float s_pre = 0.0f;
    if (row_start < N && slane < k_blocks) {
        w_pre = ldg256_nc(w_q + static_cast<int64_t>(row_start) * K + slane * 32);
        s_pre = ue8m0_to_f32(__ldg(w_s + static_cast<int64_t>(row_start) * k_blocks + slane));
    }

    pdl_wait();
    pdl_launch_dependents();

    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x_in + static_cast<int64_t>(t) * K);
    for (int i = tid; i < k_pairs; i += 128) {
        float2 f = __bfloat1622float2(x2[i]);
        s_x[(i >> 4) * 17 + (i & 15)] = __floats2half2_rn(f.x * MOE_SX_INV, f.y * MOE_SX_INV);
    }
    __syncthreads();

    for (int row = row_start; row < N; row += row_step) {
        const uint8_t* wq_row = w_q + static_cast<int64_t>(row) * K;
        const uint8_t* ws_row = w_s + static_cast<int64_t>(row) * k_blocks;

        float acc = 0.0f;
        int blk = slane;
        if (blk < k_blocks) {
            u64x4_t w_cur = (row == row_start) ? w_pre : ldg256_nc(wq_row + blk * 32);
            float s_cur   = (row == row_start) ? s_pre : ue8m0_to_f32(__ldg(ws_row + blk));
            for (; blk + 8 < k_blocks; blk += 8) {
                u64x4_t w_nxt = ldg256_nc(wq_row + (blk + 8) * 32);
                float s_nxt = ue8m0_to_f32(__ldg(ws_row + blk + 8));
                acc = fmaf(dot32_e4m3_h2(w_cur, s_x + blk * 17), s_cur, acc);
                w_cur = w_nxt;
                s_cur = s_nxt;
            }
            acc = fmaf(dot32_e4m3_h2(w_cur, s_x + blk * 17), s_cur, acc);
        }
        acc = subwarp8_reduce_sum(acc) * MOE_SX_SCALE;
        if (slane == 0) {
            const int64_t idx = static_cast<int64_t>(t) * N + row;
            if (out_f32) {
                reinterpret_cast<float*>(out)[idx] = acc;
            } else {
                reinterpret_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16(acc);
            }
        }
    }

    __syncthreads();
}

// ============================================================================
// Kernel 2: qwen4_gemv_bf16_kernel (1-row/CTA zero-loop fast path for N<=512,K=2048;
//                                   4-warp/CTA persistent LDG.256 for large N)
// ============================================================================
// Grid:  N<=512 && K==2048 -> (N, T, 1); else -> (min(510, (N + 3) / 4), T, 1)
// Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(128) qwen4_gemv_bf16_kernel(
    const __nv_bfloat16* x,                   // [T, K]
    const __nv_bfloat16* __restrict__ w,      // [N, K]
    void* out,                                // [T, N] BF16 or F32
    int N,
    int K,
    int out_f32,
    int use_pdl
) {
    (void)use_pdl;
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (N <= 512 && K == 2048) {
        // 1 row per CTA, 128 threads x 16 cols = 2048 cols in 1 single LDG.256 (ZERO SMEM for x!)
        const int row = static_cast<int>(blockIdx.x);
        // Issue immutable weight LDG.256 BEFORE pdl_wait() for true Blackwell PDL overlap!
        u64x4_t wv = ldg256_nc(w + static_cast<int64_t>(row) * 2048 + tid * 16);
        pdl_wait();
        pdl_launch_dependents();
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t) * 2048 + tid * 16);
        uint4 x0 = x_u4[0];
        uint4 x1 = x_u4[1];
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* x2a = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const __nv_bfloat162* x2b = reinterpret_cast<const __nv_bfloat162*>(&x1);
        float acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 wf = __bfloat1622float2(w2[i]);
            float2 xf = __bfloat1622float2(x2a[i]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 wf = __bfloat1622float2(w2[4 + i]);
            float2 xf = __bfloat1622float2(x2b[i]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
        acc = warp_reduce_sum(acc);
        __shared__ float s_wr[4];
        if (lane == 0) s_wr[warp] = acc;
        __syncthreads();
        if (tid == 0) {
            float tot = s_wr[0] + s_wr[1] + s_wr[2] + s_wr[3];
            const int64_t idx = static_cast<int64_t>(t) * N + row;
            if (out_f32) {
                reinterpret_cast<float*>(out)[idx] = tot;
            } else {
                reinterpret_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16(tot);
            }
        }
        __syncthreads();
        return;
    }

    pdl_wait();
    pdl_launch_dependents();

    const int k_chunks16 = K >> 4; // K / 16 (<= 256)
    const int k_pairs = K >> 1;    // K / 2  (<= 2048)

    __shared__ __nv_bfloat162 s_x[256 * 9];

    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x + static_cast<int64_t>(t) * K);
    for (int i = tid; i < k_pairs; i += 128) {
        int ch = i >> 3;
        int off = i & 7;
        s_x[ch * 9 + off] = x2[i];
    }
    __syncthreads();

    const int row_start = static_cast<int>(blockIdx.x) * 4 + warp;
    const int row_step = static_cast<int>(gridDim.x) * 4;

    for (int row = row_start; row < N; row += row_step) {
        const __nv_bfloat16* w_row = w + static_cast<int64_t>(row) * K;
        float acc = 0.0f;
        for (int ch = lane; ch < k_chunks16; ch += 32) {
            u64x4_t wv = ldg256_nc(w_row + ch * 16);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const __nv_bfloat162* sx = s_x + ch * 9;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float2 wf = __bfloat1622float2(w2[i]);
                float2 xf = __bfloat1622float2(sx[i]);
                acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
            }
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            const int64_t idx = static_cast<int64_t>(t) * N + row;
            if (out_f32) {
                reinterpret_cast<float*>(out)[idx] = acc;
            } else {
                reinterpret_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16(acc);
            }
        }
    }

    __syncthreads();
}

// ============================================================================
// Kernel 3: qwen4_router_topk8_select_kernel (Warp-Local-Top8, 4-barrier fast!)
// ============================================================================
// Exact FP32 softmax over logits[t, 0..255] -> 8 warps extract local top-8 in
// registers (0 barriers!) -> 1 sync -> warp 0 merges 64 candidates in registers
// -> norm_topk_prob=true (BF16) + independent sigmoid(logits[t, 256])!
// Grid:  (1, T, 1)
// Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) qwen4_router_topk8_select_kernel(
    const float* router_logits,               // [T, 257] F32
    int* topk_ids,                            // [T, 8]
    float* topk_weights,                      // [T, 8]
    float* shared_gate_out,                   // [T]
    int use_pdl
) {
    (void)use_pdl;
    pdl_wait();
    pdl_launch_dependents();

    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* logits = router_logits + static_cast<int64_t>(t) * 257;

    __shared__ float s_wv[8];
    __shared__ float s_gmax;
    __shared__ float s_inv_sum;
    __shared__ float s_cand_v[64];
    __shared__ int   s_cand_i[64];

    float x = logits[tid];

    // Step 1: Softmax max + sum across 256 experts
    float mx = x;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    }
    if (lane == 0) s_wv[warp] = mx;
    __syncthreads();
    if (tid == 0) {
        float gm = s_wv[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) gm = fmaxf(gm, s_wv[i]);
        s_gmax = gm;
    }
    __syncthreads();

    float ex = expf(x - s_gmax);
    float sm = warp_reduce_sum(ex);
    if (lane == 0) s_wv[warp] = sm;
    __syncthreads();
    if (tid == 0) {
        float gsum = s_wv[0] + s_wv[1] + s_wv[2] + s_wv[3] + s_wv[4] + s_wv[5] + s_wv[6] + s_wv[7];
        s_inv_sum = 1.0f / gsum;
        float sg_logit = logits[256];
        shared_gate_out[t] = 1.0f / (1.0f + expf(-sg_logit));
    }
    __syncthreads();

    // Step 2: Each warp extracts its own local top-8 in registers (0 barriers!)
    float prob = ex * s_inv_sum;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float wv = prob;
        int wi = tid;
        warp_argmax_tie_lo(wv, wi);
        if (lane == 0) {
            s_cand_v[warp * 8 + k] = wv;
            s_cand_i[warp * 8 + k] = wi;
        }
        if (tid == wi) prob = -2.0f;
    }
    __syncthreads();

    // Step 3: Warp 0 merges 64 candidates (2 per lane) in registers -> exact global top-8!
    if (warp == 0) {
        float v0 = s_cand_v[lane];
        int   i0 = s_cand_i[lane];
        float v1 = s_cand_v[lane + 32];
        int   i1 = s_cand_i[lane + 32];
        float best_v[8];
        int   best_i[8];
        float sum_top8 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float mv = v0;
            int mi = i0;
            if (v1 > mv || (v1 == mv && i1 < mi)) {
                mv = v1;
                mi = i1;
            }
            warp_argmax_tie_lo(mv, mi);
            best_v[k] = mv;
            best_i[k] = mi;
            sum_top8 += mv;
            if (i0 == mi) v0 = -2.0f;
            if (i1 == mi) v1 = -2.0f;
        }
        if (lane < 8) {
            float inv_top8 = (sum_top8 > 0.0f) ? (1.0f / sum_top8) : 0.125f;
            topk_ids[static_cast<int64_t>(t) * 8 + lane] = best_i[lane];
            topk_weights[static_cast<int64_t>(t) * 8 + lane] = __bfloat162float(__float2bfloat16(best_v[lane] * inv_top8));
        }
    }

    __syncthreads();
}

// ============================================================================
// Kernel 4: qwen4_moe_w13_swiglu_kernel (576 CTAs = 1 SINGLE WAVE, 2x LDG.256!)
// ============================================================================
// Persistent Union MoE Stage 1 (8 routed NVFP4 experts + Virtual Expert #256):
//   - Routed experts: 8-row pair-interleaved ModelOpt NVFP4 [E, 64_grp, 16_rows, 2048]
//     keeping ModelOpt E2M1 nibbles & E4M3 scales BIT-IDENTICAL and applying
//     independent s2_gate[e] & s2_up[e] BEFORE SiLU(g) * u!
//   - Virtual Expert #256 (slot 8): shared_expert.{gate_proj, up_proj} in MXFP8 or BF16!
// Grid:  (min(680, T * 576), 1, 1)  -- 576 CTAs for T=1 = 1 SINGLE WAVE on 170 SMs!
// Block: (256, 1, 1)                -- 8 warps = 8 (gate, up) pairs per CTA!
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) qwen4_moe_w13_swiglu_kernel(
    const __nv_bfloat16* x,                       // [T, 2048]
    int* topk_ids,                                // [T, 8] (written by CTA 0 when router_logits_opt != nullptr)
    // ModelOpt NVFP4 routed experts (8-row pair-interleaved)
    const uint8_t* __restrict__ w13_q_pair,       // [256, 64, 16, 1024] E2M1 packed
    const uint8_t* __restrict__ w13_s_pair,       // [256, 64, 16, 128]  E4M3 per-16
    const float* __restrict__ s2_gate,            // [256]
    const float* __restrict__ s2_up,              // [256]
    // Virtual Expert #256 (shared_expert, 8-row pair-interleaved)
    const void* __restrict__ shared_w13_data,     // MXFP8: [64, 16, 2048] u8; BF16: [64, 16, 2048] bf16
    const uint8_t* __restrict__ shared_w13_scale, // MXFP8: [64, 16, 64] UE8M0; BF16: nullptr
    int shared_is_mxfp8,
    __nv_bfloat16* h_mid,                         // [T, 9, 512]
    // Optional ZERO-LAUNCH Warp-0 Top-8 prologue (runs in parallel with Warps 1..7 loading s_x!)
    const float* router_logits_opt,               // [1, 257] F32 or nullptr
    float* topk_weights_out_opt,                  // [1, 8] F32 or nullptr
    float* shared_gate_out_opt,                   // [1] F32 or nullptr
    int T,
    int use_pdl
) {
    (void)use_pdl;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..7 -> pair index inside 8-row group
    const int lane = tid & 31;   // 0..31 -> 64 cols (4 NVFP4 blocks of 16, or 2 MXFP8 blocks of 32)
    const bool warp0_router = (router_logits_opt != nullptr && T == 1);

    pdl_wait();
    pdl_launch_dependents();

    // Padded half2 SMEM for x[t, 2048]: 64 blocks of 16 half2 -> stride 17 -> 4,352 B!
    __shared__ __half2 s_x[64 * 17];
    __shared__ int s_topk_ids[8];

    const int total_work = T * 576; // 9 slots * 64 groups
    int loaded_t = -1;

    for (int wid = static_cast<int>(blockIdx.x); wid < total_work; wid += static_cast<int>(gridDim.x)) {
        const int t = wid / 576;
        const int rem = wid - t * 576;
        // Schedule heavy MXFP8 Virtual Expert #256 FIRST (rem < 64) to kill 4th-wave tail straggler!
        const int slot = (rem < 64) ? 8 : ((rem >> 6) - 1); // 8 first, then 0..7
        const int grp = rem & 63;  // 0..63

        if (t != loaded_t) {
            if (loaded_t >= 0) __syncthreads();
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x + static_cast<int64_t>(t) * 2048);
            if (warp0_router && slot < 8) {
                // Warp 0 selects Top-8 IN PARALLEL with Warps 1..7 loading s_x!
                // CRITICAL SPEEDUP: ONLY CTA 64 (slot 0, grp 0) computes expf/softmax for topk_weights;
                // other CTAs do ZERO expf (monotonic argmax up to `slot` only -> 0.3 us!)
                if (warp == 0) {
                    float lv[8];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        lv[j] = router_logits_opt[j * 32 + lane];
                    }
                    if (blockIdx.x == 64) {
                        __shared__ float s_tv[8];
                        float mx = lv[0];
                        #pragma unroll
                        for (int j = 1; j < 8; ++j) mx = fmaxf(mx, lv[j]);
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
                        float sm = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            lv[j] = expf(lv[j] - mx);
                            sm += lv[j];
                        }
                        float inv_sum = 1.0f / warp_reduce_sum(sm);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) lv[j] *= inv_sum;

                        float sum_top8 = 0.0f;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            float mv = lv[0];
                            int mi = lane;
                            #pragma unroll
                            for (int j = 1; j < 8; ++j) {
                                int idx = j * 32 + lane;
                                if (lv[j] > mv || (lv[j] == mv && idx < mi)) {
                                    mv = lv[j];
                                    mi = idx;
                                }
                            }
                            warp_argmax_tie_lo(mv, mi);
                            if (lane == 0) {
                                s_tv[k] = mv;
                                s_topk_ids[k] = mi;
                            }
                            sum_top8 += mv;
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                if (j * 32 + lane == mi) lv[j] = -2.0f;
                            }
                        }
                        __syncwarp();
                        if (lane < 8) {
                            float inv_top8 = (sum_top8 > 0.0f) ? (1.0f / sum_top8) : 0.125f;
                            topk_ids[lane] = s_topk_ids[lane];
                            if (topk_weights_out_opt != nullptr) {
                                topk_weights_out_opt[lane] = __bfloat162float(__float2bfloat16(s_tv[lane] * inv_top8));
                            }
                            if (lane == 0 && shared_gate_out_opt != nullptr) {
                                shared_gate_out_opt[0] = 1.0f / (1.0f + expf(-router_logits_opt[256]));
                            }
                        }
                    } else {
                        // CTAs 1..511: ZERO expf! Only extract top-(slot+1) on raw monotonic logits!
                        for (int k = 0; k <= slot; ++k) {
                            float mv = lv[0];
                            int mi = lane;
                            #pragma unroll
                            for (int j = 1; j < 8; ++j) {
                                int idx = j * 32 + lane;
                                if (lv[j] > mv || (lv[j] == mv && idx < mi)) {
                                    mv = lv[j];
                                    mi = idx;
                                }
                            }
                            warp_argmax_tie_lo(mv, mi);
                            if (lane == 0 && k == slot) {
                                s_topk_ids[slot] = mi;
                            }
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                if (j * 32 + lane == mi) lv[j] = -1e30f;
                            }
                        }
                    }
                } else {
                    for (int i = tid - 32; i < 1024; i += 224) {
                        float2 f = __bfloat1622float2(x2[i]);
                        s_x[(i >> 4) * 17 + (i & 15)] = __floats2half2_rn(f.x * MOE_SX_INV, f.y * MOE_SX_INV);
                    }
                }
            } else {
                #pragma unroll
                for (int i = tid; i < 1024; i += 256) {
                    float2 f = __bfloat1622float2(x2[i]);
                    s_x[(i >> 4) * 17 + (i & 15)] = __floats2half2_rn(f.x * MOE_SX_INV, f.y * MOE_SX_INV);
                }
            }
            __syncthreads();
            loaded_t = t;
        }

        const __half2* sx0 = s_x + (lane * 2) * 17;
        const __half2* sx1 = s_x + (lane * 2 + 1) * 17;

        float g_val = 0.0f;
        float u_val = 0.0f;

        if (slot < 8) {
            // ModelOpt NVFP4 routed expert — 2-in-flight LDG.256 (issue BOTH gate & up before compute!)
            const int e = warp0_router ? s_topk_ids[slot] : topk_ids[static_cast<int64_t>(t) * 8 + slot];
            const int64_t base_row = (static_cast<int64_t>(e) * 64 + grp) * 16;
            const int64_t g_row = base_row + warp;
            const int64_t u_row = base_row + 8 + warp;

            const u64x4_t gq  = ldg256_nc(w13_q_pair + g_row * 1024 + lane * 32);
            const uint32_t gs4 = __ldg(reinterpret_cast<const uint32_t*>(w13_s_pair + g_row * 128 + lane * 4));
            const u64x4_t uq  = ldg256_nc(w13_q_pair + u_row * 1024 + lane * 32);
            const uint32_t us4 = __ldg(reinterpret_cast<const uint32_t*>(w13_s_pair + u_row * 128 + lane * 4));

            {
                __half2 gs01 = e4m3x2_to_f16x2(static_cast<uint16_t>(gs4 & 0xFFFFu));
                __half2 gs23 = e4m3x2_to_f16x2(static_cast<uint16_t>(gs4 >> 16));
                g_val = fmaf(dot16_e2m1_h2(gq.a, sx0),     __low2float(gs01),  g_val);
                g_val = fmaf(dot16_e2m1_h2(gq.b, sx0 + 8), __high2float(gs01), g_val);
                g_val = fmaf(dot16_e2m1_h2(gq.c, sx1),     __low2float(gs23),  g_val);
                g_val = fmaf(dot16_e2m1_h2(gq.d, sx1 + 8), __high2float(gs23), g_val);
            }
            {
                __half2 us01 = e4m3x2_to_f16x2(static_cast<uint16_t>(us4 & 0xFFFFu));
                __half2 us23 = e4m3x2_to_f16x2(static_cast<uint16_t>(us4 >> 16));
                u_val = fmaf(dot16_e2m1_h2(uq.a, sx0),     __low2float(us01),  u_val);
                u_val = fmaf(dot16_e2m1_h2(uq.b, sx0 + 8), __high2float(us01), u_val);
                u_val = fmaf(dot16_e2m1_h2(uq.c, sx1),     __low2float(us23),  u_val);
                u_val = fmaf(dot16_e2m1_h2(uq.d, sx1 + 8), __high2float(us23), u_val);
            }

            g_val = warp_reduce_sum(g_val);
            u_val = warp_reduce_sum(u_val);
            if (lane == 0) {
                // INDEPENDENT s2_gate[e] and s2_up[e] applied BEFORE SiLU(g) * u!
                float g = g_val * (s2_gate[e] * MOE_SX_SCALE);
                float u = u_val * (s2_up[e]   * MOE_SX_SCALE);
                float act = (g / (1.0f + expf(-g))) * u;
                const int64_t out_idx = (static_cast<int64_t>(t) * 9 + slot) * 512 + grp * 8 + warp;
                if (warp0_router) {
                    // Pre-scaled __half (BF16-rounded * MOE_SX_INV) for zero-convert moe_w2_flat!
                    float act_bf = __bfloat162float(__float2bfloat16(act));
                    reinterpret_cast<__half*>(h_mid)[out_idx] = __float2half_rn(act_bf * MOE_SX_INV);
                } else {
                    h_mid[out_idx] = __float2bfloat16(act);
                }
            }
        } else {
            // Virtual Expert #256 (shared_expert, slot == 8)
            const int64_t g_row = static_cast<int64_t>(grp) * 16 + warp;
            const int64_t u_row = static_cast<int64_t>(grp) * 16 + 8 + warp;

            if (shared_is_mxfp8) {
                const uint8_t* wq = reinterpret_cast<const uint8_t*>(shared_w13_data);
                const int blk0 = lane * 2;
                const int blk1 = lane * 2 + 1;

                {
                    u64x4_t g0 = ldg256_nc(wq + g_row * 2048 + blk0 * 32);
                    u64x4_t g1 = ldg256_nc(wq + g_row * 2048 + blk1 * 32);
                    float gs0 = ue8m0_to_f32(__ldg(shared_w13_scale + g_row * 64 + blk0));
                    float gs1 = ue8m0_to_f32(__ldg(shared_w13_scale + g_row * 64 + blk1));
                    g_val = fmaf(dot32_e4m3_h2(g0, sx0), gs0, dot32_e4m3_h2(g1, sx1) * gs1);
                }
                {
                    u64x4_t u0 = ldg256_nc(wq + u_row * 2048 + blk0 * 32);
                    u64x4_t u1 = ldg256_nc(wq + u_row * 2048 + blk1 * 32);
                    float us0 = ue8m0_to_f32(__ldg(shared_w13_scale + u_row * 64 + blk0));
                    float us1 = ue8m0_to_f32(__ldg(shared_w13_scale + u_row * 64 + blk1));
                    u_val = fmaf(dot32_e4m3_h2(u0, sx0), us0, dot32_e4m3_h2(u1, sx1) * us1);
                }
            } else {
                const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(shared_w13_data);
                const int blk0 = lane * 2;
                #pragma unroll
                for (int b = 0; b < 2; ++b) {
                    const int blk = blk0 + b;
                    const __half2* sx = (b == 0) ? sx0 : sx1;
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        u64x4_t gv = ldg256_nc(wb + g_row * 2048 + blk * 32 + p * 16);
                        u64x4_t uv = ldg256_nc(wb + u_row * 2048 + blk * 32 + p * 16);
                        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
                        const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            float2 gf = __bfloat1622float2(g2[i]);
                            float2 uf = __bfloat1622float2(u2[i]);
                            float2 xf = __half22float2(sx[p * 8 + i]);
                            g_val = fmaf(gf.x, xf.x, fmaf(gf.y, xf.y, g_val));
                            u_val = fmaf(uf.x, xf.x, fmaf(uf.y, xf.y, u_val));
                        }
                    }
                }
            }

            g_val = warp_reduce_sum(g_val) * MOE_SX_SCALE;
            u_val = warp_reduce_sum(u_val) * MOE_SX_SCALE;
            if (lane == 0) {
                float act = (g_val / (1.0f + expf(-g_val))) * u_val;
                const int64_t out_idx = (static_cast<int64_t>(t) * 9 + 8) * 512 + grp * 8 + warp;
                if (warp0_router) {
                    float act_bf = __bfloat162float(__float2bfloat16(act));
                    reinterpret_cast<__half*>(h_mid)[out_idx] = __float2half_rn(act_bf * MOE_SX_INV);
                } else {
                    h_mid[out_idx] = __float2bfloat16(act);
                }
            }
        }
    }

    __syncthreads();
}

// ============================================================================
// Kernel 5: qwen4_moe_w2_kernel (4-in-flight row prefetch + __hfma2!)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) qwen4_moe_w2_kernel(
    const __nv_bfloat16* h_mid,                   // [T, 9, 512]
    const int* topk_ids,                          // [T, 8]
    const float* topk_weights,                    // [T, 8]
    const float* shared_gate,                     // [T]
    // ModelOpt NVFP4 routed experts w2 [256, 2048, 512]
    const uint8_t* __restrict__ w2_q,             // [256, 2048, 256] E2M1 packed
    const uint8_t* __restrict__ w2_s,             // [256, 2048, 32]  E4M3 per-16
    const float* __restrict__ s2_down,            // [256]
    // Virtual Expert #256 (shared_expert.down_proj [2048, 512])
    const void* __restrict__ shared_w2_data,      // MXFP8: [2048, 512] u8; BF16: [2048, 512] bf16
    const uint8_t* __restrict__ shared_w2_scale,  // MXFP8: [2048, 16] UE8M0; BF16: nullptr
    int shared_is_mxfp8,
    __nv_bfloat16* y_moe_9,                       // [T, 9, 2048]
    int T,
    int use_pdl
) {
    (void)use_pdl;
    pdl_wait();
    pdl_launch_dependents();

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Padded half2 SMEM for h_mid[t, slot, 512]: 32 blocks of 8 half2 -> stride 9 -> 1,152 B!
    __shared__ __half2 s_h[32 * 9];

    const int total_work = T * 576;
    int loaded_ts = -1;

    for (int wid = static_cast<int>(blockIdx.x); wid < total_work; wid += static_cast<int>(gridDim.x)) {
        const int t = wid / 576;
        const int rem = wid - t * 576;
        const int slot = rem >> 6; // 0..8
        const int grp = rem & 63;  // 0..63 -> 32 output rows
        const int ts_key = t * 9 + slot;

        if (ts_key != loaded_ts) {
            if (loaded_ts >= 0) __syncthreads();
            const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(h_mid + static_cast<int64_t>(ts_key) * 512);
            // 256 threads x 1 pair = 256 pairs = 512 elems!
            float2 f = __bfloat1622float2(h2[tid]);
            s_h[(tid >> 3) * 9 + (tid & 7)] = __floats2half2_rn(f.x * MOE_SX_INV, f.y * MOE_SX_INV);
            __syncthreads();
            loaded_ts = ts_key;
        }

        const int r0 = grp * 32 + warp * 4;
        __nv_bfloat16* y_dst = y_moe_9 + static_cast<int64_t>(ts_key) * 2048 + r0;
        const __half2* sh_lane = s_h + lane * 9;

        if (slot < 8) {
            // 16 lanes/row (subwarp16) -> uint4 LDG.128 (256B coalesced per row!), 2 rows per half-warp!
            const int sub16 = tid >> 4; // 0..15 -> 16 half-warps
            const int sl16  = tid & 15; // 0..15 -> 32 cols = 16 bytes (uint4) + 2 E4M3 scales (uint16_t)!
            const int r16 = grp * 32 + sub16 * 2;
            const int e = topk_ids[static_cast<int64_t>(t) * 8 + slot];
            const float eff_outer = s2_down[e] * topk_weights[static_cast<int64_t>(t) * 8 + slot] * MOE_SX_SCALE;
            const int64_t er0 = static_cast<int64_t>(e) * 2048 + r16;
            const int64_t er1 = er0 + 1;

            const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(w2_q + er0 * 256 + sl16 * 16));
            const uint16_t s0 = __ldg(reinterpret_cast<const uint16_t*>(w2_s + er0 * 32 + sl16 * 2));
            const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(w2_q + er1 * 256 + sl16 * 16));
            const uint16_t s1 = __ldg(reinterpret_cast<const uint16_t*>(w2_s + er1 * 32 + sl16 * 2));

            const __half2* sh_a = s_h + (sl16 * 2) * 9;
            const __half2* sh_b = s_h + (sl16 * 2 + 1) * 9;
            {
                __half2 sc = e4m3x2_to_f16x2(s0);
                uint64_t lo = static_cast<uint64_t>(q0.x) | (static_cast<uint64_t>(q0.y) << 32);
                uint64_t hi = static_cast<uint64_t>(q0.z) | (static_cast<uint64_t>(q0.w) << 32);
                float d = subwarp16_reduce_sum(
                    fmaf(dot16_e2m1_h2(lo, sh_a), __low2float(sc), dot16_e2m1_h2(hi, sh_b) * __high2float(sc))
                );
                if (sl16 == 0) y_moe_9[static_cast<int64_t>(ts_key) * 2048 + r16] = __float2bfloat16(d * eff_outer);
            }
            {
                __half2 sc = e4m3x2_to_f16x2(s1);
                uint64_t lo = static_cast<uint64_t>(q1.x) | (static_cast<uint64_t>(q1.y) << 32);
                uint64_t hi = static_cast<uint64_t>(q1.z) | (static_cast<uint64_t>(q1.w) << 32);
                float d = subwarp16_reduce_sum(
                    fmaf(dot16_e2m1_h2(lo, sh_a), __low2float(sc), dot16_e2m1_h2(hi, sh_b) * __high2float(sc))
                );
                if (sl16 == 0) y_moe_9[static_cast<int64_t>(ts_key) * 2048 + r16 + 1] = __float2bfloat16(d * eff_outer);
            }
        } else {
            const float sg = shared_gate[t] * MOE_SX_SCALE;
            if (shared_is_mxfp8) {
                const uint8_t* wq = reinterpret_cast<const uint8_t*>(shared_w2_data);
                const int mblk = lane >> 1;
                const int half_blk = lane & 1;

                uint4 w16[4];
                uint8_t scb[4];
                #pragma unroll
                for (int dr = 0; dr < 4; ++dr) {
                    const int64_t rr = r0 + dr;
                    w16[dr] = __ldg(reinterpret_cast<const uint4*>(
                        wq + rr * 512 + mblk * 32 + half_blk * 16
                    ));
                    scb[dr] = __ldg(shared_w2_scale + rr * 16 + mblk);
                }
                #pragma unroll
                for (int dr = 0; dr < 4; ++dr) {
                    float sc = ue8m0_to_f32(scb[dr]);
                    uint64_t lo = static_cast<uint64_t>(w16[dr].x) | (static_cast<uint64_t>(w16[dr].y) << 32);
                    uint64_t hi = static_cast<uint64_t>(w16[dr].z) | (static_cast<uint64_t>(w16[dr].w) << 32);
                    float d = warp_reduce_sum(dot16_e4m3_h2(lo, hi, sh_lane) * sc);
                    if (lane == 0) {
                        y_dst[dr] = __float2bfloat16(d * sg);
                    }
                }
            } else {
                const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(shared_w2_data);
                #pragma unroll
                for (int dr = 0; dr < 4; ++dr) {
                    const int64_t rr = r0 + dr;
                    u64x4_t wv = ldg256_nc(wb + rr * 512 + lane * 16);
                    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
                    float d = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float2 wf = __bfloat1622float2(w2[i]);
                        float2 hf = __half22float2(sh_lane[i]);
                        d = fmaf(wf.x, hf.x, fmaf(wf.y, hf.y, d));
                    }
                    d = warp_reduce_sum(d);
                    if (lane == 0) {
                        y_dst[dr] = __float2bfloat16(d * sg);
                    }
                }
            }
        }
    }
}

// ============================================================================
// Kernel 6A: qwen4_lm_head_top8_stage1_kernel (256-thread parallel Top-8!)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) qwen4_lm_head_top8_stage1_kernel(
    const float* logits,                      // [T, vocab_size]
    float* part_vals,                         // [T, 1024]
    int* part_ids,                            // [T, 1024]
    int vocab_size,
    int use_pdl
) {
    (void)use_pdl;
    pdl_wait();
    pdl_launch_dependents();

    const int bid = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* row = logits + static_cast<int64_t>(t) * vocab_size;

    const int chunk = (vocab_size + 127) / 128;
    const int v_start = bid * chunk;
    const int v_end = min(v_start + chunk, vocab_size);

    float best_v = -1e30f;
    int best_i = 0;
    for (int i = v_start + tid; i < v_end; i += 256) {
        float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    __shared__ float s_wv[8];
    __shared__ int   s_wi[8];
    __shared__ int   s_win_id;
    float* pv = part_vals + static_cast<int64_t>(t) * 1024 + bid * 8;
    int*   pi = part_ids  + static_cast<int64_t>(t) * 1024 + bid * 8;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float wv = best_v;
        int wi = best_i;
        warp_argmax_tie_lo(wv, wi);
        if (lane == 0) {
            s_wv[warp] = wv;
            s_wi[warp] = wi;
        }
        __syncthreads();
        if (tid == 0) {
            float bv = s_wv[0];
            int bi = s_wi[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_wv[w] > bv || (s_wv[w] == bv && s_wi[w] < bi)) {
                    bv = s_wv[w];
                    bi = s_wi[w];
                }
            }
            pv[k] = bv;
            pi[k] = bi;
            s_win_id = bi;
        }
        __syncthreads();
        if (best_i == s_win_id) {
            best_v = -2e30f;
        }
    }

    __syncthreads();
}

// ============================================================================
// Kernel 6B: qwen4_lm_head_top8_stage2_kernel (256-thread parallel Top-8!)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) qwen4_lm_head_top8_stage2_kernel(
    const float* part_vals,                   // [T, 1024]
    const int* part_ids,                      // [T, 1024]
    int* top8_ids_out,                        // [T, 8]
    int* argmax_out,                          // [T]
    int use_pdl
) {
    (void)use_pdl;
    pdl_wait();
    pdl_launch_dependents();

    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* pv = part_vals + static_cast<int64_t>(t) * 1024;
    const int*   pi = part_ids  + static_cast<int64_t>(t) * 1024;

    float lv[4];
    int   li[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int idx = tid + j * 256;
        lv[j] = pv[idx];
        li[j] = pi[idx];
    }

    __shared__ float s_wv[8];
    __shared__ int   s_wi[8];
    __shared__ int   s_win_id;
    int* dst = top8_ids_out + static_cast<int64_t>(t) * 8;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float wv = lv[0];
        int wi = li[0];
        #pragma unroll
        for (int j = 1; j < 4; ++j) {
            if (lv[j] > wv || (lv[j] == wv && li[j] < wi)) {
                wv = lv[j];
                wi = li[j];
            }
        }
        warp_argmax_tie_lo(wv, wi);
        if (lane == 0) {
            s_wv[warp] = wv;
            s_wi[warp] = wi;
        }
        __syncthreads();
        if (tid == 0) {
            float bv = s_wv[0];
            int bi = s_wi[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_wv[w] > bv || (s_wv[w] == bv && s_wi[w] < bi)) {
                    bv = s_wv[w];
                    bi = s_wi[w];
                }
            }
            dst[k] = bi;
            if (k == 0) argmax_out[t] = bi;
            s_win_id = bi;
        }
        __syncthreads();
        const int win = s_win_id;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (li[j] == win) lv[j] = -2e30f;
        }
    }

    __syncthreads();
}

// ============================================================================
// Kernel 6C: qwen4_lm_head_strict_rescore_kernel (Layout B-Strict)
// ============================================================================
// Recomputes exact BF16 dot products for the top-8 candidate token IDs,
// patches logits[t, id] in-place, and updates argmax_out[t] to exact BF16 winner!
// Grid: (1, T, 1), Block: (256, 1, 1)  -- 8 warps = 8 candidates simultaneously!
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) qwen4_lm_head_strict_rescore_kernel(
    const __nv_bfloat16* x,                       // [T, 2048]
    const __nv_bfloat16* __restrict__ w_bf16,     // [vocab_size, 2048] BF16
    const int* top8_ids,                          // [T, 8]
    float* logits,                                // [T, vocab_size] (patched in-place)
    int* argmax_out,                              // [T]
    int vocab_size,
    int use_pdl
) {
    pdl_wait();
    pdl_launch_dependents();

    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..7 -> candidate slot k
    const int lane = tid & 31;  // 64 cols per lane

    __shared__ float s_x[2048];
    __shared__ float s_scores[8];
    __shared__ int s_ids[8];

    const __nv_bfloat16* x_t = x + static_cast<int64_t>(t) * 2048;
    for (int i = tid; i < 2048; i += 256) {
        s_x[i] = __bfloat162float(x_t[i]);
    }
    __syncthreads();

    const int tok_id = top8_ids[static_cast<int64_t>(t) * 8 + warp];
    const __nv_bfloat16* w_row = w_bf16 + static_cast<int64_t>(tok_id) * 2048;
    float acc = 0.0f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int col = lane * 64 + p * 16;
        u64x4_t wv = ldg256_nc(w_row + col);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float2 wf = __bfloat1622float2(w2[i]);
            acc = fmaf(wf.x, s_x[col + i * 2], fmaf(wf.y, s_x[col + i * 2 + 1], acc));
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        s_scores[warp] = acc;
        s_ids[warp] = tok_id;
        logits[static_cast<int64_t>(t) * vocab_size + tok_id] = acc;
    }
    __syncthreads();

    if (tid == 0) {
        float best_v = s_scores[0];
        int best_id = s_ids[0];
        #pragma unroll
        for (int k = 1; k < 8; ++k) {
            if (s_scores[k] > best_v) {
                best_v = s_scores[k];
                best_id = s_ids[k];
            }
        }
        argmax_out[t] = best_id;
    }

    __syncthreads();
}

// ============================================================================
// Kernel 7: qwen4_slice_rows_bf16_kernel
// ============================================================================
// Copies src[t, col_offset .. col_offset + width] -> dst[t, 0 .. width] (for T > 1 fused proj).
// Grid: ((width + 255) / 256, T, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) qwen4_slice_rows_bf16_kernel(
    const __nv_bfloat16* src,
    __nv_bfloat16* dst,
    int src_stride,
    int col_offset,
    int width,
    int use_pdl
) {
    pdl_wait();
    pdl_launch_dependents();

    const int t = static_cast<int>(blockIdx.y);
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c < width) {
        dst[static_cast<int64_t>(t) * width + c] =
            src[static_cast<int64_t>(t) * src_stride + col_offset + c];
    }

    __syncthreads();
}

// ============================================================================
// Kernel 8: qwen4_router_matvec_w1_kernel (ZERO-FENCE, ZERO-ATOMIC 129-CTA Router!)
// ============================================================================
// Pure BF16 MatVec [257, 2048] with 100% of router_w pre-issued BEFORE pdl_wait()
// and pdl_launch_dependents() RIGHT AFTER pdl_wait(). Top-8 runs FOR FREE inside
// qwen4_moe_w13_swiglu_kernel's Warp-0 prologue (ZERO __threadfence/atomicAdd!)!
// Grid:  (129, 1, 1)  -- 2 rows/CTA (row 256 = shared_expert_gate)
// Block: (256, 1, 1)  -- 8 BF16 cols/thread = 1 uint4!
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) qwen4_router_matvec_w1_kernel(
    const __nv_bfloat16* x,                       // [2048]
    const __nv_bfloat16* __restrict__ router_w,   // [257, 2048] BF16
    float* router_logits                          // [257] F32
) {
    const int bid = static_cast<int>(blockIdx.x); // 0..128
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r0 = bid * 2;
    const int r1 = r0 + 1;

    // Pre-issue 100% of immutable router_w (1.05 MB) BEFORE pdl_wait()!
    const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(router_w + static_cast<int64_t>(r0) * 2048 + tid * 8));
    uint4 w1 = make_uint4(0u, 0u, 0u, 0u);
    if (r1 < 257) {
        w1 = __ldg(reinterpret_cast<const uint4*>(router_w + static_cast<int64_t>(r1) * 2048 + tid * 8));
    }

    pdl_wait();
    pdl_launch_dependents();

    const uint4 xv = *reinterpret_cast<const uint4*>(x + tid * 8);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* w0_2 = reinterpret_cast<const __nv_bfloat162*>(&w0);
    const __nv_bfloat162* w1_2 = reinterpret_cast<const __nv_bfloat162*>(&w1);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 xf = __bfloat1622float2(x2[i]);
        float2 wf0 = __bfloat1622float2(w0_2[i]);
        acc0 = fmaf(wf0.x, xf.x, fmaf(wf0.y, xf.y, acc0));
        if (r1 < 257) {
            float2 wf1 = __bfloat1622float2(w1_2[i]);
            acc1 = fmaf(wf1.x, xf.x, fmaf(wf1.y, xf.y, acc1));
        }
    }
    acc0 = warp_reduce_sum(acc0);
    acc1 = (r1 < 257) ? warp_reduce_sum(acc1) : 0.0f;

    __shared__ float s_wr[2][8];
    if (lane == 0) {
        s_wr[0][warp] = acc0;
        s_wr[1][warp] = acc1;
    }
    __syncthreads();

    if (tid < 2) {
        const int r = r0 + tid;
        if (r < 257) {
            router_logits[r] = s_wr[tid][0] + s_wr[tid][1] + s_wr[tid][2] + s_wr[tid][3]
                             + s_wr[tid][4] + s_wr[tid][5] + s_wr[tid][6] + s_wr[tid][7];
        }
    }
}

// ============================================================================
// Kernel 9: qwen4_moe_w2_flat_kernel (512 CTAs x 9 warps = 1 warp/expert, LDG.256!)
// ============================================================================
// 100%-coalesced W==1 MoE Stage 2 + SMEM 9-slot deterministic combine + ZERO-FENCE
// inline HC R-inject + atomicAdd(hc_sq[0..3]):
//   - Grid:  (512, 1, 1)  -- 4 output rows/CTA x 512 = 2,048 rows (3.01 CTAs/SM -> 99.6% balanced!)
//   - Block: (288, 1, 1)  -- 9 warps: warps 0..7 = routed experts 0..7, warp 8 = Virtual Expert #256!
//   - Each lane in warp owns 1/8 of a row = 64 cols = 32B (1 SINGLE LDG.256 for NVFP4 w2!)
//   - Reduces all 9 slots in SMEM s_out[9][4] (ZERO y_moe_9 global traffic, ZERO __threadfence!)
// ============================================================================
extern "C" __global__ void __launch_bounds__(288) qwen4_moe_w2_flat_kernel(
    const __half* h_mid_h16,                      // [9, 512] pre-scaled FP16 (act * MOE_SX_INV, ZERO converts!)
    const int* topk_ids,                          // [8]
    const float* topk_weights,                    // [8]
    const float* shared_gate,                     // [1]
    const uint8_t* __restrict__ w2_q,             // [256, 2048, 256] E2M1 packed
    const uint8_t* __restrict__ w2_s,             // [256, 2048, 32]  E4M3 per-16
    const float* __restrict__ s2_down,            // [256]
    const void* __restrict__ shared_w2_data,      // MXFP8: [2048, 512] u8; BF16: [2048, 512] bf16
    const uint8_t* __restrict__ shared_w2_scale,  // MXFP8: [2048, 16] UE8M0; BF16: nullptr
    int shared_is_mxfp8,
    __nv_bfloat16* hc_r_wide,                     // [4, 2048] in-place updated!
    __half* hc_r_h16,                             // optional [4, 2048] pre-scaled FP16 (R * MOE_SX_INV)
    const float* hc_inj,                          // [4]
    float* hc_sq_buf                              // [4] zeroed by next hc_up_mix CTA 0 (or nullptr -> skip sq!)
) {
    const int n0 = static_cast<int>(blockIdx.x) * 4;
    const int tid = static_cast<int>(threadIdx.x); // 0..287
    const int slot = tid >> 5;                     // 0..8 (1 warp per expert + VE256!)
    const int lane = tid & 31;
    const int row_loc = lane >> 3;                 // 0..3 (4 output rows/CTA)
    const int slane = lane & 7;                    // 0..7 (8 lanes/row -> 64 cols = 32B NVFP4!)
    const int row = n0 + row_loc;

    pdl_wait();
    pdl_launch_dependents();

    // Bank-conflict-free warp-private SMEM for h_mid_h16[slot, 8 chunks x 32 half2] (10.1 KiB, ZERO __syncthreads!)
    // Stride 36 half2 = 144 B (16B aligned for uint4, bank offset (slane*4)%32 = 8 distinct banks!)
    __shared__ __half2 s_h[9][8][36];
    {
        const int ch = lane >> 2;        // 0..7
        const int pos = (lane & 3) * 8;  // 0, 8, 16, 24 half2
        const uint4* h_u4 = reinterpret_cast<const uint4*>(h_mid_h16 + slot * 512 + ch * 64 + pos * 2);
        *reinterpret_cast<uint4*>(&s_h[slot][ch][pos])     = h_u4[0];
        *reinterpret_cast<uint4*>(&s_h[slot][ch][pos + 4]) = h_u4[1];
    }
    __syncwarp();
    const __half2* sh_ptr = s_h[slot][slane];

    float val = 0.0f;
    if (slot < 8) {
        const int e = topk_ids[slot];
        const float eff_outer = s2_down[e] * topk_weights[slot] * MOE_SX_SCALE;
        const int64_t er = static_cast<int64_t>(e) * 2048 + row;
        const u64x4_t q32 = ldg256_nc(w2_q + er * 256 + slane * 32);
        const uint32_t s4 = __ldg(reinterpret_cast<const uint32_t*>(w2_s + er * 32 + slane * 4));

        __half2 s01 = e4m3x2_to_f16x2(static_cast<uint16_t>(s4 & 0xFFFFu));
        __half2 s23 = e4m3x2_to_f16x2(static_cast<uint16_t>(s4 >> 16));
        float d = 0.0f;
        d = fmaf(dot16_e2m1_h2(q32.a, sh_ptr + 0),  __low2float(s01),  d);
        d = fmaf(dot16_e2m1_h2(q32.b, sh_ptr + 8),  __high2float(s01), d);
        d = fmaf(dot16_e2m1_h2(q32.c, sh_ptr + 16), __low2float(s23),  d);
        d = fmaf(dot16_e2m1_h2(q32.d, sh_ptr + 24), __high2float(s23), d);
        val = subwarp8_reduce_sum(d) * eff_outer;
    } else {
        const float sg = shared_gate[0] * MOE_SX_SCALE;
        if (shared_is_mxfp8) {
            const uint8_t* wq = reinterpret_cast<const uint8_t*>(shared_w2_data);
            const int blk0 = slane * 2;
            const int blk1 = blk0 + 1;
            const u64x4_t sw0 = ldg256_nc(wq + static_cast<int64_t>(row) * 512 + blk0 * 32);
            const u64x4_t sw1 = ldg256_nc(wq + static_cast<int64_t>(row) * 512 + blk1 * 32);
            const float ssc0 = ue8m0_to_f32(__ldg(shared_w2_scale + static_cast<int64_t>(row) * 16 + blk0));
            const float ssc1 = ue8m0_to_f32(__ldg(shared_w2_scale + static_cast<int64_t>(row) * 16 + blk1));
            float d = fmaf(dot32_e4m3_h2(sw0, sh_ptr), ssc0, dot32_e4m3_h2(sw1, sh_ptr + 16) * ssc1);
            val = subwarp8_reduce_sum(d) * sg;
        } else {
            const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(shared_w2_data);
            float d = 0.0f;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const u64x4_t wv = ldg256_nc(wb + static_cast<int64_t>(row) * 512 + slane * 64 + p * 16);
                const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float2 wf = __bfloat1622float2(w2[i]);
                    float2 hf = __half22float2(sh_ptr[p * 8 + i]);
                    d = fmaf(wf.x, hf.x, fmaf(wf.y, hf.y, d));
                }
            }
            val = subwarp8_reduce_sum(d) * sg;
        }
    }

    __shared__ float s_out[9][4];
    __shared__ float s_y4[4];
    __shared__ float s_row_sq[4][4];
    if (slane == 0) {
        s_out[slot][row_loc] = val;
    }
    __syncthreads();

    if (tid < 4) {
        // Exact deterministic fixed-order reduction over slots 0..8
        float ysum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            ysum += __bfloat162float(__float2bfloat16(s_out[k][tid]));
        }
        s_y4[tid] = __bfloat162float(__float2bfloat16(ysum));
    }
    __syncthreads();
    // Coalesced 16-thread update of R[0..3, n0..n0+3] + R_h16[0..3, n0..n0+3]!
    if (tid < 16) {
        const int s = tid >> 2;
        const int dw = tid & 3;
        const int col = n0 + dw;
        const float ro = __bfloat162float(hc_r_wide[s * 2048 + col]);
        const __nv_bfloat16 b_new = __float2bfloat16(fmaf(hc_inj[s], s_y4[dw], ro));
        hc_r_wide[s * 2048 + col] = b_new;
        const float fn = __bfloat162float(b_new);
        if (hc_r_h16 != nullptr) {
            hc_r_h16[s * 2048 + col] = __float2half_rn(fn * MOE_SX_INV);
        }
        s_row_sq[s][dw] = fn * fn;
    }
    __syncthreads();
    if (hc_sq_buf != nullptr && tid < 4) {
        float sum4 = s_row_sq[tid][0] + s_row_sq[tid][1] + s_row_sq[tid][2] + s_row_sq[tid][3];
        atomicAdd(&hc_sq_buf[tid], sum4);
    }
}

// ============================================================================
// Phase 4 Kernel 12: Multi-Token Single-Read LDG.256 MXFP8 Dense GEMV (W=2..16!)
// ============================================================================
// Reads each MXFP8 weight row [N, K] ONCE via LDG.256 and evaluates ALL W tokens
// against SMEM-cached BF16->scaled-FP16 activations (ZERO activation quantization,
// exact parity with W=1!). Grid: (ceil(N/4), 1, 1), Block: (128, 1, 1) (4 rows/CTA).
// ============================================================================
// ============================================================================
// SM120a Full-Rate (967.2 TFLOP/s) QMMA.SF MXFP8 Block-Scaled MMA + Quantizer
// ============================================================================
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

__device__ __forceinline__ void quantize_bf16_block32_to_smem(
    const __nv_bfloat16* __restrict__ x_row,
    int k_off,
    int K,
    bool valid_row,
    int lane,
    uint8_t* __restrict__ q_dst32,
    uint8_t* __restrict__ s_dst1
) {
    const int col = k_off + lane;
    const float v = (valid_row && col < K) ? __bfloat162float(__ldg(x_row + col)) : 0.0f;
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
    q_dst32[lane] = *reinterpret_cast<const uint8_t*>(&q);
    if (lane == 0) *s_dst1 = ue8m0;
}

// ============================================================================
// Phase 4 Kernel 12A: Fast PDL BF16 -> MXFP8 Activation Quantizer (1.2 us!)
// ============================================================================
// Quantizes X[W, K] BF16 -> X_q[W_pad8, K] E4M3 + X_s[W_pad8, K/32] UE8M0 ONCE
// so barrier-free QMMA.SF GEMMs never redundantly re-quantize X across CTAs!
// Pads rows W..W_pad8-1 with 0 / scale=127 so GEMMs need zero row bounds checks.
// Grid: (ceil(W_pad8 * (K/32) / 8), 1, 1), Block: (256, 1, 1) (8 warps = 8 blocks/CTA)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) qwen4_quantize_bf16_to_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ x_in,   // [W, K]
    uint8_t* __restrict__ x_q_out,            // [W_pad8, K] E4M3
    uint8_t* __restrict__ x_s_out,            // [W_pad8, K/32] UE8M0
    int W,
    int K
) {
    pdl_wait();
    pdl_launch_dependents();

    const int k_blocks = K >> 5;
    const int w_pad8   = (W <= 8) ? 8 : 16;
    const int total_blks = w_pad8 * k_blocks;
    const int blk_idx  = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane     = static_cast<int>(threadIdx.x) & 31;
    if (blk_idx >= total_blks) return;

    const int t   = blk_idx / k_blocks;
    const int kb  = blk_idx - t * k_blocks;
    const int col = kb * 32 + lane;
    const float v = (t < W) ? __bfloat162float(__ldg(x_in + static_cast<int64_t>(t) * K + col)) : 0.0f;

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
    x_q_out[static_cast<int64_t>(blk_idx) * 32 + lane] = *reinterpret_cast<const uint8_t*>(&q);
    if (lane == 0) x_s_out[blk_idx] = ue8m0;
}

// ============================================================================
// Phase 4B Kernel 12B: Full-170-SM QMMA.SF Single-Read W=1..16 Dense GEMM!
//   - Supports k_splits (e.g. k_splits=4 -> 512 CTAs = 3.01 CTAs/SM for N=2048, K=4096!)
//   - Supports parallel-CTA extra_bf16_w (e.g. GDN in_proj_ab [64, 2048] -> -30 nodes!)
//   - Guards group_id < W so upstream producers need ZERO row padding!
// Grid: (ceil(N/16) + ceil(extra_bf16_n/16), k_splits, 1), Block: (256, 1, 1)
// ============================================================================
__device__ __forceinline__ void mma_m16n8k16_bf16_inline(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1)
    );
}

template <int W_MAX>
__device__ __forceinline__ void gemv_mxfp8_w_impl(
    const uint8_t* __restrict__ x_q,              // [W, K] E4M3
    const uint8_t* __restrict__ x_s,              // [W, K/32] UE8M0
    const uint8_t* __restrict__ w_q,              // [N, K] E4M3
    const uint8_t* __restrict__ w_s,              // [N, K/32] UE8M0
    void* __restrict__ y_out,                     // [W, y_slot_stride, N] BF16 or FP32
    int W,
    int N,
    int K,
    int out_f32,
    int k_splits,
    int y_slot_stride,
    const __nv_bfloat16* __restrict__ x_bf16,     // optional [W, K] for parallel extra_bf16_w
    const __nv_bfloat16* __restrict__ extra_w,    // optional [extra_n, K] BF16
    __nv_bfloat16* __restrict__ extra_out,        // optional [W, extra_n] BF16
    int extra_n
) {
    const int n_main_ctas = (N + 15) >> 4;
    const int bx   = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                      // 0..7 -> K-parallel split!
    const int lane = tid & 31;
    const int group_id   = lane >> 2;               // 0..7
    const int tid_in_grp = lane & 3;                // 0..3

    pdl_wait();
    pdl_launch_dependents();

    union SmemUnion {
        struct alignas(16) {
            uint8_t s_w[8][16][72];       // 9,216 B (each warp private!)
            uint8_t s_ws[8][16][2];       //   256 B
        } gemm;
        float s_out[8][16][W_MAX];        // 4,096 B (W=8) or 8,192 B (W=16)
    };
    __shared__ SmemUnion smem;

    // ---- Parallel-CTA extra BF16 projection (e.g. GDN in_proj_ab [64, 2048]) ----
    if (bx >= n_main_ctas) {
        if (blockIdx.y > 0 || extra_w == nullptr || extra_out == nullptr || x_bf16 == nullptr) return;
        const int erow0 = (bx - n_main_ctas) * 16;
        if (erow0 >= extra_n) return;
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int r_lo = erow0 + group_id;
        const int r_hi = r_lo + 8;
        const uint2* wp_lo = (r_lo < extra_n) ? reinterpret_cast<const uint2*>(extra_w + static_cast<int64_t>(r_lo) * K) : nullptr;
        const uint2* wp_hi = (r_hi < extra_n) ? reinterpret_cast<const uint2*>(extra_w + static_cast<int64_t>(r_hi) * K) : nullptr;
        const uint2* xp0   = (group_id < W) ? reinterpret_cast<const uint2*>(x_bf16 + static_cast<int64_t>(group_id) * K) : nullptr;
        const uint2* xp1   = (W_MAX == 16 && (8 + group_id) < W)
            ? reinterpret_cast<const uint2*>(x_bf16 + static_cast<int64_t>(8 + group_id) * K) : nullptr;

        for (int k_step = warp * 16; k_step < K; k_step += 128) {
            const int q4_idx = (k_step >> 2) + tid_in_grp; // 4 BF16s = 8 bytes = uint2
            uint32_t a0 = 0u, a2 = 0u, a1 = 0u, a3 = 0u;
            if (wp_lo != nullptr) { const uint2 v = __ldg(wp_lo + q4_idx); a0 = v.x; a2 = v.y; }
            if (wp_hi != nullptr) { const uint2 v = __ldg(wp_hi + q4_idx); a1 = v.x; a3 = v.y; }
            uint32_t b0 = 0u, b1 = 0u;
            if (xp0 != nullptr) { const uint2 v = __ldg(xp0 + q4_idx); b0 = v.x; b1 = v.y; }
            mma_m16n8k16_bf16_inline(acc0[0], acc0[1], acc0[2], acc0[3], a0, a1, a2, a3, b0, b1);
            if constexpr (W_MAX == 16) {
                if (W > 8) {
                    uint32_t b2 = 0u, b3 = 0u;
                    if (xp1 != nullptr) { const uint2 v = __ldg(xp1 + q4_idx); b2 = v.x; b3 = v.y; }
                    mma_m16n8k16_bf16_inline(acc1[0], acc1[1], acc1[2], acc1[3], a0, a1, a2, a3, b2, b3);
                }
            }
        }
        const int t0_lo = tid_in_grp * 2;
        smem.s_out[warp][group_id][t0_lo]         = acc0[0];
        smem.s_out[warp][group_id][t0_lo + 1]     = acc0[1];
        smem.s_out[warp][group_id + 8][t0_lo]     = acc0[2];
        smem.s_out[warp][group_id + 8][t0_lo + 1] = acc0[3];
        if constexpr (W_MAX == 16) {
            if (W > 8) {
                smem.s_out[warp][group_id][8 + t0_lo]         = acc1[0];
                smem.s_out[warp][group_id][8 + t0_lo + 1]     = acc1[1];
                smem.s_out[warp][group_id + 8][8 + t0_lo]     = acc1[2];
                smem.s_out[warp][group_id + 8][8 + t0_lo + 1] = acc1[3];
            }
        }
        __syncthreads();
        const int total_out = 16 * W;
        if (tid < total_out) {
            const int t  = tid >> 4;
            const int r  = tid & 15;
            const int gr = erow0 + r;
            if (gr < extra_n) {
                const float v = (smem.s_out[0][r][t] + smem.s_out[1][r][t])
                              + (smem.s_out[2][r][t] + smem.s_out[3][r][t])
                              + (smem.s_out[4][r][t] + smem.s_out[5][r][t])
                              + (smem.s_out[6][r][t] + smem.s_out[7][r][t]);
                extra_out[static_cast<int64_t>(t) * extra_n + gr] = __float2bfloat16(v);
            }
        }
        return;
    }

    const int row0 = bx * 16;
    const int ks_id   = static_cast<int>(blockIdx.y);
    const int k_chunk = (k_splits > 1) ? (K / k_splits) : K;
    const int k_start = ks_id * k_chunk;
    const int k_end   = k_start + k_chunk;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int k_blocks   = K >> 5;
    const int r_ld       = lane >> 1;          // 0..15
    const int c_ld       = (lane & 1) * 32;    // 0 or 32
    const int g_row_ld   = row0 + r_ld;
    const bool valid_ld  = (g_row_ld < N);
    const int gr_sc      = row0 + lane;
    const bool valid_sc  = (lane < 16 && gr_sc < N);
    const bool valid_t0  = (group_id < W);
    const bool valid_t1  = (W_MAX == 16 && (8 + group_id) < W);

    // 2-stage software-pipelined LDG.256 prefetch (ZERO __syncthreads() in K-loop!)
    int k_warp = k_start + warp * 64;
    if (k_warp < k_end) {
        u64x4_t w_pf = {0ull, 0ull, 0ull, 0ull};
        if (valid_ld && (k_warp + c_ld) < k_end) {
            w_pf = ldg256_nc(w_q + static_cast<int64_t>(g_row_ld) * K + k_warp + c_ld);
        }
        uint16_t sc_pf = 0x7F7Fu;
        if (lane < 16) {
            const int kb_cur = k_warp >> 5;
            if (valid_sc && (kb_cur + 1) < (k_end >> 5)) {
                sc_pf = *reinterpret_cast<const uint16_t*>(w_s + static_cast<int64_t>(gr_sc) * k_blocks + kb_cur);
            } else if (valid_sc && kb_cur < (k_end >> 5)) {
                sc_pf = static_cast<uint16_t>(__ldg(w_s + static_cast<int64_t>(gr_sc) * k_blocks + kb_cur)) | 0x7F00u;
            }
        }

        for (; k_warp < k_end; k_warp += 512) {
            const int kb_warp = k_warp >> 5;
            const int k_next  = k_warp + 512;
            uint64_t* dst64 = reinterpret_cast<uint64_t*>(&smem.gemm.s_w[warp][r_ld][c_ld]);
            dst64[0] = w_pf.a; dst64[1] = w_pf.b; dst64[2] = w_pf.c; dst64[3] = w_pf.d;
            if (lane < 16) {
                smem.gemm.s_ws[warp][lane][0] = static_cast<uint8_t>(sc_pf & 0xFFu);
                smem.gemm.s_ws[warp][lane][1] = static_cast<uint8_t>(sc_pf >> 8);
            }
            if (k_next < k_end) {
                if (valid_ld && (k_next + c_ld) < k_end) {
                    w_pf = ldg256_nc(w_q + static_cast<int64_t>(g_row_ld) * K + k_next + c_ld);
                } else {
                    w_pf = {0ull, 0ull, 0ull, 0ull};
                }
                if (lane < 16) {
                    const int kb_nx = k_next >> 5;
                    if (valid_sc && (kb_nx + 1) < (k_end >> 5)) {
                        sc_pf = *reinterpret_cast<const uint16_t*>(w_s + static_cast<int64_t>(gr_sc) * k_blocks + kb_nx);
                    } else if (valid_sc && kb_nx < (k_end >> 5)) {
                        sc_pf = static_cast<uint16_t>(__ldg(w_s + static_cast<int64_t>(gr_sc) * k_blocks + kb_nx)) | 0x7F00u;
                    } else {
                        sc_pf = 0x7F7Fu;
                    }
                }
            }
            __syncwarp();

            #pragma unroll
            for (int k_sub = 0; k_sub < 2; ++k_sub) {
                const int col0 = k_sub * 32 + tid_in_grp * 4;
                const int col1 = col0 + 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.gemm.s_w[warp][group_id][col0]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.gemm.s_w[warp][group_id + 8][col0]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.gemm.s_w[warp][group_id][col1]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.gemm.s_w[warp][group_id + 8][col1]);
                const uint32_t sfa = static_cast<uint32_t>(
                    smem.gemm.s_ws[warp][group_id + ((lane & 1) << 3)][k_sub]
                );

                const int kb_g = kb_warp + k_sub;
                const int xk0  = k_warp + col0;
                const int xk1  = k_warp + col1;
                {
                    uint32_t b0 = 0u, b1 = 0u, sfb = 127u;
                    if (valid_t0) {
                        const int64_t xb = static_cast<int64_t>(group_id) * K;
                        b0  = __ldg(reinterpret_cast<const uint32_t*>(x_q + xb + xk0));
                        b1  = __ldg(reinterpret_cast<const uint32_t*>(x_q + xb + xk1));
                        sfb = static_cast<uint32_t>(__ldg(x_s + static_cast<int64_t>(group_id) * k_blocks + kb_g));
                    }
                    mma_m16n8k32_mxfp8(acc0[0], acc0[1], acc0[2], acc0[3], a0, a1, a2, a3, b0, b1, sfa, sfb);
                }
                if constexpr (W_MAX == 16) {
                    if (W > 8) {
                        uint32_t b0 = 0u, b1 = 0u, sfb = 127u;
                        if (valid_t1) {
                            const int64_t xb = static_cast<int64_t>(8 + group_id) * K;
                            b0  = __ldg(reinterpret_cast<const uint32_t*>(x_q + xb + xk0));
                            b1  = __ldg(reinterpret_cast<const uint32_t*>(x_q + xb + xk1));
                            sfb = static_cast<uint32_t>(__ldg(x_s + static_cast<int64_t>(8 + group_id) * k_blocks + kb_g));
                        }
                        mma_m16n8k32_mxfp8(acc1[0], acc1[1], acc1[2], acc1[3], a0, a1, a2, a3, b0, b1, sfa, sfb);
                    }
                }
            }
            __syncwarp();
        }
    }

    __syncthreads();
    const int t0_lo = tid_in_grp * 2;
    smem.s_out[warp][group_id][t0_lo]         = acc0[0];
    smem.s_out[warp][group_id][t0_lo + 1]     = acc0[1];
    smem.s_out[warp][group_id + 8][t0_lo]     = acc0[2];
    smem.s_out[warp][group_id + 8][t0_lo + 1] = acc0[3];
    if constexpr (W_MAX == 16) {
        if (W > 8) {
            smem.s_out[warp][group_id][8 + t0_lo]         = acc1[0];
            smem.s_out[warp][group_id][8 + t0_lo + 1]     = acc1[1];
            smem.s_out[warp][group_id + 8][8 + t0_lo]     = acc1[2];
            smem.s_out[warp][group_id + 8][8 + t0_lo + 1] = acc1[3];
        }
    }
    __syncthreads();

    const int total_out = 16 * W;
    if (tid < total_out) {
        const int t = tid >> 4;
        const int r = tid & 15;
        const int g_row = row0 + r;
        if (g_row < N) {
            const float v = (smem.s_out[0][r][t] + smem.s_out[1][r][t])
                          + (smem.s_out[2][r][t] + smem.s_out[3][r][t])
                          + (smem.s_out[4][r][t] + smem.s_out[5][r][t])
                          + (smem.s_out[6][r][t] + smem.s_out[7][r][t]);
            const int64_t out_i = (static_cast<int64_t>(t) * y_slot_stride + ks_id) * N + g_row;
            if (out_f32) {
                reinterpret_cast<float*>(y_out)[out_i] = v;
            } else {
                reinterpret_cast<__nv_bfloat16*>(y_out)[out_i] = __float2bfloat16(v);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) gemv_mxfp8_w8_kernel(
    const uint8_t* __restrict__ x_q,
    const uint8_t* __restrict__ x_s,
    const uint8_t* __restrict__ w_q,
    const uint8_t* __restrict__ w_s,
    void* __restrict__ y_out,
    int W, int N, int K, int out_f32,
    int k_splits, int y_slot_stride,
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ extra_w,
    __nv_bfloat16* __restrict__ extra_out,
    int extra_n
) {
    gemv_mxfp8_w_impl<8>(x_q, x_s, w_q, w_s, y_out, W, N, K, out_f32, k_splits, y_slot_stride, x_bf16, extra_w, extra_out, extra_n);
}

extern "C" __global__ void __launch_bounds__(256, 4) gemv_mxfp8_w16_kernel(
    const uint8_t* __restrict__ x_q,
    const uint8_t* __restrict__ x_s,
    const uint8_t* __restrict__ w_q,
    const uint8_t* __restrict__ w_s,
    void* __restrict__ y_out,
    int W, int N, int K, int out_f32,
    int k_splits, int y_slot_stride,
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ extra_w,
    __nv_bfloat16* __restrict__ extra_out,
    int extra_n
) {
    gemv_mxfp8_w_impl<16>(x_q, x_s, w_q, w_s, y_out, W, N, K, out_f32, k_splits, y_slot_stride, x_bf16, extra_w, extra_out, extra_n);
}

// ============================================================================
// Phase 4B Kernel 12C: 257-CTA Single-Read BF16 Router GEMM (W=1..16, [257, 2048])!
// 257 CTAs (100% of RTX 5090!), 1 row/CTA, 128 threads = 16 cols/thread = 1 LDG.256 ONCE!
// Grid: (N, 1, 1) = (257, 1, 1), Block: (128, 1, 1) -> 32 regs, 100% occupancy!
// ============================================================================
extern "C" __global__ void __launch_bounds__(128, 8) qwen4_router_gemm_bf16_w_kernel(
    const __nv_bfloat16* __restrict__ x_in,       // [W, 2048] BF16
    const __nv_bfloat16* __restrict__ w_bf16,     // [N=257, 2048] BF16
    float* __restrict__ logits_out,               // [W, 257] FP32
    int W, int N, int K
) {
    const int row  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x); // 0..127 -> 16 cols/thread = 1 LDG.256!
    const int warp = tid >> 5;                      // 0..3
    const int lane = tid & 31;
    if (row >= N) return;

    // Preload 100% of this row's weights (16 BF16s = 32 B/thread) BEFORE pdl_wait()!
    const __nv_bfloat16* wr = w_bf16 + static_cast<int64_t>(row) * K + tid * 16;
    const u64x4_t wv = ldg256_nc(wr);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);

    pdl_wait();
    pdl_launch_dependents();

    __shared__ float s_w[16][4];

    for (int t = 0; t < W; ++t) {
        const __nv_bfloat16* xp = x_in + static_cast<int64_t>(t) * K + tid * 16;
        const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(xp));
        const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
        const __nv_bfloat162* x2a = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const __nv_bfloat162* x2b = reinterpret_cast<const __nv_bfloat162*>(&x1);
        float s = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 wf = __bfloat1622float2(w2[i]);
            const float2 xf = __bfloat1622float2(x2a[i]);
            s = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, s));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 wf = __bfloat1622float2(w2[4 + i]);
            const float2 xf = __bfloat1622float2(x2b[i]);
            s = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, s));
        }
        const float acc = warp_reduce_sum(s);
        if (lane == 0) s_w[t][warp] = acc;
    }
    __syncthreads();
    if (tid < W) {
        logits_out[static_cast<int64_t>(tid) * N + row] =
            (s_w[tid][0] + s_w[tid][1]) + (s_w[tid][2] + s_w[tid][3]);
    }
}

// ============================================================================
// Phase 4B Kernel 13A-Fused: 8-Warp Parallel Router Top-8 + Shared Gate + Union (-40 nodes!)
// ALL 8 tokens (t = 0..7) run in 100% PARALLEL across the 8 warps with ZERO barriers!
// Exact FP32 softmax + deterministic lowest-ID top-8 + unique expert compaction (~1.8 us!)
// Grid: (1, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 2) qwen4_router_topk8_and_union_kernel(
    const float* __restrict__ router_logits,      // [W, 257] FP32
    int* __restrict__ topk_ids,                   // [W, 8]
    float* __restrict__ topk_weights,             // [W, 8]
    float* __restrict__ shared_gate_out,          // [W]
    int* __restrict__ unique_experts,             // [256]
    uint16_t* __restrict__ expert_tok_mask,       // [256]
    int8_t* __restrict__ expert_slot_map,         // [256, 16]
    int* __restrict__ n_uniq_out,                 // [1]
    int W                                         // 1..16
) {
    pdl_wait();
    pdl_launch_dependents();

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                      // 0..7 -> 1 warp per token in parallel!
    const int lane = tid & 31;                      // 0..31 -> 8 experts/lane = 256 experts!

    __shared__ uint32_t s_mask[256];
    __shared__ int8_t   s_slot[256][16];
    __shared__ uint32_t s_scan[8];

    s_mask[tid] = 0u;
    #pragma unroll
    for (int t = 0; t < 16; ++t) s_slot[tid][t] = -1;
    __syncthreads();

    // Process up to 8 tokens in 100% parallel across the 8 warps (2 passes max for W=9..16!)
    for (int t = warp; t < W; t += 8) {
        const float* logits = router_logits + static_cast<int64_t>(t) * 257;
        float vals[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = __ldg(logits + lane * 8 + i);
            vals[i] = isfinite(v) ? v : -1e30f;
        }

        // 1. Warp-only exact max
        float mx = fmaxf(fmaxf(fmaxf(vals[0], vals[1]), fmaxf(vals[2], vals[3])),
                         fmaxf(fmaxf(vals[4], vals[5]), fmaxf(vals[6], vals[7])));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
        }

        // 2. Warp-only exact exp & sum
        float lsum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            vals[i] = expf(vals[i] - mx);
            lsum += vals[i];
        }
        const float tot_sum = warp_reduce_sum(lsum);
        const float inv_sum = (tot_sum > 0.0f && isfinite(tot_sum)) ? (1.0f / tot_sum) : 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) vals[i] = (inv_sum > 0.0f) ? (vals[i] * inv_sum) : (1.0f / 256.0f);

        if (lane == 0) {
            const float sh_l = __ldg(logits + 256);
            shared_gate_out[t] = isfinite(sh_l) ? (1.0f / (1.0f + expf(-sh_l))) : 0.5f;
        }

        // 3. Warp-only exact deterministic top-8 (lowest-ID tie-break, strictly distinct < 256!)
        float best_v = 0.0f;
        int   best_i = lane;
        float sum_top8 = 0.0f;
        for (int k = 0; k < 8; ++k) {
            float lv = -2.0f;
            int   li = 256;
            const int base_e = lane * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (vals[i] > lv) { // ascending base_e+i => strict '>' keeps lowest ID on tie!
                    lv = vals[i];
                    li = base_e + i;
                }
            }
            warp_argmax_tie_lo(lv, li);
            if (li >= 256) {
                li = k;
                lv = 0.125f;
            }
            if (lane == k) {
                best_v = lv;
                best_i = li;
            }
            sum_top8 += lv;
            // Mask out winner in owning lane
            if ((li >> 3) == lane) {
                vals[li & 7] = -2.0f;
            }
        }

        if (lane < 8) {
            const float inv_top8 = (sum_top8 > 0.0f && isfinite(sum_top8)) ? (1.0f / sum_top8) : 0.125f;
            topk_ids[static_cast<int64_t>(t) * 8 + lane] = best_i;
            topk_weights[static_cast<int64_t>(t) * 8 + lane] = __bfloat162float(__float2bfloat16(best_v * inv_top8));
            atomicOr(&s_mask[best_i], 1u << t);
            s_slot[best_i][t] = static_cast<int8_t>(lane);
        }
    }
    __syncthreads();

    const uint32_t m = s_mask[tid];
    const uint32_t active = (m != 0u) ? 1u : 0u;
    uint32_t wi = active;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, wi, off);
        if (lane >= off) wi += up;
    }
    const uint32_t we = wi - active;
    if (lane == 31) s_scan[warp] = wi;
    __syncthreads();
    if (tid == 0) {
        uint32_t run = 0u;
        for (int w = 0; w < 8; ++w) {
            const uint32_t v = s_scan[w];
            s_scan[w] = run;
            run += v;
        }
        n_uniq_out[0] = static_cast<int>(run);
    }
    __syncthreads();

    if (active) {
        const int u = static_cast<int>(s_scan[warp] + we);
        unique_experts[u]  = tid;
        expert_tok_mask[u] = static_cast<uint16_t>(m & 0xFFFFu);
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            expert_slot_map[u * 16 + t] = s_slot[tid][t];
        }
    }
}

// ============================================================================
// Phase 4 Kernel 13: Persistent Balanced Grid=680 Union NVFP4 MoE + VE#256 (W=2..16!)
// ============================================================================
// 13A: Build unique active expert union from topk_ids[W, 8] in SMEM (< 1.5 us!)
// Grid: (1, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256) qwen4_moe_build_union_kernel(
    const int* __restrict__ topk_ids,             // [W, 8]
    int* __restrict__ unique_experts,             // [256]
    uint16_t* __restrict__ expert_tok_mask,       // [256] (bit t = token t routes to expert u)
    int8_t* __restrict__ expert_slot_map,         // [256, 16] (slot 0..7 for token t)
    int* __restrict__ n_uniq_out,                 // [1]
    int W                                         // 1..16
) {
    pdl_wait();
    pdl_launch_dependents();

    const int tid = static_cast<int>(threadIdx.x); // 0..255 -> 1 thread per expert ID!
    __shared__ uint32_t s_mask[256];
    __shared__ int8_t   s_slot[256][16];
    __shared__ uint32_t s_scan[8];

    s_mask[tid] = 0u;
    for (int t = 0; t < W; ++t) s_slot[tid][t] = -1;
    __syncthreads();

    const int total = W * 8;
    if (tid < total) {
        const int t = tid >> 3;
        const int k = tid & 7;
        const int e = topk_ids[tid];
        if (static_cast<unsigned>(e) < 256u) {
            atomicOr(&s_mask[e], 1u << t);
            s_slot[e][t] = static_cast<int8_t>(k);
        }
    }
    __syncthreads();

    const uint32_t m = s_mask[tid];
    const uint32_t active = (m != 0u) ? 1u : 0u;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    uint32_t wi = active;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, wi, off);
        if (lane >= off) wi += up;
    }
    const uint32_t we = wi - active;
    if (lane == 31) s_scan[warp] = wi;
    __syncthreads();
    if (tid == 0) {
        uint32_t run = 0u;
        for (int w = 0; w < 8; ++w) {
            const uint32_t v = s_scan[w];
            s_scan[w] = run;
            run += v;
        }
        n_uniq_out[0] = static_cast<int>(run);
    }
    __syncthreads();

    if (active) {
        const int u = static_cast<int>(s_scan[warp] + we);
        unique_experts[u]  = tid;
        expert_tok_mask[u] = static_cast<uint16_t>(m & 0xFFFFu);
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            expert_slot_map[u * 16 + t] = s_slot[tid][t];
        }
    }
}

__device__ __forceinline__ void mma_m16n8k16_f16(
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

__device__ __forceinline__ void bf16x4_to_scaled_f16x2(
    const __nv_bfloat162* __restrict__ p,
    uint32_t& b0,
    uint32_t& b1
) {
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(p));
    const __nv_bfloat162 v0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    const __nv_bfloat162 v1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    const float2 f0 = __bfloat1622float2(v0);
    const float2 f1 = __bfloat1622float2(v1);
    const __half2 h0 = __floats2half2_rn(f0.x * MOE_SX_INV, f0.y * MOE_SX_INV);
    const __half2 h1 = __floats2half2_rn(f1.x * MOE_SX_INV, f1.y * MOE_SX_INV);
    b0 = *reinterpret_cast<const uint32_t*>(&h0);
    b1 = *reinterpret_cast<const uint32_t*>(&h1);
}

// 13B: Decode-Once HMMA m16n8k16 Persistent Union w13+SwiGLU (ModelOpt NVFP4 + VE#256!)
//   - Work items: (E_uniq + 1) * 64 (VE #256 FIRST -> zero tail straggler!)
//   - Each CTA owns 1 group of 16 rows (rows 0..7 = gate, rows 8..15 = up) in ONE m16n8k16 HMMA!
//   - 8 warps split K=2048 (256 cols/warp = 4 lanes x 64 cols = ONE LDG.256/lane for gate + ONE for up!)
//   - Decodes E2M1 / E4M3 weights ONCE into FP16 registers and multiplies ALL active tokens in msk!
//   - ZERO s_x SMEM (only 8 KiB reduction SMEM -> 4 CTAs/SM = 680 resident CTAs, 0 spills!)
//   - Width-invariant (W=1 == W=4 == W=8 == W=16 bit-exact!)
extern "C" __global__ void __launch_bounds__(256, 4) qwen4_moe_w13_union_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ x_in,       // [W, 2048]
    const int* __restrict__ unique_experts,       // [256]
    const uint16_t* __restrict__ expert_tok_mask, // [256]
    const int8_t* __restrict__ expert_slot_map,   // [256, 16]
    const int* __restrict__ n_uniq_ptr,           // [1]
    const uint8_t* __restrict__ w13_q_pair,       // [256, 64, 16, 1024] E2M1
    const uint8_t* __restrict__ w13_s_pair,       // [256, 64, 16, 128]  E4M3 per-16
    const float* __restrict__ s2_gate,            // [256]
    const float* __restrict__ s2_up,              // [256]
    const void* __restrict__ shared_w13_data,     // MXFP8: [64, 16, 2048] u8; BF16: [64, 16, 2048] bf16
    const uint8_t* __restrict__ shared_w13_scale, // MXFP8: [64, 16, 64] UE8M0; BF16: nullptr
    int shared_is_mxfp8,
    __nv_bfloat16* __restrict__ h_mid,            // [W, 9, 512] pre-scaled __half (act * MOE_SX_INV)
    int W                                         // 1..16
) {
    pdl_wait();
    pdl_launch_dependents();

    const int tid        = static_cast<int>(threadIdx.x); // 0..255
    const int warp       = tid >> 5;                      // 0..7 -> 256 cols of K=2048!
    const int lane       = tid & 31;                      // 0..31
    const int group_id   = lane >> 2;                     // 0..7 -> row / token slot
    const int tid_in_grp = lane & 3;                      // 0..3 -> 64 cols within warp's 256 cols!
    const int col_base   = warp * 256 + tid_in_grp * 64;
    const int e_uniq     = n_uniq_ptr[0];
    const int total_items = (e_uniq + 1) * 64;
    const __nv_bfloat162* x_in2 = reinterpret_cast<const __nv_bfloat162*>(x_in);
    __half* h_mid_f16 = reinterpret_cast<__half*>(h_mid);

    // 8 KiB SMEM for deterministic 8-warp K-reduction (supports up to 16 active tokens!)
    __shared__ float s_out[8][16][16];
    constexpr float VE_F16_BOOST   = 256.0f;
    constexpr float VE_F16_UNBOOST = (1.0f / 256.0f) * MOE_SX_SCALE;

    for (int item = static_cast<int>(blockIdx.x); item < total_items; item += static_cast<int>(gridDim.x)) {
        const int u_raw = item >> 6; // 0 == VE #256 FIRST, 1..e_uniq == routed!
        const int grp   = item & 63; // 0..63

        int n_act = 0;
        uint64_t tok_packed = 0ull; // 16 x 4-bit token IDs -> 0 bytes stack!
        float g_outer = VE_F16_UNBOOST;
        float u_outer = VE_F16_UNBOOST;
        int u_idx = -1;

        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        if (u_raw > 0) {
            u_idx = u_raw - 1;
            const int e = unique_experts[u_idx];
            unsigned msk = static_cast<unsigned>(expert_tok_mask[u_idx]);
            if (msk == 0u) continue;
            while (msk) {
                const int t = __ffs(msk) - 1;
                msk &= msk - 1u;
                tok_packed |= static_cast<uint64_t>(t & 15) << (n_act * 4);
                n_act++;
            }
            const int t0 = (group_id < n_act) ? static_cast<int>((tok_packed >> (group_id * 4)) & 15u) : -1;
            const int t1 = (n_act > 8 && (8 + group_id) < n_act)
                ? static_cast<int>((tok_packed >> ((8 + group_id) * 4)) & 15u) : -1;
            const __nv_bfloat162* xp0 = (t0 >= 0) ? (x_in2 + static_cast<int64_t>(t0) * 1024 + (col_base >> 1)) : nullptr;
            const __nv_bfloat162* xp1 = (t1 >= 0) ? (x_in2 + static_cast<int64_t>(t1) * 1024 + (col_base >> 1)) : nullptr;

            // ONE LDG.256/lane for gate + ONE LDG.256/lane for up -> 100% coalesced 128B cache lines!
            const int64_t g_row = (static_cast<int64_t>(e) * 64 + grp) * 16 + group_id;
            const int64_t u_row = g_row + 8;
            const u64x4_t gq = ldg256_nc(w13_q_pair + g_row * 1024 + (col_base >> 1));
            const u64x4_t uq = ldg256_nc(w13_q_pair + u_row * 1024 + (col_base >> 1));
            const uint32_t gs_u32 = *reinterpret_cast<const uint32_t*>(w13_s_pair + g_row * 128 + (col_base >> 4));
            const uint32_t us_u32 = *reinterpret_cast<const uint32_t*>(w13_s_pair + u_row * 128 + (col_base >> 4));
            const __half2 gs01 = e4m3x2_to_f16x2(static_cast<uint16_t>(gs_u32 & 0xFFFFu));
            const __half2 gs23 = e4m3x2_to_f16x2(static_cast<uint16_t>(gs_u32 >> 16));
            const __half2 us01 = e4m3x2_to_f16x2(static_cast<uint16_t>(us_u32 & 0xFFFFu));
            const __half2 us23 = e4m3x2_to_f16x2(static_cast<uint16_t>(us_u32 >> 16));
            g_outer = __ldg(s2_gate + e) * MOE_SX_SCALE;
            u_outer = __ldg(s2_up + e) * MOE_SX_SCALE;

            const uint64_t gq_arr[4] = {gq.a, gq.b, gq.c, gq.d};
            const uint64_t uq_arr[4] = {uq.a, uq.b, uq.c, uq.d};
            const __half2 gs_arr[4] = {
                __low2half2(gs01), __high2half2(gs01), __low2half2(gs23), __high2half2(gs23)
            };
            const __half2 us_arr[4] = {
                __low2half2(us01), __high2half2(us01), __low2half2(us23), __high2half2(us23)
            };

            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint64_t gv = gq_arr[p];
                const uint64_t uv = uq_arr[p];
                const __half2 gsc = gs_arr[p];
                const __half2 usc = us_arr[p];
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    __half2 g0, g1, u0, u1;
                    e2m1x4_to_f16x2x2(static_cast<uint16_t>(gv >> (sub * 16)), g0, g1);
                    e2m1x4_to_f16x2x2(static_cast<uint16_t>(uv >> (sub * 16)), u0, u1);
                    g0 = __hmul2(g0, gsc); g1 = __hmul2(g1, gsc);
                    u0 = __hmul2(u0, usc); u1 = __hmul2(u1, usc);
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&g0);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&u0);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&g1);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&u1);

                    uint32_t b0 = 0u, b1 = 0u;
                    const int xoff = p * 8 + sub * 2;
                    if (xp0 != nullptr) bf16x4_to_scaled_f16x2(xp0 + xoff, b0, b1);
                    mma_m16n8k16_f16(acc0[0], acc0[1], acc0[2], acc0[3], a0, a1, a2, a3, b0, b1);

                    if (n_act > 8) {
                        uint32_t b2 = 0u, b3 = 0u;
                        if (xp1 != nullptr) bf16x4_to_scaled_f16x2(xp1 + xoff, b2, b3);
                        mma_m16n8k16_f16(acc1[0], acc1[1], acc1[2], acc1[3], a0, a1, a2, a3, b2, b3);
                    }
                }
            }
        } else {
            // Virtual Expert #256 (shared_expert): ALL W tokens active!
            n_act = W;
            tok_packed = 0xFEDCBA9876543210ull;
            const __nv_bfloat162* xp0 = (group_id < W) ? (x_in2 + static_cast<int64_t>(group_id) * 1024 + (col_base >> 1)) : nullptr;
            const __nv_bfloat162* xp1 = (W > 8 && (8 + group_id) < W) ? (x_in2 + static_cast<int64_t>(8 + group_id) * 1024 + (col_base >> 1)) : nullptr;
            const int64_t g_row = static_cast<int64_t>(grp) * 16 + group_id;
            const int64_t u_row = g_row + 8;

            if (shared_is_mxfp8) {
                const uint8_t* wq = reinterpret_cast<const uint8_t*>(shared_w13_data);
                const int blk0 = col_base >> 5; // 2 blocks of 32 cols per lane!
                const u64x4_t gw0 = ldg256_nc(wq + g_row * 2048 + col_base);
                const u64x4_t gw1 = ldg256_nc(wq + g_row * 2048 + col_base + 32);
                const u64x4_t uw0 = ldg256_nc(wq + u_row * 2048 + col_base);
                const u64x4_t uw1 = ldg256_nc(wq + u_row * 2048 + col_base + 32);
                const __half2 gsc_arr[2] = {
                    __float2half2_rn(ue8m0_to_f32(__ldg(shared_w13_scale + g_row * 64 + blk0))     * VE_F16_BOOST),
                    __float2half2_rn(ue8m0_to_f32(__ldg(shared_w13_scale + g_row * 64 + blk0 + 1)) * VE_F16_BOOST)
                };
                const __half2 usc_arr[2] = {
                    __float2half2_rn(ue8m0_to_f32(__ldg(shared_w13_scale + u_row * 64 + blk0))     * VE_F16_BOOST),
                    __float2half2_rn(ue8m0_to_f32(__ldg(shared_w13_scale + u_row * 64 + blk0 + 1)) * VE_F16_BOOST)
                };
                const uint64_t gw_q[8] = {gw0.a, gw0.b, gw0.c, gw0.d, gw1.a, gw1.b, gw1.c, gw1.d};
                const uint64_t uw_q[8] = {uw0.a, uw0.b, uw0.c, uw0.d, uw1.a, uw1.b, uw1.c, uw1.d};

                #pragma unroll
                for (int q8 = 0; q8 < 8; ++q8) {
                    const __half2 gsc = gsc_arr[q8 >> 2];
                    const __half2 usc = usc_arr[q8 >> 2];
                    const uint64_t g64 = gw_q[q8];
                    const uint64_t u64 = uw_q[q8];
                    #pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const uint32_t g32 = static_cast<uint32_t>(g64 >> (sub * 32));
                        const uint32_t u32 = static_cast<uint32_t>(u64 >> (sub * 32));
                        __half2 g0 = __hmul2(e4m3x2_to_f16x2(static_cast<uint16_t>(g32 & 0xFFFFu)), gsc);
                        __half2 g1 = __hmul2(e4m3x2_to_f16x2(static_cast<uint16_t>(g32 >> 16)),     gsc);
                        __half2 u0 = __hmul2(e4m3x2_to_f16x2(static_cast<uint16_t>(u32 & 0xFFFFu)), usc);
                        __half2 u1 = __hmul2(e4m3x2_to_f16x2(static_cast<uint16_t>(u32 >> 16)),     usc);
                        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&g0);
                        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&u0);
                        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&g1);
                        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&u1);

                        uint32_t b0 = 0u, b1 = 0u;
                        const int xoff = q8 * 4 + sub * 2;
                        if (xp0 != nullptr) bf16x4_to_scaled_f16x2(xp0 + xoff, b0, b1);
                        mma_m16n8k16_f16(acc0[0], acc0[1], acc0[2], acc0[3], a0, a1, a2, a3, b0, b1);

                        if (W > 8) {
                            uint32_t b2 = 0u, b3 = 0u;
                            if (xp1 != nullptr) bf16x4_to_scaled_f16x2(xp1 + xoff, b2, b3);
                            mma_m16n8k16_f16(acc1[0], acc1[1], acc1[2], acc1[3], a0, a1, a2, a3, b2, b3);
                        }
                    }
                }
            } else {
                g_outer = MOE_SX_SCALE;
                u_outer = MOE_SX_SCALE;
                const __nv_bfloat162* wb2 = reinterpret_cast<const __nv_bfloat162*>(shared_w13_data);
                const __nv_bfloat162* gp  = wb2 + g_row * 1024 + (col_base >> 1);
                const __nv_bfloat162* up  = wb2 + u_row * 1024 + (col_base >> 1);
                #pragma unroll
                for (int step = 0; step < 16; ++step) {
                    const int xoff = step * 2;
                    const uint2 gr = __ldg(reinterpret_cast<const uint2*>(gp + xoff));
                    const uint2 ur = __ldg(reinterpret_cast<const uint2*>(up + xoff));
                    const float2 gf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gr.x));
                    const float2 gf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gr.y));
                    const float2 uf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ur.x));
                    const float2 uf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ur.y));
                    const __half2 g0 = __floats2half2_rn(gf0.x, gf0.y);
                    const __half2 g1 = __floats2half2_rn(gf1.x, gf1.y);
                    const __half2 u0 = __floats2half2_rn(uf0.x, uf0.y);
                    const __half2 u1 = __floats2half2_rn(uf1.x, uf1.y);
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&g0);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&u0);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&g1);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&u1);

                    uint32_t b0 = 0u, b1 = 0u;
                    if (xp0 != nullptr) bf16x4_to_scaled_f16x2(xp0 + xoff, b0, b1);
                    mma_m16n8k16_f16(acc0[0], acc0[1], acc0[2], acc0[3], a0, a1, a2, a3, b0, b1);

                    if (W > 8) {
                        uint32_t b2 = 0u, b3 = 0u;
                        if (xp1 != nullptr) bf16x4_to_scaled_f16x2(xp1 + xoff, b2, b3);
                        mma_m16n8k16_f16(acc1[0], acc1[1], acc1[2], acc1[3], a0, a1, a2, a3, b2, b3);
                    }
                }
            }
        }

        // Deterministic 8-warp K-reduction across s_out[0..7][row 0..15][k_tok 0..n_act-1]
        const int tl0 = tid_in_grp * 2;
        s_out[warp][group_id][tl0]         = acc0[0];
        s_out[warp][group_id][tl0 + 1]     = acc0[1];
        s_out[warp][group_id + 8][tl0]     = acc0[2];
        s_out[warp][group_id + 8][tl0 + 1] = acc0[3];
        if (n_act > 8) {
            s_out[warp][group_id][8 + tl0]         = acc1[0];
            s_out[warp][group_id][8 + tl0 + 1]     = acc1[1];
            s_out[warp][group_id + 8][8 + tl0]     = acc1[2];
            s_out[warp][group_id + 8][8 + tl0 + 1] = acc1[3];
        }
        __syncthreads();

        const int total_out = 8 * n_act;
        if (tid < total_out) {
            const int kt = tid >> 3; // 0..n_act-1
            const int r  = tid & 7;  // 0..7 (gate = r, up = r + 8)
            const float gv = ((s_out[0][r][kt] + s_out[1][r][kt]) + (s_out[2][r][kt] + s_out[3][r][kt])
                           +  (s_out[4][r][kt] + s_out[5][r][kt]) + (s_out[6][r][kt] + s_out[7][r][kt])) * g_outer;
            const float uv = ((s_out[0][r + 8][kt] + s_out[1][r + 8][kt]) + (s_out[2][r + 8][kt] + s_out[3][r + 8][kt])
                           +  (s_out[4][r + 8][kt] + s_out[5][r + 8][kt]) + (s_out[6][r + 8][kt] + s_out[7][r + 8][kt])) * u_outer;
            const int t    = static_cast<int>((tok_packed >> (kt * 4)) & 15u);
            const int slot = (u_idx >= 0) ? static_cast<int>(expert_slot_map[u_idx * 16 + t]) : 8;
            const float act_bf = __bfloat162float(__float2bfloat16(silu_f32(gv) * uv));
            h_mid_f16[(static_cast<int64_t>(t) * 9 + slot) * 512 + grp * 8 + r] =
                __float2half_rn(act_bf * MOE_SX_INV);
        }
        __syncthreads();
    }
}

// 13C: Decode-Once HMMA m16n8k16 Persistent Union w2 (4 Warp-Pairs = 64 Rows/CTA, 4 KiB SMEM!)
//   - Consumes pre-scaled __half h_mid directly via single 64-bit __ldg (ZERO conversions!)
//   - VE #256 scheduled FIRST (u_raw == 0) -> zero tail straggler!
//   - 4 warp-pairs/CTA (2 warps split K=512 per 16 rows -> ONE LDG.256/lane per row_lo & row_hi!)
//   - Only 4 KiB SMEM -> 4 CTAs/SM = 680 resident CTAs, 0 spills, width-invariant W=1..16!
extern "C" __global__ void __launch_bounds__(256, 4) qwen4_moe_w2_union_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ h_mid,      // [W, 9, 512] pre-scaled __half (x * MOE_SX_INV)!
    const int* __restrict__ unique_experts,       // [256]
    const uint16_t* __restrict__ expert_tok_mask, // [256]
    const int8_t* __restrict__ expert_slot_map,   // [256, 16]
    const int* __restrict__ n_uniq_ptr,           // [1]
    const float* __restrict__ topk_weights,       // [W, 8]
    const float* __restrict__ shared_gate,        // [W]
    const uint8_t* __restrict__ w2_q,             // [256, 2048, 256] E2M1
    const uint8_t* __restrict__ w2_s,             // [256, 2048, 32]  E4M3 per-16
    const float* __restrict__ s2_down,            // [256]
    const void* __restrict__ shared_w2_data,      // MXFP8: [2048, 512] u8; BF16: [2048, 512] bf16
    const uint8_t* __restrict__ shared_w2_scale,  // MXFP8: [2048, 16] UE8M0; BF16: nullptr
    int shared_is_mxfp8,
    __nv_bfloat16* __restrict__ y9_out,           // [W, 9, 2048]
    int W                                         // 1..16
) {
    pdl_wait();
    pdl_launch_dependents();

    const int tid        = static_cast<int>(threadIdx.x); // 0..255
    const int warp       = tid >> 5;                      // 0..7
    const int pair       = warp >> 1;                     // 0..3 -> 4 x 16 = 64 rows/CTA!
    const int wk         = warp & 1;                      // 0..1 -> splits K=512 (256 cols/warp!)
    const int lane       = tid & 31;                      // 0..31
    const int group_id   = lane >> 2;                     // 0..7
    const int tid_in_grp = lane & 3;                      // 0..3 -> 64 cols/lane!
    const int col_base   = wk * 256 + tid_in_grp * 64;
    const int e_uniq     = n_uniq_ptr[0];
    const int total_items = (e_uniq + 1) * 32;
    const __half* h_mid_f16 = reinterpret_cast<const __half*>(h_mid);

    // Only 4 KiB SMEM: wk==1 stores its 16x16 partial into s_w2[pair], wk==0 sums & writes y9_out!
    __shared__ float s_w2[4][16][16];
    constexpr float VE_F16_BOOST   = 256.0f;
    constexpr float VE_F16_UNBOOST = (1.0f / 256.0f) * MOE_SX_SCALE;

    for (int item = static_cast<int>(blockIdx.x); item < total_items; item += static_cast<int>(gridDim.x)) {
        const int u_raw = item >> 5; // 0 == VE #256 FIRST, 1..e_uniq == routed!
        const int rblk  = item & 31; // 0..31 -> rows rblk*64 .. rblk*64+63
        const int row_base = rblk * 64 + pair * 16;

        int n_act = 0;
        uint64_t tok_packed  = 0ull; // 16 x 4-bit token IDs -> 0 bytes stack!
        uint64_t slot_packed = 0ull; // 16 x 4-bit slot IDs  -> 0 bytes stack!
        float s2_scale = VE_F16_UNBOOST;
        int u_idx = -1;

        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        if (u_raw > 0) {
            u_idx = u_raw - 1;
            const int e = unique_experts[u_idx];
            unsigned msk = static_cast<unsigned>(expert_tok_mask[u_idx]);
            if (msk == 0u) continue;
            while (msk) {
                const int t = __ffs(msk) - 1;
                msk &= msk - 1u;
                const int sl = static_cast<int>(expert_slot_map[u_idx * 16 + t]);
                tok_packed  |= static_cast<uint64_t>(t & 15)  << (n_act * 4);
                slot_packed |= static_cast<uint64_t>(sl & 15) << (n_act * 4);
                n_act++;
            }
            const int t0  = (group_id < n_act) ? static_cast<int>((tok_packed >> (group_id * 4)) & 15u) : -1;
            const int sl0 = (group_id < n_act) ? static_cast<int>((slot_packed >> (group_id * 4)) & 15u) : 0;
            const int t1  = (n_act > 8 && (8 + group_id) < n_act)
                ? static_cast<int>((tok_packed >> ((8 + group_id) * 4)) & 15u) : -1;
            const int sl1 = (n_act > 8 && (8 + group_id) < n_act)
                ? static_cast<int>((slot_packed >> ((8 + group_id) * 4)) & 15u) : 0;
            const __half* hp0 = (t0 >= 0)
                ? (h_mid_f16 + (static_cast<int64_t>(t0) * 9 + sl0) * 512 + col_base)
                : nullptr;
            const __half* hp1 = (t1 >= 0)
                ? (h_mid_f16 + (static_cast<int64_t>(t1) * 9 + sl1) * 512 + col_base)
                : nullptr;

            const int64_t er0 = static_cast<int64_t>(e) * 2048 + row_base + group_id;
            const int64_t er1 = er0 + 8;
            const u64x4_t q0 = ldg256_nc(w2_q + er0 * 256 + (col_base >> 1));
            const u64x4_t q1 = ldg256_nc(w2_q + er1 * 256 + (col_base >> 1));
            const uint32_t sc0_u32 = *reinterpret_cast<const uint32_t*>(w2_s + er0 * 32 + (col_base >> 4));
            const uint32_t sc1_u32 = *reinterpret_cast<const uint32_t*>(w2_s + er1 * 32 + (col_base >> 4));
            const __half2 s0_01 = e4m3x2_to_f16x2(static_cast<uint16_t>(sc0_u32 & 0xFFFFu));
            const __half2 s0_23 = e4m3x2_to_f16x2(static_cast<uint16_t>(sc0_u32 >> 16));
            const __half2 s1_01 = e4m3x2_to_f16x2(static_cast<uint16_t>(sc1_u32 & 0xFFFFu));
            const __half2 s1_23 = e4m3x2_to_f16x2(static_cast<uint16_t>(sc1_u32 >> 16));
            s2_scale = __ldg(s2_down + e) * MOE_SX_SCALE;

            const uint64_t q0_arr[4] = {q0.a, q0.b, q0.c, q0.d};
            const uint64_t q1_arr[4] = {q1.a, q1.b, q1.c, q1.d};
            const __half2 s0_arr[4] = {
                __low2half2(s0_01), __high2half2(s0_01), __low2half2(s0_23), __high2half2(s0_23)
            };
            const __half2 s1_arr[4] = {
                __low2half2(s1_01), __high2half2(s1_01), __low2half2(s1_23), __high2half2(s1_23)
            };

            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint64_t v0 = q0_arr[p];
                const uint64_t v1 = q1_arr[p];
                const __half2 sc0 = s0_arr[p];
                const __half2 sc1 = s1_arr[p];
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    __half2 w0a, w0b, w1a, w1b;
                    e2m1x4_to_f16x2x2(static_cast<uint16_t>(v0 >> (sub * 16)), w0a, w0b);
                    e2m1x4_to_f16x2x2(static_cast<uint16_t>(v1 >> (sub * 16)), w1a, w1b);
                    w0a = __hmul2(w0a, sc0); w0b = __hmul2(w0b, sc0);
                    w1a = __hmul2(w1a, sc1); w1b = __hmul2(w1b, sc1);
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&w0a);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&w1a);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&w0b);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&w1b);

                    const int hoff = p * 16 + sub * 4;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (hp0 != nullptr) {
                        const uint2 hv = __ldg(reinterpret_cast<const uint2*>(hp0 + hoff));
                        b0 = hv.x; b1 = hv.y;
                    }
                    mma_m16n8k16_f16(acc0[0], acc0[1], acc0[2], acc0[3], a0, a1, a2, a3, b0, b1);

                    if (n_act > 8) {
                        uint32_t b2 = 0u, b3 = 0u;
                        if (hp1 != nullptr) {
                            const uint2 hv = __ldg(reinterpret_cast<const uint2*>(hp1 + hoff));
                            b2 = hv.x; b3 = hv.y;
                        }
                        mma_m16n8k16_f16(acc1[0], acc1[1], acc1[2], acc1[3], a0, a1, a2, a3, b2, b3);
                    }
                }
            }
        } else {
            // Virtual Expert #256 (shared_expert.down_proj): ALL W tokens active!
            n_act = W;
            tok_packed  = 0xFEDCBA9876543210ull;
            slot_packed = 0x8888888888888888ull;
            const __half* hp0 = (group_id < W)
                ? (h_mid_f16 + (static_cast<int64_t>(group_id) * 9 + 8) * 512 + col_base)
                : nullptr;
            const __half* hp1 = (W > 8 && (8 + group_id) < W)
                ? (h_mid_f16 + (static_cast<int64_t>(8 + group_id) * 9 + 8) * 512 + col_base)
                : nullptr;
            const int64_t r0 = row_base + group_id;
            const int64_t r1 = r0 + 8;

            if (shared_is_mxfp8) {
                const uint8_t* wq = reinterpret_cast<const uint8_t*>(shared_w2_data);
                const int blk0 = col_base >> 5;
                const u64x4_t w0a = ldg256_nc(wq + r0 * 512 + col_base);
                const u64x4_t w0b = ldg256_nc(wq + r0 * 512 + col_base + 32);
                const u64x4_t w1a = ldg256_nc(wq + r1 * 512 + col_base);
                const u64x4_t w1b = ldg256_nc(wq + r1 * 512 + col_base + 32);
                const __half2 sc0_arr[2] = {
                    __float2half2_rn(ue8m0_to_f32(__ldg(shared_w2_scale + r0 * 16 + blk0))     * VE_F16_BOOST),
                    __float2half2_rn(ue8m0_to_f32(__ldg(shared_w2_scale + r0 * 16 + blk0 + 1)) * VE_F16_BOOST)
                };
                const __half2 sc1_arr[2] = {
                    __float2half2_rn(ue8m0_to_f32(__ldg(shared_w2_scale + r1 * 16 + blk0))     * VE_F16_BOOST),
                    __float2half2_rn(ue8m0_to_f32(__ldg(shared_w2_scale + r1 * 16 + blk0 + 1)) * VE_F16_BOOST)
                };
                const uint64_t q0_arr[8] = {w0a.a, w0a.b, w0a.c, w0a.d, w0b.a, w0b.b, w0b.c, w0b.d};
                const uint64_t q1_arr[8] = {w1a.a, w1a.b, w1a.c, w1a.d, w1b.a, w1b.b, w1b.c, w1b.d};

                #pragma unroll
                for (int q8 = 0; q8 < 8; ++q8) {
                    const __half2 sc0 = sc0_arr[q8 >> 2];
                    const __half2 sc1 = sc1_arr[q8 >> 2];
                    const uint64_t v0 = q0_arr[q8];
                    const uint64_t v1 = q1_arr[q8];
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

                        const int hoff = q8 * 8 + sub * 4;
                        uint32_t b0 = 0u, b1 = 0u;
                        if (hp0 != nullptr) {
                            const uint2 hv = __ldg(reinterpret_cast<const uint2*>(hp0 + hoff));
                            b0 = hv.x; b1 = hv.y;
                        }
                        mma_m16n8k16_f16(acc0[0], acc0[1], acc0[2], acc0[3], a0, a1, a2, a3, b0, b1);

                        if (W > 8) {
                            uint32_t b2 = 0u, b3 = 0u;
                            if (hp1 != nullptr) {
                                const uint2 hv = __ldg(reinterpret_cast<const uint2*>(hp1 + hoff));
                                b2 = hv.x; b3 = hv.y;
                            }
                            mma_m16n8k16_f16(acc1[0], acc1[1], acc1[2], acc1[3], a0, a1, a2, a3, b2, b3);
                        }
                    }
                }
            } else {
                s2_scale = MOE_SX_SCALE;
                const __nv_bfloat162* wb2 = reinterpret_cast<const __nv_bfloat162*>(shared_w2_data);
                const __nv_bfloat162* p0  = wb2 + r0 * 256 + (col_base >> 1);
                const __nv_bfloat162* p1  = wb2 + r1 * 256 + (col_base >> 1);
                #pragma unroll
                for (int step = 0; step < 16; ++step) {
                    const uint2 r0v = __ldg(reinterpret_cast<const uint2*>(p0 + step * 2));
                    const uint2 r1v = __ldg(reinterpret_cast<const uint2*>(p1 + step * 2));
                    const float2 f0a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0v.x));
                    const float2 f0b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0v.y));
                    const float2 f1a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1v.x));
                    const float2 f1b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1v.y));
                    const __half2 h0a = __floats2half2_rn(f0a.x, f0a.y);
                    const __half2 h0b = __floats2half2_rn(f0b.x, f0b.y);
                    const __half2 h1a = __floats2half2_rn(f1a.x, f1a.y);
                    const __half2 h1b = __floats2half2_rn(f1b.x, f1b.y);
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&h0a);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&h1a);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&h0b);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&h1b);

                    const int hoff = step * 4;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (hp0 != nullptr) {
                        const uint2 hv = __ldg(reinterpret_cast<const uint2*>(hp0 + hoff));
                        b0 = hv.x; b1 = hv.y;
                    }
                    mma_m16n8k16_f16(acc0[0], acc0[1], acc0[2], acc0[3], a0, a1, a2, a3, b0, b1);

                    if (W > 8) {
                        uint32_t b2 = 0u, b3 = 0u;
                        if (hp1 != nullptr) {
                            const uint2 hv = __ldg(reinterpret_cast<const uint2*>(hp1 + hoff));
                            b2 = hv.x; b3 = hv.y;
                        }
                        mma_m16n8k16_f16(acc1[0], acc1[1], acc1[2], acc1[3], a0, a1, a2, a3, b2, b3);
                    }
                }
            }
        }

        // 2-warp reduction in 4 KiB SMEM: wk==1 writes partial, wk==0 sums & stores directly to y9_out!
        const int tl0 = tid_in_grp * 2;
        if (wk == 1) {
            s_w2[pair][group_id][tl0]         = acc0[0];
            s_w2[pair][group_id][tl0 + 1]     = acc0[1];
            s_w2[pair][group_id + 8][tl0]     = acc0[2];
            s_w2[pair][group_id + 8][tl0 + 1] = acc0[3];
            if (n_act > 8) {
                s_w2[pair][group_id][8 + tl0]         = acc1[0];
                s_w2[pair][group_id][8 + tl0 + 1]     = acc1[1];
                s_w2[pair][group_id + 8][8 + tl0]     = acc1[2];
                s_w2[pair][group_id + 8][8 + tl0 + 1] = acc1[3];
            }
        }
        __syncthreads();

        if (wk == 0) {
            auto store_col = [&](int kt, float v_lo, float v_hi) {
                if (kt < n_act) {
                    const int t    = static_cast<int>((tok_packed >> (kt * 4)) & 15u);
                    const int slot = static_cast<int>((slot_packed >> (kt * 4)) & 15u);
                    const float gw = (u_idx >= 0) ? topk_weights[t * 8 + slot] : shared_gate[t];
                    const float sc = s2_scale * gw;
                    const int64_t base = (static_cast<int64_t>(t) * 9 + slot) * 2048 + row_base + group_id;
                    y9_out[base]     = __float2bfloat16((v_lo + s_w2[pair][group_id][kt])     * sc);
                    y9_out[base + 8] = __float2bfloat16((v_hi + s_w2[pair][group_id + 8][kt]) * sc);
                }
            };
            store_col(tl0,     acc0[0], acc0[2]);
            store_col(tl0 + 1, acc0[1], acc0[3]);
            if (n_act > 8) {
                store_col(8 + tl0,     acc1[0], acc1[2]);
                store_col(8 + tl0 + 1, acc1[1], acc1[3]);
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Wave 2 Kernel 13R-A: BF16 HMMA Split-K=4 Router GEMM (`[W, 2048] x [257, 2048]^T`)
//   - Grid: (17, 4, 1) = 68 CTAs, Block: (256, 1, 1)
//   - 8 warps/CTA x 64 cols/warp = 512 cols/CTA -> 4 HMMA m16n8k16 per warp!
//   - Writes part_logits[4][W][257] in L2 (2x smaller reduction in topk8_union!)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 4) qwen4_router_gemm_bf16_w_splitk_kernel(
    const __nv_bfloat16* __restrict__ x_in,       // [W, 2048] BF16
    const __nv_bfloat16* __restrict__ w_bf16,     // [N=257, 2048] BF16
    float* part_logits_out,                       // [4, W, 257] FP32 scratch
    int32_t* tile_done,                           // [17] I32 zero-init scratch (self-resetting!)
    float* __restrict__ logits_out,               // [W, 257] FP32 final output!
    int W, int N, int K
) {
    const int tile_m     = static_cast<int>(blockIdx.x);
    const int row0       = tile_m * 16;
    const int ks_id      = static_cast<int>(blockIdx.y); // 0..3
    const int tid        = static_cast<int>(threadIdx.x); // 0..255
    const int warp       = tid >> 5;                      // 0..7
    const int lane       = tid & 31;
    const int group_id   = lane >> 2;                     // 0..7
    const int tid_in_grp = lane & 3;                      // 0..3
    if (row0 >= N) return;

    const int k_chunk = K >> 2; // 512 for K=2048
    const int k_base  = ks_id * k_chunk + warp * 64;
    const int r_lo    = row0 + group_id;
    const int r_hi    = r_lo + 8;

    const uint2* wp_lo = (r_lo < N) ? reinterpret_cast<const uint2*>(w_bf16 + static_cast<int64_t>(r_lo) * K + k_base) : nullptr;
    const uint2* wp_hi = (r_hi < N) ? reinterpret_cast<const uint2*>(w_bf16 + static_cast<int64_t>(r_hi) * K + k_base) : nullptr;
    // Preload first half (cols 0..31) BEFORE pdl_wait()!
    uint2 w_lo0 = {0u, 0u}, w_lo1 = {0u, 0u}, w_hi0 = {0u, 0u}, w_hi1 = {0u, 0u};
    if (wp_lo != nullptr) {
        w_lo0 = __ldg(wp_lo + tid_in_grp);
        w_lo1 = __ldg(wp_lo + 4 + tid_in_grp);
    }
    if (wp_hi != nullptr) {
        w_hi0 = __ldg(wp_hi + tid_in_grp);
        w_hi1 = __ldg(wp_hi + 4 + tid_in_grp);
    }

    pdl_wait();
    pdl_launch_dependents();

    const uint2* xp0 = (group_id < W) ? reinterpret_cast<const uint2*>(x_in + static_cast<int64_t>(group_id) * K + k_base) : nullptr;
    const uint2* xp1 = (W > 8 && (8 + group_id) < W)
        ? reinterpret_cast<const uint2*>(x_in + static_cast<int64_t>(8 + group_id) * K + k_base) : nullptr;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    auto step_mma = [&](const uint2& wl, const uint2& wh, int q4_off) {
        uint32_t b0 = 0u, b1 = 0u;
        if (xp0 != nullptr) { const uint2 v = __ldg(xp0 + q4_off + tid_in_grp); b0 = v.x; b1 = v.y; }
        mma_m16n8k16_bf16_inline(acc0[0], acc0[1], acc0[2], acc0[3], wl.x, wh.x, wl.y, wh.y, b0, b1);
        if (W > 8) {
            uint32_t b2 = 0u, b3 = 0u;
            if (xp1 != nullptr) { const uint2 v = __ldg(xp1 + q4_off + tid_in_grp); b2 = v.x; b3 = v.y; }
            mma_m16n8k16_bf16_inline(acc1[0], acc1[1], acc1[2], acc1[3], wl.x, wh.x, wl.y, wh.y, b2, b3);
        }
    };
    uint2 w_lo2 = {0u, 0u}, w_lo3 = {0u, 0u}, w_hi2 = {0u, 0u}, w_hi3 = {0u, 0u};
    if (wp_lo != nullptr) {
        w_lo2 = __ldg(wp_lo + 8 + tid_in_grp);
        w_lo3 = __ldg(wp_lo + 12 + tid_in_grp);
    }
    if (wp_hi != nullptr) {
        w_hi2 = __ldg(wp_hi + 8 + tid_in_grp);
        w_hi3 = __ldg(wp_hi + 12 + tid_in_grp);
    }
    step_mma(w_lo0, w_hi0, 0);
    step_mma(w_lo1, w_hi1, 4);
    step_mma(w_lo2, w_hi2, 8);
    step_mma(w_lo3, w_hi3, 12);

    __shared__ float s_out[8][16][16];
    __shared__ int s_is_last;
    const int t0_lo = tid_in_grp * 2;
    s_out[warp][group_id][t0_lo]         = acc0[0];
    s_out[warp][group_id][t0_lo + 1]     = acc0[1];
    s_out[warp][group_id + 8][t0_lo]     = acc0[2];
    s_out[warp][group_id + 8][t0_lo + 1] = acc0[3];
    if (W > 8) {
        s_out[warp][group_id][8 + t0_lo]         = acc1[0];
        s_out[warp][group_id][8 + t0_lo + 1]     = acc1[1];
        s_out[warp][group_id + 8][8 + t0_lo]     = acc1[2];
        s_out[warp][group_id + 8][8 + t0_lo + 1] = acc1[3];
    }
    __syncthreads();

    const int total_out = 16 * W;
    if (tid < total_out) {
        const int t = tid >> 4;
        const int r = tid & 15;
        const int g_row = row0 + r;
        if (g_row < N) {
            const float v = (s_out[0][r][t] + s_out[1][r][t]) + (s_out[2][r][t] + s_out[3][r][t])
                          + (s_out[4][r][t] + s_out[5][r][t]) + (s_out[6][r][t] + s_out[7][r][t]);
            part_logits_out[(static_cast<int64_t>(t) * N + g_row) * 4 + ks_id] = v;
        }
    }
    __syncthreads();
    if (tid == 0) {
        int prev;
        asm volatile(
            "atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n"
            : "=r"(prev)
            : "l"(&tile_done[tile_m])
            : "memory"
        );
        s_is_last = (prev == 3) ? 1 : 0;
    }
    __syncthreads();
    if (s_is_last) {
        if (tid < total_out) {
            const int t = tid >> 4;
            const int r = tid & 15;
            const int g_row = row0 + r;
            if (g_row < N) {
                const float* bp = part_logits_out + (static_cast<int64_t>(t) * N + g_row) * 4;
                const float4 p = *reinterpret_cast<const float4*>(bp);
                logits_out[static_cast<int64_t>(t) * N + g_row] = (p.x + p.y) + (p.z + p.w);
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
// Wave 3 Kernel 13R-FUSED: Single-Launch HMMA Split-K=4 Router + Top-8 + Union!
//   - Eliminates 40 qwen4_router_topk8_and_union launches (-40 graph nodes, -0.10 ms!)
//   - Last of the 17 row-tiles (tile_done[17] == 16) immediately executes exact
//     softmax + Top-8 + expert union directly from L2-hot logits_out[W, 257]!
// Grid: (17, 4, 1) = 68 CTAs, Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 4) qwen4_router_gemm_topk8_union_w_kernel(
    const __nv_bfloat16* __restrict__ x_in,       // [W, 2048] BF16
    const __nv_bfloat16* __restrict__ w_bf16,     // [N=257, 2048] BF16
    float* part_logits_out,                       // [W, 257, 4] FP32 scratch
    int32_t* tile_done,                           // [18] self-resetting I32 counters ([0..16] tiles, [17] all-tiles!)
    float* logits_out,                            // [W, 257] FP32
    int* __restrict__ topk_ids,                   // [W, 8]
    float* __restrict__ topk_weights,             // [W, 8]
    float* __restrict__ shared_gate_out,          // [W]
    int* __restrict__ unique_experts,             // [256]
    uint16_t* __restrict__ expert_tok_mask,       // [256]
    int8_t* __restrict__ expert_slot_map,         // [256, 16]
    int* __restrict__ n_uniq_out,                 // [1]
    int W, int N, int K
) {
    const int tile_m     = static_cast<int>(blockIdx.x);
    const int num_tiles  = static_cast<int>(gridDim.x); // 17
    const int row0       = tile_m * 16;
    const int ks_id      = static_cast<int>(blockIdx.y); // 0..3
    const int tid        = static_cast<int>(threadIdx.x); // 0..255
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int group_id   = lane >> 2;
    const int tid_in_grp = lane & 3;
    if (row0 >= N) return;

    const int k_chunk = K >> 2; // 512 for K=2048
    const int k_base  = ks_id * k_chunk + warp * 64;
    const int r_lo    = row0 + group_id;
    const int r_hi    = r_lo + 8;

    const uint2* wp_lo = (r_lo < N) ? reinterpret_cast<const uint2*>(w_bf16 + static_cast<int64_t>(r_lo) * K + k_base) : nullptr;
    const uint2* wp_hi = (r_hi < N) ? reinterpret_cast<const uint2*>(w_bf16 + static_cast<int64_t>(r_hi) * K + k_base) : nullptr;
    uint2 w_lo0 = {0u, 0u}, w_lo1 = {0u, 0u}, w_hi0 = {0u, 0u}, w_hi1 = {0u, 0u};
    if (wp_lo != nullptr) {
        w_lo0 = __ldg(wp_lo + tid_in_grp);
        w_lo1 = __ldg(wp_lo + 4 + tid_in_grp);
    }
    if (wp_hi != nullptr) {
        w_hi0 = __ldg(wp_hi + tid_in_grp);
        w_hi1 = __ldg(wp_hi + 4 + tid_in_grp);
    }

    pdl_wait();
    pdl_launch_dependents();

    const uint2* xp0 = (group_id < W) ? reinterpret_cast<const uint2*>(x_in + static_cast<int64_t>(group_id) * K + k_base) : nullptr;
    const uint2* xp1 = (W > 8 && (8 + group_id) < W)
        ? reinterpret_cast<const uint2*>(x_in + static_cast<int64_t>(8 + group_id) * K + k_base) : nullptr;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    auto step_mma = [&](const uint2& wl, const uint2& wh, int q4_off) {
        uint32_t b0 = 0u, b1 = 0u;
        if (xp0 != nullptr) { const uint2 v = __ldg(xp0 + q4_off + tid_in_grp); b0 = v.x; b1 = v.y; }
        mma_m16n8k16_bf16_inline(acc0[0], acc0[1], acc0[2], acc0[3], wl.x, wh.x, wl.y, wh.y, b0, b1);
        if (W > 8) {
            uint32_t b2 = 0u, b3 = 0u;
            if (xp1 != nullptr) { const uint2 v = __ldg(xp1 + q4_off + tid_in_grp); b2 = v.x; b3 = v.y; }
            mma_m16n8k16_bf16_inline(acc1[0], acc1[1], acc1[2], acc1[3], wl.x, wh.x, wl.y, wh.y, b2, b3);
        }
    };
    uint2 w_lo2 = {0u, 0u}, w_lo3 = {0u, 0u}, w_hi2 = {0u, 0u}, w_hi3 = {0u, 0u};
    if (wp_lo != nullptr) {
        w_lo2 = __ldg(wp_lo + 8 + tid_in_grp);
        w_lo3 = __ldg(wp_lo + 12 + tid_in_grp);
    }
    if (wp_hi != nullptr) {
        w_hi2 = __ldg(wp_hi + 8 + tid_in_grp);
        w_hi3 = __ldg(wp_hi + 12 + tid_in_grp);
    }
    step_mma(w_lo0, w_hi0, 0);
    step_mma(w_lo1, w_hi1, 4);
    step_mma(w_lo2, w_hi2, 8);
    step_mma(w_lo3, w_hi3, 12);

    union RouterFusedSmem {
        float s_out[8][16][16]; // 8,192 B
        struct {
            uint32_t s_mask[256];     // 1,024 B
            int8_t   s_slot[256][16]; // 4,096 B
            uint32_t s_scan[8];       //    32 B
        } u;
    };
    __shared__ RouterFusedSmem sm;
    __shared__ int s_is_last;
    __shared__ int s_is_final;

    const int t0_lo = tid_in_grp * 2;
    sm.s_out[warp][group_id][t0_lo]         = acc0[0];
    sm.s_out[warp][group_id][t0_lo + 1]     = acc0[1];
    sm.s_out[warp][group_id + 8][t0_lo]     = acc0[2];
    sm.s_out[warp][group_id + 8][t0_lo + 1] = acc0[3];
    if (W > 8) {
        sm.s_out[warp][group_id][8 + t0_lo]         = acc1[0];
        sm.s_out[warp][group_id][8 + t0_lo + 1]     = acc1[1];
        sm.s_out[warp][group_id + 8][8 + t0_lo]     = acc1[2];
        sm.s_out[warp][group_id + 8][8 + t0_lo + 1] = acc1[3];
    }
    __syncthreads();

    const int total_out = 16 * W;
    if (tid < total_out) {
        const int t = tid >> 4;
        const int r = tid & 15;
        const int g_row = row0 + r;
        if (g_row < N) {
            const float v = (sm.s_out[0][r][t] + sm.s_out[1][r][t]) + (sm.s_out[2][r][t] + sm.s_out[3][r][t])
                          + (sm.s_out[4][r][t] + sm.s_out[5][r][t]) + (sm.s_out[6][r][t] + sm.s_out[7][r][t]);
            part_logits_out[(static_cast<int64_t>(t) * N + g_row) * 4 + ks_id] = v;
        }
        __threadfence();
    }
    __syncthreads();
    if (tid == 0) {
        int prev;
        asm volatile(
            "atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n"
            : "=r"(prev)
            : "l"(&tile_done[tile_m])
            : "memory"
        );
        s_is_last = (prev == 3) ? 1 : 0;
        s_is_final = 0;
    }
    __syncthreads();

    if (s_is_last) {
        if (tid < total_out) {
            const int t = tid >> 4;
            const int r = tid & 15;
            const int g_row = row0 + r;
            if (g_row < N) {
                const float* bp = part_logits_out + (static_cast<int64_t>(t) * N + g_row) * 4;
                float4 p;
                asm volatile(
                    "ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                    : "=f"(p.x), "=f"(p.y), "=f"(p.z), "=f"(p.w)
                    : "l"(bp)
                );
                logits_out[static_cast<int64_t>(t) * N + g_row] = (p.x + p.y) + (p.z + p.w);
            }
            __threadfence();
        }
        __syncthreads();
        if (tid == 0) {
            asm volatile(
                "st.release.gpu.global.s32 [%0], 0;\n"
                :
                : "l"(&tile_done[tile_m])
                : "memory"
            );
            int prev_all;
            asm volatile(
                "atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n"
                : "=r"(prev_all)
                : "l"(&tile_done[num_tiles])
                : "memory"
            );
            s_is_final = (prev_all == num_tiles - 1) ? 1 : 0;
        }
    }
    __syncthreads();

    if (s_is_final) {
        auto ld_cg_f32 = [](const float* p) -> float {
            float v;
            asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(p));
            return v;
        };
        sm.u.s_mask[tid] = 0u;
        #pragma unroll
        for (int t = 0; t < 16; ++t) sm.u.s_slot[tid][t] = -1;
        __syncthreads();

        for (int t = warp; t < W; t += 8) {
            const float* base = logits_out + static_cast<int64_t>(t) * N;
            float vals[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float v = ld_cg_f32(base + lane * 8 + i);
                vals[i] = isfinite(v) ? v : -1e30f;
            }
            float mx = fmaxf(fmaxf(fmaxf(vals[0], vals[1]), fmaxf(vals[2], vals[3])),
                             fmaxf(fmaxf(vals[4], vals[5]), fmaxf(vals[6], vals[7])));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
            }
            float lsum = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                vals[i] = expf(vals[i] - mx);
                lsum += vals[i];
            }
            const float tot_sum = warp_reduce_sum(lsum);
            const float inv_sum = (tot_sum > 0.0f && isfinite(tot_sum)) ? (1.0f / tot_sum) : 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) vals[i] = (inv_sum > 0.0f) ? (vals[i] * inv_sum) : (1.0f / 256.0f);

            if (lane == 0) {
                const float sh_l = ld_cg_f32(base + 256);
                shared_gate_out[t] = isfinite(sh_l) ? (1.0f / (1.0f + expf(-sh_l))) : 0.5f;
            }

            float best_v = 0.0f;
            int   best_i = lane;
            float sum_top8 = 0.0f;
            for (int k = 0; k < 8; ++k) {
                float lv = -2.0f;
                int   li = 256;
                const int base_e = lane * 8;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (vals[i] > lv) {
                        lv = vals[i];
                        li = base_e + i;
                    }
                }
                warp_argmax_tie_lo(lv, li);
                if (li >= 256) {
                    li = k;
                    lv = 0.125f;
                }
                if (lane == k) {
                    best_v = lv;
                    best_i = li;
                }
                sum_top8 += lv;
                if ((li >> 3) == lane) {
                    vals[li & 7] = -2.0f;
                }
            }

            if (lane < 8) {
                const float inv_top8 = (sum_top8 > 0.0f && isfinite(sum_top8)) ? (1.0f / sum_top8) : 0.125f;
                topk_ids[static_cast<int64_t>(t) * 8 + lane] = best_i;
                topk_weights[static_cast<int64_t>(t) * 8 + lane] = __bfloat162float(__float2bfloat16(best_v * inv_top8));
                atomicOr(&sm.u.s_mask[best_i], 1u << t);
                sm.u.s_slot[best_i][t] = static_cast<int8_t>(lane);
            }
        }
        __syncthreads();

        const uint32_t m = sm.u.s_mask[tid];
        const uint32_t active = (m != 0u) ? 1u : 0u;
        uint32_t wi = active;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, wi, off);
            if (lane >= off) wi += up;
        }
        const uint32_t we = wi - active;
        if (lane == 31) sm.u.s_scan[warp] = wi;
        __syncthreads();
        if (tid == 0) {
            uint32_t run = 0u;
            for (int w = 0; w < 8; ++w) {
                const uint32_t v = sm.u.s_scan[w];
                sm.u.s_scan[w] = run;
                run += v;
            }
            n_uniq_out[0] = static_cast<int>(run);
        }
        __syncthreads();

        if (active) {
            const int u = static_cast<int>(sm.u.s_scan[warp] + we);
            unique_experts[u]  = tid;
            expert_tok_mask[u] = static_cast<uint16_t>(m & 0xFFFFu);
            #pragma unroll
            for (int t = 0; t < 16; ++t) {
                expert_slot_map[u * 16 + t] = sm.u.s_slot[tid][t];
            }
        }
        __syncthreads();
        if (tid == 0) {
            asm volatile(
                "st.release.gpu.global.s32 [%0], 0;\n"
                :
                : "l"(&tile_done[num_tiles])
                : "memory"
            );
        }
    }
}

// ============================================================================
// Wave 2 Kernel 13R-B: Split-K=4 Reduce + Top-8 + Union + Pre-Scale x_f16!
//   - Consumes [W, 257, 4] FP32 router partials emitted by qwen4_router_gemm_bf16_w_splitk_kernel
//   - Simultaneously converts x_in[W, 2048] BF16 -> x_scaled_f16[W, 2048] (* MOE_SX_INV)
// Grid: (1, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 2) qwen4_router_topk8_union_scale_kernel(
    const float* __restrict__ part_logits,        // [W, 257, 4] FP32
    const __nv_bfloat16* __restrict__ x_in,       // [W, 2048] BF16
    __half* __restrict__ x_scaled_f16,            // [W, 2048] __half (x * MOE_SX_INV)
    int* __restrict__ topk_ids,                   // [W, 8]
    float* __restrict__ topk_weights,             // [W, 8]
    float* __restrict__ shared_gate_out,          // [W]
    int* __restrict__ unique_experts,             // [256]
    uint16_t* __restrict__ expert_tok_mask,       // [256]
    int8_t* __restrict__ expert_slot_map,         // [256, 16]
    int* __restrict__ n_uniq_out,                 // [1]
    int W                                         // 1..16
) {
    pdl_wait();
    pdl_launch_dependents();

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // 1. Optional pre-scale x_in -> x_scaled_f16 (skipped when hc_up_mix already emitted it!)
    if (x_scaled_f16 != nullptr) {
        const int total_u4 = (W * 2048) >> 3;
        const uint4* x_src = reinterpret_cast<const uint4*>(x_in);
        uint4* x_dst = reinterpret_cast<uint4*>(x_scaled_f16);
        for (int idx = tid; idx < total_u4; idx += 256) {
            const uint4 raw = __ldg(x_src + idx);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            uint4 out;
            __half2* h2 = reinterpret_cast<__half2*>(&out);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(b2[i]);
                h2[i] = __floats2half2_rn(f.x * MOE_SX_INV, f.y * MOE_SX_INV);
            }
            x_dst[idx] = out;
        }
    }

    __shared__ uint32_t s_mask[256];
    __shared__ int8_t   s_slot[256][16];
    __shared__ uint32_t s_scan[8];

    s_mask[tid] = 0u;
    #pragma unroll
    for (int t = 0; t < 16; ++t) s_slot[tid][t] = -1;
    __syncthreads();

    for (int t = warp; t < W; t += 8) {
        const float* base = part_logits + static_cast<int64_t>(t) * 257 * 4;
        float vals[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = lane * 8 + i;
            const float4 p = *reinterpret_cast<const float4*>(base + e * 4);
            const float v = (p.x + p.y) + (p.z + p.w);
            vals[i] = isfinite(v) ? v : -1e30f;
        }

        float mx = fmaxf(fmaxf(fmaxf(vals[0], vals[1]), fmaxf(vals[2], vals[3])),
                         fmaxf(fmaxf(vals[4], vals[5]), fmaxf(vals[6], vals[7])));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
        }

        float lsum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            vals[i] = expf(vals[i] - mx);
            lsum += vals[i];
        }
        const float tot_sum = warp_reduce_sum(lsum);
        const float inv_sum = (tot_sum > 0.0f && isfinite(tot_sum)) ? (1.0f / tot_sum) : 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) vals[i] = (inv_sum > 0.0f) ? (vals[i] * inv_sum) : (1.0f / 256.0f);

        if (lane == 0) {
            const float4 g = *reinterpret_cast<const float4*>(base + 256 * 4);
            const float sh_l = (g.x + g.y) + (g.z + g.w);
            shared_gate_out[t] = isfinite(sh_l) ? (1.0f / (1.0f + expf(-sh_l))) : 0.5f;
        }

        float best_v = 0.0f;
        int   best_i = lane;
        float sum_top8 = 0.0f;
        for (int k = 0; k < 8; ++k) {
            float lv = -2.0f;
            int   li = 256;
            const int base_e = lane * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (vals[i] > lv) {
                    lv = vals[i];
                    li = base_e + i;
                }
            }
            warp_argmax_tie_lo(lv, li);
            if (li >= 256) {
                li = k;
                lv = 0.125f;
            }
            if (lane == k) {
                best_v = lv;
                best_i = li;
            }
            sum_top8 += lv;
            if ((li >> 3) == lane) {
                vals[li & 7] = -2.0f;
            }
        }

        if (lane < 8) {
            const float inv_top8 = (sum_top8 > 0.0f && isfinite(sum_top8)) ? (1.0f / sum_top8) : 0.125f;
            topk_ids[static_cast<int64_t>(t) * 8 + lane] = best_i;
            topk_weights[static_cast<int64_t>(t) * 8 + lane] = __bfloat162float(__float2bfloat16(best_v * inv_top8));
            atomicOr(&s_mask[best_i], 1u << t);
            s_slot[best_i][t] = static_cast<int8_t>(lane);
        }
    }
    __syncthreads();

    const uint32_t m = s_mask[tid];
    const uint32_t active = (m != 0u) ? 1u : 0u;
    uint32_t wi = active;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, wi, off);
        if (lane >= off) wi += up;
    }
    const uint32_t we = wi - active;
    if (lane == 31) s_scan[warp] = wi;
    __syncthreads();
    if (tid == 0) {
        uint32_t run = 0u;
        for (int w = 0; w < 8; ++w) {
            const uint32_t v = s_scan[w];
            s_scan[w] = run;
            run += v;
        }
        n_uniq_out[0] = static_cast<int>(run);
    }
    __syncthreads();

    if (active) {
        const int u = static_cast<int>(s_scan[warp] + we);
        unique_experts[u]  = tid;
        expert_tok_mask[u] = static_cast<uint16_t>(m & 0xFFFFu);
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            expert_slot_map[u * 16 + t] = s_slot[tid][t];
        }
    }
}

// ============================================================================
// Wave 2 Kernel 13B-W8: 2-Group K-Pipelined Double-Buffered Union w13 (W <= 8!)
//   - 2 warp-groups x 4 warps = 16 gate + 16 up rows/CTA (2x fewer items = 2080!)
//   - Consumes pre-scaled __half x_scaled_f16 via direct 64-bit __ldg (ZERO BF16 ALU!)
//   - Back-to-back 2-stage K-half LDG.256 (32 KiB/CTA in flight to HBM!)
//   - Double-buffered s_out[2][2][4][16][8] (16 KiB SMEM -> 4 CTAs/SM = 680 resident CTAs!)
//     -> ONLY 1 __syncthreads() per 2 groups (4x fewer barriers than Phase 4!)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 3) qwen4_moe_w13_union_nvfp4_w8_kernel(
    const __half* __restrict__ x_f16,             // [W, 2048] pre-scaled __half (x * MOE_SX_INV)
    const int* __restrict__ unique_experts,       // [256]
    const uint16_t* __restrict__ expert_tok_mask, // [256]
    const int8_t* __restrict__ expert_slot_map,   // [256, 16]
    const int* __restrict__ n_uniq_ptr,           // [1]
    const uint8_t* __restrict__ w13_q_pair,       // [256, 64, 16, 1024] E2M1
    const uint8_t* __restrict__ w13_s_pair,       // [256, 64, 16, 128]  E4M3 per-16
    const float* __restrict__ s2_gate,            // [256]
    const float* __restrict__ s2_up,              // [256]
    const void* __restrict__ shared_w13_data,     // MXFP8: [64, 16, 2048] u8; BF16: [64, 16, 2048] bf16
    const uint8_t* __restrict__ shared_w13_scale, // MXFP8: [64, 16, 64] UE8M0; BF16: nullptr
    int shared_is_mxfp8,
    __nv_bfloat16* __restrict__ h_mid,            // [W, 9, 512] pre-scaled __half
    int W                                         // 1..8
) {
    pdl_wait();
    pdl_launch_dependents();

    const int tid        = static_cast<int>(threadIdx.x); // 0..255
    const int warp       = tid >> 5;                      // 0..7
    const int wg         = warp >> 2;                     // 0..1 -> 2 groups of 16 rows/CTA!
    const int wk         = warp & 3;                      // 0..3 -> 512 cols/warp!
    const int lane       = tid & 31;
    const int group_id   = lane >> 2;                     // 0..7
    const int tid_in_grp = lane & 3;                      // 0..3
    const int col_w0     = wk * 512 + tid_in_grp * 64;    // kh=0 (64 cols)
    const int e_uniq     = n_uniq_ptr[0];
    const int total_items = (e_uniq + 1) * 32;            // 32 items/expert (2 groups/item!)
    __half* h_mid_f16    = reinterpret_cast<__half*>(h_mid);

    // 16 KiB double-buffered SMEM -> 4 CTAs/SM = 680 resident CTAs, 1 barrier/item!
    __shared__ float s_out[2][2][4][16][8];
    constexpr float VE_F16_BOOST   = 256.0f;
    constexpr float VE_F16_UNBOOST = (1.0f / 256.0f) * MOE_SX_SCALE;

    int buf = 0;
    for (int item = static_cast<int>(blockIdx.x); item < total_items; item += static_cast<int>(gridDim.x)) {
        const int u_raw = item >> 5;               // 0 == VE #256 FIRST, 1..e_uniq == routed!
        const int grp0  = (item & 31) * 2;         // even group 0..62
        const int grp   = grp0 + wg;               // this warp-group's grp (0..63)

        int n_act = 0;
        uint32_t tok_packed = 0u;                  // 8 x 4-bit token IDs!
        float g_outer = VE_F16_UNBOOST;
        float u_outer = VE_F16_UNBOOST;
        int u_idx = -1;

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        if (u_raw > 0) {
            u_idx = u_raw - 1;
            const int e = unique_experts[u_idx];
            unsigned msk = static_cast<unsigned>(expert_tok_mask[u_idx]);
            if (msk == 0u) continue;
            while (msk) {
                const int t = __ffs(msk) - 1;
                msk &= msk - 1u;
                tok_packed |= static_cast<uint32_t>(t & 15) << (n_act * 4);
                n_act++;
            }
            const int t0 = (group_id < n_act) ? static_cast<int>((tok_packed >> (group_id * 4)) & 15u) : -1;
            const __half* xp_base = (t0 >= 0) ? (x_f16 + static_cast<int64_t>(t0) * 2048 + col_w0) : nullptr;

            const int64_t g_row = (static_cast<int64_t>(e) * 64 + grp) * 16 + group_id;
            const int64_t u_row = g_row + 8;
            g_outer = __ldg(s2_gate + e) * MOE_SX_SCALE;
            u_outer = __ldg(s2_up + e) * MOE_SX_SCALE;

            // HMMA m16n8k16 with 2-stage kh=0/1 LDG.256 prefetch (3 CTAs/SM, 0 spills, 1,440 GB/s cold!)
            u64x4_t gq_cur = ldg256_nc(w13_q_pair + g_row * 1024 + (col_w0 >> 1));
            u64x4_t uq_cur = ldg256_nc(w13_q_pair + u_row * 1024 + (col_w0 >> 1));
            uint32_t gs_cur = *reinterpret_cast<const uint32_t*>(w13_s_pair + g_row * 128 + (col_w0 >> 4));
            uint32_t us_cur = *reinterpret_cast<const uint32_t*>(w13_s_pair + u_row * 128 + (col_w0 >> 4));
            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                u64x4_t gq_nxt = {0,0,0,0}, uq_nxt = {0,0,0,0};
                uint32_t gs_nxt = 0u, us_nxt = 0u;
                if (kh == 0) {
                    const int cb1 = col_w0 + 256;
                    gq_nxt = ldg256_nc(w13_q_pair + g_row * 1024 + (cb1 >> 1));
                    uq_nxt = ldg256_nc(w13_q_pair + u_row * 1024 + (cb1 >> 1));
                    gs_nxt = *reinterpret_cast<const uint32_t*>(w13_s_pair + g_row * 128 + (cb1 >> 4));
                    us_nxt = *reinterpret_cast<const uint32_t*>(w13_s_pair + u_row * 128 + (cb1 >> 4));
                }
                const __half* xp = xp_base ? (xp_base + kh * 256) : nullptr;
                const __half2 gs01 = e4m3x2_to_f16x2(static_cast<uint16_t>(gs_cur & 0xFFFFu));
                const __half2 gs23 = e4m3x2_to_f16x2(static_cast<uint16_t>(gs_cur >> 16));
                const __half2 us01 = e4m3x2_to_f16x2(static_cast<uint16_t>(us_cur & 0xFFFFu));
                const __half2 us23 = e4m3x2_to_f16x2(static_cast<uint16_t>(us_cur >> 16));
                const uint64_t gq_arr[4] = {gq_cur.a, gq_cur.b, gq_cur.c, gq_cur.d};
                const uint64_t uq_arr[4] = {uq_cur.a, uq_cur.b, uq_cur.c, uq_cur.d};
                const __half2 gs_arr[4] = {__low2half2(gs01), __high2half2(gs01), __low2half2(gs23), __high2half2(gs23)};
                const __half2 us_arr[4] = {__low2half2(us01), __high2half2(us01), __low2half2(us23), __high2half2(us23)};
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const uint64_t gv = gq_arr[p];
                    const uint64_t uv = uq_arr[p];
                    const __half2 gsc = gs_arr[p];
                    const __half2 usc = us_arr[p];
                    #pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        __half2 g0, g1, u0, u1;
                        e2m1x4_to_f16x2x2(static_cast<uint16_t>(gv >> (sub * 16)), g0, g1);
                        e2m1x4_to_f16x2x2(static_cast<uint16_t>(uv >> (sub * 16)), u0, u1);
                        g0 = __hmul2(g0, gsc); g1 = __hmul2(g1, gsc);
                        u0 = __hmul2(u0, usc); u1 = __hmul2(u1, usc);
                        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&g0);
                        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&u0);
                        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&g1);
                        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&u1);
                        uint32_t b0 = 0u, b1 = 0u;
                        if (xp != nullptr) {
                            const uint2 xv = __ldg(reinterpret_cast<const uint2*>(xp + p * 16 + sub * 4));
                            b0 = xv.x; b1 = xv.y;
                        }
                        mma_m16n8k16_f16(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, b0, b1);
                    }
                }
                gq_cur = gq_nxt; uq_cur = uq_nxt;
                gs_cur = gs_nxt; us_cur = us_nxt;
            }
        } else {
            // Virtual Expert #256 (shared_expert): ALL W <= 8 tokens active!
            n_act = W;
            tok_packed = 0x76543210u;
            const __half* xp_base = (group_id < W) ? (x_f16 + static_cast<int64_t>(group_id) * 2048) : nullptr;
            const int64_t g_row = static_cast<int64_t>(grp) * 16 + group_id;
            const int64_t u_row = g_row + 8;

            if (shared_is_mxfp8) {
                const uint8_t* wq = reinterpret_cast<const uint8_t*>(shared_w13_data);
                #pragma unroll 1
                for (int b32 = 0; b32 < 4; ++b32) {
                    const int cb = col_w0 + (b32 >> 1) * 256 + (b32 & 1) * 32;
                    const __half* xp = xp_base ? (xp_base + cb) : nullptr;
                    const int blk0 = cb >> 5;
                    const u64x4_t gw = ldg256_nc(wq + g_row * 2048 + cb);
                    const u64x4_t uw = ldg256_nc(wq + u_row * 2048 + cb);
                    const __half2 gsc = __float2half2_rn(ue8m0_to_f32(__ldg(shared_w13_scale + g_row * 64 + blk0)) * VE_F16_BOOST);
                    const __half2 usc = __float2half2_rn(ue8m0_to_f32(__ldg(shared_w13_scale + u_row * 64 + blk0)) * VE_F16_BOOST);
                    const uint64_t gw_q[4] = {gw.a, gw.b, gw.c, gw.d};
                    const uint64_t uw_q[4] = {uw.a, uw.b, uw.c, uw.d};
                    #pragma unroll
                    for (int q8 = 0; q8 < 4; ++q8) {
                        const uint64_t g64 = gw_q[q8];
                        const uint64_t u64 = uw_q[q8];
                        #pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            const uint32_t g32 = static_cast<uint32_t>(g64 >> (sub * 32));
                            const uint32_t u32 = static_cast<uint32_t>(u64 >> (sub * 32));
                            __half2 g0 = __hmul2(e4m3x2_to_f16x2(static_cast<uint16_t>(g32 & 0xFFFFu)), gsc);
                            __half2 g1 = __hmul2(e4m3x2_to_f16x2(static_cast<uint16_t>(g32 >> 16)),     gsc);
                            __half2 u0 = __hmul2(e4m3x2_to_f16x2(static_cast<uint16_t>(u32 & 0xFFFFu)), usc);
                            __half2 u1 = __hmul2(e4m3x2_to_f16x2(static_cast<uint16_t>(u32 >> 16)),     usc);
                            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&g0);
                            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&u0);
                            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&g1);
                            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&u1);
                            uint32_t b0 = 0u, b1 = 0u;
                            if (xp != nullptr) {
                                const uint2 xv = __ldg(reinterpret_cast<const uint2*>(xp + q8 * 8 + sub * 4));
                                b0 = xv.x; b1 = xv.y;
                            }
                            mma_m16n8k16_f16(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, b0, b1);
                        }
                    }
                }
            } else {
                g_outer = MOE_SX_SCALE;
                u_outer = MOE_SX_SCALE;
                const __nv_bfloat162* wb2 = reinterpret_cast<const __nv_bfloat162*>(shared_w13_data);
                #pragma unroll 1
                for (int kh = 0; kh < 2; ++kh) {
                    const int cb = col_w0 + kh * 256;
                    const __half* xp = xp_base ? (xp_base + cb) : nullptr;
                    const __nv_bfloat162* gp = wb2 + g_row * 1024 + (cb >> 1);
                    const __nv_bfloat162* up = wb2 + u_row * 1024 + (cb >> 1);
                    #pragma unroll
                    for (int step = 0; step < 16; ++step) {
                        const uint2 gr = __ldg(reinterpret_cast<const uint2*>(gp + step * 2));
                        const uint2 ur = __ldg(reinterpret_cast<const uint2*>(up + step * 2));
                        const float2 gf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gr.x));
                        const float2 gf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gr.y));
                        const float2 uf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ur.x));
                        const float2 uf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ur.y));
                        const __half2 g0 = __floats2half2_rn(gf0.x, gf0.y);
                        const __half2 g1 = __floats2half2_rn(gf1.x, gf1.y);
                        const __half2 u0 = __floats2half2_rn(uf0.x, uf0.y);
                        const __half2 u1 = __floats2half2_rn(uf1.x, uf1.y);
                        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&g0);
                        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&u0);
                        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&g1);
                        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&u1);
                        uint32_t b0 = 0u, b1 = 0u;
                        if (xp != nullptr) {
                            const uint2 xv = __ldg(reinterpret_cast<const uint2*>(xp + step * 4));
                            b0 = xv.x; b1 = xv.y;
                        }
                        mma_m16n8k16_f16(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, b0, b1);
                    }
                }
            }
        }

        // 4-warp K-reduction per group in double-buffered SMEM (ONLY 1 __syncthreads() per item!)
        const int tl0 = tid_in_grp * 2;
        s_out[buf][wg][wk][group_id][tl0]         = acc[0];
        s_out[buf][wg][wk][group_id][tl0 + 1]     = acc[1];
        s_out[buf][wg][wk][group_id + 8][tl0]     = acc[2];
        s_out[buf][wg][wk][group_id + 8][tl0 + 1] = acc[3];
        __syncthreads();

        const int total_out = 16 * n_act; // 2 groups x 8 rows x n_act tokens (<= 128 threads!)
        if (tid < total_out) {
            const int r    = tid & 7;         // 0..7
            const int wg_o = (tid >> 3) & 1;  // 0..1
            const int kt   = tid >> 4;        // 0..n_act-1
            const float gv = ((s_out[buf][wg_o][0][r][kt] + s_out[buf][wg_o][1][r][kt])
                            + (s_out[buf][wg_o][2][r][kt] + s_out[buf][wg_o][3][r][kt])) * g_outer;
            const float uv = ((s_out[buf][wg_o][0][r + 8][kt] + s_out[buf][wg_o][1][r + 8][kt])
                            + (s_out[buf][wg_o][2][r + 8][kt] + s_out[buf][wg_o][3][r + 8][kt])) * u_outer;
            const int t    = static_cast<int>((tok_packed >> (kt * 4)) & 15u);
            const int slot = (u_idx >= 0) ? static_cast<int>(expert_slot_map[u_idx * 16 + t]) : 8;
            const float act_bf = __bfloat162float(__float2bfloat16(silu_f32(gv) * uv));
            h_mid_f16[(static_cast<int64_t>(t) * 9 + slot) * 512 + (grp0 + wg_o) * 8 + r] =
                __float2half_rn(act_bf * MOE_SX_INV);
        }
        buf ^= 1;
    }
}

// ============================================================================
// Wave 2 Kernel 13C-W8: Double-Buffered Specialized Union w2 (W <= 8!)
//   - Drops acc1[4]/hp1/if(n_act>8) -> lower register pressure, zero spills!
//   - Double-buffered s_w2[2][4][16][8] (4 KiB SMEM -> 4 CTAs/SM, 1 barrier/item!)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 4) qwen4_moe_w2_union_nvfp4_w8_kernel(
    const __nv_bfloat16* __restrict__ h_mid,      // [W, 9, 512] pre-scaled __half
    const int* __restrict__ unique_experts,       // [256]
    const uint16_t* __restrict__ expert_tok_mask, // [256]
    const int8_t* __restrict__ expert_slot_map,   // [256, 16]
    const int* __restrict__ n_uniq_ptr,           // [1]
    const float* __restrict__ topk_weights,       // [W, 8]
    const float* __restrict__ shared_gate,        // [W]
    const uint8_t* __restrict__ w2_q,             // [256, 2048, 256] E2M1
    const uint8_t* __restrict__ w2_s,             // [256, 2048, 32]  E4M3 per-16
    const float* __restrict__ s2_down,            // [256]
    const void* __restrict__ shared_w2_data,      // MXFP8: [2048, 512] u8; BF16: [2048, 512] bf16
    const uint8_t* __restrict__ shared_w2_scale,  // MXFP8: [2048, 16] UE8M0; BF16: nullptr
    int shared_is_mxfp8,
    __nv_bfloat16* __restrict__ y9_out,           // [W, 9, 2048]
    int W                                         // 1..8
) {
    pdl_wait();
    pdl_launch_dependents();

    const int tid        = static_cast<int>(threadIdx.x); // 0..255
    const int warp       = tid >> 5;
    const int pair       = warp >> 1;                     // 0..3 -> 64 rows/CTA
    const int wk         = warp & 1;                      // 0..1 -> 256 cols/warp
    const int lane       = tid & 31;
    const int group_id   = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int col_base   = wk * 256 + tid_in_grp * 64;
    const int e_uniq     = n_uniq_ptr[0];
    const int total_items = (e_uniq + 1) * 32;
    const __half* h_mid_f16 = reinterpret_cast<const __half*>(h_mid);

    __shared__ float s_w2[2][4][16][8]; // 4 KiB double-buffered -> 1 barrier/item!
    constexpr float VE_F16_BOOST   = 256.0f;
    constexpr float VE_F16_UNBOOST = (1.0f / 256.0f) * MOE_SX_SCALE;

    int buf = 0;
    for (int item = static_cast<int>(blockIdx.x); item < total_items; item += static_cast<int>(gridDim.x)) {
        const int u_raw = item >> 5;
        const int rblk  = item & 31;
        const int row_base = rblk * 64 + pair * 16;

        int n_act = 0;
        uint32_t tok_packed  = 0u;
        uint32_t slot_packed = 0u;
        float s2_scale = VE_F16_UNBOOST;
        int u_idx = -1;

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        if (u_raw > 0) {
            u_idx = u_raw - 1;
            const int e = unique_experts[u_idx];
            unsigned msk = static_cast<unsigned>(expert_tok_mask[u_idx]);
            if (msk == 0u) continue;
            while (msk) {
                const int t = __ffs(msk) - 1;
                msk &= msk - 1u;
                const int sl = static_cast<int>(expert_slot_map[u_idx * 16 + t]);
                tok_packed  |= static_cast<uint32_t>(t & 15)  << (n_act * 4);
                slot_packed |= static_cast<uint32_t>(sl & 15) << (n_act * 4);
                n_act++;
            }
            const int t0  = (group_id < n_act) ? static_cast<int>((tok_packed >> (group_id * 4)) & 15u) : -1;
            const int sl0 = (group_id < n_act) ? static_cast<int>((slot_packed >> (group_id * 4)) & 15u) : 0;
            const __half* hp0 = (t0 >= 0)
                ? (h_mid_f16 + (static_cast<int64_t>(t0) * 9 + sl0) * 512 + col_base)
                : nullptr;

            const int64_t er0 = static_cast<int64_t>(e) * 2048 + row_base + group_id;
            const int64_t er1 = er0 + 8;
            const u64x4_t q0 = ldg256_nc(w2_q + er0 * 256 + (col_base >> 1));
            const u64x4_t q1 = ldg256_nc(w2_q + er1 * 256 + (col_base >> 1));
            const uint32_t sc0_u32 = *reinterpret_cast<const uint32_t*>(w2_s + er0 * 32 + (col_base >> 4));
            const uint32_t sc1_u32 = *reinterpret_cast<const uint32_t*>(w2_s + er1 * 32 + (col_base >> 4));
            const __half2 s0_01 = e4m3x2_to_f16x2(static_cast<uint16_t>(sc0_u32 & 0xFFFFu));
            const __half2 s0_23 = e4m3x2_to_f16x2(static_cast<uint16_t>(sc0_u32 >> 16));
            const __half2 s1_01 = e4m3x2_to_f16x2(static_cast<uint16_t>(sc1_u32 & 0xFFFFu));
            const __half2 s1_23 = e4m3x2_to_f16x2(static_cast<uint16_t>(sc1_u32 >> 16));
            s2_scale = __ldg(s2_down + e) * MOE_SX_SCALE;

            const uint64_t q0_arr[4] = {q0.a, q0.b, q0.c, q0.d};
            const uint64_t q1_arr[4] = {q1.a, q1.b, q1.c, q1.d};
            const __half2 s0_arr[4] = {__low2half2(s0_01), __high2half2(s0_01), __low2half2(s0_23), __high2half2(s0_23)};
            const __half2 s1_arr[4] = {__low2half2(s1_01), __high2half2(s1_01), __low2half2(s1_23), __high2half2(s1_23)};

            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint64_t v0 = q0_arr[p];
                const uint64_t v1 = q1_arr[p];
                const __half2 sc0 = s0_arr[p];
                const __half2 sc1 = s1_arr[p];
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    __half2 w0a, w0b, w1a, w1b;
                    e2m1x4_to_f16x2x2(static_cast<uint16_t>(v0 >> (sub * 16)), w0a, w0b);
                    e2m1x4_to_f16x2x2(static_cast<uint16_t>(v1 >> (sub * 16)), w1a, w1b);
                    w0a = __hmul2(w0a, sc0); w0b = __hmul2(w0b, sc0);
                    w1a = __hmul2(w1a, sc1); w1b = __hmul2(w1b, sc1);
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&w0a);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&w1a);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&w0b);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&w1b);
                    uint32_t b0 = 0u, b1 = 0u;
                    if (hp0 != nullptr) {
                        const uint2 hv = __ldg(reinterpret_cast<const uint2*>(hp0 + p * 16 + sub * 4));
                        b0 = hv.x; b1 = hv.y;
                    }
                    mma_m16n8k16_f16(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, b0, b1);
                }
            }
        } else {
            n_act = W;
            tok_packed  = 0x76543210u;
            slot_packed = 0x88888888u;
            const __half* hp0 = (group_id < W)
                ? (h_mid_f16 + (static_cast<int64_t>(group_id) * 9 + 8) * 512 + col_base)
                : nullptr;
            const int64_t r0 = row_base + group_id;
            const int64_t r1 = r0 + 8;

            if (shared_is_mxfp8) {
                const uint8_t* wq = reinterpret_cast<const uint8_t*>(shared_w2_data);
                const int blk0 = col_base >> 5;
                const u64x4_t w0a = ldg256_nc(wq + r0 * 512 + col_base);
                const u64x4_t w0b = ldg256_nc(wq + r0 * 512 + col_base + 32);
                const u64x4_t w1a = ldg256_nc(wq + r1 * 512 + col_base);
                const u64x4_t w1b = ldg256_nc(wq + r1 * 512 + col_base + 32);
                const __half2 sc0_arr[2] = {
                    __float2half2_rn(ue8m0_to_f32(__ldg(shared_w2_scale + r0 * 16 + blk0))     * VE_F16_BOOST),
                    __float2half2_rn(ue8m0_to_f32(__ldg(shared_w2_scale + r0 * 16 + blk0 + 1)) * VE_F16_BOOST)
                };
                const __half2 sc1_arr[2] = {
                    __float2half2_rn(ue8m0_to_f32(__ldg(shared_w2_scale + r1 * 16 + blk0))     * VE_F16_BOOST),
                    __float2half2_rn(ue8m0_to_f32(__ldg(shared_w2_scale + r1 * 16 + blk0 + 1)) * VE_F16_BOOST)
                };
                const uint64_t q0_arr[8] = {w0a.a, w0a.b, w0a.c, w0a.d, w0b.a, w0b.b, w0b.c, w0b.d};
                const uint64_t q1_arr[8] = {w1a.a, w1a.b, w1a.c, w1a.d, w1b.a, w1b.b, w1b.c, w1b.d};
                #pragma unroll
                for (int q8 = 0; q8 < 8; ++q8) {
                    const __half2 sc0 = sc0_arr[q8 >> 2];
                    const __half2 sc1 = sc1_arr[q8 >> 2];
                    const uint64_t v0 = q0_arr[q8];
                    const uint64_t v1 = q1_arr[q8];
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
                        if (hp0 != nullptr) {
                            const uint2 hv = __ldg(reinterpret_cast<const uint2*>(hp0 + q8 * 8 + sub * 4));
                            b0 = hv.x; b1 = hv.y;
                        }
                        mma_m16n8k16_f16(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, b0, b1);
                    }
                }
            } else {
                s2_scale = MOE_SX_SCALE;
                const __nv_bfloat162* wb2 = reinterpret_cast<const __nv_bfloat162*>(shared_w2_data);
                const __nv_bfloat162* p0  = wb2 + r0 * 256 + (col_base >> 1);
                const __nv_bfloat162* p1  = wb2 + r1 * 256 + (col_base >> 1);
                #pragma unroll
                for (int step = 0; step < 16; ++step) {
                    const uint2 r0v = __ldg(reinterpret_cast<const uint2*>(p0 + step * 2));
                    const uint2 r1v = __ldg(reinterpret_cast<const uint2*>(p1 + step * 2));
                    const float2 f0a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0v.x));
                    const float2 f0b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0v.y));
                    const float2 f1a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1v.x));
                    const float2 f1b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1v.y));
                    const __half2 h0a = __floats2half2_rn(f0a.x, f0a.y);
                    const __half2 h0b = __floats2half2_rn(f0b.x, f0b.y);
                    const __half2 h1a = __floats2half2_rn(f1a.x, f1a.y);
                    const __half2 h1b = __floats2half2_rn(f1b.x, f1b.y);
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&h0a);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&h1a);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&h0b);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&h1b);
                    uint32_t b0 = 0u, b1 = 0u;
                    if (hp0 != nullptr) {
                        const uint2 hv = __ldg(reinterpret_cast<const uint2*>(hp0 + step * 4));
                        b0 = hv.x; b1 = hv.y;
                    }
                    mma_m16n8k16_f16(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, b0, b1);
                }
            }
        }

        const int tl0 = tid_in_grp * 2;
        if (wk == 1) {
            s_w2[buf][pair][group_id][tl0]         = acc[0];
            s_w2[buf][pair][group_id][tl0 + 1]     = acc[1];
            s_w2[buf][pair][group_id + 8][tl0]     = acc[2];
            s_w2[buf][pair][group_id + 8][tl0 + 1] = acc[3];
        }
        __syncthreads();

        if (wk == 0) {
            auto store_col = [&](int kt, float v_lo, float v_hi) {
                if (kt < n_act) {
                    const int t    = static_cast<int>((tok_packed >> (kt * 4)) & 15u);
                    const int slot = static_cast<int>((slot_packed >> (kt * 4)) & 15u);
                    const float gw = (u_idx >= 0) ? topk_weights[t * 8 + slot] : shared_gate[t];
                    const float sc = s2_scale * gw;
                    const int64_t base = (static_cast<int64_t>(t) * 9 + slot) * 2048 + row_base + group_id;
                    y9_out[base]     = __float2bfloat16((v_lo + s_w2[buf][pair][group_id][kt])     * sc);
                    y9_out[base + 8] = __float2bfloat16((v_hi + s_w2[buf][pair][group_id + 8][kt]) * sc);
                }
            };
            store_col(tl0,     acc[0], acc[2]);
            store_col(tl0 + 1, acc[1], acc[3]);
        }
        buf ^= 1;
    }
}

// ============================================================================
// Phase 4 Kernel 14: QMMA.SF Single-Read W=1..16 MXFP8 LM Head + Per-128-Row Tile Stats!
// ============================================================================
// Reads lm_head [V=248320, K=2048] ONCE across ALL W=1..16 tokens using native
// Blackwell sm_120a QMMA.SF m16n8k32 Tensor Cores (~0.33 ms for W=8 AND W=16!!):
//   - Each CTA owns 128 vocab rows (grid_v = ceil(V/128) = 1940 CTAs).
//   - 8 warps = 16 rows/warp; union SMEM = 11.6 KiB (W=8) / 13.7 KiB (W=16) -> 6 CTAs/SM!
//   - Greedy mode (write_logits == 0): emits ONLY (tile_max, tile_arg) -> 0 logits HBM writes!
//   - Sampled mode (write_logits != 0): emits logits [W, V] + (tile_max, tile_arg, tile_z FP64)!
// Grid: (ceil(V/128), 1, 1), Block: (256, 1, 1)
// ============================================================================
template <int W_MAX>
__device__ __forceinline__ void lm_head_mxfp8_w_stats_impl(
    const __nv_bfloat16* __restrict__ x_in,       // [W, 2048]
    const uint8_t* __restrict__ w_q,              // [V, 2048] E4M3
    const uint8_t* __restrict__ w_s,              // [V, 64]   UE8M0
    float* __restrict__ logits_out,               // [W, V] (only written if write_logits != 0)
    float* __restrict__ tile_max_out,             // [W, grid_v]
    uint32_t* __restrict__ tile_arg_out,          // [W, grid_v]
    double* __restrict__ tile_z_out,              // [W, grid_v]
    const float* __restrict__ inv_temp_ptr,       // optional device scalar [1]
    float inv_temp_scalar,
    int W,
    int V,
    int write_logits
) {
    const int tile_id = static_cast<int>(blockIdx.x);
    const int grid_v  = (V + 127) >> 7;
    const int v0      = tile_id * 128;
    const int tid     = static_cast<int>(threadIdx.x); // 0..255
    const int warp    = tid >> 5;                      // 0..7 -> 16 vocab rows/warp!
    const int lane    = tid & 31;

    pdl_wait();
    pdl_launch_dependents();

    const float inv_t = (inv_temp_ptr != nullptr) ? (*inv_temp_ptr) : inv_temp_scalar;

    union LmSmemUnion {
        struct alignas(16) {
            uint8_t s_w[8][16][72];       // 9,216 B (8-byte aligned rows, 1 warp = 16x64!)
            uint8_t s_ws[8][16][2];       //   256 B
            uint8_t s_xq[W_MAX][256];     // 2,048 B (W=8) or 4,096 B (W=16)
            uint8_t s_xs[W_MAX][8];       //    64 B (W=8) or   128 B (W=16)
        } gemm;
        float s_l[W_MAX][128];            // 4,096 B (W=8) or 8,192 B (W=16)
    };
    __shared__ LmSmemUnion smem;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int row0       = v0 + warp * 16;
    const int r_ld       = lane >> 1;          // 0..15
    const int c_ld       = (lane & 1) * 32;    // 0 or 32
    const int g_row_ld   = row0 + r_ld;
    const int group_id   = lane >> 2;          // 0..7
    const int tid_in_grp = lane & 3;           // 0..3
    const int w_ceil8    = (W <= 8) ? 8 : 16;
    const int n_x_blks   = w_ceil8 * 8;

    for (int k0 = 0; k0 < 2048; k0 += 256) {
        // Cooperatively quantize X[0..w_ceil8-1, k0..k0+255] across all 8 warps!
        for (int idx = warp; idx < n_x_blks; idx += 8) {
            const int t = idx >> 3;
            const int kb_loc = idx & 7;
            quantize_bf16_block32_to_smem(
                x_in + static_cast<int64_t>(t) * 2048,
                k0 + kb_loc * 32,
                2048,
                t < W,
                lane,
                &smem.gemm.s_xq[t][kb_loc * 32],
                &smem.gemm.s_xs[t][kb_loc]
            );
        }
        __syncthreads();

        // Each warp streams 4 x 64 K-cols = 256 K-cols for its 16 vocab rows!
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_blk = k0 + ks * 64;
            const int kb0   = k_blk >> 5;
            uint64_t* dst64 = reinterpret_cast<uint64_t*>(&smem.gemm.s_w[warp][r_ld][c_ld]);
            if (g_row_ld < V) {
                const u64x4_t wv = ldg256_nc(w_q + static_cast<int64_t>(g_row_ld) * 2048 + k_blk + c_ld);
                dst64[0] = wv.a;
                dst64[1] = wv.b;
                dst64[2] = wv.c;
                dst64[3] = wv.d;
            } else {
                dst64[0] = 0ull; dst64[1] = 0ull; dst64[2] = 0ull; dst64[3] = 0ull;
            }
            if (lane < 16) {
                const int gr = row0 + lane;
                if (gr < V) {
                    const uint16_t sc2 = *reinterpret_cast<const uint16_t*>(
                        w_s + static_cast<int64_t>(gr) * 64 + kb0
                    );
                    smem.gemm.s_ws[warp][lane][0] = static_cast<uint8_t>(sc2 & 0xFFu);
                    smem.gemm.s_ws[warp][lane][1] = static_cast<uint8_t>(sc2 >> 8);
                } else {
                    smem.gemm.s_ws[warp][lane][0] = 127u;
                    smem.gemm.s_ws[warp][lane][1] = 127u;
                }
            }
            __syncwarp();

            #pragma unroll
            for (int k_sub = 0; k_sub < 2; ++k_sub) {
                const int col0 = k_sub * 32 + tid_in_grp * 4;
                const int col1 = col0 + 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.gemm.s_w[warp][group_id][col0]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.gemm.s_w[warp][group_id + 8][col0]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.gemm.s_w[warp][group_id][col1]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.gemm.s_w[warp][group_id + 8][col1]);
                const uint32_t sfa = static_cast<uint32_t>(
                    smem.gemm.s_ws[warp][group_id + ((lane & 1) << 3)][k_sub]
                );

                const int kb_loc = ks * 2 + k_sub;
                const int x_col0 = kb_loc * 32 + tid_in_grp * 4;
                const int x_col1 = x_col0 + 16;

                {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.gemm.s_xq[group_id][x_col0]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.gemm.s_xq[group_id][x_col1]);
                    const uint32_t sfb = static_cast<uint32_t>(smem.gemm.s_xs[group_id][kb_loc]);
                    mma_m16n8k32_mxfp8(acc0[0], acc0[1], acc0[2], acc0[3], a0, a1, a2, a3, b0, b1, sfa, sfb);
                }
                if constexpr (W_MAX == 16) {
                    if (W > 8) {
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.gemm.s_xq[8 + group_id][x_col0]);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.gemm.s_xq[8 + group_id][x_col1]);
                        const uint32_t sfb = static_cast<uint32_t>(smem.gemm.s_xs[8 + group_id][kb_loc]);
                        mma_m16n8k32_mxfp8(acc1[0], acc1[1], acc1[2], acc1[3], a0, a1, a2, a3, b0, b1, sfa, sfb);
                    }
                }
            }
            __syncwarp();
        }
        __syncthreads();
    }

    // Store final FP32 logits into union smem.s_l[W_MAX][128] (and logits_out if requested!)
    const int r_loc0 = warp * 16 + group_id;
    const int r_loc1 = r_loc0 + 8;
    const int g_r0   = v0 + r_loc0;
    const int g_r1   = v0 + r_loc1;
    const int t0_lo  = tid_in_grp * 2;
    const int t0_hi  = t0_lo + 1;

    if (t0_lo < W) {
        smem.s_l[t0_lo][r_loc0] = (g_r0 < V) ? acc0[0] : -INFINITY;
        smem.s_l[t0_lo][r_loc1] = (g_r1 < V) ? acc0[2] : -INFINITY;
        if (write_logits && logits_out != nullptr) {
            if (g_r0 < V) logits_out[static_cast<int64_t>(t0_lo) * V + g_r0] = acc0[0];
            if (g_r1 < V) logits_out[static_cast<int64_t>(t0_lo) * V + g_r1] = acc0[2];
        }
    }
    if (t0_hi < W) {
        smem.s_l[t0_hi][r_loc0] = (g_r0 < V) ? acc0[1] : -INFINITY;
        smem.s_l[t0_hi][r_loc1] = (g_r1 < V) ? acc0[3] : -INFINITY;
        if (write_logits && logits_out != nullptr) {
            if (g_r0 < V) logits_out[static_cast<int64_t>(t0_hi) * V + g_r0] = acc0[1];
            if (g_r1 < V) logits_out[static_cast<int64_t>(t0_hi) * V + g_r1] = acc0[3];
        }
    }
    if constexpr (W_MAX == 16) {
        if (W > 8) {
            const int t1_lo = 8 + t0_lo;
            const int t1_hi = 8 + t0_hi;
            if (t1_lo < W) {
                smem.s_l[t1_lo][r_loc0] = (g_r0 < V) ? acc1[0] : -INFINITY;
                smem.s_l[t1_lo][r_loc1] = (g_r1 < V) ? acc1[2] : -INFINITY;
                if (write_logits && logits_out != nullptr) {
                    if (g_r0 < V) logits_out[static_cast<int64_t>(t1_lo) * V + g_r0] = acc1[0];
                    if (g_r1 < V) logits_out[static_cast<int64_t>(t1_lo) * V + g_r1] = acc1[2];
                }
            }
            if (t1_hi < W) {
                smem.s_l[t1_hi][r_loc0] = (g_r0 < V) ? acc1[1] : -INFINITY;
                smem.s_l[t1_hi][r_loc1] = (g_r1 < V) ? acc1[3] : -INFINITY;
                if (write_logits && logits_out != nullptr) {
                    if (g_r0 < V) logits_out[static_cast<int64_t>(t1_hi) * V + g_r0] = acc1[1];
                    if (g_r1 < V) logits_out[static_cast<int64_t>(t1_hi) * V + g_r1] = acc1[3];
                }
            }
        }
    }
    __syncthreads();

    // Reduce tile_max, tile_arg, and exact FP64 tile_z across the 128 rows (1 warp per token!)
    for (int t = warp; t < W; t += 8) {
        float mv = -INFINITY;
        uint32_t mi = static_cast<uint32_t>(V);
        float lv[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int r_loc = lane + k * 32;
            const int row = v0 + r_loc;
            const float v = (row < V) ? smem.s_l[t][r_loc] : -INFINITY;
            lv[k] = v;
            if (isfinite(v) && (v > mv || (v == mv && static_cast<uint32_t>(row) < mi))) {
                mv = v;
                mi = static_cast<uint32_t>(row);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
            const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, mi, off);
            if (ov > mv || (ov == mv && oi < mi)) {
                mv = ov;
                mi = oi;
            }
        }
        const int64_t out_idx = static_cast<int64_t>(t) * grid_v + tile_id;
        if (lane == 0) {
            tile_max_out[out_idx] = mv;
            tile_arg_out[out_idx] = mi;
        }
        if (tile_z_out != nullptr && inv_t > 0.0f && isfinite(mv)) {
            double z = 0.0;
            const double inv_td = static_cast<double>(inv_t);
            const double mvd = static_cast<double>(mv);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int row = v0 + lane + k * 32;
                if (row < V && isfinite(lv[k])) {
                    z += exp((static_cast<double>(lv[k]) - mvd) * inv_td);
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                z += __shfl_xor_sync(0xFFFFFFFFu, z, off);
            }
            if (lane == 0) tile_z_out[out_idx] = z;
        } else if (tile_z_out != nullptr && lane == 0) {
            tile_z_out[out_idx] = 0.0;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) lm_head_mxfp8_w8_stats_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const uint8_t* __restrict__ w_q,
    const uint8_t* __restrict__ w_s,
    float* __restrict__ logits_out,
    float* __restrict__ tile_max_out,
    uint32_t* __restrict__ tile_arg_out,
    double* __restrict__ tile_z_out,
    const float* __restrict__ inv_temp_ptr,
    float inv_temp_scalar,
    int W, int V, int write_logits
) {
    lm_head_mxfp8_w_stats_impl<8>(
        x_in, w_q, w_s, logits_out, tile_max_out, tile_arg_out, tile_z_out,
        inv_temp_ptr, inv_temp_scalar, W, V, write_logits
    );
}

extern "C" __global__ void __launch_bounds__(256, 4) lm_head_mxfp8_w16_stats_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const uint8_t* __restrict__ w_q,
    const uint8_t* __restrict__ w_s,
    float* __restrict__ logits_out,
    float* __restrict__ tile_max_out,
    uint32_t* __restrict__ tile_arg_out,
    double* __restrict__ tile_z_out,
    const float* __restrict__ inv_temp_ptr,
    float inv_temp_scalar,
    int W, int V, int write_logits
) {
    lm_head_mxfp8_w_stats_impl<16>(
        x_in, w_q, w_s, logits_out, tile_max_out, tile_arg_out, tile_z_out,
        inv_temp_ptr, inv_temp_scalar, W, V, write_logits
    );
}

// Fast 1-CTA-per-token greedy argmax reduction over per-128-row tile_max/tile_arg (< 3 us!)
// Grid: (W, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256) lm_head_tile_argmax_reduce_kernel(
    const float* __restrict__ tile_max,           // [W, grid_v]
    const uint32_t* __restrict__ tile_arg,        // [W, grid_v]
    int* __restrict__ argmax_out,                 // [W]
    int grid_v
) {
    pdl_wait();
    pdl_launch_dependents();

    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* tmax = tile_max + static_cast<int64_t>(t) * grid_v;
    const uint32_t* targ = tile_arg + static_cast<int64_t>(t) * grid_v;

    float mv = -INFINITY;
    uint32_t mi = 0xFFFFFFFFu;
    for (int i = tid; i < grid_v; i += 256) {
        const float v = tmax[i];
        const uint32_t idx = targ[i];
        if (isfinite(v) && (v > mv || (v == mv && idx < mi))) {
            mv = v;
            mi = idx;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
        const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, mi, off);
        if (ov > mv || (ov == mv && oi < mi)) {
            mv = ov;
            mi = oi;
        }
    }
    __shared__ float s_v[8];
    __shared__ uint32_t s_i[8];
    if (lane == 0) {
        s_v[warp] = mv;
        s_i[warp] = mi;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = s_v[0];
        uint32_t bi = s_i[0];
        for (int w = 1; w < 8; ++w) {
            if (s_v[w] > bv || (s_v[w] == bv && s_i[w] < bi)) {
                bv = s_v[w];
                bi = s_i[w];
            }
        }
        argmax_out[t] = static_cast<int>(bi);
    }
}
