// ============================================================================
// Qwen4-GENESIS Phase 3 — Blackwell sm_120a TMA ModelOpt NVFP4 MoE Prefill
// & MXFP8 Dense/HC/Shared-Expert Prefill Glue Kernels
// ============================================================================
// Clean-sheet implementation targeting RTX 5090 (sm_120a, 170 SMs):
//   - 3D TMA OMMA.SF (m16n8k64 NVFP4 -> 1,676 TFLOPS) on ModelOpt 0.48.0
//     w13_q_pair [256, 64_grp, 16_rows, 1024] & w2_q [256, 2048, 256] directly
//     (+0 B extra weight VRAM, direct E4M3 per-16 scales, independent s2_gate/s2_up!)
//   - Register-fused w13 -> plain SwiGLU (silu(g)*u) -> Four-Over-Six MAE NVFP4 store
//   - BM=64 (T >= 256) and BM=16 (16 <= T < 256) variants, 256-expert LPT scheduler
//   - Deterministic fixed-order 8-expert + shared_expert combine fused with HC R-inject + RMS
//   - HC prefill prep/epilogues & shared_expert SwiGLU-to-MXFP8 for dense_prefill_tma.cu
//   - Guardrails: NO setmaxnreg on 1-warp TMA producer, fence.proxy.async.shared::cta, 0 spills!
// ============================================================================

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

struct Qwen4TileDesc {
    uint16_t expert;
    uint16_t m_tile;
    uint16_t n_tile;
    uint16_t pad;
};

// Fixed global scale for intermediate SwiGLU NVFP4 activations [M_padded, 512]:
// Plain unbounded silu(g)*u in Qwen4 can exceed 672 in deep layers; 0.5f covers up to
// 6.0 * 448.0 * 0.5 = 1,344.0 with normal E4M3 precision down to 0.047!
static constexpr float QWEN4_MID_NVFP4_GS = 0.5f;

namespace {

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void mbarrier_init(uint64_t* mbar, uint32_t arrive_count) {
    const uint32_t addr = smem_u32(mbar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(arrive_count) : "memory");
}

__device__ __forceinline__ void mbarrier_expect_tx(uint64_t* mbar, uint32_t tx_bytes) {
    const uint32_t addr = smem_u32(mbar);
    asm volatile("mbarrier.expect_tx.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(tx_bytes) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive(uint64_t* mbar) {
    const uint32_t addr = smem_u32(mbar);
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(addr) : "memory");
}

__device__ __forceinline__ void mbarrier_wait_parity(uint64_t* mbar, uint32_t phase) {
    const uint32_t addr = smem_u32(mbar);
    asm volatile(
        "{\n"
        ".reg .pred P1;\n"
        "Q4_MBAR_W_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "@!P1 bra Q4_MBAR_W_%=;\n"
        "}\n"
        :: "r"(addr), "r"(phase) : "memory"
    );
}

__device__ __forceinline__ void mbarrier_wait_parity_addr(uint32_t addr, uint32_t phase) {
    asm volatile(
        "{\n"
        ".reg .pred P1;\n"
        "Q4_MBAR_WA_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "@!P1 bra Q4_MBAR_WA_%=;\n"
        "}\n"
        :: "r"(addr), "r"(phase) : "memory"
    );
}

__device__ __forceinline__ void mbarrier_arrive_addr(uint32_t addr) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(addr) : "memory");
}

__device__ __forceinline__ uint32_t ld_shared_u32(uint32_t addr) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(addr));
    return v;
}

__device__ __forceinline__ void tma_load_2d(
    void* smem_dst, const CUtensorMap* tmap, uint64_t* mbar, int32_t c0, int32_t c1
) {
    const uint32_t dst = smem_u32(smem_dst);
    const uint32_t mb = smem_u32(mbar);
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%3, %4}], [%2];\n"
        :: "r"(dst), "l"(tmap), "r"(mb), "r"(c0), "r"(c1) : "memory"
    );
}

__device__ __forceinline__ void tma_load_3d(
    void* smem_dst, const CUtensorMap* tmap, uint64_t* mbar, int32_t c0, int32_t c1, int32_t c2
) {
    const uint32_t dst = smem_u32(smem_dst);
    const uint32_t mb = smem_u32(mbar);
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%3, %4, %5}], [%2];\n"
        :: "r"(dst), "l"(tmap), "r"(mb), "r"(c0), "r"(c1), "r"(c2) : "memory"
    );
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ uint32_t swizzle_64b_addr(uint32_t base_saddr, int row, int col16) {
    const int sc16 = col16 ^ ((row >> 1) & 3);
    return base_saddr + static_cast<uint32_t>((row << 6) | (sc16 << 4));
}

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

__device__ __forceinline__ uint16_t cvt_e4m3x2_f32(float a, float b) {
    uint16_t out;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ uint8_t f32x2_to_e2m1x2_u8(float lo, float hi) {
    uint16_t out;
    asm("{ .reg .b8 __q;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 __q, %2, %1;\n"
        "  mov.b16 %0, {__q, __q}; }\n"
        : "=h"(out) : "f"(lo), "f"(hi));
    return static_cast<uint8_t>(out & 0xFFu);
}

__device__ __forceinline__ float2 e2m1x2_decode_f32x2(uint8_t packed) {
    uint32_t h2;
    const uint16_t b = static_cast<uint16_t>(packed);
    asm("{ .reg .b8 __t0, __t1;\n"
        "  mov.b16 {__t0, __t1}, %1;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, __t0; }\n"
        : "=r"(h2) : "h"(b));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ void compute_ue8m0_scale(float amax, uint8_t& ue8m0, float& inv_scale) {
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

// Register-fused Four-Over-Six MAE NVFP4 store for Qwen4's 8-row pair-interleaved w13!
// Thread t = lane & 3 holds:
//   y0 = col (2*t), y1 = col (2*t+1), y2 = col (8 + 2*t), y3 = col (8 + 2*t + 1)
// across one exact 16-element intermediate block j_base .. j_base + 15!
__device__ __forceinline__ void quantize_store_qwen4_nvfp4_quad16(
    float y0, float y1, float y2, float y3,
    uint8_t* __restrict__ mid_q,
    uint8_t* __restrict__ mid_s,
    int row,
    int j_base,
    int t_in_grp,
    bool valid_row,
    int inter_half,    // 256 (512 / 2)
    int inter_blocks   // 32  (512 / 16)
) {
    float bmax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));

    constexpr float INV_GS6 = 1.0f / (6.0f * QWEN4_MID_NVFP4_GS);
    constexpr float INV_GS4 = 1.0f / (4.0f * QWEN4_MID_NVFP4_GS);

    const __nv_fp8_e4m3 s6_fp8 = __nv_fp8_e4m3(fminf(448.0f, bmax * INV_GS6));
    const __nv_fp8_e4m3 s4_fp8 = __nv_fp8_e4m3(fminf(448.0f, bmax * INV_GS4));
    const float eff6 = static_cast<float>(s6_fp8) * QWEN4_MID_NVFP4_GS;
    const float eff4 = static_cast<float>(s4_fp8) * QWEN4_MID_NVFP4_GS;
    const float inv6 = (eff6 > 0.0f) ? (1.0f / eff6) : 0.0f;
    const float inv4 = (eff4 > 0.0f) ? (1.0f / eff4) : 0.0f;

    const uint8_t q6_01 = f32x2_to_e2m1x2_u8(y0 * inv6, y1 * inv6);
    const uint8_t q6_23 = f32x2_to_e2m1x2_u8(y2 * inv6, y3 * inv6);
    const uint8_t q4_01 = f32x2_to_e2m1x2_u8(y0 * inv4, y1 * inv4);
    const uint8_t q4_23 = f32x2_to_e2m1x2_u8(y2 * inv4, y3 * inv4);

    const float2 d6_01 = e2m1x2_decode_f32x2(q6_01);
    const float2 d6_23 = e2m1x2_decode_f32x2(q6_23);
    const float2 d4_01 = e2m1x2_decode_f32x2(q4_01);
    const float2 d4_23 = e2m1x2_decode_f32x2(q4_23);

    float mae6 = fabsf(y0 - d6_01.x * eff6) + fabsf(y1 - d6_01.y * eff6)
               + fabsf(y2 - d6_23.x * eff6) + fabsf(y3 - d6_23.y * eff6);
    float mae4 = fabsf(y0 - d4_01.x * eff4) + fabsf(y1 - d4_01.y * eff4)
               + fabsf(y2 - d4_23.x * eff4) + fabsf(y3 - d4_23.y * eff4);

    mae6 += __shfl_xor_sync(0xffffffffu, mae6, 1);
    mae6 += __shfl_xor_sync(0xffffffffu, mae6, 2);
    mae4 += __shfl_xor_sync(0xffffffffu, mae4, 1);
    mae4 += __shfl_xor_sync(0xffffffffu, mae4, 2);

    const bool use4 = (mae4 < mae6);
    const uint8_t s_byte = use4 ? *reinterpret_cast<const uint8_t*>(&s4_fp8)
                                : *reinterpret_cast<const uint8_t*>(&s6_fp8);

    const uint32_t b01 = static_cast<uint32_t>(use4 ? q4_01 : q6_01);
    const uint32_t b23 = static_cast<uint32_t>(use4 ? q4_23 : q6_23);
    // Thread t=0 gathers bytes [t=0, t=1, t=2, t=3] into lo_u32 (cols 0..7) and hi_u32 (cols 8..15)!
    const uint32_t lo_u32 = b01
        | (__shfl_xor_sync(0xffffffffu, b01, 1) << 8)
        | (__shfl_xor_sync(0xffffffffu, b01, 2) << 16)
        | (__shfl_xor_sync(0xffffffffu, b01, 3) << 24);
    const uint32_t hi_u32 = b23
        | (__shfl_xor_sync(0xffffffffu, b23, 1) << 8)
        | (__shfl_xor_sync(0xffffffffu, b23, 2) << 16)
        | (__shfl_xor_sync(0xffffffffu, b23, 3) << 24);

    if (t_in_grp == 0 && valid_row) {
        *reinterpret_cast<uint2*>(mid_q + static_cast<int64_t>(row) * inter_half + (j_base >> 1)) =
            make_uint2(lo_u32, hi_u32);
        mid_s[static_cast<int64_t>(row) * inter_blocks + (j_base >> 4)] = s_byte;
    }
}

// ============================================================================
// Core 3D TMA OMMA.SF ModelOpt NVFP4 Grouped MoE Kernel Template
// ============================================================================
template <bool IS_W13, int BM, int BN, int STAGES>
__device__ __forceinline__ void qwen4_moe_tma_nvfp4_impl(
    const CUtensorMap* __restrict__ tmap_a,       // 2D [K/2, M_cap], box [64, BM], SWIZZLE_64B
    const CUtensorMap* __restrict__ tmap_b,       // 3D [K/2, N, 256], box [64, BN, 1], SWIZZLE_64B
    const uint8_t* __restrict__ A_s,              // [M_cap, K/16] UE4M3
    const float* __restrict__ A_gs,               // [M_cap] FP32 (IS_W13 only)
    const uint8_t* __restrict__ B_s,              // [256, N, K/16] direct ModelOpt UE4M3
    const float* __restrict__ B_s2_a,             // [256] s2_gate (IS_W13) or s2_down (!IS_W13)
    const float* __restrict__ B_s2_up,            // [256] s2_up (IS_W13 only, nullptr for w2)
    const int32_t* __restrict__ expert_offsets,   // [257]
    const int32_t* __restrict__ expert_ends,      // [256]
    const Qwen4TileDesc* __restrict__ tile_queue, // [max_tiles]
    const int32_t* __restrict__ tile_meta,        // [4]
    uint8_t* __restrict__ mid_q,                  // [M_cap, 256] E2M1 (IS_W13 only)
    uint8_t* __restrict__ mid_s,                  // [M_cap, 32]  UE4M3 (IS_W13 only)
    __nv_bfloat16* __restrict__ out_bf16,         // [M_cap, 2048] BF16 (!IS_W13 only)
    int N,
    int K
) {
    constexpr int BK_BYTES = 64;   // 128 NVFP4 elements per TMA stage
    constexpr int WARP_M_CNT = 1;  // 4 consumer warps (1x4) + 1 TMA producer = 160 threads
    constexpr int WM = BM;         // 64 or 16
    constexpr int MI_TILES = WM / 16; // 4 or 1
    constexpr int NUM_CONS_WARPS = 4;
    constexpr int A_ITERS = (BM + 31) / 32; // 2 or 1
    constexpr int B_ITERS = BN / 32;        // 4 (w13 BN=128) or 8 (w2 BN=256)
    constexpr int WN = BN / 4;              // 32 (w13) or 64 (w2)
    constexpr int WN_TILES = WN / 8;        // 4 (w13) or 8 (w2)
    constexpr uint32_t TX_BYTES = (BM + BN) * BK_BYTES;

    extern __shared__ __align__(1024) uint8_t smem_raw[];
    uint8_t* smem_Aq = smem_raw;
    uint8_t* smem_Bq = smem_Aq + STAGES * BM * BK_BYTES;
    uint32_t* smem_As = reinterpret_cast<uint32_t*>(smem_Bq + STAGES * BN * BK_BYTES);
    uint32_t* smem_Bs = smem_As + STAGES * BM * 2;
    uint64_t* full_mbar = reinterpret_cast<uint64_t*>(smem_Bs + STAGES * BN * 2);
    uint64_t* empty_mbar = full_mbar + STAGES;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbarrier_init(&full_mbar[s], 32);
            mbarrier_init(&empty_mbar[s], NUM_CONS_WARPS * 32);
        }
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    __syncthreads();

    const int total_tiles = IS_W13 ? tile_meta[0] : tile_meta[1];
    if (total_tiles <= 0) return;

    const int k_steps = K >> 7; // K / 128 (16 for w13 K=2048, 4 for w2 K=512)

    if (warp_id == NUM_CONS_WARPS) {
        // ===== 1-WARP TMA PRODUCER (NEVER call setmaxnreg on SM120a!) =====
        int stage = 0;
        uint32_t phase = 1u;

        for (int tile_idx = static_cast<int>(blockIdx.x); tile_idx < total_tiles; tile_idx += static_cast<int>(gridDim.x)) {
            const Qwen4TileDesc td = tile_queue[tile_idx];
            const int e = static_cast<int>(td.expert);
            const int m0 = expert_offsets[e] + static_cast<int>(td.m_tile) * BM;
            const int m_end = expert_ends[e];
            const int tile_m = min(BM, m_end - m0);
            const int n0 = static_cast<int>(td.n_tile) * BN;

            const uint2* As_u2 = reinterpret_cast<const uint2*>(A_s) + static_cast<int64_t>(m0) * k_steps;
            const uint2* Bs_u2 = reinterpret_cast<const uint2*>(B_s) + (static_cast<int64_t>(e) * N + n0) * k_steps;

            for (int ks = 0; ks < k_steps; ++ks) {
                mbarrier_wait_parity(&empty_mbar[stage], phase);

                uint8_t* dst_a = smem_Aq + stage * (BM * BK_BYTES);
                uint8_t* dst_b = smem_Bq + stage * (BN * BK_BYTES);
                if (lane == 0) {
                    mbarrier_expect_tx(&full_mbar[stage], TX_BYTES);
                    tma_load_2d(dst_a, tmap_a, &full_mbar[stage], ks * BK_BYTES, m0);
                    tma_load_3d(dst_b, tmap_b, &full_mbar[stage], ks * BK_BYTES, n0, e);
                }

                uint32_t* s_as0 = smem_As + stage * (BM * 2);
                uint32_t* s_as1 = s_as0 + BM;
                uint32_t* s_bs0 = smem_Bs + stage * (BN * 2);
                uint32_t* s_bs1 = s_bs0 + BN;

                #pragma unroll
                for (int i = 0; i < A_ITERS; ++i) {
                    const int r = lane + i * 32;
                    if (r < BM) {
                        uint2 sa = make_uint2(0u, 0u);
                        if (r < tile_m) {
                            sa = As_u2[static_cast<int64_t>(r) * k_steps + ks];
                        }
                        s_as0[r] = sa.x;
                        s_as1[r] = sa.y;
                    }
                }
                #pragma unroll
                for (int i = 0; i < B_ITERS; ++i) {
                    const int r = lane + i * 32;
                    const uint2 sb = Bs_u2[static_cast<int64_t>(r) * k_steps + ks];
                    s_bs0[r] = sb.x;
                    s_bs1[r] = sb.y;
                }

                mbarrier_arrive(&full_mbar[stage]);
                if (++stage == STAGES) {
                    stage = 0;
                    phase ^= 1u;
                }
            }
        }
    } else {
        // ===== 4 MMA CONSUMER WARPS (1x4 grid) =====
        const int warp_n = warp_id & 3;
        const uint32_t smem_base = smem_u32(smem_Aq);
        constexpr uint32_t OFF_BQ = STAGES * BM * BK_BYTES;
        constexpr uint32_t OFF_AS = OFF_BQ + STAGES * BN * BK_BYTES;
        constexpr uint32_t OFF_BS = OFF_AS + STAGES * BM * 2 * 4;
        constexpr uint32_t OFF_FULL = OFF_BS + STAGES * BN * 2 * 4;
        constexpr uint32_t OFF_EMPTY = OFF_FULL + STAGES * 8;

        int stage = 0;
        uint32_t phase = 0u;

        for (int tile_idx = static_cast<int>(blockIdx.x); tile_idx < total_tiles; tile_idx += static_cast<int>(gridDim.x)) {
            float acc[MI_TILES][WN_TILES][4];
            #pragma unroll
            for (int mi = 0; mi < MI_TILES; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < WN_TILES; ++ni) {
                    acc[mi][ni][0] = 0.0f;
                    acc[mi][ni][1] = 0.0f;
                    acc[mi][ni][2] = 0.0f;
                    acc[mi][ni][3] = 0.0f;
                }
            }

            #pragma unroll 1
            for (int ks = 0; ks < k_steps; ++ks) {
                mbarrier_wait_parity_addr(smem_base + OFF_FULL + static_cast<uint32_t>(stage * 8), phase);

                const uint32_t stg_a = smem_base + static_cast<uint32_t>(stage * (BM * BK_BYTES));
                const uint32_t stg_b = smem_base + OFF_BQ + static_cast<uint32_t>(stage * (BN * BK_BYTES));
                const int g_ld = lane >> 2;
                const uint32_t stg_as_base = smem_base + OFF_AS + static_cast<uint32_t>((stage * BM * 2 + g_ld + ((lane & 1) << 3)) * 4);
                const uint32_t stg_bs_base = smem_base + OFF_BS + static_cast<uint32_t>((stage * BN * 2 + warp_n * WN + g_ld) * 4);
                const int row_a_ld = lane & 15;
                const int col16_a_ld = lane >> 4;
                const int row_b_ld = warp_n * WN + ((lane >> 4) << 3) + (lane & 7);
                const int col16_b_ld = (lane >> 3) & 1;

                #pragma unroll
                for (int ksub = 0; ksub < 2; ++ksub) {
                    const int c_off = ksub * 2;
                    constexpr int MI_GRP = (WN_TILES <= 4) ? MI_TILES : ((MI_TILES >= 2) ? 2 : 1);
                    #pragma unroll
                    for (int mb = 0; mb < MI_TILES; mb += MI_GRP) {
                        uint32_t a0[MI_GRP], a1[MI_GRP], a2[MI_GRP], a3[MI_GRP], sfa[MI_GRP];
                        #pragma unroll
                        for (int gi = 0; gi < MI_GRP; ++gi) {
                            const int mi = mb + gi;
                            ldmatrix_x4(a0[gi], a1[gi], a2[gi], a3[gi],
                                        swizzle_64b_addr(stg_a, row_a_ld + mi * 16, col16_a_ld + c_off));
                            sfa[gi] = ld_shared_u32(stg_as_base + static_cast<uint32_t>(ksub * BM * 4 + mi * 64));
                        }

                        #pragma unroll
                        for (int nb = 0; nb < WN_TILES / 2; ++nb) {
                            uint32_t b00, b01, b10, b11;
                            ldmatrix_x4(b00, b01, b10, b11,
                                        swizzle_64b_addr(stg_b, row_b_ld + nb * 16, col16_b_ld + c_off));
                            const uint32_t sfb0 = ld_shared_u32(stg_bs_base + static_cast<uint32_t>(ksub * BN * 4 + nb * 64));
                            const uint32_t sfb1 = ld_shared_u32(stg_bs_base + static_cast<uint32_t>(ksub * BN * 4 + nb * 64 + 32));
                            #pragma unroll
                            for (int gi = 0; gi < MI_GRP; ++gi) {
                                const int mi = mb + gi;
                                mma_m16n8k64_nvfp4(
                                    acc[mi][nb * 2][0], acc[mi][nb * 2][1],
                                    acc[mi][nb * 2][2], acc[mi][nb * 2][3],
                                    a0[gi], a1[gi], a2[gi], a3[gi], b00, b01, sfa[gi], sfb0
                                );
                                mma_m16n8k64_nvfp4(
                                    acc[mi][nb * 2 + 1][0], acc[mi][nb * 2 + 1][1],
                                    acc[mi][nb * 2 + 1][2], acc[mi][nb * 2 + 1][3],
                                    a0[gi], a1[gi], a2[gi], a3[gi], b10, b11, sfa[gi], sfb1
                                );
                            }
                        }
                    }
                }

                // Mandatory SM120a async-proxy fence before releasing empty_mbar to TMA!
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                mbarrier_arrive_addr(smem_base + OFF_EMPTY + static_cast<uint32_t>(stage * 8));
                if (++stage == STAGES) {
                    stage = 0;
                    phase ^= 1u;
                }
            }

            const Qwen4TileDesc td = tile_queue[tile_idx];
            const int e = static_cast<int>(td.expert);
            const int m0 = expert_offsets[e] + static_cast<int>(td.m_tile) * BM;
            const int tile_m = min(BM, expert_ends[e] - m0);
            const int n0 = static_cast<int>(td.n_tile) * BN;
            const int g = lane >> 2;
            const int t = lane & 3;
            const float s2_a = B_s2_a[e];
            const float s2_u = IS_W13 ? B_s2_up[e] : 0.0f;

            #pragma unroll
            for (int mi = 0; mi < MI_TILES; ++mi) {
                const int rm0 = mi * 16 + g;
                const int rm1 = rm0 + 8;
                const bool v0 = (rm0 < tile_m);
                const bool v1 = (rm1 < tile_m);

                if constexpr (IS_W13) {
                    // Independent s2_gate[e] and s2_up[e] applied BEFORE plain SwiGLU(g) * u!
                    const float ag0 = v0 ? A_gs[m0 + rm0] : 0.0f;
                    const float ag1 = v1 ? A_gs[m0 + rm1] : 0.0f;
                    const float gsg0 = ag0 * s2_a;
                    const float gsu0 = ag0 * s2_u;
                    const float gsg1 = ag1 * s2_a;
                    const float gsu1 = ag1 * s2_u;
                    const int j_base = (n0 + warp_n * WN) >> 1; // 16-elem intermediate block base!
                    quantize_store_qwen4_nvfp4_quad16(
                        silu_f32(acc[mi][0][0] * gsg0) * (acc[mi][1][0] * gsu0),
                        silu_f32(acc[mi][0][1] * gsg0) * (acc[mi][1][1] * gsu0),
                        silu_f32(acc[mi][2][0] * gsg0) * (acc[mi][3][0] * gsu0),
                        silu_f32(acc[mi][2][1] * gsg0) * (acc[mi][3][1] * gsu0),
                        mid_q, mid_s, m0 + rm0, j_base, t, v0, 256, 32
                    );
                    quantize_store_qwen4_nvfp4_quad16(
                        silu_f32(acc[mi][0][2] * gsg1) * (acc[mi][1][2] * gsu1),
                        silu_f32(acc[mi][0][3] * gsg1) * (acc[mi][1][3] * gsu1),
                        silu_f32(acc[mi][2][2] * gsg1) * (acc[mi][3][2] * gsu1),
                        silu_f32(acc[mi][2][3] * gsg1) * (acc[mi][3][3] * gsu1),
                        mid_q, mid_s, m0 + rm1, j_base, t, v1, 256, 32
                    );
                } else {
                    const float gs = QWEN4_MID_NVFP4_GS * s2_a;
                    #pragma unroll
                    for (int ni = 0; ni < WN_TILES; ++ni) {
                        const int gn = n0 + warp_n * WN + ni * 8 + t * 2;
                        if (v0) {
                            *reinterpret_cast<__nv_bfloat162*>(
                                out_bf16 + static_cast<int64_t>(m0 + rm0) * N + gn
                            ) = __float22bfloat162_rn(make_float2(acc[mi][ni][0] * gs, acc[mi][ni][1] * gs));
                        }
                        if (v1) {
                            *reinterpret_cast<__nv_bfloat162*>(
                                out_bf16 + static_cast<int64_t>(m0 + rm1) * N + gn
                            ) = __float22bfloat162_rn(make_float2(acc[mi][ni][2] * gs, acc[mi][ni][3] * gs));
                        }
                    }
                }
            }
        }
    }
}

} // namespace

// ============================================================================
// 1. 256-Expert GPU-Only LPT Work-Queue & Permutation Pipeline (Zero Host Sync!)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) qwen4_moe_prefill_count_experts_kernel(
    const int32_t* __restrict__ topk_idx,   // [T * 8]
    int32_t* __restrict__ expert_counts,    // [256] (must be zeroed before launch)
    int total_entries                       // T * 8
) {
    __shared__ int32_t s_cnt[256];
    const int tid = static_cast<int>(threadIdx.x);
    s_cnt[tid] = 0;
    __syncthreads();

    const int stride = static_cast<int>(gridDim.x) * 256;
    for (int i = static_cast<int>(blockIdx.x) * 256 + tid; i < total_entries; i += stride) {
        const int e = topk_idx[i];
        if (static_cast<unsigned>(e) < 256u) {
            atomicAdd(&s_cnt[e], 1);
        }
    }
    __syncthreads();

    if (s_cnt[tid] > 0) {
        atomicAdd(&expert_counts[tid], s_cnt[tid]);
    }
}

extern "C" __global__ void __launch_bounds__(256) qwen4_moe_prefill_build_lpt_plan_kernel(
    const int32_t* __restrict__ expert_counts, // [256]
    int32_t* __restrict__ expert_offsets,      // [257] (16-row aligned!)
    int32_t* __restrict__ expert_cursors,      // [256]
    int32_t* __restrict__ expert_ends,         // [256]
    Qwen4TileDesc* __restrict__ w13_tiles,     // [max_tiles]
    Qwen4TileDesc* __restrict__ w2_tiles,      // [max_tiles]
    int32_t* __restrict__ tile_meta,           // [4]
    int bm,
    int n_tiles_w13,
    int n_tiles_w2
) {
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_order[256];
    __shared__ int32_t s_key[256];

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int c = expert_counts[tid];
    s_cnt[tid] = c;
    s_order[tid] = tid;
    const int mt = (c + bm - 1) / bm;
    s_key[tid] = (mt << 16) | c;
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        for (int e = 0; e < 256; ++e) {
            const int ce = s_cnt[e];
            expert_offsets[e] = acc;
            expert_cursors[e] = acc;
            expert_ends[e] = acc + ce;
            acc += (ce + 15) & ~15;
        }
        expert_offsets[256] = acc;
        tile_meta[2] = acc;
        tile_meta[3] = 0;
    }

    // 256-thread parallel bitonic sort (descending by s_key -> LPT ordering!)
    for (int k = 2; k <= 256; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = tid ^ j;
            if (ixj > tid) {
                const bool ascending = ((tid & k) == 0);
                const bool swap = ascending ? (s_key[tid] < s_key[ixj]) : (s_key[tid] > s_key[ixj]);
                if (swap) {
                    const int tk = s_key[tid]; s_key[tid] = s_key[ixj]; s_key[ixj] = tk;
                    const int to = s_order[tid]; s_order[tid] = s_order[ixj]; s_order[ixj] = to;
                }
            }
            __syncthreads();
        }
    }

    __shared__ int32_t s_q13_off[256];
    __shared__ int32_t s_q2_off[256];
    if (tid == 0) {
        int q13 = 0;
        int q2 = 0;
        for (int idx = 0; idx < 256; ++idx) {
            const int e = s_order[idx];
            const int ce = s_cnt[e];
            s_q13_off[idx] = q13;
            s_q2_off[idx] = q2;
            if (ce > 0) {
                const int m_tiles = (ce + bm - 1) / bm;
                q13 += n_tiles_w13 * m_tiles;
                q2 += n_tiles_w2 * m_tiles;
            }
        }
        tile_meta[0] = q13;
        tile_meta[1] = q2;
    }
    __syncthreads();

    const int e = s_order[tid];
    const int ce = s_cnt[e];
    if (ce > 0) {
        const int m_tiles = (ce + bm - 1) / bm;
        int p13 = s_q13_off[tid];
        for (int nt = 0; nt < n_tiles_w13; ++nt) {
            for (int m_i = 0; m_i < m_tiles; ++m_i) {
                w13_tiles[p13++] = Qwen4TileDesc{
                    static_cast<uint16_t>(e), static_cast<uint16_t>(m_i), static_cast<uint16_t>(nt), 0u
                };
            }
        }
        int p2 = s_q2_off[tid];
        for (int nt = 0; nt < n_tiles_w2; ++nt) {
            for (int m_i = 0; m_i < m_tiles; ++m_i) {
                w2_tiles[p2++] = Qwen4TileDesc{
                    static_cast<uint16_t>(e), static_cast<uint16_t>(m_i), static_cast<uint16_t>(nt), 0u
                };
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) qwen4_moe_prefill_assign_slots_kernel(
    const int32_t* __restrict__ topk_idx,     // [T * 8]
    int32_t* __restrict__ expert_cursors,     // [256]
    int32_t* __restrict__ tok_to_sorted,      // [T * 8]
    int total_entries
) {
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_base[256];
    const int tid = static_cast<int>(threadIdx.x);
    s_cnt[tid] = 0;
    __syncthreads();

    const int chunk = (total_entries + static_cast<int>(gridDim.x) - 1) / static_cast<int>(gridDim.x);
    const int start = static_cast<int>(blockIdx.x) * chunk;
    const int end = min(total_entries, start + chunk);

    for (int i = start + tid; i < end; i += 256) {
        const int e = topk_idx[i];
        if (static_cast<unsigned>(e) < 256u) {
            atomicAdd(&s_cnt[e], 1);
        }
    }
    __syncthreads();

    const int c = s_cnt[tid];
    s_base[tid] = (c > 0) ? atomicAdd(&expert_cursors[tid], c) : 0;
    __syncthreads();

    for (int i = start + tid; i < end; i += 256) {
        const int e = topk_idx[i];
        if (static_cast<unsigned>(e) < 256u) {
            tok_to_sorted[i] = atomicAdd(&s_base[e], 1);
        } else {
            tok_to_sorted[i] = -1;
        }
    }
}

// Fused BF16 [T, 2048] -> per-row NVFP4 quant + direct scatter to all 8 expert slots [M_padded, 2048]!
// Grid: (T, 1, 1), Block: (256, 1, 1) -> 2 threads per 16-elem block (128 blocks = 2048 cols)!
extern "C" __global__ void __launch_bounds__(256) qwen4_moe_prefill_quant_scatter_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ x,          // [T, 2048]
    const int32_t* __restrict__ tok_to_sorted,    // [T * 8]
    uint8_t* __restrict__ perm_q,                 // [M_padded, 1024] E2M1
    uint8_t* __restrict__ perm_s,                 // [M_padded, 128]  UE4M3
    float* __restrict__ perm_gs,                  // [M_padded] FP32
    int T
) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= T) return;
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int blk = tid >> 1;  // 0..127 (16-elem block)
    const int half_b = tid & 1; // 0..1 (8 elems per thread = 1 uint4!)

    const uint4 raw = *reinterpret_cast<const uint4*>(x + static_cast<int64_t>(tok) * 2048 + tid * 8);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float v[8];
    float local_max = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(b2[i]);
        v[2 * i] = f.x;
        v[2 * i + 1] = f.y;
        local_max = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
    }

    // 16-element block max across thread pair (tid, tid^1)
    const float bmax = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));

    // Row max across all 256 threads
    float wmax = bmax;
    #pragma unroll
    for (int off = 16; off > 1; off >>= 1) {
        wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, off));
    }
    __shared__ float s_wmax[8];
    __shared__ int32_t s_dst[8];
    if (lane == 0) s_wmax[warp] = wmax;
    if (tid < 8) s_dst[tid] = tok_to_sorted[tok * 8 + tid];
    __syncthreads();

    float rmax = s_wmax[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) rmax = fmaxf(rmax, s_wmax[w]);

    const float gs = (rmax > 0.0f) ? (rmax / (6.0f * 448.0f)) : 1.0f;
    const float inv_gs6 = (gs > 0.0f) ? (1.0f / (6.0f * gs)) : 0.0f;
    const float inv_gs4 = (gs > 0.0f) ? (1.0f / (4.0f * gs)) : 0.0f;
    const __nv_fp8_e4m3 s6_fp8 = __nv_fp8_e4m3(fminf(448.0f, bmax * inv_gs6));
    const __nv_fp8_e4m3 s4_fp8 = __nv_fp8_e4m3(fminf(448.0f, bmax * inv_gs4));
    const float eff6 = static_cast<float>(s6_fp8) * gs;
    const float eff4 = static_cast<float>(s4_fp8) * gs;
    const float inv6 = (eff6 > 0.0f) ? (1.0f / eff6) : 0.0f;
    const float inv4 = (eff4 > 0.0f) ? (1.0f / eff4) : 0.0f;

    // Four-Over-Six MAE per 16-element block (pair of threads tid, tid^1)
    uint8_t q6[4], q4[4];
    float mae6 = 0.0f, mae4 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        q6[i] = f32x2_to_e2m1x2_u8(v[2 * i] * inv6, v[2 * i + 1] * inv6);
        q4[i] = f32x2_to_e2m1x2_u8(v[2 * i] * inv4, v[2 * i + 1] * inv4);
        const float2 d6 = e2m1x2_decode_f32x2(q6[i]);
        const float2 d4 = e2m1x2_decode_f32x2(q4[i]);
        mae6 += fabsf(v[2 * i] - d6.x * eff6) + fabsf(v[2 * i + 1] - d6.y * eff6);
        mae4 += fabsf(v[2 * i] - d4.x * eff4) + fabsf(v[2 * i + 1] - d4.y * eff4);
    }
    mae6 += __shfl_xor_sync(0xffffffffu, mae6, 1);
    mae4 += __shfl_xor_sync(0xffffffffu, mae4, 1);
    const bool use4 = (mae4 < mae6);
    const uint8_t s_byte = use4 ? *reinterpret_cast<const uint8_t*>(&s4_fp8)
                                : *reinterpret_cast<const uint8_t*>(&s6_fp8);
    const uint32_t q4_word = use4
        ? (static_cast<uint32_t>(q4[0]) | (static_cast<uint32_t>(q4[1]) << 8)
            | (static_cast<uint32_t>(q4[2]) << 16) | (static_cast<uint32_t>(q4[3]) << 24))
        : (static_cast<uint32_t>(q6[0]) | (static_cast<uint32_t>(q6[1]) << 8)
            | (static_cast<uint32_t>(q6[2]) << 16) | (static_cast<uint32_t>(q6[3]) << 24));

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int dst = s_dst[k];
        if (dst >= 0) {
            *reinterpret_cast<uint32_t*>(perm_q + static_cast<int64_t>(dst) * 1024 + blk * 8 + half_b * 4) = q4_word;
            if (half_b == 0) {
                perm_s[static_cast<int64_t>(dst) * 128 + blk] = s_byte;
            }
            if (tid == 0) {
                perm_gs[dst] = gs;
            }
        }
    }
}

// ============================================================================
// 2. 3D TMA OMMA.SF ModelOpt NVFP4 MoE Entry Points (BM=64 & BM=16!)
// ============================================================================
extern "C" __global__ __launch_bounds__(160, 1) void qwen4_moe_tma_nvfp4_w13_bm64_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ A_s,
    const float* __restrict__ A_gs,
    const uint8_t* __restrict__ B_s,
    const float* __restrict__ s2_gate,
    const float* __restrict__ s2_up,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ expert_ends,
    const Qwen4TileDesc* __restrict__ tile_queue,
    const int32_t* __restrict__ tile_meta,
    uint8_t* __restrict__ mid_q,
    uint8_t* __restrict__ mid_s,
    int N,
    int K
) {
    qwen4_moe_tma_nvfp4_impl<true, 64, 128, 5>(
        &tmap_a, &tmap_b, A_s, A_gs, B_s, s2_gate, s2_up,
        expert_offsets, expert_ends, tile_queue, tile_meta, mid_q, mid_s, nullptr, N, K
    );
}

extern "C" __global__ __launch_bounds__(160, 1) void qwen4_moe_tma_nvfp4_w2_bm64_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ A_s,
    const uint8_t* __restrict__ B_s,
    const float* __restrict__ s2_down,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ expert_ends,
    const Qwen4TileDesc* __restrict__ tile_queue,
    const int32_t* __restrict__ tile_meta,
    __nv_bfloat16* __restrict__ out_bf16,
    int N,
    int K
) {
    qwen4_moe_tma_nvfp4_impl<false, 64, 256, 4>(
        &tmap_a, &tmap_b, A_s, nullptr, B_s, s2_down, nullptr,
        expert_offsets, expert_ends, tile_queue, tile_meta, nullptr, nullptr, out_bf16, N, K
    );
}

extern "C" __global__ __launch_bounds__(160, 1) void qwen4_moe_tma_nvfp4_w13_bm16_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ A_s,
    const float* __restrict__ A_gs,
    const uint8_t* __restrict__ B_s,
    const float* __restrict__ s2_gate,
    const float* __restrict__ s2_up,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ expert_ends,
    const Qwen4TileDesc* __restrict__ tile_queue,
    const int32_t* __restrict__ tile_meta,
    uint8_t* __restrict__ mid_q,
    uint8_t* __restrict__ mid_s,
    int N,
    int K
) {
    qwen4_moe_tma_nvfp4_impl<true, 16, 128, 5>(
        &tmap_a, &tmap_b, A_s, A_gs, B_s, s2_gate, s2_up,
        expert_offsets, expert_ends, tile_queue, tile_meta, mid_q, mid_s, nullptr, N, K
    );
}

extern "C" __global__ __launch_bounds__(160, 1) void qwen4_moe_tma_nvfp4_w2_bm16_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ A_s,
    const uint8_t* __restrict__ B_s,
    const float* __restrict__ s2_down,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ expert_ends,
    const Qwen4TileDesc* __restrict__ tile_queue,
    const int32_t* __restrict__ tile_meta,
    __nv_bfloat16* __restrict__ out_bf16,
    int N,
    int K
) {
    qwen4_moe_tma_nvfp4_impl<false, 16, 256, 4>(
        &tmap_a, &tmap_b, A_s, nullptr, B_s, s2_down, nullptr,
        expert_offsets, expert_ends, tile_queue, tile_meta, nullptr, nullptr, out_bf16, N, K
    );
}

// ============================================================================
// 3. Phase 5A: 1-CTA/Token Deterministic 8-Routed + Shared-Expert Combine
//    Fused with ALL 4-Stream HC R-Inject + RMS + Next-Site MXFP8 Prep!
//    - Reads y_routed & y_shared ONCE per token instead of 4x (15.4 GB saved @ 4K)!
//    - Emits next_n_q [T, 8192] E4M3 + next_n_s [T, 256] UE8M0 directly in registers!
//    Grid: (T, 1, 1), Block: (256, 1, 1) -> 8 cols/thread, 4 threads = 1 exact MXFP8 block!
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) qwen4_moe_prefill_combine_hc_kernel(
    const __nv_bfloat16* __restrict__ y_routed,   // [M_padded, 2048]
    const int32_t* __restrict__ tok_to_sorted,    // [T * 8]
    const float* __restrict__ topk_weights,       // [T * 8]
    const __nv_bfloat16* __restrict__ y_shared,   // [T, 2048]
    const float* __restrict__ shared_gate,        // [T]
    __nv_bfloat16* R_wide,                        // [T, 4, 2048] in-place updated!
    const float* __restrict__ hc_inj,             // [T, 4]
    float* inv_rms_out,                           // [T, 4]
    uint8_t* next_n_q_opt,                        // optional [T, 8192] E4M3 (folded next HC)
    uint8_t* next_n_s_opt,                        // optional [T, 256]  UE8M0
    float eps
) {
    const int t = static_cast<int>(blockIdx.x);   // 0..T-1
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int c0 = tid * 8;
    const int blk32 = tid >> 2;                   // 0..63
    const int sub = tid & 3;                      // 0..3

    __shared__ int32_t s_slot[8];
    __shared__ float s_w[8];
    __shared__ float s_inj[4];
    __shared__ float s_sg;
    __shared__ float s_wsq[8];
    __shared__ float s_ir;
    if (tid < 8) {
        s_slot[tid] = tok_to_sorted[t * 8 + tid];
        s_w[tid] = topk_weights[t * 8 + tid];
    }
    if (tid < 4) {
        s_inj[tid] = hc_inj[t * 4 + tid];
    }
    if (tid == 0) {
        s_sg = shared_gate[t];
    }
    __syncthreads();

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    // Exact deterministic fixed order k = 0..7 + shared expert (READ ONCE across all 4 HC streams!)
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int slot = s_slot[k];
        const float wk = s_w[k];
        if (slot >= 0) {
            const uint4 raw = *reinterpret_cast<const uint4*>(y_routed + static_cast<int64_t>(slot) * 2048 + c0);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(b2[i]);
                acc[2 * i]     += __bfloat162float(__float2bfloat16_rn(f.x * wk));
                acc[2 * i + 1] += __bfloat162float(__float2bfloat16_rn(f.y * wk));
            }
        }
    }
    {
        const float sg = s_sg;
        const uint4 raw = *reinterpret_cast<const uint4*>(y_shared + static_cast<int64_t>(t) * 2048 + c0);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(b2[i]);
            acc[2 * i]     += __bfloat162float(__float2bfloat16_rn(f.x * sg));
            acc[2 * i + 1] += __bfloat162float(__float2bfloat16_rn(f.y * sg));
        }
    }
    // Round combined MoE output once to BF16 (exact match with reference y0/y1!)
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] = __bfloat162float(__float2bfloat16_rn(acc[i]));
    }

    const bool emit_mx = (next_n_q_opt != nullptr && next_n_s_opt != nullptr);
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        __nv_bfloat16* r_ptr = R_wide + (static_cast<int64_t>(t) * 4 + s) * 2048 + c0;
        const uint4 r_old_raw = *reinterpret_cast<const uint4*>(r_ptr);
        const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&r_old_raw);
        const float inj_s = s_inj[s];
        __nv_bfloat162 out2[4];
        float rn_f[8];
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 ro = __bfloat1622float2(r2[i]);
            const __nv_bfloat162 rn = __float22bfloat162_rn(make_float2(
                fmaf(inj_s, acc[2 * i], ro.x),
                fmaf(inj_s, acc[2 * i + 1], ro.y)
            ));
            out2[i] = rn;
            const float2 rnf = __bfloat1622float2(rn);
            rn_f[2 * i] = rnf.x;
            rn_f[2 * i + 1] = rnf.y;
            sq = fmaf(rnf.x, rnf.x, fmaf(rnf.y, rnf.y, sq));
        }
        *reinterpret_cast<uint4*>(r_ptr) = *reinterpret_cast<const uint4*>(out2);

        sq = warp_reduce_sum(sq);
        if ((tid & 31) == 0) s_wsq[tid >> 5] = sq;
        __syncthreads();
        if (tid == 0) {
            const float tot = s_wsq[0] + s_wsq[1] + s_wsq[2] + s_wsq[3]
                            + s_wsq[4] + s_wsq[5] + s_wsq[6] + s_wsq[7];
            const float ir = rsqrtf(tot * (1.0f / 2048.0f) + eps);
            inv_rms_out[t * 4 + s] = ir;
            s_ir = ir;
        }
        __syncthreads();

        if (emit_mx) {
            const float ir = s_ir;
            float v[8];
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                v[i] = rn_f[i] * ir;
                amax = fmaxf(amax, fabsf(v[i]));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            uint8_t ue8m0;
            float inv_scale;
            compute_ue8m0_scale(amax, ue8m0, inv_scale);
            const int blk_g = t * 256 + s * 64 + blk32;
            if (sub == 0) next_n_s_opt[blk_g] = ue8m0;
            const uint16_t p0 = cvt_e4m3x2_f32(v[0] * inv_scale, v[1] * inv_scale);
            const uint16_t p1 = cvt_e4m3x2_f32(v[2] * inv_scale, v[3] * inv_scale);
            const uint16_t p2 = cvt_e4m3x2_f32(v[4] * inv_scale, v[5] * inv_scale);
            const uint16_t p3 = cvt_e4m3x2_f32(v[6] * inv_scale, v[7] * inv_scale);
            uint2 out8;
            out8.x = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
            out8.y = static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16);
            *reinterpret_cast<uint2*>(next_n_q_opt + static_cast<int64_t>(blk_g) * 32 + sub * 8) = out8;
        }
    }
}

// ============================================================================
// 3B. Phase 5A: 1-CTA/Token Post-Attn HC Inject + RMS + Fused Next-Site MXFP8 Prep!
//     Reads y_in [T, 2048] ONCE instead of 4x, updates all 4 R streams, and emits
//     next_n_q [T, 8192] E4M3 + next_n_s [T, 256] UE8M0 directly in registers!
//     Grid: (T, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) qwen4_hc_inject_rms_mxfp8_prefill_kernel(
    __nv_bfloat16* R_wide,                        // [T, 4, 2048] in-place updated!
    const __nv_bfloat16* __restrict__ y_in,       // [T, 2048]
    const float* __restrict__ hc_inj,             // [T, 4]
    float* inv_rms_out,                           // [T, 4]
    uint8_t* next_n_q_opt,                        // optional [T, 8192] E4M3 (folded next HC)
    uint8_t* next_n_s_opt,                        // optional [T, 256]  UE8M0
    float eps
) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int c0 = tid * 8;
    const int blk32 = tid >> 2;
    const int sub = tid & 3;

    __shared__ float s_inj[4];
    __shared__ float s_wsq[8];
    __shared__ float s_ir;
    if (tid < 4) s_inj[tid] = hc_inj[t * 4 + tid];
    __syncthreads();

    const uint4 y_raw = *reinterpret_cast<const uint4*>(y_in + static_cast<int64_t>(t) * 2048 + c0);
    const __nv_bfloat162* y2 = reinterpret_cast<const __nv_bfloat162*>(&y_raw);
    float yf[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(y2[i]);
        yf[2 * i] = f.x;
        yf[2 * i + 1] = f.y;
    }

    const bool emit_mx = (next_n_q_opt != nullptr && next_n_s_opt != nullptr);
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        __nv_bfloat16* r_ptr = R_wide + (static_cast<int64_t>(t) * 4 + s) * 2048 + c0;
        const uint4 r_old_raw = *reinterpret_cast<const uint4*>(r_ptr);
        const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&r_old_raw);
        const float inj_s = s_inj[s];
        __nv_bfloat162 out2[4];
        float rn_f[8];
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 ro = __bfloat1622float2(r2[i]);
            const __nv_bfloat162 rn = __float22bfloat162_rn(make_float2(
                fmaf(inj_s, yf[2 * i], ro.x),
                fmaf(inj_s, yf[2 * i + 1], ro.y)
            ));
            out2[i] = rn;
            const float2 rnf = __bfloat1622float2(rn);
            rn_f[2 * i] = rnf.x;
            rn_f[2 * i + 1] = rnf.y;
            sq = fmaf(rnf.x, rnf.x, fmaf(rnf.y, rnf.y, sq));
        }
        *reinterpret_cast<uint4*>(r_ptr) = *reinterpret_cast<const uint4*>(out2);

        sq = warp_reduce_sum(sq);
        if ((tid & 31) == 0) s_wsq[tid >> 5] = sq;
        __syncthreads();
        if (tid == 0) {
            const float tot = s_wsq[0] + s_wsq[1] + s_wsq[2] + s_wsq[3]
                            + s_wsq[4] + s_wsq[5] + s_wsq[6] + s_wsq[7];
            const float ir = rsqrtf(tot * (1.0f / 2048.0f) + eps);
            inv_rms_out[t * 4 + s] = ir;
            s_ir = ir;
        }
        __syncthreads();

        if (emit_mx) {
            const float ir = s_ir;
            float v[8];
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                v[i] = rn_f[i] * ir;
                amax = fmaxf(amax, fabsf(v[i]));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            uint8_t ue8m0;
            float inv_scale;
            compute_ue8m0_scale(amax, ue8m0, inv_scale);
            const int blk_g = t * 256 + s * 64 + blk32;
            if (sub == 0) next_n_s_opt[blk_g] = ue8m0;
            const uint16_t p0 = cvt_e4m3x2_f32(v[0] * inv_scale, v[1] * inv_scale);
            const uint16_t p1 = cvt_e4m3x2_f32(v[2] * inv_scale, v[3] * inv_scale);
            const uint16_t p2 = cvt_e4m3x2_f32(v[4] * inv_scale, v[5] * inv_scale);
            const uint16_t p3 = cvt_e4m3x2_f32(v[6] * inv_scale, v[7] * inv_scale);
            uint2 out8;
            out8.x = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
            out8.y = static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16);
            *reinterpret_cast<uint2*>(next_n_q_opt + static_cast<int64_t>(blk_g) * 32 + sub * 8) = out8;
        }
    }
}

// ============================================================================
// 4. Shared-Expert 8-Row Pair-Interleaved SwiGLU -> MXFP8 Quantizer!
//    Reads shared_w13_out [T, 64_grp, 16_rows] BF16 -> writes mid_q [T, 512] E4M3 + mid_s [T, 16] UE8M0
//    Grid: (ceil(T * 16 / 64), 1, 1), Block: (256, 1, 1) -> 4 threads per 32-elem MXFP8 block!
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) qwen4_swiglu_pair8_to_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ w13_out, // [T, 1024] = [T, 64_grp, 16_rows]
    uint8_t* __restrict__ mid_q,               // [T, 512] E4M3
    uint8_t* __restrict__ mid_s,               // [T, 16]  UE8M0
    int T
) {
    const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int blk = tid >> 2;  // 0 .. T * 16 - 1 (each blk = 32 output cols = 4 groups of 8!)
    const int sub = tid & 3;   // 0..3 -> 1 group of 8 (gate[0..7], up[0..7])!
    if (blk >= T * 16) return;

    const int t = blk >> 4;
    const int grp = ((blk & 15) << 2) + sub; // 0..63
    const __nv_bfloat16* base = w13_out + static_cast<int64_t>(t) * 1024 + grp * 16;
    const uint4 g_raw = *reinterpret_cast<const uint4*>(base);
    const uint4 u_raw = *reinterpret_cast<const uint4*>(base + 8);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&g_raw);
    const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&u_raw);

    float v[8];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 gf = __bfloat1622float2(g2[i]);
        const float2 uf = __bfloat1622float2(u2[i]);
        const float h0 = __bfloat162float(__float2bfloat16_rn(silu_f32(gf.x) * uf.x));
        const float h1 = __bfloat162float(__float2bfloat16_rn(silu_f32(gf.y) * uf.y));
        v[2 * i] = h0;
        v[2 * i + 1] = h1;
        amax = fmaxf(amax, fmaxf(fabsf(h0), fabsf(h1)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    uint8_t ue8m0;
    float inv_scale;
    compute_ue8m0_scale(amax, ue8m0, inv_scale);
    if (sub == 0) mid_s[blk] = ue8m0;

    const uint16_t p0 = cvt_e4m3x2_f32(v[0] * inv_scale, v[1] * inv_scale);
    const uint16_t p1 = cvt_e4m3x2_f32(v[2] * inv_scale, v[3] * inv_scale);
    const uint16_t p2 = cvt_e4m3x2_f32(v[4] * inv_scale, v[5] * inv_scale);
    const uint16_t p3 = cvt_e4m3x2_f32(v[6] * inv_scale, v[7] * inv_scale);
    uint2 out8;
    out8.x = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    out8.y = static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16);
    *reinterpret_cast<uint2*>(mid_q + static_cast<int64_t>(blk) * 32 + sub * 8) = out8;
}

// ============================================================================
// 5. Hyper-Connection Prefill Glue Kernels (for QMMA.SF 967-TFLOPS HC!)
// ============================================================================

// 5A: Prepare R [T, 4, 2048] * inv_rms [T, 4] (* optional (1+w_norm)) -> MXFP8 [T, 8192]!
// Grid: (ceil(T * 256 / 64), 1, 1), Block: (256, 1, 1) -> 4 threads per 32-elem MXFP8 block!
extern "C" __global__ void __launch_bounds__(256) qwen4_hc_prep_mxfp8_prefill_kernel(
    const __nv_bfloat16* __restrict__ R_wide,     // [T, 4, 2048]
    const float* __restrict__ inv_rms,            // [T, 4]
    const __nv_bfloat16* __restrict__ w_norm_opt, // [4, 2048] or nullptr if offline-folded!
    uint8_t* __restrict__ n_q,                    // [T, 8192] E4M3
    uint8_t* __restrict__ n_s,                    // [T, 256]  UE8M0
    int T
) {
    const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int blk = tid >> 2;  // 0 .. T * 256 - 1
    const int sub = tid & 3;   // 0..3 -> 8 elems
    if (blk >= T * 256) return;

    const int t = blk >> 8;
    const int blk_in_t = blk & 255; // 0..255 (64 blocks per stream)
    const int s = blk_in_t >> 6;    // 0..3
    const int col_in_r = blk_in_t * 32 + sub * 8;
    const float ir = inv_rms[t * 4 + s];

    const uint4 r_raw = *reinterpret_cast<const uint4*>(R_wide + static_cast<int64_t>(t) * 8192 + col_in_r);
    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&r_raw);
    float v[8];
    float amax = 0.0f;

    if (w_norm_opt != nullptr) {
        const uint4 w_raw = *reinterpret_cast<const uint4*>(w_norm_opt + col_in_r);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w_raw);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 rf = __bfloat1622float2(r2[i]);
            const float2 wf = __bfloat1622float2(w2[i]);
            const float n0 = __bfloat162float(__float2bfloat16_rn(rf.x * ir * (1.0f + wf.x)));
            const float n1 = __bfloat162float(__float2bfloat16_rn(rf.y * ir * (1.0f + wf.y)));
            v[2 * i] = n0;
            v[2 * i + 1] = n1;
            amax = fmaxf(amax, fmaxf(fabsf(n0), fabsf(n1)));
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 rf = __bfloat1622float2(r2[i]);
            const float n0 = rf.x * ir;
            const float n1 = rf.y * ir;
            v[2 * i] = n0;
            v[2 * i + 1] = n1;
            amax = fmaxf(amax, fmaxf(fabsf(n0), fabsf(n1)));
        }
    }

    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    uint8_t ue8m0;
    float inv_scale;
    compute_ue8m0_scale(amax, ue8m0, inv_scale);
    if (sub == 0) n_s[blk] = ue8m0;

    const uint16_t p0 = cvt_e4m3x2_f32(v[0] * inv_scale, v[1] * inv_scale);
    const uint16_t p1 = cvt_e4m3x2_f32(v[2] * inv_scale, v[3] * inv_scale);
    const uint16_t p2 = cvt_e4m3x2_f32(v[4] * inv_scale, v[5] * inv_scale);
    const uint16_t p3 = cvt_e4m3x2_f32(v[6] * inv_scale, v[7] * inv_scale);
    uint2 out8;
    out8.x = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    out8.y = static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16);
    *reinterpret_cast<uint2*>(n_q + static_cast<int64_t>(blk) * 32 + sub * 8) = out8;
}

// 5B: HC down_inj epilogue: reads down_out [T, out_rows] BF16 ->
//     writes a_q [T, 256] E4M3 + a_s [T, 8] UE8M0 (silu(x * 0.25)) AND inj_out [T, 4] (2*sigmoid(x*0.25))!
// Grid: (T, 1, 1), Block: (32, 1, 1) -> 4 threads per 32-elem MXFP8 block (8 blocks = 256 elems)!
extern "C" __global__ void __launch_bounds__(32) qwen4_hc_down_epilogue_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ down_out, // [T, out_rows] (out_rows = 260 or 256)
    uint8_t* __restrict__ a_q,                  // [T, 256] E4M3
    uint8_t* __restrict__ a_s,                  // [T, 8]   UE8M0
    float* __restrict__ inj_out,                // [T, 4] FP32 (or nullptr when out_rows == 256)
    int out_rows,
    int T
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int lane = static_cast<int>(threadIdx.x); // 0..31
    const int blk = lane >> 2; // 0..7
    const int sub = lane & 3;  // 0..3 -> 8 elems

    const __nv_bfloat16* row = down_out + static_cast<int64_t>(t) * out_rows;
    // Note: when out_rows == 260, row stride is 520 B (8-byte aligned, NOT 16-byte aligned!),
    // so load two uint2s instead of a single uint4.
    const uint2 raw0 = *reinterpret_cast<const uint2*>(row + lane * 8);
    const uint2 raw1 = *reinterpret_cast<const uint2*>(row + lane * 8 + 4);
    const uint4 raw = make_uint4(raw0.x, raw0.y, raw1.x, raw1.y);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);

    float v[8];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(b2[i]);
        const float a0 = __bfloat162float(__float2bfloat16_rn(silu_f32(f.x * 0.25f)));
        const float a1 = __bfloat162float(__float2bfloat16_rn(silu_f32(f.y * 0.25f)));
        v[2 * i] = a0;
        v[2 * i + 1] = a1;
        amax = fmaxf(amax, fmaxf(fabsf(a0), fabsf(a1)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    uint8_t ue8m0;
    float inv_scale;
    compute_ue8m0_scale(amax, ue8m0, inv_scale);
    if (sub == 0) a_s[t * 8 + blk] = ue8m0;

    const uint16_t p0 = cvt_e4m3x2_f32(v[0] * inv_scale, v[1] * inv_scale);
    const uint16_t p1 = cvt_e4m3x2_f32(v[2] * inv_scale, v[3] * inv_scale);
    const uint16_t p2 = cvt_e4m3x2_f32(v[4] * inv_scale, v[5] * inv_scale);
    const uint16_t p3 = cvt_e4m3x2_f32(v[6] * inv_scale, v[7] * inv_scale);
    uint2 out8;
    out8.x = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    out8.y = static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16);
    *reinterpret_cast<uint2*>(a_q + static_cast<int64_t>(t) * 256 + lane * 8) = out8;

    if (out_rows > 256 && inj_out != nullptr && lane < 4) {
        const float iv = __bfloat162float(row[256 + lane]) * 0.25f;
        inj_out[t * 4 + lane] = 2.0f / (1.0f + expf(-iv));
    }
}

// 5C: HC up_mix epilogue: reads channel-interleaved up_out [T, 256_blk, 4_s, 8_lc] BF16,
//     R [T, 4, 2048], inv_rms [T, 4], w_norm [4, 2048] ->
//     writes mixed [T, 2048] BF16 + optional DFlash2 tap tee + optional fused MXFP8 mixed_q/mixed_s!
// Grid: (T, 1, 1), Block: (256, 1, 1) -> thread tid owns 8 contiguous channels (blk=tid, lc=0..7)!
// Wait: 4 consecutive threads (tid & ~3 .. +3) own 32 contiguous channels = 1 EXACT MXFP8 block!
extern "C" __global__ void __launch_bounds__(256) qwen4_hc_up_mix_epilogue_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ up_out,   // [T, 256_blk, 4_s, 8_lc] = [T, 8192]
    const __nv_bfloat16* __restrict__ R_wide,   // [T, 4, 2048]
    const float* __restrict__ inv_rms,          // [T, 4]
    const __nv_bfloat16* __restrict__ w_norm,   // [4, 2048]
    __nv_bfloat16* __restrict__ mixed_out,      // [T, 2048] BF16
    __nv_bfloat16* __restrict__ dflash_tap_opt, // [T, tap_stride] or nullptr
    int tap_stride,
    int tap_col_offset,
    uint8_t* __restrict__ mixed_q_opt,          // optional [T, 2048] E4M3
    uint8_t* __restrict__ mixed_s_opt,          // optional [T, 64]   UE8M0
    int T
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    const int tid = static_cast<int>(threadIdx.x); // 0..255 = blk index (8 channels!)
    const int c0 = tid * 8;

    __shared__ float s_ir[4];
    if (tid < 4) s_ir[tid] = inv_rms[t * 4 + tid];
    __syncthreads();

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const __nv_bfloat16* up_blk = up_out + static_cast<int64_t>(t) * 8192 + tid * 32;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float ir = s_ir[s];
        const uint4 u_raw = *reinterpret_cast<const uint4*>(up_blk + s * 8);
        const uint4 r_raw = *reinterpret_cast<const uint4*>(R_wide + (static_cast<int64_t>(t) * 4 + s) * 2048 + c0);
        const uint4 w_raw = *reinterpret_cast<const uint4*>(w_norm + s * 2048 + c0);
        const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&u_raw);
        const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&r_raw);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w_raw);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 uf = __bfloat1622float2(u2[i]);
            const float2 rf = __bfloat1622float2(r2[i]);
            const float2 wf = __bfloat1622float2(w2[i]);
            const float g0 = 1.0f / (1.0f + expf(-uf.x));
            const float g1 = 1.0f / (1.0f + expf(-uf.y));
            const float n0 = __bfloat162float(__float2bfloat16_rn(rf.x * ir * (1.0f + wf.x)));
            const float n1 = __bfloat162float(__float2bfloat16_rn(rf.y * ir * (1.0f + wf.y)));
            acc[2 * i]     = fmaf(g0, n0, acc[2 * i]);
            acc[2 * i + 1] = fmaf(g1, n1, acc[2 * i + 1]);
        }
    }

    __nv_bfloat162 out2[4];
    float v[8];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __nv_bfloat162 b = __float22bfloat162_rn(make_float2(acc[2 * i] * 0.25f, acc[2 * i + 1] * 0.25f));
        out2[i] = b;
        const float2 bf = __bfloat1622float2(b);
        v[2 * i] = bf.x;
        v[2 * i + 1] = bf.y;
        amax = fmaxf(amax, fmaxf(fabsf(bf.x), fabsf(bf.y)));
    }
    const uint4 out_u4 = *reinterpret_cast<const uint4*>(out2);
    *reinterpret_cast<uint4*>(mixed_out + static_cast<int64_t>(t) * 2048 + c0) = out_u4;
    if (dflash_tap_opt != nullptr) {
        *reinterpret_cast<uint4*>(dflash_tap_opt + static_cast<int64_t>(t) * tap_stride + tap_col_offset + c0) = out_u4;
    }

    if (mixed_q_opt != nullptr && mixed_s_opt != nullptr) {
        const int blk32 = tid >> 2; // 0..63
        const int sub = tid & 3;    // 0..3
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        uint8_t ue8m0;
        float inv_scale;
        compute_ue8m0_scale(amax, ue8m0, inv_scale);
        if (sub == 0) mixed_s_opt[t * 64 + blk32] = ue8m0;
        const uint16_t p0 = cvt_e4m3x2_f32(v[0] * inv_scale, v[1] * inv_scale);
        const uint16_t p1 = cvt_e4m3x2_f32(v[2] * inv_scale, v[3] * inv_scale);
        const uint16_t p2 = cvt_e4m3x2_f32(v[4] * inv_scale, v[5] * inv_scale);
        const uint16_t p3 = cvt_e4m3x2_f32(v[6] * inv_scale, v[7] * inv_scale);
        uint2 out8;
        out8.x = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
        out8.y = static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16);
        *reinterpret_cast<uint2*>(mixed_q_opt + static_cast<int64_t>(t) * 2048 + c0) = out8;
    }
}

// ============================================================================
// 6. Fast Tensor-Core (m16n8k16 BF16->FP32) Prefill GEMM for BF16 Weights!
//    Replaces decode-only gemv_bf16 for router_w [257,2048], in_proj_ab [64,2048],
//    and ple.kv_proj [10240,2048] (50x-80x speedup on T=2048 chunks!).
//    Tile: BM=64, BN=64, BK=32 | Block: 128 threads (2x2 warps) | SMEM: 10 KiB
//    Grid: (ceil(N/64), ceil(M/64), 1) | 0 spills!
// ============================================================================
__device__ __forceinline__ void mma_m16n8k16_bf16_f32_q4(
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

extern "C" __global__ void __launch_bounds__(128, 4) qwen4_gemm_bf16_tc_kernel(
    const __nv_bfloat16* __restrict__ A, // [M, K]
    const __nv_bfloat16* __restrict__ B, // [N, K]
    void* __restrict__ C,                // [M, N] (BF16 if out_f32==0, FP32 if out_f32==1)
    int M,
    int N,
    int K,
    int out_f32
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

    __shared__ __nv_bfloat16 s_A[64][40];          // 5,120 B (padded +8 for bank-free loads)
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

    // Load indices: 128 threads x 16 elems (2 uint4) = 2048 elems = 64 x 32 tile!
    const int ld_r = tid >> 2;        // 0..31
    const int ld_c = (tid & 3) * 8;   // 0, 8, 16, 24

    for (int k0 = 0; k0 < K; k0 += 32) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int r = ld_r + s * 32;
            const int gm = m0 + r;
            const int gn = n0 + r;
            if (gm < M) {
                *reinterpret_cast<uint4*>(&s_A[r][ld_c]) =
                    *reinterpret_cast<const uint4*>(A + static_cast<int64_t>(gm) * K + k0 + ld_c);
            } else {
                *reinterpret_cast<uint4*>(&s_A[r][ld_c]) = make_uint4(0u, 0u, 0u, 0u);
            }
            if (gn < N) {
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
                    mma_m16n8k16_bf16_f32_q4(
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                        a0[mi], a1[mi], a2[mi], a3[mi], b0, b1
                    );
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int gm0 = m0 + warp_m * 32 + mi * 16 + g;
        const int gm1 = gm0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int gn0 = n0 + warp_n * 32 + ni * 8 + 2 * lt;
            const int gn1 = gn0 + 1;
            if (out_f32) {
                float* cf = reinterpret_cast<float*>(C);
                if (gm0 < M) {
                    if (gn0 < N) cf[static_cast<int64_t>(gm0) * N + gn0] = acc[mi][ni][0];
                    if (gn1 < N) cf[static_cast<int64_t>(gm0) * N + gn1] = acc[mi][ni][1];
                }
                if (gm1 < M) {
                    if (gn0 < N) cf[static_cast<int64_t>(gm1) * N + gn0] = acc[mi][ni][2];
                    if (gn1 < N) cf[static_cast<int64_t>(gm1) * N + gn1] = acc[mi][ni][3];
                }
            } else {
                __nv_bfloat16* cb = reinterpret_cast<__nv_bfloat16*>(C);
                if (gm0 < M) {
                    if (gn0 < N) cb[static_cast<int64_t>(gm0) * N + gn0] = __float2bfloat16_rn(acc[mi][ni][0]);
                    if (gn1 < N) cb[static_cast<int64_t>(gm0) * N + gn1] = __float2bfloat16_rn(acc[mi][ni][1]);
                }
                if (gm1 < M) {
                    if (gn0 < N) cb[static_cast<int64_t>(gm1) * N + gn0] = __float2bfloat16_rn(acc[mi][ni][2]);
                    if (gn1 < N) cb[static_cast<int64_t>(gm1) * N + gn1] = __float2bfloat16_rn(acc[mi][ni][3]);
                }
            }
        }
    }
}
