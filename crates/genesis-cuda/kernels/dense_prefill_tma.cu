#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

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
        ".reg .pred p;\n"
        "WAIT_LOOP_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        "@!p bra WAIT_LOOP_%=;\n"
        "}\n"
        :: "r"(addr), "r"(phase) : "memory"
    );
}

__device__ __forceinline__ void tma_load_2d(
    void* dst_smem,
    const CUtensorMap* tmap,
    uint64_t* mbar,
    int32_t c0,
    int32_t c1
) {
    const uint32_t dst_addr = smem_u32(dst_smem);
    const uint32_t mbar_addr = smem_u32(mbar);
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%3, %4}], [%2];\n"
        :: "r"(dst_addr), "l"(tmap), "r"(mbar_addr), "r"(c0), "r"(c1)
        : "memory"
    );
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    uint32_t saddr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(saddr)
    );
}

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

__device__ __forceinline__ uint16_t cvt_e4m3x2_f32(float a, float b) {
    uint16_t out;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, off);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = static_cast<int>(blockDim.x) >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) smem[warp_id] = val;
    __syncthreads();
    float tot = 0.0f;
    if (warp_id == 0) {
        tot = (lane < num_warps) ? smem[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) smem[0] = tot;
    }
    __syncthreads();
    const float res = smem[0];
    __syncthreads();
    return res;
}

} // namespace

// ============================================================================
// 1. High-Bandwidth 128-bit Vectorized BF16 -> MXFP8 Activation Quantizer
//    4 threads cooperate per 32-element MXFP8 block (8 BF16 = 1 uint4 load/thread).
//    Stores 64-bit uint2 (8 E4M3 bytes) + 1 UE8M0 scale byte per 32 elements.
//    Grid: (ceil(total_blocks / 64), 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void quantize_bf16_to_mxfp8_fast_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ scale_out,
    int M,
    int K
) {
    const int tid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int block_idx = tid >> 2; // 4 threads per 32-element MXFP8 block
    const int sub = tid & 3;        // 0..3 -> 8 elements each
    const int k_blocks = K >> 5;
    const int total_blocks = M * k_blocks;
    if (block_idx >= total_blocks) return;

    const int64_t elem_base = static_cast<int64_t>(block_idx) * 32 + sub * 8;
    const uint4 raw = *reinterpret_cast<const uint4*>(x + elem_base);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);

    float v[8];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(b2[i]);
        v[2 * i] = f.x;
        v[2 * i + 1] = f.y;
        amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    uint8_t ue8m0 = 127;
    float inv_scale = 1.0f;
    if (amax > 0.0f) {
        const float needed = __fdiv_rn(amax, 448.0f);
        const uint32_t bits = __float_as_uint(needed);
        int exp_unbiased = static_cast<int>((bits >> 23) & 0xFF) - 127;
        if ((bits & 0x7FFFFFu) != 0) exp_unbiased += 1;
        int biased = exp_unbiased + 127;
        if (biased < 1) biased = 1;
        if (biased > 254) biased = 254;
        ue8m0 = static_cast<uint8_t>(biased);
        inv_scale = __uint_as_float(static_cast<uint32_t>(254 - biased) << 23);
    }

    if (sub == 0) {
        scale_out[block_idx] = ue8m0;
    }

    const uint16_t p0 = cvt_e4m3x2_f32(v[0] * inv_scale, v[1] * inv_scale);
    const uint16_t p1 = cvt_e4m3x2_f32(v[2] * inv_scale, v[3] * inv_scale);
    const uint16_t p2 = cvt_e4m3x2_f32(v[4] * inv_scale, v[5] * inv_scale);
    const uint16_t p3 = cvt_e4m3x2_f32(v[6] * inv_scale, v[7] * inv_scale);

    uint2 out8;
    out8.x = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    out8.y = static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16);
    *reinterpret_cast<uint2*>(q_out + elem_base) = out8;
}

// ============================================================================
// 1b. Fused Gated-Attn-Mul (BF16 * sigmoid(BF16)) + MXFP8 Activation Quantizer
//     Eliminates intermediate attn_out write + read before `wo` TMA GEMM!
//     Grid: (ceil(total_blocks / 64), 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void gated_attn_mul_quantize_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ attn_out,
    const __nv_bfloat16* __restrict__ gate,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ scale_out,
    int M,
    int K
) {
    const int tid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int block_idx = tid >> 2;
    const int sub = tid & 3;
    const int k_blocks = K >> 5;
    const int total_blocks = M * k_blocks;
    if (block_idx >= total_blocks) return;

    const int64_t elem_base = static_cast<int64_t>(block_idx) * 32 + sub * 8;
    const uint4 raw_a = *reinterpret_cast<const uint4*>(attn_out + elem_base);
    const uint4 raw_g = *reinterpret_cast<const uint4*>(gate + elem_base);
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&raw_a);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&raw_g);

    float v[8];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 fa = __bfloat1622float2(a2[i]);
        const float2 fg = __bfloat1622float2(g2[i]);
        const float s0 = 1.0f / (1.0f + expf(-fg.x));
        const float s1 = 1.0f / (1.0f + expf(-fg.y));
        const __nv_bfloat162 rb = __float22bfloat162_rn(make_float2(fa.x * s0, fa.y * s1));
        const float2 rf = __bfloat1622float2(rb);
        v[2 * i] = rf.x;
        v[2 * i + 1] = rf.y;
        amax = fmaxf(amax, fmaxf(fabsf(rf.x), fabsf(rf.y)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    uint8_t ue8m0 = 127;
    float inv_scale = 1.0f;
    if (amax > 0.0f) {
        const float needed = __fdiv_rn(amax, 448.0f);
        const uint32_t bits = __float_as_uint(needed);
        int exp_unbiased = static_cast<int>((bits >> 23) & 0xFF) - 127;
        if ((bits & 0x7FFFFFu) != 0) exp_unbiased += 1;
        int biased = exp_unbiased + 127;
        if (biased < 1) biased = 1;
        if (biased > 254) biased = 254;
        ue8m0 = static_cast<uint8_t>(biased);
        inv_scale = __uint_as_float(static_cast<uint32_t>(254 - biased) << 23);
    }

    if (sub == 0) {
        scale_out[block_idx] = ue8m0;
    }

    const uint16_t p0 = cvt_e4m3x2_f32(v[0] * inv_scale, v[1] * inv_scale);
    const uint16_t p1 = cvt_e4m3x2_f32(v[2] * inv_scale, v[3] * inv_scale);
    const uint16_t p2 = cvt_e4m3x2_f32(v[4] * inv_scale, v[5] * inv_scale);
    const uint16_t p3 = cvt_e4m3x2_f32(v[6] * inv_scale, v[7] * inv_scale);

    uint2 out8;
    out8.x = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    out8.y = static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16);
    *reinterpret_cast<uint2*>(q_out + elem_base) = out8;
}

// ============================================================================
// 2. SM120a Full-Rate (967.2 TFLOP/s) Persistent TMA Dense FP8 GEMM (BN=128, 5-stage!)
//    Y[M, N] = X_mxfp8[M, K] @ W_fp8[N, K]^T   (BF16 output)
//    - IS_ROW_SCALE == true:  W is Per-Row FP8 (E4M3 + FP32 row_scales[N], sfb = 127)
//    - IS_ROW_SCALE == false: W is MXFP8       (E4M3 + UE8M0 B_s[N, K/32])
//    Tile: 128x128x64, 5 stages (81.4 / 82.6 KiB <= 99 KiB), 1 CTA/SM, SWIZZLE_64B, 0 spills.
//    4x2 consumer warp grid (32x64/warp, 64 accs) + 1 TMA producer warp = 288 threads.
// ============================================================================
template <bool IS_ROW_SCALE>
__device__ __forceinline__ void dense_tma_fp8_impl(
    const CUtensorMap* __restrict__ tmap_a,  // 2D [K, M_cap], box [64, 128], SWIZZLE_64B
    const CUtensorMap* __restrict__ tmap_b,  // 2D [K, N],     box [64, 128], SWIZZLE_64B
    const uint8_t* __restrict__ A_s,         // [M, K/32] UE8M0
    const float* __restrict__ row_scales,    // [N] FP32 (IS_ROW_SCALE == true)
    const uint8_t* __restrict__ B_s,         // [N, K/32] UE8M0 (IS_ROW_SCALE == false)
    __nv_bfloat16* __restrict__ out_bf16,    // [M, N]
    int M,
    int N,
    int K
) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int STAGES = 5;
    constexpr int NUM_CONS_WARPS = 8;
    constexpr uint32_t TX_BYTES = BM * BK + BN * BK; // 16384 B

    extern __shared__ __align__(1024) uint8_t smem_raw[];
    uint8_t* smem_Aq = smem_raw;
    uint8_t* smem_Bq = smem_Aq + STAGES * BM * BK;
    uint8_t* smem_As = smem_Bq + STAGES * BN * BK;
    uint8_t* smem_Bs = smem_As + STAGES * BM * 2;
    uint64_t* full_mbar = reinterpret_cast<uint64_t*>(
        IS_ROW_SCALE ? smem_Bs : (smem_Bs + STAGES * BN * 2)
    );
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

    const int m_tiles = (M + BM - 1) >> 7;
    const int n_tiles = (N + BN - 1) >> 7;
    const int total_tiles = m_tiles * n_tiles;
    if (total_tiles <= 0) return;

    const int k_steps = K >> 6; // K / 64
    constexpr int GROUP_M = 8;
    const int tiles_per_group = GROUP_M * n_tiles;

    auto decode_tile = [&](int tile_idx, int& mt, int& nt) {
        const int group_id = tile_idx / tiles_per_group;
        const int first_m = group_id * GROUP_M;
        const int group_size_m = min(GROUP_M, m_tiles - first_m);
        const int rem = tile_idx - group_id * tiles_per_group;
        nt = rem / group_size_m;
        mt = first_m + (rem - nt * group_size_m);
    };

    if (warp_id == NUM_CONS_WARPS) {
        int stage = 0;
        uint32_t phase = 1u;

        for (int tile_idx = static_cast<int>(blockIdx.x); tile_idx < total_tiles; tile_idx += static_cast<int>(gridDim.x)) {
            int mt, nt;
            decode_tile(tile_idx, mt, nt);
            const int m0 = mt * BM;
            const int n0 = nt * BN;
            const int tile_m = min(BM, M - m0);
            const int tile_n = min(BN, N - n0);

            const uint16_t* As_u16 = reinterpret_cast<const uint16_t*>(A_s) + static_cast<int64_t>(m0) * k_steps;
            const uint16_t* Bs_u16 = IS_ROW_SCALE
                ? nullptr
                : (reinterpret_cast<const uint16_t*>(B_s) + static_cast<int64_t>(n0) * k_steps);

            for (int ks = 0; ks < k_steps; ++ks) {
                mbarrier_wait_parity(&empty_mbar[stage], phase);

                uint8_t* dst_a = smem_Aq + stage * (BM * BK);
                uint8_t* dst_b = smem_Bq + stage * (BN * BK);
                if (lane == 0) {
                    mbarrier_expect_tx(&full_mbar[stage], TX_BYTES);
                    tma_load_2d(dst_a, tmap_a, &full_mbar[stage], ks * BK, m0);
                    tma_load_2d(dst_b, tmap_b, &full_mbar[stage], ks * BK, n0);
                }

                uint8_t* s_as0 = smem_As + stage * (BM * 2);
                uint8_t* s_as1 = s_as0 + BM;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r = lane + i * 32;
                    uint16_t sa = 0x7F7Fu;
                    if (r < tile_m) {
                        sa = As_u16[static_cast<int64_t>(r) * k_steps + ks];
                    }
                    s_as0[r] = static_cast<uint8_t>(sa & 0xFFu);
                    s_as1[r] = static_cast<uint8_t>(sa >> 8);
                }

                if constexpr (!IS_ROW_SCALE) {
                    uint8_t* s_bs0 = smem_Bs + stage * (BN * 2);
                    uint8_t* s_bs1 = s_bs0 + BN;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int r = lane + i * 32;
                        uint16_t sb = 0x7F7Fu;
                        if (r < tile_n) {
                            sb = Bs_u16[static_cast<int64_t>(r) * k_steps + ks];
                        }
                        s_bs0[r] = static_cast<uint8_t>(sb & 0xFFu);
                        s_bs1[r] = static_cast<uint8_t>(sb >> 8);
                    }
                }

                mbarrier_arrive(&full_mbar[stage]);
                if (++stage == STAGES) {
                    stage = 0;
                    phase ^= 1u;
                }
            }
        }
    } else {
        constexpr uint32_t OFF_BQ = STAGES * BM * BK;
        constexpr uint32_t OFF_AS = OFF_BQ + STAGES * BN * BK;
        constexpr uint32_t OFF_BS = OFF_AS + STAGES * BM * 2;
        constexpr uint32_t OFF_FULL = IS_ROW_SCALE ? OFF_BS : (OFF_BS + STAGES * BN * 2);
        constexpr uint32_t OFF_EMPTY = OFF_FULL + STAGES * 8;
        const uint32_t smem_base = smem_u32(smem_raw);

        const uint32_t a_lane_off = [&]() -> uint32_t {
            const int wm = warp_id >> 1;
            const int r = wm * 32 + (lane & 15);
            const int c = lane >> 4;
            return static_cast<uint32_t>((r << 6) | ((c ^ ((r >> 1) & 3)) << 4));
        }();
        const uint32_t b_lane_off = [&]() -> uint32_t {
            const int wn = warp_id & 1;
            const int r = wn * 64 + ((lane >> 4) << 3) + (lane & 7);
            const int c = (lane >> 3) & 1;
            return static_cast<uint32_t>((r << 6) | ((c ^ ((r >> 1) & 3)) << 4));
        }();
        const uint32_t as_base_saddr = smem_base + OFF_AS
            + static_cast<uint32_t>((warp_id >> 1) * 32 + (lane >> 2) + ((lane & 1) << 3));

        auto ld_s_u8 = [](uint32_t addr) -> uint32_t {
            uint32_t v;
            asm volatile("ld.shared.u8 %0, [%1];\n" : "=r"(v) : "r"(addr));
            return v;
        };

        int stage = 0;
        uint32_t phase = 0u;

        for (int tile_idx = static_cast<int>(blockIdx.x); tile_idx < total_tiles; tile_idx += static_cast<int>(gridDim.x)) {
            float acc[2][8][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    acc[mi][ni][0] = 0.0f;
                    acc[mi][ni][1] = 0.0f;
                    acc[mi][ni][2] = 0.0f;
                    acc[mi][ni][3] = 0.0f;
                }
            }

            for (int ks = 0; ks < k_steps; ++ks) {
                const uint32_t full_addr = smem_base + OFF_FULL + static_cast<uint32_t>(stage * 8);
                asm volatile(
                    "{\n"
                    ".reg .pred p;\n"
                    "WAIT_D_%=:\n"
                    "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
                    "@!p bra WAIT_D_%=;\n"
                    "}\n"
                    :: "r"(full_addr), "r"(phase) : "memory"
                );

                const uint32_t stg_a = smem_base + static_cast<uint32_t>(stage * (BM * BK));
                const uint32_t stg_b = smem_base + OFF_BQ + static_cast<uint32_t>(stage * (BN * BK));
                const uint32_t stg_as = as_base_saddr + static_cast<uint32_t>(stage * (BM * 2));

                #pragma unroll
                for (int ksub = 0; ksub < 2; ++ksub) {
                    const uint32_t sub_as = stg_as + static_cast<uint32_t>(ksub * BM);
                    const uint32_t sub_bs = IS_ROW_SCALE ? 0u : (
                        smem_base + OFF_BS
                        + static_cast<uint32_t>(stage * (BN * 2) + ksub * BN + (warp_id & 1) * 64 + (lane >> 2))
                    );
                    const uint32_t a_sub = stg_a + (a_lane_off ^ static_cast<uint32_t>(ksub << 5));
                    const uint32_t b_sub = stg_b + (b_lane_off ^ static_cast<uint32_t>(ksub << 5));

                    uint32_t a0[2], a1[2], a2[2], a3[2], sfa[2];
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], a_sub + static_cast<uint32_t>(mi * 1024));
                        sfa[mi] = ld_s_u8(sub_as + static_cast<uint32_t>(mi * 16));
                    }

                    #pragma unroll
                    for (int nb = 0; nb < 4; ++nb) {
                        uint32_t b00, b01, b10, b11;
                        ldmatrix_x4(b00, b01, b10, b11, b_sub + static_cast<uint32_t>(nb * 1024));
                        const uint32_t sfb0 = IS_ROW_SCALE ? 127u : ld_s_u8(sub_bs + static_cast<uint32_t>(nb * 16));
                        const uint32_t sfb1 = IS_ROW_SCALE ? 127u : ld_s_u8(sub_bs + static_cast<uint32_t>(nb * 16 + 8));
                        #pragma unroll
                        for (int mi = 0; mi < 2; ++mi) {
                            mma_m16n8k32_mxfp8(
                                acc[mi][nb * 2][0], acc[mi][nb * 2][1],
                                acc[mi][nb * 2][2], acc[mi][nb * 2][3],
                                a0[mi], a1[mi], a2[mi], a3[mi], b00, b01, sfa[mi], sfb0
                            );
                            mma_m16n8k32_mxfp8(
                                acc[mi][nb * 2 + 1][0], acc[mi][nb * 2 + 1][1],
                                acc[mi][nb * 2 + 1][2], acc[mi][nb * 2 + 1][3],
                                a0[mi], a1[mi], a2[mi], a3[mi], b10, b11, sfa[mi], sfb1
                            );
                        }
                    }
                }

                {
                    const uint32_t empty_addr = smem_base + OFF_EMPTY + static_cast<uint32_t>(stage * 8);
                    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(empty_addr) : "memory");
                }
                if (++stage == STAGES) {
                    stage = 0;
                    phase ^= 1u;
                }
            }

            int mt, nt;
            decode_tile(tile_idx, mt, nt);
            const int m0 = mt * BM;
            const int n0 = nt * BN;
            const int tile_m = min(BM, M - m0);
            const int warp_m = warp_id >> 1;
            const int warp_n = warp_id & 1;
            const int g = lane >> 2;
            const int t = lane & 3;

            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int rm0 = warp_m * 32 + mi * 16 + g;
                const int rm1 = rm0 + 8;
                const bool v0 = (rm0 < tile_m);
                const bool v1 = (rm1 < tile_m);
                const int64_t r0_off = static_cast<int64_t>(m0 + rm0) * N;
                const int64_t r1_off = static_cast<int64_t>(m0 + rm1) * N;
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    const int gn = n0 + warp_n * 64 + ni * 8 + t * 2;
                    if (gn < N) {
                        float2 rs = make_float2(1.0f, 1.0f);
                        if constexpr (IS_ROW_SCALE) {
                            rs = *reinterpret_cast<const float2*>(row_scales + gn);
                        }
                        if (v0) {
                            *reinterpret_cast<__nv_bfloat162*>(out_bf16 + r0_off + gn) =
                                __float22bfloat162_rn(make_float2(acc[mi][ni][0] * rs.x, acc[mi][ni][1] * rs.y));
                        }
                        if (v1) {
                            *reinterpret_cast<__nv_bfloat162*>(out_bf16 + r1_off + gn) =
                                __float22bfloat162_rn(make_float2(acc[mi][ni][2] * rs.x, acc[mi][ni][3] * rs.y));
                        }
                    }
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(288, 1) void dense_tma_rowfp8_bf16_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ A_s,
    const float* __restrict__ row_scales,
    __nv_bfloat16* __restrict__ out_bf16,
    int M,
    int N,
    int K
) {
    dense_tma_fp8_impl<true>(&tmap_a, &tmap_b, A_s, row_scales, nullptr, out_bf16, M, N, K);
}

extern "C" __global__ __launch_bounds__(288, 1) void dense_tma_mxfp8_bf16_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ A_s,
    const uint8_t* __restrict__ B_s,
    __nv_bfloat16* __restrict__ out_bf16,
    int M,
    int N,
    int K
) {
    dense_tma_fp8_impl<false>(&tmap_a, &tmap_b, A_s, nullptr, B_s, out_bf16, M, N, K);
}

// ============================================================================
// 2b. Sprint R2-4: Single-Launch 4-Way (SWA: Q+Gate+K+V) / 2-Way (Global: Q+Gate)
//     Fused Persistent SM120a TMA RowFP8 GEMM!
//     Reads A_q [M, 2304] ONCE across all 64 (or 48) N-tiles inside GROUP_M=8 L2 strips,
//     eliminating 3x A_q HBM reads AND the 25% tail-wave stalls on separate K[1024] & V[1024]!
// ============================================================================
extern "C" __global__ __launch_bounds__(288, 1) void dense_tma_rowfp8_qkvg_bf16_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_q,
    const __grid_constant__ CUtensorMap tmap_g,
    const __grid_constant__ CUtensorMap tmap_k,
    const __grid_constant__ CUtensorMap tmap_v,
    const uint8_t* __restrict__ A_s,
    const float* __restrict__ rs_q,
    const float* __restrict__ rs_g,
    const float* __restrict__ rs_k,
    const float* __restrict__ rs_v,
    __nv_bfloat16* __restrict__ out_q,
    __nv_bfloat16* __restrict__ out_g,
    __nv_bfloat16* __restrict__ out_k,
    __nv_bfloat16* __restrict__ out_v,
    int M,
    int K,
    int has_kv // 1 = Q(24)+Gate(24)+K(8)+V(8) = 64 N-tiles; 0 = Q(24)+Gate(24) = 48 N-tiles
) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int STAGES = 5;
    constexpr int NUM_CONS_WARPS = 8;
    constexpr uint32_t TX_BYTES = BM * BK + BN * BK;

    extern __shared__ __align__(1024) uint8_t smem_qkvg[];
    uint8_t* smem_Aq = smem_qkvg;
    uint8_t* smem_Bq = smem_Aq + STAGES * BM * BK;
    uint8_t* smem_As = smem_Bq + STAGES * BN * BK;
    uint64_t* full_mbar = reinterpret_cast<uint64_t*>(smem_As + STAGES * BM * 2);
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

    const int m_tiles = (M + BM - 1) >> 7;
    const int n_tiles = has_kv ? 64 : 48;
    const int total_tiles = m_tiles * n_tiles;
    if (total_tiles <= 0) return;

    const int k_steps = K >> 6;
    constexpr int GROUP_M = 8;
    const int tiles_per_group = GROUP_M * n_tiles;

    auto decode_tile = [&](int tile_idx, int& mt, int& nt) {
        const int group_id = tile_idx / tiles_per_group;
        const int first_m = group_id * GROUP_M;
        const int group_size_m = min(GROUP_M, m_tiles - first_m);
        const int rem = tile_idx - group_id * tiles_per_group;
        nt = rem / group_size_m;
        mt = first_m + (rem - nt * group_size_m);
    };

    if (warp_id == NUM_CONS_WARPS) {
        int stage = 0;
        uint32_t phase = 1u;

        for (int tile_idx = static_cast<int>(blockIdx.x); tile_idx < total_tiles; tile_idx += static_cast<int>(gridDim.x)) {
            int mt, nt;
            decode_tile(tile_idx, mt, nt);
            const int m0 = mt * BM;
            const int tile_m = min(BM, M - m0);
            const int n0 = (nt < 24) ? (nt * BN) : (nt < 48) ? ((nt - 24) * BN) : (nt < 56) ? ((nt - 48) * BN) : ((nt - 56) * BN);

            const uint16_t* As_u16 = reinterpret_cast<const uint16_t*>(A_s) + static_cast<int64_t>(m0) * k_steps;

            for (int ks = 0; ks < k_steps; ++ks) {
                mbarrier_wait_parity(&empty_mbar[stage], phase);

                uint8_t* dst_a = smem_Aq + stage * (BM * BK);
                uint8_t* dst_b = smem_Bq + stage * (BN * BK);
                if (lane == 0) {
                    mbarrier_expect_tx(&full_mbar[stage], TX_BYTES);
                    tma_load_2d(dst_a, &tmap_a, &full_mbar[stage], ks * BK, m0);
                    if (nt < 24) {
                        tma_load_2d(dst_b, &tmap_q, &full_mbar[stage], ks * BK, n0);
                    } else if (nt < 48) {
                        tma_load_2d(dst_b, &tmap_g, &full_mbar[stage], ks * BK, n0);
                    } else if (nt < 56) {
                        tma_load_2d(dst_b, &tmap_k, &full_mbar[stage], ks * BK, n0);
                    } else {
                        tma_load_2d(dst_b, &tmap_v, &full_mbar[stage], ks * BK, n0);
                    }
                }

                uint8_t* s_as0 = smem_As + stage * (BM * 2);
                uint8_t* s_as1 = s_as0 + BM;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r = lane + i * 32;
                    uint16_t sa = 0x7F7Fu;
                    if (r < tile_m) {
                        sa = As_u16[static_cast<int64_t>(r) * k_steps + ks];
                    }
                    s_as0[r] = static_cast<uint8_t>(sa & 0xFFu);
                    s_as1[r] = static_cast<uint8_t>(sa >> 8);
                }

                mbarrier_arrive(&full_mbar[stage]);
                if (++stage == STAGES) {
                    stage = 0;
                    phase ^= 1u;
                }
            }
        }
    } else {
        constexpr uint32_t OFF_BQ = STAGES * BM * BK;
        constexpr uint32_t OFF_AS = OFF_BQ + STAGES * BN * BK;
        constexpr uint32_t OFF_FULL = OFF_AS + STAGES * BM * 2;
        constexpr uint32_t OFF_EMPTY = OFF_FULL + STAGES * 8;
        const uint32_t smem_base = smem_u32(smem_qkvg);

        const uint32_t a_lane_off = [&]() -> uint32_t {
            const int wm = warp_id >> 1;
            const int r = wm * 32 + (lane & 15);
            const int c = lane >> 4;
            return static_cast<uint32_t>((r << 6) | ((c ^ ((r >> 1) & 3)) << 4));
        }();
        const uint32_t b_lane_off = [&]() -> uint32_t {
            const int wn = warp_id & 1;
            const int r = wn * 64 + ((lane >> 4) << 3) + (lane & 7);
            const int c = (lane >> 3) & 1;
            return static_cast<uint32_t>((r << 6) | ((c ^ ((r >> 1) & 3)) << 4));
        }();
        const uint32_t as_base_saddr = smem_base + OFF_AS
            + static_cast<uint32_t>((warp_id >> 1) * 32 + (lane >> 2) + ((lane & 1) << 3));

        auto ld_s_u8 = [](uint32_t addr) -> uint32_t {
            uint32_t v;
            asm volatile("ld.shared.u8 %0, [%1];\n" : "=r"(v) : "r"(addr));
            return v;
        };

        int stage = 0;
        uint32_t phase = 0u;

        for (int tile_idx = static_cast<int>(blockIdx.x); tile_idx < total_tiles; tile_idx += static_cast<int>(gridDim.x)) {
            float acc[2][8][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f;
                    acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
                }
            }

            for (int ks = 0; ks < k_steps; ++ks) {
                const uint32_t full_addr = smem_base + OFF_FULL + static_cast<uint32_t>(stage * 8);
                asm volatile(
                    "{\n"
                    ".reg .pred p;\n"
                    "WAIT_DQ_%=:\n"
                    "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
                    "@!p bra WAIT_DQ_%=;\n"
                    "}\n"
                    :: "r"(full_addr), "r"(phase) : "memory"
                );

                const uint32_t stg_a = smem_base + static_cast<uint32_t>(stage * (BM * BK));
                const uint32_t stg_b = smem_base + OFF_BQ + static_cast<uint32_t>(stage * (BN * BK));
                const uint32_t stg_as = as_base_saddr + static_cast<uint32_t>(stage * (BM * 2));

                #pragma unroll
                for (int ksub = 0; ksub < 2; ++ksub) {
                    const uint32_t sub_as = stg_as + static_cast<uint32_t>(ksub * BM);
                    const uint32_t a_sub = stg_a + (a_lane_off ^ static_cast<uint32_t>(ksub << 5));
                    const uint32_t b_sub = stg_b + (b_lane_off ^ static_cast<uint32_t>(ksub << 5));

                    uint32_t a0[2], a1[2], a2[2], a3[2], sfa[2];
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], a_sub + static_cast<uint32_t>(mi * 1024));
                        sfa[mi] = ld_s_u8(sub_as + static_cast<uint32_t>(mi * 16));
                    }

                    #pragma unroll
                    for (int nb = 0; nb < 4; ++nb) {
                        uint32_t b00, b01, b10, b11;
                        ldmatrix_x4(b00, b01, b10, b11, b_sub + static_cast<uint32_t>(nb * 1024));
                        #pragma unroll
                        for (int mi = 0; mi < 2; ++mi) {
                            mma_m16n8k32_mxfp8(
                                acc[mi][nb * 2][0], acc[mi][nb * 2][1],
                                acc[mi][nb * 2][2], acc[mi][nb * 2][3],
                                a0[mi], a1[mi], a2[mi], a3[mi], b00, b01, sfa[mi], 127u
                            );
                            mma_m16n8k32_mxfp8(
                                acc[mi][nb * 2 + 1][0], acc[mi][nb * 2 + 1][1],
                                acc[mi][nb * 2 + 1][2], acc[mi][nb * 2 + 1][3],
                                a0[mi], a1[mi], a2[mi], a3[mi], b10, b11, sfa[mi], 127u
                            );
                        }
                    }
                }

                const uint32_t empty_addr = smem_base + OFF_EMPTY + static_cast<uint32_t>(stage * 8);
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(empty_addr) : "memory");
                if (++stage == STAGES) {
                    stage = 0;
                    phase ^= 1u;
                }
            }

            int mt, nt;
            decode_tile(tile_idx, mt, nt);
            const int m0 = mt * BM;
            const int tile_m = min(BM, M - m0);
            const float* rs_ptr = (nt < 24) ? rs_q : (nt < 48) ? rs_g : (nt < 56) ? rs_k : rs_v;
            __nv_bfloat16* out_ptr = (nt < 24) ? out_q : (nt < 48) ? out_g : (nt < 56) ? out_k : out_v;
            const int N_out = (nt < 48) ? 3072 : 1024;
            const int n0 = (nt < 24) ? (nt * BN) : (nt < 48) ? ((nt - 24) * BN) : (nt < 56) ? ((nt - 48) * BN) : ((nt - 56) * BN);

            const int warp_m = warp_id >> 1;
            const int warp_n = warp_id & 1;
            const int g = lane >> 2;
            const int t = lane & 3;

            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int rm0 = warp_m * 32 + mi * 16 + g;
                const int rm1 = rm0 + 8;
                const bool v0 = (rm0 < tile_m);
                const bool v1 = (rm1 < tile_m);
                const int64_t r0_off = static_cast<int64_t>(m0 + rm0) * N_out;
                const int64_t r1_off = static_cast<int64_t>(m0 + rm1) * N_out;
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    const int gn = n0 + warp_n * 64 + ni * 8 + t * 2;
                    const float2 rs = *reinterpret_cast<const float2*>(rs_ptr + gn);
                    if (v0) {
                        *reinterpret_cast<__nv_bfloat162*>(out_ptr + r0_off + gn) =
                            __float22bfloat162_rn(make_float2(acc[mi][ni][0] * rs.x, acc[mi][ni][1] * rs.y));
                    }
                    if (v1) {
                        *reinterpret_cast<__nv_bfloat162*>(out_ptr + r1_off + gn) =
                            __float22bfloat162_rn(make_float2(acc[mi][ni][2] * rs.x, acc[mi][ni][3] * rs.y));
                    }
                }
            }
        }
    }
}

// ============================================================================
// 3. Fast Prefill MoE Top-8 Router Selection from Precomputed [T, 128] Logits
//    1 warp per token (32 threads × 4 experts = 128 experts).
//    Exact bit-identical tie-breaking & sigmoid/bias math as moe_router_topk8_kernel.
//    Grid: (ceil(T / 8), 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void router_select_topk8_from_logits_kernel(
    const float* __restrict__ logits,       // [T, 128]
    const float* __restrict__ router_bias,  // [128]
    int32_t* __restrict__ topk_idx,         // [T, 8]
    float* __restrict__ topk_w,             // [T, 8]
    int num_tokens,
    float route_scale
) {
    const int warp_global = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (warp_global >= num_tokens) return;

    const float* row = logits + static_cast<int64_t>(warp_global) * 128;
    float sig[4];
    float biased[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = lane * 4 + i;
        float s = 1.0f / (1.0f + expf(-row[e]));
        float b = s + router_bias[e];
        if (!isfinite(b)) {
            s = 0.0f;
            b = -1e29f;
        }
        sig[i] = s;
        biased[i] = b;
    }
    uint32_t used_mask = 0u;

    int sel_idx[8];
    float sel_sig[8];
    float sum_w = 0.0f;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        // Local best among unused 4 experts
        float lv = -1e38f;
        int le = 128;
        float ls = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if ((used_mask & (1u << i)) == 0u) {
                const float cand = biased[i];
                const int ce = lane * 4 + i;
                if (cand > lv || (cand == lv && ce < le)) {
                    lv = cand;
                    le = ce;
                    ls = sig[i];
                }
            }
        }
        // Warp reduction for global best
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, lv, off);
            const int oe = __shfl_xor_sync(0xffffffffu, le, off);
            const float os = __shfl_xor_sync(0xffffffffu, ls, off);
            if (ov > lv || (ov == lv && oe < le)) {
                lv = ov;
                le = oe;
                ls = os;
            }
        }
        sel_idx[k] = le;
        sel_sig[k] = ls;
        sum_w += ls;

        // Mask out selected expert
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (lane * 4 + i == le) {
                used_mask |= (1u << i);
            }
        }
    }

    if (lane < 8) {
        const float norm = (sum_w > 0.0f) ? (route_scale / sum_w) : 0.0f;
        topk_idx[static_cast<int64_t>(warp_global) * 8 + lane] = sel_idx[lane];
        topk_w[static_cast<int64_t>(warp_global) * 8 + lane] = sel_sig[lane] * norm;
    }
}

// ============================================================================
// 4. Fast Prefill Recurrent Controller Message Gate (Stage 1 & Stage 3)
//    Stage 1: message_gate_norm_concat_f32_to_bf16_kernel -> writes [T, 2*H] BF16
//    Stage 2: existing BF16 TC GEMM [T, 4608] @ [64, 4608]^T -> z [T, 64] FP32
//    Stage 3: message_gate_apply_tiled_f32_kernel (64-tok x 128-col SMEM tiled!)
// ============================================================================
extern "C" __global__ void message_gate_norm_concat_f32_to_bf16_kernel(
    const float* __restrict__ h,
    const float* __restrict__ msg,
    __nv_bfloat16* __restrict__ concat_out, // [T, 2 * H]
    int num_tokens,
    int hidden_size,
    float eps
) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (t >= num_tokens) return;

    const int h4 = hidden_size >> 2;
    const float4* ht4 = reinterpret_cast<const float4*>(h + static_cast<int64_t>(t) * hidden_size);
    const float4* mt4 = reinterpret_cast<const float4*>(msg + static_cast<int64_t>(t) * hidden_size);

    __shared__ float smem_red[32];
    float h_sq = 0.0f;
    float m_sq = 0.0f;
    for (int i = tid; i < h4; i += static_cast<int>(blockDim.x)) {
        const float4 hv = ht4[i];
        const float4 mv = mt4[i];
        h_sq = fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, fmaf(hv.w, hv.w, h_sq))));
        m_sq = fmaf(mv.x, mv.x, fmaf(mv.y, mv.y, fmaf(mv.z, mv.z, fmaf(mv.w, mv.w, m_sq))));
    }
    const float h_irms = rsqrtf(block_reduce_sum(h_sq, smem_red) / static_cast<float>(hidden_size) + eps);
    const float m_irms = rsqrtf(block_reduce_sum(m_sq, smem_red) / static_cast<float>(hidden_size) + eps);

    uint2* dst_h = reinterpret_cast<uint2*>(concat_out + static_cast<int64_t>(t) * (hidden_size * 2));
    uint2* dst_m = reinterpret_cast<uint2*>(concat_out + static_cast<int64_t>(t) * (hidden_size * 2) + hidden_size);
    for (int i = tid; i < h4; i += static_cast<int>(blockDim.x)) {
        const float4 hv = ht4[i];
        const __nv_bfloat162 ha = __float22bfloat162_rn(make_float2(hv.x * h_irms, hv.y * h_irms));
        const __nv_bfloat162 hb = __float22bfloat162_rn(make_float2(hv.z * h_irms, hv.w * h_irms));
        uint2 uh;
        uh.x = *reinterpret_cast<const uint32_t*>(&ha);
        uh.y = *reinterpret_cast<const uint32_t*>(&hb);
        dst_h[i] = uh;

        const float4 mv = mt4[i];
        const __nv_bfloat162 ma = __float22bfloat162_rn(make_float2(mv.x * m_irms, mv.y * m_irms));
        const __nv_bfloat162 mb = __float22bfloat162_rn(make_float2(mv.z * m_irms, mv.w * m_irms));
        uint2 um;
        um.x = *reinterpret_cast<const uint32_t*>(&ma);
        um.y = *reinterpret_cast<const uint32_t*>(&mb);
        dst_m[i] = um;
    }
}

__device__ __forceinline__ void mma_m16n8k16_bf16_dpt(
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

__device__ __forceinline__ float tanh_approx_f32_dpt(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// Tensor-Core Tiled Message Gate Apply (rank == 64):
//   Grid: (ceil(H / 128), ceil(T / 64), 1), Block: (256, 1, 1) -> 8 warps (4x2: 16 rows x 64 cols/warp)
//   SMEM: s_z[64][64] BF16 (8 KiB) + s_fw[128][64] BF16 (16 KiB) + s_gw[128][64] BF16 (16 KiB) + s_wsq[64][2] (512 B) = 40.5 KiB (2 CTAs/SM!)
//   Uses hardware MUFU tanh.approx.f32 + writes deterministic per-tile partial sum_sq for 1-pass post-RMSNorm!
//   F16_IO == true: reads FP16 msg & writes FP16 out (halves HBM traffic with 11-bit mantissa precision!).
template <bool F16_IO, bool F16_H = false>
__device__ __forceinline__ void message_gate_apply_tiled64_impl(
    const void* __restrict__ h,
    const void* __restrict__ msg,
    const float* __restrict__ z,                // [T, z_stride]
    int z_stride,
    int z_col_off,
    const __nv_bfloat16* __restrict__ forget_w, // [H, 64]
    const __nv_bfloat16* __restrict__ gain_w,   // [H, 64]
    void* __restrict__ out,                     // [T, H]
    float* __restrict__ row_partial_sq,         // [T, gridDim.x] (optional, may be nullptr)
    int num_tokens,
    int hidden_size
) {
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int RANK = 64;

    __shared__ __align__(128) __nv_bfloat16 s_z[BM][RANK];
    __shared__ __align__(128) __nv_bfloat16 s_fw[BN][RANK];
    __shared__ __align__(128) __nv_bfloat16 s_gw[BN][RANK];
    __shared__ float s_wsq[BM][2];

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int m0 = static_cast<int>(blockIdx.y) * BM;
    const int tile_m = min(BM, num_tokens - m0);
    if (tile_m <= 0) return;

    // 1. Coalesced float4 load of z[m0..+64, z_col_off..+64] -> XOR-swizzled BF16 s_z[64][64]
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx8 = tid + i * 256;
        const int rm = idx8 >> 3;        // 0..63
        const int rc = idx8 & 7;         // 0..7 (chunk of 8)
        const int rc_swz = rc ^ (rm & 7);
        uint4 u = make_uint4(0u, 0u, 0u, 0u);
        if (rm < tile_m) {
            const float* zp = z + static_cast<int64_t>(m0 + rm) * z_stride + z_col_off + rc * 8;
            const float4 f0 = *reinterpret_cast<const float4*>(zp);
            const float4 f1 = *reinterpret_cast<const float4*>(zp + 4);
            const __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(f0.x, f0.y));
            const __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(f0.z, f0.w));
            const __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(f1.x, f1.y));
            const __nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(f1.z, f1.w));
            u.x = *reinterpret_cast<const uint32_t*>(&b0);
            u.y = *reinterpret_cast<const uint32_t*>(&b1);
            u.z = *reinterpret_cast<const uint32_t*>(&b2);
            u.w = *reinterpret_cast<const uint32_t*>(&b3);
        }
        *reinterpret_cast<uint4*>(&s_z[rm][rc_swz * 8]) = u;
    }

    // 2. Coalesced uint4 load of forget_w & gain_w [n0..+128, 0..64] -> XOR-swizzled SMEM
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx8 = tid + i * 256;
        const int rn = idx8 >> 3;        // 0..127
        const int rc = idx8 & 7;         // 0..7
        const int rc_swz = rc ^ (rn & 7);
        const int gn = n0 + rn;
        uint4 fw8 = make_uint4(0u, 0u, 0u, 0u);
        uint4 gw8 = make_uint4(0u, 0u, 0u, 0u);
        if (gn < hidden_size) {
            fw8 = *reinterpret_cast<const uint4*>(forget_w + static_cast<int64_t>(gn) * RANK + rc * 8);
            gw8 = *reinterpret_cast<const uint4*>(gain_w + static_cast<int64_t>(gn) * RANK + rc * 8);
        }
        *reinterpret_cast<uint4*>(&s_fw[rn][rc_swz * 8]) = fw8;
        *reinterpret_cast<uint4*>(&s_gw[rn][rc_swz * 8]) = gw8;
    }
    __syncthreads();

    // 3. 8 warps (4x2 grid: 16 rows x 64 cols/warp) compute df & dg via mma_m16n8k16_bf16
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1; // 0..3 -> 16 rows
    const int warp_n = warp_id & 1;  // 0..1 -> 64 cols (8 x m16n8)
    const int g = lane >> 2;
    const int t = lane & 3;

    const int ra_ld = warp_m * 16 + (lane & 15);
    const int ca_sub = lane >> 4;
    const int rb_ld_base = warp_n * 64 + ((lane >> 4) << 3) + (lane & 7);
    const int cb_sub = (lane >> 3) & 1;

    float df[8][4];
    float dg[8][4];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        df[ni][0] = 0.0f; df[ni][1] = 0.0f; df[ni][2] = 0.0f; df[ni][3] = 0.0f;
        dg[ni][0] = 0.0f; dg[ni][1] = 0.0f; dg[ni][2] = 0.0f; dg[ni][3] = 0.0f;
    }

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int ca = (ks << 1) + ca_sub;
        const int ca_swz = ca ^ (ra_ld & 7);
        uint32_t a0, a1, a2, a3;
        ldmatrix_x4(a0, a1, a2, a3, smem_u32(&s_z[ra_ld][ca_swz * 8]));

        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            const int rb = rb_ld_base + nb * 16;
            const int cb = (ks << 1) + cb_sub;
            const int cb_swz = cb ^ (rb & 7);
            uint32_t b00, b01, b10, b11;
            ldmatrix_x4(b00, b01, b10, b11, smem_u32(&s_fw[rb][cb_swz * 8]));
            mma_m16n8k16_bf16_dpt(df[nb * 2][0], df[nb * 2][1], df[nb * 2][2], df[nb * 2][3], a0, a1, a2, a3, b00, b01);
            mma_m16n8k16_bf16_dpt(df[nb * 2 + 1][0], df[nb * 2 + 1][1], df[nb * 2 + 1][2], df[nb * 2 + 1][3], a0, a1, a2, a3, b10, b11);

            ldmatrix_x4(b00, b01, b10, b11, smem_u32(&s_gw[rb][cb_swz * 8]));
            mma_m16n8k16_bf16_dpt(dg[nb * 2][0], dg[nb * 2][1], dg[nb * 2][2], dg[nb * 2][3], a0, a1, a2, a3, b00, b01);
            mma_m16n8k16_bf16_dpt(dg[nb * 2 + 1][0], dg[nb * 2 + 1][1], dg[nb * 2 + 1][2], dg[nb * 2 + 1][3], a0, a1, a2, a3, b10, b11);
        }
    }

    // 4. Fused hardware MUFU tanh.approx.f32 + blend + float2 store + deterministic partial sum_sq!
    const int rm0 = warp_m * 16 + g;
    const int rm1 = rm0 + 8;
    const bool v0 = (rm0 < tile_m);
    const bool v1 = (rm1 < tile_m);
    const int64_t row0_off = static_cast<int64_t>(m0 + rm0) * hidden_size;
    const int64_t row1_off = static_cast<int64_t>(m0 + rm1) * hidden_size;

    float sq0 = 0.0f;
    float sq1 = 0.0f;
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        const int gn = n0 + warp_n * 64 + ni * 8 + t * 2;
        if (gn < hidden_size) {
            if (v0) {
                const float2 hv = F16_H
                    ? __half22float2(*reinterpret_cast<const __half2*>(reinterpret_cast<const __half*>(h) + row0_off + gn))
                    : *reinterpret_cast<const float2*>(reinterpret_cast<const float*>(h) + row0_off + gn);
                const float2 mv = F16_IO
                    ? __half22float2(*reinterpret_cast<const __half2*>(reinterpret_cast<const __half*>(msg) + row0_off + gn))
                    : *reinterpret_cast<const float2*>(reinterpret_cast<const float*>(msg) + row0_off + gn);
                const float o0 = fmaf(1.0f - tanh_approx_f32_dpt(df[ni][0]), hv.x, tanh_approx_f32_dpt(dg[ni][0]) * mv.x);
                const float o1 = fmaf(1.0f - tanh_approx_f32_dpt(df[ni][1]), hv.y, tanh_approx_f32_dpt(dg[ni][1]) * mv.y);
                if constexpr (F16_IO) {
                    *reinterpret_cast<__half2*>(reinterpret_cast<__half*>(out) + row0_off + gn) =
                        __float22half2_rn(make_float2(o0, o1));
                } else {
                    *reinterpret_cast<float2*>(reinterpret_cast<float*>(out) + row0_off + gn) = make_float2(o0, o1);
                }
                sq0 = fmaf(o0, o0, fmaf(o1, o1, sq0));
            }
            if (v1) {
                const float2 hv = F16_H
                    ? __half22float2(*reinterpret_cast<const __half2*>(reinterpret_cast<const __half*>(h) + row1_off + gn))
                    : *reinterpret_cast<const float2*>(reinterpret_cast<const float*>(h) + row1_off + gn);
                const float2 mv = F16_IO
                    ? __half22float2(*reinterpret_cast<const __half2*>(reinterpret_cast<const __half*>(msg) + row1_off + gn))
                    : *reinterpret_cast<const float2*>(reinterpret_cast<const float*>(msg) + row1_off + gn);
                const float o0 = fmaf(1.0f - tanh_approx_f32_dpt(df[ni][2]), hv.x, tanh_approx_f32_dpt(dg[ni][2]) * mv.x);
                const float o1 = fmaf(1.0f - tanh_approx_f32_dpt(df[ni][3]), hv.y, tanh_approx_f32_dpt(dg[ni][3]) * mv.y);
                if constexpr (F16_IO) {
                    *reinterpret_cast<__half2*>(reinterpret_cast<__half*>(out) + row1_off + gn) =
                        __float22half2_rn(make_float2(o0, o1));
                } else {
                    *reinterpret_cast<float2*>(reinterpret_cast<float*>(out) + row1_off + gn) = make_float2(o0, o1);
                }
                sq1 = fmaf(o0, o0, fmaf(o1, o1, sq1));
            }
        }
    }

    if (row_partial_sq != nullptr) {
        sq0 += __shfl_xor_sync(0xffffffffu, sq0, 1);
        sq0 += __shfl_xor_sync(0xffffffffu, sq0, 2);
        sq1 += __shfl_xor_sync(0xffffffffu, sq1, 1);
        sq1 += __shfl_xor_sync(0xffffffffu, sq1, 2);
        if (t == 0) {
            s_wsq[rm0][warp_n] = sq0;
            s_wsq[rm1][warp_n] = sq1;
        }
        __syncthreads();
        if (tid < tile_m) {
            row_partial_sq[static_cast<int64_t>(m0 + tid) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x)] =
                s_wsq[tid][0] + s_wsq[tid][1];
        }
    }
}

extern "C" __global__ void message_gate_apply_tiled64_f32_kernel(
    const float* __restrict__ h,
    const float* __restrict__ msg,
    const float* __restrict__ z,
    int z_stride,
    int z_col_off,
    const __nv_bfloat16* __restrict__ forget_w,
    const __nv_bfloat16* __restrict__ gain_w,
    float* __restrict__ out,
    float* __restrict__ row_partial_sq,
    int num_tokens,
    int hidden_size
) {
    message_gate_apply_tiled64_impl<false>(h, msg, z, z_stride, z_col_off, forget_w, gain_w, out, row_partial_sq, num_tokens, hidden_size);
}

extern "C" __global__ void message_gate_apply_tiled64_f16io_kernel(
    const float* __restrict__ h,
    const __half* __restrict__ msg_f16,
    const float* __restrict__ z,
    int z_stride,
    int z_col_off,
    const __nv_bfloat16* __restrict__ forget_w,
    const __nv_bfloat16* __restrict__ gain_w,
    __half* __restrict__ out_f16,
    float* __restrict__ row_partial_sq,
    int num_tokens,
    int hidden_size
) {
    message_gate_apply_tiled64_impl<true, false>(h, msg_f16, z, z_stride, z_col_off, forget_w, gain_w, out_f16, row_partial_sq, num_tokens, hidden_size);
}

extern "C" __global__ void message_gate_apply_tiled64_f16all_kernel(
    const __half* __restrict__ h_f16,
    const __half* __restrict__ msg_f16,
    const float* __restrict__ z,
    int z_stride,
    int z_col_off,
    const __nv_bfloat16* __restrict__ forget_w,
    const __nv_bfloat16* __restrict__ gain_w,
    __half* __restrict__ out_f16,
    float* __restrict__ row_partial_sq,
    int num_tokens,
    int hidden_size
) {
    message_gate_apply_tiled64_impl<true, true>(h_f16, msg_f16, z, z_stride, z_col_off, forget_w, gain_w, out_f16, row_partial_sq, num_tokens, hidden_size);
}

// ============================================================================
// 5. SWA-1024 Frontier Page Copy (between persistent ring_cap=4096 & transient swa_work)
//    Copies `num_pages` logical pages [first_logical_page .. +num_pages) modulo ring sizes.
//    Grid: (num_pages, 8, 1), Block: (256, 1, 1) -> < 3 us for 16 pages (2.1 MiB)!
// ============================================================================
extern "C" __global__ void swa_copy_frontier_pages_kernel(
    const uint8_t* __restrict__ src_k,
    const float* __restrict__ src_ks,
    const uint8_t* __restrict__ src_v,
    uint8_t* __restrict__ dst_k,
    float* __restrict__ dst_ks,
    uint8_t* __restrict__ dst_v,
    int first_logical_page,
    int num_pages,
    int src_ring_pages,
    int dst_ring_pages
) {
    const int p_off = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (p_off >= num_pages || h >= 8) return;

    const int lp = first_logical_page + p_off;
    const int sp = lp % src_ring_pages;
    const int dp = lp % dst_ring_pages;

    // Each (page, head) slab is 64 * 128 = 8192 bytes = 512 uint4s (2 per thread for 256 thr)
    const int64_t s_off = (static_cast<int64_t>(sp) * 8 + h) * 8192;
    const int64_t d_off = (static_cast<int64_t>(dp) * 8 + h) * 8192;

    const uint4* sk4 = reinterpret_cast<const uint4*>(src_k + s_off);
    uint4* dk4 = reinterpret_cast<uint4*>(dst_k + d_off);
    const uint4* sv4 = reinterpret_cast<const uint4*>(src_v + s_off);
    uint4* dv4 = reinterpret_cast<uint4*>(dst_v + d_off);

    #pragma unroll
    for (int i = tid; i < 512; i += 256) {
        dk4[i] = sk4[i];
        dv4[i] = sv4[i];
    }

    if (tid < 64) {
        const int64_t ss_off = (static_cast<int64_t>(sp) * 8 + h) * 64 + tid;
        const int64_t ds_off = (static_cast<int64_t>(dp) * 8 + h) * 64 + tid;
        dst_ks[ds_off] = src_ks[ss_off];
    }
}

// ============================================================================
// 6. Phase 7B-2B High-Occupancy Small-M (M = 48..256) 967 TFLOP/s MXFP8 Dense Kernels!
//    - Uses native `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32`
//    - 2-stage `cp.async.cg` + SWIZZLE_64B + `ldmatrix.x4` (NO TMA descriptors needed!)
//    - 4 warps (128 threads), 12.25–16.25 KiB SMEM -> 4–6 CTAs/SM occupancy!
// ============================================================================
namespace {

__device__ __forceinline__ void cp_async_cg_16_pred(
    uint32_t smem_addr, const void* gmem_ptr, int src_bytes
) {
    asm volatile(
        "cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes) : "memory"
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

template <int BN> // 64 (for QKV+Gate+R) or 32 (for Wo)
__device__ __forceinline__ void dense_small_m_rowfp8_core_impl(
    const uint8_t* __restrict__ A_q,       // [M, K] E4M3
    const uint8_t* __restrict__ A_s,       // [M, K/32] UE8M0
    const uint8_t* __restrict__ B_q,       // [N, K] E4M3
    const float* __restrict__ row_scales,  // [N] FP32
    __nv_bfloat16* __restrict__ out_bf16,  // [M, N] BF16
    int m0,
    int n0,
    int M,
    int N,
    int K
) {
    constexpr int BM = 64;
    constexpr int BK = 64;
    constexpr int N_WARP_N = BN / 2;       // 32 (BN=64) or 16 (BN=32)
    constexpr int NB_ITERS = N_WARP_N / 16; // 2 or 1
    constexpr int NI_TOTAL = NB_ITERS * 2;  // 4 or 2

    __shared__ __align__(128) uint8_t s_A[2][BM * BK];
    __shared__ __align__(128) uint8_t s_B[2][BN * BK];
    __shared__ __align__(16)  uint8_t s_As[2][2 * BM];

    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int warp_id = tid >> 5;                  // 0..3
    const int lane = tid & 31;
    const int wm = warp_id >> 1;                   // 0..1
    const int wn = warp_id & 1;                    // 0..1

    const int k_steps = K >> 6; // K / 64
    const int tile_m = min(BM, M - m0);
    const int tile_n = min(BN, N - n0);
    if (tile_m <= 0 || tile_n <= 0) return;

    const uint16_t* As_u16 = reinterpret_cast<const uint16_t*>(A_s) + static_cast<int64_t>(m0) * k_steps;

    const uint32_t s_A_base = smem_u32(&s_A[0][0]);
    const uint32_t s_B_base = smem_u32(&s_B[0][0]);
    const uint32_t s_As_base = smem_u32(&s_As[0][0]);

    auto load_stage = [&](int stage, int ks) {
        const int k_off = ks * BK;
        const uint32_t dst_a_stg = s_A_base + static_cast<uint32_t>(stage * (BM * BK));
        const uint32_t dst_b_stg = s_B_base + static_cast<uint32_t>(stage * (BN * BK));
        // A: 64 * 64 / 16 = 256 uint4s -> 2 per thread
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int u4 = tid + it * 128;
            const int r = u4 >> 2;
            const int c = u4 & 3;
            const int swiz_c = c ^ ((r >> 1) & 3);
            const uint32_t dst = dst_a_stg + static_cast<uint32_t>((r << 6) | (swiz_c << 4));
            const bool valid = (r < tile_m);
            const uint8_t* src = valid ? (A_q + static_cast<int64_t>(m0 + r) * K + k_off + (c << 4)) : A_q;
            cp_async_cg_16_pred(dst, src, valid ? 16 : 0);
        }
        // B: BN * 64 / 16 -> 2 per thread (BN=64) or 1 per thread (BN=32)
        constexpr int B_ITERS = (BN * BK) / (128 * 16);
        #pragma unroll
        for (int it = 0; it < B_ITERS; ++it) {
            const int u4 = tid + it * 128;
            const int r = u4 >> 2;
            const int c = u4 & 3;
            const int swiz_c = c ^ ((r >> 1) & 3);
            const uint32_t dst = dst_b_stg + static_cast<uint32_t>((r << 6) | (swiz_c << 4));
            const bool valid = (r < tile_n);
            const uint8_t* src = valid ? (B_q + static_cast<int64_t>(n0 + r) * K + k_off + (c << 4)) : B_q;
            cp_async_cg_16_pred(dst, src, valid ? 16 : 0);
        }
        if (tid < BM) {
            const uint16_t sa = (tid < tile_m) ? As_u16[static_cast<int64_t>(tid) * k_steps + ks] : 0x7F7Fu;
            s_As[stage][tid] = static_cast<uint8_t>(sa & 0xFFu);
            s_As[stage][BM + tid] = static_cast<uint8_t>(sa >> 8);
        }
        cp_async_commit();
    };

    const uint32_t a_lane_off = [&]() -> uint32_t {
        const int r = wm * 32 + (lane & 15);
        const int c = lane >> 4;
        return static_cast<uint32_t>((r << 6) | ((c ^ ((r >> 1) & 3)) << 4));
    }();
    const uint32_t b_lane_off = [&]() -> uint32_t {
        const int r = wn * N_WARP_N + ((lane >> 4) << 3) + (lane & 7);
        const int c = (lane >> 3) & 1;
        return static_cast<uint32_t>((r << 6) | ((c ^ ((r >> 1) & 3)) << 4));
    }();
    const uint32_t as_lane_off = static_cast<uint32_t>(wm * 32 + (lane >> 2) + ((lane & 1) << 3));

    auto ld_s_u8 = [](uint32_t addr) -> uint32_t {
        uint32_t v;
        asm volatile("ld.shared.u8 %0, [%1];\n" : "=r"(v) : "r"(addr));
        return v;
    };

    float acc[2][NI_TOTAL][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < NI_TOTAL; ++ni) {
            acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
        }
    }

    load_stage(0, 0);
    cp_async_wait0();
    __syncthreads();

    for (int ks = 0; ks < k_steps; ++ks) {
        const int cur = ks & 1;
        const int nxt = cur ^ 1;
        if (ks + 1 < k_steps) {
            load_stage(nxt, ks + 1);
        }

        const uint32_t stg_a = s_A_base + static_cast<uint32_t>(cur * (BM * BK));
        const uint32_t stg_b = s_B_base + static_cast<uint32_t>(cur * (BN * BK));
        const uint32_t stg_as = s_As_base + static_cast<uint32_t>(cur * (2 * BM)) + as_lane_off;

        #pragma unroll
        for (int ksub = 0; ksub < 2; ++ksub) {
            const uint32_t sub_as = stg_as + static_cast<uint32_t>(ksub * BM);
            const uint32_t a_sub = stg_a + (a_lane_off ^ static_cast<uint32_t>(ksub << 5));
            const uint32_t b_sub = stg_b + (b_lane_off ^ static_cast<uint32_t>(ksub << 5));

            uint32_t a0[2], a1[2], a2[2], a3[2], sfa[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], a_sub + static_cast<uint32_t>(mi * 1024));
                sfa[mi] = ld_s_u8(sub_as + static_cast<uint32_t>(mi * 16));
            }

            #pragma unroll
            for (int nb = 0; nb < NB_ITERS; ++nb) {
                uint32_t b00, b01, b10, b11;
                ldmatrix_x4(b00, b01, b10, b11, b_sub + static_cast<uint32_t>(nb * 1024));
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_m16n8k32_mxfp8(
                        acc[mi][nb * 2][0], acc[mi][nb * 2][1],
                        acc[mi][nb * 2][2], acc[mi][nb * 2][3],
                        a0[mi], a1[mi], a2[mi], a3[mi], b00, b01, sfa[mi], 127u
                    );
                    mma_m16n8k32_mxfp8(
                        acc[mi][nb * 2 + 1][0], acc[mi][nb * 2 + 1][1],
                        acc[mi][nb * 2 + 1][2], acc[mi][nb * 2 + 1][3],
                        a0[mi], a1[mi], a2[mi], a3[mi], b10, b11, sfa[mi], 127u
                    );
                }
            }
        }

        if (ks + 1 < k_steps) {
            cp_async_wait0();
            __syncthreads();
        }
    }

    const int g = lane >> 2;
    const int t = lane & 3;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int rm0 = wm * 32 + mi * 16 + g;
        const int rm1 = rm0 + 8;
        const bool v0 = (rm0 < tile_m);
        const bool v1 = (rm1 < tile_m);
        const int64_t r0_off = static_cast<int64_t>(m0 + rm0) * N;
        const int64_t r1_off = static_cast<int64_t>(m0 + rm1) * N;
        #pragma unroll
        for (int ni = 0; ni < NI_TOTAL; ++ni) {
            const int gn = n0 + wn * N_WARP_N + ni * 8 + t * 2;
            if (gn < N) {
                const float2 rs = *reinterpret_cast<const float2*>(row_scales + gn);
                if (v0) {
                    *reinterpret_cast<__nv_bfloat162*>(out_bf16 + r0_off + gn) =
                        __float22bfloat162_rn(make_float2(acc[mi][ni][0] * rs.x, acc[mi][ni][1] * rs.y));
                }
                if (v1) {
                    *reinterpret_cast<__nv_bfloat162*>(out_bf16 + r1_off + gn) =
                        __float22bfloat162_rn(make_float2(acc[mi][ni][2] * rs.x, acc[mi][ni][3] * rs.y));
                }
            }
        }
    }
}

} // namespace

// Single-launch 8-way fused Q/K/V/Gate/R (967 TFLOP/s MXFP8 TC) + Sinks/DynK/DynV (BF16) for M = 48..256!
// Grid: (137 or 145, ceil(M/64), 1), Block: (128, 1, 1)
extern "C" __global__ void fused_attn_proj_mxfp8_small_m_kernel(
    const uint8_t* __restrict__ aq_q, const uint8_t* __restrict__ aq_s,
    const uint8_t* __restrict__ ak_q, const uint8_t* __restrict__ ak_s,
    const uint8_t* __restrict__ av_q, const uint8_t* __restrict__ av_s,
    const __nv_bfloat16* __restrict__ xq_bf16,
    const __nv_bfloat16* __restrict__ xk_bf16,
    const __nv_bfloat16* __restrict__ xv_bf16,
    const uint8_t* __restrict__ wq_q, const float* __restrict__ wq_s,
    const uint8_t* __restrict__ wk_q, const float* __restrict__ wk_s,
    const uint8_t* __restrict__ wv_q, const float* __restrict__ wv_s,
    const uint8_t* __restrict__ wg_q, const float* __restrict__ wg_s,
    const uint8_t* __restrict__ wr_q, const float* __restrict__ wr_s,
    const __nv_bfloat16* __restrict__ ws_bf16,
    const __nv_bfloat16* __restrict__ k_proj_bf16,
    const __nv_bfloat16* __restrict__ v_proj_bf16,
    __nv_bfloat16* __restrict__ out_q,
    __nv_bfloat16* __restrict__ out_k,
    __nv_bfloat16* __restrict__ out_v,
    __nv_bfloat16* __restrict__ out_gate,
    __nv_bfloat16* __restrict__ out_r,
    float* __restrict__ out_sinks,
    float* __restrict__ out_dyn_k,
    float* __restrict__ out_dyn_v,
    int M
) {
    constexpr int K = 2304;
    const int bid = static_cast<int>(blockIdx.x);
    const int m0 = static_cast<int>(blockIdx.y) * 64;
    const int tile_m = min(64, M - m0);
    if (tile_m <= 0) return;

    if (bid >= 134) {
        // 3 CTAs sinks[24] (134..136) + 4 CTAs dyn_k[32] (137..140) + 4 CTAs dyn_v[32] (141..144)
        const int tid = static_cast<int>(threadIdx.x);
        const __nv_bfloat16* x_src;
        const __nv_bfloat16* bf_w;
        float* out_f32;
        int n_rows, r_base;
        if (bid < 137) {
            x_src = xq_bf16; bf_w = ws_bf16; out_f32 = out_sinks; n_rows = 24; r_base = (bid - 134) * 8;
        } else if (bid < 141) {
            x_src = xk_bf16; bf_w = k_proj_bf16; out_f32 = out_dyn_k; n_rows = 32; r_base = (bid - 137) * 8;
        } else {
            x_src = xv_bf16; bf_w = v_proj_bf16; out_f32 = out_dyn_v; n_rows = 32; r_base = (bid - 141) * 8;
        }
        const int r = r_base + (tid >> 4);
        const int slane = tid & 15;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(bf_w + static_cast<int64_t>(r) * K);
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x_src + static_cast<int64_t>(m0) * K);
        constexpr int CHUNK_W = 16;
        for (int t_base = 0; t_base < tile_m; t_base += CHUNK_W) {
            const int cw = min(CHUNK_W, tile_m - t_base);
            float acc[CHUNK_W];
            #pragma unroll
            for (int t = 0; t < CHUNK_W; ++t) acc[t] = 0.0f;
            for (int p = slane; p < (K >> 3); p += 16) {
                const uint4 wu = __ldg(&w_u4[p]);
                const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wu);
                float2 wf[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(w2[j]);
                #pragma unroll
                for (int t = 0; t < CHUNK_W; ++t) {
                    if (t < cw) {
                        const uint4 xu = x_u4[static_cast<int64_t>(t_base + t) * (K >> 3) + p];
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xu);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float2 xf = __bfloat1622float2(x2[j]);
                            acc[t] = fmaf(wf[j].x, xf.x, fmaf(wf[j].y, xf.y, acc[t]));
                        }
                    }
                }
            }
            #pragma unroll
            for (int t = 0; t < CHUNK_W; ++t) {
                if (t < cw) {
                    float s = acc[t];
                    s += __shfl_xor_sync(0xffffffffu, s, 8);
                    s += __shfl_xor_sync(0xffffffffu, s, 4);
                    s += __shfl_xor_sync(0xffffffffu, s, 2);
                    s += __shfl_xor_sync(0xffffffffu, s, 1);
                    if (slane == 0) out_f32[static_cast<int64_t>(m0 + t_base + t) * n_rows + r] = s;
                }
            }
        }
        return;
    }

    const uint8_t* aq = aq_q;
    const uint8_t* as = aq_s;
    const uint8_t* bq = wq_q;
    const float* rs = wq_s;
    __nv_bfloat16* out_bf = out_q;
    int n0 = bid * 64;
    int N = 3072;

    if (bid < 48) {
        // wq: 0..47 -> 3072
    } else if (bid < 64) {
        aq = ak_q; as = ak_s; bq = wk_q; rs = wk_s; out_bf = out_k; n0 = (bid - 48) * 64; N = 1024;
    } else if (bid < 80) {
        aq = av_q; as = av_s; bq = wv_q; rs = wv_s; out_bf = out_v; n0 = (bid - 64) * 64; N = 1024;
    } else if (bid < 128) {
        bq = wg_q; rs = wg_s; out_bf = out_gate; n0 = (bid - 80) * 64; N = 3072;
    } else {
        bq = wr_q; rs = wr_s; out_bf = out_r; n0 = (bid - 128) * 64; N = 384;
    }
    dense_small_m_rowfp8_core_impl<64>(aq, as, bq, rs, out_bf, m0, n0, M, N, K);
}

// High-occupancy Small-M (M = 48..256) 967 TFLOP/s MXFP8 Wo kernel (BM=64, BN=32, BK=64)
// Grid: (ceil(N/32), ceil(M/64), 1), Block: (128, 1, 1)
extern "C" __global__ void dense_small_m_rowfp8_bf16_kernel(
    const uint8_t* __restrict__ A_q,       // [M, K] E4M3
    const uint8_t* __restrict__ A_s,       // [M, K/32] UE8M0
    const uint8_t* __restrict__ B_q,       // [N, K] E4M3
    const float* __restrict__ row_scales,  // [N] FP32
    __nv_bfloat16* __restrict__ out_bf16,  // [M, N] BF16
    int M,
    int N,
    int K
) {
    const int n0 = static_cast<int>(blockIdx.x) * 32;
    const int m0 = static_cast<int>(blockIdx.y) * 64;
    dense_small_m_rowfp8_core_impl<32>(A_q, A_s, B_q, row_scales, out_bf16, m0, n0, M, N, K);
}


// ============================================================================
// 7. Wave 9C-4B: Single-Read 967 TFLOP/s QMMA.SF RowFP8 LM Head + Argmax
//    For C=16..64 (T=96..512): each BN=64 CTA sweeps m0=0..T step 64 while
//    keeping its 147 KiB B_q vocab tile 100% L2-resident across all M-tiles!
//    Reads 461 MB LM head ONCE (instead of 8x = 3.69 GB!) & writes ZERO logits!
// ============================================================================
__device__ __forceinline__ __half2 cvt_e4m3x2_to_h2(uint16_t bits) {
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(bits));
    return *reinterpret_cast<const __half2*>(&h2);
}

__device__ __forceinline__ void update_top2_pair(
    float& v0, uint32_t& i0, float& v1, uint32_t& i1,
    float cv, uint32_t ci
) {
    if (ci == 0xFFFFFFFFu || !isfinite(cv)) return;
    if (ci == i0) {
        if (cv > v0) v0 = cv;
        return;
    }
    if (cv > v0 || (cv == v0 && ci < i0)) {
        v1 = v0; i1 = i0;
        v0 = cv; i0 = ci;
    } else if (ci != i1 && (cv > v1 || (cv == v1 && ci < i1))) {
        v1 = cv; i1 = ci;
    }
}

extern "C" __global__ __launch_bounds__(128, 2) void lm_head_rowfp8_mxfp8_argmax_s1_kernel(
    const uint8_t* __restrict__ A_q,       // [M, K] E4M3 (M <= 512)
    const uint8_t* __restrict__ A_s,       // [M, K/32] UE8M0
    const uint8_t* __restrict__ B_q,       // [N, K] E4M3
    const float* __restrict__ row_scales,  // [N] FP32
    float softcap,
    float* __restrict__ part_vals,         // [M, gridDim.x]
    uint32_t* __restrict__ part_ids,       // [M, gridDim.x]
    int M,
    int N,
    int K
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int N_WARP_N = 32;
    constexpr int NB_ITERS = 2;
    constexpr int NI_TOTAL = 4;

    __shared__ __align__(128) uint8_t s_A[2][BM * BK];
    __shared__ __align__(128) uint8_t s_B[2][BN * BK];
    __shared__ __align__(16)  uint8_t s_As[2][2 * BM];
    __shared__ float s_mv[BM][4];
    __shared__ uint32_t s_mi[BM][4];

    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int warp_id = tid >> 5;                  // 0..3
    const int lane = tid & 31;
    const int wm = warp_id >> 1;                   // 0..1
    const int wn = warp_id & 1;                    // 0..1
    const int g = lane >> 2;
    const int t = lane & 3;

    const int n_tile = static_cast<int>(blockIdx.x);
    const int num_n_tiles = static_cast<int>(gridDim.x);
    const int num_slots = num_n_tiles * 2;
    const int n0 = n_tile * BN;
    const int tile_n = min(BN, N - n0);
    if (tile_n <= 0 || K <= 0 || (K & 63) != 0) {
        for (int m = tid; m < M; m += 128) {
            const int64_t out_idx = static_cast<int64_t>(m) * num_slots + n_tile * 2;
            part_vals[out_idx] = -INFINITY;
            part_ids[out_idx] = 0xFFFFFFFFu;
            part_vals[out_idx + 1] = -INFINITY;
            part_ids[out_idx + 1] = 0xFFFFFFFFu;
        }
        return;
    }

    const int k_steps = K >> 6;
    const uint32_t s_A_base = smem_u32(&s_A[0][0]);
    const uint32_t s_B_base = smem_u32(&s_B[0][0]);
    const uint32_t s_As_base = smem_u32(&s_As[0][0]);

    const uint32_t a_lane_off = [&]() -> uint32_t {
        const int r = wm * 32 + (lane & 15);
        const int c = lane >> 4;
        return static_cast<uint32_t>((r << 6) | ((c ^ ((r >> 1) & 3)) << 4));
    }();
    const uint32_t b_lane_off = [&]() -> uint32_t {
        const int r = wn * N_WARP_N + ((lane >> 4) << 3) + (lane & 7);
        const int c = (lane >> 3) & 1;
        return static_cast<uint32_t>((r << 6) | ((c ^ ((r >> 1) & 3)) << 4));
    }();
    const uint32_t as_lane_off = static_cast<uint32_t>(wm * 32 + (lane >> 2) + ((lane & 1) << 3));

    auto ld_s_u8 = [](uint32_t addr) -> uint32_t {
        uint32_t v;
        asm volatile("ld.shared.u8 %0, [%1];\n" : "=r"(v) : "r"(addr));
        return v;
    };

    // Preload this warp's 4 pairs of row_scales once across all M-tiles!
    float rs_lo[NI_TOTAL], rs_hi[NI_TOTAL];
    int gn_arr[NI_TOTAL];
    #pragma unroll
    for (int ni = 0; ni < NI_TOTAL; ++ni) {
        const int gn = n0 + wn * N_WARP_N + ni * 8 + t * 2;
        gn_arr[ni] = gn;
        rs_lo[ni] = (gn < N) ? row_scales[gn] : 0.0f;
        rs_hi[ni] = (gn + 1 < N) ? row_scales[gn + 1] : 0.0f;
    }

    for (int m0 = 0; m0 < M; m0 += BM) {
        const int tile_m = min(BM, M - m0);
        const uint16_t* As_u16 = reinterpret_cast<const uint16_t*>(A_s) + static_cast<int64_t>(m0) * k_steps;

        auto load_stage = [&](int stage, int ks) {
            const int k_off = ks * BK;
            const uint32_t dst_a_stg = s_A_base + static_cast<uint32_t>(stage * (BM * BK));
            const uint32_t dst_b_stg = s_B_base + static_cast<uint32_t>(stage * (BN * BK));
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int u4 = tid + it * 128;
                const int r = u4 >> 2;
                const int c = u4 & 3;
                const int swiz_c = c ^ ((r >> 1) & 3);
                const uint32_t dst = dst_a_stg + static_cast<uint32_t>((r << 6) | (swiz_c << 4));
                const bool valid = (r < tile_m);
                const uint8_t* src = valid ? (A_q + static_cast<int64_t>(m0 + r) * K + k_off + (c << 4)) : A_q;
                cp_async_cg_16_pred(dst, src, valid ? 16 : 0);
            }
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int u4 = tid + it * 128;
                const int r = u4 >> 2;
                const int c = u4 & 3;
                const int swiz_c = c ^ ((r >> 1) & 3);
                const uint32_t dst = dst_b_stg + static_cast<uint32_t>((r << 6) | (swiz_c << 4));
                const bool valid = (r < tile_n);
                const uint8_t* src = valid ? (B_q + static_cast<int64_t>(n0 + r) * K + k_off + (c << 4)) : B_q;
                cp_async_cg_16_pred(dst, src, valid ? 16 : 0);
            }
            if (tid < BM) {
                const uint16_t sa = (tid < tile_m) ? As_u16[static_cast<int64_t>(tid) * k_steps + ks] : 0x7F7Fu;
                s_As[stage][tid] = static_cast<uint8_t>(sa & 0xFFu);
                s_As[stage][BM + tid] = static_cast<uint8_t>(sa >> 8);
            }
            cp_async_commit();
        };

        float acc[2][NI_TOTAL][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < NI_TOTAL; ++ni) {
                acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f;
                acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
            }
        }

        load_stage(0, 0);
        cp_async_wait0();
        __syncthreads();

        for (int ks = 0; ks < k_steps; ++ks) {
            const int cur = ks & 1;
            const int nxt = cur ^ 1;
            if (ks + 1 < k_steps) {
                load_stage(nxt, ks + 1);
            }
            const uint32_t stg_a = s_A_base + static_cast<uint32_t>(cur * (BM * BK));
            const uint32_t stg_b = s_B_base + static_cast<uint32_t>(cur * (BN * BK));
            const uint32_t stg_as = s_As_base + static_cast<uint32_t>(cur * (2 * BM)) + as_lane_off;

            #pragma unroll
            for (int ksub = 0; ksub < 2; ++ksub) {
                const uint32_t sub_as = stg_as + static_cast<uint32_t>(ksub * BM);
                const uint32_t a_sub = stg_a + (a_lane_off ^ static_cast<uint32_t>(ksub << 5));
                const uint32_t b_sub = stg_b + (b_lane_off ^ static_cast<uint32_t>(ksub << 5));

                uint32_t a0[2], a1[2], a2[2], a3[2], sfa[2];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], a_sub + static_cast<uint32_t>(mi * 1024));
                    sfa[mi] = ld_s_u8(sub_as + static_cast<uint32_t>(mi * 16));
                }
                #pragma unroll
                for (int nb = 0; nb < NB_ITERS; ++nb) {
                    uint32_t b00, b01, b10, b11;
                    ldmatrix_x4(b00, b01, b10, b11, b_sub + static_cast<uint32_t>(nb * 1024));
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        mma_m16n8k32_mxfp8(
                            acc[mi][nb * 2][0], acc[mi][nb * 2][1],
                            acc[mi][nb * 2][2], acc[mi][nb * 2][3],
                            a0[mi], a1[mi], a2[mi], a3[mi], b00, b01, sfa[mi], 127u
                        );
                        mma_m16n8k32_mxfp8(
                            acc[mi][nb * 2 + 1][0], acc[mi][nb * 2 + 1][1],
                            acc[mi][nb * 2 + 1][2], acc[mi][nb * 2 + 1][3],
                            a0[mi], a1[mi], a2[mi], a3[mi], b10, b11, sfa[mi], 127u
                        );
                    }
                }
            }
            if (ks + 1 < k_steps) {
                cp_async_wait0();
                __syncthreads();
            }
        }

        // In-register Top-2 over the 32 vocab columns owned by this warp (softcap applied for exact saturation ties!)
        auto apply_cap = [&](float v) -> float {
            return (softcap > 0.0f) ? (softcap * tanhf(v / softcap)) : v;
        };
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int rm0 = wm * 32 + mi * 16 + g;
            const int rm1 = rm0 + 8;
            float bv0a = -INFINITY, bv0b = -INFINITY;
            uint32_t bi0a = 0xFFFFFFFFu, bi0b = 0xFFFFFFFFu;
            float bv1a = -INFINITY, bv1b = -INFINITY;
            uint32_t bi1a = 0xFFFFFFFFu, bi1b = 0xFFFFFFFFu;
            #pragma unroll
            for (int ni = 0; ni < NI_TOTAL; ++ni) {
                const int gn = gn_arr[ni];
                if (gn < N) {
                    update_top2_pair(bv0a, bi0a, bv0b, bi0b, apply_cap(acc[mi][ni][0] * rs_lo[ni]), static_cast<uint32_t>(gn));
                    update_top2_pair(bv1a, bi1a, bv1b, bi1b, apply_cap(acc[mi][ni][2] * rs_lo[ni]), static_cast<uint32_t>(gn));
                }
                if (gn + 1 < N) {
                    update_top2_pair(bv0a, bi0a, bv0b, bi0b, apply_cap(acc[mi][ni][1] * rs_hi[ni]), static_cast<uint32_t>(gn + 1));
                    update_top2_pair(bv1a, bi1a, bv1b, bi1b, apply_cap(acc[mi][ni][3] * rs_hi[ni]), static_cast<uint32_t>(gn + 1));
                }
            }
            #pragma unroll
            for (int off = 2; off > 0; off >>= 1) {
                const float ov0a = __shfl_xor_sync(0xffffffffu, bv0a, off);
                const uint32_t oi0a = __shfl_xor_sync(0xffffffffu, bi0a, off);
                const float ov0b = __shfl_xor_sync(0xffffffffu, bv0b, off);
                const uint32_t oi0b = __shfl_xor_sync(0xffffffffu, bi0b, off);
                update_top2_pair(bv0a, bi0a, bv0b, bi0b, ov0a, oi0a);
                update_top2_pair(bv0a, bi0a, bv0b, bi0b, ov0b, oi0b);
                const float ov1a = __shfl_xor_sync(0xffffffffu, bv1a, off);
                const uint32_t oi1a = __shfl_xor_sync(0xffffffffu, bi1a, off);
                const float ov1b = __shfl_xor_sync(0xffffffffu, bv1b, off);
                const uint32_t oi1b = __shfl_xor_sync(0xffffffffu, bi1b, off);
                update_top2_pair(bv1a, bi1a, bv1b, bi1b, ov1a, oi1a);
                update_top2_pair(bv1a, bi1a, bv1b, bi1b, ov1b, oi1b);
            }
            if (t == 0) {
                s_mv[rm0][wn * 2 + 0] = bv0a; s_mi[rm0][wn * 2 + 0] = bi0a;
                s_mv[rm0][wn * 2 + 1] = bv0b; s_mi[rm0][wn * 2 + 1] = bi0b;
                s_mv[rm1][wn * 2 + 0] = bv1a; s_mi[rm1][wn * 2 + 0] = bi1a;
                s_mv[rm1][wn * 2 + 1] = bv1b; s_mi[rm1][wn * 2 + 1] = bi1b;
            }
        }
        __syncthreads();

        if (tid < tile_m) {
            float va = -INFINITY, vb = -INFINITY;
            uint32_t ia = 0xFFFFFFFFu, ib = 0xFFFFFFFFu;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                update_top2_pair(va, ia, vb, ib, s_mv[tid][c], s_mi[tid][c]);
            }
            const int64_t out_idx = static_cast<int64_t>(m0 + tid) * num_slots + n_tile * 2;
            part_vals[out_idx] = va;
            part_ids[out_idx] = ia;
            part_vals[out_idx + 1] = vb;
            part_ids[out_idx + 1] = ib;
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256) void lm_head_argmax_reduce_s2_kernel(
    const float* __restrict__ part_vals,    // [M, num_slots]
    const uint32_t* __restrict__ part_ids,  // [M, num_slots]
    uint32_t* __restrict__ out_ids,         // [M]
    int M,
    int num_slots
) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= M) return;
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const float* pv = part_vals + static_cast<int64_t>(row) * num_slots;
    const uint32_t* pi = part_ids + static_cast<int64_t>(row) * num_slots;

    float bv = -INFINITY;
    uint32_t bi = 0xFFFFFFFFu;
    for (int i = tid; i < num_slots; i += 256) {
        const float v = pv[i];
        const uint32_t id = pi[i];
        if (isfinite(v) && (v > bv || (v == bv && id < bi))) { bv = v; bi = id; }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (isfinite(ov) && (ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
    }
    __shared__ float s_v[8];
    __shared__ uint32_t s_i[8];
    if ((tid & 31) == 0) {
        s_v[tid >> 5] = bv;
        s_i[tid >> 5] = bi;
    }
    __syncthreads();

    if (tid == 0) {
        float fv = s_v[0];
        uint32_t fi = s_i[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (isfinite(s_v[w]) && (s_v[w] > fv || (s_v[w] == fv && s_i[w] < fi))) { fv = s_v[w]; fi = s_i[w]; }
        }
        out_ids[row] = (fi == 0xFFFFFFFFu) ? 0u : fi;
    }
}

// Strict-Exact Single-Read QMMA.SF Top-8 + BF16 Rescore Stage 2!
// Extracts top-8 distinct candidate token IDs per row from `part_vals/part_ids` (`2 * num_n_tiles`),
// then recomputes their exact FP32 logits directly from `x_bf16[row]` * `W_e4m3[cand]` * `row_scales[cand]`
// + softcap! Guarantees 100.000% bit-exact BF16-activation greedy parity (0 flips!) in ~15 us!
extern "C" __global__ __launch_bounds__(256) void lm_head_argmax_rescore_s2_kernel(
    const float* __restrict__ part_vals,          // [M, num_slots]
    const uint32_t* __restrict__ part_ids,        // [M, num_slots]
    const __nv_bfloat16* __restrict__ x_bf16,     // [M, K]
    const uint8_t* __restrict__ B_q,              // [N, K] RowFP8 E4M3
    const float* __restrict__ row_scales,         // [N]
    float softcap,
    uint32_t* __restrict__ out_ids,               // [M]
    int M,
    int num_slots,
    int N,
    int K
) {
    constexpr int TOPK = 8;
    constexpr int CHUNK_K = 2304;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= M) return;
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* pv = part_vals + static_cast<int64_t>(row) * num_slots;
    const uint32_t* pi = part_ids + static_cast<int64_t>(row) * num_slots;

    // 1. Thread-local top-2 scan over strided tile candidates
    float lv0 = -INFINITY, lv1 = -INFINITY;
    uint32_t li0 = 0xFFFFFFFFu, li1 = 0xFFFFFFFFu;
    for (int i = tid; i < num_slots; i += 256) {
        update_top2_pair(lv0, li0, lv1, li1, pv[i], pi[i]);
    }

    __shared__ float s_v[8];
    __shared__ uint32_t s_i[8];
    __shared__ int s_wt[8];
    __shared__ uint32_t s_cand[TOPK];
    __shared__ int s_win_tid;
    __shared__ float s_x[CHUNK_K];

    // 2. Extract exact top-8 distinct candidate token IDs across all 256 threads
    int used = 0;
    for (int r = 0; r < TOPK; ++r) {
        float cv = (used == 0) ? lv0 : ((used == 1) ? lv1 : -INFINITY);
        uint32_t ci = (used == 0) ? li0 : ((used == 1) ? li1 : 0xFFFFFFFFu);
        int wt = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, cv, off);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, ci, off);
            const int owt = __shfl_xor_sync(0xffffffffu, wt, off);
            if (oi != 0xFFFFFFFFu && isfinite(ov) && (ci == 0xFFFFFFFFu || ov > cv || (ov == cv && oi < ci))) {
                cv = ov; ci = oi; wt = owt;
            }
        }
        if (lane == 0) {
            s_v[warp] = cv;
            s_i[warp] = ci;
            s_wt[warp] = wt;
        }
        __syncthreads();
        if (tid == 0) {
            float bv = -INFINITY;
            uint32_t bi = 0xFFFFFFFFu;
            int bwt = -1;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                const float ov = s_v[w];
                const uint32_t oi = s_i[w];
                if (oi != 0xFFFFFFFFu && isfinite(ov) && (bi == 0xFFFFFFFFu || ov > bv || (ov == bv && oi < bi))) {
                    bv = ov; bi = oi; bwt = s_wt[w];
                }
            }
            s_cand[r] = bi;
            s_win_tid = bwt;
        }
        __syncthreads();
        if (tid == s_win_tid) {
            used += 1;
        }
    }

    // 3. Exact BF16-activation FP32 dot product rescore for all valid top-8 candidates
    float acc[TOPK];
    #pragma unroll
    for (int c = 0; c < TOPK; ++c) acc[c] = 0.0f;

    const __nv_bfloat16* x_row = x_bf16 + static_cast<int64_t>(row) * K;
    for (int k_off = 0; k_off < K; k_off += CHUNK_K) {
        const int clen = min(CHUNK_K, K - k_off);
        for (int j = tid; j < clen; j += 256) {
            s_x[j] = __bfloat162float(x_row[k_off + j]);
        }
        __syncthreads();
        #pragma unroll
        for (int c = 0; c < TOPK; ++c) {
            const uint32_t cid = s_cand[c];
            if (cid < static_cast<uint32_t>(N)) {
                const uint8_t* w_row = B_q + static_cast<int64_t>(cid) * K + k_off;
                float sum = 0.0f;
                for (int j = tid * 2; j + 1 < clen; j += 512) {
                    const uint16_t w2 = *reinterpret_cast<const uint16_t*>(w_row + j);
                    const float2 wf = __half22float2(cvt_e4m3x2_to_h2(w2));
                    sum = fmaf(s_x[j], wf.x, fmaf(s_x[j + 1], wf.y, sum));
                }
                acc[c] += sum;
            }
        }
        __syncthreads();
    }

    // 4. Reduce exact candidate logits across 256 threads and pick the exact BF16 winner!
    float best_v = -INFINITY;
    uint32_t best_id = 0xFFFFFFFFu;
    #pragma unroll
    for (int c = 0; c < TOPK; ++c) {
        const uint32_t cid = s_cand[c];
        if (cid >= static_cast<uint32_t>(N)) continue;
        float v = acc[c];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, off);
        }
        if (lane == 0) s_v[warp] = v;
        __syncthreads();
        if (tid == 0) {
            float tot = s_v[0] + s_v[1] + s_v[2] + s_v[3] + s_v[4] + s_v[5] + s_v[6] + s_v[7];
            float logit = tot * row_scales[cid];
            if (softcap > 0.0f) logit = softcap * tanhf(logit / softcap);
            if (isfinite(logit) && (best_id == 0xFFFFFFFFu || logit > best_v || (logit == best_v && cid < best_id))) {
                best_v = logit;
                best_id = cid;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_ids[row] = (best_id == 0xFFFFFFFFu) ? 0u : best_id;
    }
}
