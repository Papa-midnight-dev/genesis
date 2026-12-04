#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// ============================================================================
// Inkling-Genesis Phase 3A: Clean-Sheet Blackwell SM120a TMA Grouped MoE Prefill
//   - NVFP4 (L0..19): mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64
//   - MXFP8 (L20..23): mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32
//   - Hardware TMA UINT8 2D/3D descriptors + SWIZZLE_32B / SWIZZLE_64B + ldmatrix.x4
//   - Borrow-free plain sub.u32 4-bit offset scale unpack (zero vsub4!)
//   - Register-fused w13 -> SoftcappedSwiGLU -> Four-Over-Six MAE -> NVFP4 / MXFP8 store
//   - PDL-chained persistent w2 GEMM + GPU-only LPT work-queue scheduler (zero host syncs!)
//   - Supports both full 128-expert execution AND 32-expert-batch subtiling ([e_begin, e_end))
// ============================================================================

struct TileDesc {
    uint16_t expert;  // local expert index in [0, num_e)
    uint16_t m_tile;  // M-tile index within expert
    uint16_t n_tile;  // N-tile index
    uint16_t pad;
};

// Fixed global scale for register-fused w13 -> SoftcappedSwiGLU -> NVFP4 store.
// Since SoftcappedSwiGLU(g, u) = 4*tanh(g/4) * sigmoid(g) * 25*tanh(u/25) is strictly
// bounded in (-100, +100), MID_NVFP4_GS = 1/16 = 0.0625 guarantees 4 * 448 * 0.0625 = 112 > 100
// (zero clipping for both max=4 and max=6 candidates in Four-Over-Six MAE without a 2nd pass!).
static constexpr float MID_NVFP4_GS = 0.0625f;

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
        "LAB_MBAR_WAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "@!P1 bra LAB_MBAR_WAIT_%=;\n"
        "}\n"
        :: "r"(addr), "r"(phase)
        : "memory"
    );
}

__device__ __forceinline__ void mbarrier_wait_parity_addr(uint32_t addr, uint32_t phase) {
    asm volatile(
        "{\n"
        ".reg .pred P1;\n"
        "LAB_MBAR_WAIT_A_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "@!P1 bra LAB_MBAR_WAIT_A_%=;\n"
        "}\n"
        :: "r"(addr), "r"(phase)
        : "memory"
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
        :: "r"(dst), "l"(tmap), "r"(mb), "r"(c0), "r"(c1)
        : "memory"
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
        :: "r"(dst), "l"(tmap), "r"(mb), "r"(c0), "r"(c1), "r"(c2)
        : "memory"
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

// Swizzle byte offsets within a 32B-wide or 64B-wide TMA tile:
//   SWIZZLE_32B = Swizzle<1, 4, 3>: c16 ^ ((r >> 2) & 1)
//   SWIZZLE_64B = Swizzle<2, 4, 3>: c16 ^ ((r >> 1) & 3)
__device__ __forceinline__ uint32_t swizzle_32b_addr(uint32_t base_saddr, int row, int col16) {
    const int sc16 = col16 ^ ((row >> 2) & 1);
    return base_saddr + static_cast<uint32_t>((row << 5) | (sc16 << 4));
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

__device__ __forceinline__ float tanh_approx_f32(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float softcapped_swiglu_fast(float gate, float up) {
    const float g_cap = 4.0f * tanh_approx_f32(gate * 0.25f);
    const float sig = fmaf(0.5f, tanh_approx_f32(gate * 0.5f), 0.5f);
    const float u_cap = 25.0f * tanh_approx_f32(up * 0.04f);
    return g_cap * sig * u_cap;
}

// Native 1-cycle Blackwell SM120a E2M1x2 pack (lo in bits 0..3, hi in bits 4..7) & decode!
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

// Register-fused Four-Over-Six MAE quantization of one 16-element row block held across a
// 4-thread quad (t = lane & 3, each thread holds 4 floats y[0..3] at cols 4*k + t).
// Uses native Blackwell cvt.rn.satfinite.e2m1x2.f32 + cvt.rn.f16x2.e2m1x2 (0 branches!)
// Stores 8 packed E2M1 bytes + 1 UE4M3 scale byte directly from t == 0!
__device__ __forceinline__ void quantize_store_nvfp4_quad16(
    float y0, float y1, float y2, float y3,
    uint8_t* __restrict__ mid_q,
    uint8_t* __restrict__ mid_s,
    int row,
    int j_base,
    int t_in_grp,
    bool valid_row,
    int inter_half,    // 576
    int inter_blocks   // 72
) {
    float bmax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));

    constexpr float INV_GS6 = 1.0f / (6.0f * MID_NVFP4_GS);
    constexpr float INV_GS4 = 1.0f / (4.0f * MID_NVFP4_GS);

    const __nv_fp8_e4m3 s6_fp8 = __nv_fp8_e4m3(fminf(448.0f, bmax * INV_GS6));
    const __nv_fp8_e4m3 s4_fp8 = __nv_fp8_e4m3(fminf(448.0f, bmax * INV_GS4));
    const float eff6 = static_cast<float>(s6_fp8) * MID_NVFP4_GS;
    const float eff4 = static_cast<float>(s4_fp8) * MID_NVFP4_GS;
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

    const uint32_t p01 = static_cast<uint32_t>(use4 ? q4_01 : q6_01);
    const uint32_t p23 = static_cast<uint32_t>(use4 ? q4_23 : q6_23);
    const uint32_t my_q = (p01 & 0xFu) | ((p01 & 0xF0u) << 4)
                        | ((p23 & 0xFu) << 16) | ((p23 & 0xF0u) << 20);
    const uint32_t peer_q = __shfl_xor_sync(0xffffffffu, my_q, 1);
    const uint32_t paired = my_q | (peer_q << 4);
    const uint32_t paired_other = __shfl_xor_sync(0xffffffffu, paired, 2);

    if (t_in_grp == 0 && valid_row) {
        const uint32_t lo_u32 = __byte_perm(paired, paired_other, 0x5140u);
        const uint32_t hi_u32 = __byte_perm(paired, paired_other, 0x7362u);
        *reinterpret_cast<uint2*>(mid_q + static_cast<int64_t>(row) * inter_half + (j_base >> 1)) =
            make_uint2(lo_u32, hi_u32);
        mid_s[static_cast<int64_t>(row) * inter_blocks + (j_base >> 4)] = s_byte;
    }
}

// Register-fused MXFP8 quantization of one 32-element row block held across a
// 4-thread quad (t = lane & 3, each thread holds 8 floats y[0..7] at cols 4*k + t).
__device__ __forceinline__ void quantize_store_mxfp8_quad32(
    const float y[8],
    uint8_t* __restrict__ mid_q,
    uint8_t* __restrict__ mid_s,
    int row,
    int j_base,
    int t_in_grp,
    bool valid_row,
    int inter_size,    // 1152
    int inter_blocks   // 36
) {
    float bmax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) bmax = fmaxf(bmax, fabsf(y[k]));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));

    uint8_t ue8m0 = 127u;
    float inv_scale = 1.0f;
    if (bmax > 0.0f) {
        const float needed = bmax * (1.0f / 448.0f);
        const uint32_t bits = __float_as_uint(needed);
        int exp_unbiased = static_cast<int>((bits >> 23) & 0xFF) - 127;
        if ((bits & 0x7FFFFFu) != 0) exp_unbiased += 1;
        int biased = exp_unbiased + 127;
        if (biased < 1) biased = 1;
        if (biased > 254) biased = 254;
        ue8m0 = static_cast<uint8_t>(biased);
        inv_scale = __uint_as_float(static_cast<uint32_t>(254 - biased) << 23);
    }

    uint8_t q[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const __nv_fp8_e4m3 v = __nv_fp8_e4m3(y[k] * inv_scale);
        q[k] = *reinterpret_cast<const uint8_t*>(&v);
    }

    // Transpose 4 threads x 8 bytes -> 4 threads each hold 8 contiguous bytes (2x uint32_t)!
    // Pack k=0..3 and k=4..7 into two u32 per thread, then transpose 4x4 bytes via shuffles.
    const uint32_t p0 = (uint32_t)q[0] | ((uint32_t)q[1] << 8) | ((uint32_t)q[2] << 16) | ((uint32_t)q[3] << 24);
    const uint32_t p1 = (uint32_t)q[4] | ((uint32_t)q[5] << 8) | ((uint32_t)q[6] << 16) | ((uint32_t)q[7] << 24);

    // For group 0 (cols 0..15): thread t holds byte (t + 4*k) in byte k of p0.
    // Shuffle across quad so thread k gets [t=0, t=1, t=2, t=3] of row k!
    const uint32_t p0_t0 = __shfl_sync(0xffffffffu, p0, (threadIdx.x & ~3) + 0);
    const uint32_t p0_t1 = __shfl_sync(0xffffffffu, p0, (threadIdx.x & ~3) + 1);
    const uint32_t p0_t2 = __shfl_sync(0xffffffffu, p0, (threadIdx.x & ~3) + 2);
    const uint32_t p0_t3 = __shfl_sync(0xffffffffu, p0, (threadIdx.x & ~3) + 3);

    const uint32_t p1_t0 = __shfl_sync(0xffffffffu, p1, (threadIdx.x & ~3) + 0);
    const uint32_t p1_t1 = __shfl_sync(0xffffffffu, p1, (threadIdx.x & ~3) + 1);
    const uint32_t p1_t2 = __shfl_sync(0xffffffffu, p1, (threadIdx.x & ~3) + 2);
    const uint32_t p1_t3 = __shfl_sync(0xffffffffu, p1, (threadIdx.x & ~3) + 3);

    if (valid_row) {
        const int shift = t_in_grp * 8;
        const uint32_t w0 = ((p0_t0 >> shift) & 0xFFu)
                          | (((p0_t1 >> shift) & 0xFFu) << 8)
                          | (((p0_t2 >> shift) & 0xFFu) << 16)
                          | (((p0_t3 >> shift) & 0xFFu) << 24);
        const uint32_t w1 = ((p1_t0 >> shift) & 0xFFu)
                          | (((p1_t1 >> shift) & 0xFFu) << 8)
                          | (((p1_t2 >> shift) & 0xFFu) << 16)
                          | (((p1_t3 >> shift) & 0xFFu) << 24);
        uint8_t* dst = mid_q + static_cast<int64_t>(row) * inter_size + j_base;
        *reinterpret_cast<uint32_t*>(dst + t_in_grp * 4) = w0;
        *reinterpret_cast<uint32_t*>(dst + 16 + t_in_grp * 4) = w1;
        if (t_in_grp == 0) {
            mid_s[static_cast<int64_t>(row) * inter_blocks + (j_base >> 5)] = ue8m0;
        }
    }
}

} // namespace

// ============================================================================
// 0. Hardware Self-Test: Verify TMA 2D SWIZZLE_32B / SWIZZLE_64B + ldmatrix.x4
//    Grid: (1, 1, 1), Block: (32, 1, 1)
// ============================================================================
extern "C" __global__ void tma_swizzle_probe_kernel(
    const __grid_constant__ CUtensorMap tmap_32b,
    const __grid_constant__ CUtensorMap tmap_64b,
    uint32_t* __restrict__ out_32b, // [16, 8] u32 = 16 rows x 32 bytes read via ldmatrix.x4
    uint32_t* __restrict__ out_64b  // [16, 16] u32 = 16 rows x 64 bytes read via 2x ldmatrix.x4
) {
    __shared__ __align__(1024) uint8_t s32[128 * 32];
    __shared__ __align__(1024) uint8_t s64[128 * 64];
    __shared__ __align__(8) uint64_t mbar;

    const int lane = static_cast<int>(threadIdx.x);
    if (lane == 0) {
        mbarrier_init(&mbar, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    __syncwarp();

    if (lane == 0) {
        mbarrier_expect_tx(&mbar, 128 * 32 + 128 * 64);
        tma_load_2d(s32, &tmap_32b, &mbar, 0, 0);
        tma_load_2d(s64, &tmap_64b, &mbar, 0, 0);
        mbarrier_arrive(&mbar);
    }
    mbarrier_wait_parity(&mbar, 0);

    const int g = lane >> 2;
    const int t = lane & 3;
    const int row_a = lane & 15;
    const int col16_a = lane >> 4;

    uint32_t r0, r1, r2, r3;
    ldmatrix_x4(r0, r1, r2, r3, swizzle_32b_addr(smem_u32(s32), row_a, col16_a));
    out_32b[g * 8 + t] = r0;
    out_32b[(g + 8) * 8 + t] = r1;
    out_32b[g * 8 + 4 + t] = r2;
    out_32b[(g + 8) * 8 + 4 + t] = r3;

    ldmatrix_x4(r0, r1, r2, r3, swizzle_64b_addr(smem_u32(s64), row_a, col16_a));
    out_64b[g * 16 + t] = r0;
    out_64b[(g + 8) * 16 + t] = r1;
    out_64b[g * 16 + 4 + t] = r2;
    out_64b[(g + 8) * 16 + 4 + t] = r3;

    ldmatrix_x4(r0, r1, r2, r3, swizzle_64b_addr(smem_u32(s64), row_a, 2 + col16_a));
    out_64b[g * 16 + 8 + t] = r0;
    out_64b[(g + 8) * 16 + 8 + t] = r1;
    out_64b[g * 16 + 12 + t] = r2;
    out_64b[(g + 8) * 16 + 12 + t] = r3;
}

// ============================================================================
// 1A. Ultra-Fast Vectorized BF16 -> NVFP4 (Four-Over-Six MAE) Quantizer
//     Grid: (M, 1, 1), Block: (160, 1, 1) -> 5 warps, 144 active lanes for K=2304 (16 elems/thread)
//     Uses 128-bit uint4 BF16 loads, native cvt.rn.f16x2.e2m1x2 (0 local stack!), and uint2 stores!
// ============================================================================
extern "C" __global__ void moe_prefill_quantize_bf16_to_nvfp4_fast_kernel(
    const __nv_bfloat16* __restrict__ x,          // [M, K] (K multiple of 16, e.g. 2304)
    uint8_t* __restrict__ q_out,                  // [M, K/2]
    uint8_t* __restrict__ scale_out,              // [M, K/16] (UE4M3)
    float* __restrict__ global_scale_out,         // [M] = row_amax / 1792.0
    int M, int K
) {
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (m >= M) return;

    const int num_blocks = K >> 4; // 144 for K=2304
    const __nv_bfloat16* xm = x + static_cast<int64_t>(m) * K;

    // Each thread tid < num_blocks loads its entire 16-BF16 block ONCE via 2x uint4 (32 bytes)
    // and keeps all 16 floats in registers across the row-amax reduction -> 1 single global read!
    float v[16];
    float bmax = 0.0f;
    if (tid < num_blocks) {
        const uint4* x4 = reinterpret_cast<const uint4*>(xm + tid * 16);
        const uint4 u0 = x4[0];
        const uint4 u1 = x4[1];
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f0 = __bfloat1622float2(p0[i]);
            const float2 f1 = __bfloat1622float2(p1[i]);
            v[i * 2] = f0.x;
            v[i * 2 + 1] = f0.y;
            v[8 + i * 2] = f1.x;
            v[8 + i * 2 + 1] = f1.y;
            bmax = fmaxf(bmax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
            bmax = fmaxf(bmax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
        }
    }

    // Row amax reduction across 5 warps
    float wmax = bmax;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, off));
    }
    __shared__ float s_max[8];
    if (lane == 0) s_max[warp] = wmax;
    __syncthreads();
    if (tid == 0) {
        const int nwarps = (static_cast<int>(blockDim.x) + 31) >> 5;
        float gmax = s_max[0];
        for (int w = 1; w < nwarps; ++w) gmax = fmaxf(gmax, s_max[w]);
        s_max[0] = gmax;
        global_scale_out[m] = (gmax > 0.0f) ? (gmax * (1.0f / 1792.0f)) : 0.0f;
    }
    __syncthreads();

    if (tid >= num_blocks) return;

    const float row_amax = s_max[0];
    const float global_scale = (row_amax > 1e-30f) ? fmaxf(row_amax * (1.0f / 1792.0f), 1e-30f) : 1.0f;
    const float s6_f = (row_amax > 1e-30f) ? fminf(448.0f, bmax / (6.0f * global_scale)) : 0.0f;
    const float s4_f = (row_amax > 1e-30f) ? fminf(448.0f, bmax / (4.0f * global_scale)) : 0.0f;
    const __nv_fp8_e4m3 s6_fp8 = __nv_fp8_e4m3(s6_f);
    const __nv_fp8_e4m3 s4_fp8 = __nv_fp8_e4m3(s4_f);

    const float eff6 = static_cast<float>(s6_fp8) * global_scale;
    const float eff4 = static_cast<float>(s4_fp8) * global_scale;
    const float inv6 = (eff6 > 0.0f) ? (1.0f / eff6) : 0.0f;
    const float inv4 = (eff4 > 0.0f) ? (1.0f / eff4) : 0.0f;

    float mae6 = 0.0f;
    float mae4 = 0.0f;
    uint32_t q6_lo = 0u, q6_hi = 0u;
    uint32_t q4_lo = 0u, q4_hi = 0u;

    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        const float x0 = v[b * 2];
        const float x1 = v[b * 2 + 1];
        const uint8_t byte6 = f32x2_to_e2m1x2_u8(x0 * inv6, x1 * inv6);
        const uint8_t byte4 = f32x2_to_e2m1x2_u8(x0 * inv4, x1 * inv4);

        // Native 1-cycle E2M1x2 -> F16x2 decode for both elements at once!
        uint32_t h6, h4;
        const uint16_t bpair = static_cast<uint16_t>(byte6) | (static_cast<uint16_t>(byte4) << 8);
        asm("{ .reg .b8 __t0, __t1;\n"
            "  mov.b16 {__t0, __t1}, %2;\n"
            "  cvt.rn.f16x2.e2m1x2 %0, __t0;\n"
            "  cvt.rn.f16x2.e2m1x2 %1, __t1; }\n"
            : "=r"(h6), "=r"(h4) : "h"(bpair));
        const float2 d6 = __half22float2(*reinterpret_cast<const __half2*>(&h6));
        const float2 d4 = __half22float2(*reinterpret_cast<const __half2*>(&h4));

        mae6 += fabsf(x0 - d6.x * eff6) + fabsf(x1 - d6.y * eff6);
        mae4 += fabsf(x0 - d4.x * eff4) + fabsf(x1 - d4.y * eff4);

        if (b < 4) {
            q6_lo |= static_cast<uint32_t>(byte6) << (b * 8);
            q4_lo |= static_cast<uint32_t>(byte4) << (b * 8);
        } else {
            q6_hi |= static_cast<uint32_t>(byte6) << ((b - 4) * 8);
            q4_hi |= static_cast<uint32_t>(byte4) << ((b - 4) * 8);
        }
    }

    const bool use4 = (mae4 < mae6);
    const __nv_fp8_e4m3 best_s = use4 ? s4_fp8 : s6_fp8;
    scale_out[static_cast<int64_t>(m) * num_blocks + tid] = *reinterpret_cast<const uint8_t*>(&best_s);
    *reinterpret_cast<uint2*>(q_out + static_cast<int64_t>(m) * (K >> 1) + tid * 8) =
        use4 ? make_uint2(q4_lo, q4_hi) : make_uint2(q6_lo, q6_hi);
}

// ============================================================================
// 0b. Wave 8C-1: Direct-to-Routed NVFP4 & MXFP8 Quantize-Scatter Kernels
//     Quantizes each token ONCE in registers and scatters directly to its 8
//     routed slots in `[M_padded, K]`, eliminating intermediate `moe_x_{q,s,gs}`
//     DRAM traffic and the entire `moe_prefill_permute_*` kernel launch!
// ============================================================================
extern "C" __global__ void moe_prefill_quantize_scatter_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ x,          // [M, K]
    const int32_t* __restrict__ tok_to_sorted,    // [M * 8]
    uint8_t* __restrict__ perm_q,                 // [M_padded, K/2]
    uint8_t* __restrict__ perm_s,                 // [M_padded, K/16]
    float* __restrict__ perm_gs,                  // [M_padded]
    int M, int K
) {
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (m >= M) return;

    __shared__ int32_t s_dst[8];
    if (tid < 8) {
        s_dst[tid] = tok_to_sorted[static_cast<int64_t>(m) * 8 + tid];
    }

    const int num_blocks = K >> 4; // 144 for K=2304
    const __nv_bfloat16* xm = x + static_cast<int64_t>(m) * K;

    float v[16];
    float bmax = 0.0f;
    if (tid < num_blocks) {
        const uint4* x4 = reinterpret_cast<const uint4*>(xm + tid * 16);
        const uint4 u0 = x4[0];
        const uint4 u1 = x4[1];
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f0 = __bfloat1622float2(p0[i]);
            const float2 f1 = __bfloat1622float2(p1[i]);
            v[i * 2] = f0.x;
            v[i * 2 + 1] = f0.y;
            v[8 + i * 2] = f1.x;
            v[8 + i * 2 + 1] = f1.y;
            bmax = fmaxf(bmax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
            bmax = fmaxf(bmax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
        }
    }

    float wmax = bmax;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, off));
    }
    __shared__ float s_max[8];
    if (lane == 0) s_max[warp] = wmax;
    __syncthreads();
    if (tid == 0) {
        const int nwarps = (static_cast<int>(blockDim.x) + 31) >> 5;
        float gmax = s_max[0];
        for (int w = 1; w < nwarps; ++w) gmax = fmaxf(gmax, s_max[w]);
        s_max[0] = gmax;
        const float gs_out = (gmax > 1e-30f) ? fmaxf(gmax * (1.0f / 1792.0f), 1e-30f) : 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int dst = s_dst[s];
            if (dst >= 0) perm_gs[dst] = gs_out;
        }
    }
    __syncthreads();

    if (tid >= num_blocks) return;

    const float row_amax = s_max[0];
    const float gs_eff = (row_amax > 1e-30f) ? fmaxf(row_amax * (1.0f / 1792.0f), 1e-30f) : 0.0f;
    const float global_scale = (gs_eff > 0.0f) ? gs_eff : 1.0f;
    const float s6_f = (row_amax > 1e-30f) ? fminf(448.0f, bmax / (6.0f * global_scale)) : 0.0f;
    const float s4_f = (row_amax > 1e-30f) ? fminf(448.0f, bmax / (4.0f * global_scale)) : 0.0f;
    const __nv_fp8_e4m3 s6_fp8 = __nv_fp8_e4m3(s6_f);
    const __nv_fp8_e4m3 s4_fp8 = __nv_fp8_e4m3(s4_f);

    const float eff6 = static_cast<float>(s6_fp8) * global_scale;
    const float eff4 = static_cast<float>(s4_fp8) * global_scale;
    const float inv6 = (eff6 > 0.0f) ? (1.0f / eff6) : 0.0f;
    const float inv4 = (eff4 > 0.0f) ? (1.0f / eff4) : 0.0f;

    float mae6 = 0.0f;
    float mae4 = 0.0f;
    uint32_t q6_lo = 0u, q6_hi = 0u;
    uint32_t q4_lo = 0u, q4_hi = 0u;

    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        const float x0 = v[b * 2];
        const float x1 = v[b * 2 + 1];
        const uint8_t byte6 = f32x2_to_e2m1x2_u8(x0 * inv6, x1 * inv6);
        const uint8_t byte4 = f32x2_to_e2m1x2_u8(x0 * inv4, x1 * inv4);

        uint32_t h6, h4;
        const uint16_t bpair = static_cast<uint16_t>(byte6) | (static_cast<uint16_t>(byte4) << 8);
        asm("{ .reg .b8 __t0, __t1;\n"
            "  mov.b16 {__t0, __t1}, %2;\n"
            "  cvt.rn.f16x2.e2m1x2 %0, __t0;\n"
            "  cvt.rn.f16x2.e2m1x2 %1, __t1; }\n"
            : "=r"(h6), "=r"(h4) : "h"(bpair));
        const float2 d6 = __half22float2(*reinterpret_cast<const __half2*>(&h6));
        const float2 d4 = __half22float2(*reinterpret_cast<const __half2*>(&h4));

        mae6 += fabsf(x0 - d6.x * eff6) + fabsf(x1 - d6.y * eff6);
        mae4 += fabsf(x0 - d4.x * eff4) + fabsf(x1 - d4.y * eff4);

        if (b < 4) {
            q6_lo |= static_cast<uint32_t>(byte6) << (b * 8);
            q4_lo |= static_cast<uint32_t>(byte4) << (b * 8);
        } else {
            q6_hi |= static_cast<uint32_t>(byte6) << ((b - 4) * 8);
            q4_hi |= static_cast<uint32_t>(byte4) << ((b - 4) * 8);
        }
    }

    const bool use4 = (mae4 < mae6);
    const __nv_fp8_e4m3 best_s = use4 ? s4_fp8 : s6_fp8;
    const uint8_t s_u8 = *reinterpret_cast<const uint8_t*>(&best_s);
    const uint2 q_u2 = use4 ? make_uint2(q4_lo, q4_hi) : make_uint2(q6_lo, q6_hi);
    const int64_t k_half = static_cast<int64_t>(K >> 1);
    const int64_t tid8 = static_cast<int64_t>(tid) * 8;

    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int dst = s_dst[s];
        if (dst >= 0) {
            perm_s[static_cast<int64_t>(dst) * num_blocks + tid] = s_u8;
            *reinterpret_cast<uint2*>(perm_q + static_cast<int64_t>(dst) * k_half + tid8) = q_u2;
        }
    }
}

__device__ __forceinline__ uint16_t moe_cvt_e4m3x2_f32(float lo, float hi) {
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(lo), "f"(hi));
    return out;
}

extern "C" __global__ void moe_prefill_quantize_scatter_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ x,          // [M, K]
    const int32_t* __restrict__ tok_to_sorted,    // [M * 8]
    uint8_t* __restrict__ perm_q,                 // [M_padded, K]
    uint8_t* __restrict__ perm_s,                 // [M_padded, K/32]
    int M, int K
) {
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (m >= M) return;

    __shared__ int32_t s_dst[8];
    if (tid < 8) {
        s_dst[tid] = tok_to_sorted[static_cast<int64_t>(m) * 8 + tid];
    }
    __syncthreads();

    const int blk = tid >> 2;
    const int sub = tid & 3;
    const int k_blocks = K >> 5; // 72 for K=2304
    if (blk >= k_blocks) return;

    const int64_t elem_off = static_cast<int64_t>(blk) * 32 + sub * 8;
    const uint4 raw = *reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * K + elem_off);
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

    const uint16_t p0 = moe_cvt_e4m3x2_f32(v[0] * inv_scale, v[1] * inv_scale);
    const uint16_t p1 = moe_cvt_e4m3x2_f32(v[2] * inv_scale, v[3] * inv_scale);
    const uint16_t p2 = moe_cvt_e4m3x2_f32(v[4] * inv_scale, v[5] * inv_scale);
    const uint16_t p3 = moe_cvt_e4m3x2_f32(v[6] * inv_scale, v[7] * inv_scale);
    const uint2 out8 = make_uint2(
        static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
        static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16)
    );

    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int dst = s_dst[s];
        if (dst >= 0) {
            if (sub == 0) {
                perm_s[static_cast<int64_t>(dst) * k_blocks + blk] = ue8m0;
            }
            *reinterpret_cast<uint2*>(perm_q + static_cast<int64_t>(dst) * K + elem_off) = out8;
        }
    }
}

// ============================================================================
// 1. GPU-Only LPT Work-Queue & Permutation Pipeline (Zero Host Syncs!)
//    Supports full 128 experts (e_begin=0, num_e=128) OR 32-expert-batch subtiling!
// ============================================================================
extern "C" __global__ void moe_prefill_count_experts_kernel(
    const int32_t* __restrict__ topk_idx,   // [T * 8]
    int32_t* __restrict__ expert_counts,    // [num_e] (must be zeroed before launch)
    int total_entries,                      // T * 8
    int e_begin,
    int num_e
) {
    __shared__ int32_t s_cnt[128];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < num_e) s_cnt[tid] = 0;
    __syncthreads();

    const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
    for (int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;
         i < total_entries;
         i += stride) {
        const int e = topk_idx[i] - e_begin;
        if (static_cast<unsigned>(e) < static_cast<unsigned>(num_e)) {
            atomicAdd(&s_cnt[e], 1);
        }
    }
    __syncthreads();

    if (tid < num_e && s_cnt[tid] > 0) {
        atomicAdd(&expert_counts[tid], s_cnt[tid]);
    }
}

// Single-CTA (128 threads) LPT scheduler:
//   - Computes 16-row-aligned exclusive prefix sums -> expert_offsets[num_e + 1]
//   - Copies expert_offsets[0..num_e) -> expert_cursors[0..num_e)
//   - Copies exact unpadded counts -> expert_counts_saved[0..num_e)
//   - Sorts experts descending by m_tiles = ceil(count / BM) (LPT!)
//   - Emits TileDesc queues for w13 and w2 in (expert, n_tile)-major / m_tile-minor order!
extern "C" __global__ void moe_prefill_build_lpt_plan_kernel(
    const int32_t* __restrict__ expert_counts, // [num_e]
    int32_t* __restrict__ expert_offsets,      // [num_e + 1] (16-row aligned!)
    int32_t* __restrict__ expert_cursors,      // [num_e]
    int32_t* __restrict__ expert_ends,         // [num_e] (exact unpadded end = offset + count)
    TileDesc* __restrict__ w13_tiles,          // [max_tiles]
    TileDesc* __restrict__ w2_tiles,           // [max_tiles]
    int32_t* __restrict__ tile_meta,           // [4]: {w13_num_tiles, w2_num_tiles, total_padded_rows, 0}
    int num_e,
    int bm,
    int n_tiles_w13,
    int n_tiles_w2
) {
    __shared__ int32_t s_cnt[128];
    __shared__ int32_t s_order[128];
    __shared__ int32_t s_key[128];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 128) {
        const int c = (tid < num_e) ? expert_counts[tid] : 0;
        s_cnt[tid] = c;
        s_order[tid] = tid;
        // Pack (m_tiles << 16) | count so ties break by larger count
        const int mt = (c + bm - 1) / bm;
        s_key[tid] = (tid < num_e) ? ((mt << 16) | c) : -1;
    }
    __syncthreads();

    // Thread 0 computes 16-row-aligned exclusive prefix sums (128 iterations, < 0.4 us)
    if (tid == 0) {
        int acc = 0;
        for (int e = 0; e < num_e; ++e) {
            const int c = s_cnt[e];
            expert_offsets[e] = acc;
            expert_cursors[e] = acc;
            expert_ends[e] = acc + c;
            // Pad each expert's slice to a multiple of 16 rows for clean alignment
            acc += (c + 15) & ~15;
        }
        expert_offsets[num_e] = acc;
        tile_meta[2] = acc;
        tile_meta[3] = 0;
    }

    // Parallel bitonic sort (128 threads, descending by s_key) -> LPT expert ordering!
    for (int k = 2; k <= 128; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = tid ^ j;
            if (ixj > tid) {
                const bool ascending = ((tid & k) == 0);
                // We want overall DESCENDING order: ascending stage puts larger at lower index
                const bool swap = ascending ? (s_key[tid] < s_key[ixj]) : (s_key[tid] > s_key[ixj]);
                if (swap) {
                    const int tk = s_key[tid]; s_key[tid] = s_key[ixj]; s_key[ixj] = tk;
                    const int to = s_order[tid]; s_order[tid] = s_order[ixj]; s_order[ixj] = to;
                }
            }
            __syncthreads();
        }
    }

    // Parallel TileDesc emission across all 128 threads (1 thread per sorted expert!)
    __shared__ int32_t s_q13_off[128];
    __shared__ int32_t s_q2_off[128];
    if (tid == 0) {
        int q13 = 0;
        int q2 = 0;
        for (int idx = 0; idx < num_e; ++idx) {
            const int e = s_order[idx];
            const int c = s_cnt[e];
            s_q13_off[idx] = q13;
            s_q2_off[idx] = q2;
            if (c > 0) {
                const int m_tiles = (c + bm - 1) / bm;
                q13 += n_tiles_w13 * m_tiles;
                q2 += n_tiles_w2 * m_tiles;
            }
        }
        tile_meta[0] = q13;
        tile_meta[1] = q2;
    }
    __syncthreads();

    if (tid < num_e) {
        const int e = s_order[tid];
        const int c = s_cnt[e];
        if (c > 0) {
            const int m_tiles = (c + bm - 1) / bm;
            int p13 = s_q13_off[tid];
            for (int nt = 0; nt < n_tiles_w13; ++nt) {
                for (int mt = 0; mt < m_tiles; ++mt) {
                    w13_tiles[p13++] = TileDesc{
                        static_cast<uint16_t>(e),
                        static_cast<uint16_t>(mt),
                        static_cast<uint16_t>(nt),
                        0u
                    };
                }
            }
            int p2 = s_q2_off[tid];
            for (int nt = 0; nt < n_tiles_w2; ++nt) {
                for (int mt = 0; mt < m_tiles; ++mt) {
                    w2_tiles[p2++] = TileDesc{
                        static_cast<uint16_t>(e),
                        static_cast<uint16_t>(mt),
                        static_cast<uint16_t>(nt),
                        0u
                    };
                }
            }
        }
    }
}

// SMEM-privatized slot assignment: 1 global atomicAdd per expert per CTA (385x fewer atomics!)
extern "C" __global__ void moe_prefill_assign_slots_kernel(
    const int32_t* __restrict__ topk_idx,     // [T * 8]
    int32_t* __restrict__ expert_cursors,     // [num_e]
    int32_t* __restrict__ sorted_tok_ids,     // [M_max]
    int32_t* __restrict__ tok_to_sorted,      // [T * 8]
    int total_entries,
    int e_begin,
    int num_e
) {
    __shared__ int32_t s_cnt[128];
    __shared__ int32_t s_base[128];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < num_e) s_cnt[tid] = 0;
    __syncthreads();

    // Each CTA processes a contiguous chunk of entries
    const int chunk = (total_entries + static_cast<int>(gridDim.x) - 1) / static_cast<int>(gridDim.x);
    const int start = static_cast<int>(blockIdx.x) * chunk;
    const int end = min(total_entries, start + chunk);

    for (int i = start + tid; i < end; i += static_cast<int>(blockDim.x)) {
        const int e = topk_idx[i] - e_begin;
        if (static_cast<unsigned>(e) < static_cast<unsigned>(num_e)) {
            atomicAdd(&s_cnt[e], 1);
        }
    }
    __syncthreads();

    // Reserve CTA's contiguous slice from global cursor once per expert!
    if (tid < num_e) {
        const int c = s_cnt[tid];
        s_base[tid] = (c > 0) ? atomicAdd(&expert_cursors[tid], c) : 0;
    }
    __syncthreads();

    // Assign exact local slots using fast SMEM atomics (zero global atomic contention!)
    for (int i = start + tid; i < end; i += static_cast<int>(blockDim.x)) {
        const int e = topk_idx[i] - e_begin;
        if (static_cast<unsigned>(e) < static_cast<unsigned>(num_e)) {
            const int dst = atomicAdd(&s_base[e], 1);
            sorted_tok_ids[dst] = i >> 3;
            tok_to_sorted[i] = dst;
        } else {
            tok_to_sorted[i] = -1;
        }
    }
}

// Vectorized 128-bit permute of pre-quantized NVFP4 token activations [T, H] -> [M_padded, H]
// Grid: (num_e, 1, 1) or persistent over total_entries:
// Actually launch directly over (T * 8) entries: 1 warp per active entry!
//   Grid: (ceil(T * 8 / 8), 1, 1), Block: (256, 1, 1) -> 8 warps/CTA
extern "C" __global__ void moe_prefill_permute_nvfp4_kernel(
    const uint8_t* __restrict__ x_q,          // [T, K/2] (K=2304 -> 1152B = 72 uint4)
    const uint8_t* __restrict__ x_s,          // [T, K/16] (144B = 9 uint4)
    const float* __restrict__ x_gs,           // [T]
    const int32_t* __restrict__ tok_to_sorted,// [T * 8] (-1 if not in this batch)
    uint8_t* __restrict__ perm_q,             // [M_padded, K/2]
    uint8_t* __restrict__ perm_s,             // [M_padded, K/16]
    float* __restrict__ perm_gs,              // [M_padded]
    int total_entries,                        // T * 8
    int k_bytes,                              // 1152
    int k_blocks                              // 144
) {
    const int warp_global = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (warp_global >= total_entries) return;

    const int dst = tok_to_sorted[warp_global];
    if (dst < 0) return;

    const int t = warp_global >> 3;
    const uint4* src_q4 = reinterpret_cast<const uint4*>(x_q + static_cast<int64_t>(t) * k_bytes);
    uint4* dst_q4 = reinterpret_cast<uint4*>(perm_q + static_cast<int64_t>(dst) * k_bytes);
    const int n_q4 = k_bytes >> 4; // 72
    for (int i = lane; i < n_q4; i += 32) {
        dst_q4[i] = src_q4[i];
    }

    const uint4* src_s4 = reinterpret_cast<const uint4*>(x_s + static_cast<int64_t>(t) * k_blocks);
    uint4* dst_s4 = reinterpret_cast<uint4*>(perm_s + static_cast<int64_t>(dst) * k_blocks);
    const int n_s4 = k_blocks >> 4; // 9
    if (lane < n_s4) {
        dst_s4[lane] = src_s4[lane];
    }
    if (lane == 0) {
        perm_gs[dst] = x_gs[t];
    }
}

// Vectorized 128-bit permute of pre-quantized MXFP8 token activations [T, K] -> [M_padded, K]
extern "C" __global__ void moe_prefill_permute_mxfp8_kernel(
    const uint8_t* __restrict__ x_q,          // [T, 2304] (144 uint4)
    const uint8_t* __restrict__ x_s,          // [T, 72] (18 uint32)
    const int32_t* __restrict__ tok_to_sorted,// [T * 8]
    uint8_t* __restrict__ perm_q,
    uint8_t* __restrict__ perm_s,
    int total_entries,
    int k_bytes,                              // 2304
    int k_blocks                              // 72
) {
    const int warp_global = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (warp_global >= total_entries) return;

    const int dst = tok_to_sorted[warp_global];
    if (dst < 0) return;

    const int t = warp_global >> 3;
    const uint4* src_q4 = reinterpret_cast<const uint4*>(x_q + static_cast<int64_t>(t) * k_bytes);
    uint4* dst_q4 = reinterpret_cast<uint4*>(perm_q + static_cast<int64_t>(dst) * k_bytes);
    const int n_q4 = k_bytes >> 4;
    for (int i = lane; i < n_q4; i += 32) {
        dst_q4[i] = src_q4[i];
    }

    const uint32_t* src_s = reinterpret_cast<const uint32_t*>(x_s + static_cast<int64_t>(t) * k_blocks);
    uint32_t* dst_s = reinterpret_cast<uint32_t*>(perm_s + static_cast<int64_t>(dst) * k_blocks);
    const int n_s = k_blocks >> 2; // 18
    if (lane < n_s) {
        dst_s[lane] = src_s[lane];
    }
}

// Vectorized uint4 (8 BF16/thread, SMEM-broadcasted routing indices) zero-atomic scatter-accumulate!
// Grid: (ceil(H / 2304), T, 1), Block: (288, 1, 1) -> exact 288 * 8 = 2304 with 0 wasted threads!
extern "C" __global__ void moe_prefill_scatter_bf16_kernel(
    const __nv_bfloat16* __restrict__ sorted_w2,  // [M_padded, H]
    const int32_t* __restrict__ tok_to_sorted,    // [T, 8] (-1 if outside current expert batch)
    const float* __restrict__ topk_weights,       // [T, 8]
    __nv_bfloat16* __restrict__ out_bf16,         // [T, H] (written when mode == 0 or 3)
    float* __restrict__ accum_f32,                // [T, H] (optional FP32 accum for multi-batch subtiling)
    int num_tokens,
    int hidden_size,
    int mode // 0 = single-pass directly to out_bf16; 1 = init accum_f32; 2 = add to accum_f32; 3 = add to accum_f32 & store out_bf16
) {
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (t >= num_tokens) return;

    __shared__ int32_t s_m[8];
    __shared__ float s_w[8];
    if (tid < 8) {
        const int64_t idx = static_cast<int64_t>(t) * 8 + tid;
        s_m[tid] = tok_to_sorted[idx];
        s_w[tid] = topk_weights[idx];
    }
    __syncthreads();

    const int c8 = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid) * 8;
    if (c8 >= hidden_size) return;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    const int64_t out_off = static_cast<int64_t>(t) * hidden_size + c8;
    if (mode == 2 || mode == 3) {
        const float4 p0 = *reinterpret_cast<const float4*>(accum_f32 + out_off);
        const float4 p1 = *reinterpret_cast<const float4*>(accum_f32 + out_off + 4);
        a0 = p0.x; a1 = p0.y; a2 = p0.z; a3 = p0.w;
        a4 = p1.x; a5 = p1.y; a6 = p1.z; a7 = p1.w;
    }

    #pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
        const int m = s_m[slot];
        if (m >= 0) {
            const float w = s_w[slot];
            const uint4 u = *reinterpret_cast<const uint4*>(
                sorted_w2 + static_cast<int64_t>(m) * hidden_size + c8
            );
            const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
            const float2 f0 = __bfloat1622float2(b[0]);
            const float2 f1 = __bfloat1622float2(b[1]);
            const float2 f2 = __bfloat1622float2(b[2]);
            const float2 f3 = __bfloat1622float2(b[3]);
            a0 = fmaf(f0.x, w, a0); a1 = fmaf(f0.y, w, a1);
            a2 = fmaf(f1.x, w, a2); a3 = fmaf(f1.y, w, a3);
            a4 = fmaf(f2.x, w, a4); a5 = fmaf(f2.y, w, a5);
            a6 = fmaf(f3.x, w, a6); a7 = fmaf(f3.y, w, a7);
        }
    }

    if (mode == 1 || mode == 2) {
        *reinterpret_cast<float4*>(accum_f32 + out_off) = make_float4(a0, a1, a2, a3);
        *reinterpret_cast<float4*>(accum_f32 + out_off + 4) = make_float4(a4, a5, a6, a7);
    } else {
        uint4 ou;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ou);
        ob[0] = __float22bfloat162_rn(make_float2(a0, a1));
        ob[1] = __float22bfloat162_rn(make_float2(a2, a3));
        ob[2] = __float22bfloat162_rn(make_float2(a4, a5));
        ob[3] = __float22bfloat162_rn(make_float2(a6, a7));
        *reinterpret_cast<uint4*>(out_bf16 + out_off) = ou;
    }
}

// Wave 8C: L2-Striped zero-atomic scatter-accumulate for a contiguous [col_off, col_off + stripe_n)
// channel slice of sorted_w2 [M_padded, stripe_n] (e.g. stripe_n=256 -> 33.5 MiB @ 8K, 100% L2-hot!).
// 1 warp (32 threads) processes 256 BF16 channels (8 BF16/thread via uint4) per token;
// for stripe_n > 256, loops over 256-channel chunks within the stripe.
// Grid: (ceil(T / 4), 1, 1), Block: (128, 1, 1) -> 4 tokens/CTA, zero __syncthreads()!
extern "C" __global__ void moe_prefill_scatter_bf16_stripe_kernel(
    const __nv_bfloat16* __restrict__ sorted_w2_stripe, // [M_padded, stripe_n]
    const int32_t* __restrict__ tok_to_sorted,          // [T, 8]
    const float* __restrict__ topk_weights,             // [T, 8]
    __nv_bfloat16* __restrict__ out_bf16,               // [T, hidden_size]
    int num_tokens,
    int hidden_size,
    int col_off,
    int stripe_n
) {
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int t = static_cast<int>(blockIdx.x) * 4 + warp_id;
    if (t >= num_tokens) return;

    int32_t my_m = -1;
    float my_w = 0.0f;
    if (lane < 8) {
        const int64_t idx = static_cast<int64_t>(t) * 8 + lane;
        my_m = tok_to_sorted[idx];
        my_w = topk_weights[idx];
    }
    int32_t m_arr[8];
    float w_arr[8];
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        m_arr[s] = __shfl_sync(0xffffffffu, my_m, s);
        w_arr[s] = __shfl_sync(0xffffffffu, my_w, s);
    }

    for (int sc = lane * 8; sc < stripe_n; sc += 256) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        #pragma unroll
        for (int slot = 0; slot < 8; ++slot) {
            const int m = m_arr[slot];
            if (m >= 0) {
                const float w = w_arr[slot];
                const uint4 u = *reinterpret_cast<const uint4*>(
                    sorted_w2_stripe + static_cast<int64_t>(m) * stripe_n + sc
                );
                const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
                const float2 f0 = __bfloat1622float2(b[0]);
                const float2 f1 = __bfloat1622float2(b[1]);
                const float2 f2 = __bfloat1622float2(b[2]);
                const float2 f3 = __bfloat1622float2(b[3]);
                a0 = fmaf(f0.x, w, a0); a1 = fmaf(f0.y, w, a1);
                a2 = fmaf(f1.x, w, a2); a3 = fmaf(f1.y, w, a3);
                a4 = fmaf(f2.x, w, a4); a5 = fmaf(f2.y, w, a5);
                a6 = fmaf(f3.x, w, a6); a7 = fmaf(f3.y, w, a7);
            }
        }
        uint4 ou;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ou);
        ob[0] = __float22bfloat162_rn(make_float2(a0, a1));
        ob[1] = __float22bfloat162_rn(make_float2(a2, a3));
        ob[2] = __float22bfloat162_rn(make_float2(a4, a5));
        ob[3] = __float22bfloat162_rn(make_float2(a6, a7));
        *reinterpret_cast<uint4*>(out_bf16 + static_cast<int64_t>(t) * hidden_size + col_off + sc) = ou;
    }
}

// ============================================================================
// 2. NVFP4 WINNER (1 CTA/SM Deep Pipe — beat 2-CTA/SM CandA by 1.80x-1.96x on 450 W 5090!):
//    - w13: 128x128x128, 5 stages (90.1 KiB <= 99 KiB), 8 MMA warps (2x4 -> 64x32/warp) + 1 TMA warp = 288 thr
//    - w2:  128x256x128, 3 stages (81.0 KiB <= 99 KiB), 8 MMA warps (2x4 -> 64x64/warp) + 1 TMA warp = 288 thr
//    - SWIZZLE_64B, BK = 128 (64 bytes/row -> 2x m16n8k64 per stage, 1 u32 word unpacks all 8 B scales!)
//    - Zero spills, zero stack frames, ~972 TFLOP/s w13 + ~1,034 TFLOP/s w2 on RTX 5090 @ 450 W!
// ============================================================================
template <bool IS_W13, int BM, int BN, int STAGES, int STRIPE_NT = 0>
__device__ __forceinline__ void moe_tma_nvfp4_impl(
    const CUtensorMap* __restrict__ tmap_a,       // 2D [K/2, M_cap], box [64, BM], SWIZZLE_64B
    const CUtensorMap* __restrict__ tmap_b,       // 3D [K/2, N, E],  box [64, BN, 1], SWIZZLE_64B
    const uint8_t* __restrict__ A_s,              // [M_cap, K/16] UE4M3
    const float* __restrict__ A_gs,               // [M_cap] (nullptr for w2)
    const uint8_t* __restrict__ B_bases,          // [E, N] UE4M3
    const uint32_t* __restrict__ B_offs,          // [E, N, K/128]
    const float* __restrict__ B_gs,               // [E]
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ expert_ends,
    const TileDesc* __restrict__ tile_queue,
    const int32_t* __restrict__ tile_meta,
    uint8_t* __restrict__ mid_q,
    uint8_t* __restrict__ mid_s,
    __nv_bfloat16* __restrict__ out_bf16,
    int e_begin,
    int N,
    int K,
    int stripe_nt_off = 0
) {
    constexpr int BK_BYTES = 64;
    constexpr int WARP_M_CNT = (BM >= 64) ? 2 : 1;
    constexpr int WM = BM / WARP_M_CNT; // 64 (BM=128), 32 (BM=32), 16 (BM=16)
    constexpr int MI_TILES = WM / 16;   // 4, 2, 1
    constexpr int NUM_CONS_WARPS = WARP_M_CNT * 4;
    constexpr int A_ITERS = (BM + 31) / 32;
    constexpr int WN = BN / 4;          // 32 for w13 (4 ni), 64 for w2 (8 ni)
    constexpr int WN_TILES = WN / 8;    // 4 for w13, 8 for w2
    constexpr uint32_t TX_BYTES = (BM + BN) * BK_BYTES;

    extern __shared__ __align__(1024) uint8_t smem_raw[];
    uint8_t* smem_Aq = smem_raw;
    uint8_t* smem_Bq = smem_Aq + STAGES * BM * BK_BYTES;
    // 2 uint32_t scale words per row per stage (k_sub=0 -> 4 bytes, k_sub=1 -> 4 bytes)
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

    const int total_tiles = (STRIPE_NT > 0) ? (tile_meta[1] * STRIPE_NT) : (IS_W13 ? tile_meta[0] : tile_meta[1]);
    if (total_tiles <= 0) {
        return;
    }

    const int k_steps = K >> 7;         // K / 128 (18 for w13, 9 for w2!)
    const int k_words = K >> 7;         // K / 128 (uint64 stride of A_s == u32 stride of B_offs!)

    if (warp_id == NUM_CONS_WARPS) {
        // ===== TMA PRODUCER WARP =====
        int stage = 0;
        uint32_t phase = 1u;

        for (int tile_idx = static_cast<int>(blockIdx.x); tile_idx < total_tiles; tile_idx += static_cast<int>(gridDim.x)) {
            int q_idx = tile_idx;
            int nt_loc = 0;
            if constexpr (STRIPE_NT == 2) {
                const int half_t = total_tiles >> 1;
                if (tile_idx >= half_t) { nt_loc = 1; q_idx = tile_idx - half_t; }
            }
            const TileDesc td = tile_queue[q_idx];
            const int le = static_cast<int>(td.expert);
            const int ge = e_begin + le;
            const int m0 = expert_offsets[le] + static_cast<int>(td.m_tile) * BM;
            const int m_end = expert_ends[le];
            const int tile_m = min(BM, m_end - m0);
            const int n0 = (STRIPE_NT > 0) ? ((stripe_nt_off + nt_loc) * BN) : (static_cast<int>(td.n_tile) * BN);

            const uint8_t* Be_bases = B_bases + static_cast<int64_t>(ge) * N + n0;
            const uint32_t* Be_offs = B_offs + (static_cast<int64_t>(ge) * N + n0) * k_words;
            const uint2* As_u2 = reinterpret_cast<const uint2*>(A_s) + static_cast<int64_t>(m0) * k_words;

            constexpr int B_ITERS = BN / 32; // 4 for w13, 8 for w2
            uint32_t base_x4[B_ITERS];
            #pragma unroll
            for (int i = 0; i < B_ITERS; ++i) {
                base_x4[i] = static_cast<uint32_t>(Be_bases[lane + i * 32]) * 0x01010101u;
            }

            for (int ks = 0; ks < k_steps; ++ks) {
                mbarrier_wait_parity(&empty_mbar[stage], phase);

                uint8_t* dst_a = smem_Aq + stage * (BM * BK_BYTES);
                uint8_t* dst_b = smem_Bq + stage * (BN * BK_BYTES);
                if (lane == 0) {
                    mbarrier_expect_tx(&full_mbar[stage], TX_BYTES);
                    tma_load_2d(dst_a, tmap_a, &full_mbar[stage], ks * BK_BYTES, m0);
                    tma_load_3d(dst_b, tmap_b, &full_mbar[stage], ks * BK_BYTES, n0, ge);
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
                            sa = As_u2[static_cast<int64_t>(r) * k_words + ks];
                        }
                        s_as0[r] = sa.x;
                        s_as1[r] = sa.y;
                    }
                }
                #pragma unroll
                for (int i = 0; i < B_ITERS; ++i) {
                    const int r = lane + i * 32;
                    const uint32_t packed = Be_offs[static_cast<int64_t>(r) * k_words + ks];
                    // One u32 word unpacks BOTH k_sub=0 (low nibbles) and k_sub=1 (high nibbles)!
                    s_bs0[r] = base_x4[i] - (packed & 0x0F0F0F0Fu);
                    s_bs1[r] = base_x4[i] - ((packed >> 4) & 0x0F0F0F0Fu);
                }

                mbarrier_arrive(&full_mbar[stage]);
                if (++stage == STAGES) {
                    stage = 0;
                    phase ^= 1u;
                }
            }
        }
    } else {
        // ===== MMA CONSUMER WARPS =====
        const int warp_m = (WARP_M_CNT == 1) ? 0 : (warp_id >> 2);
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
                const uint32_t stg_as_base = smem_base + OFF_AS + static_cast<uint32_t>((stage * BM * 2 + warp_m * WM + g_ld + ((lane & 1) << 3)) * 4);
                const uint32_t stg_bs_base = smem_base + OFF_BS + static_cast<uint32_t>((stage * BN * 2 + warp_n * WN + g_ld) * 4);
                const int row_a_ld = warp_m * WM + (lane & 15);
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

                // Fence generic-proxy LDSM/LDS reads before releasing empty_mbar to async TMA proxy!
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                mbarrier_arrive_addr(smem_base + OFF_EMPTY + static_cast<uint32_t>(stage * 8));
                if (++stage == STAGES) {
                    stage = 0;
                    phase ^= 1u;
                }
            }

            int q_idx = tile_idx;
            int nt_loc = 0;
            if constexpr (STRIPE_NT == 2) {
                const int half_t = total_tiles >> 1;
                if (tile_idx >= half_t) { nt_loc = 1; q_idx = tile_idx - half_t; }
            }
            const TileDesc td = tile_queue[q_idx];
            const int le = static_cast<int>(td.expert);
            const int ge = e_begin + le;
            const int m0 = expert_offsets[le] + static_cast<int>(td.m_tile) * BM;
            const int tile_m = min(BM, expert_ends[le] - m0);
            const int n0 = (STRIPE_NT > 0) ? (nt_loc * BN) : (static_cast<int>(td.n_tile) * BN);
            const int out_stride = (STRIPE_NT > 0) ? (STRIPE_NT * BN) : N;
            const int g = lane >> 2;
            const int t = lane & 3;
            const float b_gs = B_gs[ge];
            const int inter_half = N >> 2;
            const int inter_blocks = N >> 5;

            #pragma unroll
            for (int mi = 0; mi < MI_TILES; ++mi) {
                const int rm0 = warp_m * WM + mi * 16 + g;
                const int rm1 = rm0 + 8;
                const bool v0 = (rm0 < tile_m);
                const bool v1 = (rm1 < tile_m);
                const float gs0 = IS_W13
                    ? (v0 ? (A_gs[m0 + rm0] * b_gs) : 0.0f)
                    : (MID_NVFP4_GS * b_gs);
                const float gs1 = IS_W13
                    ? (v1 ? (A_gs[m0 + rm1] * b_gs) : 0.0f)
                    : (MID_NVFP4_GS * b_gs);

                if constexpr (IS_W13) {
                    // WN = 32 -> 4 ni tiles = 1 EXACT 16-element NVFP4 block per warp!
                    const int j_base = (n0 + warp_n * WN) >> 1;
                    quantize_store_nvfp4_quad16(
                        softcapped_swiglu_fast(acc[mi][0][0] * gs0, acc[mi][0][1] * gs0),
                        softcapped_swiglu_fast(acc[mi][1][0] * gs0, acc[mi][1][1] * gs0),
                        softcapped_swiglu_fast(acc[mi][2][0] * gs0, acc[mi][2][1] * gs0),
                        softcapped_swiglu_fast(acc[mi][3][0] * gs0, acc[mi][3][1] * gs0),
                        mid_q, mid_s, m0 + rm0, j_base, t, v0, inter_half, inter_blocks
                    );
                    quantize_store_nvfp4_quad16(
                        softcapped_swiglu_fast(acc[mi][0][2] * gs1, acc[mi][0][3] * gs1),
                        softcapped_swiglu_fast(acc[mi][1][2] * gs1, acc[mi][1][3] * gs1),
                        softcapped_swiglu_fast(acc[mi][2][2] * gs1, acc[mi][2][3] * gs1),
                        softcapped_swiglu_fast(acc[mi][3][2] * gs1, acc[mi][3][3] * gs1),
                        mid_q, mid_s, m0 + rm1, j_base, t, v1, inter_half, inter_blocks
                    );
                } else {
                    #pragma unroll
                    for (int ni = 0; ni < WN_TILES; ++ni) {
                        const int gn = n0 + warp_n * WN + ni * 8 + t * 2;
                        if (v0) {
                            *reinterpret_cast<__nv_bfloat162*>(
                                out_bf16 + static_cast<int64_t>(m0 + rm0) * out_stride + gn
                            ) = __float22bfloat162_rn(make_float2(acc[mi][ni][0] * gs0, acc[mi][ni][1] * gs0));
                        }
                        if (v1) {
                            *reinterpret_cast<__nv_bfloat162*>(
                                out_bf16 + static_cast<int64_t>(m0 + rm1) * out_stride + gn
                            ) = __float22bfloat162_rn(make_float2(acc[mi][ni][2] * gs1, acc[mi][ni][3] * gs1));
                        }
                    }
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(288, 1) void moe_tma_nvfp4_w13_swiglu_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ A_s,
    const float* __restrict__ A_gs,
    const uint8_t* __restrict__ B_bases,
    const uint32_t* __restrict__ B_offs,
    const float* __restrict__ B_gs,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ expert_ends,
    const TileDesc* __restrict__ tile_queue,
    const int32_t* __restrict__ tile_meta,
    uint8_t* __restrict__ mid_q,
    uint8_t* __restrict__ mid_s,
    int e_begin,
    int N,
    int K
) {
    moe_tma_nvfp4_impl<true, 128, 128, 5>(
        &tmap_a, &tmap_b, A_s, A_gs, B_bases, B_offs, B_gs,
        expert_offsets, expert_ends, tile_queue, tile_meta,
        mid_q, mid_s, nullptr, e_begin, N, K
    );
}

extern "C" __global__ __launch_bounds__(288, 1) void moe_tma_nvfp4_w2_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ A_s,
    const uint8_t* __restrict__ B_bases,
    const uint32_t* __restrict__ B_offs,
    const float* __restrict__ B_gs,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ expert_ends,
    const TileDesc* __restrict__ tile_queue,
    const int32_t* __restrict__ tile_meta,
    __nv_bfloat16* __restrict__ out_bf16,
    int e_begin,
    int N,
    int K
) {
    moe_tma_nvfp4_impl<false, 128, 256, 3, 0>(
        &tmap_a, &tmap_b, A_s, nullptr, B_bases, B_offs, B_gs,
        expert_offsets, expert_ends, tile_queue, tile_meta,
        nullptr, nullptr, out_bf16, e_begin, N, K
    );
}

extern "C" __global__ __launch_bounds__(288, 1) void moe_tma_nvfp4_w2_stripe1_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ A_s,
    const uint8_t* __restrict__ B_bases,
    const uint32_t* __restrict__ B_offs,
    const float* __restrict__ B_gs,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ expert_ends,
    const TileDesc* __restrict__ tile_queue,
    const int32_t* __restrict__ tile_meta,
    __nv_bfloat16* __restrict__ out_bf16_stripe,
    int e_begin,
    int N,
    int K,
    int stripe_nt_off
) {
    moe_tma_nvfp4_impl<false, 128, 256, 3, 1>(
        &tmap_a, &tmap_b, A_s, nullptr, B_bases, B_offs, B_gs,
        expert_offsets, expert_ends, tile_queue, tile_meta,
        nullptr, nullptr, out_bf16_stripe, e_begin, N, K, stripe_nt_off
    );
}

extern "C" __global__ __launch_bounds__(288, 1) void moe_tma_nvfp4_w2_stripe2_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ A_s,
    const uint8_t* __restrict__ B_bases,
    const uint32_t* __restrict__ B_offs,
    const float* __restrict__ B_gs,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ expert_ends,
    const TileDesc* __restrict__ tile_queue,
    const int32_t* __restrict__ tile_meta,
    __nv_bfloat16* __restrict__ out_bf16_stripe,
    int e_begin,
    int N,
    int K,
    int stripe_nt_off
) {
    moe_tma_nvfp4_impl<false, 128, 256, 3, 2>(
        &tmap_a, &tmap_b, A_s, nullptr, B_bases, B_offs, B_gs,
        expert_offsets, expert_ends, tile_queue, tile_meta,
        nullptr, nullptr, out_bf16_stripe, e_begin, N, K, stripe_nt_off
    );
}

extern "C" __global__ __launch_bounds__(160, 2) void moe_tma_nvfp4_w13_swiglu_bm16_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ A_s,
    const float* __restrict__ A_gs,
    const uint8_t* __restrict__ B_bases,
    const uint32_t* __restrict__ B_offs,
    const float* __restrict__ B_gs,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ expert_ends,
    const TileDesc* __restrict__ tile_queue,
    const int32_t* __restrict__ tile_meta,
    uint8_t* __restrict__ mid_q,
    uint8_t* __restrict__ mid_s,
    int e_begin,
    int N,
    int K
) {
    moe_tma_nvfp4_impl<true, 16, 128, 4>(
        &tmap_a, &tmap_b, A_s, A_gs, B_bases, B_offs, B_gs,
        expert_offsets, expert_ends, tile_queue, tile_meta,
        mid_q, mid_s, nullptr, e_begin, N, K
    );
}

extern "C" __global__ __launch_bounds__(160, 1) void moe_tma_nvfp4_w2_bm16_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ A_s,
    const uint8_t* __restrict__ B_bases,
    const uint32_t* __restrict__ B_offs,
    const float* __restrict__ B_gs,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ expert_ends,
    const TileDesc* __restrict__ tile_queue,
    const int32_t* __restrict__ tile_meta,
    __nv_bfloat16* __restrict__ out_bf16,
    int e_begin,
    int N,
    int K
) {
    moe_tma_nvfp4_impl<false, 16, 256, 3>(
        &tmap_a, &tmap_b, A_s, nullptr, B_bases, B_offs, B_gs,
        expert_offsets, expert_ends, tile_queue, tile_meta,
        nullptr, nullptr, out_bf16, e_begin, N, K
    );
}

extern "C" __global__ __launch_bounds__(160, 2) void moe_tma_nvfp4_w13_swiglu_bm32_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ A_s,
    const float* __restrict__ A_gs,
    const uint8_t* __restrict__ B_bases,
    const uint32_t* __restrict__ B_offs,
    const float* __restrict__ B_gs,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ expert_ends,
    const TileDesc* __restrict__ tile_queue,
    const int32_t* __restrict__ tile_meta,
    uint8_t* __restrict__ mid_q,
    uint8_t* __restrict__ mid_s,
    int e_begin,
    int N,
    int K
) {
    moe_tma_nvfp4_impl<true, 32, 128, 4>(
        &tmap_a, &tmap_b, A_s, A_gs, B_bases, B_offs, B_gs,
        expert_offsets, expert_ends, tile_queue, tile_meta,
        mid_q, mid_s, nullptr, e_begin, N, K
    );
}

extern "C" __global__ __launch_bounds__(160, 1) void moe_tma_nvfp4_w2_bm32_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ A_s,
    const uint8_t* __restrict__ B_bases,
    const uint32_t* __restrict__ B_offs,
    const float* __restrict__ B_gs,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ expert_ends,
    const TileDesc* __restrict__ tile_queue,
    const int32_t* __restrict__ tile_meta,
    __nv_bfloat16* __restrict__ out_bf16,
    int e_begin,
    int N,
    int K
) {
    moe_tma_nvfp4_impl<false, 32, 256, 3>(
        &tmap_a, &tmap_b, A_s, nullptr, B_bases, B_offs, B_gs,
        expert_offsets, expert_ends, tile_queue, tile_meta,
        nullptr, nullptr, out_bf16, e_begin, N, K
    );
}

// ============================================================================
// 4. MXFP8 (Layers 20..23): 128x128x64, 5 stages (82.6 KiB <= 99 KiB), 1 CTA/SM
//    - 8 MMA warps in 4x2 grid (32x64/warp -> WN=64 = 32 post-SwiGLU channels = 1 exact MXFP8 block!)
//    - + 1 TMA producer warp = 288 threads
//    - SWIZZLE_64B, BK = 64 (2x m16n8k32 per stage), register-fused w13 -> SwiGLU -> MXFP8 store!
// ============================================================================
template <bool IS_W13, int BM, int STAGES>
__device__ __forceinline__ void moe_tma_mxfp8_impl(
    const CUtensorMap* __restrict__ tmap_a,       // 2D [K, M_cap], box [64, BM], SWIZZLE_64B
    const CUtensorMap* __restrict__ tmap_b,       // 3D [K, N, E],  box [64, 128, 1], SWIZZLE_64B
    const uint8_t* __restrict__ A_s,              // [M_cap, K/32] UE8M0
    const uint8_t* __restrict__ B_s,              // [E, N, K/32] UE8M0
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ expert_ends,
    const TileDesc* __restrict__ tile_queue,
    const int32_t* __restrict__ tile_meta,
    uint8_t* __restrict__ mid_q,                  // w13 output: [M_cap, 1152] E4M3
    uint8_t* __restrict__ mid_s,                  // w13 output: [M_cap, 36] UE8M0
    __nv_bfloat16* __restrict__ out_bf16,         // w2 output:  [M_cap, 2304] BF16
    int e_begin,
    int N,
    int K
) {
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int WARP_M_CNT = (BM >= 64) ? 4 : 1;
    constexpr int WM = BM / WARP_M_CNT; // 32 (BM=128/32), 16 (BM=16)
    constexpr int MI_TILES = WM / 16;   // 2 or 1
    constexpr int NUM_CONS_WARPS = WARP_M_CNT * 2;
    constexpr int A_ITERS = (BM + 31) / 32;
    constexpr uint32_t TX_BYTES = (BM + BN) * BK;

    extern __shared__ __align__(1024) uint8_t smem_raw[];
    uint8_t* smem_Aq = smem_raw;
    uint8_t* smem_Bq = smem_Aq + STAGES * BM * BK;
    // 2 UE8M0 bytes per row per stage (k_sub=0, k_sub=1) stored as [2][BM/BN] uint8_t per stage
    uint8_t* smem_As = smem_Bq + STAGES * BN * BK;
    uint8_t* smem_Bs = smem_As + STAGES * BM * 2;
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
    if (total_tiles <= 0) {
        return;
    }

    const int k_steps = K >> 6;  // K / 64 (36 for w13, 18 for w2)

    if (warp_id == NUM_CONS_WARPS) {
        int stage = 0;
        uint32_t phase = 1u;

        for (int tile_idx = static_cast<int>(blockIdx.x); tile_idx < total_tiles; tile_idx += static_cast<int>(gridDim.x)) {
            const TileDesc td = tile_queue[tile_idx];
            const int le = static_cast<int>(td.expert);
            const int ge = e_begin + le;
            const int m0 = expert_offsets[le] + static_cast<int>(td.m_tile) * BM;
            const int m_end = expert_ends[le];
            const int tile_m = min(BM, m_end - m0);
            const int n0 = static_cast<int>(td.n_tile) * BN;

            const uint16_t* As_u16 = reinterpret_cast<const uint16_t*>(A_s) + static_cast<int64_t>(m0) * k_steps;
            const uint16_t* Bs_u16 = reinterpret_cast<const uint16_t*>(B_s) + (static_cast<int64_t>(ge) * N + n0) * k_steps;

            for (int ks = 0; ks < k_steps; ++ks) {
                mbarrier_wait_parity(&empty_mbar[stage], phase);

                uint8_t* dst_a = smem_Aq + stage * (BM * BK);
                uint8_t* dst_b = smem_Bq + stage * (BN * BK);
                if (lane == 0) {
                    mbarrier_expect_tx(&full_mbar[stage], TX_BYTES);
                    tma_load_2d(dst_a, tmap_a, &full_mbar[stage], ks * BK, m0);
                    tma_load_3d(dst_b, tmap_b, &full_mbar[stage], ks * BK, n0, ge);
                }

                uint8_t* s_as0 = smem_As + stage * (BM * 2);
                uint8_t* s_as1 = s_as0 + BM;
                uint8_t* s_bs0 = smem_Bs + stage * (BN * 2);
                uint8_t* s_bs1 = s_bs0 + BN;

                #pragma unroll
                for (int i = 0; i < A_ITERS; ++i) {
                    const int r = lane + i * 32;
                    if (r < BM) {
                        uint16_t sa = 0x7F7Fu;
                        if (r < tile_m) {
                            sa = As_u16[static_cast<int64_t>(r) * k_steps + ks];
                        }
                        s_as0[r] = static_cast<uint8_t>(sa & 0xFFu);
                        s_as1[r] = static_cast<uint8_t>(sa >> 8);
                    }
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r = lane + i * 32;
                    const uint16_t sb = Bs_u16[static_cast<int64_t>(r) * k_steps + ks];
                    s_bs0[r] = static_cast<uint8_t>(sb & 0xFFu);
                    s_bs1[r] = static_cast<uint8_t>(sb >> 8);
                }

                mbarrier_arrive(&full_mbar[stage]);
                if (++stage == STAGES) {
                    stage = 0;
                    phase ^= 1u;
                }
            }
        }
    } else {
        const int warp_m = (WARP_M_CNT == 1) ? 0 : (warp_id >> 1);
        const int warp_n = warp_id & 1;
        const int g = lane >> 2;
        const int t = lane & 3;
        const int row_a_ld = warp_m * WM + (lane & 15);
        const int col16_a_ld = lane >> 4;
        const int row_b_ld = warp_n * 64 + ((lane >> 4) << 3) + (lane & 7);
        const int col16_b_ld = (lane >> 3) & 1;
        const int sfa_row_off = warp_m * WM + g + ((lane & 1) << 3);
        const int sfb_row_off = warp_n * 64 + g;

        const uint32_t base_Aq_saddr = smem_u32(smem_Aq);
        const uint32_t base_Bq_saddr = smem_u32(smem_Bq);

        int stage = 0;
        uint32_t phase = 0u;

        for (int tile_idx = static_cast<int>(blockIdx.x); tile_idx < total_tiles; tile_idx += static_cast<int>(gridDim.x)) {
            const TileDesc td = tile_queue[tile_idx];
            const int le = static_cast<int>(td.expert);
            const int m0 = expert_offsets[le] + static_cast<int>(td.m_tile) * BM;
            const int m_end = expert_ends[le];
            const int tile_m = min(BM, m_end - m0);
            const int n0 = static_cast<int>(td.n_tile) * BN;

            float acc[MI_TILES][8][4];
            #pragma unroll
            for (int mi = 0; mi < MI_TILES; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    acc[mi][ni][0] = 0.0f;
                    acc[mi][ni][1] = 0.0f;
                    acc[mi][ni][2] = 0.0f;
                    acc[mi][ni][3] = 0.0f;
                }
            }

            for (int ks = 0; ks < k_steps; ++ks) {
                mbarrier_wait_parity(&full_mbar[stage], phase);

                const uint32_t stg_a = base_Aq_saddr + static_cast<uint32_t>(stage * (BM * BK));
                const uint32_t stg_b = base_Bq_saddr + static_cast<uint32_t>(stage * (BN * BK));
                const uint8_t* s_as_base = smem_As + stage * (BM * 2);
                const uint8_t* s_bs_base = smem_Bs + stage * (BN * 2);

                #pragma unroll
                for (int ksub = 0; ksub < 2; ++ksub) {
                    const uint8_t* s_as = s_as_base + ksub * BM;
                    const uint8_t* s_bs = s_bs_base + ksub * BN;
                    const int c_off = ksub * 2;

                    uint32_t a0[MI_TILES], a1[MI_TILES], a2[MI_TILES], a3[MI_TILES], sfa[MI_TILES];
                    #pragma unroll
                    for (int mi = 0; mi < MI_TILES; ++mi) {
                        ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi],
                                    swizzle_64b_addr(stg_a, row_a_ld + mi * 16, col16_a_ld + c_off));
                        sfa[mi] = static_cast<uint32_t>(s_as[sfa_row_off + mi * 16]);
                    }

                    #pragma unroll
                    for (int nb = 0; nb < 4; ++nb) {
                        uint32_t b00, b01, b10, b11;
                        ldmatrix_x4(b00, b01, b10, b11,
                                    swizzle_64b_addr(stg_b, row_b_ld + nb * 16, col16_b_ld + c_off));
                        const uint32_t sfb0 = static_cast<uint32_t>(s_bs[sfb_row_off + nb * 16]);
                        const uint32_t sfb1 = static_cast<uint32_t>(s_bs[sfb_row_off + nb * 16 + 8]);
                        #pragma unroll
                        for (int mi = 0; mi < MI_TILES; ++mi) {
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

                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                mbarrier_arrive(&empty_mbar[stage]);
                if (++stage == STAGES) {
                    stage = 0;
                    phase ^= 1u;
                }
            }

            const int inter_size = N >> 1;      // 1152
            const int inter_blocks = N >> 6;    // 36
            #pragma unroll
            for (int mi = 0; mi < MI_TILES; ++mi) {
                const int rm0 = warp_m * WM + mi * 16 + g;
                const int rm1 = rm0 + 8;
                const bool v0 = (rm0 < tile_m);
                const bool v1 = (rm1 < tile_m);

                if constexpr (IS_W13) {
                    float y0[8], y1[8];
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        y0[k] = softcapped_swiglu_fast(acc[mi][k][0], acc[mi][k][1]);
                        y1[k] = softcapped_swiglu_fast(acc[mi][k][2], acc[mi][k][3]);
                    }
                    const int j_base = (n0 + warp_n * 64) >> 1;
                    quantize_store_mxfp8_quad32(y0, mid_q, mid_s, m0 + rm0, j_base, t, v0, inter_size, inter_blocks);
                    quantize_store_mxfp8_quad32(y1, mid_q, mid_s, m0 + rm1, j_base, t, v1, inter_size, inter_blocks);
                } else {
                    #pragma unroll
                    for (int ni = 0; ni < 8; ++ni) {
                        const int gn = n0 + warp_n * 64 + ni * 8 + t * 2;
                        if (v0) {
                            *reinterpret_cast<__nv_bfloat162*>(
                                out_bf16 + static_cast<int64_t>(m0 + rm0) * N + gn
                            ) = __float22bfloat162_rn(make_float2(acc[mi][ni][0], acc[mi][ni][1]));
                        }
                        if (v1) {
                            *reinterpret_cast<__nv_bfloat162*>(
                                out_bf16 + static_cast<int64_t>(m0 + rm1) * N + gn
                            ) = __float22bfloat162_rn(make_float2(acc[mi][ni][2], acc[mi][ni][3]));
                        }
                    }
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(288, 1) void moe_tma_mxfp8_w13_swiglu_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ A_s,
    const uint8_t* __restrict__ B_s,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ expert_ends,
    const TileDesc* __restrict__ tile_queue,
    const int32_t* __restrict__ tile_meta,
    uint8_t* __restrict__ mid_q,
    uint8_t* __restrict__ mid_s,
    int e_begin,
    int N,
    int K
) {
    moe_tma_mxfp8_impl<true, 128, 5>(
        &tmap_a, &tmap_b, A_s, B_s,
        expert_offsets, expert_ends, tile_queue, tile_meta,
        mid_q, mid_s, nullptr, e_begin, N, K
    );
}

extern "C" __global__ __launch_bounds__(288, 1) void moe_tma_mxfp8_w2_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ A_s,
    const uint8_t* __restrict__ B_s,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ expert_ends,
    const TileDesc* __restrict__ tile_queue,
    const int32_t* __restrict__ tile_meta,
    __nv_bfloat16* __restrict__ out_bf16,
    int e_begin,
    int N,
    int K
) {
    moe_tma_mxfp8_impl<false, 128, 5>(
        &tmap_a, &tmap_b, A_s, B_s,
        expert_offsets, expert_ends, tile_queue, tile_meta,
        nullptr, nullptr, out_bf16, e_begin, N, K
    );
}

extern "C" __global__ __launch_bounds__(96, 2) void moe_tma_mxfp8_w13_swiglu_bm16_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ A_s,
    const uint8_t* __restrict__ B_s,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ expert_ends,
    const TileDesc* __restrict__ tile_queue,
    const int32_t* __restrict__ tile_meta,
    uint8_t* __restrict__ mid_q,
    uint8_t* __restrict__ mid_s,
    int e_begin,
    int N,
    int K
) {
    moe_tma_mxfp8_impl<true, 16, 4>(
        &tmap_a, &tmap_b, A_s, B_s,
        expert_offsets, expert_ends, tile_queue, tile_meta,
        mid_q, mid_s, nullptr, e_begin, N, K
    );
}

extern "C" __global__ __launch_bounds__(96, 2) void moe_tma_mxfp8_w2_bm16_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ A_s,
    const uint8_t* __restrict__ B_s,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ expert_ends,
    const TileDesc* __restrict__ tile_queue,
    const int32_t* __restrict__ tile_meta,
    __nv_bfloat16* __restrict__ out_bf16,
    int e_begin,
    int N,
    int K
) {
    moe_tma_mxfp8_impl<false, 16, 4>(
        &tmap_a, &tmap_b, A_s, B_s,
        expert_offsets, expert_ends, tile_queue, tile_meta,
        nullptr, nullptr, out_bf16, e_begin, N, K
    );
}

extern "C" __global__ __launch_bounds__(96, 2) void moe_tma_mxfp8_w13_swiglu_bm32_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ A_s,
    const uint8_t* __restrict__ B_s,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ expert_ends,
    const TileDesc* __restrict__ tile_queue,
    const int32_t* __restrict__ tile_meta,
    uint8_t* __restrict__ mid_q,
    uint8_t* __restrict__ mid_s,
    int e_begin,
    int N,
    int K
) {
    moe_tma_mxfp8_impl<true, 32, 4>(
        &tmap_a, &tmap_b, A_s, B_s,
        expert_offsets, expert_ends, tile_queue, tile_meta,
        mid_q, mid_s, nullptr, e_begin, N, K
    );
}

extern "C" __global__ __launch_bounds__(96, 2) void moe_tma_mxfp8_w2_bm32_kernel(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ A_s,
    const uint8_t* __restrict__ B_s,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ expert_ends,
    const TileDesc* __restrict__ tile_queue,
    const int32_t* __restrict__ tile_meta,
    __nv_bfloat16* __restrict__ out_bf16,
    int e_begin,
    int N,
    int K
) {
    moe_tma_mxfp8_impl<false, 32, 4>(
        &tmap_a, &tmap_b, A_s, B_s,
        expert_offsets, expert_ends, tile_queue, tile_meta,
        nullptr, nullptr, out_bf16, e_begin, N, K
    );
}
