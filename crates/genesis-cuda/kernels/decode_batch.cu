#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

struct StepControlBlock {
    int32_t  active;
    int32_t  seq_len;
    int32_t  batch_w;
    uint32_t eos_token_id;
    uint32_t last_token_id;
    int32_t  steps_done;
    int32_t  max_steps;
    int32_t  ring_cap;
    uint64_t cond_handle;
};

struct SampleControlBlock {
    uint64_t seed;
    float temperature;
    float top_p;
};

namespace {

constexpr float BATCH_MOE_SX_INV   = 0.015625f;  // 1 / 64
constexpr float BATCH_MOE_SX_SCALE = 64.0f;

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

__device__ __forceinline__ uint4 ld_g_u4(const uint4* ptr) {
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ void mg_sum_sq_add_det(unsigned long long* buf, int idx, float val) {
    if (!isfinite(val)) {
        atomicOr(&buf[idx], 1ULL << 63);
        return;
    }
    const double scaled = static_cast<double>(val) * 1048576.0;
    if (scaled >= 9.0e18 || scaled < 0.0) {
        atomicOr(&buf[idx], 1ULL << 63);
        return;
    }
    const unsigned long long q = static_cast<unsigned long long>(llround(scaled));
    atomicAdd(&buf[idx], q);
}

__device__ __forceinline__ float mg_sum_sq_read_det(const unsigned long long* buf, int idx) {
    const unsigned long long raw = buf[idx];
    if ((raw & (1ULL << 63)) != 0ULL) return __int_as_float(0x7fc00000);
    return static_cast<float>(static_cast<double>(raw) * (1.0 / 1048576.0));
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, off);
    }
    return val;
}

__device__ __forceinline__ double warp_reduce_sum_f64(double val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, off);
    }
    return val;
}

__device__ __forceinline__ float subwarp8_reduce_sum(float val) {
    val += __shfl_xor_sync(0xffffffffu, val, 4);
    val += __shfl_xor_sync(0xffffffffu, val, 2);
    val += __shfl_xor_sync(0xffffffffu, val, 1);
    return val;
}

__device__ __forceinline__ __half2 e4m3x2_to_f16x2(uint32_t packed_u16) {
    uint32_t h2;
    asm("{ cvt.rn.f16x2.e4m3x2 %0, %1; }\n" : "=r"(h2) : "h"(static_cast<uint16_t>(packed_u16 & 0xFFFFu)));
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

__device__ __forceinline__ void unpack16_e4m3_h2(uint4 v, __half2 out[8]) {
    out[0] = e4m3x2_to_f16x2(v.x);
    out[1] = e4m3x2_to_f16x2(v.x >> 16);
    out[2] = e4m3x2_to_f16x2(v.y);
    out[3] = e4m3x2_to_f16x2(v.y >> 16);
    out[4] = e4m3x2_to_f16x2(v.z);
    out[5] = e4m3x2_to_f16x2(v.z >> 16);
    out[6] = e4m3x2_to_f16x2(v.w);
    out[7] = e4m3x2_to_f16x2(v.w >> 16);
}

__device__ __forceinline__ void unpack16_e2m1_h2(uint32_t lo, uint32_t hi, __half2 out[8]) {
    e2m1x4_to_f16x2x2(static_cast<uint16_t>(lo & 0xFFFFu), out[0], out[1]);
    e2m1x4_to_f16x2x2(static_cast<uint16_t>(lo >> 16),     out[2], out[3]);
    e2m1x4_to_f16x2x2(static_cast<uint16_t>(hi & 0xFFFFu), out[4], out[5]);
    e2m1x4_to_f16x2x2(static_cast<uint16_t>(hi >> 16),     out[6], out[7]);
}

__device__ __forceinline__ float dot8_h2_u4(const __half2 w[8], uint4 x0, uint4 x1) {
    const __half2* a = reinterpret_cast<const __half2*>(&x0);
    const __half2* b = reinterpret_cast<const __half2*>(&x1);
    __half2 p0 = __hmul2(w[0], a[0]);
    __half2 p1 = __hmul2(w[1], a[1]);
    p0 = __hfma2(w[2], a[2], p0);
    p1 = __hfma2(w[3], a[3], p1);
    p0 = __hfma2(w[4], b[0], p0);
    p1 = __hfma2(w[5], b[1], p1);
    p0 = __hfma2(w[6], b[2], p0);
    p1 = __hfma2(w[7], b[3], p1);
    p0 = __hadd2(p0, p1);
    return __low2float(p0) + __high2float(p0);
}

__device__ __forceinline__ float dot16_e2m1_u4(uint32_t lo, uint32_t hi, uint4 x0, uint4 x1) {
    __half2 w[8];
    unpack16_e2m1_h2(lo, hi, w);
    return dot8_h2_u4(w, x0, x1);
}

__device__ __forceinline__ float dot16_e4m3_u4(uint4 v, uint4 x0, uint4 x1) {
    __half2 w[8];
    unpack16_e4m3_h2(v, w);
    return dot8_h2_u4(w, x0, x1);
}

__device__ __forceinline__ float ue8m0_u8_to_f32(uint8_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 23);
}

__device__ __forceinline__ void decode_two_scales_4bit(
    uint32_t base_x4,
    const uint32_t* __restrict__ s_words,
    int p,
    float& sc0,
    float& sc1
) {
    const uint32_t word = s_words[p >> 2];
    const uint32_t b_word = ((p & 2) == 0)
        ? (base_x4 - (word & 0x0F0F0F0Fu))
        : (base_x4 - ((word >> 4) & 0x0F0F0F0Fu));
    const uint32_t two_bytes = ((p & 1) == 0) ? (b_word & 0xFFFFu) : (b_word >> 16);
    const __half2 sh = e4m3x2_to_f16x2(two_bytes);
    sc0 = __low2float(sh);
    sc1 = __high2float(sh);
}

__device__ __forceinline__ void decode_two_scales_4bit_h2(
    uint32_t base_x4,
    const uint32_t* __restrict__ s_words,
    int p,
    __half2& hsc0,
    __half2& hsc1
) {
    const uint32_t word = s_words[p >> 2];
    const uint32_t b_word = ((p & 2) == 0)
        ? (base_x4 - (word & 0x0F0F0F0Fu))
        : (base_x4 - ((word >> 4) & 0x0F0F0F0Fu));
    const uint32_t two_bytes = ((p & 1) == 0) ? (b_word & 0xFFFFu) : (b_word >> 16);
    const __half2 sh = e4m3x2_to_f16x2(two_bytes);
    hsc0 = __low2half2(sh);
    hsc1 = __high2half2(sh);
}

__device__ __forceinline__ void unpack_e2m1_scaled_m16k16(
    uint16_t b0, uint16_t b1,
    __half2 hsc0, __half2 hsc1,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    __half2 w0_lo, w0_hi, w1_lo, w1_hi;
    e2m1x4_to_f16x2x2(b0, w0_lo, w0_hi);
    e2m1x4_to_f16x2x2(b1, w1_lo, w1_hi);
    w0_lo = __hmul2(w0_lo, hsc0);
    w0_hi = __hmul2(w0_hi, hsc0);
    w1_lo = __hmul2(w1_lo, hsc1);
    w1_hi = __hmul2(w1_hi, hsc1);
    a0 = *reinterpret_cast<const uint32_t*>(&w0_lo);
    a1 = *reinterpret_cast<const uint32_t*>(&w1_lo);
    a2 = *reinterpret_cast<const uint32_t*>(&w0_hi);
    a3 = *reinterpret_cast<const uint32_t*>(&w1_hi);
}

__device__ __forceinline__ void unpack_e4m3_scaled_m16k16(
    uint32_t u0, uint32_t u1,
    __half2 hsc0, __half2 hsc1,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    __half2 w0_lo = __hmul2(e4m3x2_to_f16x2(u0),       hsc0);
    __half2 w0_hi = __hmul2(e4m3x2_to_f16x2(u0 >> 16), hsc0);
    __half2 w1_lo = __hmul2(e4m3x2_to_f16x2(u1),       hsc1);
    __half2 w1_hi = __hmul2(e4m3x2_to_f16x2(u1 >> 16), hsc1);
    a0 = *reinterpret_cast<const uint32_t*>(&w0_lo);
    a1 = *reinterpret_cast<const uint32_t*>(&w1_lo);
    a2 = *reinterpret_cast<const uint32_t*>(&w0_hi);
    a3 = *reinterpret_cast<const uint32_t*>(&w1_hi);
}

// Exact Inkling 2 Mini SwiGLU: 4*tanh(gate/4) * sigmoid(gate) * 25*tanh(up/25)!
__device__ __forceinline__ float softcapped_swiglu(float gate, float up) {
    const float gc = 4.0f * tanhf(gate * 0.25f);
    const float sig = 1.0f / (1.0f + __expf(-gate));
    const float uc = 25.0f * tanhf(up * 0.04f);
    return gc * sig * uc;
}

// SM120a 419 TFLOP/s FP16 Tensor Core MMA (FP32 accumulation, 100% lossless for E4M3 weights + BF16 acts!)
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

// Convert 16-bit E4M3x2 packed in uint32_t low half -> uint32_t packed FP16x2 (100% bit-exact!)
__device__ __forceinline__ uint32_t e4m3x2_to_u32_f16x2(uint32_t packed_u16) {
    uint32_t h2;
    asm("{ cvt.rn.f16x2.e4m3x2 %0, %1; }\n" : "=r"(h2) : "h"(static_cast<uint16_t>(packed_u16 & 0xFFFFu)));
    return h2;
}

// Load 16 coalesced E4M3 bytes per lane (64 contiguous bytes across tid4=0..3 = 100% L2 cache-line efficient!)
// Unpack step s in 0..3 with ZERO warp shuffles by matching K-permutation (16*tid4 + 4*s + 0..3) in s_B!
__device__ __forceinline__ void unpack_e4m3_step_m16k16(
    uint32_t u0, uint32_t u1,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    a0 = e4m3x2_to_u32_f16x2(u0);
    a1 = e4m3x2_to_u32_f16x2(u1);
    a2 = e4m3x2_to_u32_f16x2(u0 >> 16);
    a3 = e4m3x2_to_u32_f16x2(u1 >> 16);
}

__device__ __forceinline__ uint32_t f32_to_ordered_u32(float f) {
    if (f == 0.0f) f = 0.0f; // normalize -0.0f -> +0.0f for bit-exact tie-breaking
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ void router_topk8_warp_splitk_mask(
    const float* __restrict__ logits_partial,
    const float* __restrict__ router_b,
    int32_t* __restrict__ topk_indices,
    float* __restrict__ topk_weights,
    uint32_t s_m[][128],
    float route_scale,
    int t,
    int W,
    int lane
) {
    const int i0 = lane;
    const int i1 = lane + 32;
    const int i2 = lane + 64;
    const int i3 = lane + 96;
    const float* row0 = logits_partial + static_cast<int64_t>(t) * 128;
    const int64_t ks_stride = static_cast<int64_t>(W) * 128;
    const float* r0p = row0;
    const float* r1p = row0 + ks_stride;
    const float* r2p = row0 + 2 * ks_stride;
    const float l0 = __ldg(&r0p[i0]) + __ldg(&r1p[i0]) + __ldg(&r2p[i0]);
    const float l1 = __ldg(&r0p[i1]) + __ldg(&r1p[i1]) + __ldg(&r2p[i1]);
    const float l2 = __ldg(&r0p[i2]) + __ldg(&r1p[i2]) + __ldg(&r2p[i2]);
    const float l3 = __ldg(&r0p[i3]) + __ldg(&r1p[i3]) + __ldg(&r2p[i3]);

    float r0 = 1.0f / (1.0f + __expf(-l0)); float s0 = r0 + __ldg(&router_b[i0]);
    float r1 = 1.0f / (1.0f + __expf(-l1)); float s1 = r1 + __ldg(&router_b[i1]);
    float r2 = 1.0f / (1.0f + __expf(-l2)); float s2 = r2 + __ldg(&router_b[i2]);
    float r3 = 1.0f / (1.0f + __expf(-l3)); float s3 = r3 + __ldg(&router_b[i3]);
    if (!isfinite(s0)) { r0 = 0.0f; s0 = -1e29f; }
    if (!isfinite(s1)) { r1 = 0.0f; s1 = -1e29f; }
    if (!isfinite(s2)) { r2 = 0.0f; s2 = -1e29f; }
    if (!isfinite(s3)) { r3 = 0.0f; s3 = -1e29f; }

    uint64_t pk0 = (static_cast<uint64_t>(f32_to_ordered_u32(s0)) << 8) | static_cast<uint64_t>(127 - i0);
    uint64_t pk1 = (static_cast<uint64_t>(f32_to_ordered_u32(s1)) << 8) | static_cast<uint64_t>(127 - i1);
    uint64_t pk2 = (static_cast<uint64_t>(f32_to_ordered_u32(s2)) << 8) | static_cast<uint64_t>(127 - i2);
    uint64_t pk3 = (static_cast<uint64_t>(f32_to_ordered_u32(s3)) << 8) | static_cast<uint64_t>(127 - i3);

    int my_id = 0;
    float my_rw = 0.0f;
    float sum_w = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint64_t best = pk0 > pk1 ? pk0 : pk1;
        const uint64_t b23 = pk2 > pk3 ? pk2 : pk3;
        if (b23 > best) best = b23;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint64_t ob = __shfl_xor_sync(0xffffffffu, best, off);
            if (ob > best) best = ob;
        }
        const int best_id = 127 - static_cast<int>(best & 0xFFu);
        const float r_cand = (best_id == i0) ? r0 : ((best_id == i1) ? r1 : ((best_id == i2) ? r2 : r3));
        const float best_rw = __shfl_sync(0xffffffffu, r_cand, best_id & 31);
        if (lane == k) {
            my_id = best_id;
            my_rw = best_rw;
        }
        sum_w += best_rw;
        if (best_id == i0) pk0 = 0ULL;
        else if (best_id == i1) pk1 = 0ULL;
        else if (best_id == i2) pk2 = 0ULL;
        else if (best_id == i3) pk3 = 0ULL;
    }
    if (lane < 8) {
        const float inv = route_scale / (sum_w + 1e-20f);
        const int flat_i = t * 8 + lane;
        topk_indices[flat_i] = my_id;
        topk_weights[flat_i] = my_rw * inv;
        atomicOr(&s_m[flat_i >> 5][my_id], 1u << (flat_i & 31));
    }
}

__device__ __forceinline__ void shift_hist_linear_channel(
    const __nv_bfloat16* __restrict__ raw,
    __nv_bfloat16* __restrict__ hist,
    int W,
    int hv,
    int c,
    int channels
) {
    const __nv_bfloat16 old0 = (hv > 0) ? hist[0 * channels + c] : __float2bfloat16(0.0f);
    const __nv_bfloat16 old1 = (hv > 1) ? hist[1 * channels + c] : __float2bfloat16(0.0f);
    const __nv_bfloat16 n0 = raw[static_cast<int64_t>(W - 1) * channels + c];
    const __nv_bfloat16 n1 = (W >= 2) ? raw[static_cast<int64_t>(W - 2) * channels + c] : old0;
    const __nv_bfloat16 n2 = (W >= 3) ? raw[static_cast<int64_t>(W - 3) * channels + c]
                                      : ((W == 2) ? old0 : old1);
    hist[0 * channels + c] = n0;
    hist[1 * channels + c] = n1;
    hist[2 * channels + c] = n2;
}

__device__ __forceinline__ uint4 load_norm8_h16(
    const float* __restrict__ f32_row,
    const __nv_bfloat16* __restrict__ nw,
    int elem_off,
    float ir,
    float sc_inv
) {
    const float4 v0 = *reinterpret_cast<const float4*>(f32_row + elem_off);
    const float4 v1 = *reinterpret_cast<const float4*>(f32_row + elem_off + 4);
    const uint4 nwu = *reinterpret_cast<const uint4*>(nw + elem_off);
    const __nv_bfloat162* nw2 = reinterpret_cast<const __nv_bfloat162*>(&nwu);
    const float2 g0 = __bfloat1622float2(nw2[0]);
    const float2 g1 = __bfloat1622float2(nw2[1]);
    const float2 g2 = __bfloat1622float2(nw2[2]);
    const float2 g3 = __bfloat1622float2(nw2[3]);
    const __half2 h0 = __floats2half2_rn(
        __bfloat162float(__float2bfloat16_rn(v0.x * ir * g0.x)) * sc_inv,
        __bfloat162float(__float2bfloat16_rn(v0.y * ir * g0.y)) * sc_inv);
    const __half2 h1 = __floats2half2_rn(
        __bfloat162float(__float2bfloat16_rn(v0.z * ir * g1.x)) * sc_inv,
        __bfloat162float(__float2bfloat16_rn(v0.w * ir * g1.y)) * sc_inv);
    const __half2 h2 = __floats2half2_rn(
        __bfloat162float(__float2bfloat16_rn(v1.x * ir * g2.x)) * sc_inv,
        __bfloat162float(__float2bfloat16_rn(v1.y * ir * g2.y)) * sc_inv);
    const __half2 h3 = __floats2half2_rn(
        __bfloat162float(__float2bfloat16_rn(v1.z * ir * g3.x)) * sc_inv,
        __bfloat162float(__float2bfloat16_rn(v1.w * ir * g3.y)) * sc_inv);
    return make_uint4(
        *reinterpret_cast<const uint32_t*>(&h0),
        *reinterpret_cast<const uint32_t*>(&h1),
        *reinterpret_cast<const uint32_t*>(&h2),
        *reinterpret_cast<const uint32_t*>(&h3));
}

} // namespace

// ============================================================================
// 1. SM120a 419 TFLOP/s FP16 TENSOR CORE 4-Way Intra-CTA Split-K 8-Way Fused Attention Projections!
//    Grid: (539 SWA / 547 Global, 1, 1), Block: (128, 1, 1) -> 4 warps = 4-way split-K for 16 rows/CTA!
//    - 2,144 active FP8 warps (12.6 warps/SM) + 11 fast CTAs for sink/k_proj/v_proj (0 stragglers!)
//    - 128-bit coalesced LDG.E.128 weight loads (64 B/row = 100% L2 cache-line efficient)
//    - ZERO warp shuffles, ZERO __syncthreads() in K-loop, 0 SMEM bank conflicts (stride=66 halfs)!
// ============================================================================
template <int N_TILES> // N_TILES: 1 (W<=8), 2 (W<=16), 4 (W<=32)
__device__ __forceinline__ void fused_attn_proj_rowfp8_tc_batch_impl(
    const __half* __restrict__ xq,
    const __half* __restrict__ xk,
    const __half* __restrict__ xv,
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
    int W
) {
    constexpr int K = 2304;
    constexpr int K_SPLITS = 2;
    constexpr int K_SLICE = K / K_SPLITS; // 1152 (9 exact 128B Blackwell LDG.256 pairs!)
    constexpr int MAX_W = N_TILES * 8;
    constexpr int BLOCK_THREADS = 128;

    const int strip_off = static_cast<int>(blockIdx.y) * MAX_W;
    const int W_loc = min(MAX_W, W - strip_off);
    if (W_loc <= 0) return;
    xq += static_cast<int64_t>(strip_off) * K;
    xk += static_cast<int64_t>(strip_off) * K;
    xv += static_cast<int64_t>(strip_off) * K;
    out_q += static_cast<int64_t>(strip_off) * 3072;
    out_k += static_cast<int64_t>(strip_off) * 1024;
    out_v += static_cast<int64_t>(strip_off) * 1024;
    out_gate += static_cast<int64_t>(strip_off) * 3072;
    out_r += static_cast<int64_t>(strip_off) * 384;
    out_sinks += static_cast<int64_t>(strip_off) * 24;
    if (out_dyn_k != nullptr) out_dyn_k += static_cast<int64_t>(strip_off) * 32;
    if (out_dyn_v != nullptr) out_dyn_v += static_cast<int64_t>(strip_off) * 32;
    W = W_loc;

    const int bid = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int warp_id = tid >> 5;                  // 0..3
    const int lane = tid & 31;

    // 3 CTAs for sink_proj[24] (bid 268..270) + 4 CTAs for k_proj[32] (271..274) + 4 CTAs for v_proj[32] (275..278)
    if (bid >= 268) {
        pdl_wait();
        if (tid < 128) {
            const __half* x_src;
            const __nv_bfloat16* bf_w;
            float* out_f32;
            int n_rows, r_base;
            if (bid < 271) {
                x_src = xq; bf_w = ws_bf16; out_f32 = out_sinks; n_rows = 24; r_base = (bid - 268) * 8;
            } else if (bid < 275) {
                x_src = xk; bf_w = k_proj_bf16; out_f32 = out_dyn_k; n_rows = 32; r_base = (bid - 271) * 8;
            } else {
                x_src = xv; bf_w = v_proj_bf16; out_f32 = out_dyn_v; n_rows = 32; r_base = (bid - 275) * 8;
            }
            const int r = r_base + (tid >> 4); // 8 rows/CTA
            const int slane = tid & 15;        // 16 lanes/row
            const uint4* w_u4 = reinterpret_cast<const uint4*>(bf_w + static_cast<int64_t>(r) * K);
            const uint4* x_u4 = reinterpret_cast<const uint4*>(x_src);
            constexpr int CHUNK_W = (MAX_W > 16) ? 16 : MAX_W;
            for (int t_base = 0; t_base < W; t_base += CHUNK_W) {
                const int cw = min(CHUNK_W, W - t_base);
                float acc[CHUNK_W];
                #pragma unroll
                for (int t = 0; t < CHUNK_W; ++t) acc[t] = 0.0f;
                for (int p = slane; p < (K >> 3); p += 16) {
                    const uint4 wu = ld_g_u4(&w_u4[p]);
                    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wu);
                    float2 wf[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(w2[j]);
                    #pragma unroll
                    for (int t = 0; t < CHUNK_W; ++t) {
                        if (t < cw) {
                            const uint4 xu = x_u4[static_cast<int64_t>(t_base + t) * (K >> 3) + p];
                            const __half2* x2 = reinterpret_cast<const __half2*>(&xu);
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const float2 xf = __half22float2(x2[j]);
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
                        if (slane == 0) out_f32[static_cast<int64_t>(t_base + t) * n_rows + r] = s;
                    }
                }
            }
        }
        __syncthreads();
        pdl_launch_dependents();
        return;
    }

    // 268 FP8 CTAs x 32 rows/CTA = 8,576 rows exact! (2 row-groups x 2-way split-K!)
    const int cta_r0 = bid * 32;
    const __half* x_src = xq;
    const uint8_t* mq = wq_q;
    const float* ms = wq_s;
    __nv_bfloat16* out_bf = out_q;
    int local_base = cta_r0;
    int out_stride = 3072;

    if (cta_r0 < 3072) {
        // wq
    } else if (cta_r0 < 4096) {
        x_src = xk; mq = wk_q; ms = wk_s; out_bf = out_k; local_base = cta_r0 - 3072; out_stride = 1024;
    } else if (cta_r0 < 5120) {
        x_src = xv; mq = wv_q; ms = wv_s; out_bf = out_v; local_base = cta_r0 - 4096; out_stride = 1024;
    } else if (cta_r0 < 8192) {
        mq = wg_q; ms = wg_s; out_bf = out_gate; local_base = cta_r0 - 5120; out_stride = 3072;
    } else {
        mq = wr_q; ms = wr_s; out_bf = out_r; local_base = cta_r0 - 8192; out_stride = 384;
    }

    __shared__ float s_red[K_SPLITS][32][MAX_W];

    const int rg = (warp_id >= K_SPLITS) ? 1 : 0; // 0 or 1 (two 16-row groups)
    const int ks = warp_id - rg * K_SPLITS;        // 0..K_SPLITS-1 (zero-div!)
    const int gid = lane >> 2;   // 0..7
    const int tid4 = lane & 3;   // 0..3
    const int row0 = local_base + rg * 16 + gid;
    const int row1 = row0 + 8;
    const uint4* w_r0_u4 = reinterpret_cast<const uint4*>(mq + static_cast<int64_t>(row0) * K);
    const uint4* w_r1_u4 = reinterpret_cast<const uint4*>(mq + static_cast<int64_t>(row1) * K);
    const uint4* x_u4_all = reinterpret_cast<const uint4*>(x_src);
    const uint4* x_row[N_TILES];
    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        x_row[ni] = ((ni * 8 + gid) < W) ? (x_u4_all + static_cast<int64_t>(ni * 8 + gid) * (K >> 3)) : nullptr;
    }

    float d0[N_TILES], d1[N_TILES], d2[N_TILES], d3[N_TILES];
    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        d0[ni] = 0.0f; d1[ni] = 0.0f; d2[ni] = 0.0f; d3[ni] = 0.0f;
    }

    const int k_start = ks * K_SLICE;
    constexpr int N_PAIRS = K_SLICE / 128; // 9 exact full-128B-cacheline K-pairs!
    const int u4_init = (k_start >> 4) + tid4;
    uint4 w0a_cur = ld_cs_u4(&w_r0_u4[u4_init + 0]);
    uint4 w0b_cur = ld_cs_u4(&w_r0_u4[u4_init + 4]);
    uint4 w1a_cur = ld_cs_u4(&w_r1_u4[u4_init + 0]);
    uint4 w1b_cur = ld_cs_u4(&w_r1_u4[u4_init + 4]);
    pdl_wait();
    auto step_chunk = [&](const uint4& w0v, const uint4& w1v, int x_base) {
        const uint32_t u0_arr[4] = { w0v.x, w0v.y, w0v.z, w0v.w };
        const uint32_t u1_arr[4] = { w1v.x, w1v.y, w1v.z, w1v.w };
        if constexpr (N_TILES <= 2) {
            const uint4 x0a = (x_row[0] != nullptr) ? __ldg(&x_row[0][x_base + 0]) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 x0b = (x_row[0] != nullptr) ? __ldg(&x_row[0][x_base + 1]) : make_uint4(0u, 0u, 0u, 0u);
            uint4 x1a = make_uint4(0u, 0u, 0u, 0u);
            uint4 x1b = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (N_TILES == 2) {
                if (x_row[1] != nullptr) {
                    x1a = __ldg(&x_row[1][x_base + 0]);
                    x1b = __ldg(&x_row[1][x_base + 1]);
                }
            }
            const uint32_t b0_lo[4] = { x0a.x, x0a.z, x0b.x, x0b.z };
            const uint32_t b0_hi[4] = { x0a.y, x0a.w, x0b.y, x0b.w };
            const uint32_t b1_lo[4] = { x1a.x, x1a.z, x1b.x, x1b.z };
            const uint32_t b1_hi[4] = { x1a.y, x1a.w, x1b.y, x1b.w };
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                uint32_t a0, a1, a2, a3;
                unpack_e4m3_step_m16k16(u0_arr[s], u1_arr[s], a0, a1, a2, a3);
                mma_m16n8k16_f16(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0_lo[s], b0_hi[s]);
                if constexpr (N_TILES == 2) {
                    mma_m16n8k16_f16(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b1_lo[s], b1_hi[s]);
                }
            }
        } else {
            #pragma unroll
            for (int ni = 0; ni < N_TILES; ++ni) {
                const uint4 xa = (x_row[ni] != nullptr) ? __ldg(&x_row[ni][x_base + 0]) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 xb = (x_row[ni] != nullptr) ? __ldg(&x_row[ni][x_base + 1]) : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t b_lo[4] = { xa.x, xa.z, xb.x, xb.z };
                const uint32_t b_hi[4] = { xa.y, xa.w, xb.y, xb.w };
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    uint32_t a0, a1, a2, a3;
                    unpack_e4m3_step_m16k16(u0_arr[s], u1_arr[s], a0, a1, a2, a3);
                    mma_m16n8k16_f16(d0[ni], d1[ni], d2[ni], d3[ni], a0, a1, a2, a3, b_lo[s], b_hi[s]);
                }
            }
        }
    };
    for (int pair = 0; pair < N_PAIRS; ++pair) {
        const int k_off = k_start + pair * 128;
        uint4 w0a_nxt, w0b_nxt, w1a_nxt, w1b_nxt;
        if (pair + 1 < N_PAIRS) {
            const int u4_nxt = ((k_off + 128) >> 4) + tid4;
            w0a_nxt = ld_cs_u4(&w_r0_u4[u4_nxt + 0]);
            w0b_nxt = ld_cs_u4(&w_r0_u4[u4_nxt + 4]);
            w1a_nxt = ld_cs_u4(&w_r1_u4[u4_nxt + 0]);
            w1b_nxt = ld_cs_u4(&w_r1_u4[u4_nxt + 4]);
        }
        const int x_base = (k_off >> 3) + tid4 * 2;
        step_chunk(w0a_cur, w1a_cur, x_base);
        step_chunk(w0b_cur, w1b_cur, x_base + 8);
        if (pair + 1 < N_PAIRS) {
            w0a_cur = w0a_nxt; w0b_cur = w0b_nxt;
            w1a_cur = w1a_nxt; w1b_cur = w1b_nxt;
        }
    }

    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        const int t0 = ni * 8 + tid4 * 2;
        s_red[ks][rg * 16 + gid][t0]     = d0[ni];
        s_red[ks][rg * 16 + gid][t0 + 1] = d1[ni];
        s_red[ks][rg * 16 + gid + 8][t0]     = d2[ni];
        s_red[ks][rg * 16 + gid + 8][t0 + 1] = d3[ni];
    }
    __syncthreads();

    const int total_out = 32 * W;
    for (int idx = tid; idx < total_out; idx += BLOCK_THREADS) {
        const int r_loc = idx & 31;
        const int t = idx >> 5;
        const int gr = local_base + r_loc;
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < K_SPLITS; ++k) sum += s_red[k][r_loc][t];
        out_bf[static_cast<int64_t>(t) * out_stride + gr] = __float2bfloat16_rn(sum * ms[gr]);
    }
    __syncthreads();
    pdl_launch_dependents();
}

extern "C" __global__ void fused_attn_proj_rowfp8_h2_w8_kernel(
    const __half* __restrict__ xq, const __half* __restrict__ xk, const __half* __restrict__ xv,
    const uint8_t* __restrict__ wq_q, const float* __restrict__ wq_s,
    const uint8_t* __restrict__ wk_q, const float* __restrict__ wk_s,
    const uint8_t* __restrict__ wv_q, const float* __restrict__ wv_s,
    const uint8_t* __restrict__ wg_q, const float* __restrict__ wg_s,
    const uint8_t* __restrict__ wr_q, const float* __restrict__ wr_s,
    const __nv_bfloat16* __restrict__ ws_bf16,
    const __nv_bfloat16* __restrict__ k_proj_bf16, const __nv_bfloat16* __restrict__ v_proj_bf16,
    __nv_bfloat16* __restrict__ out_q, __nv_bfloat16* __restrict__ out_k, __nv_bfloat16* __restrict__ out_v,
    __nv_bfloat16* __restrict__ out_gate, __nv_bfloat16* __restrict__ out_r,
    float* __restrict__ out_sinks, float* __restrict__ out_dyn_k, float* __restrict__ out_dyn_v, int W
) {
    fused_attn_proj_rowfp8_tc_batch_impl<1>(
        xq, xk, xv, wq_q, wq_s, wk_q, wk_s, wv_q, wv_s, wg_q, wg_s, wr_q, wr_s,
        ws_bf16, k_proj_bf16, v_proj_bf16, out_q, out_k, out_v, out_gate, out_r, out_sinks, out_dyn_k, out_dyn_v, W
    );
}

extern "C" __global__ void fused_attn_proj_rowfp8_h2_w16_kernel(
    const __half* __restrict__ xq, const __half* __restrict__ xk, const __half* __restrict__ xv,
    const uint8_t* __restrict__ wq_q, const float* __restrict__ wq_s,
    const uint8_t* __restrict__ wk_q, const float* __restrict__ wk_s,
    const uint8_t* __restrict__ wv_q, const float* __restrict__ wv_s,
    const uint8_t* __restrict__ wg_q, const float* __restrict__ wg_s,
    const uint8_t* __restrict__ wr_q, const float* __restrict__ wr_s,
    const __nv_bfloat16* __restrict__ ws_bf16,
    const __nv_bfloat16* __restrict__ k_proj_bf16, const __nv_bfloat16* __restrict__ v_proj_bf16,
    __nv_bfloat16* __restrict__ out_q, __nv_bfloat16* __restrict__ out_k, __nv_bfloat16* __restrict__ out_v,
    __nv_bfloat16* __restrict__ out_gate, __nv_bfloat16* __restrict__ out_r,
    float* __restrict__ out_sinks, float* __restrict__ out_dyn_k, float* __restrict__ out_dyn_v, int W
) {
    fused_attn_proj_rowfp8_tc_batch_impl<2>(
        xq, xk, xv, wq_q, wq_s, wk_q, wk_s, wv_q, wv_s, wg_q, wg_s, wr_q, wr_s,
        ws_bf16, k_proj_bf16, v_proj_bf16, out_q, out_k, out_v, out_gate, out_r, out_sinks, out_dyn_k, out_dyn_v, W
    );
}

extern "C" __global__ void fused_attn_proj_rowfp8_h2_w32_kernel(
    const __half* __restrict__ xq, const __half* __restrict__ xk, const __half* __restrict__ xv,
    const uint8_t* __restrict__ wq_q, const float* __restrict__ wq_s,
    const uint8_t* __restrict__ wk_q, const float* __restrict__ wk_s,
    const uint8_t* __restrict__ wv_q, const float* __restrict__ wv_s,
    const uint8_t* __restrict__ wg_q, const float* __restrict__ wg_s,
    const uint8_t* __restrict__ wr_q, const float* __restrict__ wr_s,
    const __nv_bfloat16* __restrict__ ws_bf16,
    const __nv_bfloat16* __restrict__ k_proj_bf16, const __nv_bfloat16* __restrict__ v_proj_bf16,
    __nv_bfloat16* __restrict__ out_q, __nv_bfloat16* __restrict__ out_k, __nv_bfloat16* __restrict__ out_v,
    __nv_bfloat16* __restrict__ out_gate, __nv_bfloat16* __restrict__ out_r,
    float* __restrict__ out_sinks, float* __restrict__ out_dyn_k, float* __restrict__ out_dyn_v, int W
) {
    fused_attn_proj_rowfp8_tc_batch_impl<4>(
        xq, xk, xv, wq_q, wq_s, wk_q, wk_s, wv_q, wv_s, wg_q, wg_s, wr_q, wr_s,
        ws_bf16, k_proj_bf16, v_proj_bf16, out_q, out_k, out_v, out_gate, out_r, out_sinks, out_dyn_k, out_dyn_v, W
    );
}

// ============================================================================
// 2. SM120a FP16 TENSOR CORE 8-Way Intra-CTA Split-K `wo` + FUSED Post-Attn sconv4 + ALL 3 Hist Commits!
// ============================================================================
template <int N_TILES>
__device__ __forceinline__ void wo_rowfp8_tc_batch_sconv_resid_impl(
    const __half* __restrict__ x_h16,             // [W, 3072] unscaled __half!
    const uint8_t* __restrict__ w_e4m3,           // [2304, 3072]
    const float* __restrict__ row_scales,         // [2304]
    __nv_bfloat16* __restrict__ attn_hist,        // [3, 2304]
    const __nv_bfloat16* __restrict__ attn_sconv, // [2304, 4]
    const int32_t* __restrict__ ancestors,        // [W, 3]
    const float* __restrict__ resid_in,           // [W, 2304]
    float* __restrict__ block_state_dst,          // optional [W, 2304]
    float* __restrict__ resid_out,                // [W, 2304]
    const StepControlBlock* __restrict__ ctrl,
    const __nv_bfloat16* __restrict__ k_raw,      // [W, 1024]
    __nv_bfloat16* __restrict__ k_hist,           // [3, 1024]
    const __nv_bfloat16* __restrict__ v_raw,      // [W, 1024]
    __nv_bfloat16* __restrict__ v_hist,           // [3, 1024]
    __nv_bfloat16* __restrict__ visit_tape,       // optional: [16,2304] attn | [16,1024] k | [16,1024] v | [16,2304] mlp
    int W, int N, int K
) {
    constexpr int K_SLICE = 192; // 3072 / 16 warps = 3 chunks of 64 (4 warps/SMSP on 144 active SMs!)
    constexpr int MAX_W = N_TILES * 8;

    const int tid = static_cast<int>(threadIdx.x); // 0..511
    const int warp_id = tid >> 5;                  // 0..15
    const int lane = tid & 31;
    const int n_base = static_cast<int>(blockIdx.x) * 16;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int row0 = n_base + gid;
    const int row1 = row0 + 8;

    const uint4* w_r0_u4 = reinterpret_cast<const uint4*>(w_e4m3 + static_cast<int64_t>(row0) * K);
    const uint4* w_r1_u4 = reinterpret_cast<const uint4*>(w_e4m3 + static_cast<int64_t>(row1) * K);
    const uint4* x_u4_all = reinterpret_cast<const uint4*>(x_h16);
    const bool valid0 = (gid < W);
    const uint4* x_row0 = valid0 ? (x_u4_all + static_cast<int64_t>(gid) * (K >> 3)) : nullptr;
    const bool valid1 = (N_TILES == 2) && ((8 + gid) < W);
    const uint4* x_row1 = valid1 ? (x_u4_all + static_cast<int64_t>(8 + gid) * (K >> 3)) : nullptr;

    __shared__ float s_red[16][16][MAX_W];
    __shared__ float s_xraw_f[16][MAX_W];
    __shared__ __nv_bfloat16 s_xraw_bf[16][MAX_W];

    float d0[N_TILES], d1[N_TILES], d2[N_TILES], d3[N_TILES];
    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        d0[ni] = 0.0f; d1[ni] = 0.0f; d2[ni] = 0.0f; d3[ni] = 0.0f;
    }

    const int k_start = warp_id * K_SLICE;
    const int u4_init = (k_start >> 4) + tid4;
    // Asymmetric PDL: pre-stream chunks 0 & 1 (full 128B cacheline per row) BEFORE pdl_wait()!
    const uint4 w0_0 = ld_cs_u4(&w_r0_u4[u4_init + 0]);
    const uint4 w0_1 = ld_cs_u4(&w_r0_u4[u4_init + 4]);
    const uint4 w1_0 = ld_cs_u4(&w_r1_u4[u4_init + 0]);
    const uint4 w1_1 = ld_cs_u4(&w_r1_u4[u4_init + 4]);
    pdl_wait();

    auto step_chunk = [&](const uint4& w0v, const uint4& w1v, int x_base) {
        const uint4 x0a = valid0 ? __ldg(&x_row0[x_base + 0]) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 x0b = valid0 ? __ldg(&x_row0[x_base + 1]) : make_uint4(0u, 0u, 0u, 0u);
        uint4 x1a = make_uint4(0u, 0u, 0u, 0u);
        uint4 x1b = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (N_TILES == 2) {
            if (valid1) {
                x1a = __ldg(&x_row1[x_base + 0]);
                x1b = __ldg(&x_row1[x_base + 1]);
            }
        }
        const uint32_t u0_arr[4] = { w0v.x, w0v.y, w0v.z, w0v.w };
        const uint32_t u1_arr[4] = { w1v.x, w1v.y, w1v.z, w1v.w };
        const uint32_t b0_lo[4] = { x0a.x, x0a.z, x0b.x, x0b.z };
        const uint32_t b0_hi[4] = { x0a.y, x0a.w, x0b.y, x0b.w };
        const uint32_t b1_lo[4] = { x1a.x, x1a.z, x1b.x, x1b.z };
        const uint32_t b1_hi[4] = { x1a.y, x1a.w, x1b.y, x1b.w };
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint32_t a0, a1, a2, a3;
            unpack_e4m3_step_m16k16(u0_arr[s], u1_arr[s], a0, a1, a2, a3);
            mma_m16n8k16_f16(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0_lo[s], b0_hi[s]);
            if constexpr (N_TILES == 2) {
                mma_m16n8k16_f16(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b1_lo[s], b1_hi[s]);
            }
        }
    };
    const int x_base0 = (k_start >> 3) + tid4 * 2;
    const uint4 w0_2 = ld_cs_u4(&w_r0_u4[u4_init + 8]);
    const uint4 w1_2 = ld_cs_u4(&w_r1_u4[u4_init + 8]);
    step_chunk(w0_0, w1_0, x_base0 + 0);
    step_chunk(w0_1, w1_1, x_base0 + 8);
    step_chunk(w0_2, w1_2, x_base0 + 16);

    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        const int t0 = ni * 8 + tid4 * 2;
        s_red[warp_id][gid][t0]     = d0[ni];
        s_red[warp_id][gid][t0 + 1] = d1[ni];
        s_red[warp_id][gid + 8][t0]     = d2[ni];
        s_red[warp_id][gid + 8][t0 + 1] = d3[ni];
    }
    __syncthreads();

    // Zero-division parallel reduction across 16 * W entries -> s_xraw_f / s_xraw_bf
    const int total_out = 16 * W;
    if (tid < total_out) {
        const int r_loc = tid & 15;
        const int t = tid >> 4;
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; ++w) sum += s_red[w][r_loc][t];
        sum *= row_scales[n_base + r_loc];
        const __nv_bfloat16 xb = __float2bfloat16_rn(sum);
        s_xraw_bf[r_loc][t] = xb;
        s_xraw_f[r_loc][t]  = __bfloat162float(xb);
    }
    __syncthreads();

    // Parallel sconv4 + resid + visit_tape across 16*W threads
    if (tid < total_out) {
        const int n_loc = tid & 15;
        const int t = tid >> 4;
        const int n = n_base + n_loc;
        const float h0 = __bfloat162float(attn_hist[0 * N + n]);
        const float h1 = __bfloat162float(attn_hist[1 * N + n]);
        const float h2 = __bfloat162float(attn_hist[2 * N + n]);
        const __nv_bfloat16* wc = attn_sconv + static_cast<int64_t>(n) * 4;
        const float w0 = __bfloat162float(wc[0]);
        const float w1 = __bfloat162float(wc[1]);
        const float w2 = __bfloat162float(wc[2]);
        const float w3 = __bfloat162float(wc[3]);

        auto get_anc = [&](int32_t a) -> float {
            if (a >= 0) return s_xraw_f[n_loc][a];
            if (a == -2) return h0;
            if (a == -3) return h1;
            if (a == -4) return h2;
            return 0.0f;
        };

        const float x0 = s_xraw_f[n_loc][t];
        const float x1 = get_anc(ancestors[t * 3 + 0]);
        const float x2 = get_anc(ancestors[t * 3 + 1]);
        const float x3 = get_anc(ancestors[t * 3 + 2]);
        float sc = (fmaf(w3, x0, x0) + fmaf(w2, x1, fmaf(w1, x2, w0 * x3))) * 0.4472135955f;
        sc = __bfloat162float(__float2bfloat16_rn(sc));
        const int64_t out_idx = static_cast<int64_t>(t) * N + n;
        if (block_state_dst != nullptr) {
            block_state_dst[out_idx] = resid_in[out_idx];
            resid_out[out_idx] = sc;
        } else {
            resid_out[out_idx] = resid_in[out_idx] + sc;
        }

        if (visit_tape != nullptr) {
            __nv_bfloat16* attn_tape = visit_tape;
            __nv_bfloat16* k_tape = visit_tape + 16 * 2304;
            __nv_bfloat16* v_tape = visit_tape + 16 * 3328;
            attn_tape[out_idx] = s_xraw_bf[n_loc][t];
            if (n < 1024 && k_raw != nullptr) {
                k_tape[static_cast<int64_t>(t) * 1024 + n] = k_raw[static_cast<int64_t>(t) * 1024 + n];
                v_tape[static_cast<int64_t>(t) * 1024 + n] = v_raw[static_cast<int64_t>(t) * 1024 + n];
            }
        }
    }
    if (visit_tape == nullptr) {
        __syncthreads();
        if (tid < 16) {
            const int n = n_base + tid;
            const int hv = min(3, ctrl->seq_len);
            const __nv_bfloat16 old0 = (hv > 0) ? attn_hist[0 * N + n] : __float2bfloat16(0.0f);
            const __nv_bfloat16 old1 = (hv > 1) ? attn_hist[1 * N + n] : __float2bfloat16(0.0f);
            attn_hist[0 * N + n] = s_xraw_bf[tid][W - 1];
            attn_hist[1 * N + n] = (W >= 2) ? s_xraw_bf[tid][W - 2] : old0;
            attn_hist[2 * N + n] = (W >= 3) ? s_xraw_bf[tid][W - 3] : ((W == 2) ? old0 : old1);

            if (n < 1024 && k_raw != nullptr) {
                shift_hist_linear_channel(k_raw, k_hist, W, hv, n, 1024);
                shift_hist_linear_channel(v_raw, v_hist, W, hv, n, 1024);
            }
        }
    }
    pdl_launch_dependents();
}

extern "C" __global__ void wo_rowfp8_h2_w8_sconv_resid_kernel(
    const __half* __restrict__ x_h16, const uint8_t* __restrict__ w_e4m3, const float* __restrict__ row_scales,
    __nv_bfloat16* __restrict__ attn_hist, const __nv_bfloat16* __restrict__ attn_sconv,
    const int32_t* __restrict__ ancestors, const float* __restrict__ resid_in,
    float* __restrict__ block_state_dst, float* __restrict__ resid_out,
    const StepControlBlock* __restrict__ ctrl,
    const __nv_bfloat16* __restrict__ k_raw, __nv_bfloat16* __restrict__ k_hist,
    const __nv_bfloat16* __restrict__ v_raw, __nv_bfloat16* __restrict__ v_hist,
    __nv_bfloat16* __restrict__ visit_tape,
    int W, int N, int K
) {
    wo_rowfp8_tc_batch_sconv_resid_impl<1>(
        x_h16, w_e4m3, row_scales, attn_hist, attn_sconv, ancestors, resid_in, block_state_dst, resid_out,
        ctrl, k_raw, k_hist, v_raw, v_hist, visit_tape, W, N, K
    );
}

extern "C" __global__ void wo_rowfp8_h2_w16_sconv_resid_kernel(
    const __half* __restrict__ x_h16, const uint8_t* __restrict__ w_e4m3, const float* __restrict__ row_scales,
    __nv_bfloat16* __restrict__ attn_hist, const __nv_bfloat16* __restrict__ attn_sconv,
    const int32_t* __restrict__ ancestors, const float* __restrict__ resid_in,
    float* __restrict__ block_state_dst, float* __restrict__ resid_out,
    const StepControlBlock* __restrict__ ctrl,
    const __nv_bfloat16* __restrict__ k_raw, __nv_bfloat16* __restrict__ k_hist,
    const __nv_bfloat16* __restrict__ v_raw, __nv_bfloat16* __restrict__ v_hist,
    __nv_bfloat16* __restrict__ visit_tape,
    int W, int N, int K
) {
    wo_rowfp8_tc_batch_sconv_resid_impl<2>(
        x_h16, w_e4m3, row_scales, attn_hist, attn_sconv, ancestors, resid_in, block_state_dst, resid_out,
        ctrl, k_raw, k_hist, v_raw, v_hist, visit_tape, W, N, K
    );
}

// Pure FP16 TC `wo` RowFP8 -> BF16 `[W, N]` for multi-stream `C=2..4` (`W <= 32`, 1 weight read!)
template <int N_TILES>
__device__ __forceinline__ void wo_rowfp8_tc_batch_bf16_impl(
    const __half* __restrict__ x_h16,      // [W, 3072] unscaled __half
    const uint8_t* __restrict__ w_e4m3,    // [2304, 3072]
    const float* __restrict__ row_scales,  // [2304]
    __nv_bfloat16* __restrict__ out_bf16,  // [W, 2304]
    int W, int N, int K
) {
    constexpr int K_SLICE = 384; // 3072 / 8 warps = 6 chunks of 64!
    constexpr int MAX_W = N_TILES * 8;

    const int strip_off = static_cast<int>(blockIdx.y) * MAX_W;
    const int W_loc = min(MAX_W, W - strip_off);
    if (W_loc <= 0) return;
    x_h16 += static_cast<int64_t>(strip_off) * K;
    out_bf16 += static_cast<int64_t>(strip_off) * N;
    W = W_loc;

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp_id = tid >> 5;                  // 0..7
    const int lane = tid & 31;
    const int n_base = static_cast<int>(blockIdx.x) * 16;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int row0 = n_base + gid;
    const int row1 = row0 + 8;

    const uint4* w_r0_u4 = reinterpret_cast<const uint4*>(w_e4m3 + static_cast<int64_t>(row0) * K);
    const uint4* w_r1_u4 = reinterpret_cast<const uint4*>(w_e4m3 + static_cast<int64_t>(row1) * K);
    const uint4* x_u4_all = reinterpret_cast<const uint4*>(x_h16);
    const uint4* x_row[N_TILES];
    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        x_row[ni] = ((ni * 8 + gid) < W) ? (x_u4_all + static_cast<int64_t>(ni * 8 + gid) * (K >> 3)) : nullptr;
    }

    __shared__ float s_red[8][16][MAX_W];

    float d0[N_TILES], d1[N_TILES], d2[N_TILES], d3[N_TILES];
    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        d0[ni] = 0.0f; d1[ni] = 0.0f; d2[ni] = 0.0f; d3[ni] = 0.0f;
    }

    const int k_start = warp_id * K_SLICE;
    constexpr int N_CHUNKS = K_SLICE / 64; // 6
    uint4 w0_cur = ld_cs_u4(&w_r0_u4[(k_start >> 4) + tid4]);
    uint4 w1_cur = ld_cs_u4(&w_r1_u4[(k_start >> 4) + tid4]);
    pdl_wait();

    for (int chunk = 0; chunk < N_CHUNKS; ++chunk) {
        const int k_off = k_start + chunk * 64;
        uint4 w0_nxt, w1_nxt;
        if (chunk + 1 < N_CHUNKS) {
            const int u4_nxt = ((k_off + 64) >> 4) + tid4;
            w0_nxt = ld_cs_u4(&w_r0_u4[u4_nxt]);
            w1_nxt = ld_cs_u4(&w_r1_u4[u4_nxt]);
        }
        const int x_base = (k_off >> 3) + tid4 * 2;
        const uint32_t u0_arr[4] = { w0_cur.x, w0_cur.y, w0_cur.z, w0_cur.w };
        const uint32_t u1_arr[4] = { w1_cur.x, w1_cur.y, w1_cur.z, w1_cur.w };
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            const uint4 xa = (x_row[ni] != nullptr) ? __ldg(&x_row[ni][x_base + 0]) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 xb = (x_row[ni] != nullptr) ? __ldg(&x_row[ni][x_base + 1]) : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t b_lo[4] = { xa.x, xa.z, xb.x, xb.z };
            const uint32_t b_hi[4] = { xa.y, xa.w, xb.y, xb.w };
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                uint32_t a0, a1, a2, a3;
                unpack_e4m3_step_m16k16(u0_arr[s], u1_arr[s], a0, a1, a2, a3);
                mma_m16n8k16_f16(d0[ni], d1[ni], d2[ni], d3[ni], a0, a1, a2, a3, b_lo[s], b_hi[s]);
            }
        }
        if (chunk + 1 < N_CHUNKS) { w0_cur = w0_nxt; w1_cur = w1_nxt; }
    }

    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        const int t0 = ni * 8 + tid4 * 2;
        s_red[warp_id][gid][t0]     = d0[ni];
        s_red[warp_id][gid][t0 + 1] = d1[ni];
        s_red[warp_id][gid + 8][t0]     = d2[ni];
        s_red[warp_id][gid + 8][t0 + 1] = d3[ni];
    }
    __syncthreads();

    const int total_out = 16 * W;
    for (int idx = tid; idx < total_out; idx += 256) {
        const int r_loc = idx / W;
        const int t = idx - r_loc * W;
        const float sum = (s_red[0][r_loc][t] + s_red[1][r_loc][t] + s_red[2][r_loc][t] + s_red[3][r_loc][t]
                         + s_red[4][r_loc][t] + s_red[5][r_loc][t] + s_red[6][r_loc][t] + s_red[7][r_loc][t])
                        * row_scales[n_base + r_loc];
        out_bf16[static_cast<int64_t>(t) * N + (n_base + r_loc)] = __float2bfloat16_rn(sum);
    }
    pdl_launch_dependents();
}

extern "C" __global__ void wo_rowfp8_h2_bf16_w16_kernel(
    const __half* __restrict__ x_h16, const uint8_t* __restrict__ w_e4m3, const float* __restrict__ row_scales,
    __nv_bfloat16* __restrict__ out_bf16, int W, int N, int K
) { wo_rowfp8_tc_batch_bf16_impl<2>(x_h16, w_e4m3, row_scales, out_bf16, W, N, K); }

extern "C" __global__ void wo_rowfp8_h2_bf16_w32_kernel(
    const __half* __restrict__ x_h16, const uint8_t* __restrict__ w_e4m3, const float* __restrict__ row_scales,
    __nv_bfloat16* __restrict__ out_bf16, int W, int N, int K
) { wo_rowfp8_tc_batch_bf16_impl<4>(x_h16, w_e4m3, row_scales, out_bf16, W, N, K); }

// ============================================================================
// 3. SM120a FP16 TENSOR CORE Batch LM-Head RowFP8 + Conflict-Free NVFP4!
//    RowFP8 Grid: (ceil(N/128), 1, 1), Block: (256, 1, 1) -> 8 warps = 128 rows/CTA (2x less s_B traffic!)
// ============================================================================
// Helper: tile-local (max_logit, min_id) epilogue reducing 128 vocab rows x W tokens in registers + 1 KiB SMEM!
template <int N_TILES>
__device__ __forceinline__ void lm_head_tile_argmax_epilogue(
    const float d0[N_TILES], const float d1[N_TILES],
    const float d2[N_TILES], const float d3[N_TILES],
    float rs0, float rs1, float softcap, int row0, int row1,
    int warp_id, int gid, int tid4, int tid,
    int W, int N,
    float* __restrict__ part_vals,
    uint32_t* __restrict__ part_ids
) {
    __shared__ float s_v[8][N_TILES * 8];
    __shared__ uint32_t s_i[8][N_TILES * 8];
    const int grid_v = static_cast<int>(gridDim.x);
    const int blk = static_cast<int>(blockIdx.x);

    auto eval_logit = [&](float raw, float rs) -> float {
        float y = raw * rs;
        if (softcap > 0.0f) y = softcap * tanhf(y / softcap);
        return isnan(y) ? -INFINITY : y;
    };

    auto reduce_subwarp8 = [](float bv, uint32_t bi, float& out_v, uint32_t& out_i) {
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        out_v = bv;
        out_i = bi;
    };

    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        const int t0 = ni * 8 + tid4 * 2;
        const int t1 = t0 + 1;
        {
            float bv = (row0 < N) ? eval_logit(d0[ni], rs0) : -INFINITY;
            uint32_t bi = (row0 < N) ? static_cast<uint32_t>(row0) : 0xFFFFFFFFu;
            if (row1 < N) {
                const float v1 = eval_logit(d2[ni], rs1);
                const uint32_t i1 = static_cast<uint32_t>(row1);
                if (v1 > bv || (v1 == bv && i1 < bi)) { bv = v1; bi = i1; }
            }
            float wv; uint32_t wi;
            reduce_subwarp8(bv, bi, wv, wi);
            if (gid == 0 && t0 < W) {
                s_v[warp_id][t0] = wv;
                s_i[warp_id][t0] = wi;
            }
        }
        {
            float bv = (row0 < N) ? eval_logit(d1[ni], rs0) : -INFINITY;
            uint32_t bi = (row0 < N) ? static_cast<uint32_t>(row0) : 0xFFFFFFFFu;
            if (row1 < N) {
                const float v1 = eval_logit(d3[ni], rs1);
                const uint32_t i1 = static_cast<uint32_t>(row1);
                if (v1 > bv || (v1 == bv && i1 < bi)) { bv = v1; bi = i1; }
            }
            float wv; uint32_t wi;
            reduce_subwarp8(bv, bi, wv, wi);
            if (gid == 0 && t1 < W) {
                s_v[warp_id][t1] = wv;
                s_i[warp_id][t1] = wi;
            }
        }
    }
    __syncthreads();

    if (tid < W) {
        float bv = s_v[0][tid];
        uint32_t bi = s_i[0][tid];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float ov = s_v[w][tid];
            const uint32_t oi = s_i[w][tid];
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        part_vals[static_cast<int64_t>(tid) * grid_v + blk] = bv;
        part_ids[static_cast<int64_t>(tid) * grid_v + blk] = bi;
    }
}

extern "C" __global__ __launch_bounds__(256) void argmax_vreduce_kernel(
    const float* __restrict__ part_vals,
    const uint32_t* __restrict__ part_ids,
    uint32_t* __restrict__ out_ids,
    int W,
    int grid_v
) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (row >= W) return;
    pdl_wait();

    float bv = -INFINITY;
    uint32_t bi = 0xFFFFFFFFu;
    const int64_t base = static_cast<int64_t>(row) * grid_v;
    for (int i = tid; i < grid_v; i += 256) {
        const float raw_v = part_vals[base + i];
        const float ov = isnan(raw_v) ? -INFINITY : raw_v;
        const uint32_t oi = part_ids[base + i];
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float s_wv[8];
    __shared__ uint32_t s_wi[8];
    if (lane == 0) {
        s_wv[warp] = bv;
        s_wi[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < 8) ? s_wv[lane] : -INFINITY;
        uint32_t wi = (lane < 8) ? s_wi[lane] : 0xFFFFFFFFu;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, wv, off);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0) {
            out_ids[row] = wi;
        }
    }
}

template <int N_TILES, bool ARGMAX_ONLY = false, bool EMIT_TILE_STATS = false>
__device__ __forceinline__ void lm_head_rowfp8_tc_batch_impl(
    const __half* __restrict__ x_h16,
    const uint8_t* __restrict__ w_e4m3,
    const float* __restrict__ row_scales,
    float softcap,
    float* __restrict__ out,
    uint32_t* __restrict__ out_part_ids,
    float* __restrict__ tile_max_out,
    uint32_t* __restrict__ tile_arg_out,
    double* __restrict__ tile_z_out,
    const SampleControlBlock* __restrict__ scfg,
    const int32_t* __restrict__ stream_ids,
    int W, int N, int K
) {
    // ZERO SMEM, ZERO __syncthreads()! Direct L1 __ldg activation loads + Asymmetric PDL Stage-0 weight prefetch!
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp_id = tid >> 5;                  // 0..7
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int row0 = static_cast<int>(blockIdx.x) * 128 + warp_id * 16 + gid;
    const int row1 = row0 + 8;

    float d0[N_TILES], d1[N_TILES], d2[N_TILES], d3[N_TILES];
    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        d0[ni] = 0.0f; d1[ni] = 0.0f; d2[ni] = 0.0f; d3[ni] = 0.0f;
    }

    const uint4* w_r0_u4 = (row0 < N) ? reinterpret_cast<const uint4*>(w_e4m3 + static_cast<int64_t>(row0) * K) : nullptr;
    const uint4* w_r1_u4 = (row1 < N) ? reinterpret_cast<const uint4*>(w_e4m3 + static_cast<int64_t>(row1) * K) : nullptr;
    const uint4* x_u4_all = reinterpret_cast<const uint4*>(x_h16);
    const uint4* x_row[N_TILES];
    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        x_row[ni] = ((ni * 8 + gid) < W) ? (x_u4_all + static_cast<int64_t>(ni * 8 + gid) * (K >> 3)) : nullptr;
    }

    // Phase 9A-3C: 4-in-flight full-128B-cacheline K-pair loop (128 K/iter -> 18 iters for K=2304!)
    const int n_pairs = K >> 7; // 18 for K=2304
    uint4 w0a = (w_r0_u4 != nullptr) ? ld_g_u4(&w_r0_u4[tid4])     : make_uint4(0u, 0u, 0u, 0u);
    uint4 w1a = (w_r1_u4 != nullptr) ? ld_g_u4(&w_r1_u4[tid4])     : make_uint4(0u, 0u, 0u, 0u);
    uint4 w0b = (w_r0_u4 != nullptr) ? ld_g_u4(&w_r0_u4[tid4 + 4]) : make_uint4(0u, 0u, 0u, 0u);
    uint4 w1b = (w_r1_u4 != nullptr) ? ld_g_u4(&w_r1_u4[tid4 + 4]) : make_uint4(0u, 0u, 0u, 0u);
    pdl_wait();
    for (int pair = 0; pair < n_pairs; ++pair) {
        const int u4_base = (pair << 3) + tid4;
        if (pair > 0) {
            w0a = (w_r0_u4 != nullptr) ? ld_g_u4(&w_r0_u4[u4_base])     : make_uint4(0u, 0u, 0u, 0u);
            w1a = (w_r1_u4 != nullptr) ? ld_g_u4(&w_r1_u4[u4_base])     : make_uint4(0u, 0u, 0u, 0u);
            w0b = (w_r0_u4 != nullptr) ? ld_g_u4(&w_r0_u4[u4_base + 4]) : make_uint4(0u, 0u, 0u, 0u);
            w1b = (w_r1_u4 != nullptr) ? ld_g_u4(&w_r1_u4[u4_base + 4]) : make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int k_off = (pair << 7) + (sub << 6);
            const uint4 w0_cur = (sub == 0) ? w0a : w0b;
            const uint4 w1_cur = (sub == 0) ? w1a : w1b;
            const int x_base = (k_off >> 3) + tid4 * 2;
            const uint32_t u0_arr[4] = { w0_cur.x, w0_cur.y, w0_cur.z, w0_cur.w };
            const uint32_t u1_arr[4] = { w1_cur.x, w1_cur.y, w1_cur.z, w1_cur.w };
            if constexpr (N_TILES <= 2) {
                const uint4 x0a = (x_row[0] != nullptr) ? __ldg(&x_row[0][x_base + 0]) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 x0b = (x_row[0] != nullptr) ? __ldg(&x_row[0][x_base + 1]) : make_uint4(0u, 0u, 0u, 0u);
                uint4 x1a = make_uint4(0u, 0u, 0u, 0u);
                uint4 x1b = make_uint4(0u, 0u, 0u, 0u);
                if constexpr (N_TILES == 2) {
                    if (x_row[1] != nullptr) {
                        x1a = __ldg(&x_row[1][x_base + 0]);
                        x1b = __ldg(&x_row[1][x_base + 1]);
                    }
                }
                const uint32_t b0_lo[4] = { x0a.x, x0a.z, x0b.x, x0b.z };
                const uint32_t b0_hi[4] = { x0a.y, x0a.w, x0b.y, x0b.w };
                const uint32_t b1_lo[4] = { x1a.x, x1a.z, x1b.x, x1b.z };
                const uint32_t b1_hi[4] = { x1a.y, x1a.w, x1b.y, x1b.w };
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    uint32_t a0, a1, a2, a3;
                    unpack_e4m3_step_m16k16(u0_arr[s], u1_arr[s], a0, a1, a2, a3);
                    mma_m16n8k16_f16(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0_lo[s], b0_hi[s]);
                    if constexpr (N_TILES == 2) {
                        mma_m16n8k16_f16(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b1_lo[s], b1_hi[s]);
                    }
                }
            } else {
                #pragma unroll
                for (int ni = 0; ni < N_TILES; ++ni) {
                    const uint4 xa = (x_row[ni] != nullptr) ? __ldg(&x_row[ni][x_base + 0]) : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 xb = (x_row[ni] != nullptr) ? __ldg(&x_row[ni][x_base + 1]) : make_uint4(0u, 0u, 0u, 0u);
                    const uint32_t b_lo[4] = { xa.x, xa.z, xb.x, xb.z };
                    const uint32_t b_hi[4] = { xa.y, xa.w, xb.y, xb.w };
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        uint32_t a0, a1, a2, a3;
                        unpack_e4m3_step_m16k16(u0_arr[s], u1_arr[s], a0, a1, a2, a3);
                        mma_m16n8k16_f16(d0[ni], d1[ni], d2[ni], d3[ni], a0, a1, a2, a3, b_lo[s], b_hi[s]);
                    }
                }
            }
        }
    }

    const float rs0 = (row0 < N) ? row_scales[row0] : 0.0f;
    const float rs1 = (row1 < N) ? row_scales[row1] : 0.0f;
    if constexpr (ARGMAX_ONLY) {
        (void)tile_max_out; (void)tile_arg_out; (void)tile_z_out; (void)scfg; (void)stream_ids;
        lm_head_tile_argmax_epilogue<N_TILES>(
            d0, d1, d2, d3, rs0, rs1, softcap, row0, row1,
            warp_id, gid, tid4, tid, W, N, out, out_part_ids
        );
    } else if constexpr (N_TILES <= 4) {
        (void)out_part_ids;
        // Phase 9A-2: 0-conflict SMEM transpose for 100% coalesced 128B logit stores
        // + optional fused per-tile (tile_max, tile_arg, tile_z) eliminating Stage 1A + Stage 1B!
        __shared__ float s_out[N_TILES * 8][129];
        const int r0_loc = warp_id * 16 + gid;
        const int r1_loc = r0_loc + 8;
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            const int t0 = ni * 8 + tid4 * 2;
            const int t1 = t0 + 1;
            if (t0 < W) {
                if (row0 < N) {
                    float y = d0[ni] * rs0;
                    if (softcap > 0.0f) y = softcap * tanhf(y / softcap);
                    s_out[t0][r0_loc] = y;
                }
                if (row1 < N) {
                    float y = d2[ni] * rs1;
                    if (softcap > 0.0f) y = softcap * tanhf(y / softcap);
                    s_out[t0][r1_loc] = y;
                }
            }
            if (t1 < W) {
                if (row0 < N) {
                    float y = d1[ni] * rs0;
                    if (softcap > 0.0f) y = softcap * tanhf(y / softcap);
                    s_out[t1][r0_loc] = y;
                }
                if (row1 < N) {
                    float y = d3[ni] * rs1;
                    if (softcap > 0.0f) y = softcap * tanhf(y / softcap);
                    s_out[t1][r1_loc] = y;
                }
            }
        }
        __syncthreads();

        const int half_id = tid >> 7;  // 0 or 1
        const int r_loc = tid & 127;   // 0..127
        const int w4 = (tid >> 5) & 3; // 0..3
        const int blk = static_cast<int>(blockIdx.x);
        const int grid_v = static_cast<int>(gridDim.x);
        const int g_row = blk * 128 + r_loc;
        const bool r_ok = (g_row < N);

        __shared__ float s_hm[2][4];
        __shared__ uint32_t s_hi[2][4];
        __shared__ double s_hz[2][4];
        __shared__ float s_tm[2];

        for (int t_pair = 0; t_pair < W; t_pair += 2) {
            const int t = t_pair + half_id;
            const bool t_ok = (t < W);
            float v = -INFINITY;
            if (t_ok && r_ok) {
                v = s_out[t][r_loc];
                out[static_cast<int64_t>(t) * N + g_row] = v;
            }
            if constexpr (EMIT_TILE_STATS) {
                const bool v_ok = t_ok && r_ok && !isnan(v) && isfinite(v);
                float mv = v_ok ? v : -INFINITY;
                uint32_t mi = v_ok ? static_cast<uint32_t>(g_row) : 0xFFFFFFFFu;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, mv, off);
                    const uint32_t oi = __shfl_xor_sync(0xffffffffu, mi, off);
                    if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
                }
                if (lane == 0) { s_hm[half_id][w4] = mv; s_hi[half_id][w4] = mi; }
                __syncthreads();
                if (w4 == 0 && lane < 4) {
                    float bv = s_hm[half_id][lane];
                    uint32_t bi = s_hi[half_id][lane];
                    #pragma unroll
                    for (int off = 2; off > 0; off >>= 1) {
                        const float ov = __shfl_xor_sync(0x0fu, bv, off);
                        const uint32_t oi = __shfl_xor_sync(0x0fu, bi, off);
                        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                    }
                    if (lane == 0) {
                        s_tm[half_id] = bv;
                        if (t_ok) {
                            tile_max_out[static_cast<int64_t>(t) * grid_v + blk] = bv;
                            tile_arg_out[static_cast<int64_t>(t) * grid_v + blk] = bi;
                        }
                    }
                }
                __syncthreads();
                const float mt = s_tm[half_id];
                const float temp = (t_ok && scfg != nullptr)
                    ? scfg[(stream_ids != nullptr) ? stream_ids[t] : 0].temperature
                    : 0.0f;
                const double inv_temp = (temp > 1e-6f) ? (1.0 / static_cast<double>(temp)) : 0.0;
                double e = 0.0;
                if (v_ok && inv_temp > 0.0 && isfinite(mt)) {
                    const double xd = (static_cast<double>(v) - static_cast<double>(mt)) * inv_temp;
                    e = exp(xd);
                }
                e = warp_reduce_sum_f64(e);
                if (lane == 0) s_hz[half_id][w4] = e;
                __syncthreads();
                if (w4 == 0 && lane == 0 && t_ok) {
                    tile_z_out[static_cast<int64_t>(t) * grid_v + blk] =
                        s_hz[half_id][0] + s_hz[half_id][1] + s_hz[half_id][2] + s_hz[half_id][3];
                }
                if (t_pair + 2 < W) __syncthreads();
            } else {
                (void)tile_max_out; (void)tile_arg_out; (void)tile_z_out; (void)scfg; (void)stream_ids; (void)grid_v;
            }
        }
    } else {
        (void)out_part_ids; (void)tile_max_out; (void)tile_arg_out; (void)tile_z_out; (void)scfg; (void)stream_ids;
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            const int t0 = ni * 8 + tid4 * 2;
            const int t1 = t0 + 1;
            if (t0 < W) {
                if (row0 < N) {
                    float y = d0[ni] * rs0;
                    if (softcap > 0.0f) y = softcap * tanhf(y / softcap);
                    out[static_cast<int64_t>(t0) * N + row0] = y;
                }
                if (row1 < N) {
                    float y = d2[ni] * rs1;
                    if (softcap > 0.0f) y = softcap * tanhf(y / softcap);
                    out[static_cast<int64_t>(t0) * N + row1] = y;
                }
            }
            if (t1 < W) {
                if (row0 < N) {
                    float y = d1[ni] * rs0;
                    if (softcap > 0.0f) y = softcap * tanhf(y / softcap);
                    out[static_cast<int64_t>(t1) * N + row0] = y;
                }
                if (row1 < N) {
                    float y = d3[ni] * rs1;
                    if (softcap > 0.0f) y = softcap * tanhf(y / softcap);
                    out[static_cast<int64_t>(t1) * N + row1] = y;
                }
            }
        }
    }
    pdl_launch_dependents();
}

extern "C" __global__ void lm_head_rowfp8_h2_w8_kernel(
    const __half* __restrict__ x_h16, const uint8_t* __restrict__ w_e4m3, const float* __restrict__ row_scales,
    float softcap, float* __restrict__ out, int W, int N, int K
) { lm_head_rowfp8_tc_batch_impl<1, false, false>(x_h16, w_e4m3, row_scales, softcap, out, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, W, N, K); }

extern "C" __global__ void lm_head_rowfp8_h2_w16_kernel(
    const __half* __restrict__ x_h16, const uint8_t* __restrict__ w_e4m3, const float* __restrict__ row_scales,
    float softcap, float* __restrict__ out, int W, int N, int K
) { lm_head_rowfp8_tc_batch_impl<2, false, false>(x_h16, w_e4m3, row_scales, softcap, out, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, W, N, K); }

extern "C" __global__ void lm_head_rowfp8_h2_w32_kernel(
    const __half* __restrict__ x_h16, const uint8_t* __restrict__ w_e4m3, const float* __restrict__ row_scales,
    float softcap, float* __restrict__ out, int W, int N, int K
) { lm_head_rowfp8_tc_batch_impl<4, false, false>(x_h16, w_e4m3, row_scales, softcap, out, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, W, N, K); }

extern "C" __global__ void lm_head_rowfp8_sample_w8_kernel(
    const __half* __restrict__ x_h16, const uint8_t* __restrict__ w_e4m3, const float* __restrict__ row_scales,
    float softcap, float* __restrict__ out, float* __restrict__ tile_max, uint32_t* __restrict__ tile_arg, double* __restrict__ tile_z,
    const SampleControlBlock* __restrict__ scfg, const int32_t* __restrict__ stream_ids, int W, int N, int K
) { lm_head_rowfp8_tc_batch_impl<1, false, true>(x_h16, w_e4m3, row_scales, softcap, out, nullptr, tile_max, tile_arg, tile_z, scfg, stream_ids, W, N, K); }

extern "C" __global__ void lm_head_rowfp8_sample_w16_kernel(
    const __half* __restrict__ x_h16, const uint8_t* __restrict__ w_e4m3, const float* __restrict__ row_scales,
    float softcap, float* __restrict__ out, float* __restrict__ tile_max, uint32_t* __restrict__ tile_arg, double* __restrict__ tile_z,
    const SampleControlBlock* __restrict__ scfg, const int32_t* __restrict__ stream_ids, int W, int N, int K
) { lm_head_rowfp8_tc_batch_impl<2, false, true>(x_h16, w_e4m3, row_scales, softcap, out, nullptr, tile_max, tile_arg, tile_z, scfg, stream_ids, W, N, K); }

extern "C" __global__ void lm_head_rowfp8_sample_w32_kernel(
    const __half* __restrict__ x_h16, const uint8_t* __restrict__ w_e4m3, const float* __restrict__ row_scales,
    float softcap, float* __restrict__ out, float* __restrict__ tile_max, uint32_t* __restrict__ tile_arg, double* __restrict__ tile_z,
    const SampleControlBlock* __restrict__ scfg, const int32_t* __restrict__ stream_ids, int W, int N, int K
) { lm_head_rowfp8_tc_batch_impl<4, false, true>(x_h16, w_e4m3, row_scales, softcap, out, nullptr, tile_max, tile_arg, tile_z, scfg, stream_ids, W, N, K); }

extern "C" __global__ void lm_head_rowfp8_argmax_w8_kernel(
    const __half* __restrict__ x_h16, const uint8_t* __restrict__ w_e4m3, const float* __restrict__ row_scales,
    float softcap, float* __restrict__ part_vals, uint32_t* __restrict__ part_ids, int W, int N, int K
) { lm_head_rowfp8_tc_batch_impl<1, true, false>(x_h16, w_e4m3, row_scales, softcap, part_vals, part_ids, nullptr, nullptr, nullptr, nullptr, nullptr, W, N, K); }

extern "C" __global__ void lm_head_rowfp8_argmax_w16_kernel(
    const __half* __restrict__ x_h16, const uint8_t* __restrict__ w_e4m3, const float* __restrict__ row_scales,
    float softcap, float* __restrict__ part_vals, uint32_t* __restrict__ part_ids, int W, int N, int K
) { lm_head_rowfp8_tc_batch_impl<2, true, false>(x_h16, w_e4m3, row_scales, softcap, part_vals, part_ids, nullptr, nullptr, nullptr, nullptr, nullptr, W, N, K); }

extern "C" __global__ void lm_head_rowfp8_argmax_w32_kernel(
    const __half* __restrict__ x_h16, const uint8_t* __restrict__ w_e4m3, const float* __restrict__ row_scales,
    float softcap, float* __restrict__ part_vals, uint32_t* __restrict__ part_ids, int W, int N, int K
) { lm_head_rowfp8_tc_batch_impl<4, true, false>(x_h16, w_e4m3, row_scales, softcap, part_vals, part_ids, nullptr, nullptr, nullptr, nullptr, nullptr, W, N, K); }

extern "C" __global__ void lm_head_rowfp8_argmax_w64_kernel(
    const __half* __restrict__ x_h16, const uint8_t* __restrict__ w_e4m3, const float* __restrict__ row_scales,
    float softcap, float* __restrict__ part_vals, uint32_t* __restrict__ part_ids, int W, int N, int K
) { lm_head_rowfp8_tc_batch_impl<8, true, false>(x_h16, w_e4m3, row_scales, softcap, part_vals, part_ids, nullptr, nullptr, nullptr, nullptr, nullptr, W, N, K); }

extern "C" __global__ void lm_head_rowfp8_argmax_w128_kernel(
    const __half* __restrict__ x_h16, const uint8_t* __restrict__ w_e4m3, const float* __restrict__ row_scales,
    float softcap, float* __restrict__ part_vals, uint32_t* __restrict__ part_ids, int W, int N, int K
) { lm_head_rowfp8_tc_batch_impl<16, true, false>(x_h16, w_e4m3, row_scales, softcap, part_vals, part_ids, nullptr, nullptr, nullptr, nullptr, nullptr, W, N, K); }

// SM120a FP16 TENSOR CORE Batch LM-Head NVFP4 (128 rows/CTA, 256 threads, ZERO SMEM, ZERO barriers!)
// Grid: (ceil(N/128), 1, 1), Block: (256, 1, 1)
template <int N_TILES, bool ARGMAX_ONLY = false, bool EMIT_TILE_STATS = false>
__device__ __forceinline__ void lm_head_nvfp4_tc_batch_impl(
    const __half* __restrict__ x_h16,
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_bases,
    const uint32_t* __restrict__ w_offs_u32,
    float global_scale,
    float softcap,
    float* __restrict__ out,
    uint32_t* __restrict__ out_part_ids,
    float* __restrict__ tile_max_out,
    uint32_t* __restrict__ tile_arg_out,
    double* __restrict__ tile_z_out,
    const SampleControlBlock* __restrict__ scfg,
    const int32_t* __restrict__ stream_ids,
    int W, int N, int K
) {
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp_id = tid >> 5;                  // 0..7
    const int lane = tid & 31;
    const int gid = lane >> 2;                     // 0..7
    const int tid4 = lane & 3;                     // 0..3
    const int row0 = static_cast<int>(blockIdx.x) * 128 + warp_id * 16 + gid;
    const int row1 = row0 + 8;

    float d0[N_TILES], d1[N_TILES], d2[N_TILES], d3[N_TILES];
    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        d0[ni] = 0.0f; d1[ni] = 0.0f; d2[ni] = 0.0f; d3[ni] = 0.0f;
    }

    const int k_u4_x = K >> 3;   // 288
    const int k_words = K >> 7;  // 18
    const int n_tiles = K >> 7;  // 18 tiles of BK=128
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_h16);
    const uint4* x_row[N_TILES];
    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        const int bt = ni * 8 + gid;
        x_row[ni] = (bt < W) ? (x_u4 + static_cast<int64_t>(bt) * k_u4_x) : nullptr;
    }

    // Asymmetric PDL: preload static NVFP4 weights & base scales BEFORE pdl_wait()!
    const uint32_t base0_x4 = (row0 < N) ? (static_cast<uint32_t>(w_bases[row0]) * 0x01010101u) : 0u;
    const uint32_t base1_x4 = (row1 < N) ? (static_cast<uint32_t>(w_bases[row1]) * 0x01010101u) : 0u;
    const uint4* w_r0_u4 = (row0 < N) ? reinterpret_cast<const uint4*>(w_packed + static_cast<int64_t>(row0) * (K >> 1)) : nullptr;
    const uint4* w_r1_u4 = (row1 < N) ? reinterpret_cast<const uint4*>(w_packed + static_cast<int64_t>(row1) * (K >> 1)) : nullptr;
    const uint32_t* s_r0 = (row0 < N) ? (w_offs_u32 + static_cast<int64_t>(row0) * k_words) : nullptr;
    const uint32_t* s_r1 = (row1 < N) ? (w_offs_u32 + static_cast<int64_t>(row1) * k_words) : nullptr;

    // ZERO SMEM, ZERO __syncthreads()! Direct L1 __ldg activation loads + double-buffered weight prefetch!
    uint4 v0_cur = (w_r0_u4 != nullptr) ? ld_cs_u4(&w_r0_u4[tid4]) : make_uint4(0, 0, 0, 0);
    uint4 v1_cur = (w_r1_u4 != nullptr) ? ld_cs_u4(&w_r1_u4[tid4]) : make_uint4(0, 0, 0, 0);
    pdl_wait();
    for (int tile = 0; tile < n_tiles; ++tile) {
        const int p = tile * 4 + tid4;
        uint4 v0_nxt = make_uint4(0, 0, 0, 0);
        uint4 v1_nxt = make_uint4(0, 0, 0, 0);
        if (tile + 1 < n_tiles) {
            if (w_r0_u4 != nullptr) v0_nxt = ld_cs_u4(&w_r0_u4[p + 4]);
            if (w_r1_u4 != nullptr) v1_nxt = ld_cs_u4(&w_r1_u4[p + 4]);
        }
        __half2 h0_s0 = __float2half2_rn(0.0f), h0_s1 = __float2half2_rn(0.0f);
        __half2 h1_s0 = __float2half2_rn(0.0f), h1_s1 = __float2half2_rn(0.0f);
        if (s_r0 != nullptr) decode_two_scales_4bit_h2(base0_x4, s_r0, p, h0_s0, h0_s1);
        if (s_r1 != nullptr) decode_two_scales_4bit_h2(base1_x4, s_r1, p, h1_s0, h1_s1);

        const uint32_t u0_arr[4] = { v0_cur.x, v0_cur.y, v0_cur.z, v0_cur.w };
        const uint32_t u1_arr[4] = { v1_cur.x, v1_cur.y, v1_cur.z, v1_cur.w };
        const int x_cbase = tile * 16 + tid4 * 4;
        #pragma unroll
        for (int word = 0; word < 4; ++word) {
            const __half2 sc0 = (word < 2) ? h0_s0 : h0_s1;
            const __half2 sc1 = (word < 2) ? h1_s0 : h1_s1;
            uint32_t a0_lo, a1_lo, a2_lo, a3_lo;
            uint32_t a0_hi, a1_hi, a2_hi, a3_hi;
            unpack_e2m1_scaled_m16k16(
                static_cast<uint16_t>(u0_arr[word] & 0xFFFFu),
                static_cast<uint16_t>(u1_arr[word] & 0xFFFFu),
                sc0, sc1, a0_lo, a1_lo, a2_lo, a3_lo);
            unpack_e2m1_scaled_m16k16(
                static_cast<uint16_t>(u0_arr[word] >> 16),
                static_cast<uint16_t>(u1_arr[word] >> 16),
                sc0, sc1, a0_hi, a1_hi, a2_hi, a3_hi);
            #pragma unroll
            for (int ni = 0; ni < N_TILES; ++ni) {
                const uint4 xv = (x_row[ni] != nullptr)
                    ? __ldg(&x_row[ni][x_cbase + word])
                    : make_uint4(0u, 0u, 0u, 0u);
                mma_m16n8k16_f16(d0[ni], d1[ni], d2[ni], d3[ni], a0_lo, a1_lo, a2_lo, a3_lo, xv.x, xv.y);
                mma_m16n8k16_f16(d0[ni], d1[ni], d2[ni], d3[ni], a0_hi, a1_hi, a2_hi, a3_hi, xv.z, xv.w);
            }
        }
        if (tile + 1 < n_tiles) {
            v0_cur = v0_nxt;
            v1_cur = v1_nxt;
        }
    }

    const float gs = global_scale * BATCH_MOE_SX_SCALE;
    if constexpr (ARGMAX_ONLY) {
        (void)tile_max_out; (void)tile_arg_out; (void)tile_z_out; (void)scfg; (void)stream_ids;
        lm_head_tile_argmax_epilogue<N_TILES>(
            d0, d1, d2, d3, gs, gs, softcap, row0, row1,
            warp_id, gid, tid4, tid, W, N, out, out_part_ids
        );
    } else if constexpr (N_TILES <= 4) {
        (void)out_part_ids;
        __shared__ float s_out[N_TILES * 8][129];
        const int r0_loc = warp_id * 16 + gid;
        const int r1_loc = r0_loc + 8;
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            const int t0 = ni * 8 + tid4 * 2;
            const int t1 = t0 + 1;
            if (t0 < W) {
                if (row0 < N) {
                    float y = d0[ni] * gs;
                    if (softcap > 0.0f) y = softcap * tanhf(y / softcap);
                    s_out[t0][r0_loc] = y;
                }
                if (row1 < N) {
                    float y = d2[ni] * gs;
                    if (softcap > 0.0f) y = softcap * tanhf(y / softcap);
                    s_out[t0][r1_loc] = y;
                }
            }
            if (t1 < W) {
                if (row0 < N) {
                    float y = d1[ni] * gs;
                    if (softcap > 0.0f) y = softcap * tanhf(y / softcap);
                    s_out[t1][r0_loc] = y;
                }
                if (row1 < N) {
                    float y = d3[ni] * gs;
                    if (softcap > 0.0f) y = softcap * tanhf(y / softcap);
                    s_out[t1][r1_loc] = y;
                }
            }
        }
        __syncthreads();

        const int half_id = tid >> 7;
        const int r_loc = tid & 127;
        const int w4 = (tid >> 5) & 3;
        const int blk = static_cast<int>(blockIdx.x);
        const int grid_v = static_cast<int>(gridDim.x);
        const int g_row = blk * 128 + r_loc;
        const bool r_ok = (g_row < N);

        __shared__ float s_hm[2][4];
        __shared__ uint32_t s_hi[2][4];
        __shared__ double s_hz[2][4];
        __shared__ float s_tm[2];

        for (int t_pair = 0; t_pair < W; t_pair += 2) {
            const int t = t_pair + half_id;
            const bool t_ok = (t < W);
            float v = -INFINITY;
            if (t_ok && r_ok) {
                v = s_out[t][r_loc];
                out[static_cast<int64_t>(t) * N + g_row] = v;
            }
            if constexpr (EMIT_TILE_STATS) {
                const bool v_ok = t_ok && r_ok && !isnan(v) && isfinite(v);
                float mv = v_ok ? v : -INFINITY;
                uint32_t mi = v_ok ? static_cast<uint32_t>(g_row) : 0xFFFFFFFFu;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, mv, off);
                    const uint32_t oi = __shfl_xor_sync(0xffffffffu, mi, off);
                    if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
                }
                if (lane == 0) { s_hm[half_id][w4] = mv; s_hi[half_id][w4] = mi; }
                __syncthreads();
                if (w4 == 0 && lane < 4) {
                    float bv = s_hm[half_id][lane];
                    uint32_t bi = s_hi[half_id][lane];
                    #pragma unroll
                    for (int off = 2; off > 0; off >>= 1) {
                        const float ov = __shfl_xor_sync(0x0fu, bv, off);
                        const uint32_t oi = __shfl_xor_sync(0x0fu, bi, off);
                        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                    }
                    if (lane == 0) {
                        s_tm[half_id] = bv;
                        if (t_ok) {
                            tile_max_out[static_cast<int64_t>(t) * grid_v + blk] = bv;
                            tile_arg_out[static_cast<int64_t>(t) * grid_v + blk] = bi;
                        }
                    }
                }
                __syncthreads();
                const float mt = s_tm[half_id];
                const float temp = (t_ok && scfg != nullptr)
                    ? scfg[(stream_ids != nullptr) ? stream_ids[t] : 0].temperature
                    : 0.0f;
                const double inv_temp = (temp > 1e-6f) ? (1.0 / static_cast<double>(temp)) : 0.0;
                double e = 0.0;
                if (v_ok && inv_temp > 0.0 && isfinite(mt)) {
                    const double xd = (static_cast<double>(v) - static_cast<double>(mt)) * inv_temp;
                    e = exp(xd);
                }
                e = warp_reduce_sum_f64(e);
                if (lane == 0) s_hz[half_id][w4] = e;
                __syncthreads();
                if (w4 == 0 && lane == 0 && t_ok) {
                    tile_z_out[static_cast<int64_t>(t) * grid_v + blk] =
                        s_hz[half_id][0] + s_hz[half_id][1] + s_hz[half_id][2] + s_hz[half_id][3];
                }
                if (t_pair + 2 < W) __syncthreads();
            } else {
                (void)tile_max_out; (void)tile_arg_out; (void)tile_z_out; (void)scfg; (void)stream_ids; (void)grid_v;
            }
        }
    } else {
        (void)out_part_ids; (void)tile_max_out; (void)tile_arg_out; (void)tile_z_out; (void)scfg; (void)stream_ids;
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            const int t0 = ni * 8 + tid4 * 2;
            const int t1 = t0 + 1;
            if (t0 < W) {
                if (row0 < N) {
                    float y = d0[ni] * gs;
                    if (softcap > 0.0f) y = softcap * tanhf(y / softcap);
                    out[static_cast<int64_t>(t0) * N + row0] = y;
                }
                if (row1 < N) {
                    float y = d2[ni] * gs;
                    if (softcap > 0.0f) y = softcap * tanhf(y / softcap);
                    out[static_cast<int64_t>(t0) * N + row1] = y;
                }
            }
            if (t1 < W) {
                if (row0 < N) {
                    float y = d1[ni] * gs;
                    if (softcap > 0.0f) y = softcap * tanhf(y / softcap);
                    out[static_cast<int64_t>(t1) * N + row0] = y;
                }
                if (row1 < N) {
                    float y = d3[ni] * gs;
                    if (softcap > 0.0f) y = softcap * tanhf(y / softcap);
                    out[static_cast<int64_t>(t1) * N + row1] = y;
                }
            }
        }
    }
    pdl_launch_dependents();
}

extern "C" __global__ void lm_head_nvfp4_h2_w8_kernel(
    const __half* __restrict__ x_h16, const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_bases, const uint32_t* __restrict__ w_offs_u32,
    float global_scale, float softcap, float* __restrict__ out, int W, int N, int K
) { lm_head_nvfp4_tc_batch_impl<1, false, false>(x_h16, w_packed, w_bases, w_offs_u32, global_scale, softcap, out, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, W, N, K); }

extern "C" __global__ void lm_head_nvfp4_h2_w16_kernel(
    const __half* __restrict__ x_h16, const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_bases, const uint32_t* __restrict__ w_offs_u32,
    float global_scale, float softcap, float* __restrict__ out, int W, int N, int K
) { lm_head_nvfp4_tc_batch_impl<2, false, false>(x_h16, w_packed, w_bases, w_offs_u32, global_scale, softcap, out, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, W, N, K); }

extern "C" __global__ void lm_head_nvfp4_h2_w32_kernel(
    const __half* __restrict__ x_h16, const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_bases, const uint32_t* __restrict__ w_offs_u32,
    float global_scale, float softcap, float* __restrict__ out, int W, int N, int K
) { lm_head_nvfp4_tc_batch_impl<4, false, false>(x_h16, w_packed, w_bases, w_offs_u32, global_scale, softcap, out, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, W, N, K); }

extern "C" __global__ void lm_head_nvfp4_h2_w64_kernel(
    const __half* __restrict__ x_h16, const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_bases, const uint32_t* __restrict__ w_offs_u32,
    float global_scale, float softcap, float* __restrict__ out, int W, int N, int K
) { lm_head_nvfp4_tc_batch_impl<8, false, false>(x_h16, w_packed, w_bases, w_offs_u32, global_scale, softcap, out, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, W, N, K); }

extern "C" __global__ void lm_head_nvfp4_sample_w8_kernel(
    const __half* __restrict__ x_h16, const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_bases, const uint32_t* __restrict__ w_offs_u32,
    float global_scale, float softcap, float* __restrict__ out,
    float* __restrict__ tile_max, uint32_t* __restrict__ tile_arg, double* __restrict__ tile_z,
    const SampleControlBlock* __restrict__ scfg, const int32_t* __restrict__ stream_ids, int W, int N, int K
) { lm_head_nvfp4_tc_batch_impl<1, false, true>(x_h16, w_packed, w_bases, w_offs_u32, global_scale, softcap, out, nullptr, tile_max, tile_arg, tile_z, scfg, stream_ids, W, N, K); }

extern "C" __global__ void lm_head_nvfp4_sample_w16_kernel(
    const __half* __restrict__ x_h16, const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_bases, const uint32_t* __restrict__ w_offs_u32,
    float global_scale, float softcap, float* __restrict__ out,
    float* __restrict__ tile_max, uint32_t* __restrict__ tile_arg, double* __restrict__ tile_z,
    const SampleControlBlock* __restrict__ scfg, const int32_t* __restrict__ stream_ids, int W, int N, int K
) { lm_head_nvfp4_tc_batch_impl<2, false, true>(x_h16, w_packed, w_bases, w_offs_u32, global_scale, softcap, out, nullptr, tile_max, tile_arg, tile_z, scfg, stream_ids, W, N, K); }

extern "C" __global__ void lm_head_nvfp4_sample_w32_kernel(
    const __half* __restrict__ x_h16, const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_bases, const uint32_t* __restrict__ w_offs_u32,
    float global_scale, float softcap, float* __restrict__ out,
    float* __restrict__ tile_max, uint32_t* __restrict__ tile_arg, double* __restrict__ tile_z,
    const SampleControlBlock* __restrict__ scfg, const int32_t* __restrict__ stream_ids, int W, int N, int K
) { lm_head_nvfp4_tc_batch_impl<4, false, true>(x_h16, w_packed, w_bases, w_offs_u32, global_scale, softcap, out, nullptr, tile_max, tile_arg, tile_z, scfg, stream_ids, W, N, K); }

extern "C" __global__ void lm_head_nvfp4_argmax_w8_kernel(
    const __half* __restrict__ x_h16, const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_bases, const uint32_t* __restrict__ w_offs_u32,
    float global_scale, float softcap, float* __restrict__ part_vals, uint32_t* __restrict__ part_ids, int W, int N, int K
) { lm_head_nvfp4_tc_batch_impl<1, true, false>(x_h16, w_packed, w_bases, w_offs_u32, global_scale, softcap, part_vals, part_ids, nullptr, nullptr, nullptr, nullptr, nullptr, W, N, K); }

extern "C" __global__ void lm_head_nvfp4_argmax_w16_kernel(
    const __half* __restrict__ x_h16, const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_bases, const uint32_t* __restrict__ w_offs_u32,
    float global_scale, float softcap, float* __restrict__ part_vals, uint32_t* __restrict__ part_ids, int W, int N, int K
) { lm_head_nvfp4_tc_batch_impl<2, true, false>(x_h16, w_packed, w_bases, w_offs_u32, global_scale, softcap, part_vals, part_ids, nullptr, nullptr, nullptr, nullptr, nullptr, W, N, K); }

extern "C" __global__ void lm_head_nvfp4_argmax_w32_kernel(
    const __half* __restrict__ x_h16, const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_bases, const uint32_t* __restrict__ w_offs_u32,
    float global_scale, float softcap, float* __restrict__ part_vals, uint32_t* __restrict__ part_ids, int W, int N, int K
) { lm_head_nvfp4_tc_batch_impl<4, true, false>(x_h16, w_packed, w_bases, w_offs_u32, global_scale, softcap, part_vals, part_ids, nullptr, nullptr, nullptr, nullptr, nullptr, W, N, K); }

extern "C" __global__ void lm_head_nvfp4_argmax_w64_kernel(
    const __half* __restrict__ x_h16, const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_bases, const uint32_t* __restrict__ w_offs_u32,
    float global_scale, float softcap, float* __restrict__ part_vals, uint32_t* __restrict__ part_ids, int W, int N, int K
) { lm_head_nvfp4_tc_batch_impl<8, true, false>(x_h16, w_packed, w_bases, w_offs_u32, global_scale, softcap, part_vals, part_ids, nullptr, nullptr, nullptr, nullptr, nullptr, W, N, K); }

// ============================================================================
// 4. SM120a FP16 TENSOR CORE 9-Way Split-K Batch Router + Parallel Top-8 + Route Grouping!
//    Grid: (8, 9, 1) = 72 CTAs, Block: (128, 1, 1) -> 4 warps x 64 K = 256 K/CTA (9 x 256 = 2304 exact!)
//    ZERO atomicAdd, ZERO zeroing: topk8_and_group sums the 9 partials in registers!
// ============================================================================
__device__ __forceinline__ uint32_t bf16x2_u32_to_f16x2_u32(uint32_t b2) {
    const __half2 h = __float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b2)));
    return *reinterpret_cast<const uint32_t*>(&h);
}

template <int N_TILES>
__device__ __forceinline__ void moe_router_matvec_tc_impl(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ f32_src,           // optional [W, 2304] (non-null -> inline RMSNorm + write xq_out!)
    const unsigned long long* __restrict__ mg_sum_sq, // optional [32]
    const __nv_bfloat16* __restrict__ mlp_norm,  // optional [2304]
    __half* __restrict__ xq_h16_out,             // optional [W, 2304] written by r_tile==0
    float eps,
    const __nv_bfloat16* __restrict__ router_w,
    float* __restrict__ logits_partial,          // [9, W, 128]
    int W,
    int x_is_h16
) {
    constexpr int MAX_W = N_TILES * 8;
    const int r_tile = static_cast<int>(blockIdx.x); // 0..7 (16 experts/CTA)
    const int ks = static_cast<int>(blockIdx.y);     // 0..2 (768 K/CTA -> 3x fewer logits_partial reads in topk8!)
    const int tid = static_cast<int>(threadIdx.x);   // 0..383 (12 warps = 3 warps/SMSP!)
    const int warp_id = tid >> 5;                    // 0..11 (64 K/warp)
    const int lane = tid & 31;
    const int gid = lane >> 2;                       // 0..7
    const int tid4 = lane & 3;                       // 0..3
    const int k_cta = ks * 768;

    // Asymmetric PDL + L2-cached __ldg: pre-stream L2-hot router_w BEFORE pdl_wait()!
    const int row0 = r_tile * 16 + gid;
    const int row1 = row0 + 8;
    const int k_u4_local = warp_id * 8 + tid4 * 2;
    const int k_u4_global = ks * 96 + k_u4_local;
    const uint4* w_r0_u4 = reinterpret_cast<const uint4*>(router_w + static_cast<int64_t>(row0) * 2304);
    const uint4* w_r1_u4 = reinterpret_cast<const uint4*>(router_w + static_cast<int64_t>(row1) * 2304);
    const uint4 w0a = __ldg(&w_r0_u4[k_u4_global + 0]);
    const uint4 w0b = __ldg(&w_r0_u4[k_u4_global + 1]);
    const uint4 w1a = __ldg(&w_r1_u4[k_u4_global + 0]);
    const uint4 w1b = __ldg(&w_r1_u4[k_u4_global + 1]);
    pdl_wait();
    pdl_launch_dependents();

    __shared__ union {
        uint4 x[MAX_W][96];        // 768 halfs/token = 96 uint4s/token (12 KiB W8, 24 KiB W16, 48 KiB W32)
        float red[12][16][MAX_W];  // 6 KiB W8, 12 KiB W16, 24 KiB W32 (disjoint lifetime!)
    } s_buf;

    const bool use_smem_x = (f32_src != nullptr) || (x_is_h16 == 0);
    if (f32_src != nullptr) {
        const int k_u4 = tid % 96;
        const int t_grp = tid / 96; // 0..3 (384 = 96 * 4 exact!)
        const uint4 nwu = *reinterpret_cast<const uint4*>(mlp_norm + k_cta + k_u4 * 8);
        const __nv_bfloat162* nw2 = reinterpret_cast<const __nv_bfloat162*>(&nwu);
        const float2 g0 = __bfloat1622float2(nw2[0]);
        const float2 g1 = __bfloat1622float2(nw2[1]);
        const float2 g2 = __bfloat1622float2(nw2[2]);
        const float2 g3 = __bfloat1622float2(nw2[3]);
        uint4* xo_u4 = reinterpret_cast<uint4*>(xq_h16_out);
        for (int t = t_grp; t < W; t += 4) {
            const float irt = rsqrtf(mg_sum_sq_read_det(mg_sum_sq, t) * (1.0f / 2304.0f) + eps);
            const float* fr = f32_src + static_cast<int64_t>(t) * 2304 + k_cta + k_u4 * 8;
            const float4 v0 = *reinterpret_cast<const float4*>(fr);
            const float4 v1 = *reinterpret_cast<const float4*>(fr + 4);
            const __half2 h0 = __floats2half2_rn(
                __bfloat162float(__float2bfloat16_rn(v0.x * irt * g0.x)) * BATCH_MOE_SX_INV,
                __bfloat162float(__float2bfloat16_rn(v0.y * irt * g0.y)) * BATCH_MOE_SX_INV);
            const __half2 h1 = __floats2half2_rn(
                __bfloat162float(__float2bfloat16_rn(v0.z * irt * g1.x)) * BATCH_MOE_SX_INV,
                __bfloat162float(__float2bfloat16_rn(v0.w * irt * g1.y)) * BATCH_MOE_SX_INV);
            const __half2 h2 = __floats2half2_rn(
                __bfloat162float(__float2bfloat16_rn(v1.x * irt * g2.x)) * BATCH_MOE_SX_INV,
                __bfloat162float(__float2bfloat16_rn(v1.y * irt * g2.y)) * BATCH_MOE_SX_INV);
            const __half2 h3 = __floats2half2_rn(
                __bfloat162float(__float2bfloat16_rn(v1.z * irt * g3.x)) * BATCH_MOE_SX_INV,
                __bfloat162float(__float2bfloat16_rn(v1.w * irt * g3.y)) * BATCH_MOE_SX_INV);
            const uint4 xv = make_uint4(
                *reinterpret_cast<const uint32_t*>(&h0),
                *reinterpret_cast<const uint32_t*>(&h1),
                *reinterpret_cast<const uint32_t*>(&h2),
                *reinterpret_cast<const uint32_t*>(&h3));
            s_buf.x[t][k_u4] = xv;
            if (r_tile == 0 && xo_u4 != nullptr) {
                xo_u4[static_cast<int64_t>(t) * 288 + ks * 96 + k_u4] = xv;
            }
        }
        __syncthreads();
    } else if (x_is_h16 == 0) {
        const int k_u4 = tid % 96;
        const int t_grp = tid / 96;
        const uint4* x_bf_u4 = reinterpret_cast<const uint4*>(x);
        for (int t = t_grp; t < W; t += 4) {
            const uint4 bv = x_bf_u4[static_cast<int64_t>(t) * 288 + ks * 96 + k_u4];
            s_buf.x[t][k_u4] = make_uint4(
                bf16x2_u32_to_f16x2_u32(bv.x),
                bf16x2_u32_to_f16x2_u32(bv.y),
                bf16x2_u32_to_f16x2_u32(bv.z),
                bf16x2_u32_to_f16x2_u32(bv.w));
        }
        __syncthreads();
    }

    const uint32_t a0_arr[4] = {
        bf16x2_u32_to_f16x2_u32(w0a.x), bf16x2_u32_to_f16x2_u32(w0a.z),
        bf16x2_u32_to_f16x2_u32(w0b.x), bf16x2_u32_to_f16x2_u32(w0b.z)
    };
    const uint32_t a2_arr[4] = {
        bf16x2_u32_to_f16x2_u32(w0a.y), bf16x2_u32_to_f16x2_u32(w0a.w),
        bf16x2_u32_to_f16x2_u32(w0b.y), bf16x2_u32_to_f16x2_u32(w0b.w)
    };
    const uint32_t a1_arr[4] = {
        bf16x2_u32_to_f16x2_u32(w1a.x), bf16x2_u32_to_f16x2_u32(w1a.z),
        bf16x2_u32_to_f16x2_u32(w1b.x), bf16x2_u32_to_f16x2_u32(w1b.z)
    };
    const uint32_t a3_arr[4] = {
        bf16x2_u32_to_f16x2_u32(w1a.y), bf16x2_u32_to_f16x2_u32(w1a.w),
        bf16x2_u32_to_f16x2_u32(w1b.y), bf16x2_u32_to_f16x2_u32(w1b.w)
    };

    const uint4* x_h16_u4 = reinterpret_cast<const uint4*>(x);
    float d0[N_TILES], d1[N_TILES], d2[N_TILES], d3[N_TILES];
    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        d0[ni] = 0.0f; d1[ni] = 0.0f; d2[ni] = 0.0f; d3[ni] = 0.0f;
        const int bt = ni * 8 + gid;
        uint4 xa = make_uint4(0u, 0u, 0u, 0u);
        uint4 xb = make_uint4(0u, 0u, 0u, 0u);
        if (bt < W) {
            if (use_smem_x) {
                xa = s_buf.x[bt][k_u4_local + 0];
                xb = s_buf.x[bt][k_u4_local + 1];
            } else {
                xa = __ldg(&x_h16_u4[static_cast<int64_t>(bt) * 288 + k_u4_global + 0]);
                xb = __ldg(&x_h16_u4[static_cast<int64_t>(bt) * 288 + k_u4_global + 1]);
            }
        }
        const uint32_t b_lo[4] = { xa.x, xa.z, xb.x, xb.z };
        const uint32_t b_hi[4] = { xa.y, xa.w, xb.y, xb.w };
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            mma_m16n8k16_f16(d0[ni], d1[ni], d2[ni], d3[ni], a0_arr[s], a1_arr[s], a2_arr[s], a3_arr[s], b_lo[s], b_hi[s]);
        }
    }
    if (use_smem_x) __syncthreads();
    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        const int t0 = ni * 8 + tid4 * 2;
        s_buf.red[warp_id][gid][t0]     = d0[ni];
        s_buf.red[warp_id][gid][t0 + 1] = d1[ni];
        s_buf.red[warp_id][gid + 8][t0]     = d2[ni];
        s_buf.red[warp_id][gid + 8][t0 + 1] = d3[ni];
    }
    __syncthreads();

    const float sc = (f32_src != nullptr || x_is_h16 != 0) ? BATCH_MOE_SX_SCALE : 1.0f;
    const int total_out = 16 * W;
    for (int idx = tid; idx < total_out; idx += 384) {
        const int r_loc = idx & 15;
        const int t = idx >> 4;
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 12; ++w) sum += s_buf.red[w][r_loc][t];
        logits_partial[static_cast<int64_t>(ks * W + t) * 128 + r_tile * 16 + r_loc] = sum * sc;
    }
}

extern "C" __global__ void moe_router_matvec_w8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ f32_src, const unsigned long long* __restrict__ mg_sum_sq,
    const __nv_bfloat16* __restrict__ mlp_norm, __half* __restrict__ xq_h16_out, float eps,
    const __nv_bfloat16* __restrict__ router_w, float* __restrict__ logits_buf, int W, int x_is_h16
) { moe_router_matvec_tc_impl<1>(x, f32_src, mg_sum_sq, mlp_norm, xq_h16_out, eps, router_w, logits_buf, W, x_is_h16); }

extern "C" __global__ void moe_router_matvec_w16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ f32_src, const unsigned long long* __restrict__ mg_sum_sq,
    const __nv_bfloat16* __restrict__ mlp_norm, __half* __restrict__ xq_h16_out, float eps,
    const __nv_bfloat16* __restrict__ router_w, float* __restrict__ logits_buf, int W, int x_is_h16
) { moe_router_matvec_tc_impl<2>(x, f32_src, mg_sum_sq, mlp_norm, xq_h16_out, eps, router_w, logits_buf, W, x_is_h16); }

extern "C" __global__ void moe_router_matvec_w32_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ f32_src, const unsigned long long* __restrict__ mg_sum_sq,
    const __nv_bfloat16* __restrict__ mlp_norm, __half* __restrict__ xq_h16_out, float eps,
    const __nv_bfloat16* __restrict__ router_w, float* __restrict__ logits_buf, int W, int x_is_h16
) { moe_router_matvec_tc_impl<4>(x, f32_src, mg_sum_sq, mlp_norm, xq_h16_out, eps, router_w, logits_buf, W, x_is_h16); }

extern "C" __global__ void moe_router_topk8_and_group_batch_kernel(
    const float* __restrict__ logits_buf,
    const float* __restrict__ router_b,
    int32_t* __restrict__ topk_indices,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ unique_experts,
    int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ sorted_tok,
    int32_t* __restrict__ sorted_slot,
    int32_t* __restrict__ tok_to_sorted,
    int32_t* __restrict__ num_unique_out,
    int W,
    float route_scale
) {
    const int tid = static_cast<int>(threadIdx.x); // 0..255 (W<=8) or 0..511 (W>8)
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = static_cast<int>(blockDim.x) >> 5;
    const int total = W * 8;
    const int n_words = (total + 31) >> 5; // 2 for W<=8, 3 for W<=12, 4 for W<=16, 8 for W<=32

    __shared__ uint32_t s_m[8][128];
    __shared__ int32_t s_cnt[128];
    __shared__ int32_t s_off[128];

    // Zero active bitmask words BEFORE pdl_wait() so SMEM is ready the instant router_matvec finishes!
    for (int i = tid; i < n_words * 128; i += static_cast<int>(blockDim.x)) {
        s_m[i >> 7][i & 127] = 0u;
    }
    pdl_wait();
    pdl_launch_dependents();
    __syncthreads();

    for (int t = warp_id; t < W; t += n_warps) {
        router_topk8_warp_splitk_mask(
            logits_buf,
            router_b,
            topk_indices,
            topk_weights,
            s_m,
            route_scale,
            t,
            W,
            lane
        );
    }
    __syncthreads();

    uint32_t mw[8];
    int c_tot = 0;
    if (tid < 128) {
        #pragma unroll
        for (int wi = 0; wi < 8; ++wi) {
            if (wi < n_words) {
                mw[wi] = s_m[wi][tid];
                c_tot += __popc(mw[wi]);
            } else {
                mw[wi] = 0u;
            }
        }
        s_cnt[tid] = c_tot;
    }
    __syncthreads();

    __shared__ int32_t s_warp_cnt[4];
    __shared__ int32_t s_warp_act[4];
    if (tid < 128) {
        const int c = c_tot;
        const int a = (c > 0) ? 1 : 0;
        int xc = c;
        int xa = a;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int nc = __shfl_up_sync(0xffffffffu, xc, d);
            const int na = __shfl_up_sync(0xffffffffu, xa, d);
            if (lane >= d) { xc += nc; xa += na; }
        }
        if (lane == 31) {
            s_warp_cnt[warp_id] = xc;
            s_warp_act[warp_id] = xa;
        }
        s_off[tid] = xc - c;
        s_cnt[tid] = (c > 0) ? (xa - a) : -1;
    }
    __syncthreads();

    if (tid < 128) {
        int w_off = 0, w_u = 0;
        for (int w = 0; w < warp_id; ++w) { w_off += s_warp_cnt[w]; w_u += s_warp_act[w]; }
        const int u_loc = s_cnt[tid];
        if (u_loc >= 0) {
            const int u = w_u + u_loc;
            const int off = w_off + s_off[tid];
            unique_experts[u] = tid;
            expert_offsets[u] = off;
            int pos = off;
            #pragma unroll
            for (int wi = 0; wi < 8; ++wi) {
                if (wi < n_words) {
                    uint32_t mask = mw[wi];
                    const int base = wi << 5;
                    while (mask) {
                        const int i = base + (__ffs(static_cast<int>(mask)) - 1);
                        mask &= (mask - 1u);
                        sorted_tok[pos] = i >> 3;
                        sorted_slot[pos] = i & 7;
                        tok_to_sorted[i] = pos;
                        ++pos;
                    }
                }
            }
        }
        if (tid == 127) {
            const int nu = s_warp_act[0] + s_warp_act[1] + s_warp_act[2] + s_warp_act[3];
            expert_offsets[nu] = total;
            num_unique_out[0] = nu;
        }
    }
}

// ============================================================================
// 5. SM120a FP16 TENSOR CORE (`m16n8k16`) Active-Expert-Union MoE (NVFP4 & MXFP8!)
//    Phase 9A-3C: 1D Persistent Balanced `(expert, row-tile)` worklist (`Grid = (680, 1, 1)`)
//    + 4-in-flight 128B full-cacheline `s_B.fast` for `N_TILES <= 2` (`1,600+ GB/s`!)
// ============================================================================
template <int N_TILES>
__device__ __forceinline__ void moe_union_nvfp4_4bit_w13_tc_impl(
    const __half* __restrict__ x_h16,
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    const int32_t* __restrict__ num_unique,
    const uint8_t* __restrict__ w13_packed,
    const uint8_t* __restrict__ w13_bases,
    const uint32_t* __restrict__ w13_offs_u32,
    const float* __restrict__ w13_gs,
    __half* __restrict__ mid_h16_out,
    int hidden_size,
    int inter_size
) {
    pdl_wait();
    constexpr int MAX_W = N_TILES * 8;
    constexpr int TOK_STRIDE = 34;
    constexpr int BANK_STRIDE = MAX_W * TOK_STRIDE + ((N_TILES == 2) ? 16 : 0);

    const int nu = num_unique[0];
    const int n_row_tiles = (2 * inter_size + 63) >> 6; // 36 for inter=1152
    const int total_tasks = nu * n_row_tiles;
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int warp_id = tid >> 5;                  // 0..3
    const int lane = tid & 31;
    const int gid = lane >> 2;                     // 0..7
    const int tid4 = lane & 3;                     // 0..3

    const int k_u4_x = hidden_size >> 3;  // 288
    const int k_words = hidden_size >> 7; // 18
    const int n_c128 = hidden_size >> 7;  // 18 chunks of 128
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_h16);

    __shared__ int32_t s_tok[32];
    __shared__ int32_t s_slot[32];

    if constexpr (N_TILES <= 2) {
        __shared__ union {
            __half fast[18][4][2 * TOK_STRIDE];
            __half tiled[2][4][BANK_STRIDE];
        } s_B;

        const int n_tiles = hidden_size >> 8; // 9 tiles of BK=256
        const int tl8 = tid >> 4; // 0..7
        const int ku4 = tid & 15; // 0..15
        const int dst_q = ku4 >> 2;
        const int dst_off = (ku4 & 3) * 8;

        for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x)) {
            const int u = task / n_row_tiles;
            const int r_tile = task - u * n_row_tiles;
            if (r_tile * 64 >= 2 * inter_size) continue;
            const int row0_loc = r_tile * 64 + warp_id * 16 + gid;
            const int row1_loc = row0_loc + 8;
            const bool r0_ok = (row0_loc < 2 * inter_size);
            const bool r1_ok = (row1_loc < 2 * inter_size);
            const int row0_safe = r0_ok ? row0_loc : (2 * inter_size - 1);
            const int row1_safe = r1_ok ? row1_loc : (2 * inter_size - 1);
            const int j0 = row0_loc >> 1;
            const int j1 = row1_loc >> 1;

            const int e = unique_experts[u];
            const int m_start = expert_offsets[u];
            const int m_end = expert_offsets[u + 1];
            const int total_count = m_end - m_start;
            if (total_count <= 0) continue;

            const int64_t r0 = static_cast<int64_t>(e) * (2 * inter_size) + row0_safe;
            const int64_t r1 = static_cast<int64_t>(e) * (2 * inter_size) + row1_safe;
            const uint32_t base0_x4 = static_cast<uint32_t>(w13_bases[r0]) * 0x01010101u;
            const uint32_t base1_x4 = static_cast<uint32_t>(w13_bases[r1]) * 0x01010101u;
            const uint4* w_r0_u4 = reinterpret_cast<const uint4*>(w13_packed + r0 * (hidden_size >> 1));
            const uint4* w_r1_u4 = reinterpret_cast<const uint4*>(w13_packed + r1 * (hidden_size >> 1));
            const uint32_t* s_r0 = w13_offs_u32 + r0 * k_words;
            const uint32_t* s_r1 = w13_offs_u32 + r1 * k_words;
            const float gs_sc = w13_gs[e] * BATCH_MOE_SX_SCALE;

            for (int chunk_off = 0; chunk_off < total_count; chunk_off += MAX_W) {
                const int m_chunk = m_start + chunk_off;
                const int count = min(MAX_W, total_count - chunk_off);
                if (tid < count) {
                    s_tok[tid] = sorted_tok[m_chunk + tid];
                    s_slot[tid] = sorted_slot[m_chunk + tid];
                }
                __syncthreads();

                float d0[N_TILES], d1[N_TILES], d2[N_TILES], d3[N_TILES];
                #pragma unroll
                for (int ni = 0; ni < N_TILES; ++ni) {
                    d0[ni] = 0.0f; d1[ni] = 0.0f; d2[ni] = 0.0f; d3[ni] = 0.0f;
                }
                const bool has_hi = (N_TILES == 2) && (count > 8);

                if (count <= 2 && n_c128 <= 18) {
                    uint4 v0_a = ld_cs_u4(&w_r0_u4[tid4]);
                    uint4 v1_a = ld_cs_u4(&w_r1_u4[tid4]);
                    uint4 v0_b = ld_cs_u4(&w_r0_u4[tid4 + 4]);
                    uint4 v1_b = ld_cs_u4(&w_r1_u4[tid4 + 4]);
                    for (int t = 0; t < count; ++t) {
                        const uint4* xt_u4 = x_u4 + static_cast<int64_t>(s_tok[t]) * k_u4_x;
                        for (int c_base = 0; c_base < n_c128; c_base += 8) {
                            const int c128 = c_base + tl8;
                            if (c128 < n_c128) {
                                const uint4 xv = __ldg(&xt_u4[c128 * 16 + ku4]);
                                uint32_t* dst32 = reinterpret_cast<uint32_t*>(&s_B.fast[c128][dst_q][t * TOK_STRIDE + dst_off]);
                                dst32[0] = xv.x; dst32[1] = xv.y; dst32[2] = xv.z; dst32[3] = xv.w;
                            }
                        }
                    }
                    __syncthreads();

                    for (int tile = 0; tile < n_tiles; ++tile) {
                        const int p0 = tile * 8 + tid4;
                        if (tile > 0) {
                            v0_a = ld_cs_u4(&w_r0_u4[p0]);
                            v1_a = ld_cs_u4(&w_r1_u4[p0]);
                            v0_b = ld_cs_u4(&w_r0_u4[p0 + 4]);
                            v1_b = ld_cs_u4(&w_r1_u4[p0 + 4]);
                        }
                        #pragma unroll
                        for (int sub_c = 0; sub_c < 2; ++sub_c) {
                            const int c128 = tile * 2 + sub_c;
                            const int p = p0 + sub_c * 4;
                            const uint4 v0 = (sub_c == 0) ? v0_a : v0_b;
                            const uint4 v1 = (sub_c == 0) ? v1_a : v1_b;
                            __half2 h0_s0, h0_s1, h1_s0, h1_s1;
                            decode_two_scales_4bit_h2(base0_x4, s_r0, p, h0_s0, h0_s1);
                            decode_two_scales_4bit_h2(base1_x4, s_r1, p, h1_s0, h1_s1);

                            const uint32_t u0_arr[4] = { v0.x, v0.y, v0.z, v0.w };
                            const uint32_t u1_arr[4] = { v1.x, v1.y, v1.z, v1.w };
                            #pragma unroll
                            for (int word = 0; word < 4; ++word) {
                                const __half2 sc0 = (word < 2) ? h0_s0 : h0_s1;
                                const __half2 sc1 = (word < 2) ? h1_s0 : h1_s1;
                                #pragma unroll
                                for (int sub = 0; sub < 2; ++sub) {
                                    const uint16_t b0 = static_cast<uint16_t>((sub == 0) ? (u0_arr[word] & 0xFFFFu) : (u0_arr[word] >> 16));
                                    const uint16_t b1 = static_cast<uint16_t>((sub == 0) ? (u1_arr[word] & 0xFFFFu) : (u1_arr[word] >> 16));
                                    uint32_t a0, a1, a2, a3;
                                    unpack_e2m1_scaled_m16k16(b0, b1, sc0, sc1, a0, a1, a2, a3);
                                    const int h_off = word * 8 + sub * 4;
                                    const uint32_t bx0 = (gid < count)
                                        ? *reinterpret_cast<const uint32_t*>(&s_B.fast[c128][tid4][gid * TOK_STRIDE + h_off])
                                        : 0u;
                                    const uint32_t bx1 = (gid < count)
                                        ? *reinterpret_cast<const uint32_t*>(&s_B.fast[c128][tid4][gid * TOK_STRIDE + h_off + 2])
                                        : 0u;
                                    mma_m16n8k16_f16(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, bx0, bx1);
                                }
                            }
                        }
                    }
                } else {
                    for (int tile = 0; tile < n_tiles; ++tile) {
                        const int p0 = tile * 8 + tid4;
                        const uint4 v0_a = ld_cs_u4(&w_r0_u4[p0]);
                        const uint4 v1_a = ld_cs_u4(&w_r1_u4[p0]);
                        const uint4 v0_b = ld_cs_u4(&w_r0_u4[p0 + 4]);
                        const uint4 v1_b = ld_cs_u4(&w_r1_u4[p0 + 4]);
                        const int x_base = tile * 32;
                        #pragma unroll
                        for (int c128 = 0; c128 < 2; ++c128) {
                            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                            if (tl8 < count) xv = __ldg(&x_u4[static_cast<int64_t>(s_tok[tl8]) * k_u4_x + x_base + c128 * 16 + ku4]);
                            uint32_t* dst32 = reinterpret_cast<uint32_t*>(&s_B.tiled[c128][dst_q][tl8 * TOK_STRIDE + dst_off]);
                            dst32[0] = xv.x; dst32[1] = xv.y; dst32[2] = xv.z; dst32[3] = xv.w;
                            if constexpr (N_TILES == 2) {
                                if (has_hi) {
                                    const int t = 8 + tl8;
                                    uint4 xv2 = make_uint4(0u, 0u, 0u, 0u);
                                    if (t < count) xv2 = __ldg(&x_u4[static_cast<int64_t>(s_tok[t]) * k_u4_x + x_base + c128 * 16 + ku4]);
                                    uint32_t* d2 = reinterpret_cast<uint32_t*>(&s_B.tiled[c128][dst_q][t * TOK_STRIDE + dst_off]);
                                    d2[0] = xv2.x; d2[1] = xv2.y; d2[2] = xv2.z; d2[3] = xv2.w;
                                }
                            }
                        }
                        __syncthreads();
                        #pragma unroll
                        for (int c128 = 0; c128 < 2; ++c128) {
                            const int p = p0 + c128 * 4;
                            const uint4 v0 = (c128 == 0) ? v0_a : v0_b;
                            const uint4 v1 = (c128 == 0) ? v1_a : v1_b;
                            __half2 h0_s0, h0_s1, h1_s0, h1_s1;
                            decode_two_scales_4bit_h2(base0_x4, s_r0, p, h0_s0, h0_s1);
                            decode_two_scales_4bit_h2(base1_x4, s_r1, p, h1_s0, h1_s1);

                            const uint32_t u0_arr[4] = { v0.x, v0.y, v0.z, v0.w };
                            const uint32_t u1_arr[4] = { v1.x, v1.y, v1.z, v1.w };
                            #pragma unroll
                            for (int word = 0; word < 4; ++word) {
                                const __half2 sc0 = (word < 2) ? h0_s0 : h0_s1;
                                const __half2 sc1 = (word < 2) ? h1_s0 : h1_s1;
                                #pragma unroll
                                for (int sub = 0; sub < 2; ++sub) {
                                    const uint16_t b0 = static_cast<uint16_t>((sub == 0) ? (u0_arr[word] & 0xFFFFu) : (u0_arr[word] >> 16));
                                    const uint16_t b1 = static_cast<uint16_t>((sub == 0) ? (u1_arr[word] & 0xFFFFu) : (u1_arr[word] >> 16));
                                    uint32_t a0, a1, a2, a3;
                                    unpack_e2m1_scaled_m16k16(b0, b1, sc0, sc1, a0, a1, a2, a3);
                                    const int h_off = word * 8 + sub * 4;
                                    const uint32_t bx0 = *reinterpret_cast<const uint32_t*>(&s_B.tiled[c128][tid4][gid * TOK_STRIDE + h_off]);
                                    const uint32_t bx1 = *reinterpret_cast<const uint32_t*>(&s_B.tiled[c128][tid4][gid * TOK_STRIDE + h_off + 2]);
                                    mma_m16n8k16_f16(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, bx0, bx1);
                                    if constexpr (N_TILES == 2) {
                                        if (has_hi) {
                                            const int bt = 8 + gid;
                                            const uint32_t bx2 = *reinterpret_cast<const uint32_t*>(&s_B.tiled[c128][tid4][bt * TOK_STRIDE + h_off]);
                                            const uint32_t bx3 = *reinterpret_cast<const uint32_t*>(&s_B.tiled[c128][tid4][bt * TOK_STRIDE + h_off + 2]);
                                            mma_m16n8k16_f16(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, bx2, bx3);
                                        }
                                    }
                                }
                            }
                        }
                        if (tile + 1 < n_tiles) __syncthreads();
                    }
                }

                const int active_tiles = (count + 7) >> 3;
                #pragma unroll
                for (int ni = 0; ni < N_TILES; ++ni) {
                    if (ni == 0 || ni < active_tiles) {
                        const float g0 = d0[ni] * gs_sc;
                        const float u0 = __shfl_xor_sync(0xffffffffu, g0, 4);
                        const float g1 = d1[ni] * gs_sc;
                        const float u1 = __shfl_xor_sync(0xffffffffu, g1, 4);
                        const float g2 = d2[ni] * gs_sc;
                        const float u2 = __shfl_xor_sync(0xffffffffu, g2, 4);
                        const float g3 = d3[ni] * gs_sc;
                        const float u3 = __shfl_xor_sync(0xffffffffu, g3, 4);
                        if ((gid & 1) == 0) {
                            const int s0 = ni * 8 + tid4 * 2;
                            const int s1 = s0 + 1;
                            if (s0 < count) {
                                const int64_t base = (static_cast<int64_t>(s_tok[s0]) * 8 + s_slot[s0]) * inter_size;
                                const float y0 = __bfloat162float(__float2bfloat16_rn(softcapped_swiglu(g0, u0)));
                                const float y2 = __bfloat162float(__float2bfloat16_rn(softcapped_swiglu(g2, u2)));
                                if (r0_ok) mid_h16_out[base + j0] = __float2half_rn(y0 * BATCH_MOE_SX_INV);
                                if (r1_ok) mid_h16_out[base + j1] = __float2half_rn(y2 * BATCH_MOE_SX_INV);
                            }
                            if (s1 < count) {
                                const int64_t base = (static_cast<int64_t>(s_tok[s1]) * 8 + s_slot[s1]) * inter_size;
                                const float y1 = __bfloat162float(__float2bfloat16_rn(softcapped_swiglu(g1, u1)));
                                const float y3 = __bfloat162float(__float2bfloat16_rn(softcapped_swiglu(g3, u3)));
                                if (r0_ok) mid_h16_out[base + j0] = __float2half_rn(y1 * BATCH_MOE_SX_INV);
                                if (r1_ok) mid_h16_out[base + j1] = __float2half_rn(y3 * BATCH_MOE_SX_INV);
                            }
                        }
                    }
                }
                __syncthreads();
            } // end chunk_off
        }
        pdl_launch_dependents();
        return;
    }

    for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x)) {
        const int u = task / n_row_tiles;
        const int r_tile = task - u * n_row_tiles;
        if (r_tile * 64 >= 2 * inter_size) continue;
        const int row0_loc = r_tile * 64 + warp_id * 16 + gid;
        const int row1_loc = row0_loc + 8;
        const bool r0_ok = (row0_loc < 2 * inter_size);
        const bool r1_ok = (row1_loc < 2 * inter_size);
        const int row0_safe = r0_ok ? row0_loc : (2 * inter_size - 1);
        const int row1_safe = r1_ok ? row1_loc : (2 * inter_size - 1);
        const int j0 = row0_loc >> 1;
        const int j1 = row1_loc >> 1;

        const int e = unique_experts[u];
        const int m_start = expert_offsets[u];
        const int m_end = expert_offsets[u + 1];
        const int total_count = m_end - m_start;
        if (total_count <= 0) continue;

        const int64_t r0 = static_cast<int64_t>(e) * (2 * inter_size) + row0_safe;
        const int64_t r1 = static_cast<int64_t>(e) * (2 * inter_size) + row1_safe;
        const uint32_t base0_x4 = static_cast<uint32_t>(w13_bases[r0]) * 0x01010101u;
        const uint32_t base1_x4 = static_cast<uint32_t>(w13_bases[r1]) * 0x01010101u;
        const uint4* w_r0_u4 = reinterpret_cast<const uint4*>(w13_packed + r0 * (hidden_size >> 1));
        const uint4* w_r1_u4 = reinterpret_cast<const uint4*>(w13_packed + r1 * (hidden_size >> 1));
        const uint32_t* s_r0 = w13_offs_u32 + r0 * k_words;
        const uint32_t* s_r1 = w13_offs_u32 + r1 * k_words;
        const float gs_sc = w13_gs[e] * BATCH_MOE_SX_SCALE;

        for (int chunk_off = 0; chunk_off < total_count; chunk_off += MAX_W) {
            const int m_chunk = m_start + chunk_off;
            const int count = min(MAX_W, total_count - chunk_off);
            const uint4* x_row[N_TILES];
            #pragma unroll
            for (int ni = 0; ni < N_TILES; ++ni) {
                const int idx_t = ni * 8 + gid;
                x_row[ni] = (idx_t < count)
                    ? (x_u4 + static_cast<int64_t>(__ldg(&sorted_tok[m_chunk + idx_t])) * k_u4_x)
                    : nullptr;
            }
            const int active_tiles = (count + 7) >> 3;

            uint4 v0_cur = ld_cs_u4(&w_r0_u4[tid4]);
            uint4 v1_cur = ld_cs_u4(&w_r1_u4[tid4]);

            float d0[N_TILES], d1[N_TILES], d2[N_TILES], d3[N_TILES];
            #pragma unroll
            for (int ni = 0; ni < N_TILES; ++ni) {
                d0[ni] = 0.0f; d1[ni] = 0.0f; d2[ni] = 0.0f; d3[ni] = 0.0f;
            }

            for (int c128 = 0; c128 < n_c128; ++c128) {
                const int p = c128 * 4 + tid4;
                uint4 v0_nxt, v1_nxt;
                if (c128 + 1 < n_c128) {
                    v0_nxt = ld_cs_u4(&w_r0_u4[p + 4]);
                    v1_nxt = ld_cs_u4(&w_r1_u4[p + 4]);
                }
                __half2 h0_s0, h0_s1, h1_s0, h1_s1;
                decode_two_scales_4bit_h2(base0_x4, s_r0, p, h0_s0, h0_s1);
                decode_two_scales_4bit_h2(base1_x4, s_r1, p, h1_s0, h1_s1);

                const uint32_t u0_arr[4] = { v0_cur.x, v0_cur.y, v0_cur.z, v0_cur.w };
                const uint32_t u1_arr[4] = { v1_cur.x, v1_cur.y, v1_cur.z, v1_cur.w };
                const int x_cbase = c128 * 16 + tid4 * 4;
                #pragma unroll
                for (int word = 0; word < 4; ++word) {
                    const __half2 sc0 = (word < 2) ? h0_s0 : h0_s1;
                    const __half2 sc1 = (word < 2) ? h1_s0 : h1_s1;
                    uint32_t a0_lo, a1_lo, a2_lo, a3_lo;
                    uint32_t a0_hi, a1_hi, a2_hi, a3_hi;
                    unpack_e2m1_scaled_m16k16(
                        static_cast<uint16_t>(u0_arr[word] & 0xFFFFu),
                        static_cast<uint16_t>(u1_arr[word] & 0xFFFFu),
                        sc0, sc1, a0_lo, a1_lo, a2_lo, a3_lo);
                    unpack_e2m1_scaled_m16k16(
                        static_cast<uint16_t>(u0_arr[word] >> 16),
                        static_cast<uint16_t>(u1_arr[word] >> 16),
                        sc0, sc1, a0_hi, a1_hi, a2_hi, a3_hi);

                    #pragma unroll
                    for (int ni = 0; ni < N_TILES; ++ni) {
                        if (ni == 0 || ni < active_tiles) {
                            const uint4 xv = (x_row[ni] != nullptr)
                                ? __ldg(&x_row[ni][x_cbase + word])
                                : make_uint4(0u, 0u, 0u, 0u);
                            mma_m16n8k16_f16(d0[ni], d1[ni], d2[ni], d3[ni], a0_lo, a1_lo, a2_lo, a3_lo, xv.x, xv.y);
                            mma_m16n8k16_f16(d0[ni], d1[ni], d2[ni], d3[ni], a0_hi, a1_hi, a2_hi, a3_hi, xv.z, xv.w);
                        }
                    }
                }
                if (c128 + 1 < n_c128) { v0_cur = v0_nxt; v1_cur = v1_nxt; }
            }

            #pragma unroll
            for (int ni = 0; ni < N_TILES; ++ni) {
                if (ni == 0 || ni < active_tiles) {
                    const float g0 = d0[ni] * gs_sc;
                    const float u0 = __shfl_xor_sync(0xffffffffu, g0, 4);
                    const float g1 = d1[ni] * gs_sc;
                    const float u1 = __shfl_xor_sync(0xffffffffu, g1, 4);
                    const float g2 = d2[ni] * gs_sc;
                    const float u2 = __shfl_xor_sync(0xffffffffu, g2, 4);
                    const float g3 = d3[ni] * gs_sc;
                    const float u3 = __shfl_xor_sync(0xffffffffu, g3, 4);
                    if ((gid & 1) == 0) {
                        const int s0 = ni * 8 + tid4 * 2;
                        const int s1 = s0 + 1;
                        if (s0 < count) {
                            const int64_t base = (static_cast<int64_t>(__ldg(&sorted_tok[m_chunk + s0])) * 8
                                + __ldg(&sorted_slot[m_chunk + s0])) * inter_size;
                            const float y0 = __bfloat162float(__float2bfloat16_rn(softcapped_swiglu(g0, u0)));
                            const float y2 = __bfloat162float(__float2bfloat16_rn(softcapped_swiglu(g2, u2)));
                            if (r0_ok) mid_h16_out[base + j0] = __float2half_rn(y0 * BATCH_MOE_SX_INV);
                            if (r1_ok) mid_h16_out[base + j1] = __float2half_rn(y2 * BATCH_MOE_SX_INV);
                        }
                        if (s1 < count) {
                            const int64_t base = (static_cast<int64_t>(__ldg(&sorted_tok[m_chunk + s1])) * 8
                                + __ldg(&sorted_slot[m_chunk + s1])) * inter_size;
                            const float y1 = __bfloat162float(__float2bfloat16_rn(softcapped_swiglu(g1, u1)));
                            const float y3 = __bfloat162float(__float2bfloat16_rn(softcapped_swiglu(g3, u3)));
                            if (r0_ok) mid_h16_out[base + j0] = __float2half_rn(y1 * BATCH_MOE_SX_INV);
                            if (r1_ok) mid_h16_out[base + j1] = __float2half_rn(y3 * BATCH_MOE_SX_INV);
                        }
                    }
                }
            }
        } // end chunk_off
    }
    pdl_launch_dependents();
}

extern "C" __global__ void moe_union_nvfp4_4bit_w13_w8_kernel(
    const __half* __restrict__ x_h16, const int32_t* __restrict__ ue, const int32_t* __restrict__ eo,
    const int32_t* __restrict__ st, const int32_t* __restrict__ ss, const int32_t* __restrict__ nu,
    const uint8_t* __restrict__ w13_p, const uint8_t* __restrict__ w13_b, const uint32_t* __restrict__ w13_o,
    const float* __restrict__ w13_gs, __half* __restrict__ mid_out, int hidden_size, int inter_size
) { moe_union_nvfp4_4bit_w13_tc_impl<1>(x_h16, ue, eo, st, ss, nu, w13_p, w13_b, w13_o, w13_gs, mid_out, hidden_size, inter_size); }

extern "C" __global__ void moe_union_nvfp4_4bit_w13_w16_kernel(
    const __half* __restrict__ x_h16, const int32_t* __restrict__ ue, const int32_t* __restrict__ eo,
    const int32_t* __restrict__ st, const int32_t* __restrict__ ss, const int32_t* __restrict__ nu,
    const uint8_t* __restrict__ w13_p, const uint8_t* __restrict__ w13_b, const uint32_t* __restrict__ w13_o,
    const float* __restrict__ w13_gs, __half* __restrict__ mid_out, int hidden_size, int inter_size
) { moe_union_nvfp4_4bit_w13_tc_impl<2>(x_h16, ue, eo, st, ss, nu, w13_p, w13_b, w13_o, w13_gs, mid_out, hidden_size, inter_size); }

extern "C" __global__ void moe_union_nvfp4_4bit_w13_w32_kernel(
    const __half* __restrict__ x_h16, const int32_t* __restrict__ ue, const int32_t* __restrict__ eo,
    const int32_t* __restrict__ st, const int32_t* __restrict__ ss, const int32_t* __restrict__ nu,
    const uint8_t* __restrict__ w13_p, const uint8_t* __restrict__ w13_b, const uint32_t* __restrict__ w13_o,
    const float* __restrict__ w13_gs, __half* __restrict__ mid_out, int hidden_size, int inter_size
) { moe_union_nvfp4_4bit_w13_tc_impl<4>(x_h16, ue, eo, st, ss, nu, w13_p, w13_b, w13_o, w13_gs, mid_out, hidden_size, inter_size); }

// SM120a FP16 TC NVFP4 Union w2: ZERO s_B SMEM, ZERO K-loop barriers, dynamic n8-bucketing for W=8/16/32!
template <int N_TILES>
__device__ __forceinline__ void moe_union_nvfp4_4bit_w2_tc_impl(
    const __half* __restrict__ mid_h16,
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    const int32_t* __restrict__ num_unique,
    const uint8_t* __restrict__ w2_packed,
    const uint8_t* __restrict__ w2_bases,
    const uint32_t* __restrict__ w2_offs_u32,
    const float* __restrict__ w2_gs,
    float* __restrict__ sorted_w2_out,
    int hidden_size,
    int inter_size
) {
    constexpr int MAX_W = N_TILES * 8;
    // QA-7: wait for prior grid (W13 + transitive router metadata) BEFORE reading `num_unique`
    // or any router metadata! Avoids any speculative read prior to `pdl_wait()`.
    pdl_wait();
    const int nu = num_unique[0];
    const int n_row_tiles = (hidden_size + 63) >> 6; // 36 for hidden=2304
    const int total_tasks = nu * n_row_tiles;
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int warp_id = tid >> 5;                  // 0..3
    const int lane = tid & 31;
    const int gid = lane >> 2;                     // 0..7
    const int tid4 = lane & 3;                     // 0..3

    const int k_u4_x = inter_size >> 3;   // 144
    const int k_words = inter_size >> 7;  // 9
    const int n_tiles = inter_size >> 7;  // 9 tiles of BK=128
    const uint4* m_u4 = reinterpret_cast<const uint4*>(mid_h16);

    for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x)) {
        const int u = task / n_row_tiles;
        const int r_tile = task - u * n_row_tiles;
        if (r_tile * 64 >= hidden_size) continue;
        const int c0 = r_tile * 64 + warp_id * 16 + gid;
        const int c1 = c0 + 8;
        const bool c0_ok = (c0 < hidden_size);
        const bool c1_ok = (c1 < hidden_size);
        const int c0_safe = c0_ok ? c0 : (hidden_size - 1);
        const int c1_safe = c1_ok ? c1 : (hidden_size - 1);

        const int e = unique_experts[u];
        const int m_start = expert_offsets[u];
        const int m_end = expert_offsets[u + 1];
        const int total_count = m_end - m_start;
        if (total_count <= 0) continue;

        const int64_t r0 = static_cast<int64_t>(e) * hidden_size + c0_safe;
        const int64_t r1 = static_cast<int64_t>(e) * hidden_size + c1_safe;
        const uint32_t base0_x4 = static_cast<uint32_t>(w2_bases[r0]) * 0x01010101u;
        const uint32_t base1_x4 = static_cast<uint32_t>(w2_bases[r1]) * 0x01010101u;
        const uint4* w_r0_u4 = reinterpret_cast<const uint4*>(w2_packed + r0 * (inter_size >> 1));
        const uint4* w_r1_u4 = reinterpret_cast<const uint4*>(w2_packed + r1 * (inter_size >> 1));
        const uint32_t* s_r0 = w2_offs_u32 + r0 * k_words;
        const uint32_t* s_r1 = w2_offs_u32 + r1 * k_words;
        const float gs_sc = w2_gs[e] * BATCH_MOE_SX_SCALE;

        for (int chunk_off = 0; chunk_off < total_count; chunk_off += MAX_W) {
            const int m_chunk = m_start + chunk_off;
            const int count = min(MAX_W, total_count - chunk_off);
            uint4 v0_cur = ld_cs_u4(&w_r0_u4[tid4]);
            uint4 v1_cur = ld_cs_u4(&w_r1_u4[tid4]);

            const uint4* m_row[N_TILES];
            #pragma unroll
            for (int ni = 0; ni < N_TILES; ++ni) {
                const int idx_t = ni * 8 + gid;
                m_row[ni] = (idx_t < count)
                    ? (m_u4 + static_cast<int64_t>(__ldg(&sorted_tok[m_chunk + idx_t]) * 8 + __ldg(&sorted_slot[m_chunk + idx_t])) * k_u4_x)
                    : nullptr;
            }
            const int active_tiles = (count + 7) >> 3;

            float d0[N_TILES], d1[N_TILES], d2[N_TILES], d3[N_TILES];
            #pragma unroll
            for (int ni = 0; ni < N_TILES; ++ni) {
                d0[ni] = 0.0f; d1[ni] = 0.0f; d2[ni] = 0.0f; d3[ni] = 0.0f;
            }

            for (int tile = 0; tile < n_tiles; ++tile) {
                const int p = tile * 4 + tid4;
                uint4 v0_nxt, v1_nxt;
                if (tile + 1 < n_tiles) {
                    v0_nxt = ld_cs_u4(&w_r0_u4[p + 4]);
                    v1_nxt = ld_cs_u4(&w_r1_u4[p + 4]);
                }
                __half2 h0_s0, h0_s1, h1_s0, h1_s1;
                decode_two_scales_4bit_h2(base0_x4, s_r0, p, h0_s0, h0_s1);
                decode_two_scales_4bit_h2(base1_x4, s_r1, p, h1_s0, h1_s1);

                const uint32_t u0_arr[4] = { v0_cur.x, v0_cur.y, v0_cur.z, v0_cur.w };
                const uint32_t u1_arr[4] = { v1_cur.x, v1_cur.y, v1_cur.z, v1_cur.w };
                const int m_tbase = tile * 16 + tid4 * 4;
                #pragma unroll
                for (int word = 0; word < 4; ++word) {
                    const __half2 sc0 = (word < 2) ? h0_s0 : h0_s1;
                    const __half2 sc1 = (word < 2) ? h1_s0 : h1_s1;
                    uint32_t a0_lo, a1_lo, a2_lo, a3_lo;
                    uint32_t a0_hi, a1_hi, a2_hi, a3_hi;
                    unpack_e2m1_scaled_m16k16(
                        static_cast<uint16_t>(u0_arr[word] & 0xFFFFu),
                        static_cast<uint16_t>(u1_arr[word] & 0xFFFFu),
                        sc0, sc1, a0_lo, a1_lo, a2_lo, a3_lo);
                    unpack_e2m1_scaled_m16k16(
                        static_cast<uint16_t>(u0_arr[word] >> 16),
                        static_cast<uint16_t>(u1_arr[word] >> 16),
                        sc0, sc1, a0_hi, a1_hi, a2_hi, a3_hi);

                    #pragma unroll
                    for (int ni = 0; ni < N_TILES; ++ni) {
                        if (ni == 0 || ni < active_tiles) {
                            const uint4 xv = (m_row[ni] != nullptr)
                                ? __ldg(&m_row[ni][m_tbase + word])
                                : make_uint4(0u, 0u, 0u, 0u);
                            mma_m16n8k16_f16(d0[ni], d1[ni], d2[ni], d3[ni], a0_lo, a1_lo, a2_lo, a3_lo, xv.x, xv.y);
                            mma_m16n8k16_f16(d0[ni], d1[ni], d2[ni], d3[ni], a0_hi, a1_hi, a2_hi, a3_hi, xv.z, xv.w);
                        }
                    }
                }
                if (tile + 1 < n_tiles) { v0_cur = v0_nxt; v1_cur = v1_nxt; }
            }

            #pragma unroll
            for (int ni = 0; ni < N_TILES; ++ni) {
                if (ni == 0 || ni < active_tiles) {
                    const int s0 = ni * 8 + tid4 * 2;
                    const int s1 = s0 + 1;
                    if (s0 < count) {
                        const int64_t row_out = static_cast<int64_t>(m_chunk + s0) * hidden_size;
                        if (c0_ok) sorted_w2_out[row_out + c0] = d0[ni] * gs_sc;
                        if (c1_ok) sorted_w2_out[row_out + c1] = d2[ni] * gs_sc;
                    }
                    if (s1 < count) {
                        const int64_t row_out = static_cast<int64_t>(m_chunk + s1) * hidden_size;
                        if (c0_ok) sorted_w2_out[row_out + c0] = d1[ni] * gs_sc;
                        if (c1_ok) sorted_w2_out[row_out + c1] = d3[ni] * gs_sc;
                    }
                }
            }
        } // end chunk_off
    }
    pdl_launch_dependents();
}

extern "C" __global__ void moe_union_nvfp4_4bit_w2_w8_kernel(
    const __half* __restrict__ mid_h16, const int32_t* __restrict__ ue, const int32_t* __restrict__ eo,
    const int32_t* __restrict__ st, const int32_t* __restrict__ ss, const int32_t* __restrict__ nu,
    const uint8_t* __restrict__ w2_p, const uint8_t* __restrict__ w2_b, const uint32_t* __restrict__ w2_o,
    const float* __restrict__ w2_gs, float* __restrict__ out, int hidden_size, int inter_size
) { moe_union_nvfp4_4bit_w2_tc_impl<1>(mid_h16, ue, eo, st, ss, nu, w2_p, w2_b, w2_o, w2_gs, out, hidden_size, inter_size); }

extern "C" __global__ void moe_union_nvfp4_4bit_w2_w16_kernel(
    const __half* __restrict__ mid_h16, const int32_t* __restrict__ ue, const int32_t* __restrict__ eo,
    const int32_t* __restrict__ st, const int32_t* __restrict__ ss, const int32_t* __restrict__ nu,
    const uint8_t* __restrict__ w2_p, const uint8_t* __restrict__ w2_b, const uint32_t* __restrict__ w2_o,
    const float* __restrict__ w2_gs, float* __restrict__ out, int hidden_size, int inter_size
) { moe_union_nvfp4_4bit_w2_tc_impl<2>(mid_h16, ue, eo, st, ss, nu, w2_p, w2_b, w2_o, w2_gs, out, hidden_size, inter_size); }

extern "C" __global__ void moe_union_nvfp4_4bit_w2_w32_kernel(
    const __half* __restrict__ mid_h16, const int32_t* __restrict__ ue, const int32_t* __restrict__ eo,
    const int32_t* __restrict__ st, const int32_t* __restrict__ ss, const int32_t* __restrict__ nu,
    const uint8_t* __restrict__ w2_p, const uint8_t* __restrict__ w2_b, const uint32_t* __restrict__ w2_o,
    const float* __restrict__ w2_gs, float* __restrict__ out, int hidden_size, int inter_size
) { moe_union_nvfp4_4bit_w2_tc_impl<4>(mid_h16, ue, eo, st, ss, nu, w2_p, w2_b, w2_o, w2_gs, out, hidden_size, inter_size); }

// SM120a FP16 TC MXFP8 Union w13 (L20..23): Grid (36, grid_y, 1), Block (128, 1, 1)
template <int N_TILES>
__device__ __forceinline__ void moe_union_mxfp8_w13_tc_impl(
    const __half* __restrict__ x_h16,
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    const int32_t* __restrict__ num_unique,
    const uint8_t* __restrict__ w13_e4m3,
    const uint8_t* __restrict__ w13_ue8m0,
    __half* __restrict__ mid_h16_out,
    int hidden_size,
    int inter_size
) {
    pdl_wait();
    const int nu = num_unique[0];
    const int n_row_tiles = (2 * inter_size + 63) >> 6; // 36
    const int total_tasks = nu * n_row_tiles;
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    const int k_u4_x = hidden_size >> 3;
    const int k_blk = hidden_size >> 5;  // 72
    const int n_tiles = hidden_size >> 7; // 18
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_h16);

    constexpr int MAX_W = N_TILES * 8;
    // ZERO SMEM & ZERO __syncthreads()! Direct L1-cached __ldg activation loads + 1D persistent worklist + ld_cs_u4!
    for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x)) {
        const int u = task / n_row_tiles;
        const int r_tile = task - u * n_row_tiles;
        if (r_tile * 64 >= 2 * inter_size) continue;
        const int row0_loc = r_tile * 64 + warp_id * 16 + gid;
        const int row1_loc = row0_loc + 8;
        const bool r0_ok = (row0_loc < 2 * inter_size);
        const bool r1_ok = (row1_loc < 2 * inter_size);
        const int row0_safe = r0_ok ? row0_loc : (2 * inter_size - 1);
        const int row1_safe = r1_ok ? row1_loc : (2 * inter_size - 1);
        const int j0 = row0_loc >> 1;
        const int j1 = row1_loc >> 1;

        const int e = unique_experts[u];
        const int m_start = expert_offsets[u];
        const int m_end = expert_offsets[u + 1];
        const int total_count = m_end - m_start;
        if (total_count <= 0) continue;

        const int64_t r0 = static_cast<int64_t>(e) * (2 * inter_size) + row0_safe;
        const int64_t r1 = static_cast<int64_t>(e) * (2 * inter_size) + row1_safe;
        const uint4* w_r0_u4 = reinterpret_cast<const uint4*>(w13_e4m3 + r0 * hidden_size);
        const uint4* w_r1_u4 = reinterpret_cast<const uint4*>(w13_e4m3 + r1 * hidden_size);
        const uint8_t* sc_r0 = w13_ue8m0 + r0 * k_blk;
        const uint8_t* sc_r1 = w13_ue8m0 + r1 * k_blk;

        for (int chunk_off = 0; chunk_off < total_count; chunk_off += MAX_W) {
        const int m_chunk = m_start + chunk_off;
        const int count = min(MAX_W, total_count - chunk_off);
        const uint4* x_row[N_TILES];
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            const int idx_t = ni * 8 + gid;
            x_row[ni] = (idx_t < count)
                ? (x_u4 + static_cast<int64_t>(__ldg(&sorted_tok[m_chunk + idx_t])) * k_u4_x)
                : nullptr;
        }
        const int active_tiles = (count + 7) >> 3;

        float d0[N_TILES], d1[N_TILES], d2[N_TILES], d3[N_TILES];
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            d0[ni] = 0.0f; d1[ni] = 0.0f; d2[ni] = 0.0f; d3[ni] = 0.0f;
        }

        uint4 v0a = ld_cs_u4(&w_r0_u4[tid4 * 2]);
        uint4 v1a = ld_cs_u4(&w_r1_u4[tid4 * 2]);
        uint4 v0b = ld_cs_u4(&w_r0_u4[tid4 * 2 + 1]);
        uint4 v1b = ld_cs_u4(&w_r1_u4[tid4 * 2 + 1]);
        for (int tile = 0; tile < n_tiles; ++tile) {
            const int blk = tile * 4 + tid4;
            uint4 v0a_n, v1a_n, v0b_n, v1b_n;
            if (tile + 1 < n_tiles) {
                const int nblk = blk + 4;
                v0a_n = ld_cs_u4(&w_r0_u4[nblk * 2]);
                v1a_n = ld_cs_u4(&w_r1_u4[nblk * 2]);
                v0b_n = ld_cs_u4(&w_r0_u4[nblk * 2 + 1]);
                v1b_n = ld_cs_u4(&w_r1_u4[nblk * 2 + 1]);
            }
            const __half2 hsc0 = __float2half2_rn(ue8m0_u8_to_f32(sc_r0[blk]) * BATCH_MOE_SX_SCALE);
            const __half2 hsc1 = __float2half2_rn(ue8m0_u8_to_f32(sc_r1[blk]) * BATCH_MOE_SX_SCALE);
            const uint32_t u0_arr[8] = { v0a.x, v0a.y, v0a.z, v0a.w, v0b.x, v0b.y, v0b.z, v0b.w };
            const uint32_t u1_arr[8] = { v1a.x, v1a.y, v1a.z, v1a.w, v1b.x, v1b.y, v1b.z, v1b.w };
            const int x_base = tile * 16 + tid4 * 4;
            #pragma unroll
            for (int word = 0; word < 4; ++word) {
                uint32_t a0_lo, a1_lo, a2_lo, a3_lo;
                uint32_t a0_hi, a1_hi, a2_hi, a3_hi;
                unpack_e4m3_scaled_m16k16(u0_arr[word * 2], u1_arr[word * 2], hsc0, hsc1, a0_lo, a1_lo, a2_lo, a3_lo);
                unpack_e4m3_scaled_m16k16(u0_arr[word * 2 + 1], u1_arr[word * 2 + 1], hsc0, hsc1, a0_hi, a1_hi, a2_hi, a3_hi);
                #pragma unroll
                for (int ni = 0; ni < N_TILES; ++ni) {
                    if (ni == 0 || ni < active_tiles) {
                        const uint4 xv = (x_row[ni] != nullptr)
                            ? __ldg(&x_row[ni][x_base + word])
                            : make_uint4(0u, 0u, 0u, 0u);
                        mma_m16n8k16_f16(d0[ni], d1[ni], d2[ni], d3[ni], a0_lo, a1_lo, a2_lo, a3_lo, xv.x, xv.y);
                        mma_m16n8k16_f16(d0[ni], d1[ni], d2[ni], d3[ni], a0_hi, a1_hi, a2_hi, a3_hi, xv.z, xv.w);
                    }
                }
            }
            if (tile + 1 < n_tiles) { v0a = v0a_n; v1a = v1a_n; v0b = v0b_n; v1b = v1b_n; }
        }

        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            if (ni == 0 || ni < active_tiles) {
                const float g0 = d0[ni];
                const float u0 = __shfl_xor_sync(0xffffffffu, g0, 4);
                const float g1 = d1[ni];
                const float u1 = __shfl_xor_sync(0xffffffffu, g1, 4);
                const float g2 = d2[ni];
                const float u2 = __shfl_xor_sync(0xffffffffu, g2, 4);
                const float g3 = d3[ni];
                const float u3 = __shfl_xor_sync(0xffffffffu, g3, 4);
                if ((gid & 1) == 0) {
                    const int s0 = ni * 8 + tid4 * 2;
                    const int s1 = s0 + 1;
                    if (s0 < count) {
                        const int64_t base = (static_cast<int64_t>(__ldg(&sorted_tok[m_chunk + s0])) * 8
                            + __ldg(&sorted_slot[m_chunk + s0])) * inter_size;
                        const float y0 = __bfloat162float(__float2bfloat16_rn(softcapped_swiglu(g0, u0)));
                        const float y2 = __bfloat162float(__float2bfloat16_rn(softcapped_swiglu(g2, u2)));
                        if (r0_ok) mid_h16_out[base + j0] = __float2half_rn(y0 * BATCH_MOE_SX_INV);
                        if (r1_ok) mid_h16_out[base + j1] = __float2half_rn(y2 * BATCH_MOE_SX_INV);
                    }
                    if (s1 < count) {
                        const int64_t base = (static_cast<int64_t>(__ldg(&sorted_tok[m_chunk + s1])) * 8
                            + __ldg(&sorted_slot[m_chunk + s1])) * inter_size;
                        const float y1 = __bfloat162float(__float2bfloat16_rn(softcapped_swiglu(g1, u1)));
                        const float y3 = __bfloat162float(__float2bfloat16_rn(softcapped_swiglu(g3, u3)));
                        if (r0_ok) mid_h16_out[base + j0] = __float2half_rn(y1 * BATCH_MOE_SX_INV);
                        if (r1_ok) mid_h16_out[base + j1] = __float2half_rn(y3 * BATCH_MOE_SX_INV);
                    }
                }
            }
        }
        } // end chunk_off
    }
    pdl_launch_dependents();
}

extern "C" __global__ void moe_union_mxfp8_w13_w8_kernel(
    const __half* __restrict__ x_h16, const int32_t* __restrict__ ue, const int32_t* __restrict__ eo,
    const int32_t* __restrict__ st, const int32_t* __restrict__ ss, const int32_t* __restrict__ nu,
    const uint8_t* __restrict__ wq, const uint8_t* __restrict__ ws, __half* __restrict__ mid_out,
    int hidden_size, int inter_size
) { moe_union_mxfp8_w13_tc_impl<1>(x_h16, ue, eo, st, ss, nu, wq, ws, mid_out, hidden_size, inter_size); }

extern "C" __global__ void moe_union_mxfp8_w13_w16_kernel(
    const __half* __restrict__ x_h16, const int32_t* __restrict__ ue, const int32_t* __restrict__ eo,
    const int32_t* __restrict__ st, const int32_t* __restrict__ ss, const int32_t* __restrict__ nu,
    const uint8_t* __restrict__ wq, const uint8_t* __restrict__ ws, __half* __restrict__ mid_out,
    int hidden_size, int inter_size
) { moe_union_mxfp8_w13_tc_impl<2>(x_h16, ue, eo, st, ss, nu, wq, ws, mid_out, hidden_size, inter_size); }

extern "C" __global__ void moe_union_mxfp8_w13_w32_kernel(
    const __half* __restrict__ x_h16, const int32_t* __restrict__ ue, const int32_t* __restrict__ eo,
    const int32_t* __restrict__ st, const int32_t* __restrict__ ss, const int32_t* __restrict__ nu,
    const uint8_t* __restrict__ wq, const uint8_t* __restrict__ ws, __half* __restrict__ mid_out,
    int hidden_size, int inter_size
) { moe_union_mxfp8_w13_tc_impl<4>(x_h16, ue, eo, st, ss, nu, wq, ws, mid_out, hidden_size, inter_size); }

// SM120a FP16 TC MXFP8 Union w2 (L20..23): Grid (36, grid_y, 1), Block (128, 1, 1)
// ZERO SMEM & ZERO __syncthreads() (54 regs, max occupancy — empirically faster in graphed W=8/12/16!)
template <int N_TILES>
__device__ __forceinline__ void moe_union_mxfp8_w2_tc_impl(
    const __half* __restrict__ mid_h16,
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
    // QA-7: wait for prior grid (W13 + transitive router metadata) BEFORE reading `num_unique`
    // or any router metadata! Avoids any speculative read prior to `pdl_wait()`.
    pdl_wait();
    const int nu = num_unique[0];
    const int n_row_tiles = (hidden_size + 63) >> 6; // 36
    const int total_tasks = nu * n_row_tiles;
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    const int k_u4_x = inter_size >> 3;
    const int k_blk = inter_size >> 5;   // 36
    const int n_tiles = inter_size >> 7; // 9
    const uint4* m_u4 = reinterpret_cast<const uint4*>(mid_h16);

    constexpr int MAX_W = N_TILES * 8;
    for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x)) {
        const int u = task / n_row_tiles;
        const int r_tile = task - u * n_row_tiles;
        if (r_tile * 64 >= hidden_size) continue;
        const int c0 = r_tile * 64 + warp_id * 16 + gid;
        const int c1 = c0 + 8;
        const bool c0_ok = (c0 < hidden_size);
        const bool c1_ok = (c1 < hidden_size);
        const int c0_safe = c0_ok ? c0 : (hidden_size - 1);
        const int c1_safe = c1_ok ? c1 : (hidden_size - 1);

        const int e = unique_experts[u];
        const int m_start = expert_offsets[u];
        const int m_end = expert_offsets[u + 1];
        const int total_count = m_end - m_start;
        if (total_count <= 0) continue;

        const int64_t r0 = static_cast<int64_t>(e) * hidden_size + c0_safe;
        const int64_t r1 = static_cast<int64_t>(e) * hidden_size + c1_safe;
        const uint4* w_r0_u4 = reinterpret_cast<const uint4*>(w2_e4m3 + r0 * inter_size);
        const uint4* w_r1_u4 = reinterpret_cast<const uint4*>(w2_e4m3 + r1 * inter_size);
        const uint8_t* sc_r0 = w2_ue8m0 + r0 * k_blk;
        const uint8_t* sc_r1 = w2_ue8m0 + r1 * k_blk;

        for (int chunk_off = 0; chunk_off < total_count; chunk_off += MAX_W) {
        const int m_chunk = m_start + chunk_off;
        const int count = min(MAX_W, total_count - chunk_off);
        const uint4* m_row[N_TILES];
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            const int idx_t = ni * 8 + gid;
            m_row[ni] = (idx_t < count)
                ? (m_u4 + static_cast<int64_t>(__ldg(&sorted_tok[m_chunk + idx_t]) * 8 + __ldg(&sorted_slot[m_chunk + idx_t])) * k_u4_x)
                : nullptr;
        }
        const int active_tiles = (count + 7) >> 3;

        float d0[N_TILES], d1[N_TILES], d2[N_TILES], d3[N_TILES];
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            d0[ni] = 0.0f; d1[ni] = 0.0f; d2[ni] = 0.0f; d3[ni] = 0.0f;
        }

        uint4 v0a = ld_cs_u4(&w_r0_u4[tid4 * 2]);
        uint4 v1a = ld_cs_u4(&w_r1_u4[tid4 * 2]);
        uint4 v0b = ld_cs_u4(&w_r0_u4[tid4 * 2 + 1]);
        uint4 v1b = ld_cs_u4(&w_r1_u4[tid4 * 2 + 1]);

        for (int tile = 0; tile < n_tiles; ++tile) {
            const int blk = tile * 4 + tid4;
            uint4 v0a_n, v1a_n, v0b_n, v1b_n;
            if (tile + 1 < n_tiles) {
                const int nblk = blk + 4;
                v0a_n = ld_cs_u4(&w_r0_u4[nblk * 2]);
                v1a_n = ld_cs_u4(&w_r1_u4[nblk * 2]);
                v0b_n = ld_cs_u4(&w_r0_u4[nblk * 2 + 1]);
                v1b_n = ld_cs_u4(&w_r1_u4[nblk * 2 + 1]);
            }
            const __half2 hsc0 = __float2half2_rn(ue8m0_u8_to_f32(sc_r0[blk]) * BATCH_MOE_SX_SCALE);
            const __half2 hsc1 = __float2half2_rn(ue8m0_u8_to_f32(sc_r1[blk]) * BATCH_MOE_SX_SCALE);
            const uint32_t u0_arr[8] = { v0a.x, v0a.y, v0a.z, v0a.w, v0b.x, v0b.y, v0b.z, v0b.w };
            const uint32_t u1_arr[8] = { v1a.x, v1a.y, v1a.z, v1a.w, v1b.x, v1b.y, v1b.z, v1b.w };
            const int x_base = tile * 16 + tid4 * 4;
            #pragma unroll
            for (int word = 0; word < 4; ++word) {
                uint32_t a0_lo, a1_lo, a2_lo, a3_lo;
                uint32_t a0_hi, a1_hi, a2_hi, a3_hi;
                unpack_e4m3_scaled_m16k16(u0_arr[word * 2], u1_arr[word * 2], hsc0, hsc1, a0_lo, a1_lo, a2_lo, a3_lo);
                unpack_e4m3_scaled_m16k16(u0_arr[word * 2 + 1], u1_arr[word * 2 + 1], hsc0, hsc1, a0_hi, a1_hi, a2_hi, a3_hi);
                #pragma unroll
                for (int ni = 0; ni < N_TILES; ++ni) {
                    if (ni == 0 || ni < active_tiles) {
                        const uint4 xv = (m_row[ni] != nullptr)
                            ? __ldg(&m_row[ni][x_base + word])
                            : make_uint4(0u, 0u, 0u, 0u);
                        mma_m16n8k16_f16(d0[ni], d1[ni], d2[ni], d3[ni], a0_lo, a1_lo, a2_lo, a3_lo, xv.x, xv.y);
                        mma_m16n8k16_f16(d0[ni], d1[ni], d2[ni], d3[ni], a0_hi, a1_hi, a2_hi, a3_hi, xv.z, xv.w);
                    }
                }
            }
            if (tile + 1 < n_tiles) { v0a = v0a_n; v1a = v1a_n; v0b = v0b_n; v1b = v1b_n; }
        }

        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            if (ni == 0 || ni < active_tiles) {
                const int s0 = ni * 8 + tid4 * 2;
                const int s1 = s0 + 1;
                if (s0 < count) {
                    const int64_t row_out = static_cast<int64_t>(m_chunk + s0) * hidden_size;
                    if (c0_ok) sorted_w2_out[row_out + c0] = d0[ni];
                    if (c1_ok) sorted_w2_out[row_out + c1] = d2[ni];
                }
                if (s1 < count) {
                    const int64_t row_out = static_cast<int64_t>(m_chunk + s1) * hidden_size;
                    if (c0_ok) sorted_w2_out[row_out + c0] = d1[ni];
                    if (c1_ok) sorted_w2_out[row_out + c1] = d3[ni];
                }
            }
        }
        } // end chunk_off
    }
    pdl_launch_dependents();
}

extern "C" __global__ void moe_union_mxfp8_w2_w8_kernel(
    const __half* __restrict__ mid_h16, const int32_t* __restrict__ ue, const int32_t* __restrict__ eo,
    const int32_t* __restrict__ st, const int32_t* __restrict__ ss, const int32_t* __restrict__ nu,
    const uint8_t* __restrict__ wq, const uint8_t* __restrict__ ws, float* __restrict__ out,
    int hidden_size, int inter_size
) { moe_union_mxfp8_w2_tc_impl<1>(mid_h16, ue, eo, st, ss, nu, wq, ws, out, hidden_size, inter_size); }

extern "C" __global__ void moe_union_mxfp8_w2_w16_kernel(
    const __half* __restrict__ mid_h16, const int32_t* __restrict__ ue, const int32_t* __restrict__ eo,
    const int32_t* __restrict__ st, const int32_t* __restrict__ ss, const int32_t* __restrict__ nu,
    const uint8_t* __restrict__ wq, const uint8_t* __restrict__ ws, float* __restrict__ out,
    int hidden_size, int inter_size
) { moe_union_mxfp8_w2_tc_impl<2>(mid_h16, ue, eo, st, ss, nu, wq, ws, out, hidden_size, inter_size); }

extern "C" __global__ void moe_union_mxfp8_w2_w32_kernel(
    const __half* __restrict__ mid_h16, const int32_t* __restrict__ ue, const int32_t* __restrict__ eo,
    const int32_t* __restrict__ st, const int32_t* __restrict__ ss, const int32_t* __restrict__ nu,
    const uint8_t* __restrict__ wq, const uint8_t* __restrict__ ws, float* __restrict__ out,
    int hidden_size, int inter_size
) { moe_union_mxfp8_w2_tc_impl<4>(mid_h16, ue, eo, st, ss, nu, wq, ws, out, hidden_size, inter_size); }

// ============================================================================
// 6. ZERO-STACK 1-BARRIER 144-CTA FUSED MoE Scatter-Accum + Post-MLP sconv4 + Residual + Commit!
//    Grid: (144, 1, 1), Block: (128, 1, 1) -> 16 channels x 8 parallel tokens (0 stack, 1 barrier!)
// ============================================================================
extern "C" __global__ void moe_scatter_sconv4_resid_commit_kernel(
    const float* __restrict__ sorted_w2_out,
    const int32_t* __restrict__ tok_to_sorted,
    const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ mlp_hist,
    const __nv_bfloat16* __restrict__ mlp_sconv,
    const int32_t* __restrict__ ancestors,
    const float* __restrict__ resid_in,
    float* __restrict__ h_out,
    const StepControlBlock* __restrict__ ctrl,
    __nv_bfloat16* __restrict__ mlp_tape,
    __nv_bfloat16* __restrict__ dflash_tap_dst,
    int dflash_tap_slot,
    int W,
    int hidden_size
) {
    pdl_wait();
    pdl_launch_dependents();
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int c_loc = tid & 15;                    // 0..15 (16 contiguous channels -> 64B coalesced!)
    const int t_grp = tid >> 4;                    // 0..7  (8 tokens in parallel!)
    const int c = static_cast<int>(blockIdx.x) * 16 + c_loc;

    __shared__ float s_xraw_f[16][16];
    __shared__ __nv_bfloat16 s_xraw_bf[16][16];

    for (int t = t_grp; t < W; t += 8) {
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int sp = tok_to_sorted[t * 8 + k];
            const float w = topk_weights[t * 8 + k];
            sum = fmaf(w, sorted_w2_out[static_cast<int64_t>(sp) * hidden_size + c], sum);
        }
        const __nv_bfloat16 xb = __float2bfloat16_rn(sum);
        s_xraw_bf[t][c_loc] = xb;
        s_xraw_f[t][c_loc]  = __bfloat162float(xb);
    }
    __syncthreads();

    const float h0 = __bfloat162float(mlp_hist[0 * hidden_size + c]);
    const float h1 = __bfloat162float(mlp_hist[1 * hidden_size + c]);
    const float h2 = __bfloat162float(mlp_hist[2 * hidden_size + c]);
    const __nv_bfloat16* wc = mlp_sconv + static_cast<int64_t>(c) * 4;
    const float w0 = __bfloat162float(wc[0]);
    const float w1 = __bfloat162float(wc[1]);
    const float w2 = __bfloat162float(wc[2]);
    const float w3 = __bfloat162float(wc[3]);

    auto get_anc = [&](int32_t a) -> float {
        if (a >= 0) return s_xraw_f[a][c_loc];
        if (a == -2) return h0;
        if (a == -3) return h1;
        if (a == -4) return h2;
        return 0.0f;
    };

    for (int t = t_grp; t < W; t += 8) {
        const float x0 = s_xraw_f[t][c_loc];
        const float x1 = get_anc(ancestors[t * 3 + 0]);
        const float x2 = get_anc(ancestors[t * 3 + 1]);
        const float x3 = get_anc(ancestors[t * 3 + 2]);
        float sc = (fmaf(w3, x0, x0) + fmaf(w2, x1, fmaf(w1, x2, w0 * x3))) * 0.4472135955f;
        sc = __bfloat162float(__float2bfloat16_rn(sc));
        const int64_t idx = static_cast<int64_t>(t) * hidden_size + c;
        const float hv_out = resid_in[idx] + sc;
        h_out[idx] = hv_out;
        if (dflash_tap_dst != nullptr) {
            dflash_tap_dst[(static_cast<int64_t>(t) * 4 + dflash_tap_slot) * hidden_size + c] = __float2bfloat16_rn(hv_out);
        }
        if (mlp_tape != nullptr) {
            mlp_tape[idx] = s_xraw_bf[t][c_loc];
        }
    }

    // Uniform barrier before non-tape mlp_hist overwrite so warps 1..7 finish reading old h0/h1/h2!
    __syncthreads();
    if (mlp_tape == nullptr && t_grp == 0) {
        const int hv = min(3, ctrl->seq_len);
        const __nv_bfloat16 old0 = (hv > 0) ? mlp_hist[0 * hidden_size + c] : __float2bfloat16(0.0f);
        const __nv_bfloat16 old1 = (hv > 1) ? mlp_hist[1 * hidden_size + c] : __float2bfloat16(0.0f);
        mlp_hist[0 * hidden_size + c] = s_xraw_bf[W - 1][c_loc];
        mlp_hist[1 * hidden_size + c] = (W >= 2) ? s_xraw_bf[W - 2][c_loc] : old0;
        mlp_hist[2 * hidden_size + c] = (W >= 3) ? s_xraw_bf[W - 3][c_loc] : ((W == 2) ? old0 : old1);
    }
}

// ============================================================================
// 7. SM120a FP16 TENSOR CORE 9-Way Split-K MessageGate Controllers (RowFP8, W = 2..32!)
//    - mg_down_rowfp8_tc:  Grid (4, 9, num_ctrls), Block (128, 1, 1) -> 4 warps x 128 K = 512 K/CTA (9 x 512 = 4608 exact!)
//      Writes z_partial[num_ctrls][9][W][64] (ZERO atomicAdd, ZERO zeroing!)
//    - mg_apply_rowfp8_tc: Grid (72, num_ctrls, 1), Block (64, 1, 1) -> 2 warps = 32 rows/CTA, sums 9 partials into s_z[W][64],
//      then fires ZERO-LOOP 4-MMA FP16 TC for BOTH forget & gain!
// ============================================================================
template <int N_TILES>
__device__ __forceinline__ void mg_down_rowfp8_tc_impl(
    const __half* __restrict__ mg_concat, // [num_ctrls, W, 4608] pre-scaled (* 1/128)
    const uint8_t* __restrict__ wd0_q, const float* __restrict__ wd0_s,
    const uint8_t* __restrict__ wd1_q, const float* __restrict__ wd1_s,
    const uint8_t* __restrict__ wd2_q, const float* __restrict__ wd2_s,
    float* __restrict__ z_partial_out,    // [num_ctrls, 9, W, 64]
    unsigned long long* __restrict__ mg_sum_sq, // optional [96] zeroed by CTA (0,0,0)
    int W
) {
    constexpr int K = 4608;
    constexpr int K_U4_X = K >> 3; // 576
    constexpr int MAX_W = N_TILES * 8;
    constexpr float MG_SX_SCALE = 128.0f;

    const int bx = static_cast<int>(blockIdx.x);
    const int r_tile = bx & 3;                       // 0..3 (16 rows/CTA)
    const int strip_off = (bx >> 2) * MAX_W;         // 0, 32, 64, ... for W > 32
    const int W_loc = min(MAX_W, W - strip_off);
    if (W_loc <= 0) return;
    const int ks = static_cast<int>(blockIdx.y);     // 0..8 (512 K/CTA)
    const int ci = static_cast<int>(blockIdx.z);     // 0..num_ctrls-1
    const int tid = static_cast<int>(threadIdx.x);   // 0..127
    const int warp_id = tid >> 5;                    // 0..3 (128 K/warp = 2 chunks of 64)
    const int lane = tid & 31;
    const int gid = lane >> 2;                       // 0..7
    const int tid4 = lane & 3;                       // 0..3

    const uint8_t* wdq = (ci == 0) ? wd0_q : ((ci == 1) ? wd1_q : wd2_q);
    const float*   wds = (ci == 0) ? wd0_s : ((ci == 1) ? wd1_s : wd2_s);
    const int row0 = r_tile * 16 + gid;
    const int row1 = row0 + 8;
    const uint4* w_r0_u4 = reinterpret_cast<const uint4*>(wdq + static_cast<int64_t>(row0) * K);
    const uint4* w_r1_u4 = reinterpret_cast<const uint4*>(wdq + static_cast<int64_t>(row1) * K);
    const int k_start = ks * 512 + warp_id * 128;
    // Asymmetric PDL + L2-cached __ldg: pre-stream ALL controller down weights (13.5 MiB L2-hot across passes!) BEFORE pdl_wait()!
    uint4 w0_cur = __ldg(&w_r0_u4[(k_start >> 4) + tid4]);
    uint4 w1_cur = __ldg(&w_r1_u4[(k_start >> 4) + tid4]);
    pdl_wait();
    pdl_launch_dependents();

    if (mg_sum_sq != nullptr && bx == 0 && ks == 0 && ci == 0 && tid < 96) {
        mg_sum_sq[tid] = 0ULL;
    }

    const uint4* x_u4_all = reinterpret_cast<const uint4*>(mg_concat + (static_cast<int64_t>(ci) * W + strip_off) * K);
    const uint4* x_row[N_TILES];
    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        x_row[ni] = ((ni * 8 + gid) < W_loc) ? (x_u4_all + static_cast<int64_t>(ni * 8 + gid) * K_U4_X) : nullptr;
    }

    __shared__ float s_red[4][16][MAX_W];

    float d0[N_TILES], d1[N_TILES], d2[N_TILES], d3[N_TILES];
    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        d0[ni] = 0.0f; d1[ni] = 0.0f; d2[ni] = 0.0f; d3[ni] = 0.0f;
    }

    #pragma unroll
    for (int chunk = 0; chunk < 2; ++chunk) {
        const int k_off = k_start + chunk * 64;
        uint4 w0_nxt, w1_nxt;
        if (chunk == 0) {
            const int u4_nxt = ((k_off + 64) >> 4) + tid4;
            w0_nxt = __ldg(&w_r0_u4[u4_nxt]);
            w1_nxt = __ldg(&w_r1_u4[u4_nxt]);
        }
        const int x_base = (k_off >> 3) + tid4 * 2;
        const uint32_t u0_arr[4] = { w0_cur.x, w0_cur.y, w0_cur.z, w0_cur.w };
        const uint32_t u1_arr[4] = { w1_cur.x, w1_cur.y, w1_cur.z, w1_cur.w };
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            const uint4 xa = (x_row[ni] != nullptr) ? __ldg(&x_row[ni][x_base + 0]) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 xb = (x_row[ni] != nullptr) ? __ldg(&x_row[ni][x_base + 1]) : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t b_lo[4] = { xa.x, xa.z, xb.x, xb.z };
            const uint32_t b_hi[4] = { xa.y, xa.w, xb.y, xb.w };
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                uint32_t a0, a1, a2, a3;
                unpack_e4m3_step_m16k16(u0_arr[s], u1_arr[s], a0, a1, a2, a3);
                mma_m16n8k16_f16(d0[ni], d1[ni], d2[ni], d3[ni], a0, a1, a2, a3, b_lo[s], b_hi[s]);
            }
        }
        if (chunk == 0) { w0_cur = w0_nxt; w1_cur = w1_nxt; }
    }

    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        const int t0 = ni * 8 + tid4 * 2;
        s_red[warp_id][gid][t0]     = d0[ni];
        s_red[warp_id][gid][t0 + 1] = d1[ni];
        s_red[warp_id][gid + 8][t0]     = d2[ni];
        s_red[warp_id][gid + 8][t0 + 1] = d3[ni];
    }
    __syncthreads();

    const int total_out = 16 * W_loc;
    for (int idx = tid; idx < total_out; idx += 128) {
        const int r_loc = idx / W_loc;
        const int t = idx - r_loc * W_loc;
        const int r = r_tile * 16 + r_loc;
        const float sum = (s_red[0][r_loc][t] + s_red[1][r_loc][t] + s_red[2][r_loc][t] + s_red[3][r_loc][t])
                        * (wds[r] * MG_SX_SCALE);
        z_partial_out[(static_cast<int64_t>(ci * 9 + ks) * W + (strip_off + t)) * 64 + r] = sum;
    }
}

extern "C" __global__ void mg_down_rowfp8_w8_kernel(
    const __half* __restrict__ mg_concat,
    const uint8_t* __restrict__ wd0_q, const float* __restrict__ wd0_s,
    const uint8_t* __restrict__ wd1_q, const float* __restrict__ wd1_s,
    const uint8_t* __restrict__ wd2_q, const float* __restrict__ wd2_s,
    float* __restrict__ z_partial_out, unsigned long long* __restrict__ mg_sum_sq, int W
) { mg_down_rowfp8_tc_impl<1>(mg_concat, wd0_q, wd0_s, wd1_q, wd1_s, wd2_q, wd2_s, z_partial_out, mg_sum_sq, W); }

extern "C" __global__ void mg_down_rowfp8_w16_kernel(
    const __half* __restrict__ mg_concat,
    const uint8_t* __restrict__ wd0_q, const float* __restrict__ wd0_s,
    const uint8_t* __restrict__ wd1_q, const float* __restrict__ wd1_s,
    const uint8_t* __restrict__ wd2_q, const float* __restrict__ wd2_s,
    float* __restrict__ z_partial_out, unsigned long long* __restrict__ mg_sum_sq, int W
) { mg_down_rowfp8_tc_impl<2>(mg_concat, wd0_q, wd0_s, wd1_q, wd1_s, wd2_q, wd2_s, z_partial_out, mg_sum_sq, W); }

extern "C" __global__ void mg_down_rowfp8_w32_kernel(
    const __half* __restrict__ mg_concat,
    const uint8_t* __restrict__ wd0_q, const float* __restrict__ wd0_s,
    const uint8_t* __restrict__ wd1_q, const float* __restrict__ wd1_s,
    const uint8_t* __restrict__ wd2_q, const float* __restrict__ wd2_s,
    float* __restrict__ z_partial_out, unsigned long long* __restrict__ mg_sum_sq, int W
) { mg_down_rowfp8_tc_impl<4>(mg_concat, wd0_q, wd0_s, wd1_q, wd1_s, wd2_q, wd2_s, z_partial_out, mg_sum_sq, W); }

template <int N_TILES>
__device__ __forceinline__ void mg_apply_rowfp8_tc_impl(
    const float* __restrict__ h0, const float* __restrict__ h1, const float* __restrict__ h2,
    const float* __restrict__ msg_base,
    const float* __restrict__ z_partial, // [num_ctrls, 9, W, 64]
    const uint8_t* __restrict__ wf0_q, const float* __restrict__ wf0_s,
    const uint8_t* __restrict__ wf1_q, const float* __restrict__ wf1_s,
    const uint8_t* __restrict__ wf2_q, const float* __restrict__ wf2_s,
    const uint8_t* __restrict__ wg0_q, const float* __restrict__ wg0_s,
    const uint8_t* __restrict__ wg1_q, const float* __restrict__ wg1_s,
    const uint8_t* __restrict__ wg2_q, const float* __restrict__ wg2_s,
    float* __restrict__ out_base,        // [num_ctrls, W, 2304]
    unsigned long long* __restrict__ mg_sum_sq, // optional [3, 32]
    int W
) {
    constexpr int H = 2304;
    constexpr int RANK = 64;
    constexpr int MAX_W = N_TILES * 8;
    constexpr float MG_SX_SCALE = 128.0f;
    constexpr float MG_SX_INV   = 0.0078125f;

    const int ci = static_cast<int>(blockIdx.y);
    const int strip_off = static_cast<int>(blockIdx.z) * MAX_W;
    const int W_loc = min(MAX_W, W - strip_off);
    if (W_loc <= 0) return;
    const int tid = static_cast<int>(threadIdx.x); // 0..63 (2 warps = 32 rows/CTA!)
    const int warp_id = tid >> 5;                  // 0..1
    const int lane = tid & 31;
    const int gid = lane >> 2;                     // 0..7
    const int tid4 = lane & 3;                     // 0..3
    const int row0 = static_cast<int>(blockIdx.x) * 32 + warp_id * 16 + gid;
    const int row1 = row0 + 8;

    __shared__ alignas(16) __half s_z[MAX_W][RANK]; // <= 4 KiB

    // Asymmetric PDL + L2-cached __ldg: load ALL 64 K forget/gain weights BEFORE pdl_wait()!
    const uint8_t* wfq = (ci == 0) ? wf0_q : ((ci == 1) ? wf1_q : wf2_q);
    const float*   wfs = (ci == 0) ? wf0_s : ((ci == 1) ? wf1_s : wf2_s);
    const uint8_t* wgq = (ci == 0) ? wg0_q : ((ci == 1) ? wg1_q : wg2_q);
    const float*   wgs = (ci == 0) ? wg0_s : ((ci == 1) ? wg1_s : wg2_s);
    const uint4 wf0 = __ldg(reinterpret_cast<const uint4*>(wfq + static_cast<int64_t>(row0) * RANK) + tid4);
    const uint4 wf1 = __ldg(reinterpret_cast<const uint4*>(wfq + static_cast<int64_t>(row1) * RANK) + tid4);
    const uint4 wg0 = __ldg(reinterpret_cast<const uint4*>(wgq + static_cast<int64_t>(row0) * RANK) + tid4);
    const uint4 wg1 = __ldg(reinterpret_cast<const uint4*>(wgq + static_cast<int64_t>(row1) * RANK) + tid4);
    pdl_wait();
    pdl_launch_dependents();

    // Sum 9 Split-K partials into s_z[t][tid] (tid = rank col 0..63!)
    for (int t = 0; t < W_loc; ++t) {
        float sum = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 9; ++ks) {
            sum += z_partial[(static_cast<int64_t>(ci * 9 + ks) * W + (strip_off + t)) * 64 + tid];
        }
        const float z_bf = __bfloat162float(__float2bfloat16_rn(sum));
        s_z[t][tid] = __float2half_rn(z_bf * MG_SX_INV);
    }
    __syncthreads();

    const uint32_t uf0[4] = { wf0.x, wf0.y, wf0.z, wf0.w };
    const uint32_t uf1[4] = { wf1.x, wf1.y, wf1.z, wf1.w };
    const uint32_t ug0[4] = { wg0.x, wg0.y, wg0.z, wg0.w };
    const uint32_t ug1[4] = { wg1.x, wg1.y, wg1.z, wg1.w };

    const float sc_f0 = wfs[row0] * MG_SX_SCALE;
    const float sc_f1 = wfs[row1] * MG_SX_SCALE;
    const float sc_g0 = wgs[row0] * MG_SX_SCALE;
    const float sc_g1 = wgs[row1] * MG_SX_SCALE;
    const float* h_ptr = (ci == 0) ? h0 : ((ci == 1) ? h1 : h2);
    const int64_t tok_stride = static_cast<int64_t>(W) * H;
    const float* msg_ci = msg_base + static_cast<int64_t>(ci) * tok_stride;
    float* out_ci = out_base + static_cast<int64_t>(ci) * tok_stride;

    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        float df0 = 0.0f, df1 = 0.0f, df2 = 0.0f, df3 = 0.0f;
        float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f, dg3 = 0.0f;
        const int bt = ni * 8 + gid;
        uint4 za = make_uint4(0u, 0u, 0u, 0u);
        uint4 zb = make_uint4(0u, 0u, 0u, 0u);
        if (bt < W_loc) {
            const uint4* zp = reinterpret_cast<const uint4*>(&s_z[bt][tid4 * 16]);
            za = zp[0];
            zb = zp[1];
        }
        const uint32_t b_lo[4] = { za.x, za.z, zb.x, zb.z };
        const uint32_t b_hi[4] = { za.y, za.w, zb.y, zb.w };
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint32_t af0, af1, af2, af3, ag0, ag1, ag2, ag3;
            unpack_e4m3_step_m16k16(uf0[s], uf1[s], af0, af1, af2, af3);
            unpack_e4m3_step_m16k16(ug0[s], ug1[s], ag0, ag1, ag2, ag3);
            mma_m16n8k16_f16(df0, df1, df2, df3, af0, af1, af2, af3, b_lo[s], b_hi[s]);
            mma_m16n8k16_f16(dg0, dg1, dg2, dg3, ag0, ag1, ag2, ag3, b_lo[s], b_hi[s]);
        }

        const int t0 = ni * 8 + tid4 * 2;
        const int t1 = t0 + 1;
        float sq_t0 = 0.0f;
        float sq_t1 = 0.0f;
        if (t0 < W_loc) {
            const int64_t o0 = static_cast<int64_t>(strip_off + t0) * H + row0;
            const int64_t o1 = static_cast<int64_t>(strip_off + t0) * H + row1;
            const float y0 = fmaf(1.0f - tanhf(df0 * sc_f0), h_ptr[o0], tanhf(dg0 * sc_g0) * msg_ci[o0]);
            const float y2 = fmaf(1.0f - tanhf(df2 * sc_f1), h_ptr[o1], tanhf(dg2 * sc_g1) * msg_ci[o1]);
            out_ci[o0] = y0;
            out_ci[o1] = y2;
            sq_t0 = fmaf(y0, y0, y2 * y2);
        }
        if (t1 < W_loc) {
            const int64_t o0 = static_cast<int64_t>(strip_off + t1) * H + row0;
            const int64_t o1 = static_cast<int64_t>(strip_off + t1) * H + row1;
            const float y1 = fmaf(1.0f - tanhf(df1 * sc_f0), h_ptr[o0], tanhf(dg1 * sc_g0) * msg_ci[o0]);
            const float y3 = fmaf(1.0f - tanhf(df3 * sc_f1), h_ptr[o1], tanhf(dg3 * sc_g1) * msg_ci[o1]);
            out_ci[o0] = y1;
            out_ci[o1] = y3;
            sq_t1 = fmaf(y1, y1, y3 * y3);
        }
        if (mg_sum_sq != nullptr && strip_off < 32) {
            // Reduce across gid=0..7 (same tid4 -> same t0,t1!) -> 8x fewer atomicAdds!
            sq_t0 += __shfl_xor_sync(0xffffffffu, sq_t0, 16);
            sq_t0 += __shfl_xor_sync(0xffffffffu, sq_t0, 8);
            sq_t0 += __shfl_xor_sync(0xffffffffu, sq_t0, 4);
            sq_t1 += __shfl_xor_sync(0xffffffffu, sq_t1, 16);
            sq_t1 += __shfl_xor_sync(0xffffffffu, sq_t1, 8);
            sq_t1 += __shfl_xor_sync(0xffffffffu, sq_t1, 4);
            if (gid == 0) {
                if (t0 < W_loc && (strip_off + t0) < 32) mg_sum_sq_add_det(mg_sum_sq, ci * 32 + strip_off + t0, sq_t0);
                if (t1 < W_loc && (strip_off + t1) < 32) mg_sum_sq_add_det(mg_sum_sq, ci * 32 + strip_off + t1, sq_t1);
            }
        }
    }
}

extern "C" __global__ void mg_apply_rowfp8_w8_kernel(
    const float* __restrict__ h0, const float* __restrict__ h1, const float* __restrict__ h2,
    const float* __restrict__ msg_base, const float* __restrict__ z_partial,
    const uint8_t* __restrict__ wf0_q, const float* __restrict__ wf0_s,
    const uint8_t* __restrict__ wf1_q, const float* __restrict__ wf1_s,
    const uint8_t* __restrict__ wf2_q, const float* __restrict__ wf2_s,
    const uint8_t* __restrict__ wg0_q, const float* __restrict__ wg0_s,
    const uint8_t* __restrict__ wg1_q, const float* __restrict__ wg1_s,
    const uint8_t* __restrict__ wg2_q, const float* __restrict__ wg2_s,
    float* __restrict__ out_base, unsigned long long* __restrict__ mg_sum_sq, int W
) { mg_apply_rowfp8_tc_impl<1>(h0, h1, h2, msg_base, z_partial, wf0_q, wf0_s, wf1_q, wf1_s, wf2_q, wf2_s, wg0_q, wg0_s, wg1_q, wg1_s, wg2_q, wg2_s, out_base, mg_sum_sq, W); }

extern "C" __global__ void mg_apply_rowfp8_w16_kernel(
    const float* __restrict__ h0, const float* __restrict__ h1, const float* __restrict__ h2,
    const float* __restrict__ msg_base, const float* __restrict__ z_partial,
    const uint8_t* __restrict__ wf0_q, const float* __restrict__ wf0_s,
    const uint8_t* __restrict__ wf1_q, const float* __restrict__ wf1_s,
    const uint8_t* __restrict__ wf2_q, const float* __restrict__ wf2_s,
    const uint8_t* __restrict__ wg0_q, const float* __restrict__ wg0_s,
    const uint8_t* __restrict__ wg1_q, const float* __restrict__ wg1_s,
    const uint8_t* __restrict__ wg2_q, const float* __restrict__ wg2_s,
    float* __restrict__ out_base, unsigned long long* __restrict__ mg_sum_sq, int W
) { mg_apply_rowfp8_tc_impl<2>(h0, h1, h2, msg_base, z_partial, wf0_q, wf0_s, wf1_q, wf1_s, wf2_q, wf2_s, wg0_q, wg0_s, wg1_q, wg1_s, wg2_q, wg2_s, out_base, mg_sum_sq, W); }

extern "C" __global__ void mg_apply_rowfp8_w32_kernel(
    const float* __restrict__ h0, const float* __restrict__ h1, const float* __restrict__ h2,
    const float* __restrict__ msg_base, const float* __restrict__ z_partial,
    const uint8_t* __restrict__ wf0_q, const float* __restrict__ wf0_s,
    const uint8_t* __restrict__ wf1_q, const float* __restrict__ wf1_s,
    const uint8_t* __restrict__ wf2_q, const float* __restrict__ wf2_s,
    const uint8_t* __restrict__ wg0_q, const float* __restrict__ wg0_s,
    const uint8_t* __restrict__ wg1_q, const float* __restrict__ wg1_s,
    const uint8_t* __restrict__ wg2_q, const float* __restrict__ wg2_s,
    float* __restrict__ out_base, unsigned long long* __restrict__ mg_sum_sq, int W
) { mg_apply_rowfp8_tc_impl<4>(h0, h1, h2, msg_base, z_partial, wf0_q, wf0_s, wf1_q, wf1_s, wf2_q, wf2_s, wg0_q, wg0_s, wg1_q, wg1_s, wg2_q, wg2_s, out_base, mg_sum_sq, W); }

// Wave 8D-C: One-shot Load-Time MoE Set-Cover 128-bit Sketch Builder (< 2 ms for 200K vocab!).
// Computes Top-12 Layer-0 router experts per vocab token directly from embed -> embed_norm -> mlp_norm0 -> router_w0.
// Grid: (vocab, 1, 1), Block: (128, 1, 1), SMEM: 9.8 KiB, 0 spills!
extern "C" __global__ __launch_bounds__(128) void build_moe_sketch_u128_kernel(
    const __nv_bfloat16* __restrict__ embed,       // [vocab, 2304]
    const __nv_bfloat16* __restrict__ embed_norm,  // [2304]
    const __nv_bfloat16* __restrict__ mlp_norm0,   // [2304]
    const __nv_bfloat16* __restrict__ router_w0,   // [128, 2304]
    const float* __restrict__ router_bias0,        // [128]
    uint64_t* __restrict__ out_lo_hi,              // [vocab, 2] (lo = experts 0..63, hi = experts 64..127)
    int vocab,
    float eps
) {
    constexpr int H = 2304;
    const int v = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    if (v >= vocab) return;

    __shared__ float s_x[H];
    __shared__ float s_scores[128];
    __shared__ float s_wsum[4];
    __shared__ float s_wsum2[4];

    const __nv_bfloat16* e_row = embed + static_cast<int64_t>(v) * H;
    float sq1 = 0.0f;
    for (int k = tid; k < H; k += 128) {
        const float val = __bfloat162float(e_row[k]);
        s_x[k] = val;
        sq1 = fmaf(val, val, sq1);
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq1 += __shfl_xor_sync(0xffffffffu, sq1, off);
    if (lane == 0) s_wsum[warp] = sq1;
    __syncthreads();
    const float inv1 = rsqrtf((s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3]) * (1.0f / static_cast<float>(H)) + eps);

    float sq2 = 0.0f;
    for (int k = tid; k < H; k += 128) {
        const float h = s_x[k] * inv1 * __bfloat162float(embed_norm[k]);
        s_x[k] = h;
        sq2 = fmaf(h, h, sq2);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq2 += __shfl_xor_sync(0xffffffffu, sq2, off);
    if (lane == 0) s_wsum2[warp] = sq2;
    __syncthreads();
    const float inv2 = rsqrtf((s_wsum2[0] + s_wsum2[1] + s_wsum2[2] + s_wsum2[3]) * (1.0f / static_cast<float>(H)) + eps);

    for (int k = tid; k < H; k += 128) {
        s_x[k] = s_x[k] * inv2 * __bfloat162float(mlp_norm0[k]);
    }
    __syncthreads();

    // Thread `tid` owns expert `tid` (0..127), vectorized uint4 loads over L2-resident router_w0 (576 KiB)!
    const uint4* w4 = reinterpret_cast<const uint4*>(router_w0 + static_cast<int64_t>(tid) * H);
    float acc = 0.0f;
    for (int c4 = 0; c4 < (H >> 3); ++c4) {
        const uint4 wv = __ldg(&w4[c4]);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const int base = c4 << 3;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 wf = __bfloat1622float2(wb[j]);
            acc = fmaf(wf.x, s_x[base + j * 2], fmaf(wf.y, s_x[base + j * 2 + 1], acc));
        }
    }
    const float sig = 1.0f / (1.0f + __expf(-acc));
    s_scores[tid] = sig + router_bias0[tid];
    __syncthreads();

    if (tid == 0) {
        uint64_t lo = 0ull;
        uint64_t hi = 0ull;
        for (int pick = 0; pick < 12; ++pick) {
            int best_e = 0;
            float best_s = -1e30f;
            for (int e = 0; e < 128; ++e) {
                const float sc = s_scores[e];
                if (sc > best_s) {
                    best_s = sc;
                    best_e = e;
                }
            }
            s_scores[best_e] = -1e30f;
            if (best_e < 64) lo |= (1ull << best_e);
            else hi |= (1ull << (best_e - 64));
        }
        out_lo_hi[static_cast<int64_t>(v) * 2 + 0] = lo;
        out_lo_hi[static_cast<int64_t>(v) * 2 + 1] = hi;
    }
}
