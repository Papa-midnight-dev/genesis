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

namespace {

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

struct alignas(32) u32x8 {
    uint4 lo;
    uint4 hi;
};

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

// Blackwell SM120a 256-bit evict-first load (LDG.E.EF.EFL2.256) for cold MXFP8 experts (L20..23).
__device__ __forceinline__ u32x8 ld256_evict(const void* ptr) {
    uint64_t a, b, c, d;
#if __CUDA_ARCH__ >= 1000
    asm volatile("ld.global.nc.L1::evict_first.L2::evict_first.v4.u64 {%0, %1, %2, %3}, [%4];\n"
                 : "=l"(a), "=l"(b), "=l"(c), "=l"(d)
                 : "l"(ptr));
#else
    const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
    return u32x8{ld_cs_u4(p4), ld_cs_u4(p4 + 1)};
#endif
    u32x8 out;
    out.lo.x = static_cast<uint32_t>(a);
    out.lo.y = static_cast<uint32_t>(a >> 32);
    out.lo.z = static_cast<uint32_t>(b);
    out.lo.w = static_cast<uint32_t>(b >> 32);
    out.hi.x = static_cast<uint32_t>(c);
    out.hi.y = static_cast<uint32_t>(c >> 32);
    out.hi.z = static_cast<uint32_t>(d);
    out.hi.w = static_cast<uint32_t>(d >> 32);
    return out;
}

__device__ __forceinline__ void mg_sum_sq_add_det(unsigned long long* u64_buf, int idx, float val) {
    if (!isfinite(val)) {
        atomicOr(&u64_buf[idx], 1ULL << 63);
        return;
    }
    const double scaled = static_cast<double>(val) * 1048576.0;
    if (!isfinite(scaled) || scaled < 0.0 || scaled >= 4.5e18) {
        atomicOr(&u64_buf[idx], 1ULL << 63);
        return;
    }
    const unsigned long long q = static_cast<unsigned long long>(llround(scaled));
    atomicAdd(&u64_buf[idx], q);
}

__device__ __forceinline__ float mg_sum_sq_read_det(const unsigned long long* u64_buf, int idx) {
    const unsigned long long raw = u64_buf[idx];
    if ((raw & (1ULL << 63)) != 0ULL) return NAN;
    return static_cast<float>(static_cast<double>(raw) * (1.0 / 1048576.0));
}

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

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
    }
    return val;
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

__device__ __forceinline__ float dot16_e2m1_h2(uint32_t lo_u32, uint32_t hi_u32, const __half2* __restrict__ sx8) {
    __half2 w0, w1, acc0, acc1;
    e2m1x4_to_f16x2x2(static_cast<uint16_t>(lo_u32),       w0, w1);
    acc0 = __hmul2(w0, sx8[0]);
    acc1 = __hmul2(w1, sx8[1]);
    e2m1x4_to_f16x2x2(static_cast<uint16_t>(lo_u32 >> 16), w0, w1);
    acc0 = __hfma2(w0, sx8[2], acc0);
    acc1 = __hfma2(w1, sx8[3], acc1);
    e2m1x4_to_f16x2x2(static_cast<uint16_t>(hi_u32),       w0, w1);
    acc0 = __hfma2(w0, sx8[4], acc0);
    acc1 = __hfma2(w1, sx8[5], acc1);
    e2m1x4_to_f16x2x2(static_cast<uint16_t>(hi_u32 >> 16), w0, w1);
    acc0 = __hfma2(w0, sx8[6], acc0);
    acc1 = __hfma2(w1, sx8[7], acc1);
    acc0 = __hadd2(acc0, acc1);
    return __low2float(acc0) + __high2float(acc0);
}

__device__ __forceinline__ void dot16_e4m3_h2_acc(const uint4 u, const __half2* __restrict__ sx8, __half2& a0, __half2& a1) {
    a0 = __hfma2(e4m3x2_to_f16x2(u.x),       sx8[0], a0);
    a1 = __hfma2(e4m3x2_to_f16x2(u.x >> 16), sx8[1], a1);
    a0 = __hfma2(e4m3x2_to_f16x2(u.y),       sx8[2], a0);
    a1 = __hfma2(e4m3x2_to_f16x2(u.y >> 16), sx8[3], a1);
    a0 = __hfma2(e4m3x2_to_f16x2(u.z),       sx8[4], a0);
    a1 = __hfma2(e4m3x2_to_f16x2(u.z >> 16), sx8[5], a1);
    a0 = __hfma2(e4m3x2_to_f16x2(u.w),       sx8[6], a0);
    a1 = __hfma2(e4m3x2_to_f16x2(u.w >> 16), sx8[7], a1);
}

__device__ __forceinline__ float dot16_e4m3_h2_u4(const uint4 u, const uint4 x0, const uint4 x1) {
    const __half2* h0 = reinterpret_cast<const __half2*>(&x0);
    const __half2* h1 = reinterpret_cast<const __half2*>(&x1);
    __half2 a0 = __hmul2(e4m3x2_to_f16x2(u.x),       h0[0]);
    __half2 a1 = __hmul2(e4m3x2_to_f16x2(u.x >> 16), h0[1]);
    a0 = __hfma2(e4m3x2_to_f16x2(u.y),       h0[2], a0);
    a1 = __hfma2(e4m3x2_to_f16x2(u.y >> 16), h0[3], a1);
    a0 = __hfma2(e4m3x2_to_f16x2(u.z),       h1[0], a0);
    a1 = __hfma2(e4m3x2_to_f16x2(u.z >> 16), h1[1], a1);
    a0 = __hfma2(e4m3x2_to_f16x2(u.w),       h1[2], a0);
    a1 = __hfma2(e4m3x2_to_f16x2(u.w >> 16), h1[3], a1);
    a0 = __hadd2(a0, a1);
    return __low2float(a0) + __high2float(a0);
}

__device__ __forceinline__ float dot16_e4m3_h2(const uint4 u, const __half2* __restrict__ sx8) {
    __half2 a0 = __hmul2(e4m3x2_to_f16x2(u.x),       sx8[0]);
    __half2 a1 = __hmul2(e4m3x2_to_f16x2(u.x >> 16), sx8[1]);
    a0 = __hfma2(e4m3x2_to_f16x2(u.y),       sx8[2], a0);
    a1 = __hfma2(e4m3x2_to_f16x2(u.y >> 16), sx8[3], a1);
    a0 = __hfma2(e4m3x2_to_f16x2(u.z),       sx8[4], a0);
    a1 = __hfma2(e4m3x2_to_f16x2(u.z >> 16), sx8[5], a1);
    a0 = __hfma2(e4m3x2_to_f16x2(u.w),       sx8[6], a0);
    a1 = __hfma2(e4m3x2_to_f16x2(u.w >> 16), sx8[7], a1);
    a0 = __hadd2(a0, a1);
    return __low2float(a0) + __high2float(a0);
}

// Hardware 1-cycle cvt.rn.f16x2.e4m3x2 scale decode (replaces 2x software FP8 decode!)
__device__ __forceinline__ void decode_two_scales_4bit(
    uint32_t base_x4,
    const uint32_t* __restrict__ offs_u32,
    int pair_idx,
    float& s0,
    float& s1
) {
    const int blk0 = pair_idx << 1;
    const int word_idx = blk0 >> 3;
    const int sub = blk0 & 7;
    const uint32_t p = offs_u32[word_idx];
    const uint32_t word_s = (sub < 4)
        ? (base_x4 - (p & 0x0F0F0F0Fu))
        : (base_x4 - ((p >> 4) & 0x0F0F0F0Fu));
    const int shift0 = (sub & 3) * 8;
    const float2 sf = __half22float2(e4m3x2_to_f16x2(word_s >> shift0));
    s0 = sf.x;
    s1 = sf.y;
}

__device__ __forceinline__ float load_anc_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ hist,
    int32_t idx,
    int c,
    int channels
) {
    if (idx >= 0) return __bfloat162float(x[static_cast<int64_t>(idx) * channels + c]);
    if (idx <= -2 && hist != nullptr) {
        return __bfloat162float(hist[static_cast<int64_t>(-(idx + 2)) * channels + c]);
    }
    return 0.0f;
}

constexpr float FUSED_SX_INV = 0.015625f;
constexpr float FUSED_SX_SCALE = 64.0f;
constexpr float ROWFP8_SX_INV = 0.0078125f; // 1 / 128
constexpr float ROWFP8_SX_SCALE = 128.0f;

// Single-pass 576-thread (18 warps) helper: every thread owns EXACTLY 1 float4 of hidden_size=2304!
// Loads ALL <=6 states ONCE into registers (ZERO second HBM read!), parallel warp-0 reduction!
// Optional `out_h16_concat`: when non-null (W==1 message visits), also writes RMS-normalized
// BF16-rounded pre-scaled __half (* ROWFP8_SX_INV) directly into mg_concat (eliminates mg_norm_concat!).
__device__ __forceinline__ void attn_res_576_impl(
    const float* __restrict__ block_states,
    const float* __restrict__ partial_state,
    const float* __restrict__ queries,
    const __nv_bfloat16* __restrict__ nw0,
    const __nv_bfloat16* __restrict__ nw1,
    const __nv_bfloat16* __restrict__ nw2,
    float* __restrict__ out_f32,
    __nv_bfloat16* __restrict__ out_bf0,
    __nv_bfloat16* __restrict__ out_bf1,
    __nv_bfloat16* __restrict__ out_bf2,
    __half* __restrict__ out_h16_concat,
    int concat_stride,
    int dup3_concat,
    int out_prescaled_h16,
    int t,
    int W,
    int hidden_size,
    int num_blocks,
    int num_queries,
    float eps
) {
    constexpr int MAX_STATES = 6;
    constexpr int MAX_Q = 4;
    constexpr int NWARPS = 18; // 576 / 32

    const int tid = static_cast<int>(threadIdx.x); // 0..575
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n_states = num_blocks + 1;
    const int64_t tok_stride = static_cast<int64_t>(W) * hidden_size;
    const float scale = rsqrtf(static_cast<float>(hidden_size));

    __shared__ float s_wsq[MAX_STATES][NWARPS];
    __shared__ float s_wdot[MAX_Q][MAX_STATES][NWARPS];
    __shared__ float s_alpha[MAX_Q][MAX_STATES];
    __shared__ float s_osq[4][NWARPS];
    __shared__ float s_oirms[4];

    // Load ALL states ONCE into registers (ZERO second memory pass, 0 stack frame!)
    float4 sv[MAX_STATES];
    float4 qv[MAX_Q];
    #pragma unroll
    for (int m = 0; m < MAX_Q; ++m) {
        if (m < num_queries) {
            qv[m] = reinterpret_cast<const float4*>(queries + static_cast<int64_t>(m) * hidden_size)[tid];
        } else {
            qv[m] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    #pragma unroll
    for (int j = 0; j < MAX_STATES; ++j) {
        if (j < n_states) {
            const float4* sp = (j < num_blocks)
                ? reinterpret_cast<const float4*>(block_states + static_cast<int64_t>(j) * tok_stride + static_cast<int64_t>(t) * hidden_size)
                : reinterpret_cast<const float4*>(partial_state + static_cast<int64_t>(t) * hidden_size);
            const float4 v = sp[tid];
            sv[j] = v;
            const float sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
            const float wsq = warp_reduce_sum(sq);
            if (lane == 0) s_wsq[j][warp_id] = wsq;
            #pragma unroll
            for (int m = 0; m < MAX_Q; ++m) {
                if (m < num_queries) {
                    const float d = fmaf(qv[m].x, v.x, fmaf(qv[m].y, v.y, fmaf(qv[m].z, v.z, qv[m].w * v.w)));
                    const float wd = warp_reduce_sum(d);
                    if (lane == 0) s_wdot[m][j][warp_id] = wd;
                }
            }
        } else {
            sv[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    __syncthreads();

    // Fuse warp-sum + softmax into ONE barrier (each warp m < num_queries reduces s_wsq & s_wdot[m]!)
    if (warp_id < num_queries) {
        float sc[MAX_STATES];
        float irms[MAX_STATES];
        float max_v = -1e30f;
        #pragma unroll
        for (int j = 0; j < MAX_STATES; ++j) {
            if (j < n_states) {
                const float sq_tot = warp_reduce_sum((lane < NWARPS) ? s_wsq[j][lane] : 0.0f);
                const float dt_tot = warp_reduce_sum((lane < NWARPS) ? s_wdot[warp_id][j][lane] : 0.0f);
                irms[j] = rsqrtf(sq_tot / static_cast<float>(hidden_size) + eps);
                sc[j] = dt_tot * irms[j] * scale;
                max_v = fmaxf(max_v, sc[j]);
            }
        }
        if (lane == 0) {
            float sum_e = 0.0f;
            #pragma unroll
            for (int j = 0; j < MAX_STATES; ++j) {
                if (j < n_states) {
                    sc[j] = __expf(sc[j] - max_v);
                    sum_e += sc[j];
                }
            }
            const float inv_e = 1.0f / sum_e;
            #pragma unroll
            for (int j = 0; j < MAX_STATES; ++j) {
                if (j < n_states) {
                    s_alpha[warp_id][j] = sc[j] * inv_e * irms[j];
                }
            }
        }
    }
    __syncthreads();

    // Blend directly from REGISTERS `sv[j]` (ZERO second HBM/L2 read, 0 stack frame!)
    if (out_bf0 == nullptr) {
        float4 acc_m[MAX_Q];
        #pragma unroll
        for (int m = 0; m < MAX_Q; ++m) {
            if (m < num_queries) {
                float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                #pragma unroll
                for (int j = 0; j < MAX_STATES; ++j) {
                    if (j < n_states) {
                        const float a = s_alpha[m][j];
                        acc.x = fmaf(a, sv[j].x, acc.x);
                        acc.y = fmaf(a, sv[j].y, acc.y);
                        acc.z = fmaf(a, sv[j].z, acc.z);
                        acc.w = fmaf(a, sv[j].w, acc.w);
                    }
                }
                acc_m[m] = acc;
                float4* dst = reinterpret_cast<float4*>(
                    out_f32 + static_cast<int64_t>(m) * tok_stride + static_cast<int64_t>(t) * hidden_size
                );
                dst[tid] = acc;
                if (out_h16_concat != nullptr) {
                    const float sq = fmaf(acc.x, acc.x, fmaf(acc.y, acc.y, fmaf(acc.z, acc.z, acc.w * acc.w)));
                    const float wsq = warp_reduce_sum(sq);
                    if (lane == 0) s_osq[m][warp_id] = wsq;
                }
            }
        }
        if (out_h16_concat != nullptr) {
            __syncthreads();
            if (warp_id < num_queries) {
                const float v = (lane < NWARPS) ? s_osq[warp_id][lane] : 0.0f;
                const float tot = warp_reduce_sum(v);
                if (lane == 0) s_oirms[warp_id] = rsqrtf(tot / static_cast<float>(hidden_size) + eps);
            }
            __syncthreads();
            #pragma unroll
            for (int m = 0; m < MAX_Q; ++m) {
                if (m < num_queries) {
                    const float ir = s_oirms[m];
                    const float b0 = __bfloat162float(__float2bfloat16_rn(acc_m[m].x * ir));
                    const float b1 = __bfloat162float(__float2bfloat16_rn(acc_m[m].y * ir));
                    const float b2 = __bfloat162float(__float2bfloat16_rn(acc_m[m].z * ir));
                    const float b3 = __bfloat162float(__float2bfloat16_rn(acc_m[m].w * ir));
                    const __half2 h0 = __floats2half2_rn(b0 * ROWFP8_SX_INV, b1 * ROWFP8_SX_INV);
                    const __half2 h1 = __floats2half2_rn(b2 * ROWFP8_SX_INV, b3 * ROWFP8_SX_INV);
                    __half2* d0 = reinterpret_cast<__half2*>(out_h16_concat + (static_cast<int64_t>(m) * W + t) * concat_stride) + tid * 2;
                    d0[0] = h0; d0[1] = h1;
                    if (dup3_concat && m == 0) {
                        __half2* d1 = reinterpret_cast<__half2*>(out_h16_concat + (1LL * W + t) * concat_stride) + tid * 2;
                        __half2* d2 = reinterpret_cast<__half2*>(out_h16_concat + (2LL * W + t) * concat_stride) + tid * 2;
                        d1[0] = h0; d1[1] = h1;
                        d2[0] = h0; d2[1] = h1;
                    }
                }
            }
        }
    } else {
        float4 acc[3];
        #pragma unroll
        for (int m = 0; m < 3; ++m) {
            if (m < num_queries) {
                float4 a4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                #pragma unroll
                for (int j = 0; j < MAX_STATES; ++j) {
                    if (j < n_states) {
                        const float a = s_alpha[m][j];
                        a4.x = fmaf(a, sv[j].x, a4.x);
                        a4.y = fmaf(a, sv[j].y, a4.y);
                        a4.z = fmaf(a, sv[j].z, a4.z);
                        a4.w = fmaf(a, sv[j].w, a4.w);
                    }
                }
                acc[m] = a4;
                if (out_f32 != nullptr) {
                    float4* dst = reinterpret_cast<float4*>(
                        out_f32 + static_cast<int64_t>(m) * tok_stride + static_cast<int64_t>(t) * hidden_size
                    );
                    dst[tid] = a4;
                }
                const float sq = fmaf(a4.x, a4.x, fmaf(a4.y, a4.y, fmaf(a4.z, a4.z, a4.w * a4.w)));
                const float wsq = warp_reduce_sum(sq);
                if (lane == 0) s_osq[m][warp_id] = wsq;
            }
        }
        __syncthreads();
        if (warp_id < num_queries) {
            const float v = (lane < NWARPS) ? s_osq[warp_id][lane] : 0.0f;
            const float tot = warp_reduce_sum(v);
            if (lane == 0) s_oirms[warp_id] = rsqrtf(tot / static_cast<float>(hidden_size) + eps);
        }
        __syncthreads();

        const __nv_bfloat16* nws[3] = { nw0, nw1, nw2 };
        __nv_bfloat16* outs[3] = { out_bf0, out_bf1, out_bf2 };
        const int c0 = tid << 2;
        #pragma unroll
        for (int m = 0; m < 3; ++m) {
            if (m < num_queries) {
                const float ir = s_oirms[m];
                const __nv_bfloat162* wn2 = reinterpret_cast<const __nv_bfloat162*>(nws[m] + c0);
                const float2 g0 = __bfloat1622float2(wn2[0]);
                const float2 g1 = __bfloat1622float2(wn2[1]);
                if (out_prescaled_h16 != 0) {
                    const float sc_inv = (out_prescaled_h16 == 3) ? 1.0f : ((out_prescaled_h16 == 2) ? FUSED_SX_INV : ROWFP8_SX_INV);
                    const float b0 = __bfloat162float(__float2bfloat16_rn(acc[m].x * ir * g0.x));
                    const float b1 = __bfloat162float(__float2bfloat16_rn(acc[m].y * ir * g0.y));
                    const float b2 = __bfloat162float(__float2bfloat16_rn(acc[m].z * ir * g1.x));
                    const float b3 = __bfloat162float(__float2bfloat16_rn(acc[m].w * ir * g1.y));
                    __half2* dst_h2 = reinterpret_cast<__half2*>(
                        outs[m] + static_cast<int64_t>(t) * hidden_size + c0
                    );
                    dst_h2[0] = __floats2half2_rn(b0 * sc_inv, b1 * sc_inv);
                    dst_h2[1] = __floats2half2_rn(b2 * sc_inv, b3 * sc_inv);
                } else {
                    __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(
                        outs[m] + static_cast<int64_t>(t) * hidden_size + c0
                    );
                    dst2[0] = __floats2bfloat162_rn(acc[m].x * ir * g0.x, acc[m].y * ir * g0.y);
                    dst2[1] = __floats2bfloat162_rn(acc[m].z * ir * g1.x, acc[m].w * ir * g1.y);
                }
            }
        }
    }
}

__device__ __forceinline__ void router_topk8_warp0(
    const float* __restrict__ logits_buf,
    const float* __restrict__ router_b,
    int32_t* __restrict__ topk_idx,
    float* __restrict__ topk_w,
    float route_scale,
    int lane
) {
    float s0, s1, s2, s3;
    float r0, r1, r2, r3;
    const int i0 = lane;
    const int i1 = lane + 32;
    const int i2 = lane + 64;
    const int i3 = lane + 96;
    r0 = 1.0f / (1.0f + __expf(-__ldcg(&logits_buf[i0]))); s0 = r0 + router_b[i0];
    r1 = 1.0f / (1.0f + __expf(-__ldcg(&logits_buf[i1]))); s1 = r1 + router_b[i1];
    r2 = 1.0f / (1.0f + __expf(-__ldcg(&logits_buf[i2]))); s2 = r2 + router_b[i2];
    r3 = 1.0f / (1.0f + __expf(-__ldcg(&logits_buf[i3]))); s3 = r3 + router_b[i3];
    if (!isfinite(s0)) { r0 = 0.0f; s0 = -1e29f; }
    if (!isfinite(s1)) { r1 = 0.0f; s1 = -1e29f; }
    if (!isfinite(s2)) { r2 = 0.0f; s2 = -1e29f; }
    if (!isfinite(s3)) { r3 = 0.0f; s3 = -1e29f; }
    uint32_t used_mask = 0u;

    float sum_w = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float best_sc = -1e38f, best_rw = 0.0f;
        int best_id = 128;
        if ((used_mask & 1u) == 0u && (s0 > best_sc || (s0 == best_sc && i0 < best_id))) { best_sc = s0; best_rw = r0; best_id = i0; }
        if ((used_mask & 2u) == 0u && (s1 > best_sc || (s1 == best_sc && i1 < best_id))) { best_sc = s1; best_rw = r1; best_id = i1; }
        if ((used_mask & 4u) == 0u && (s2 > best_sc || (s2 == best_sc && i2 < best_id))) { best_sc = s2; best_rw = r2; best_id = i2; }
        if ((used_mask & 8u) == 0u && (s3 > best_sc || (s3 == best_sc && i3 < best_id))) { best_sc = s3; best_rw = r3; best_id = i3; }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float osc = __shfl_xor_sync(0xffffffffu, best_sc, off);
            const float orw = __shfl_xor_sync(0xffffffffu, best_rw, off);
            const int oid = __shfl_xor_sync(0xffffffffu, best_id, off);
            if (osc > best_sc || (osc == best_sc && oid < best_id)) {
                best_sc = osc; best_rw = orw; best_id = oid;
            }
        }
        if (lane == 0) {
            topk_idx[k] = best_id;
            if (topk_w != nullptr) topk_w[k] = best_rw;
            sum_w += best_rw;
        }
        if (best_id == i0) used_mask |= 1u;
        else if (best_id == i1) used_mask |= 2u;
        else if (best_id == i2) used_mask |= 4u;
        else if (best_id == i3) used_mask |= 8u;
    }
    if (lane == 0 && topk_w != nullptr) {
        const float inv = route_scale / (sum_w + 1e-20f);
        #pragma unroll
        for (int k = 0; k < 8; ++k) topk_w[k] *= inv;
    }
}

} // namespace

// ============================================================================
// 1a. FAST 288-THREAD (9-WARP, 2x float4 ILP) NQ==1 BlockAttnRes (+ Fused RMSNorm)
//     Grid:  (W, 1, 1), Block: (288, 1, 1) -> 2x fewer warps/CTA than 576-thread, 0 runtime NQ branches!
// ============================================================================
extern "C" __global__ void fused_attn_res_rmsnorm_q1_288_kernel(
    const float* __restrict__ block_states,
    const float* __restrict__ partial_state,
    const float* __restrict__ queries,
    const __nv_bfloat16* __restrict__ nw0,
    float* __restrict__ out_f32,
    __nv_bfloat16* __restrict__ out_bf0,
    __half* __restrict__ out_h16_concat,
    int out_prescaled_h16,
    int W, int hidden_size, int num_blocks, float eps
) {
    pdl_wait();
    pdl_launch_dependents();
    constexpr int NWARPS = 9;
    constexpr int MAX_STATES = 5;
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..287
    if (t >= W) return;
    const int warp_id = tid >> 5;                  // 0..8
    const int lane = tid & 31;
    const int n_states = num_blocks + 1;
    const float scale = rsqrtf(static_cast<float>(hidden_size));
    const int64_t tok_stride = static_cast<int64_t>(W) * hidden_size;

    __shared__ float s_wsq[MAX_STATES][NWARPS];
    __shared__ float s_wdot[MAX_STATES][NWARPS];
    __shared__ float s_alpha[MAX_STATES];
    __shared__ float s_osq[NWARPS];
    __shared__ float s_oirms;

    const float4* qp = reinterpret_cast<const float4*>(queries);
    const float4 qv0 = qp[tid];
    const float4 qv1 = qp[tid + 288];

    float4 sv0[MAX_STATES];
    float4 sv1[MAX_STATES];
    #pragma unroll
    for (int j = 0; j < MAX_STATES; ++j) {
        if (j < n_states) {
            const float4* sp = (j < num_blocks)
                ? reinterpret_cast<const float4*>(block_states + static_cast<int64_t>(j) * tok_stride + static_cast<int64_t>(t) * hidden_size)
                : reinterpret_cast<const float4*>(partial_state + static_cast<int64_t>(t) * hidden_size);
            const float4 v0 = sp[tid];
            const float4 v1 = sp[tid + 288];
            sv0[j] = v0;
            sv1[j] = v1;
            const float sq = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w,
                             fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, v1.w * v1.w)))))));
            const float dt = fmaf(qv0.x, v0.x, fmaf(qv0.y, v0.y, fmaf(qv0.z, v0.z, fmaf(qv0.w, v0.w,
                             fmaf(qv1.x, v1.x, fmaf(qv1.y, v1.y, fmaf(qv1.z, v1.z, qv1.w * v1.w)))))));
            const float wsq = warp_reduce_sum(sq);
            const float wdt = warp_reduce_sum(dt);
            if (lane == 0) {
                s_wsq[j][warp_id] = wsq;
                s_wdot[j][warp_id] = wdt;
            }
        } else {
            sv0[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            sv1[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        float sc[MAX_STATES];
        float irms[MAX_STATES];
        float max_v = -1e30f;
        #pragma unroll
        for (int j = 0; j < MAX_STATES; ++j) {
            if (j < n_states) {
                const float sq_tot = warp_reduce_sum((lane < NWARPS) ? s_wsq[j][lane] : 0.0f);
                const float dt_tot = warp_reduce_sum((lane < NWARPS) ? s_wdot[j][lane] : 0.0f);
                irms[j] = rsqrtf(sq_tot / static_cast<float>(hidden_size) + eps);
                sc[j] = dt_tot * irms[j] * scale;
                max_v = fmaxf(max_v, sc[j]);
            }
        }
        if (lane == 0) {
            float sum_e = 0.0f;
            #pragma unroll
            for (int j = 0; j < MAX_STATES; ++j) {
                if (j < n_states) {
                    sc[j] = __expf(sc[j] - max_v);
                    sum_e += sc[j];
                }
            }
            const float inv_e = 1.0f / sum_e;
            #pragma unroll
            for (int j = 0; j < MAX_STATES; ++j) {
                if (j < n_states) s_alpha[j] = sc[j] * inv_e * irms[j];
            }
        }
    }
    __syncthreads();

    float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int j = 0; j < MAX_STATES; ++j) {
        if (j < n_states) {
            const float a = s_alpha[j];
            a0.x = fmaf(a, sv0[j].x, a0.x); a0.y = fmaf(a, sv0[j].y, a0.y);
            a0.z = fmaf(a, sv0[j].z, a0.z); a0.w = fmaf(a, sv0[j].w, a0.w);
            a1.x = fmaf(a, sv1[j].x, a1.x); a1.y = fmaf(a, sv1[j].y, a1.y);
            a1.z = fmaf(a, sv1[j].z, a1.z); a1.w = fmaf(a, sv1[j].w, a1.w);
        }
    }
    if (out_f32 != nullptr) {
        float4* dst = reinterpret_cast<float4*>(out_f32 + static_cast<int64_t>(t) * hidden_size);
        dst[tid] = a0;
        dst[tid + 288] = a1;
    }
    if (out_bf0 == nullptr) {
        if (out_h16_concat != nullptr) {
            const float sq = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a0.z, a0.z, fmaf(a0.w, a0.w,
                             fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, fmaf(a1.z, a1.z, a1.w * a1.w)))))));
            const float wsq = warp_reduce_sum(sq);
            if (lane == 0) s_osq[warp_id] = wsq;
            __syncthreads();
            if (warp_id == 0) {
                const float tot = warp_reduce_sum((lane < NWARPS) ? s_osq[lane] : 0.0f);
                if (lane == 0) s_oirms = rsqrtf(tot / static_cast<float>(hidden_size) + eps);
            }
            __syncthreads();
            const float ir = s_oirms;
            __half2* d_base = reinterpret_cast<__half2*>(out_h16_concat + static_cast<int64_t>(t) * (2 * hidden_size));
            d_base[tid * 2 + 0] = __floats2half2_rn(__bfloat162float(__float2bfloat16_rn(a0.x * ir)) * ROWFP8_SX_INV,
                                                    __bfloat162float(__float2bfloat16_rn(a0.y * ir)) * ROWFP8_SX_INV);
            d_base[tid * 2 + 1] = __floats2half2_rn(__bfloat162float(__float2bfloat16_rn(a0.z * ir)) * ROWFP8_SX_INV,
                                                    __bfloat162float(__float2bfloat16_rn(a0.w * ir)) * ROWFP8_SX_INV);
            d_base[(tid + 288) * 2 + 0] = __floats2half2_rn(__bfloat162float(__float2bfloat16_rn(a1.x * ir)) * ROWFP8_SX_INV,
                                                            __bfloat162float(__float2bfloat16_rn(a1.y * ir)) * ROWFP8_SX_INV);
            d_base[(tid + 288) * 2 + 1] = __floats2half2_rn(__bfloat162float(__float2bfloat16_rn(a1.z * ir)) * ROWFP8_SX_INV,
                                                            __bfloat162float(__float2bfloat16_rn(a1.w * ir)) * ROWFP8_SX_INV);
        }
    } else {
        const float sq = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a0.z, a0.z, fmaf(a0.w, a0.w,
                         fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, fmaf(a1.z, a1.z, a1.w * a1.w)))))));
        const float wsq = warp_reduce_sum(sq);
        if (lane == 0) s_osq[warp_id] = wsq;
        __syncthreads();
        if (warp_id == 0) {
            const float tot = warp_reduce_sum((lane < NWARPS) ? s_osq[lane] : 0.0f);
            if (lane == 0) s_oirms = rsqrtf(tot / static_cast<float>(hidden_size) + eps);
        }
        __syncthreads();
        const float ir = s_oirms;
        const int c0 = tid << 2;
        const int c1 = (tid + 288) << 2;
        const __nv_bfloat162* wn0 = reinterpret_cast<const __nv_bfloat162*>(nw0 + c0);
        const __nv_bfloat162* wn1 = reinterpret_cast<const __nv_bfloat162*>(nw0 + c1);
        const float2 g00 = __bfloat1622float2(wn0[0]), g01 = __bfloat1622float2(wn0[1]);
        const float2 g10 = __bfloat1622float2(wn1[0]), g11 = __bfloat1622float2(wn1[1]);
        if (out_prescaled_h16 != 0) {
            const float sc_inv = (out_prescaled_h16 == 3) ? 1.0f : ((out_prescaled_h16 == 2) ? FUSED_SX_INV : ROWFP8_SX_INV);
            __half2* dst0 = reinterpret_cast<__half2*>(out_bf0 + static_cast<int64_t>(t) * hidden_size + c0);
            __half2* dst1 = reinterpret_cast<__half2*>(out_bf0 + static_cast<int64_t>(t) * hidden_size + c1);
            dst0[0] = __floats2half2_rn(__bfloat162float(__float2bfloat16_rn(a0.x * ir * g00.x)) * sc_inv,
                                        __bfloat162float(__float2bfloat16_rn(a0.y * ir * g00.y)) * sc_inv);
            dst0[1] = __floats2half2_rn(__bfloat162float(__float2bfloat16_rn(a0.z * ir * g01.x)) * sc_inv,
                                        __bfloat162float(__float2bfloat16_rn(a0.w * ir * g01.y)) * sc_inv);
            dst1[0] = __floats2half2_rn(__bfloat162float(__float2bfloat16_rn(a1.x * ir * g10.x)) * sc_inv,
                                        __bfloat162float(__float2bfloat16_rn(a1.y * ir * g10.y)) * sc_inv);
            dst1[1] = __floats2half2_rn(__bfloat162float(__float2bfloat16_rn(a1.z * ir * g11.x)) * sc_inv,
                                        __bfloat162float(__float2bfloat16_rn(a1.w * ir * g11.y)) * sc_inv);
        } else {
            __nv_bfloat162* dst0 = reinterpret_cast<__nv_bfloat162*>(out_bf0 + static_cast<int64_t>(t) * hidden_size + c0);
            __nv_bfloat162* dst1 = reinterpret_cast<__nv_bfloat162*>(out_bf0 + static_cast<int64_t>(t) * hidden_size + c1);
            dst0[0] = __floats2bfloat162_rn(a0.x * ir * g00.x, a0.y * ir * g00.y);
            dst0[1] = __floats2bfloat162_rn(a0.z * ir * g01.x, a0.w * ir * g01.y);
            dst1[0] = __floats2bfloat162_rn(a1.x * ir * g10.x, a1.y * ir * g10.y);
            dst1[1] = __floats2bfloat162_rn(a1.z * ir * g11.x, a1.w * ir * g11.y);
        }
    }
}

// ============================================================================
// 1. SINGLE-PASS 576-THREAD REGISTER-RESIDENT BlockAttnRes (+ Fused RMSNorm)
//    Grid:  (W, 1, 1)
//    Block: (576, 1, 1)
// ============================================================================
extern "C" __global__ void fused_attn_res_rmsnorm_kernel(
    const float* __restrict__ block_states,
    const float* __restrict__ partial_state,
    const float* __restrict__ queries,
    const __nv_bfloat16* __restrict__ nw0,
    const __nv_bfloat16* __restrict__ nw1,
    const __nv_bfloat16* __restrict__ nw2,
    float* __restrict__ out_f32,
    __nv_bfloat16* __restrict__ out_bf0,
    __nv_bfloat16* __restrict__ out_bf1,
    __nv_bfloat16* __restrict__ out_bf2,
    __half* __restrict__ out_h16_concat,
    int out_prescaled_h16,
    int W, int hidden_size, int num_blocks, int num_queries, float eps
) {
    pdl_wait();
    pdl_launch_dependents();
    const int t = static_cast<int>(blockIdx.x);
    if (t >= W) return;
    attn_res_576_impl(
        block_states, partial_state, queries,
        nw0, nw1, nw2, out_f32, out_bf0, out_bf1, out_bf2,
        out_h16_concat, 2 * hidden_size, 0, out_prescaled_h16,
        t, W, hidden_size, num_blocks, num_queries, eps
    );
}

// ============================================================================
// 1b. FAST 288-THREAD (9-WARP, 2x float4 ILP) DUAL-GROUP Cross-Pass Messages + Layer AttnRes
//     blockIdx.x == 0 -> computes msgs[0..3] + mg_concat[0..3][H..2H-1]
//     blockIdx.x == 1 -> computes attn_res_out[0..nq-1] + mg_concat[0..2][0..H-1]
//     Grid:  (2, W, 1), Block: (288, 1, 1) -> 2x fewer warps/CTA + 2.2x less SMEM than 576-thread!
// ============================================================================
__device__ __forceinline__ void attn_res_288_crosspass_impl(
    const float* __restrict__ block_states,
    const float* __restrict__ partial_state,
    const float* __restrict__ queries,
    float* __restrict__ out_f32,
    __half* __restrict__ out_h16_concat,
    int concat_stride,
    int broadcast_concat3,
    int t, int W, int hidden_size, int num_blocks, int num_queries, float eps
) {
    constexpr int NWARPS = 9;
    constexpr int MAX_STATES = 5;
    constexpr int MAX_Q = 4;
    const int tid = static_cast<int>(threadIdx.x); // 0..287
    const int warp_id = tid >> 5;                  // 0..8
    const int lane = tid & 31;
    const int n_states = num_blocks + 1;
    const float scale = rsqrtf(static_cast<float>(hidden_size));
    const int64_t tok_stride = static_cast<int64_t>(W) * hidden_size;

    __shared__ float s_wsq[MAX_STATES][NWARPS];
    __shared__ float s_wdot[MAX_Q][MAX_STATES][NWARPS];
    __shared__ float s_alpha[MAX_Q][MAX_STATES];
    __shared__ float s_osq[MAX_Q][NWARPS];
    __shared__ float s_oirms[MAX_Q];

    float4 qv0[MAX_Q];
    float4 qv1[MAX_Q];
    #pragma unroll
    for (int qi = 0; qi < MAX_Q; ++qi) {
        if (qi < num_queries) {
            const float4* qp = reinterpret_cast<const float4*>(queries + static_cast<int64_t>(qi) * hidden_size);
            qv0[qi] = qp[tid];
            qv1[qi] = qp[tid + 288];
        } else {
            qv0[qi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            qv1[qi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    float4 sv0[MAX_STATES];
    float4 sv1[MAX_STATES];
    #pragma unroll
    for (int j = 0; j < MAX_STATES; ++j) {
        if (j < n_states) {
            const float4* sp = (j < num_blocks)
                ? reinterpret_cast<const float4*>(block_states + static_cast<int64_t>(j) * tok_stride + static_cast<int64_t>(t) * hidden_size)
                : reinterpret_cast<const float4*>(partial_state + static_cast<int64_t>(t) * hidden_size);
            const float4 v0 = sp[tid];
            const float4 v1 = sp[tid + 288];
            sv0[j] = v0;
            sv1[j] = v1;
            const float sq = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w,
                             fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, v1.w * v1.w)))))));
            const float wsq = warp_reduce_sum(sq);
            if (lane == 0) s_wsq[j][warp_id] = wsq;
            #pragma unroll
            for (int qi = 0; qi < MAX_Q; ++qi) {
                if (qi < num_queries) {
                    const float dt = fmaf(qv0[qi].x, v0.x, fmaf(qv0[qi].y, v0.y, fmaf(qv0[qi].z, v0.z, fmaf(qv0[qi].w, v0.w,
                                     fmaf(qv1[qi].x, v1.x, fmaf(qv1[qi].y, v1.y, fmaf(qv1[qi].z, v1.z, qv1[qi].w * v1.w)))))));
                    const float wdt = warp_reduce_sum(dt);
                    if (lane == 0) s_wdot[qi][j][warp_id] = wdt;
                }
            }
        } else {
            sv0[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            sv1[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    __syncthreads();

    if (warp_id < num_queries) {
        const int qi = warp_id;
        float sc[MAX_STATES];
        float irms[MAX_STATES];
        float max_v = -1e30f;
        #pragma unroll
        for (int j = 0; j < MAX_STATES; ++j) {
            if (j < n_states) {
                const float sq_tot = warp_reduce_sum((lane < NWARPS) ? s_wsq[j][lane] : 0.0f);
                const float dt_tot = warp_reduce_sum((lane < NWARPS) ? s_wdot[qi][j][lane] : 0.0f);
                irms[j] = rsqrtf(sq_tot / static_cast<float>(hidden_size) + eps);
                sc[j] = dt_tot * irms[j] * scale;
                max_v = fmaxf(max_v, sc[j]);
            }
        }
        if (lane == 0) {
            float sum_e = 0.0f;
            #pragma unroll
            for (int j = 0; j < MAX_STATES; ++j) {
                if (j < n_states) {
                    sc[j] = __expf(sc[j] - max_v);
                    sum_e += sc[j];
                }
            }
            const float inv_e = 1.0f / sum_e;
            #pragma unroll
            for (int j = 0; j < MAX_STATES; ++j) {
                if (j < n_states) s_alpha[qi][j] = sc[j] * inv_e * irms[j];
            }
        }
    }
    __syncthreads();

    for (int qi = 0; qi < num_queries; ++qi) {
        float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int j = 0; j < MAX_STATES; ++j) {
            if (j < n_states) {
                const float a = s_alpha[qi][j];
                a0.x = fmaf(a, sv0[j].x, a0.x); a0.y = fmaf(a, sv0[j].y, a0.y);
                a0.z = fmaf(a, sv0[j].z, a0.z); a0.w = fmaf(a, sv0[j].w, a0.w);
                a1.x = fmaf(a, sv1[j].x, a1.x); a1.y = fmaf(a, sv1[j].y, a1.y);
                a1.z = fmaf(a, sv1[j].z, a1.z); a1.w = fmaf(a, sv1[j].w, a1.w);
            }
        }
        if (out_f32 != nullptr) {
            float4* dst = reinterpret_cast<float4*>(
                out_f32 + static_cast<int64_t>(qi) * tok_stride + static_cast<int64_t>(t) * hidden_size
            );
            dst[tid] = a0;
            dst[tid + 288] = a1;
        }
        if (out_h16_concat != nullptr) {
            const float sq = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a0.z, a0.z, fmaf(a0.w, a0.w,
                             fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, fmaf(a1.z, a1.z, a1.w * a1.w)))))));
            const float wsq = warp_reduce_sum(sq);
            if (lane == 0) s_osq[qi][warp_id] = wsq;
            __syncthreads();
            if (warp_id == 0) {
                const float tot = warp_reduce_sum((lane < NWARPS) ? s_osq[qi][lane] : 0.0f);
                if (lane == 0) s_oirms[qi] = rsqrtf(tot / static_cast<float>(hidden_size) + eps);
            }
            __syncthreads();
            const float ir = s_oirms[qi];
            const __half2 h00 = __floats2half2_rn(__bfloat162float(__float2bfloat16_rn(a0.x * ir)) * ROWFP8_SX_INV,
                                                  __bfloat162float(__float2bfloat16_rn(a0.y * ir)) * ROWFP8_SX_INV);
            const __half2 h01 = __floats2half2_rn(__bfloat162float(__float2bfloat16_rn(a0.z * ir)) * ROWFP8_SX_INV,
                                                  __bfloat162float(__float2bfloat16_rn(a0.w * ir)) * ROWFP8_SX_INV);
            const __half2 h10 = __floats2half2_rn(__bfloat162float(__float2bfloat16_rn(a1.x * ir)) * ROWFP8_SX_INV,
                                                  __bfloat162float(__float2bfloat16_rn(a1.y * ir)) * ROWFP8_SX_INV);
            const __half2 h11 = __floats2half2_rn(__bfloat162float(__float2bfloat16_rn(a1.z * ir)) * ROWFP8_SX_INV,
                                                  __bfloat162float(__float2bfloat16_rn(a1.w * ir)) * ROWFP8_SX_INV);
            const int n_copies = (broadcast_concat3 != 0 && num_queries == 1) ? 3 : 1;
            for (int rep = 0; rep < n_copies; ++rep) {
                const int slot = (n_copies == 3) ? rep : qi;
                __half2* d_base = reinterpret_cast<__half2*>(
                    out_h16_concat + (static_cast<int64_t>(slot) * W + t) * concat_stride
                );
                d_base[tid * 2 + 0] = h00;
                d_base[tid * 2 + 1] = h01;
                d_base[(tid + 288) * 2 + 0] = h10;
                d_base[(tid + 288) * 2 + 1] = h11;
            }
        }
    }
}

extern "C" __global__ void fused_cross_pass_and_attn_res_kernel(
    const float* __restrict__ prev_block,
    const float* __restrict__ prev_h,
    const float* __restrict__ cp_queries,
    float* __restrict__ msgs_out,
    const float* __restrict__ block_states,
    const float* __restrict__ h_in,
    const float* __restrict__ attn_queries,
    float* __restrict__ attn_res_out,
    __half* __restrict__ mg_concat, // optional [4, 4608] pre-scaled __half (W==1 RowFP8!)
    int W, int hidden_size, int num_blocks, int attn_nq, float eps
) {
    pdl_wait();
    pdl_launch_dependents();
    const int t = static_cast<int>(blockIdx.y);
    if (t >= W) return;
    if (blockIdx.x == 0) {
        __half* dst_m = (mg_concat != nullptr) ? (mg_concat + hidden_size) : nullptr;
        attn_res_288_crosspass_impl(
            prev_block, prev_h, cp_queries,
            msgs_out, dst_m, 2 * hidden_size, 0,
            t, W, hidden_size, 1, 4, eps
        );
    } else {
        attn_res_288_crosspass_impl(
            block_states, h_in, attn_queries,
            attn_res_out, mg_concat, 2 * hidden_size, (attn_nq == 1) ? 1 : 0,
            t, W, hidden_size, num_blocks, attn_nq, eps
        );
    }
}

// ============================================================================
// 1c. PARALLEL MULTI-OUTPUT Single-Pass 288-thread (9-warp, 2x float4 ILP) RMSNorm(FP32 -> BF16/FP16)
//     Grid:  (nc, W, 1), Block: (288, 1, 1)
// ============================================================================
extern "C" __global__ void rmsnorm_multi_576_f32_to_bf16_kernel(
    const float* __restrict__ x_base,     // [nc, W, 2304]
    const __nv_bfloat16* __restrict__ nw0,
    const __nv_bfloat16* __restrict__ nw1,
    const __nv_bfloat16* __restrict__ nw2,
    __nv_bfloat16* __restrict__ out0,
    __nv_bfloat16* __restrict__ out1,
    __nv_bfloat16* __restrict__ out2,
    int out_prescaled_h16,
    int W, int hidden_size, int nc, float eps
) {
    pdl_wait();
    pdl_launch_dependents();
    constexpr int NWARPS = 9;
    const int ci = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x); // 0..287
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (ci >= nc || t >= W) return;

    __shared__ float s_wsq[NWARPS];
    __shared__ float s_irms;

    const int64_t tok_stride = static_cast<int64_t>(W) * hidden_size;
    const float4* src4 = reinterpret_cast<const float4*>(
        x_base + static_cast<int64_t>(ci) * tok_stride + static_cast<int64_t>(t) * hidden_size
    );
    const float4 v0 = src4[tid];
    const float4 v1 = src4[tid + 288];
    const float sq = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w,
                     fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, v1.w * v1.w)))))));
    const float wsq = warp_reduce_sum(sq);
    if (lane == 0) s_wsq[warp_id] = wsq;
    __syncthreads();
    if (warp_id == 0) {
        const float tot = warp_reduce_sum((lane < NWARPS) ? s_wsq[lane] : 0.0f);
        if (lane == 0) s_irms = rsqrtf(tot / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();

    const __nv_bfloat16* nw = (ci == 0) ? nw0 : ((ci == 1) ? nw1 : nw2);
    __nv_bfloat16* dst = (ci == 0) ? out0 : ((ci == 1) ? out1 : out2);
    const int c0 = tid << 2;
    const int c1 = (tid + 288) << 2;
    const float ir = s_irms;
    const __nv_bfloat162* wn0 = reinterpret_cast<const __nv_bfloat162*>(nw + c0);
    const __nv_bfloat162* wn1 = reinterpret_cast<const __nv_bfloat162*>(nw + c1);
    const float2 g00 = __bfloat1622float2(wn0[0]), g01 = __bfloat1622float2(wn0[1]);
    const float2 g10 = __bfloat1622float2(wn1[0]), g11 = __bfloat1622float2(wn1[1]);
    if (out_prescaled_h16 != 0) {
        const float sc_inv = (out_prescaled_h16 == 3) ? 1.0f : ((out_prescaled_h16 == 2) ? FUSED_SX_INV : ROWFP8_SX_INV);
        __half2* dst0 = reinterpret_cast<__half2*>(dst + static_cast<int64_t>(t) * hidden_size + c0);
        __half2* dst1 = reinterpret_cast<__half2*>(dst + static_cast<int64_t>(t) * hidden_size + c1);
        dst0[0] = __floats2half2_rn(__bfloat162float(__float2bfloat16_rn(v0.x * ir * g00.x)) * sc_inv,
                                    __bfloat162float(__float2bfloat16_rn(v0.y * ir * g00.y)) * sc_inv);
        dst0[1] = __floats2half2_rn(__bfloat162float(__float2bfloat16_rn(v0.z * ir * g01.x)) * sc_inv,
                                    __bfloat162float(__float2bfloat16_rn(v0.w * ir * g01.y)) * sc_inv);
        dst1[0] = __floats2half2_rn(__bfloat162float(__float2bfloat16_rn(v1.x * ir * g10.x)) * sc_inv,
                                    __bfloat162float(__float2bfloat16_rn(v1.y * ir * g10.y)) * sc_inv);
        dst1[1] = __floats2half2_rn(__bfloat162float(__float2bfloat16_rn(v1.z * ir * g11.x)) * sc_inv,
                                    __bfloat162float(__float2bfloat16_rn(v1.w * ir * g11.y)) * sc_inv);
    } else {
        __nv_bfloat162* dst0 = reinterpret_cast<__nv_bfloat162*>(dst + static_cast<int64_t>(t) * hidden_size + c0);
        __nv_bfloat162* dst1 = reinterpret_cast<__nv_bfloat162*>(dst + static_cast<int64_t>(t) * hidden_size + c1);
        dst0[0] = __floats2bfloat162_rn(v0.x * ir * g00.x, v0.y * ir * g00.y);
        dst0[1] = __floats2bfloat162_rn(v0.z * ir * g01.x, v0.w * ir * g01.y);
        dst1[0] = __floats2bfloat162_rn(v1.x * ir * g10.x, v1.y * ir * g10.y);
        dst1[1] = __floats2bfloat162_rn(v1.z * ir * g11.x, v1.w * ir * g11.y);
    }
}

// ============================================================================
// 2. MEGA-FUSED Q/R Scaled L2 Clip (+LogScale) + K/V sconv4 + K-Clip / V-RMSNorm
//    + FP8 KV Cache Append (+ in-place K/V hist commit when W == 1!)
//    Grid:  (40, W, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ void fused_qkvr_sconv_clip_kv_append_kernel(
    __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ q_scale,
    __nv_bfloat16* __restrict__ r,
    const __nv_bfloat16* __restrict__ r_scale,
    const __nv_bfloat16* __restrict__ k_raw,
    __nv_bfloat16* __restrict__ k_hist,
    const __nv_bfloat16* __restrict__ k_sw,
    const float* __restrict__ k_dyn_w,
    const __nv_bfloat16* __restrict__ v_raw,
    __nv_bfloat16* __restrict__ v_hist,
    const __nv_bfloat16* __restrict__ v_sw,
    const float* __restrict__ v_dyn_w,
    const int32_t* __restrict__ pos_ids,
    const int32_t* __restrict__ ancestors,
    uint8_t* __restrict__ k_cache,
    float* __restrict__ k_scales,
    uint8_t* __restrict__ v_cache,
    float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table,
    const StepControlBlock* __restrict__ ctrl,
    int W, int is_global, int ring_cap,
    float qk_thresh, float rel_thresh, float log_alpha, float log_n_floor, float eps
) {
    pdl_wait();
    const int bid = static_cast<int>(blockIdx.x) + ((q == nullptr) ? 24 : 0);
    const int t = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    const int warp_id = d >> 5;
    const int lane = d & 31;
    if (t >= W) return;

    __shared__ float s_red[4];
    __shared__ float s_red2[4];

    if (bid < 24) {
        const int h = bid;
        const int64_t q_idx = (static_cast<int64_t>(t) * 24 + h) * 128 + d;
        const float qv = __bfloat162float(q[q_idx]) * __bfloat162float(q_scale[h * 128 + d]);
        const float wsq = warp_reduce_sum(qv * qv);
        if (lane == 0) s_red[warp_id] = wsq;
        __syncthreads();
        const float q_norm = sqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3]);
        const float q_fac = fminf(1.0f, qk_thresh / (q_norm + 1e-6f));
        float qy = qv * q_fac;
        float tau = 1.0f;
        if (is_global) {
            const float pos = static_cast<float>(pos_ids[t] + 1);
            tau = 1.0f + log_alpha * logf(fmaxf(pos / log_n_floor, 1.0f));
            qy = __bfloat162float(__float2bfloat16_rn(qy)) * tau;
        }
        q[q_idx] = __float2bfloat16_rn(qy);

        if (d < 32) {
            const int64_t r_idx = (static_cast<int64_t>(t) * 24 + h) * 16 + d;
            const float rv = (d < 16)
                ? (__bfloat162float(r[r_idx]) * __bfloat162float(r_scale[h * 16 + d]))
                : 0.0f;
            const float r_norm = sqrtf(warp_reduce_sum(rv * rv));
            if (d < 16) {
                const float r_fac = fminf(1.0f, rel_thresh / (r_norm + 1e-6f));
                float ry = rv * r_fac;
                if (is_global) {
                    ry = __bfloat162float(__float2bfloat16_rn(ry)) * tau;
                }
                r[r_idx] = __float2bfloat16_rn(ry);
            }
        }
    } else if (bid < 32) {
        const int kh = bid - 24;
        const int c = kh * 128 + d;
        const int32_t a1 = ancestors[t * 3 + 0];
        const int32_t a2 = ancestors[t * 3 + 1];
        const int32_t a3 = ancestors[t * 3 + 2];

        const float x0 = __bfloat162float(k_raw[static_cast<int64_t>(t) * 1024 + c]);
        const float x1 = load_anc_bf16(k_raw, k_hist, a1, c, 1024);
        const float x2 = load_anc_bf16(k_raw, k_hist, a2, c, 1024);
        const float x3 = load_anc_bf16(k_raw, k_hist, a3, c, 1024);

        if (W == 1) {
            const int hv = min(3, ctrl->seq_len);
            const __nv_bfloat16 old0 = (hv > 0) ? k_hist[0 * 1024 + c] : __float2bfloat16(0.0f);
            const __nv_bfloat16 old1 = (hv > 1) ? k_hist[1 * 1024 + c] : __float2bfloat16(0.0f);
            k_hist[0 * 1024 + c] = k_raw[c];
            k_hist[1 * 1024 + c] = old0;
            k_hist[2 * 1024 + c] = old1;
        }

        float kv;
        if (is_global) {
            const float* dw = k_dyn_w + static_cast<int64_t>(t) * 32 + kh * 4;
            const float w0 = __bfloat162float(k_sw[0 * 1024 + c]) + dw[0];
            const float w1 = __bfloat162float(k_sw[1 * 1024 + c]) + dw[1];
            const float w2 = __bfloat162float(k_sw[2 * 1024 + c]) + dw[2];
            const float w3 = __bfloat162float(k_sw[3 * 1024 + c]) + dw[3];
            kv = (fmaf(w0, x0, x0) + fmaf(w1, x1, fmaf(w2, x2, w3 * x3))) * (1.0f / 3.0f);
        } else {
            const __nv_bfloat16* wc = k_sw + static_cast<int64_t>(c) * 4;
            kv = (fmaf(__bfloat162float(wc[3]), x0, x0)
                + fmaf(__bfloat162float(wc[2]), x1,
                  fmaf(__bfloat162float(wc[1]), x2, __bfloat162float(wc[0]) * x3))) * 0.4472135955f;
        }
        kv = __bfloat162float(__float2bfloat16_rn(kv));

        const float wsq = warp_reduce_sum(kv * kv);
        if (lane == 0) s_red[warp_id] = wsq;
        __syncthreads();
        const float norm = sqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3]);
        kv = __bfloat162float(__float2bfloat16_rn(kv * fminf(1.0f, qk_thresh / (norm + 1e-6f))));

        const float wmax = warp_reduce_max(fabsf(kv));
        if (lane == 0) s_red2[warp_id] = wmax;
        __syncthreads();
        const float gmax = fmaxf(fmaxf(s_red2[0], s_red2[1]), fmaxf(s_red2[2], s_red2[3]));
        const float sc = (gmax > 0.0f) ? (gmax * (1.0f / 448.0f)) : 1.0f;
        const __nv_fp8_e4m3 kq = __nv_fp8_e4m3(kv / sc);

        const int abs_pos = ctrl->seq_len + t;
        int page_id, slot;
        if (is_global) {
            page_id = page_table[abs_pos >> 6];
            slot = abs_pos & 63;
        } else {
            const int rpos = abs_pos & (ring_cap - 1);
            page_id = rpos >> 6;
            slot = rpos & 63;
        }
        const int64_t sc_off = (static_cast<int64_t>(page_id) * 8 + kh) * 64 + slot;
        if (d == 0) k_scales[sc_off] = (gmax > 0.0f) ? sc : 0.0f;
        k_cache[sc_off * 128 + d] = *reinterpret_cast<const uint8_t*>(&kq);
    } else {
        const int vh = bid - 32;
        const int c = vh * 128 + d;
        const int32_t a1 = ancestors[t * 3 + 0];
        const int32_t a2 = ancestors[t * 3 + 1];
        const int32_t a3 = ancestors[t * 3 + 2];

        const float x0 = __bfloat162float(v_raw[static_cast<int64_t>(t) * 1024 + c]);
        const float x1 = load_anc_bf16(v_raw, v_hist, a1, c, 1024);
        const float x2 = load_anc_bf16(v_raw, v_hist, a2, c, 1024);
        const float x3 = load_anc_bf16(v_raw, v_hist, a3, c, 1024);

        if (W == 1) {
            const int hv = min(3, ctrl->seq_len);
            const __nv_bfloat16 old0 = (hv > 0) ? v_hist[0 * 1024 + c] : __float2bfloat16(0.0f);
            const __nv_bfloat16 old1 = (hv > 1) ? v_hist[1 * 1024 + c] : __float2bfloat16(0.0f);
            v_hist[0 * 1024 + c] = v_raw[c];
            v_hist[1 * 1024 + c] = old0;
            v_hist[2 * 1024 + c] = old1;
        }

        float vv;
        if (is_global) {
            const float* dw = v_dyn_w + static_cast<int64_t>(t) * 32 + vh * 4;
            const float w0 = __bfloat162float(v_sw[0 * 1024 + c]) + dw[0];
            const float w1 = __bfloat162float(v_sw[1 * 1024 + c]) + dw[1];
            const float w2 = __bfloat162float(v_sw[2 * 1024 + c]) + dw[2];
            const float w3 = __bfloat162float(v_sw[3 * 1024 + c]) + dw[3];
            vv = (fmaf(w0, x0, x0) + fmaf(w1, x1, fmaf(w2, x2, w3 * x3))) * (1.0f / 3.0f);
        } else {
            const __nv_bfloat16* wc = v_sw + static_cast<int64_t>(c) * 4;
            vv = (fmaf(__bfloat162float(wc[3]), x0, x0)
                + fmaf(__bfloat162float(wc[2]), x1,
                  fmaf(__bfloat162float(wc[1]), x2, __bfloat162float(wc[0]) * x3))) * 0.4472135955f;
        }
        vv = __bfloat162float(__float2bfloat16_rn(vv));

        const float wsq = warp_reduce_sum(vv * vv);
        if (lane == 0) s_red[warp_id] = wsq;
        __syncthreads();
        const float irms = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + eps);
        vv = __bfloat162float(__float2bfloat16_rn(vv * irms));

        (void)v_scales;
        const __nv_fp8_e4m3 vq = __nv_fp8_e4m3(vv * 32.0f);

        const int abs_pos = ctrl->seq_len + t;
        int page_id, slot;
        if (is_global) {
            page_id = page_table[abs_pos >> 6];
            slot = abs_pos & 63;
        } else {
            const int rpos = abs_pos & (ring_cap - 1);
            page_id = rpos >> 6;
            slot = rpos & 63;
        }
        v_cache[((static_cast<int64_t>(page_id) * 8 + vh) * 128 + d) * 64 + slot] = *reinterpret_cast<const uint8_t*>(&vq);
    }
    pdl_launch_dependents();
}

// ============================================================================
// 3. MEGA-FUSED Post-Attn / Post-MLP sconv4 + In-Place Hist Commit (W==1) +
//    Block Boundary Commit / Residual Add!
//    Grid:  (9, W, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void fused_sconv4_resid_boundary_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ hist,
    const __nv_bfloat16* __restrict__ weight,
    const int32_t* __restrict__ ancestors,
    const float* __restrict__ resid_in,
    float* __restrict__ block_state_dst,
    float* __restrict__ resid_out,
    const StepControlBlock* __restrict__ ctrl,
    int W, int hidden_size
) {
    pdl_wait();
    pdl_launch_dependents();
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (c >= hidden_size || t >= W) return;

    const int32_t a1 = ancestors[t * 3 + 0];
    const int32_t a2 = ancestors[t * 3 + 1];
    const int32_t a3 = ancestors[t * 3 + 2];

    const float x0 = __bfloat162float(x[static_cast<int64_t>(t) * hidden_size + c]);
    const float x1 = load_anc_bf16(x, hist, a1, c, hidden_size);
    const float x2 = load_anc_bf16(x, hist, a2, c, hidden_size);
    const float x3 = load_anc_bf16(x, hist, a3, c, hidden_size);

    if (W == 1) {
        const int hv = min(3, ctrl->seq_len);
        const __nv_bfloat16 old0 = (hv > 0) ? hist[0 * hidden_size + c] : __float2bfloat16(0.0f);
        const __nv_bfloat16 old1 = (hv > 1) ? hist[1 * hidden_size + c] : __float2bfloat16(0.0f);
        hist[0 * hidden_size + c] = x[c];
        hist[1 * hidden_size + c] = old0;
        hist[2 * hidden_size + c] = old1;
    }

    const __nv_bfloat16* wc = weight + static_cast<int64_t>(c) * 4;
    float sc = (fmaf(__bfloat162float(wc[3]), x0, x0)
        + fmaf(__bfloat162float(wc[2]), x1,
          fmaf(__bfloat162float(wc[1]), x2, __bfloat162float(wc[0]) * x3))) * 0.4472135955f;
    sc = __bfloat162float(__float2bfloat16_rn(sc));

    const int64_t idx = static_cast<int64_t>(t) * hidden_size + c;
    if (block_state_dst != nullptr) {
        block_state_dst[idx] = resid_in[idx];
        resid_out[idx] = sc;
    } else {
        resid_out[idx] = resid_in[idx] + sc;
    }
}

// ============================================================================
// 4. 100%-ACTIVE 576-CTA W==1 MoE KERNELS (+ Fused Warp-0 Top-8 Router Selection!)
//    - w13_direct: Grid (72, 8, 1) = 576 CTAs x 256 threads -> 16 EXACT pairs/CTA (0% idle!)
//                  Warp 0 selects top-8 from logits_buf IN PARALLEL with warps 1..7 loading s_x!
//    - w2_flat:    Grid (576, 1, 1) = 576 CTAs x 256 threads -> 4 EXACT rows/CTA (0% idle!)
// ============================================================================
extern "C" __global__ void moe_decode1_nvfp4_4bit_w13_direct_kernel(
    const __nv_bfloat16* __restrict__ x,          // [2304]
    int32_t* __restrict__ topk_indices,           // [8] (read if logits_buf==null; written by CTA(0,0) otherwise!)
    const float* __restrict__ logits_buf,         // optional [128] (non-null -> fused warp-0 top-8!)
    const float* __restrict__ router_b,           // optional [128]
    float* __restrict__ topk_weights,             // optional [8] written by CTA(0,0)
    float route_scale,
    const uint8_t* __restrict__ w13_packed,       // [128, 2304, 1152]
    const uint8_t* __restrict__ w13_bases,        // [128, 2304]
    const uint32_t* __restrict__ w13_offs_u32,    // [128, 2304, 18]
    const float* __restrict__ w13_gs,             // [128]
    __nv_bfloat16* __restrict__ mid_out,          // [8, 1152] written as pre-scaled FP16 (y * SX_INV)
    int hidden_size,
    int inter_size
) {
    pdl_wait();
    const int slot = static_cast<int>(blockIdx.y);
    const int bx = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..127 (4 warps: 32 rows = 16 pairs/CTA, 4 lanes/row LDG.256!)
    const int row_loc = tid >> 2;                  // 0..31 (even = gate[j], odd = up[j]!)
    const int slane = tid & 3;                     // 0..3  (4 lanes x 32B LDG.256 = exact 128B cacheline!)
    const int j = bx * 16 + (row_loc >> 1);
    const int r_out = (j << 1) | (row_loc & 1);

    __shared__ __half2 s_x[72 * 17];
    __shared__ int32_t s_topk[8];
    const int k_h2 = hidden_size >> 1;
    const __nv_bfloat162* xm2 = reinterpret_cast<const __nv_bfloat162*>(x);
    if (logits_buf != nullptr) {
        if (tid < 32) {
            float* tw_out = (bx == 0 && slot == 0) ? topk_weights : nullptr;
            router_topk8_warp0(logits_buf, router_b, s_topk, tw_out, route_scale, tid);
            __syncwarp();
            if (bx == 0 && slot == 0 && tid < 8) {
                topk_indices[tid] = s_topk[tid];
            }
        } else {
            for (int i = tid - 32; i < k_h2; i += 96) {
                const float2 f = __bfloat1622float2(xm2[i]);
                s_x[(i >> 4) * 17 + (i & 15)] = __floats2half2_rn(f.x * FUSED_SX_INV, f.y * FUSED_SX_INV);
            }
        }
    } else {
        for (int i = tid; i < k_h2; i += 128) {
            const float2 f = __bfloat1622float2(xm2[i]);
            s_x[(i >> 4) * 17 + (i & 15)] = __floats2half2_rn(f.x * FUSED_SX_INV, f.y * FUSED_SX_INV);
        }
    }
    __syncthreads();

    const int e = (logits_buf != nullptr) ? s_topk[slot] : topk_indices[slot];
    const int k_u8 = hidden_size >> 6;     // 36 (32B LDG.256 chunks -> 9 EXACT iters across 4 lanes!)
    const int k_words = hidden_size >> 7;  // 18
    const int64_t row = static_cast<int64_t>(e) * (2 * inter_size) + r_out;
    const uint32_t base_x4 = static_cast<uint32_t>(w13_bases[row]) * 0x01010101u;
    const uint8_t* w_row = w13_packed + row * (hidden_size >> 1);
    const uint32_t* s_words = w13_offs_u32 + row * k_words;
    float acc = 0.0f;
    u32x8 v_cur = ld256_evict(w_row + (slane << 5));
    #pragma unroll
    for (int p = slane; p < k_u8; p += 4) {
        u32x8 v_nxt;
        if (p + 4 < k_u8) v_nxt = ld256_evict(w_row + ((p + 4) << 5));
        const uint32_t pw = s_words[p >> 1];
        const uint32_t ws = ((p & 1) == 0)
            ? (base_x4 - (pw & 0x0F0F0F0Fu))
            : (base_x4 - ((pw >> 4) & 0x0F0F0F0Fu));
        const float2 sf01 = __half22float2(e4m3x2_to_f16x2(ws));
        const float2 sf23 = __half22float2(e4m3x2_to_f16x2(ws >> 16));
        const __half2* sx0 = s_x + (p * 2) * 17;
        const __half2* sx1 = sx0 + 17;
        acc = fmaf(dot16_e2m1_h2(v_cur.lo.x, v_cur.lo.y, sx0),     sf01.x, acc);
        acc = fmaf(dot16_e2m1_h2(v_cur.lo.z, v_cur.lo.w, sx0 + 8), sf01.y, acc);
        acc = fmaf(dot16_e2m1_h2(v_cur.hi.x, v_cur.hi.y, sx1),     sf23.x, acc);
        acc = fmaf(dot16_e2m1_h2(v_cur.hi.z, v_cur.hi.w, sx1 + 8), sf23.y, acc);
        if (p + 4 < k_u8) v_cur = v_nxt;
    }
    const float val = subwarp4_reduce_sum(acc) * (w13_gs[e] * FUSED_SX_SCALE);
    const float partner = __shfl_xor_sync(0xffffffffu, val, 4);
    if ((row_loc & 1) == 0 && slane == 0) {
        const float y = __bfloat162float(__float2bfloat16_rn(softcapped_swiglu(val, partner)));
        reinterpret_cast<__half*>(mid_out)[static_cast<int64_t>(slot) * inter_size + j] = __float2half_rn(y * FUSED_SX_INV);
    }
    pdl_launch_dependents();
}

// 1-WARP-PER-EXPERT COALESCED 576-CTA W==1 NVFP4 MoE w2 (Grid: (576, 1, 1), Block: (256, 1, 1))
extern "C" __global__ void moe_decode1_nvfp4_4bit_w2_flat_kernel(
    const __half* __restrict__ mid_h16,           // [8, 1152] pre-scaled FP16 (y * SX_INV)
    const int32_t* __restrict__ topk_indices,     // [8]
    const float* __restrict__ topk_weights,       // [8]
    const uint8_t* __restrict__ w2_packed,        // [128, 2304, 576]
    const uint8_t* __restrict__ w2_bases,         // [128, 2304]
    const uint32_t* __restrict__ w2_offs_u32,     // [128, 2304, 9]
    const float* __restrict__ w2_gs,              // [128]
    __nv_bfloat16* __restrict__ mlp_hist,         // [3, 2304] in-place updated!
    const __nv_bfloat16* __restrict__ mlp_sconv,  // [2304, 4]
    const int32_t* __restrict__ ancestors,        // [3]
    const float* __restrict__ resid_in,           // [2304]
    float* __restrict__ h_out,                    // [2304]
    const StepControlBlock* __restrict__ ctrl,
    int hidden_size,
    int inter_size
) {
    const int bx = static_cast<int>(blockIdx.x);
    const int n0 = bx * 4;
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int s = tid >> 5;                        // 0..7 (1 warp per active expert!)
    const int lane = tid & 31;
    const int row_loc = lane >> 3;                 // 0..3 (4 EXACT rows/CTA!)
    const int slane = lane & 7;                    // 0..7 (8 contiguous lanes = 128B cacheline!)
    const int n = n0 + row_loc;

    __shared__ float s_out[8][4];

    pdl_wait();
    const int e = topk_indices[s];
    const float wgs = topk_weights[s] * w2_gs[e] * FUSED_SX_SCALE;
    const int k_u4 = inter_size >> 5;     // 36
    const int k_words = inter_size >> 7;  // 9
    const int64_t row = static_cast<int64_t>(e) * hidden_size + n;
    const uint32_t base_x4 = static_cast<uint32_t>(w2_bases[row]) * 0x01010101u;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w2_packed + row * (inter_size >> 1));
    const uint32_t* s_words = w2_offs_u32 + row * k_words;
    const __half2* mid_h2_s = reinterpret_cast<const __half2*>(mid_h16 + static_cast<int64_t>(s) * inter_size);
    float acc = 0.0f;
    uint4 v_cur = (slane < k_u4) ? ld_cs_u4(&w_u4[slane]) : make_uint4(0u, 0u, 0u, 0u);
    #pragma unroll
    for (int p = slane; p < k_u4; p += 8) {
        uint4 v_nxt;
        if (p + 8 < k_u4) v_nxt = ld_cs_u4(&w_u4[p + 8]);
        float s0, s1;
        decode_two_scales_4bit(base_x4, s_words, p, s0, s1);
        const __half2* sx = mid_h2_s + (p << 4);
        acc = fmaf(dot16_e2m1_h2(v_cur.x, v_cur.y, sx),     s0, acc);
        acc = fmaf(dot16_e2m1_h2(v_cur.z, v_cur.w, sx + 8), s1, acc);
        if (p + 8 < k_u4) v_cur = v_nxt;
    }
    const float val = subwarp8_reduce_sum(acc) * wgs;
    if (slane == 0) s_out[s][row_loc] = val;
    __syncthreads();

    if (tid < 4) {
        const int n_out = n0 + tid;
        float tot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) tot += s_out[k][tid];
        const __nv_bfloat16 x0_bf = __float2bfloat16_rn(tot);
        const float x0 = __bfloat162float(x0_bf);
        const int32_t a1 = ancestors[0];
        const int32_t a2 = ancestors[1];
        const int32_t a3 = ancestors[2];
        const float x1 = (a1 <= -2) ? __bfloat162float(mlp_hist[static_cast<int64_t>(-(a1 + 2)) * hidden_size + n_out]) : 0.0f;
        const float x2 = (a2 <= -2) ? __bfloat162float(mlp_hist[static_cast<int64_t>(-(a2 + 2)) * hidden_size + n_out]) : 0.0f;
        const float x3 = (a3 <= -2) ? __bfloat162float(mlp_hist[static_cast<int64_t>(-(a3 + 2)) * hidden_size + n_out]) : 0.0f;
        const int hv = min(3, ctrl->seq_len);
        const __nv_bfloat16 old0 = (hv > 0) ? mlp_hist[0 * hidden_size + n_out] : __float2bfloat16(0.0f);
        const __nv_bfloat16 old1 = (hv > 1) ? mlp_hist[1 * hidden_size + n_out] : __float2bfloat16(0.0f);
        mlp_hist[0 * hidden_size + n_out] = x0_bf;
        mlp_hist[1 * hidden_size + n_out] = old0;
        mlp_hist[2 * hidden_size + n_out] = old1;
        const __nv_bfloat16* wc = mlp_sconv + static_cast<int64_t>(n_out) * 4;
        float sc = (fmaf(__bfloat162float(wc[3]), x0, x0)
            + fmaf(__bfloat162float(wc[2]), x1,
              fmaf(__bfloat162float(wc[1]), x2, __bfloat162float(wc[0]) * x3))) * 0.4472135955f;
        sc = __bfloat162float(__float2bfloat16_rn(sc));
        h_out[n_out] = resid_in[n_out] + sc;
    }
    pdl_launch_dependents();
}

extern "C" __global__ void moe_decode1_mxfp8_w13_direct_kernel(
    const __nv_bfloat16* __restrict__ x,
    int32_t* __restrict__ topk_indices,
    const float* __restrict__ logits_buf,
    const float* __restrict__ router_b,
    float* __restrict__ topk_weights,
    float route_scale,
    const uint8_t* __restrict__ w13_e4m3,
    const uint8_t* __restrict__ w13_ue8m0,
    __nv_bfloat16* __restrict__ mid_out,
    int hidden_size,
    int inter_size
) {
    pdl_wait();
    const int slot = static_cast<int>(blockIdx.y);
    const int bx = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int row_loc = tid >> 3;
    const int slane = tid & 7;
    const int j = bx * 16 + (row_loc >> 1);
    const int r_out = (j << 1) | (row_loc & 1);

    __shared__ __half2 s_x[72 * 17];
    __shared__ int32_t s_topk[8];
    const int k_h2 = hidden_size >> 1;
    const __nv_bfloat162* xm2 = reinterpret_cast<const __nv_bfloat162*>(x);
    if (logits_buf != nullptr) {
        if (tid < 32) {
            float* tw_out = (bx == 0 && slot == 0) ? topk_weights : nullptr;
            router_topk8_warp0(logits_buf, router_b, s_topk, tw_out, route_scale, tid);
            __syncwarp();
            if (bx == 0 && slot == 0 && tid < 8) {
                topk_indices[tid] = s_topk[tid];
            }
        } else {
            for (int i = tid - 32; i < k_h2; i += 224) {
                const float2 f = __bfloat1622float2(xm2[i]);
                s_x[(i >> 4) * 17 + (i & 15)] = __floats2half2_rn(f.x * FUSED_SX_INV, f.y * FUSED_SX_INV);
            }
        }
    } else {
        for (int i = tid; i < k_h2; i += 256) {
            const float2 f = __bfloat1622float2(xm2[i]);
            s_x[(i >> 4) * 17 + (i & 15)] = __floats2half2_rn(f.x * FUSED_SX_INV, f.y * FUSED_SX_INV);
        }
    }
    __syncthreads();

    const int e = (logits_buf != nullptr) ? s_topk[slot] : topk_indices[slot];
    const int k_blocks = hidden_size >> 5; // 72
    const int64_t row = static_cast<int64_t>(e) * (2 * inter_size) + r_out;
    const u32x8* w_u8 = reinterpret_cast<const u32x8*>(w13_e4m3 + row * hidden_size);
    const uint8_t* sc_p = w13_ue8m0 + row * k_blocks;
    float acc = 0.0f;
    #pragma unroll
    for (int blk = slane; blk < k_blocks; blk += 8) {
        const float sc = ue8m0_u8_to_f32(sc_p[blk]);
        const __half2* sx = s_x + blk * 17;
        const u32x8 wv = ld256_evict(&w_u8[blk]);
        acc = fmaf(dot16_e4m3_h2(wv.lo, sx) + dot16_e4m3_h2(wv.hi, sx + 8), sc, acc);
    }
    const float val = subwarp8_reduce_sum(acc) * FUSED_SX_SCALE;
    const float partner = __shfl_xor_sync(0xffffffffu, val, 8);
    if ((row_loc & 1) == 0 && slane == 0) {
        const float y = __bfloat162float(__float2bfloat16_rn(softcapped_swiglu(val, partner)));
        reinterpret_cast<__half*>(mid_out)[static_cast<int64_t>(slot) * inter_size + j] = __float2half_rn(y * FUSED_SX_INV);
    }
    pdl_launch_dependents();
}

extern "C" __global__ void moe_decode1_mxfp8_w2_flat_kernel(
    const __half* __restrict__ mid_h16,
    const int32_t* __restrict__ topk_indices,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w2_e4m3,
    const uint8_t* __restrict__ w2_ue8m0,
    __nv_bfloat16* __restrict__ mlp_hist,
    const __nv_bfloat16* __restrict__ mlp_sconv,
    const int32_t* __restrict__ ancestors,
    const float* __restrict__ resid_in,
    float* __restrict__ h_out,
    const StepControlBlock* __restrict__ ctrl,
    int hidden_size,
    int inter_size
) {
    pdl_wait();
    const int bx = static_cast<int>(blockIdx.x);
    const int n0 = bx * 4;
    const int tid = static_cast<int>(threadIdx.x);
    const int s = tid >> 5;
    const int lane = tid & 31;
    const int row_loc = lane >> 3;
    const int slane = lane & 7;
    const int n = n0 + row_loc;

    __shared__ float s_out[8][4];

    const int e = topk_indices[s];
    const float sw = topk_weights[s] * FUSED_SX_SCALE;
    const int k_blocks = inter_size >> 5; // 36
    const int64_t row = static_cast<int64_t>(e) * hidden_size + n;
    const u32x8* w_u8 = reinterpret_cast<const u32x8*>(w2_e4m3 + row * inter_size);
    const uint8_t* sc_p = w2_ue8m0 + row * k_blocks;
    const __half2* mid_h2_s = reinterpret_cast<const __half2*>(mid_h16 + static_cast<int64_t>(s) * inter_size);
    float acc = 0.0f;
    #pragma unroll
    for (int blk = slane; blk < k_blocks; blk += 8) {
        const float sc = ue8m0_u8_to_f32(sc_p[blk]);
        const __half2* sx = mid_h2_s + (blk << 4);
        const u32x8 wv = ld256_evict(&w_u8[blk]);
        acc = fmaf(dot16_e4m3_h2(wv.lo, sx) + dot16_e4m3_h2(wv.hi, sx + 8), sc, acc);
    }
    const float val = subwarp8_reduce_sum(acc) * sw;
    if (slane == 0) s_out[s][row_loc] = val;
    __syncthreads();

    if (tid < 4) {
        const int n_out = n0 + tid;
        float tot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) tot += s_out[k][tid];
        const __nv_bfloat16 x0_bf = __float2bfloat16_rn(tot);
        const float x0 = __bfloat162float(x0_bf);
        const int32_t a1 = ancestors[0];
        const int32_t a2 = ancestors[1];
        const int32_t a3 = ancestors[2];
        const float x1 = (a1 <= -2) ? __bfloat162float(mlp_hist[static_cast<int64_t>(-(a1 + 2)) * hidden_size + n_out]) : 0.0f;
        const float x2 = (a2 <= -2) ? __bfloat162float(mlp_hist[static_cast<int64_t>(-(a2 + 2)) * hidden_size + n_out]) : 0.0f;
        const float x3 = (a3 <= -2) ? __bfloat162float(mlp_hist[static_cast<int64_t>(-(a3 + 2)) * hidden_size + n_out]) : 0.0f;
        const int hv = min(3, ctrl->seq_len);
        const __nv_bfloat16 old0 = (hv > 0) ? mlp_hist[0 * hidden_size + n_out] : __float2bfloat16(0.0f);
        const __nv_bfloat16 old1 = (hv > 1) ? mlp_hist[1 * hidden_size + n_out] : __float2bfloat16(0.0f);
        mlp_hist[0 * hidden_size + n_out] = x0_bf;
        mlp_hist[1 * hidden_size + n_out] = old0;
        mlp_hist[2 * hidden_size + n_out] = old1;
        const __nv_bfloat16* wc = mlp_sconv + static_cast<int64_t>(n_out) * 4;
        float sc = (fmaf(__bfloat162float(wc[3]), x0, x0)
            + fmaf(__bfloat162float(wc[2]), x1,
              fmaf(__bfloat162float(wc[1]), x2, __bfloat162float(wc[0]) * x3))) * 0.4472135955f;
        sc = __bfloat162float(__float2bfloat16_rn(sc));
        h_out[n_out] = resid_in[n_out] + sc;
    }
    pdl_launch_dependents();
}

// ============================================================================
// 5. ZERO-SMEM 1152-CTA `wo` (+ Deferred KV Hist Shift!) + 100%-ACTIVE 1083-CTA `qkvgrs` & LM-Head
// ============================================================================
// `wo` [2304, 3072]: ZERO-SMEM L1-resident, 1 warp/row, Grid (1152, 1, 1) x 64 threads (0% idle!)
extern "C" __global__ void gemv_rowfp8_h2_w1_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,          // [3072] (pre-scaled __half if attn_hist != nullptr!)
    const uint8_t* __restrict__ w_e4m3,           // [2304, 3072]
    const float* __restrict__ row_scales,         // [2304]
    __nv_bfloat16* __restrict__ attn_hist,        // [3, 2304] (null -> plain bf16 write to `out_bf16`)
    const __nv_bfloat16* __restrict__ attn_sconv, // [2304, 4]
    const int32_t* __restrict__ ancestors,        // [3]
    const float* __restrict__ resid_in,           // [2304] (h)
    float* __restrict__ block_state_dst,          // optional [2304]
    float* __restrict__ resid_out,                // [2304] (residual)
    const StepControlBlock* __restrict__ ctrl,
    __nv_bfloat16* __restrict__ out_bf16,         // used only if attn_hist == nullptr
    const __nv_bfloat16* __restrict__ k_raw,      // optional [1024] for race-free deferred k_hist shift!
    __nv_bfloat16* __restrict__ k_hist,           // optional [3, 1024]
    const __nv_bfloat16* __restrict__ v_raw,      // optional [1024]
    __nv_bfloat16* __restrict__ v_hist,           // optional [3, 1024]
    float* __restrict__ clear_sum_sq,             // optional [4] zeroed by bid==0 for next visit's fused_attn_msg!
    int N, int K
) {
    const int tid = static_cast<int>(threadIdx.x); // 0..127 (4 warps = 4 rows/CTA -> 576 CTAs = 3.39 waves on 170 SMs!)
    const int warp_id = tid >> 5;                  // 0..3
    const int lane = tid & 31;                     // 0..31 (1 warp/row!)
    const int n = static_cast<int>(blockIdx.x) * 4 + warp_id;
    const int k_u4 = K >> 4; // 192 -> 96 LDG.256 (3 EXACT contiguous 1024B loads/warp!)
    const uint8_t* w_row = (n < N) ? (w_e4m3 + static_cast<int64_t>(n) * K) : nullptr;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_row);
    // Asymmetric PDL: stream initial static W_o rows via Blackwell LDG.256 while attention finishes!
    u32x8 w256_0;
    if (w_row != nullptr && K == 3072) {
        w256_0 = ld256_evict(w_row + (lane << 5));
    } else {
        w256_0.lo = (w_u4 != nullptr && lane < k_u4) ? ld_cs_u4(&w_u4[lane]) : make_uint4(0u, 0u, 0u, 0u);
        w256_0.hi = (w_u4 != nullptr && (lane + 32) < k_u4) ? ld_cs_u4(&w_u4[lane + 32]) : make_uint4(0u, 0u, 0u, 0u);
    }
    pdl_wait();
    if (blockIdx.x == 0 && tid < 4 && clear_sum_sq != nullptr) {
        reinterpret_cast<unsigned long long*>(clear_sum_sq)[tid] = 0ULL;
    }
    if (n >= N) return; // warp-uniform!

    float acc_f32 = 0.0f;
    __half2 a0 = __float2half2_rn(0.0f), a1 = __float2half2_rn(0.0f);

    if (attn_hist != nullptr) {
        if (K == 3072) {
            const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
            const u32x8 w256_1 = ld256_evict(w_row + ((lane + 32) << 5));
            const int x0 = lane * 4;
            acc_f32 += dot16_e4m3_h2_u4(w256_0.lo, x_u4[x0 + 0], x_u4[x0 + 1]);
            acc_f32 += dot16_e4m3_h2_u4(w256_0.hi, x_u4[x0 + 2], x_u4[x0 + 3]);
            const u32x8 w256_2 = ld256_evict(w_row + ((lane + 64) << 5));
            const int x1 = (lane + 32) * 4;
            acc_f32 += dot16_e4m3_h2_u4(w256_1.lo, x_u4[x1 + 0], x_u4[x1 + 1]);
            acc_f32 += dot16_e4m3_h2_u4(w256_1.hi, x_u4[x1 + 2], x_u4[x1 + 3]);
            const int x2 = (lane + 64) * 4;
            acc_f32 += dot16_e4m3_h2_u4(w256_2.lo, x_u4[x2 + 0], x_u4[x2 + 1]);
            acc_f32 += dot16_e4m3_h2_u4(w256_2.hi, x_u4[x2 + 2], x_u4[x2 + 3]);
        } else {
            const __half2* x_h2 = reinterpret_cast<const __half2*>(x);
            if (lane < k_u4) dot16_e4m3_h2_acc(w256_0.lo, x_h2 + (lane << 3), a0, a1);
            if (lane + 32 < k_u4) dot16_e4m3_h2_acc(w256_0.hi, x_h2 + ((lane + 32) << 3), a0, a1);
            #pragma unroll
            for (int p = lane + 64; p < k_u4; p += 32) {
                dot16_e4m3_h2_acc(ld_cs_u4(&w_u4[p]), x_h2 + (p << 3), a0, a1);
            }
            a0 = __hadd2(a0, a1);
            acc_f32 = __low2float(a0) + __high2float(a0);
        }
    } else {
        const __nv_bfloat162* x_bf2 = reinterpret_cast<const __nv_bfloat162*>(x);
        #pragma unroll
        for (int p = lane; p < k_u4; p += 32) {
            const uint4 wv = (K != 3072 && p == lane) ? w256_0.lo : ((K != 3072 && p == lane + 32) ? w256_0.hi : ld_cs_u4(&w_u4[p]));
            __half2 sx[8];
            const __nv_bfloat162* xb = x_bf2 + (p << 3);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float2 f = __bfloat1622float2(xb[j]);
                sx[j] = __floats2half2_rn(f.x * ROWFP8_SX_INV, f.y * ROWFP8_SX_INV);
            }
            dot16_e4m3_h2_acc(wv, sx, a0, a1);
        }
        a0 = __hadd2(a0, a1);
        acc_f32 = __low2float(a0) + __high2float(a0);
    }
    const float sum = warp_reduce_sum(acc_f32) * (row_scales[n] * ROWFP8_SX_SCALE);
    if (lane == 0) {
        const __nv_bfloat16 x0_bf = __float2bfloat16_rn(sum);
        if (attn_hist == nullptr) {
            out_bf16[n] = x0_bf;
        } else {
            const float x0 = __bfloat162float(x0_bf);
            const int32_t a1_idx = ancestors[0];
            const int32_t a2_idx = ancestors[1];
            const int32_t a3_idx = ancestors[2];
            const float x1 = (a1_idx <= -2) ? __bfloat162float(attn_hist[static_cast<int64_t>(-(a1_idx + 2)) * N + n]) : 0.0f;
            const float x2 = (a2_idx <= -2) ? __bfloat162float(attn_hist[static_cast<int64_t>(-(a2_idx + 2)) * N + n]) : 0.0f;
            const float x3 = (a3_idx <= -2) ? __bfloat162float(attn_hist[static_cast<int64_t>(-(a3_idx + 2)) * N + n]) : 0.0f;
            const int hv = min(3, ctrl->seq_len);
            const __nv_bfloat16 old0 = (hv > 0) ? attn_hist[0 * N + n] : __float2bfloat16(0.0f);
            const __nv_bfloat16 old1 = (hv > 1) ? attn_hist[1 * N + n] : __float2bfloat16(0.0f);
            attn_hist[0 * N + n] = x0_bf;
            attn_hist[1 * N + n] = old0;
            attn_hist[2 * N + n] = old1;
            // Deferred race-free K/V sconv4 history commit when fused into short attention!
            if (k_hist != nullptr && n < 1024) {
                const __nv_bfloat16 ko0 = (hv > 0) ? k_hist[0 * 1024 + n] : __float2bfloat16(0.0f);
                const __nv_bfloat16 ko1 = (hv > 1) ? k_hist[1 * 1024 + n] : __float2bfloat16(0.0f);
                k_hist[0 * 1024 + n] = k_raw[n];
                k_hist[1 * 1024 + n] = ko0;
                k_hist[2 * 1024 + n] = ko1;
                const __nv_bfloat16 vo0 = (hv > 0) ? v_hist[0 * 1024 + n] : __float2bfloat16(0.0f);
                const __nv_bfloat16 vo1 = (hv > 1) ? v_hist[1 * 1024 + n] : __float2bfloat16(0.0f);
                v_hist[0 * 1024 + n] = v_raw[n];
                v_hist[1 * 1024 + n] = vo0;
                v_hist[2 * 1024 + n] = vo1;
            }
            const __nv_bfloat16* wc = attn_sconv + static_cast<int64_t>(n) * 4;
            float sc = (fmaf(__bfloat162float(wc[3]), x0, x0)
                + fmaf(__bfloat162float(wc[2]), x1,
                  fmaf(__bfloat162float(wc[1]), x2, __bfloat162float(wc[0]) * x3))) * 0.4472135955f;
            sc = __bfloat162float(__float2bfloat16_rn(sc));
            if (block_state_dst != nullptr) {
                block_state_dst[n] = resid_in[n];
                resid_out[n] = sc;
            } else {
                resid_out[n] = resid_in[n] + sc;
            }
        }
    }
    pdl_launch_dependents();
}

// LM Head RowFP8 [200058, 2304]: 8 lanes/row, 16 rows/CTA (blockDim=128), 72/8 = 9 EXACT iters!
extern "C" __global__ void gemv_rowfp8_h2_w1_f32_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_e4m3,
    const float* __restrict__ row_scales,
    float softcap,
    float* __restrict__ out,
    int N, int K
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int sub_id = tid >> 3;
    const int slane = tid & 7;
    const int n = static_cast<int>(blockIdx.x) * 16 + sub_id;

    // Asymmetric PDL: prefetch first weight chunk via Blackwell LDG.256 + row_scale BEFORE pdl_wait()!
    const int k_u8 = K >> 5; // 72 -> 72/8 = 9 EXACT contiguous 256B LDG.256 loads!
    const uint8_t* w_row = (n < N) ? (w_e4m3 + static_cast<int64_t>(n) * K) : nullptr;
    u32x8 w_cur = (w_row != nullptr && slane < k_u8) ? ld256_evict(w_row + (slane << 5)) : u32x8{make_uint4(0u,0u,0u,0u), make_uint4(0u,0u,0u,0u)};
    const float rscale = (n < N) ? (row_scales[n] * ROWFP8_SX_SCALE) : 0.0f;
    pdl_wait();

    extern __shared__ __half2 s_h2[];
    const int k_h2 = K >> 1;
    const __nv_bfloat162* xm2 = reinterpret_cast<const __nv_bfloat162*>(x);
    for (int i = tid; i < k_h2; i += 128) {
        const float2 f = __bfloat1622float2(xm2[i]);
        s_h2[(i >> 3) * 9 + (i & 7)] = __floats2half2_rn(f.x * ROWFP8_SX_INV, f.y * ROWFP8_SX_INV);
    }
    __syncthreads();
    if (n >= N) return;

    float acc = 0.0f;
    #pragma unroll
    for (int p = slane; p < k_u8; p += 8) {
        u32x8 w_nxt;
        if (p + 8 < k_u8) w_nxt = ld256_evict(w_row + ((p + 8) << 5));
        const __half2* sx0 = s_h2 + (p * 2) * 9;
        acc += dot16_e4m3_h2(w_cur.lo, sx0);
        acc += dot16_e4m3_h2(w_cur.hi, sx0 + 9);
        if (p + 8 < k_u8) w_cur = w_nxt;
    }
    float y = subwarp8_reduce_sum(acc) * rscale;
    if (slane == 0) {
        if (softcap > 0.0f) y = softcap * tanhf(y / softcap);
        out[n] = y;
    }
    pdl_launch_dependents();
}

// LM Head NVFP4 [200058, 2304]: 8 lanes/row, 16 rows/CTA (blockDim=128), 72/8 = 9 EXACT iters!
extern "C" __global__ void gemv_nvfp4_h2_w1_f32_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_bases,
    const uint32_t* __restrict__ w_offs_u32,
    float global_scale,
    float softcap,
    float* __restrict__ out,
    int N, int K
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int sub_id = tid >> 3;
    const int slane = tid & 7;
    const int n = static_cast<int>(blockIdx.x) * 16 + sub_id;

    // Asymmetric PDL: prefetch first weight chunk + base scale BEFORE pdl_wait()!
    const int k_u4 = K >> 5;     // 72
    const int k_words = K >> 7;  // 18
    const uint32_t base_x4 = (n < N) ? (static_cast<uint32_t>(w_bases[n]) * 0x01010101u) : 0u;
    const uint4* w_u4 = (n < N) ? reinterpret_cast<const uint4*>(w_packed + static_cast<int64_t>(n) * (K >> 1)) : nullptr;
    const uint32_t* s_words = (n < N) ? (w_offs_u32 + static_cast<int64_t>(n) * k_words) : nullptr;
    const uint4 v0_pre = (w_u4 != nullptr && slane < k_u4) ? ld_cs_u4(&w_u4[slane]) : make_uint4(0u, 0u, 0u, 0u);
    pdl_wait();

    __shared__ __half2 s_h2[72 * 17];
    const int k_h2 = K >> 1;
    const __nv_bfloat162* xm2 = reinterpret_cast<const __nv_bfloat162*>(x);
    for (int i = tid; i < k_h2; i += 128) {
        const float2 f = __bfloat1622float2(xm2[i]);
        s_h2[(i >> 4) * 17 + (i & 15)] = __floats2half2_rn(f.x * FUSED_SX_INV, f.y * FUSED_SX_INV);
    }
    __syncthreads();
    if (n >= N) return;

    float acc = 0.0f;
    uint4 v_cur = v0_pre;
    #pragma unroll
    for (int p = slane; p < k_u4; p += 8) {
        uint4 v_nxt;
        if (p + 8 < k_u4) v_nxt = ld_cs_u4(&w_u4[p + 8]);
        float s0, s1;
        decode_two_scales_4bit(base_x4, s_words, p, s0, s1);
        const __half2* sx = s_h2 + p * 17;
        acc = fmaf(dot16_e2m1_h2(v_cur.x, v_cur.y, sx),     s0, acc);
        acc = fmaf(dot16_e2m1_h2(v_cur.z, v_cur.w, sx + 8), s1, acc);
        if (p + 8 < k_u4) v_cur = v_nxt;
    }
    float y = subwarp8_reduce_sum(acc) * (global_scale * FUSED_SX_SCALE);
    if (slane == 0) {
        if (softcap > 0.0f) y = softcap * tanhf(y / softcap);
        out[n] = y;
    }
    pdl_launch_dependents();
}

// 100%-ACTIVE 547-CTA (16 EXACT rows/CTA, 8 lanes/row LDG.256 -> 9 exact 256B loads, 2x less s_h2 L2 traffic!)
// + Fast s_h2 broadcast (direct copy when x_is_prescaled_h16 != 0, inline RMSNorm when f32_q != null!)
// Grid: (539 SWA / 547 Global, 1, 1), Block: (128, 1, 1)
extern "C" __global__ void fused_attn_proj_rowfp8_h2_w1_kernel(
    const __nv_bfloat16* __restrict__ xq,
    const __nv_bfloat16* __restrict__ xk,
    const __nv_bfloat16* __restrict__ xv,
    int x_is_prescaled_h16,
    const float* __restrict__ f32_q,              // optional [3, 2304] mg_tmp (non-null -> inline RMSNorm!)
    const unsigned long long* __restrict__ mg_sum_sq, // optional [4]
    const __nv_bfloat16* __restrict__ nw_q,       // optional [2304]
    const __nv_bfloat16* __restrict__ nw_k,       // optional [2304]
    const __nv_bfloat16* __restrict__ nw_v,       // optional [2304]
    float eps,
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
    float* __restrict__ out_dyn_v
) {
    constexpr int K = 2304;
    constexpr int K_H2 = 1152;
    constexpr int K_U4 = 144;
    constexpr int K_U8 = 72; // 2304 / 32 = 72 -> 9 EXACT LDG.256 iters across 8 lanes!

    const int bx = static_cast<int>(blockIdx.x);   // 0..546
    const int tid = static_cast<int>(threadIdx.x); // 0..127

    int ci = 0;
    const uint8_t* mq = nullptr;
    const float* ms = nullptr;
    const __nv_bfloat16* bf_w = nullptr;
    __nv_bfloat16* out_bf = nullptr;
    float* out_f32 = nullptr;
    int r0 = 0;
    bool is_16row = (bx < 536);

    if (bx < 24) {
        ci = 0; r0 = bx * 16;
        if (wr_s != nullptr) { mq = wr_q; ms = wr_s; }
        else { bf_w = reinterpret_cast<const __nv_bfloat16*>(wr_q); }
        out_bf = out_r;
    } else if (bx < 216) {
        ci = 0; r0 = (bx - 24) * 16;
        mq = wq_q; ms = wq_s; out_bf = out_q;
    } else if (bx < 280) {
        ci = 1; r0 = (bx - 216) * 16;
        mq = wk_q; ms = wk_s; out_bf = out_k;
    } else if (bx < 344) {
        ci = 2; r0 = (bx - 280) * 16;
        mq = wv_q; ms = wv_s; out_bf = out_v;
    } else if (bx < 536) {
        ci = 0; r0 = (bx - 344) * 16;
        mq = wg_q; ms = wg_s; out_bf = out_gate;
    } else if (bx < 539) {
        ci = 0; r0 = (bx - 536) * 8;
        bf_w = ws_bf16; out_f32 = out_sinks;
    } else if (bx < 543) {
        if (k_proj_bf16 == nullptr) { pdl_launch_dependents(); return; }
        ci = 1; r0 = (bx - 539) * 8;
        bf_w = k_proj_bf16; out_f32 = out_dyn_k;
    } else if (bx < 547) {
        if (v_proj_bf16 == nullptr) { pdl_launch_dependents(); return; }
        ci = 2; r0 = (bx - 543) * 8;
        bf_w = v_proj_bf16; out_f32 = out_dyn_v;
    } else {
        pdl_launch_dependents();
        return;
    }

    const int sub_id = is_16row ? (tid >> 3) : (tid >> 4);
    const int slane  = is_16row ? (tid & 7)  : (tid & 15);
    const int local_n = r0 + sub_id;

    // Asymmetric PDL: prefetch initial static QKVGRS weights via Blackwell LDG.256 BEFORE pdl_wait()!
    u32x8 w_cur = { make_uint4(0u,0u,0u,0u), make_uint4(0u,0u,0u,0u) };
    const uint8_t* w_row = nullptr;
    if (mq != nullptr) {
        w_row = mq + static_cast<int64_t>(local_n) * K;
        w_cur = ld256_evict(w_row + (slane << 5));
    }
    pdl_wait();

    __shared__ __half2 s_h2[K_U4 * 9];
    if (f32_q != nullptr) {
        const float ir = rsqrtf(mg_sum_sq_read_det(mg_sum_sq, ci) * (1.0f / 2304.0f) + eps);
        const float2* f2 = reinterpret_cast<const float2*>(f32_q + static_cast<int64_t>(ci) * K);
        const __nv_bfloat16* nw = (ci == 0) ? nw_q : ((ci == 1) ? nw_k : nw_v);
        const __nv_bfloat162* nw2 = reinterpret_cast<const __nv_bfloat162*>(nw);
        for (int i = tid; i < K_H2; i += 128) {
            const float2 fv = f2[i];
            const float2 wv = __bfloat1622float2(nw2[i]);
            const float b0 = __bfloat162float(__float2bfloat16_rn(fv.x * ir * wv.x));
            const float b1 = __bfloat162float(__float2bfloat16_rn(fv.y * ir * wv.y));
            s_h2[(i >> 3) * 9 + (i & 7)] = __floats2half2_rn(b0 * ROWFP8_SX_INV, b1 * ROWFP8_SX_INV);
        }
    } else if (x_is_prescaled_h16 != 0) {
        const __half2* xh2 = reinterpret_cast<const __half2*>((ci == 0) ? xq : ((ci == 1) ? xk : xv));
        #pragma unroll
        for (int i = tid; i < K_H2; i += 128) {
            s_h2[(i >> 3) * 9 + (i & 7)] = xh2[i];
        }
    } else {
        const __nv_bfloat16* x_src = (ci == 0) ? xq : ((ci == 1) ? xk : xv);
        const __nv_bfloat162* xm2 = reinterpret_cast<const __nv_bfloat162*>(x_src);
        #pragma unroll
        for (int i = tid; i < K_H2; i += 128) {
            const float2 f = __bfloat1622float2(xm2[i]);
            s_h2[(i >> 3) * 9 + (i & 7)] = __floats2half2_rn(f.x * ROWFP8_SX_INV, f.y * ROWFP8_SX_INV);
        }
    }
    __syncthreads();

    float acc = 0.0f;
    float scale = ROWFP8_SX_SCALE;
    if (mq != nullptr) {
        scale *= ms[local_n];
        #pragma unroll
        for (int p = slane; p < K_U8; p += 8) {
            u32x8 w_nxt;
            if (p + 8 < K_U8) w_nxt = ld256_evict(w_row + ((p + 8) << 5));
            const __half2* sx0 = s_h2 + (p * 2) * 9;
            acc += dot16_e4m3_h2(w_cur.lo, sx0);
            acc += dot16_e4m3_h2(w_cur.hi, sx0 + 9);
            if (p + 8 < K_U8) w_cur = w_nxt;
        }
        acc = subwarp8_reduce_sum(acc);
    } else {
        const int lane_stride = is_16row ? 8 : 16;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(bf_w + static_cast<int64_t>(local_n) * K);
        for (int i = slane; i < (K >> 3); i += lane_stride) {
            const uint4 wu = ld_cs_u4(&w_u4[i]);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wu);
            const __half2* sx = s_h2 + (i >> 1) * 9 + ((i & 1) << 2);
            __half2 p = __float2half2_rn(0.0f);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 wf = __bfloat1622float2(w2[j]);
                p = __hfma2(__floats2half2_rn(wf.x, wf.y), sx[j], p);
            }
            acc += __low2float(p) + __high2float(p);
        }
        if (!is_16row) acc += __shfl_xor_sync(0xffffffffu, acc, 8);
        acc = subwarp8_reduce_sum(acc);
    }
    const float sum = acc * scale;
    if (slane == 0) {
        if (out_f32 != nullptr) out_f32[local_n] = sum;
        else out_bf[local_n] = __float2bfloat16_rn(sum);
    }
    pdl_launch_dependents();
}

// ============================================================================
// 6. ZERO-SMEM, ZERO-FENCE, ZERO-ATOMIC 64-CTA Router MatVec (+ Optional Inline RMSNorm!)
//    64 CTAs x 128 threads = 2 experts/CTA, 2 warps (64 lanes)/expert -> 4-5 uint4s/lane!
//    Top-8 selection runs FOR FREE inside w13_direct warp-0 prologue (ZERO __threadfence/atomicAdd!)
//    Grid: (64, 1, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ void moe_router_matvec_w1_kernel(
    const __nv_bfloat16* __restrict__ x,          // [2304] (used if f32_src == null)
    const float* __restrict__ f32_src,            // optional [2304] mg_tmp
    const unsigned long long* __restrict__ mg_sum_sq, // optional [1]
    const __nv_bfloat16* __restrict__ mlp_norm,   // optional [2304]
    __nv_bfloat16* __restrict__ xq_out,           // optional [2304] written by CTA 0 when f32_src != null
    float eps,
    const __nv_bfloat16* __restrict__ router_w,   // [128, 2304]
    float* __restrict__ logits_buf                // [128]
) {
    const int bid = static_cast<int>(blockIdx.x);  // 0..63
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int local_e = tid >> 6;                  // 0 or 1
    const int elane = tid & 63;                    // 0..63 (64 lanes/expert!)
    const int warp_in_e = (tid >> 5) & 1;          // 0 or 1
    const int lane = tid & 31;
    const int e = bid * 2 + local_e;

    const uint4* w_u4 = reinterpret_cast<const uint4*>(router_w + static_cast<int64_t>(e) * 2304);
    // Asymmetric PDL: prefetch L2-hot router_w BEFORE pdl_wait()!
    const uint4 w_pre0 = __ldg(&w_u4[elane]);
    const uint4 w_pre1 = __ldg(&w_u4[elane + 64]);
    pdl_wait();
    float acc = 0.0f;

    if (f32_src != nullptr) {
        const float ir = rsqrtf(mg_sum_sq_read_det(mg_sum_sq, 0) * (1.0f / 2304.0f) + eps);
        const float4* f4 = reinterpret_cast<const float4*>(f32_src);
        const __nv_bfloat162* nw2 = reinterpret_cast<const __nv_bfloat162*>(mlp_norm);
        if (bid == 0 && xq_out != nullptr) {
            __nv_bfloat162* gx2 = reinterpret_cast<__nv_bfloat162*>(xq_out);
            const float2* f2 = reinterpret_cast<const float2*>(f32_src);
            for (int i = tid; i < 1152; i += 128) {
                const float2 fv = f2[i];
                const float2 wv = __bfloat1622float2(nw2[i]);
                gx2[i] = __floats2bfloat162_rn(fv.x * ir * wv.x, fv.y * ir * wv.y);
            }
        }
        #pragma unroll
        for (int i = elane; i < 288; i += 64) {
            const uint4 wv = (i == elane) ? w_pre0 : ((i == elane + 64) ? w_pre1 : __ldg(&w_u4[i]));
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const float4 fa = f4[i * 2 + 0];
            const float4 fb = f4[i * 2 + 1];
            const float2 n0 = __bfloat1622float2(nw2[i * 4 + 0]);
            const float2 n1 = __bfloat1622float2(nw2[i * 4 + 1]);
            const float2 n2 = __bfloat1622float2(nw2[i * 4 + 2]);
            const float2 n3 = __bfloat1622float2(nw2[i * 4 + 3]);
            const float2 wf0 = __bfloat1622float2(w2[0]);
            const float2 wf1 = __bfloat1622float2(w2[1]);
            const float2 wf2 = __bfloat1622float2(w2[2]);
            const float2 wf3 = __bfloat1622float2(w2[3]);
            const float x0 = __bfloat162float(__float2bfloat16_rn(fa.x * ir * n0.x));
            const float x1 = __bfloat162float(__float2bfloat16_rn(fa.y * ir * n0.y));
            const float x2 = __bfloat162float(__float2bfloat16_rn(fa.z * ir * n1.x));
            const float x3 = __bfloat162float(__float2bfloat16_rn(fa.w * ir * n1.y));
            const float x4 = __bfloat162float(__float2bfloat16_rn(fb.x * ir * n2.x));
            const float x5 = __bfloat162float(__float2bfloat16_rn(fb.y * ir * n2.y));
            const float x6 = __bfloat162float(__float2bfloat16_rn(fb.z * ir * n3.x));
            const float x7 = __bfloat162float(__float2bfloat16_rn(fb.w * ir * n3.y));
            acc = fmaf(x0, wf0.x, fmaf(x1, wf0.y, fmaf(x2, wf1.x, fmaf(x3, wf1.y, acc))));
            acc = fmaf(x4, wf2.x, fmaf(x5, wf2.y, fmaf(x6, wf3.x, fmaf(x7, wf3.y, acc))));
        }
    } else {
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
        #pragma unroll
        for (int i = elane; i < 288; i += 64) {
            const uint4 xv = x_u4[i];
            const uint4 wv = (i == elane) ? w_pre0 : ((i == elane + 64) ? w_pre1 : __ldg(&w_u4[i]));
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 xf = __bfloat1622float2(x2[j]);
                const float2 wf = __bfloat1622float2(w2[j]);
                acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
            }
        }
    }
    const float wsum = warp_reduce_sum(acc);
    __shared__ float s_pair[2][2];
    if (lane == 0) s_pair[local_e][warp_in_e] = wsum;
    __syncthreads();
    if (tid < 2) {
        logits_buf[bid * 2 + tid] = s_pair[tid][0] + s_pair[tid][1];
    }
    pdl_launch_dependents();
}

// Legacy 16-CTA Fused Router Top-8 (kept for standalone unit tests)
extern "C" __global__ void fused_router_topk8_w1_kernel(
    const __nv_bfloat16* __restrict__ x,          // [2304] (used if f32_src == null)
    const float* __restrict__ f32_src,            // optional [2304] mg_tmp
    const unsigned long long* __restrict__ mg_sum_sq, // optional [1]
    const __nv_bfloat16* __restrict__ mlp_norm,   // optional [2304]
    __nv_bfloat16* __restrict__ xq_out,           // optional [2304] written by CTA 0 when f32_src != null
    float eps,
    const __nv_bfloat16* __restrict__ router_w,   // [128, 2304]
    const float* __restrict__ router_b,           // [128] (FP32!)
    float* __restrict__ logits_buf,               // [128]
    uint32_t* __restrict__ done_cnt,              // [1] initialized to 0
    int32_t* __restrict__ topk_idx,               // [8]
    float* __restrict__ topk_w,                   // [8]
    float route_scale
) {
    pdl_wait();
    const int bid = static_cast<int>(blockIdx.x);  // 0..15
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp_id = tid >> 5;                  // 0..7 (8 experts/CTA!)
    const int lane = tid & 31;

    __shared__ alignas(16) __nv_bfloat16 s_x[2304];
    if (f32_src != nullptr) {
        const float ir = rsqrtf(mg_sum_sq_read_det(mg_sum_sq, 0) * (1.0f / 2304.0f) + eps);
        const float2* f2 = reinterpret_cast<const float2*>(f32_src);
        const __nv_bfloat162* nw2 = reinterpret_cast<const __nv_bfloat162*>(mlp_norm);
        __nv_bfloat162* sx2 = reinterpret_cast<__nv_bfloat162*>(s_x);
        __nv_bfloat162* gx2 = reinterpret_cast<__nv_bfloat162*>(xq_out);
        for (int i = tid; i < 1152; i += 256) {
            const float2 fv = f2[i];
            const float2 wv = __bfloat1622float2(nw2[i]);
            const __nv_bfloat162 v = __floats2bfloat162_rn(fv.x * ir * wv.x, fv.y * ir * wv.y);
            sx2[i] = v;
            if (bid == 0 && gx2 != nullptr) gx2[i] = v;
        }
    } else {
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
        uint4* sx_u4 = reinterpret_cast<uint4*>(s_x);
        for (int i = tid; i < 288; i += 256) sx_u4[i] = x_u4[i];
    }
    __syncthreads();

    const int e = bid * 8 + warp_id;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(s_x);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(router_w + static_cast<int64_t>(e) * 2304);
    float acc = 0.0f;
    #pragma unroll
    for (int i = lane; i < 288; i += 32) {
        const uint4 xv = x_u4[i];
        const uint4 wv = ld_cs_u4(&w_u4[i]);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 xf = __bfloat1622float2(x2[j]);
            const float2 wf = __bfloat1622float2(w2[j]);
            acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
        }
    }
    const float wsum = warp_reduce_sum(acc);
    if (lane == 0) logits_buf[e] = wsum;
    __syncthreads();

    __shared__ int is_last;
    if (tid == 0) {
        __threadfence();
        const uint32_t ticket = atomicAdd(done_cnt, 1u);
        if (ticket == 15u) {
            *done_cnt = 0u;
            is_last = 1;
        } else {
            is_last = 0;
        }
    }
    __syncthreads();

    if (is_last && warp_id == 0) {
        router_topk8_warp0(logits_buf, router_b, topk_idx, topk_w, route_scale, lane);
    }
    pdl_launch_dependents();
}

// ============================================================================
// 7. HIGH-BANDWIDTH MESSAGE GATE CONTROLLERS (ZERO-LAUNCH mg_norm_concat + ZERO-LAUNCH ctrl_rmsnorm!)
// ============================================================================
extern "C" __global__ void message_gate_norm_concat_576_kernel(
    const float* __restrict__ h0,
    const float* __restrict__ h1,
    const float* __restrict__ h2,
    const float* __restrict__ msg_base,
    __nv_bfloat16* __restrict__ concat_out, // [nc, W, 4608]
    int W, int hidden_size, int nc, float eps
) {
    pdl_wait();
    pdl_launch_dependents();
    constexpr int NWARPS = 18;
    const int ci = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x); // 0..575
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (ci >= nc || t >= W) return;

    const float* h_ptr = (ci == 0) ? h0 : ((ci == 1) ? h1 : h2);
    const int64_t tok_stride = static_cast<int64_t>(W) * hidden_size;
    const float4* h4 = reinterpret_cast<const float4*>(h_ptr + static_cast<int64_t>(t) * hidden_size);
    const float4* m4 = reinterpret_cast<const float4*>(msg_base + static_cast<int64_t>(ci) * tok_stride + static_cast<int64_t>(t) * hidden_size);

    const float4 hv = h4[tid];
    const float4 mv = m4[tid];

    __shared__ float s_hsq[NWARPS];
    __shared__ float s_msq[NWARPS];
    __shared__ float s_ir[2];

    const float wh = warp_reduce_sum(fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, hv.w * hv.w))));
    const float wm = warp_reduce_sum(fmaf(mv.x, mv.x, fmaf(mv.y, mv.y, fmaf(mv.z, mv.z, mv.w * mv.w))));
    if (lane == 0) { s_hsq[warp_id] = wh; s_msq[warp_id] = wm; }
    __syncthreads();
    if (warp_id == 0) {
        const float th = warp_reduce_sum((lane < NWARPS) ? s_hsq[lane] : 0.0f);
        const float tm = warp_reduce_sum((lane < NWARPS) ? s_msq[lane] : 0.0f);
        if (lane == 0) {
            s_ir[0] = rsqrtf(th / static_cast<float>(hidden_size) + eps);
            s_ir[1] = rsqrtf(tm / static_cast<float>(hidden_size) + eps);
        }
    }
    __syncthreads();

    const float ir_h = s_ir[0];
    const float ir_m = s_ir[1];
    __nv_bfloat16* dst = concat_out + (static_cast<int64_t>(ci) * W + t) * (2 * hidden_size);
    __nv_bfloat162* dh2 = reinterpret_cast<__nv_bfloat162*>(dst + (tid << 2));
    __nv_bfloat162* dm2 = reinterpret_cast<__nv_bfloat162*>(dst + hidden_size + (tid << 2));
    dh2[0] = __floats2bfloat162_rn(hv.x * ir_h, hv.y * ir_h);
    dh2[1] = __floats2bfloat162_rn(hv.z * ir_h, hv.w * ir_h);
    dm2[0] = __floats2bfloat162_rn(mv.x * ir_m, mv.y * ir_m);
    dm2[1] = __floats2bfloat162_rn(mv.z * ir_m, mv.w * ir_m);
}

// 1-row/CTA RowFP8 down: [64, 4608] -> 4608/16 = 288 uint4 / 96 threads = 3 EXACT uint4s/thread!
// Supports BOTH pre-scaled __half concat (W==1, ZERO float convert!) and BF16 concat (W>1), plus zeros mg_sum_sq!
extern "C" __global__ void message_gate_down_rowfp8_multi_kernel(
    const __nv_bfloat16* __restrict__ concat,  // [nc, W, 4608] (pre-scaled __half if is_prescaled_h16 != 0!)
    const uint8_t* __restrict__ w0_q, const float* __restrict__ w0_s,
    const uint8_t* __restrict__ w1_q, const float* __restrict__ w1_s,
    const uint8_t* __restrict__ w2_q, const float* __restrict__ w2_s,
    float* __restrict__ z_out,                 // [nc, W, 64]
    unsigned long long* __restrict__ mg_sum_sq, // optional [4] zeroed by CTA (0,0,0)!
    int W, int hidden_size, int rank, int nc, int is_prescaled_h16
) {
    const int r = static_cast<int>(blockIdx.x);
    const int ci = static_cast<int>(blockIdx.y);
    const int t = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x); // 0..95
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (r >= rank || ci >= nc || t >= W) return;

    const int K = 2 * hidden_size; // 4608
    const uint8_t* wq = (ci == 0) ? w0_q : ((ci == 1) ? w1_q : w2_q);
    const float* ws = (ci == 0) ? w0_s : ((ci == 1) ? w1_s : w2_s);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(wq + static_cast<int64_t>(r) * K);
    // Asymmetric PDL: pre-stream ALL 3 uint4s of controller down row BEFORE pdl_wait()!
    const uint4 wu0 = __ldg(&w_u4[tid]);
    const uint4 wu1 = __ldg(&w_u4[tid + 96]);
    const uint4 wu2 = __ldg(&w_u4[tid + 192]);
    pdl_wait();
    pdl_launch_dependents();

    if (mg_sum_sq != nullptr && r == 0 && ci == 0 && t == 0 && tid < 4) {
        mg_sum_sq[tid] = 0ULL;
    }

    const __nv_bfloat16* xc = concat + (static_cast<int64_t>(ci) * W + t) * K;
    float acc = 0.0f;
    if (is_prescaled_h16 != 0) {
        const __half2* xh2 = reinterpret_cast<const __half2*>(xc);
        acc += dot16_e4m3_h2(wu0, xh2 + (tid << 3));
        acc += dot16_e4m3_h2(wu1, xh2 + ((tid + 96) << 3));
        acc += dot16_e4m3_h2(wu2, xh2 + ((tid + 192) << 3));
    } else {
        const uint4 wus[3] = { wu0, wu1, wu2 };
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            const int i = tid + s * 96;
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(xc + (i << 4));
            __half2 sx[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float2 xf = __bfloat1622float2(x2[j]);
                sx[j] = __floats2half2_rn(xf.x * ROWFP8_SX_INV, xf.y * ROWFP8_SX_INV);
            }
            acc += dot16_e4m3_h2(wus[s], sx);
        }
    }
    __shared__ float s_w[3];
    const float wsum = warp_reduce_sum(acc);
    if (lane == 0) s_w[warp_id] = wsum;
    __syncthreads();
    if (tid == 0) {
        const float v = (s_w[0] + s_w[1] + s_w[2]) * (ws[r] * ROWFP8_SX_SCALE);
        z_out[(static_cast<int64_t>(ci) * W + t) * rank + r] = v;
    }
}

// 4-lane/row RowFP8 apply (+ optional atomicAdd(mg_sum_sq[ci]) for ZERO-LAUNCH inline RMSNorm!)
// Grid: (ceil(2304/32) = 72, nc, W), Block: (128, 1, 1)
extern "C" __global__ void message_gate_apply_rowfp8_multi_kernel(
    const float* __restrict__ h0,
    const float* __restrict__ h1,
    const float* __restrict__ h2,
    const float* __restrict__ msg_base,
    const float* __restrict__ z_in,            // [nc, W, 64]
    const uint8_t* __restrict__ wf0_q, const float* __restrict__ wf0_s,
    const uint8_t* __restrict__ wf1_q, const float* __restrict__ wf1_s,
    const uint8_t* __restrict__ wf2_q, const float* __restrict__ wf2_s,
    const uint8_t* __restrict__ wg0_q, const float* __restrict__ wg0_s,
    const uint8_t* __restrict__ wg1_q, const float* __restrict__ wg1_s,
    const uint8_t* __restrict__ wg2_q, const float* __restrict__ wg2_s,
    float* __restrict__ out_base,              // [nc, W, 2304]
    unsigned long long* __restrict__ mg_sum_sq, // optional [4] (non-null when W==1!)
    int W, int hidden_size, int rank, int nc
) {
    const int ci = static_cast<int>(blockIdx.y);
    const int t = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int sub_id = tid >> 2;                  // 0..31 (32 rows/CTA)
    const int qlane = tid & 3;                    // 0..3  (4 lanes/row -> 1 uint4/lane!)
    const int c = static_cast<int>(blockIdx.x) * 32 + sub_id;
    if (ci >= nc || t >= W) return;

    const bool active = (c < hidden_size);
    const uint8_t* wfq = (ci == 0) ? wf0_q : ((ci == 1) ? wf1_q : wf2_q);
    const float*   wfs = (ci == 0) ? wf0_s : ((ci == 1) ? wf1_s : wf2_s);
    const uint8_t* wgq = (ci == 0) ? wg0_q : ((ci == 1) ? wg1_q : wg2_q);
    const float*   wgs = (ci == 0) ? wg0_s : ((ci == 1) ? wg1_s : wg2_s);
    // Asymmetric PDL: pre-stream ALL 64 K forget/gain weights BEFORE pdl_wait()!
    uint4 wf_v = make_uint4(0u, 0u, 0u, 0u);
    uint4 wg_v = make_uint4(0u, 0u, 0u, 0u);
    if (active) {
        const uint4* wf_u4 = reinterpret_cast<const uint4*>(wfq + static_cast<int64_t>(c) * rank);
        const uint4* wg_u4 = reinterpret_cast<const uint4*>(wgq + static_cast<int64_t>(c) * rank);
        wf_v = __ldg(&wf_u4[qlane]);
        wg_v = __ldg(&wg_u4[qlane]);
    }
    pdl_wait();
    pdl_launch_dependents();

    __shared__ __half2 s_z[32]; // 64 floats -> 32 half2!
    if (tid < 32) {
        const float* zp = z_in + (static_cast<int64_t>(ci) * W + t) * rank;
        s_z[tid] = __floats2half2_rn(zp[tid * 2] * ROWFP8_SX_INV, zp[tid * 2 + 1] * ROWFP8_SX_INV);
    }
    __syncthreads();

    float df = 0.0f, dg = 0.0f;
    if (active) {
        df = dot16_e4m3_h2(wf_v, s_z + qlane * 8);
        dg = dot16_e4m3_h2(wg_v, s_z + qlane * 8);
    }
    const float sf = subwarp4_reduce_sum(df);
    const float sg = subwarp4_reduce_sum(dg);

    float sq_val = 0.0f;
    if (active && qlane == 0) {
        const float fl = sf * (wfs[c] * ROWFP8_SX_SCALE);
        const float gl = sg * (wgs[c] * ROWFP8_SX_SCALE);
        const float f = tanhf(fl);
        const float g = tanhf(gl);
        const float* h_ptr = (ci == 0) ? h0 : ((ci == 1) ? h1 : h2);
        const int64_t tok_stride = static_cast<int64_t>(W) * hidden_size;
        const float hv = h_ptr[static_cast<int64_t>(t) * hidden_size + c];
        const float mv = msg_base[static_cast<int64_t>(ci) * tok_stride + static_cast<int64_t>(t) * hidden_size + c];
        const float y = fmaf(1.0f - f, hv, g * mv);
        out_base[static_cast<int64_t>(ci) * tok_stride + static_cast<int64_t>(t) * hidden_size + c] = y;
        sq_val = y * y;
    }
    if (mg_sum_sq != nullptr) {
        __shared__ float s_sq4[4];
        const float wsq = warp_reduce_sum(sq_val);
        if (lane == 0) s_sq4[warp_id] = wsq;
        __syncthreads();
        if (tid == 0) {
            mg_sum_sq_add_det(mg_sum_sq, ci, s_sq4[0] + s_sq4[1] + s_sq4[2] + s_sq4[3]);
        }
    }
}

// ============================================================================
// 11. Single-Launch 3x Pass-Reset State Copy (Replaces 3 memcpy_dtod_async -> -4 graph nodes!)
//     Grid: (W, 1, 1), Block: (576, 1, 1)
// ============================================================================
extern "C" __global__ void pass_reset_copy_3x_kernel(
    float* __restrict__ prev_block,
    const float* __restrict__ block_src,
    float* __restrict__ prev_h,
    float* __restrict__ h,
    const float* __restrict__ pre_loop_h,
    int W
) {
    pdl_wait();
    pdl_launch_dependents();
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (t >= W) return;
    const int64_t off = static_cast<int64_t>(t) * 576 + tid;
    reinterpret_cast<float4*>(prev_block)[off] = reinterpret_cast<const float4*>(block_src)[off];
    const float4 hv = reinterpret_cast<const float4*>(h)[off];
    reinterpret_cast<float4*>(prev_h)[off] = hv;
    reinterpret_cast<float4*>(h)[off] = reinterpret_cast<const float4*>(pre_loop_h)[off];
}
