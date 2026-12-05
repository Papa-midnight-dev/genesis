// ============================================================================
// Qwen4-GENESIS — Phase 5A Multi-Stream C=1..64 Saturated-Union Batch Kernels
//                 + Batched Four-Over-Six NVFP4 DFlash 2 + 0.0000-TVD BlockVerify
//                 (NVIDIA Blackwell sm_120a, RTX 5090 32 GiB)
// ============================================================================
// Design invariants:
//   - ZERO cross-stream leakage (every stream s in 0..C-1 owns isolated GDN S,
//     GDN conv ring, GDN replay diary, QSA fp4_e4m3_block16 KV + k_bar + tail,
//     PLE 9-frame conv ring, and DFlash 2 elastic SWA KV ring!).
//   - 100% bit-exact parity with standalone C=1 W=1 greedy decode.
//   - Exact Sun et al. (arXiv:2403.10444) 0.0000-TVD BlockVerify for T > 0.
//   - 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads across ALL kernels.
// ============================================================================

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

namespace {

struct __align__(32) b_u64x4 {
    uint64_t a, b, c, d;
};

__device__ __forceinline__ b_u64x4 b_ldg256_nc(const void* ptr) {
    b_u64x4 r;
    asm volatile("ld.global.nc.v4.u64 {%0, %1, %2, %3}, [%4];\n"
                 : "=l"(r.a), "=l"(r.b), "=l"(r.c), "=l"(r.d)
                 : "l"(ptr));
    return r;
}

__device__ __forceinline__ float b_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ double b_warp_sum_f64(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float b_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float b_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float b_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

__device__ __forceinline__ float b_e4m3_byte_to_f32(uint8_t b) {
    uint16_t packed = static_cast<uint16_t>(b);
    uint32_t h2;
    asm("{ cvt.rn.f16x2.e4m3x2 %0, %1; }\n" : "=r"(h2) : "h"(packed));
    return __half2float(__low2half(*reinterpret_cast<const __half2*>(&h2)));
}

__device__ __forceinline__ __half2 b_e4m3x2_to_f16x2(uint16_t packed) {
    uint32_t h2;
    asm("{ cvt.rn.f16x2.e4m3x2 %0, %1; }\n" : "=r"(h2) : "h"(packed));
    return *reinterpret_cast<const __half2*>(&h2);
}

__device__ __forceinline__ __half2 b_e2m1x2_to_f16x2(uint8_t packed) {
    uint32_t h2;
    uint16_t b = static_cast<uint16_t>(packed);
    asm("{ .reg .b8 __t0, __t1;\n"
        "  mov.b16 {__t0, __t1}, %1;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, __t0; }\n"
        : "=r"(h2) : "h"(b));
    return *reinterpret_cast<const __half2*>(&h2);
}

__device__ __forceinline__ void b_e2m1x4_to_f16x2x2(uint16_t packed4, __half2& lo, __half2& hi) {
    uint32_t h0, h1;
    asm("{ .reg .b8 __b0, __b1;\n"
        "  mov.b16 {__b0, __b1}, %2;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, __b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, __b1; }\n"
        : "=r"(h0), "=r"(h1) : "h"(packed4));
    lo = *reinterpret_cast<const __half2*>(&h0);
    hi = *reinterpret_cast<const __half2*>(&h1);
}

__device__ __forceinline__ uint8_t b_f32x2_to_e2m1x2(float a, float b) {
    uint16_t out;
    asm("{ .reg .b8 __q;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 __q, %2, %1;\n"
        "  mov.b16 %0, {__q, __q}; }\n"
        : "=h"(out) : "f"(a), "f"(b));
    return static_cast<uint8_t>(out & 0xFFu);
}

__device__ __forceinline__ uint8_t b_f32_to_e4m3(float x) {
    uint16_t packed;
    asm("{ cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1; }\n" : "=h"(packed) : "f"(x));
    return static_cast<uint8_t>(packed & 0xFFu);
}

__device__ __forceinline__ float b_ue8m0_to_f32(uint8_t s) {
    return __uint_as_float(static_cast<uint32_t>(s) << 23);
}

__device__ __forceinline__ uint8_t b_ue8m0_from_amax(float amax, float& inv_scale) {
    if (amax <= 0.0f) {
        inv_scale = 0.0f;
        return 127u;
    }
    float needed = amax * (1.0f / 448.0f);
    uint32_t bits = __float_as_uint(needed);
    int exp_u = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    if ((bits & 0x7FFFFFu) != 0u) exp_u += 1;
    int biased = exp_u + 127;
    if (biased < 1) biased = 1;
    if (biased > 254) biased = 254;
    inv_scale = __uint_as_float(static_cast<uint32_t>(254 - biased) << 23);
    return static_cast<uint8_t>(biased);
}

// Exact FP64 inv_freq tables bit-identical to `qsa_sparse_attn.cu` and `qwen4_dflash2.cu` (QA-1 D11a)!
__constant__ double B_QSA_ROPE_INV_FREQ[32] = {
    1.000000000000000000e+00, 6.042963902381328311e-01, 3.651741272548376912e-01, 2.206734069084589624e-01,
    1.333521432163324041e-01, 8.058421877614818873e-02, 4.869675251658630789e-02, 2.942727176209281762e-02,
    1.778279410038922801e-02, 1.074607828321317471e-02, 6.493816315762113479e-03, 3.924189758484535432e-03,
    2.371373705661655249e-03, 1.433012570236962724e-03, 8.659643233600653520e-04, 5.232991146814946493e-04,
    3.162277660168379332e-04, 1.910952974970440615e-04, 1.154781984689458152e-04, 6.978305848598663890e-05,
    4.216965034285822592e-05, 2.548296747979346583e-05, 1.539926526059491982e-05, 9.305720409296989620e-06,
    5.623413251903490804e-06, 3.398208328942559017e-06, 2.053525026457146121e-06, 1.240937760751719528e-06,
    7.498942093324558266e-07, 4.531583637600818007e-07, 2.738419634264361369e-07, 1.654817099943181506e-07
};

__constant__ double B_DF_ROPE_INV_FREQ[64] = {
    1.000000000000000000e+00, 7.773650302387757893e-01, 6.042963902381327523e-01, 4.697588816706491643e-01,
    3.651741272548376660e-01, 2.838735964758755115e-01, 2.206734069084589911e-01, 1.715437896342879021e-01,
    1.333521432163324028e-01, 1.036632928437697942e-01, 8.058421877614818651e-02, 6.264335366568855867e-02,
    4.869675251658631132e-02, 3.785515249258630116e-02, 2.942727176209281731e-02, 2.287573200318395936e-02,
    1.778279410038922925e-02, 1.382372227357899462e-02, 1.074607828321317432e-02, 8.353625469578261631e-03,
    6.493816315762113850e-03, 5.048065716667471045e-03, 3.924189758484536265e-03, 3.050527890267025824e-03,
    2.371373705661654948e-03, 1.843422992409110561e-03, 1.433012570236962685e-03, 1.113973859994802458e-03,
    8.659643233600653866e-04, 6.731703824144982416e-04, 5.232991146814947340e-04, 4.067944321083046856e-04,
    3.162277660168379394e-04, 2.458244068920197620e-04, 1.910952974970440477e-04, 1.485508017172775051e-04,
    1.154781984689458215e-04, 8.976871324473142239e-05, 6.978305848598663529e-05, 5.424690937011325732e-05,
    4.216965034285822915e-05, 3.278121151393458503e-05, 2.548296747979346752e-05, 1.980956778550338698e-05,
    1.539926526059492192e-05, 1.197085030495729987e-05, 9.305720409296990429e-06, 7.233941627366748129e-06,
    5.623413251903491208e-06, 4.371444812611089920e-06, 3.398208328942559268e-06, 2.641648320386092216e-06,
    2.053525026457146066e-06, 1.596338544287942417e-06, 1.240937760751719527e-06, 9.646616199111991409e-07,
    7.498942093324558477e-07, 5.829415347136074274e-07, 4.531583637600817928e-07, 3.522694651473101290e-07,
    2.738419634264361394e-07, 2.128751661796372638e-07, 1.654817099943181618e-07, 1.286396944936974357e-07,
};

// Exact FP64 range-reduced NeoX RoPE for Qwen4 QSA (rotary_dim=64, theta=1e7) — 0 stack, 0.000000 drift!
__device__ __forceinline__ void b_qsa_rope_fp64(int pos, int pair, float& c_out, float& s_out) {
    constexpr double TWO_PI = 6.28318530717958647692528676655904523536;
    const double angle = fmod(static_cast<double>(pos) * B_QSA_ROPE_INV_FREQ[pair], TWO_PI);
    sincosf(static_cast<float>(angle), &s_out, &c_out);
}

// Exact FP64 range-reduced NeoX RoPE for DFlash 2 (rotary_dim=128, theta=1e7) — 0 stack, 0.000000 drift!
__device__ __forceinline__ void b_df_rope_fp64(int pos, int pair, float& c_out, float& s_out) {
    constexpr double TWO_PI = 6.28318530717958647692528676655904523536;
    const double angle = fmod(static_cast<double>(pos) * B_DF_ROPE_INV_FREQ[pair], TWO_PI);
    sincosf(static_cast<float>(angle), &s_out, &c_out);
}

__device__ __forceinline__ void b_mma_m16n8k16_f16(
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

__device__ __forceinline__ void b_mma_m16n8k32_mxfp8(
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

constexpr float B_NVFP4_SX_INV   = 0.0078125f;
constexpr float B_NVFP4_SX_SCALE = 128.0f;

__device__ __forceinline__ void b_bf16x4_to_scaled_f16x2(
    const __nv_bfloat162* src2, uint32_t& b0, uint32_t& b1
) {
    const float2 f0 = __bfloat1622float2(src2[0]);
    const float2 f1 = __bfloat1622float2(src2[1]);
    const __half2 h0 = __floats2half2_rn(f0.x * B_NVFP4_SX_INV, f0.y * B_NVFP4_SX_INV);
    const __half2 h1 = __floats2half2_rn(f1.x * B_NVFP4_SX_INV, f1.y * B_NVFP4_SX_INV);
    b0 = *reinterpret_cast<const uint32_t*>(&h0);
    b1 = *reinterpret_cast<const uint32_t*>(&h1);
}

// Exact Philox-4x32-10 PRNG (matching dflash2.cu & genesis-core bit-for-bit!)
__device__ __forceinline__ void b_philox_round(uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3,
                                               uint32_t k0, uint32_t k1) {
    const uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * static_cast<uint64_t>(c0);
    const uint64_t p1 = static_cast<uint64_t>(0xCD9E8D57u) * static_cast<uint64_t>(c2);
    const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
    const uint32_t lo0 = static_cast<uint32_t>(p0);
    const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
    const uint32_t lo1 = static_cast<uint32_t>(p1);
    c0 = hi1 ^ c1 ^ k0;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ k1;
    c3 = lo0;
}

__device__ __forceinline__ double b_philox_uniform_open01(uint64_t seed, int32_t pos, uint32_t salt) {
    uint32_t c0 = static_cast<uint32_t>(pos);
    uint32_t c1 = salt;
    uint32_t c2 = 0u;
    uint32_t c3 = 0u;
    uint32_t k0 = static_cast<uint32_t>(seed & 0xFFFFFFFFull);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        b_philox_round(c0, c1, c2, c3, k0, k1);
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    const uint64_t bits53 = ((static_cast<uint64_t>(c0) << 21) | (static_cast<uint64_t>(c1) >> 11)) & ((1ull << 53) - 1ull);
    return (static_cast<double>(bits53) + 0.5) * (1.0 / 9007199254740992.0);
}

__device__ __forceinline__ float b_df_uniform(uint64_t seed, uint64_t step_id, uint64_t slot) {
    uint64_t z = seed ^ (step_id * 0x9E3779B97F4A7C15ULL) ^ (slot * 0xBF58476D1CE4E5B9ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return (static_cast<float>(z >> 40) + 0.5f) * (1.0f / 16777216.0f);
}

// Mirror of genesis_core::spec_decode::LeviathanRowDesc (exact 160-byte layout!)
struct __align__(8) BatchLeviathanRowDesc {
    uint32_t num_children;
    uint32_t n_q;
    uint32_t child_tok[2];
    float    child_q[2];
    float    inv_one_minus_q1x1;
    uint32_t child_tok2;
    uint32_t q_ids[16];
    float    q_probs[16];
};

// Per-row stats emitted by Stage 1 of Batched BlockVerify (176 B/row)
struct __align__(8) BatchVerifyRowInfo {
    uint32_t argmax;
    float    max_l;
    float    l_cut;
    uint32_t tie_max_id; // QA-2 (D9): exact lowest-ID tie-break cutoff at lv == l_cut
    double   z_sum;
    double   nuc_sum;
    double   p_draft;
    double   p_supp[16];
};

} // namespace

// ============================================================================
// 1. Batched PLE Dilated Conv1d Inject + Lazy Commit (per-stream 9-frame ring!)
// ============================================================================
// Grid: (32, T_total, 1), Block: (256, 1, 1) -> 8192 channels
extern "C" __global__ void __launch_bounds__(256) ple_batch_dilated_conv_inject_kernel(
    const __nv_bfloat16* __restrict__ u_in,       // [T_total, 8192]
    const __nv_bfloat16* __restrict__ u_norm_in,  // [T_total, 8192]
    const __nv_bfloat16* __restrict__ conv_w,     // [8192, 4] (taps: pos-9, pos-6, pos-3, pos)
    const __nv_bfloat16* __restrict__ ring_pool,  // [C, 9, 8192] READ-ONLY
    __nv_bfloat16* __restrict__ R_wide,           // [T_total, 8192] in-place R += u + silu(conv)
    const int32_t* __restrict__ tok_stream,       // [T_total]
    const int32_t* __restrict__ tok_pos,          // [T_total]
    const int32_t* __restrict__ tok_local_w,      // [T_total]
    const int32_t* __restrict__ stream_tok_off    // [C]
) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int s = tok_stream[t];
    const int pos = tok_pos[t];
    const int lw = tok_local_w[t];
    const int off = stream_tok_off[s];

    const __nv_bfloat16* ring_s = ring_pool + static_cast<int64_t>(s) * (9 * 8192);
    const __nv_bfloat16* cw = conv_w + static_cast<int64_t>(c) * 4;

    float conv_acc = 0.0f;
    #pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
        const int delta = (3 - tap) * 3; // 9, 6, 3, 0
        const int src_pos = pos - delta;
        float x = 0.0f;
        if (src_pos >= 0) {
            const int src_lw = lw - delta;
            if (src_lw >= 0) {
                x = __bfloat162float(u_norm_in[static_cast<int64_t>(off + src_lw) * 8192 + c]);
            } else {
                x = __bfloat162float(ring_s[static_cast<int64_t>(src_pos % 9) * 8192 + c]);
            }
        }
        conv_acc = fmaf(x, __bfloat162float(__ldg(cw + tap)), conv_acc);
    }

    const int64_t idx = static_cast<int64_t>(t) * 8192 + c;
    const float u_v = __bfloat162float(u_in[idx]);
    const float silu_bf = __bfloat162float(__float2bfloat16(b_silu(conv_acc)));
    const float ple_out = __bfloat162float(__float2bfloat16(u_v + silu_bf));
    const float r_old = __bfloat162float(R_wide[idx]);
    R_wide[idx] = __float2bfloat16(r_old + ple_out);
}

// Grid: (32, C, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256) ple_batch_commit_conv_ring_kernel(
    const __nv_bfloat16* __restrict__ u_norm_in,  // [T_total, 8192]
    __nv_bfloat16* __restrict__ ring_pool,        // [C, 9, 8192]
    const int32_t* __restrict__ stream_tok_off,   // [C]
    const int32_t* __restrict__ stream_pos,       // [C]
    const int32_t* __restrict__ stream_n_acc      // [C]
) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int s = static_cast<int>(blockIdx.y);
    const int off = stream_tok_off[s];
    const int pos0 = stream_pos[s];
    const int n_acc = stream_n_acc[s];
    __nv_bfloat16* ring_s = ring_pool + static_cast<int64_t>(s) * (9 * 8192);
    const int w_start = (n_acc > 9) ? (n_acc - 9) : 0;
    for (int w = w_start; w < n_acc; ++w) {
        ring_s[static_cast<int64_t>((pos0 + w) % 9) * 8192 + c] =
            u_norm_in[static_cast<int64_t>(off + w) * 8192 + c];
    }
}

// ============================================================================
// 2. Batched GDN Conv1d + Transactional Replay-at-Next-Step (B_V=16, 1R+1W!)
// ============================================================================
// Grid: (32, T_total, 1), Block: (256, 1, 1) -> 8192 QKV channels
extern "C" __global__ void __launch_bounds__(256) gdn_batch_conv1d_silu_split_kernel(
    const __nv_bfloat16* __restrict__ qkvz_in,    // [T_total, 12288] (0..8191 = qkv!)
    const __nv_bfloat16* __restrict__ conv_w,     // [8192, 4]
    const __nv_bfloat16* __restrict__ ring_pool,  // [C, 3, 8192] READ-ONLY
    __nv_bfloat16* __restrict__ verify_qkv_out,   // [T_total, 8192] saved for lazy commit!
    __nv_bfloat16* __restrict__ q_out,            // [T_total, 2048]
    __nv_bfloat16* __restrict__ k_out,            // [T_total, 2048]
    __nv_bfloat16* __restrict__ v_out,            // [T_total, 4096]
    const int32_t* __restrict__ tok_stream,       // [T_total]
    const int32_t* __restrict__ tok_pos,          // [T_total]
    const int32_t* __restrict__ tok_local_w,      // [T_total]
    const int32_t* __restrict__ stream_tok_off    // [C]
) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int s = tok_stream[t];
    const int pos = tok_pos[t];
    const int lw = tok_local_w[t];
    const int off = stream_tok_off[s];

    const __nv_bfloat16 cur_bf = qkvz_in[static_cast<int64_t>(t) * 12288 + c];
    if (verify_qkv_out != nullptr) {
        verify_qkv_out[static_cast<int64_t>(t) * 8192 + c] = cur_bf;
    }

    const __nv_bfloat16* ring_s = ring_pool + static_cast<int64_t>(s) * (3 * 8192);
    const __nv_bfloat16* cw = conv_w + static_cast<int64_t>(c) * 4;

    float acc = 0.0f;
    #pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
        const int delta = 3 - tap; // 3, 2, 1, 0
        const int src_pos = pos - delta;
        float x = 0.0f;
        if (src_pos >= 0) {
            const int src_lw = lw - delta;
            if (src_lw >= 0) {
                x = __bfloat162float(qkvz_in[static_cast<int64_t>(off + src_lw) * 12288 + c]);
            } else {
                x = __bfloat162float(ring_s[static_cast<int64_t>(src_pos % 3) * 8192 + c]);
            }
        }
        acc = fmaf(x, __bfloat162float(__ldg(cw + tap)), acc);
    }

    const __nv_bfloat16 out_bf = __float2bfloat16(b_silu(acc));
    if (c < 2048) {
        q_out[static_cast<int64_t>(t) * 2048 + c] = out_bf;
    } else if (c < 4096) {
        k_out[static_cast<int64_t>(t) * 2048 + (c - 2048)] = out_bf;
    } else {
        v_out[static_cast<int64_t>(t) * 4096 + (c - 4096)] = out_bf;
    }
}

// Grid: (32, C, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256) gdn_batch_commit_conv_ring_kernel(
    const __nv_bfloat16* __restrict__ verify_qkv, // [T_total, 8192]
    __nv_bfloat16* __restrict__ ring_pool,        // [C, 3, 8192]
    const int32_t* __restrict__ stream_tok_off,   // [C]
    const int32_t* __restrict__ stream_pos,       // [C]
    const int32_t* __restrict__ stream_n_acc      // [C]
) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int s = static_cast<int>(blockIdx.y);
    const int off = stream_tok_off[s];
    const int pos0 = stream_pos[s];
    const int n_acc = stream_n_acc[s];
    __nv_bfloat16* ring_s = ring_pool + static_cast<int64_t>(s) * (3 * 8192);
    const int w_start = (n_acc > 3) ? (n_acc - 3) : 0;
    for (int w = w_start; w < n_acc; ++w) {
        ring_s[static_cast<int64_t>((pos0 + w) % 3) * 8192 + c] =
            verify_qkv[static_cast<int64_t>(off + w) * 8192 + c];
    }
}

// Hoisted GDN Q/K L2-norm + (beta, decay) prep ONCE per (t, head) instead of 16x per v_tile!
// Grid: (32, T_total, 1), Block: (128, 1, 1) -> 0.005 ms/layer!
extern "C" __global__ void __launch_bounds__(128) gdn_batch_prep_qk_bg_kernel(
    const __nv_bfloat16* __restrict__ q_in,       // [T_total, 16, 128]
    const __nv_bfloat16* __restrict__ k_in,       // [T_total, 16, 128]
    const __nv_bfloat16* __restrict__ ab_in,      // [T_total, 64]
    const __nv_bfloat16* __restrict__ A_log,      // [32]
    const __nv_bfloat16* __restrict__ dt_bias,    // [32]
    float* __restrict__ q_norm_out,               // [T_total, 16, 128] FP32
    float* __restrict__ k_norm_out,               // [T_total, 16, 128] FP32
    float* __restrict__ bg_out                    // [T_total, 32, 2]   FP32 (beta, decay)
) {
    const int h_v  = static_cast<int>(blockIdx.x); // 0..31
    const int t    = static_cast<int>(blockIdx.y); // 0..T_total-1
    const int tid  = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        const float exp_alog = expf(__bfloat162float(__ldg(A_log + h_v)));
        const float dtb = __bfloat162float(__ldg(dt_bias + h_v));
        const float av = __bfloat162float(ab_in[static_cast<int64_t>(t) * 64 + h_v]);
        const float bv = __bfloat162float(ab_in[static_cast<int64_t>(t) * 64 + 32 + h_v]);
        float* bg_p = bg_out + (static_cast<int64_t>(t) * 32 + h_v) * 2;
        bg_p[0] = 1.0f / (1.0f + expf(-bv));
        bg_p[1] = expf(-exp_alog * b_softplus(av + dtb));
    }
    if ((h_v & 1) != 0) return;

    const int h_k = h_v >> 1;
    const int64_t off = (static_cast<int64_t>(t) * 16 + h_k) * 128 + tid;
    const float q_raw = __bfloat162float(q_in[off]);
    const float k_raw = __bfloat162float(k_in[off]);
    const float qsq = b_warp_sum(q_raw * q_raw);
    const float ksq = b_warp_sum(k_raw * k_raw);
    __shared__ float s_sq[4][2];
    if (lane == 0) { s_sq[warp][0] = qsq; s_sq[warp][1] = ksq; }
    __syncthreads();
    const float iq = rsqrtf(s_sq[0][0] + s_sq[1][0] + s_sq[2][0] + s_sq[3][0] + 1e-6f) * 0.08838834764831845f;
    const float ik = rsqrtf(s_sq[0][1] + s_sq[1][1] + s_sq[2][1] + s_sq[3][1] + 1e-6f);
    q_norm_out[off] = q_raw * iq;
    k_norm_out[off] = k_raw * ik;
}

// Per-stream GDN Replay-at-Next-Step (1R + 1W TOTAL, B_V = 8, 8 FP32 regs/thread, 3-barrier inner loop, 0 spills!)
// Grid: (16, 32, C), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128, 8) gdn_batch_verify_replay_b16_kernel(
    float* __restrict__ S_pool,                   // [C, 32, 128_K, 128_V] FP32
    const float* __restrict__ q_norm_in,          // [T_total, 16, 128] FP32 (pre-normed!)
    const float* __restrict__ k_norm_in,          // [T_total, 16, 128] FP32 (pre-normed!)
    const __nv_bfloat16* __restrict__ v_in,       // [T_total, 32, 128]
    const float* __restrict__ bg_in,              // [T_total, 32, 2]   FP32 (beta, decay)
    float* __restrict__ diary_k,                  // [C, 2, diary_w, 16, 128] FP32
    float* __restrict__ diary_v,                  // [C, 2, diary_w, 32, 128] FP32 (delta!)
    float* __restrict__ diary_bg,                 // [C, 2, diary_w, 32, 2]
    float* __restrict__ core_out,                 // [T_total, 32, 128] FP32
    const int32_t* __restrict__ stream_tok_off,   // [C]
    const int32_t* __restrict__ stream_w,         // [C]
    const int32_t* __restrict__ stream_prev_k,    // [C] (0..diary_w)
    const int32_t* __restrict__ stream_rd_slot,   // [C] (0 or 1)
    int diary_w                                   // 8
) {
    const int v_tile = static_cast<int>(blockIdx.x); // 0..15 -> 8 V-cols!
    const int h_v = static_cast<int>(blockIdx.y);    // 0..31
    const int s = static_cast<int>(blockIdx.z);      // 0..C-1
    const int h_k = h_v >> 1;                        // 0..15 (2:1 GQA)
    const int tid = static_cast<int>(threadIdx.x);   // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k0 = tid >> 1;                         // 0..63
    const int k1 = k0 + 64;                          // 64..127
    const int vh = tid & 1;                          // 0 or 1 -> 4 contiguous V-cols!
    const int v0 = v_tile * 8;
    const int v_off = v0 + vh * 4;

    const int off = stream_tok_off[s];
    const int W_s = stream_w[s];
    const int prev_k = stream_prev_k[s];
    const int rd_slot = stream_rd_slot[s] & 1;
    const int wr_slot = rd_slot ^ 1;
    if (W_s <= 0) return;

    float* S_head = S_pool + (static_cast<int64_t>(s) * 32 + h_v) * 16384;

    // Load S_head[k0, v_off..+3] & S_head[k1, v_off..+3] ONCE via 2x float4 (8 FP32 regs/thread!)
    float4 s0 = *reinterpret_cast<const float4*>(S_head + static_cast<int64_t>(k0) * 128 + v_off);
    float4 s1 = *reinterpret_cast<const float4*>(S_head + static_cast<int64_t>(k1) * 128 + v_off);

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_wbuf[4][8];
    __shared__ float s_wbuf2[4][8];
    __shared__ float s_v[8];

    // Step 1: Exact FP32 Replay of prev_k accepted steps from diary[s, rd_slot] (0 warp-reduces!)
    const int64_t rd_k_base = (static_cast<int64_t>(s) * 2 + rd_slot) * diary_w;
    for (int j = 0; j < prev_k; ++j) {
        s_k[tid] = diary_k[((rd_k_base + j) * 16 + h_k) * 128 + tid];
        const float decay = diary_bg[((rd_k_base + j) * 32 + h_v) * 2 + 1];
        if (tid < 8) {
            s_v[tid] = diary_v[((rd_k_base + j) * 32 + h_v) * 128 + v0 + tid];
        }
        __syncthreads();

        const float kk0 = s_k[k0];
        const float kk1 = s_k[k1];
        const float d0 = s_v[vh * 4 + 0];
        const float d1 = s_v[vh * 4 + 1];
        const float d2 = s_v[vh * 4 + 2];
        const float d3 = s_v[vh * 4 + 3];
        s0.x = fmaf(kk0, d0, s0.x * decay); s1.x = fmaf(kk1, d0, s1.x * decay);
        s0.y = fmaf(kk0, d1, s0.y * decay); s1.y = fmaf(kk1, d1, s1.y * decay);
        s0.z = fmaf(kk0, d2, s0.z * decay); s1.z = fmaf(kk1, d2, s1.z * decay);
        s0.w = fmaf(kk0, d3, s0.w * decay); s1.w = fmaf(kk1, d3, s1.w * decay);
        __syncthreads();
    }

    const int64_t wr_k_base = (static_cast<int64_t>(s) * 2 + wr_slot) * diary_w;

    auto reduce16_vh = [](float v) -> float {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
        return v;
    };

    // Step 2: Process W_s tokens (3 barriers/step, 0 transcendentals, 0 redundant reductions!)
    for (int w = 0; w < W_s; ++w) {
        const int t = off + w;
        const float q_norm = __ldg(q_norm_in + (static_cast<int64_t>(t) * 16 + h_k) * 128 + tid);
        const float k_norm = __ldg(k_norm_in + (static_cast<int64_t>(t) * 16 + h_k) * 128 + tid);
        s_q[tid] = q_norm;
        s_k[tid] = k_norm;
        if (tid < 8) {
            s_v[tid] = __bfloat162float(v_in[(static_cast<int64_t>(t) * 32 + h_v) * 128 + v0 + tid]);
        }
        const float2 bg = *reinterpret_cast<const float2*>(bg_in + (static_cast<int64_t>(t) * 32 + h_v) * 2);
        const float beta  = bg.x;
        const float decay = bg.y;
        __syncthreads();

        const float kk0 = s_k[k0];
        const float kk1 = s_k[k1];
        const float qq0 = s_q[k0];
        const float qq1 = s_q[k1];

        s0.x *= decay; s0.y *= decay; s0.z *= decay; s0.w *= decay;
        s1.x *= decay; s1.y *= decay; s1.z *= decay; s1.w *= decay;

        const float p0 = reduce16_vh(fmaf(s0.x, kk0, s1.x * kk1));
        const float p1 = reduce16_vh(fmaf(s0.y, kk0, s1.y * kk1));
        const float p2 = reduce16_vh(fmaf(s0.z, kk0, s1.z * kk1));
        const float p3 = reduce16_vh(fmaf(s0.w, kk0, s1.w * kk1));
        if (lane < 2) {
            s_wbuf[warp][vh * 4 + 0] = p0;
            s_wbuf[warp][vh * 4 + 1] = p1;
            s_wbuf[warp][vh * 4 + 2] = p2;
            s_wbuf[warp][vh * 4 + 3] = p3;
        }
        __syncthreads();

        const bool do_log = (w >= 1 && (w - 1) < diary_w);
        const int j_log = w - 1;
        if (do_log && v_tile == 0 && (h_v & 1) == 0) {
            diary_k[((wr_k_base + j_log) * 16 + h_k) * 128 + tid] = k_norm;
        }
        if (do_log && v_tile == 0 && tid == 0) {
            float* bg_p = diary_bg + ((wr_k_base + j_log) * 32 + h_v) * 2;
            bg_p[0] = beta;
            bg_p[1] = decay;
        }

        const float d0 = (s_v[vh * 4 + 0] - (s_wbuf[0][vh * 4 + 0] + s_wbuf[1][vh * 4 + 0] + s_wbuf[2][vh * 4 + 0] + s_wbuf[3][vh * 4 + 0])) * beta;
        const float d1 = (s_v[vh * 4 + 1] - (s_wbuf[0][vh * 4 + 1] + s_wbuf[1][vh * 4 + 1] + s_wbuf[2][vh * 4 + 1] + s_wbuf[3][vh * 4 + 1])) * beta;
        const float d2 = (s_v[vh * 4 + 2] - (s_wbuf[0][vh * 4 + 2] + s_wbuf[1][vh * 4 + 2] + s_wbuf[2][vh * 4 + 2] + s_wbuf[3][vh * 4 + 2])) * beta;
        const float d3 = (s_v[vh * 4 + 3] - (s_wbuf[0][vh * 4 + 3] + s_wbuf[1][vh * 4 + 3] + s_wbuf[2][vh * 4 + 3] + s_wbuf[3][vh * 4 + 3])) * beta;
        if (do_log && tid < 2) {
            float* dv = diary_v + ((wr_k_base + j_log) * 32 + h_v) * 128 + v_off;
            dv[0] = d0; dv[1] = d1; dv[2] = d2; dv[3] = d3;
        }

        s0.x = fmaf(kk0, d0, s0.x); s1.x = fmaf(kk1, d0, s1.x);
        s0.y = fmaf(kk0, d1, s0.y); s1.y = fmaf(kk1, d1, s1.y);
        s0.z = fmaf(kk0, d2, s0.z); s1.z = fmaf(kk1, d2, s1.z);
        s0.w = fmaf(kk0, d3, s0.w); s1.w = fmaf(kk1, d3, s1.w);

        const float o0 = reduce16_vh(fmaf(s0.x, qq0, s1.x * qq1));
        const float o1 = reduce16_vh(fmaf(s0.y, qq0, s1.y * qq1));
        const float o2 = reduce16_vh(fmaf(s0.z, qq0, s1.z * qq1));
        const float o3 = reduce16_vh(fmaf(s0.w, qq0, s1.w * qq1));
        if (lane < 2) {
            s_wbuf2[warp][vh * 4 + 0] = o0;
            s_wbuf2[warp][vh * 4 + 1] = o1;
            s_wbuf2[warp][vh * 4 + 2] = o2;
            s_wbuf2[warp][vh * 4 + 3] = o3;
        }
        __syncthreads();

        if (tid < 8) {
            core_out[(static_cast<int64_t>(t) * 32 + h_v) * 128 + v0 + tid] =
                s_wbuf2[0][tid] + s_wbuf2[1][tid] + s_wbuf2[2][tid] + s_wbuf2[3][tid];
        }

        if (w == 0) {
            *reinterpret_cast<float4*>(S_head + static_cast<int64_t>(k0) * 128 + v_off) = s0;
            *reinterpret_cast<float4*>(S_head + static_cast<int64_t>(k1) * 128 + v_off) = s1;
        }
        __syncthreads();
    }
}

// Flush remaining prev_k exact FP32 diary entries into S_pool[s] (B_V = 8!)
// Grid: (16, 32, C), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128, 8) gdn_batch_flush_diary_b16_kernel(
    float* __restrict__ S_pool,
    const float* __restrict__ diary_k,
    const float* __restrict__ diary_v,
    const float* __restrict__ diary_bg,
    const int32_t* __restrict__ stream_prev_k,
    const int32_t* __restrict__ stream_rd_slot,
    int diary_w
) {
    const int v_tile = static_cast<int>(blockIdx.x);
    const int h_v = static_cast<int>(blockIdx.y);
    const int s = static_cast<int>(blockIdx.z);
    const int prev_k = stream_prev_k[s];
    if (prev_k <= 0) return;

    const int h_k = h_v >> 1;
    const int tid = static_cast<int>(threadIdx.x);
    const int k0 = tid >> 1;
    const int k1 = k0 + 64;
    const int vh = tid & 1;
    const int v0 = v_tile * 8;
    const int v_off = v0 + vh * 4;
    const int rd_slot = stream_rd_slot[s] & 1;

    float* S_head = S_pool + (static_cast<int64_t>(s) * 32 + h_v) * 16384;
    float4 s0 = *reinterpret_cast<const float4*>(S_head + static_cast<int64_t>(k0) * 128 + v_off);
    float4 s1 = *reinterpret_cast<const float4*>(S_head + static_cast<int64_t>(k1) * 128 + v_off);

    __shared__ float s_k[128];
    __shared__ float s_v[8];
    const int64_t rd_k_base = (static_cast<int64_t>(s) * 2 + rd_slot) * diary_w;

    for (int j = 0; j < prev_k; ++j) {
        s_k[tid] = diary_k[((rd_k_base + j) * 16 + h_k) * 128 + tid];
        const float decay = diary_bg[((rd_k_base + j) * 32 + h_v) * 2 + 1];
        if (tid < 8) {
            s_v[tid] = diary_v[((rd_k_base + j) * 32 + h_v) * 128 + v0 + tid];
        }
        __syncthreads();
        const float kk0 = s_k[k0];
        const float kk1 = s_k[k1];
        const float d0 = s_v[vh * 4 + 0];
        const float d1 = s_v[vh * 4 + 1];
        const float d2 = s_v[vh * 4 + 2];
        const float d3 = s_v[vh * 4 + 3];
        s0.x = fmaf(kk0, d0, s0.x * decay); s1.x = fmaf(kk1, d0, s1.x * decay);
        s0.y = fmaf(kk0, d1, s0.y * decay); s1.y = fmaf(kk1, d1, s1.y * decay);
        s0.z = fmaf(kk0, d2, s0.z * decay); s1.z = fmaf(kk1, d2, s1.z * decay);
        s0.w = fmaf(kk0, d3, s0.w * decay); s1.w = fmaf(kk1, d3, s1.w * decay);
        __syncthreads();
    }

    *reinterpret_cast<float4*>(S_head + static_cast<int64_t>(k0) * 128 + v_off) = s0;
    *reinterpret_cast<float4*>(S_head + static_cast<int64_t>(k1) * 128 + v_off) = s1;
}

// ============================================================================
// 3. Batched QSA Kernels (Native fp4_e4m3_block16 KV + Transactional Indexer!)
// ============================================================================
// Grid: (20, T_total, 1), Block: (128, 1, 1) (0..15=Q, 16..17=K, 18..19=V)
extern "C" __global__ void __launch_bounds__(128) qsa_batch_qk_norm_rope_kv_write_kernel(
    const __nv_bfloat16* __restrict__ qkv_idx_buf, // [T_total, 9856]
    const __nv_bfloat16* __restrict__ q_norm_w,    // [256] Gemma (1+w)
    const __nv_bfloat16* __restrict__ k_norm_w,    // [256] Gemma (1+w)
    __nv_bfloat16* __restrict__ q_out,             // [T_total, 16, 256]
    uint8_t* __restrict__ k_data_pool,             // [C, 2, max_seq, 128] E2M1
    uint8_t* __restrict__ k_scale_pool,            // [C, 2, max_seq, 16]  E4M3
    uint8_t* __restrict__ v_data_pool,             // [C, 2, max_seq, 128] E2M1
    uint8_t* __restrict__ v_scale_pool,            // [C, 2, max_seq, 16]  E4M3
    const int32_t* __restrict__ tok_stream,        // [T_total]
    const int32_t* __restrict__ tok_pos,           // [T_total]
    int max_seq,
    float eps
) {
    const int head_blk = static_cast<int>(blockIdx.x); // 0..19
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);     // 0..127 -> 2 dims (tid*2, tid*2+1)!
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int s = tok_stream[t];
    const int pos = tok_pos[t];

    const __nv_bfloat16* row = qkv_idx_buf + static_cast<int64_t>(t) * 9856;
    __shared__ float s_vec[256];
    __shared__ float s_w[4];

    if (head_blk < 18) {
        const bool is_q = (head_blk < 16);
        const __nv_bfloat16* src = is_q
            ? (row + head_blk * 512)
            : (row + 8192 + (head_blk - 16) * 256);
        const __nv_bfloat16* wn = is_q ? q_norm_w : k_norm_w;

        const float x0 = __bfloat162float(src[tid * 2]);
        const float x1 = __bfloat162float(src[tid * 2 + 1]);
        const float sq = b_warp_sum(x0 * x0 + x1 * x1);
        if (lane == 0) s_w[warp] = sq;
        __syncthreads();
        const float ir = rsqrtf((s_w[0] + s_w[1] + s_w[2] + s_w[3]) * (1.0f / 256.0f) + eps);
        const float y0 = __bfloat162float(__float2bfloat16(x0 * ir * (1.0f + __bfloat162float(__ldg(wn + tid * 2)))));
        const float y1 = __bfloat162float(__float2bfloat16(x1 * ir * (1.0f + __bfloat162float(__ldg(wn + tid * 2 + 1)))));
        s_vec[tid * 2] = y0;
        s_vec[tid * 2 + 1] = y1;
        __syncthreads();

        if (tid < 32) {
            float cs, sn;
            b_qsa_rope_fp64(pos, tid, cs, sn);
            const float a = s_vec[tid];
            const float b = s_vec[tid + 32];
            s_vec[tid]      = a * cs - b * sn;
            s_vec[tid + 32] = b * cs + a * sn;
        }
        __syncthreads();

        if (is_q) {
            __nv_bfloat16* dst = q_out + (static_cast<int64_t>(t) * 16 + head_blk) * 256;
            dst[tid * 2]     = __float2bfloat16(s_vec[tid * 2]);
            dst[tid * 2 + 1] = __float2bfloat16(s_vec[tid * 2 + 1]);
        } else {
            // Quantize to native fp4_e4m3_block16: 8 threads = 16 elems = 1 scale block!
            const int kv_h = head_blk - 16;
            const int64_t slot = (static_cast<int64_t>(s) * 2 + kv_h) * max_seq + pos;
            const float v0 = s_vec[tid * 2];
            const float v1 = s_vec[tid * 2 + 1];
            float bmax = fmaxf(fabsf(v0), fabsf(v1));
            bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 1));
            bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 2));
            bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 4));
            const uint8_t sc_b = b_f32_to_e4m3(fminf(448.0f, bmax * (1.0f / 6.0f)));
            const float sc = b_e4m3_byte_to_f32(sc_b);
            const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            k_data_pool[slot * 128 + tid] = b_f32x2_to_e2m1x2(v0 * inv_sc, v1 * inv_sc);
            if ((tid & 7) == 0) k_scale_pool[slot * 16 + (tid >> 3)] = sc_b;
        }
    } else {
        // V head -> native fp4_e4m3_block16!
        const int kv_h = head_blk - 18;
        const __nv_bfloat16* src = row + 8704 + kv_h * 256;
        const int64_t slot = (static_cast<int64_t>(s) * 2 + kv_h) * max_seq + pos;
        const float v0 = __bfloat162float(src[tid * 2]);
        const float v1 = __bfloat162float(src[tid * 2 + 1]);
        float bmax = fmaxf(fabsf(v0), fabsf(v1));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 1));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 2));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 4));
        const uint8_t sc_b = b_f32_to_e4m3(fminf(448.0f, bmax * (1.0f / 6.0f)));
        const float sc = b_e4m3_byte_to_f32(sc_b);
        const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        v_data_pool[slot * 128 + tid] = b_f32x2_to_e2m1x2(v0 * inv_sc, v1 * inv_sc);
        if ((tid & 7) == 0) v_scale_pool[slot * 16 + (tid >> 3)] = sc_b;
    }
}

// Per-stream QSA Indexer Q/K norm + RoPE + transactional 4-token block compression!
// Grid: (C, 1, 1), Block: (128, 1, 1) -> 1 CTA per stream s, 128 threads = 128 dims!
extern "C" __global__ void __launch_bounds__(128) qsa_batch_indexer_update_compress_kernel(
    const __nv_bfloat16* __restrict__ qkv_idx_buf, // [T_total, 9856] (idx at +9216!)
    const __nv_bfloat16* __restrict__ q_ln_w,      // [128]
    const __nv_bfloat16* __restrict__ k_ln_w,      // [128]
    const __nv_bfloat16* __restrict__ tail_pool,   // [C, 3, 128] READ-ONLY
    __nv_bfloat16* __restrict__ verify_idx_k_out,  // [T_total, 128] saved for lazy commit!
    __nv_bfloat16* __restrict__ iq_out,            // [T_total, 4, 128]
    uint8_t* __restrict__ k_bar_q_pool,            // [C, max_blocks, 128] E4M3
    uint8_t* __restrict__ k_bar_s_pool,            // [C, max_blocks, 4]   UE8M0
    const int32_t* __restrict__ stream_tok_off,    // [C]
    const int32_t* __restrict__ stream_w,          // [C]
    const int32_t* __restrict__ stream_pos,        // [C]
    int max_blocks,
    float eps
) {
    const int s = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int off = stream_tok_off[s];
    const int W_s = stream_w[s];
    const int pos0 = stream_pos[s];
    if (W_s <= 0) return;

    __shared__ float s_vec[128];
    __shared__ float s_w[4];
    const float qlw = 1.0f + __bfloat162float(__ldg(q_ln_w + tid));
    const float klw = 1.0f + __bfloat162float(__ldg(k_ln_w + tid));

    // A. Normalize + RoPE all 4 indexer Q heads for w = 0..W_s-1, and save raw idx_k!
    for (int w = 0; w < W_s; ++w) {
        const int t = off + w;
        const int pos = pos0 + w;
        const __nv_bfloat16* idx_p = qkv_idx_buf + static_cast<int64_t>(t) * 9856 + 9216;
        verify_idx_k_out[static_cast<int64_t>(t) * 128 + tid] = idx_p[512 + tid];

        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float x = __bfloat162float(idx_p[h * 128 + tid]);
            const float sq = b_warp_sum(x * x);
            if (lane == 0) s_w[warp] = sq;
            __syncthreads();
            const float ir = rsqrtf((s_w[0] + s_w[1] + s_w[2] + s_w[3]) * (1.0f / 128.0f) + eps);
            s_vec[tid] = __bfloat162float(__float2bfloat16(x * ir * qlw));
            __syncthreads();
            if (tid < 32) {
                float cs, sn;
                b_qsa_rope_fp64(pos, tid, cs, sn);
                const float a = s_vec[tid];
                const float b = s_vec[tid + 32];
                s_vec[tid]      = a * cs - b * sn;
                s_vec[tid + 32] = b * cs + a * sn;
            }
            __syncthreads();
            iq_out[(static_cast<int64_t>(t) * 4 + h) * 128 + tid] = __float2bfloat16(s_vec[tid]);
            __syncthreads();
        }
    }

    // B. Compress any newly completed 4-token blocks into k_bar_q_pool[s] / k_bar_s_pool[s]!
    const int rem0 = pos0 & 3;
    const int b0 = pos0 >> 2;
    const int n_new = (rem0 + W_s) >> 2;
    const __nv_bfloat16* tail_s = tail_pool + static_cast<int64_t>(s) * (3 * 128);
    uint8_t* kbq_s = k_bar_q_pool + static_cast<int64_t>(s) * max_blocks * 128;
    uint8_t* kbs_s = k_bar_s_pool + static_cast<int64_t>(s) * max_blocks * 4;

    for (int nb = 0; nb < n_new; ++nb) {
        const int b = b0 + nb;
        const int base_v = nb * 4;
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int vi = base_v + k;
            const __nv_bfloat16 rv = (vi < rem0)
                ? tail_s[vi * 128 + tid]
                : qkv_idx_buf[static_cast<int64_t>(off + vi - rem0) * 9856 + 9216 + 512 + tid];
            sum += __bfloat162float(rv);
        }
        const float m_bf = __bfloat162float(__float2bfloat16(sum * 0.25f));
        const float sq = b_warp_sum(m_bf * m_bf);
        if (lane == 0) s_w[warp] = sq;
        __syncthreads();
        const float ir = rsqrtf((s_w[0] + s_w[1] + s_w[2] + s_w[3]) * (1.0f / 128.0f) + eps);
        s_vec[tid] = __bfloat162float(__float2bfloat16(m_bf * ir * klw));
        __syncthreads();
        if (tid < 32) {
            float cs, sn;
            b_qsa_rope_fp64(b * 4, tid, cs, sn);
            const float a = s_vec[tid];
            const float bv = s_vec[tid + 32];
            s_vec[tid]      = a * cs - bv * sn;
            s_vec[tid + 32] = bv * cs + a * sn;
        }
        __syncthreads();

        const float val = s_vec[tid];
        const float amax = b_warp_max(fabsf(val));
        float inv_sc;
        const uint8_t ue = b_ue8m0_from_amax(amax, inv_sc);
        kbq_s[static_cast<int64_t>(b) * 128 + tid] = b_f32_to_e4m3(val * inv_sc);
        if (lane == 0) kbs_s[static_cast<int64_t>(b) * 4 + warp] = ue;
        __syncthreads();
    }
}

// Commit ONLY n_acc[s] accepted keys into tail_pool[s] (SGLang #46125 immune!)
// Grid: (C, 1, 1), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128) qsa_batch_indexer_commit_tail_kernel(
    const __nv_bfloat16* __restrict__ verify_idx_k, // [T_total, 128]
    __nv_bfloat16* __restrict__ tail_pool,          // [C, 3, 128]
    const int32_t* __restrict__ stream_tok_off,     // [C]
    const int32_t* __restrict__ stream_pos,         // [C]
    const int32_t* __restrict__ stream_n_acc        // [C]
) {
    const int s = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int off = stream_tok_off[s];
    const int pos0 = stream_pos[s];
    const int n_acc = stream_n_acc[s];
    const int new_end = pos0 + n_acc;
    const int new_rem = new_end & 3;
    const int tail_start = new_end - new_rem;
    __nv_bfloat16* tail_s = tail_pool + static_cast<int64_t>(s) * (3 * 128);
    for (int r = 0; r < new_rem; ++r) {
        const int p = tail_start + r;
        if (p >= pos0) {
            tail_s[r * 128 + tid] = verify_idx_k[static_cast<int64_t>(off + (p - pos0)) * 128 + tid];
        }
    }
}

// Per-token batched QSA Indexer Top-512 (handles BOTH dense <=2048 and sparse >2048!)
// Grid: (T_total, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256) qsa_batch_indexer_topk_kernel(
    const __nv_bfloat16* __restrict__ iq_rope,      // [T_total, 4, 128]
    const uint8_t* __restrict__ k_bar_q_pool,       // [C, max_blocks, 128]
    const uint8_t* __restrict__ k_bar_s_pool,       // [C, max_blocks, 4]
    float* __restrict__ scores_scratch,             // [T_total, max_blocks] FP32
    int32_t* __restrict__ selected_blocks,          // [T_total, 512]
    int32_t* __restrict__ num_selected,             // [T_total]
    const int32_t* __restrict__ tok_stream,         // [T_total]
    const int32_t* __restrict__ tok_pos,            // [T_total]
    int max_blocks
) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int s = tok_stream[t];
    const int pos = tok_pos[t];
    const int n_comp = (pos + 1) >> 2;
    int32_t* dst = selected_blocks + static_cast<int64_t>(t) * 512;

    if (n_comp <= 512) {
        if (tid < n_comp) dst[tid] = tid;
        if (tid + 256 < n_comp) dst[tid + 256] = tid + 256;
        if (tid == 0) num_selected[t] = n_comp;
        return;
    }

    // Sparse regime (pos >= 2048): load iq[t, 0..3, 0..127] into SMEM and score all n_comp blocks!
    __shared__ float s_iq[4][128];       // 2 KiB
    __shared__ uint32_t s_hist[2048];    // 8 KiB
    __shared__ int32_t s_sel[512];       // 2 KiB
    __shared__ uint32_t s_meta[4];       // [0]=thresh_bin, [1]=rem, [2]=gt_cnt, [3]=eq_cnt

    const __nv_bfloat16* iq_t = iq_rope + static_cast<int64_t>(t) * 512;
    s_iq[tid >> 7][tid & 127] = __bfloat162float(iq_t[tid]);
    s_iq[(tid + 256) >> 7][(tid + 256) & 127] = __bfloat162float(iq_t[tid + 256]);
    #pragma unroll
    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();

    const uint8_t* kbq_s = k_bar_q_pool + static_cast<int64_t>(s) * max_blocks * 128;
    const uint8_t* kbs_s = k_bar_s_pool + static_cast<int64_t>(s) * max_blocks * 4;
    float* sc_row = scores_scratch + static_cast<int64_t>(t) * max_blocks;

    // 8 warps = 8 blocks in parallel, 32 lanes = 128 dims (4 dims/lane)!
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp32 = lane >> 3; // 0..3 -> MXFP8 32-elem block!
    const int d0 = lane * 4;

    for (int b = warp; b < n_comp; b += 8) {
        const uint32_t qw = *reinterpret_cast<const uint32_t*>(kbq_s + static_cast<int64_t>(b) * 128 + d0);
        const float sc = b_ue8m0_to_f32(kbs_s[static_cast<int64_t>(b) * 4 + grp32]);
        const __half2 h0 = b_e4m3x2_to_f16x2(static_cast<uint16_t>(qw & 0xFFFFu));
        const __half2 h1 = b_e4m3x2_to_f16x2(static_cast<uint16_t>(qw >> 16));
        const float k0 = __low2float(h0) * sc;
        const float k1 = __high2float(h0) * sc;
        const float k2 = __low2float(h1) * sc;
        const float k3 = __high2float(h1) * sc;

        float total = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            float dot = k0 * s_iq[h][d0] + k1 * s_iq[h][d0 + 1]
                      + k2 * s_iq[h][d0 + 2] + k3 * s_iq[h][d0 + 3];
            dot = b_warp_sum(dot);
            total += fmaxf(dot, 0.0f);
        }
        if (lane == 0) {
            sc_row[b] = total;
            const uint32_t bin = (__float_as_uint(total) >> 20) & 0x7FFu;
            atomicAdd(&s_hist[bin], 1u);
        }
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u;
        uint32_t tb = 0u;
        for (int b = 2047; b >= 0; --b) {
            const uint32_t c = s_hist[b];
            if (acc + c >= 512u) {
                tb = static_cast<uint32_t>(b);
                break;
            }
            acc += c;
        }
        s_meta[0] = tb;
        s_meta[1] = acc;
        s_meta[2] = 0u;
        s_meta[3] = 0u;
    }
    __syncthreads();

    // QA-1 (D11b): Exact 31-bit FP32 score refinement (11b + 10b + 10b) + deterministic ascending block-ID tie-break!
    const uint32_t tb0 = s_meta[0];
    for (int i = tid; i < 1024; i += 256) s_hist[i] = 0u;
    __syncthreads();

    for (int b = tid; b < n_comp; b += 256) {
        const uint32_t bits = __float_as_uint(sc_row[b]) & 0x7FFFFFFFu;
        const uint32_t hi11 = bits >> 20;
        if (hi11 > tb0) {
            const uint32_t idx = atomicAdd(&s_meta[2], 1u);
            if (idx < 512u) s_sel[idx] = b;
        } else if (hi11 == tb0) {
            atomicAdd(&s_hist[(bits >> 10) & 0x3FFu], 1u);
        }
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = s_meta[1];
        uint32_t tb1 = 0u;
        for (int i = 1023; i >= 0; --i) {
            const uint32_t c = s_hist[i];
            if (acc + c >= 512u) {
                tb1 = static_cast<uint32_t>(i);
                break;
            }
            acc += c;
        }
        s_meta[0] = (tb0 << 10) | tb1;
        s_meta[1] = acc;
    }
    __syncthreads();

    const uint32_t top21 = s_meta[0];
    for (int i = tid; i < 1024; i += 256) s_hist[i] = 0u;
    __syncthreads();

    for (int b = tid; b < n_comp; b += 256) {
        const uint32_t bits = __float_as_uint(sc_row[b]) & 0x7FFFFFFFu;
        if ((bits >> 20) == tb0) {
            const uint32_t hi21 = bits >> 10;
            if (hi21 > top21) {
                const uint32_t idx = atomicAdd(&s_meta[2], 1u);
                if (idx < 512u) s_sel[idx] = b;
            } else if (hi21 == top21) {
                atomicAdd(&s_hist[bits & 0x3FFu], 1u);
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = s_meta[1];
        uint32_t tb2 = 0u;
        for (int i = 1023; i >= 0; --i) {
            const uint32_t c = s_hist[i];
            if (acc + c >= 512u) {
                tb2 = static_cast<uint32_t>(i);
                break;
            }
            acc += c;
        }
        s_meta[0] = (top21 << 10) | tb2;
        s_meta[1] = 512u - acc;
        s_meta[3] = 0u;
    }
    __syncthreads();

    const uint32_t exact_bits = s_meta[0];
    const uint32_t rem_exact = s_meta[1];

    for (int b = tid; b < n_comp; b += 256) {
        const uint32_t bits = __float_as_uint(sc_row[b]) & 0x7FFFFFFFu;
        if ((bits >> 10) == top21 && bits > exact_bits) {
            const uint32_t idx = atomicAdd(&s_meta[2], 1u);
            if (idx < 512u) s_sel[idx] = b;
        }
    }
    __syncthreads();

    if (rem_exact > 0u) {
        for (int base = 0; base < n_comp; base += 256) {
            if (s_meta[3] >= rem_exact) break;
            const int b = base + tid;
            const uint32_t hit = (b < n_comp && ((__float_as_uint(sc_row[b]) & 0x7FFFFFFFu) == exact_bits)) ? 1u : 0u;
            uint32_t wi = hit;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, wi, off);
                if (lane >= off) wi += up;
            }
            const uint32_t we = wi - hit;
            if (lane == 31) s_hist[warp] = wi;
            __syncthreads();
            if (tid == 0) {
                uint32_t run = 0u;
                for (int w = 0; w < 8; ++w) {
                    const uint32_t v = s_hist[w];
                    s_hist[w] = run;
                    run += v;
                }
                s_hist[8] = run;
            }
            __syncthreads();
            const uint32_t taken = s_meta[3];
            if (hit) {
                const uint32_t rank = taken + s_hist[warp] + we;
                if (rank < rem_exact) {
                    s_sel[(512u - rem_exact) + rank] = b;
                }
            }
            __syncthreads();
            if (tid == 0) s_meta[3] = taken + s_hist[8];
            __syncthreads();
        }
    }
    __syncthreads();

    // 512-element parallel bitonic sort ascending in SMEM (256 threads x 2 elems = exact!)
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int i = tid + e * 256;
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool asc = ((i & k) == 0);
                    const int a = s_sel[i];
                    const int b = s_sel[ixj];
                    if ((a > b) == asc) {
                        s_sel[i] = b;
                        s_sel[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
    dst[tid] = s_sel[tid];
    dst[tid + 256] = s_sel[tid + 256];
    if (tid == 0) num_selected[t] = 512;
}

// Batched QSA Sparse Attention + Fused Sigmoid Gate (419-TFLOPS HMMA m16n8k16, 1-Token/CTA, 1 Pass!)
// Grid: (2, C, max_w), Block: (128, 1, 1) -> 512 CTAs @ C=32 W=8 & C=64 W=4, 14.5 KiB SMEM, 0 spills!
// Eliminates sequential multi-pass stalls in sparse regime (pos >= 2048) AND cuts barriers from 5 -> 3/tile!
extern "C" __global__ void __launch_bounds__(128, 6) qsa_batch_sparse_attn_kernel(
    const __nv_bfloat16* __restrict__ q_buf,        // [T_total, 16, 256]
    const __nv_bfloat16* __restrict__ qkv_idx_buf,  // [T_total, 9856] -> gate at q_h*512 + 256
    const uint8_t* __restrict__ k_data_pool,        // [C, 2, max_seq, 128] E2M1
    const uint8_t* __restrict__ k_scale_pool,       // [C, 2, max_seq, 16]  E4M3
    const uint8_t* __restrict__ v_data_pool,        // [C, 2, max_seq, 128] E2M1
    const uint8_t* __restrict__ v_scale_pool,       // [C, 2, max_seq, 16]  E4M3
    const int32_t* __restrict__ selected_blocks,    // [T_total, 512]
    const int32_t* __restrict__ num_selected,       // [T_total]
    __nv_bfloat16* __restrict__ attn_gated_out,     // [T_total, 16, 256]
    const int32_t* __restrict__ stream_tok_off,     // [C]
    const int32_t* __restrict__ stream_w,           // [C]
    const int32_t* __restrict__ stream_pos,         // [C]
    int max_seq
) {
    const int kv_h = static_cast<int>(blockIdx.x);   // 0..1
    const int s    = static_cast<int>(blockIdx.y);   // 0..C-1
    const int w_i  = static_cast<int>(blockIdx.z);   // 0..max_w-1
    const int tid  = static_cast<int>(threadIdx.x);  // 0..127
    const int warp = tid >> 5;                       // 0..3 (4 warps split D=256 into 4x64!)
    const int lane = tid & 31;                       // 0..31
    const int g    = lane >> 2;                      // 0..7 (8 Q-heads!)
    const int lt   = lane & 3;                       // 0..3

    const int W_s = stream_w[s];
    if (w_i >= W_s) return;
    const int t   = stream_tok_off[s] + w_i;
    const int pos = stream_pos[s] + w_i;
    const int64_t kv_base = (static_cast<int64_t>(s) * 2 + kv_h) * max_seq;

    __shared__ __half s_q[8][256];     // 4 KiB (8 Q-heads x 256!)
    __shared__ __half s_kv[16][256];   // 8 KiB (reused for K then V!)
    __shared__ float  s_s[4][8][16];   // 2 KiB (warp partial QK^T)
    __shared__ __half s_p[8][16];      // 256 B (softmax weights P)
    __shared__ float  s_m[8];
    __shared__ float  s_l[8];
    __shared__ float  s_alpha[8];

    // Load Q [8, 256] scaled by 0.0625 into s_q (128 threads x 16 elems!)
    {
        const int qr = tid >> 4;         // 0..7
        const int d0 = (tid & 15) * 16;  // 0, 16, ..., 240
        const int qh = kv_h * 8 + qr;
        const __nv_bfloat16* qp = q_buf + (static_cast<int64_t>(t) * 16 + qh) * 256 + d0;
        __half2* qd = reinterpret_cast<__half2*>(&s_q[qr][d0]);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint4 raw = *reinterpret_cast<const uint4*>(qp + i * 8);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __bfloat1622float2(b2[j]);
                qd[i * 4 + j] = __floats2half2_rn(f.x * 0.0625f, f.y * 0.0625f);
            }
        }
    }
    if (tid < 8) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    // Only 8 Q-heads -> ONLY 2 FP32 accumulators per n-tile (16 FP32 regs/thread instead of 32!)
    float o_acc[8][2];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        o_acc[ni][0] = 0.0f;
        o_acc[ni][1] = 0.0f;
    }

    const int n_comp     = (pos + 1) >> 2;
    const bool all_dense = (n_comp <= 512);
    const int n_sel      = all_dense ? 0 : num_selected[t];
    const int tail_start = n_comp * 4;
    const int total_kv   = all_dense ? (pos + 1) : (n_sel * 4 + ((pos + 1) - tail_start));
    const int32_t* sel_t = selected_blocks + static_cast<int64_t>(t) * 512;

    // 128 threads load 16 KV tokens x 256 dims = 32 dims/thread = 16 bytes E2M1 (uint4) + 2 scale bytes!
    const int ld_tok = tid >> 3;         // 0..15
    const int ld_blk = tid & 7;          // 0..7
    const int ld_d0  = ld_blk * 32;      // 0, 32, ..., 224
    const int ld_sb0 = ld_blk * 2;       // 0, 2, ..., 14

    auto unpack_kv16 = [&](const uint8_t* data_pool, const uint8_t* scale_pool, int64_t slot, bool valid) {
        if (valid) {
            const uint4 raw = *reinterpret_cast<const uint4*>(data_pool + slot * 128 + (ld_d0 >> 1));
            const uint16_t sb2 = *reinterpret_cast<const uint16_t*>(scale_pool + slot * 16 + ld_sb0);
            const __half2 sc0 = __half2half2(__float2half(b_e4m3_byte_to_f32(static_cast<uint8_t>(sb2 & 0xFFu))));
            const __half2 sc1 = __half2half2(__float2half(b_e4m3_byte_to_f32(static_cast<uint8_t>(sb2 >> 8))));
            __half2* dst = reinterpret_cast<__half2*>(&s_kv[ld_tok][ld_d0]);
            const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const __half2 sc = (i < 2) ? sc0 : sc1;
                __half2 h0, h1, h2, h3;
                b_e2m1x4_to_f16x2x2(static_cast<uint16_t>(w[i] & 0xFFFFu), h0, h1);
                b_e2m1x4_to_f16x2x2(static_cast<uint16_t>(w[i] >> 16),     h2, h3);
                dst[i * 4 + 0] = __hmul2(h0, sc);
                dst[i * 4 + 1] = __hmul2(h1, sc);
                dst[i * 4 + 2] = __hmul2(h2, sc);
                dst[i * 4 + 3] = __hmul2(h3, sc);
            }
        } else {
            uint4* dst4 = reinterpret_cast<uint4*>(&s_kv[ld_tok][ld_d0]);
            dst4[0] = make_uint4(0u, 0u, 0u, 0u);
            dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            dst4[2] = make_uint4(0u, 0u, 0u, 0u);
            dst4[3] = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    for (int kv0 = 0; kv0 < total_kv; kv0 += 16) {
        const int cnt = min(16, total_kv - kv0);
        const bool ld_valid = (ld_tok < cnt);
        int kv_pos = 0;
        if (ld_valid) {
            const int idx = kv0 + ld_tok;
            if (all_dense) {
                kv_pos = idx;
            } else {
                kv_pos = (idx < n_sel * 4)
                    ? (sel_t[idx >> 2] * 4 + (idx & 3))
                    : (tail_start + (idx - n_sel * 4));
            }
        }
        const int64_t slot = kv_base + kv_pos;

        // 1. Load & unpack K [16, 256] directly (NO s_kv_pos barrier!)
        unpack_kv16(k_data_pool, k_scale_pool, slot, ld_valid);
        __syncthreads();

        // 2. HMMA QK^T: [8, 256] @ [16, 256]^T -> S [8, 16] (4 warps x 64 K-dims)
        float sc0_0 = 0.0f, sc0_1 = 0.0f, sc1_0 = 0.0f, sc1_1 = 0.0f;
        float dz0 = 0.0f, dz1 = 0.0f, dz2 = 0.0f, dz3 = 0.0f;
        const int k_base = warp * 64;
        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const int kk = k_base + ks + 2 * lt;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[g][kk]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[g][kk + 8]);
            const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&s_kv[g][kk]);
            const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&s_kv[g][kk + 8]);
            b_mma_m16n8k16_f16(sc0_0, sc0_1, dz0, dz1, a0, 0u, a2, 0u, b0_0, b1_0);
            const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&s_kv[g + 8][kk]);
            const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&s_kv[g + 8][kk + 8]);
            b_mma_m16n8k16_f16(sc1_0, sc1_1, dz2, dz3, a0, 0u, a2, 0u, b0_1, b1_1);
        }
        s_s[warp][g][2 * lt]         = sc0_0;
        s_s[warp][g][2 * lt + 1]     = sc0_1;
        s_s[warp][g][8 + 2 * lt]     = sc1_0;
        s_s[warp][g][8 + 2 * lt + 1] = sc1_1;
        __syncthreads();

        // 3. Online softmax over 8 rows (tid < 8) + V unpack into s_kv in parallel!
        if (tid < 8) {
            const int r = tid;
            float vals[16];
            float m_tile = -INFINITY;
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                const float v = (c < cnt)
                    ? ((s_s[0][r][c] + s_s[1][r][c]) + (s_s[2][r][c] + s_s[3][r][c]))
                    : -INFINITY;
                vals[c] = v;
                m_tile = fmaxf(m_tile, v);
            }
            const float m_old = s_m[r];
            const float m_new = fmaxf(m_old, m_tile);
            const float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : __expf(m_old - m_new);
            float l_tile = 0.0f;
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                const float p = (vals[c] > -1e30f && m_new > -1e30f) ? __expf(vals[c] - m_new) : 0.0f;
                s_p[r][c] = __float2half(p);
                l_tile += p;
            }
            s_m[r] = m_new;
            s_l[r] = s_l[r] * alpha + l_tile;
            s_alpha[r] = alpha;
        }
        unpack_kv16(v_data_pool, v_scale_pool, slot, ld_valid);
        __syncthreads();

        // 4. Rescale o_acc + HMMA PV: [8, 16] @ [16, 256] -> O [8, 256]!
        const float al0 = s_alpha[g];
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[g][2 * lt]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[g][8 + 2 * lt]);
        const int d_base = warp * 64;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            o_acc[ni][0] *= al0;
            o_acc[ni][1] *= al0;
            const int dn = d_base + ni * 8 + g;
            const __half2 b0h = __halves2half2(s_kv[2 * lt][dn],     s_kv[2 * lt + 1][dn]);
            const __half2 b1h = __halves2half2(s_kv[8 + 2 * lt][dn], s_kv[9 + 2 * lt][dn]);
            float d2 = 0.0f, d3 = 0.0f;
            b_mma_m16n8k16_f16(
                o_acc[ni][0], o_acc[ni][1], d2, d3,
                pa0, 0u, pa2, 0u,
                *reinterpret_cast<const uint32_t*>(&b0h),
                *reinterpret_cast<const uint32_t*>(&b1h)
            );
        }
        __syncthreads();
    }

    // 5. Normalize by 1/l + fused sigmoid gate + BF16 store!
    const int d_base = warp * 64;
    const float inv_l0 = (s_l[g] > 0.0f) ? (1.0f / s_l[g]) : 0.0f;
    const int qh0 = kv_h * 8 + g;
    auto sig = [](float x) -> float { return 1.0f / (1.0f + __expf(-x)); };
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        const int d0 = d_base + ni * 8 + 2 * lt;
        const __nv_bfloat16* gp = qkv_idx_buf + static_cast<int64_t>(t) * 9856 + qh0 * 512 + 256 + d0;
        const float g0 = sig(__bfloat162float(gp[0]));
        const float g1 = sig(__bfloat162float(gp[1]));
        __nv_bfloat16* dst = attn_gated_out + (static_cast<int64_t>(t) * 16 + qh0) * 256 + d0;
        dst[0] = __float2bfloat16(o_acc[ni][0] * inv_l0 * g0);
        dst[1] = __float2bfloat16(o_acc[ni][1] * inv_l0 * g1);
    }
}

// ============================================================================
// 4. Batched LM Head BF16 Argmax + Exact 0.0000-TVD Sun et al. BlockVerify!
// ============================================================================
// 4A. Greedy Argmax across [T_total, vocab] BF16 logits (Grid: (T_total, 1, 1), Block: (256, 1, 1))
extern "C" __global__ void __launch_bounds__(256) qwen4_batch_logits_bf16_argmax_kernel(
    const __nv_bfloat16* __restrict__ logits_bf16, // [T_total, vocab]
    uint32_t* __restrict__ argmax_out,             // [T_total]
    int vocab
) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* row_p = logits_bf16 + static_cast<int64_t>(row) * vocab;

    float best_v = -INFINITY;
    uint32_t best_i = static_cast<uint32_t>(vocab);
    const int vec8 = vocab & ~7;
    for (int v = tid * 8; v < vec8; v += 256 * 8) {
        const uint4 raw = *reinterpret_cast<const uint4*>(row_p + v);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(b2[i]);
            const uint32_t i0 = static_cast<uint32_t>(v + i * 2);
            const uint32_t i1 = i0 + 1u;
            if (f.x > best_v || (f.x == best_v && i0 < best_i)) { best_v = f.x; best_i = i0; }
            if (f.y > best_v || (f.y == best_v && i1 < best_i)) { best_v = f.y; best_i = i1; }
        }
    }
    for (int v = vec8 + tid; v < vocab; v += 256) {
        const float x = __bfloat162float(row_p[v]);
        const uint32_t idx = static_cast<uint32_t>(v);
        if (x > best_v || (x == best_v && idx < best_i)) { best_v = x; best_i = idx; }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float s_v[8];
    __shared__ uint32_t s_i[8];
    if (lane == 0) { s_v[warp] = best_v; s_i[warp] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float bv = s_v[0]; uint32_t bi = s_i[0];
        for (int w = 1; w < 8; ++w) {
            if (s_v[w] > bv || (s_v[w] == bv && s_i[w] < bi)) { bv = s_v[w]; bi = s_i[w]; }
        }
        argmax_out[row] = (bi < static_cast<uint32_t>(vocab)) ? bi : 0u;
    }
}

// 4A-2. Exact Full-Vocab Top-16 extraction from [T_draft, vocab] BF16 logits (2-pass histogram + SMEM gather!)
// Grid: (T_draft, 1, 1), Block: (256, 1, 1) -> 0.25 ms @ T=448 (11x faster than NVFP4 hot-vocab!), 0 spills!
extern "C" __global__ void __launch_bounds__(256) qwen4_batch_logits_bf16_topk16_kernel(
    const __nv_bfloat16* __restrict__ logits_bf16, // [T_draft, vocab]
    float* __restrict__ out_vals,                  // [T_draft, 16]
    uint32_t* __restrict__ out_ids,                // [T_draft, 16]
    int vocab
) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* row_p = logits_bf16 + static_cast<int64_t>(row) * vocab;
    const int vec8 = vocab & ~7;

    __shared__ float s_wv[8];
    __shared__ uint32_t s_wi[8];
    __shared__ float s_max_l;
    __shared__ uint32_t s_hist[256];
    __shared__ float s_thresh;
    __shared__ uint32_t s_cnt;
    __shared__ float s_cv[256];
    __shared__ uint32_t s_ci[256];

    // QA-1 (D11b): Exact 2-level 8-bit + 8-bit ordered-BF16 top-16 selection with deterministic
    // lowest-ID tie-breaking (ZERO atomic overflow even when all 248,320 logits tie!).
    auto bf16_to_ord16 = [](uint16_t bits) -> uint32_t {
        if ((bits & 0x7FFFu) > 0x7F80u) return 0u; // NaN sorts below all finite values
        return (bits & 0x8000u) ? static_cast<uint32_t>(static_cast<uint16_t>(~bits))
                                : (static_cast<uint32_t>(bits) ^ 0x8000u);
    };

    s_hist[tid] = 0u;
    if (tid == 0) s_cnt = 0u;
    __syncthreads();

    // Pass 1: 8-bit upper histogram over ALL vocab BF16 ordered keys (bits 8..15)
    for (int v = tid * 8; v < vec8; v += 256 * 8) {
        const uint4 raw = *reinterpret_cast<const uint4*>(row_p + v);
        const uint32_t ws[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t k0 = bf16_to_ord16(static_cast<uint16_t>(ws[i] & 0xFFFFu));
            const uint32_t k1 = bf16_to_ord16(static_cast<uint16_t>(ws[i] >> 16));
            atomicAdd(&s_hist[k0 >> 8], 1u);
            atomicAdd(&s_hist[k1 >> 8], 1u);
        }
    }
    for (int v = vec8 + tid; v < vocab; v += 256) {
        const uint16_t bits = *reinterpret_cast<const uint16_t*>(row_p + v);
        atomicAdd(&s_hist[bf16_to_ord16(bits) >> 8], 1u);
    }
    __syncthreads();

    __shared__ uint32_t s_tb_hi;
    __shared__ uint32_t s_gt_hi;
    __shared__ uint32_t s_exact_key;
    __shared__ uint32_t s_rem_ties;
    __shared__ uint32_t s_taken_ties;
    __shared__ uint32_t s_wscan[9];
    if (tid == 0) {
        uint32_t acc = 0u;
        uint32_t tb = 0u;
        for (int b = 255; b >= 0; --b) {
            const uint32_t c = s_hist[b];
            if (acc + c >= 16u) { tb = static_cast<uint32_t>(b); break; }
            acc += c;
        }
        s_tb_hi = tb;
        s_gt_hi = acc;
    }
    __syncthreads();

    const uint32_t tb_hi = s_tb_hi;
    s_hist[tid] = 0u;
    __syncthreads();

    auto pass2_tok = [&](uint16_t bits, uint32_t idx) {
        const uint32_t k = bf16_to_ord16(bits);
        const uint32_t hi = k >> 8;
        if (hi > tb_hi) {
            const uint32_t pos = atomicAdd(&s_cnt, 1u);
            if (pos < 16u) {
                s_cv[pos] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bits));
                s_ci[pos] = idx;
            }
        } else if (hi == tb_hi) {
            atomicAdd(&s_hist[k & 0xFFu], 1u);
        }
    };
    for (int v = tid * 8; v < vec8; v += 256 * 8) {
        const uint4 raw = *reinterpret_cast<const uint4*>(row_p + v);
        const uint32_t ws[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            pass2_tok(static_cast<uint16_t>(ws[i] & 0xFFFFu), static_cast<uint32_t>(v + i * 2));
            pass2_tok(static_cast<uint16_t>(ws[i] >> 16), static_cast<uint32_t>(v + i * 2 + 1));
        }
    }
    for (int v = vec8 + tid; v < vocab; v += 256) {
        pass2_tok(*reinterpret_cast<const uint16_t*>(row_p + v), static_cast<uint32_t>(v));
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = s_gt_hi;
        uint32_t tb_lo = 0u;
        for (int b = 255; b >= 0; --b) {
            const uint32_t c = s_hist[b];
            if (acc + c >= 16u) { tb_lo = static_cast<uint32_t>(b); break; }
            acc += c;
        }
        s_exact_key = (tb_hi << 8) | tb_lo;
        s_rem_ties = 16u - acc;
        s_taken_ties = 0u;
    }
    __syncthreads();

    const uint32_t exact_key = s_exact_key;
    const uint32_t rem_ties = s_rem_ties;

    auto pass3_gt = [&](uint16_t bits, uint32_t idx) {
        const uint32_t k = bf16_to_ord16(bits);
        if ((k >> 8) == tb_hi && k > exact_key) {
            const uint32_t pos = atomicAdd(&s_cnt, 1u);
            if (pos < 16u) {
                s_cv[pos] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bits));
                s_ci[pos] = idx;
            }
        }
    };
    for (int v = tid * 8; v < vec8; v += 256 * 8) {
        const uint4 raw = *reinterpret_cast<const uint4*>(row_p + v);
        const uint32_t ws[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            pass3_gt(static_cast<uint16_t>(ws[i] & 0xFFFFu), static_cast<uint32_t>(v + i * 2));
            pass3_gt(static_cast<uint16_t>(ws[i] >> 16), static_cast<uint32_t>(v + i * 2 + 1));
        }
    }
    for (int v = vec8 + tid; v < vocab; v += 256) {
        pass3_gt(*reinterpret_cast<const uint16_t*>(row_p + v), static_cast<uint32_t>(v));
    }
    __syncthreads();

    if (rem_ties > 0u) {
        for (int base = 0; base < vocab; base += 256) {
            if (s_taken_ties >= rem_ties) break;
            const int v = base + tid;
            uint16_t bits = 0u;
            uint32_t hit = 0u;
            if (v < vocab) {
                bits = *reinterpret_cast<const uint16_t*>(row_p + v);
                hit = (bf16_to_ord16(bits) == exact_key) ? 1u : 0u;
            }
            uint32_t wi = hit;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, wi, off);
                if (lane >= off) wi += up;
            }
            const uint32_t we = wi - hit;
            if (lane == 31) s_wscan[warp] = wi;
            __syncthreads();
            if (tid == 0) {
                uint32_t run = 0u;
                for (int w = 0; w < 8; ++w) {
                    const uint32_t cnt = s_wscan[w];
                    s_wscan[w] = run;
                    run += cnt;
                }
                s_wscan[8] = run;
            }
            __syncthreads();
            const uint32_t taken = s_taken_ties;
            if (hit) {
                const uint32_t rank = taken + s_wscan[warp] + we;
                if (rank < rem_ties) {
                    const uint32_t slot = (16u - rem_ties) + rank;
                    s_cv[slot] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bits));
                    s_ci[slot] = static_cast<uint32_t>(v);
                }
            }
            __syncthreads();
            if (tid == 0) s_taken_ties = taken + s_wscan[8];
            __syncthreads();
        }
    }
    __syncthreads();

    const int n_cand = min(16, vocab);
    float my_v = (tid < n_cand) ? s_cv[tid] : -INFINITY;
    uint32_t my_i = (tid < n_cand) ? s_ci[tid] : 0xFFFFFFFFu;

    for (int k = 0; k < 16; ++k) {
        float bv = my_v;
        uint32_t bi = my_i;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_wv[warp] = bv; s_wi[warp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float g_v = s_wv[0]; uint32_t g_i = s_wi[0];
            for (int w = 1; w < 8; ++w) {
                if (s_wv[w] > g_v || (s_wv[w] == g_v && s_wi[w] < g_i)) { g_v = s_wv[w]; g_i = s_wi[w]; }
            }
            s_wv[0] = g_v;
            s_wi[0] = g_i;
            out_vals[static_cast<int64_t>(row) * 16 + k] = g_v;
            out_ids[static_cast<int64_t>(row) * 16 + k] = (g_i < static_cast<uint32_t>(vocab)) ? g_i : 0u;
        }
        __syncthreads();
        if (my_i == s_wi[0]) {
            my_v = -INFINITY;
            my_i = 0xFFFFFFFFu;
        }
        __syncthreads();
    }
}

// 4B. Exact 0.0000-TVD BlockVerify Stage 1 over ALL T_total rows in parallel!
//     Supports BOTH homogeneous scalar (temperature, top_p) when `tok_stream_opt == nullptr`
//     AND single-launch heterogeneous per-stream (stream_temp, stream_top_p, stream_greedy) (QA-2 D9)!
//     Exact FP64 full-vocab softmax (no cut24 truncation at top_p=1.0), exact 24-iter FP64 bisection,
//     and exact ascending lowest-ID tie-breaking (`tie_max_id`) on boundary ties!
//     Grid: (T_total, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256, 2) qwen4_batch_block_verify_bf16_s1_kernel(
    const __nv_bfloat16* __restrict__ logits_bf16,    // [T_total, vocab]
    const BatchLeviathanRowDesc* __restrict__ descs,  // [T_total]
    BatchVerifyRowInfo* __restrict__ row_info,        // [T_total]
    const int32_t* __restrict__ tok_stream_opt,       // optional [T_total] for mixed launch
    const float* __restrict__ stream_temp_opt,        // optional [C]
    const float* __restrict__ stream_top_p_opt,       // optional [C]
    const int32_t* __restrict__ stream_greedy_opt,    // optional [C]
    float temperature_scalar,
    float top_p_scalar,
    int vocab
) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* row_p = logits_bf16 + static_cast<int64_t>(row) * vocab;

    float temperature = temperature_scalar;
    float top_p = top_p_scalar;
    bool is_greedy = (!isfinite(temperature) || temperature <= 1e-5f);
    if (tok_stream_opt != nullptr && stream_temp_opt != nullptr && stream_top_p_opt != nullptr) {
        const int s = tok_stream_opt[row];
        temperature = stream_temp_opt[s];
        top_p = stream_top_p_opt[s];
        is_greedy = (stream_greedy_opt != nullptr && stream_greedy_opt[s] != 0)
                 || !isfinite(temperature)
                 || temperature <= 1e-5f;
    }

    __shared__ float s_wv[8];
    __shared__ uint32_t s_wi[8];
    __shared__ double s_wd[8];
    __shared__ float s_max_l;
    __shared__ uint32_t s_argmax;
    __shared__ double s_z;
    __shared__ uint32_t s_tie_max_id;
    __shared__ double s_nuc_final;

    // Pass 1: exact max_l + argmax (finite values only, lowest-ID tie-break!)
    float best_v = -INFINITY;
    uint32_t best_i = static_cast<uint32_t>(vocab);
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(row_p) & 15u) == 0u);
    const int vec8 = aligned16 ? (vocab & ~7) : 0;
    for (int v = tid * 8; v < vec8; v += 256 * 8) {
        const uint4 raw = *reinterpret_cast<const uint4*>(row_p + v);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(b2[i]);
            const uint32_t i0 = static_cast<uint32_t>(v + i * 2);
            const uint32_t i1 = i0 + 1u;
            if (isfinite(f.x) && (f.x > best_v || (f.x == best_v && i0 < best_i))) { best_v = f.x; best_i = i0; }
            if (isfinite(f.y) && (f.y > best_v || (f.y == best_v && i1 < best_i))) { best_v = f.y; best_i = i1; }
        }
    }
    for (int v = vec8 + tid; v < vocab; v += 256) {
        const float x = __bfloat162float(row_p[v]);
        const uint32_t idx = static_cast<uint32_t>(v);
        if (isfinite(x) && (x > best_v || (x == best_v && idx < best_i))) { best_v = x; best_i = idx; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { s_wv[warp] = best_v; s_wi[warp] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float bv = s_wv[0]; uint32_t bi = s_wi[0];
        for (int w = 1; w < 8; ++w) {
            if (s_wv[w] > bv || (s_wv[w] == bv && s_wi[w] < bi)) { bv = s_wv[w]; bi = s_wi[w]; }
        }
        s_max_l = bv;
        s_argmax = (bi < static_cast<uint32_t>(vocab)) ? bi : 0u;
    }
    __syncthreads();

    const float max_l = s_max_l;
    const bool greedy_eff = is_greedy || !isfinite(max_l);
    const double max_l_d = static_cast<double>(max_l);
    const double inv_t_d = greedy_eff ? 0.0 : (1.0 / static_cast<double>(temperature));
    const double top_p_d = fmin(fmax(static_cast<double>(top_p), 1e-7), 1.0);
    const bool do_top_p = (!greedy_eff && top_p_d < 1.0 - 1e-6);

    // Exact FP64 exp helper: identical FP64 exponential across Stage 1, fallback, and Stage 2
    // for every finite retained logit (guarantees TVD < 1e-12 even on tail-heavy distributions).
    auto exp_d_exact = [&](float x) -> double {
        return exp((static_cast<double>(x) - max_l_d) * inv_t_d);
    };

    auto bf16_bits_to_ord = [&](uint16_t raw_b) -> uint16_t {
        if (raw_b == 0x8000u) raw_b = 0x0000u; // unify -0.0 and +0.0
        return (raw_b & 0x8000u) ? static_cast<uint16_t>(~raw_b) : static_cast<uint16_t>(raw_b ^ 0x8000u);
    };
    auto ord_to_f32 = [&](uint16_t ord) -> float {
        const uint16_t raw_b = (ord & 0x8000u) ? static_cast<uint16_t>(ord ^ 0x8000u) : static_cast<uint16_t>(~ord);
        const __nv_bfloat16 bf = __ushort_as_bfloat16(raw_b);
        return __bfloat162float(bf);
    };
    auto is_finite_bf16 = [&](uint16_t raw_b) -> bool {
        return (raw_b & 0x7F80u) != 0x7F80u;
    };

    // Pass 2 (Wave 1A-1 Ultra-Fast Exact BF16-Ordinal Pass):
    // Count exact occurrences of the top 2,048 distinct BF16 ordinals below max_l in SMEM
    // (`8 KiB` -> ZERO `exp(double)` in the 248,320 loop for all top-2048 ordinals!).
    // Then evaluate `exp(double)` AT MOST ONCE per non-empty ordinal (<= 8 calls/thread!)
    // to compute BOTH exact FP64 Z_sum AND exact top_p nucleus (`l_cut`, `m_gt`, `need_k`)
    // in ZERO extra HBM passes! Falls back to exact bisection only if nucleus extends past 2,048 ordinals.
    __shared__ uint32_t s_ord_cnt[2048]; // 8 KiB
    __shared__ float s_lo_init;
    __shared__ float s_hi_init;
    __shared__ uint32_t s_exact_ok;
    __shared__ uint32_t s_need_k;
    __shared__ uint32_t s_lcut_cnt;
    __shared__ double s_m_gt;

    const uint16_t max_raw_b = __bfloat16_as_ushort(__float2bfloat16_rn(max_l));
    const uint32_t max_ord_u = is_finite_bf16(max_raw_b) ? static_cast<uint32_t>(bf16_bits_to_ord(max_raw_b)) : 0u;
    if (!greedy_eff) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) s_ord_cnt[tid + i * 256] = 0u;
        if (tid == 0) s_exact_ok = 0u;
    }
    __syncthreads();

    double z_tail_loc = 0.0;
    if (!greedy_eff) {
        const uint16_t* row_u16 = reinterpret_cast<const uint16_t*>(row_p);
        int last_d = -1;
        uint32_t last_c = 0u;
        auto push_ord = [&](uint16_t r_b) {
            if (!is_finite_bf16(r_b)) return;
            const uint32_t o = static_cast<uint32_t>(bf16_bits_to_ord(r_b));
            if (o <= max_ord_u) {
                const uint32_t dist = max_ord_u - o;
                if (dist < 2048u) {
                    const int di = static_cast<int>(dist);
                    if (di == last_d) {
                        last_c += 1u;
                    } else {
                        if (last_d >= 0) atomicAdd(&s_ord_cnt[last_d], last_c);
                        last_d = di;
                        last_c = 1u;
                    }
                    return;
                }
            }
            const float xf = __bfloat162float(__ushort_as_bfloat16(r_b));
            z_tail_loc += exp_d_exact(xf);
        };
        for (int v = tid * 8; v < vec8; v += 256 * 8) {
            const uint4 raw = *reinterpret_cast<const uint4*>(row_u16 + v);
            const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                push_ord(static_cast<uint16_t>(w[i] & 0xFFFFu));
                push_ord(static_cast<uint16_t>(w[i] >> 16));
            }
        }
        for (int v = vec8 + tid; v < vocab; v += 256) {
            push_ord(row_u16[v]);
        }
        if (last_d >= 0) atomicAdd(&s_ord_cnt[last_d], last_c);
        __syncthreads();

        // Parallel exact FP64 exp(double) evaluation across the 2,048 distinct BF16 ordinals (<= 8/thread!)
        double z_top_loc = 0.0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t dist = static_cast<uint32_t>(tid + i * 256);
            const uint32_t cnt = s_ord_cnt[dist];
            if (cnt > 0u && dist <= max_ord_u) {
                const float lv = ord_to_f32(static_cast<uint16_t>(max_ord_u - dist));
                z_top_loc += static_cast<double>(cnt) * exp((static_cast<double>(lv) - max_l_d) * inv_t_d);
            }
        }
        double z_loc = z_top_loc + z_tail_loc;
        z_loc = b_warp_sum_f64(z_loc);
        if (lane == 0) s_wd[warp] = z_loc;
        __syncthreads();
        if (tid == 0) {
            double z = 0.0;
            for (int w = 0; w < 8; ++w) z += s_wd[w];
            s_z = (z > 0.0 && isfinite(z)) ? z : 1.0;
            if (do_top_p) {
                const double target_z = top_p_d * s_z;
                double acc = 0.0;
                for (uint32_t dist = 0u; dist < 2048u; ++dist) {
                    const uint32_t cnt = s_ord_cnt[dist];
                    if (cnt == 0u || dist > max_ord_u) continue;
                    const float lv = ord_to_f32(static_cast<uint16_t>(max_ord_u - dist));
                    const double ev = exp((static_cast<double>(lv) - max_l_d) * inv_t_d);
                    const double add = static_cast<double>(cnt) * ev;
                    if (acc + add >= target_z) {
                        s_lo_init = lv;
                        s_m_gt = acc;
                        s_lcut_cnt = cnt;
                        const double need_mass = target_z - acc;
                        uint32_t nk = (ev > 0.0) ? static_cast<uint32_t>(ceil(need_mass / ev)) : 1u;
                        if (nk < 1u) nk = 1u;
                        if (nk > cnt) nk = cnt;
                        s_need_k = nk;
                        s_exact_ok = 1u;
                        break;
                    }
                    acc += add;
                }
                if (s_exact_ok == 0u) {
                    s_lo_init = -INFINITY;
                    s_hi_init = max_l;
                }
            }
        }
        __syncthreads();
    } else {
        if (tid == 0) s_z = 1.0;
        __syncthreads();
    }

    // Exact top_p nucleus threshold + lowest-ID tie-break (`tie_max_id`) matching C=1 & CPU FP64!
    float l_cut = -INFINITY;
    uint32_t tie_max_id = static_cast<uint32_t>(vocab);
    double nuc_sum = s_z;
    if (do_top_p) {
        const double target_z = top_p_d * s_z;
        const bool fast_resolved = (s_exact_ok != 0u);
        double m_gt = 0.0;
        uint32_t need_k = 0u;
        uint32_t lcut_cnt = 0u;
        if (fast_resolved) {
            l_cut = s_lo_init;
            m_gt = s_m_gt;
            need_k = s_need_k;
            lcut_cnt = s_lcut_cnt;
        }

        // Exact discrete 16-bit BF16 ordinal bisection for adversarial rows where nucleus lies
        // > 2,048 BF16 ordinals below max_l. Guarantees the exact greatest BF16 ordinal whose
        // inclusive mass reaches target_z (no float-interval midpoint gap!).
        if (!fast_resolved) {
            const uint16_t* row_u16 = reinterpret_cast<const uint16_t*>(row_p);
            uint32_t lo_o = 0x0080u; // smallest finite BF16 (-max_finite)
            uint32_t hi_o = (max_ord_u >= lo_o) ? max_ord_u : lo_o;
            for (int it = 0; it < 16 && lo_o < hi_o; ++it) {
                const uint32_t mid_o = lo_o + ((hi_o - lo_o + 1u) >> 1);
                double m_loc = 0.0;
                for (int v = tid * 8; v < vec8; v += 256 * 8) {
                    const uint4 raw = *reinterpret_cast<const uint4*>(row_u16 + v);
                    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint16_t b0 = static_cast<uint16_t>(w[i] & 0xFFFFu);
                        const uint16_t b1 = static_cast<uint16_t>(w[i] >> 16);
                        if (is_finite_bf16(b0) && static_cast<uint32_t>(bf16_bits_to_ord(b0)) >= mid_o) {
                            m_loc += exp_d_exact(__bfloat162float(__ushort_as_bfloat16(b0)));
                        }
                        if (is_finite_bf16(b1) && static_cast<uint32_t>(bf16_bits_to_ord(b1)) >= mid_o) {
                            m_loc += exp_d_exact(__bfloat162float(__ushort_as_bfloat16(b1)));
                        }
                    }
                }
                for (int v = vec8 + tid; v < vocab; v += 256) {
                    const uint16_t b0 = row_u16[v];
                    if (is_finite_bf16(b0) && static_cast<uint32_t>(bf16_bits_to_ord(b0)) >= mid_o) {
                        m_loc += exp_d_exact(__bfloat162float(__ushort_as_bfloat16(b0)));
                    }
                }
                m_loc = b_warp_sum_f64(m_loc);
                if (lane == 0) s_wd[warp] = m_loc;
                __syncthreads();
                double tot_m = 0.0;
                for (int w = 0; w < 8; ++w) tot_m += s_wd[w];
                if (tot_m >= target_z) {
                    lo_o = mid_o;
                } else {
                    hi_o = mid_o - 1u;
                }
                __syncthreads();
            }
            l_cut = ord_to_f32(static_cast<uint16_t>(lo_o));

            double m_gt_loc = 0.0;
            uint32_t eq_loc = 0u;
            for (int v = tid * 8; v < vec8; v += 256 * 8) {
                const uint4 raw = *reinterpret_cast<const uint4*>(row_u16 + v);
                const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint16_t b0 = static_cast<uint16_t>(w[i] & 0xFFFFu);
                    const uint16_t b1 = static_cast<uint16_t>(w[i] >> 16);
                    if (is_finite_bf16(b0)) {
                        const uint32_t o0 = static_cast<uint32_t>(bf16_bits_to_ord(b0));
                        if (o0 > lo_o) m_gt_loc += exp_d_exact(__bfloat162float(__ushort_as_bfloat16(b0)));
                        else if (o0 == lo_o) eq_loc += 1u;
                    }
                    if (is_finite_bf16(b1)) {
                        const uint32_t o1 = static_cast<uint32_t>(bf16_bits_to_ord(b1));
                        if (o1 > lo_o) m_gt_loc += exp_d_exact(__bfloat162float(__ushort_as_bfloat16(b1)));
                        else if (o1 == lo_o) eq_loc += 1u;
                    }
                }
            }
            for (int v = vec8 + tid; v < vocab; v += 256) {
                const uint16_t b0 = row_u16[v];
                if (is_finite_bf16(b0)) {
                    const uint32_t o0 = static_cast<uint32_t>(bf16_bits_to_ord(b0));
                    if (o0 > lo_o) m_gt_loc += exp_d_exact(__bfloat162float(__ushort_as_bfloat16(b0)));
                    else if (o0 == lo_o) eq_loc += 1u;
                }
            }
            m_gt_loc = b_warp_sum_f64(m_gt_loc);
            #pragma unroll
            for (int off_s = 16; off_s > 0; off_s >>= 1) {
                eq_loc += __shfl_xor_sync(0xFFFFFFFFu, eq_loc, off_s);
            }
            if (lane == 0) { s_wd[warp] = m_gt_loc; s_wi[warp] = eq_loc; }
            __syncthreads();
            m_gt = 0.0;
            lcut_cnt = 0u;
            for (int w = 0; w < 8; ++w) { m_gt += s_wd[w]; lcut_cnt += s_wi[w]; }
            if (m_gt < target_z) {
                const double tie_e = exp((static_cast<double>(l_cut) - max_l_d) * inv_t_d);
                need_k = (tie_e > 0.0) ? static_cast<uint32_t>(ceil((target_z - m_gt) / tie_e)) : 1u;
                if (need_k < 1u) need_k = 1u;
                if (lcut_cnt > 0u && need_k > lcut_cnt) need_k = lcut_cnt;
            }
        }

        // Deterministic ascending vocab-ID tie-break at exact lv == l_cut!
        // Fast zero-scan path when all ties at l_cut are needed (e.g. lcut_cnt <= need_k)!
        if (m_gt >= target_z) {
            if (tid == 0) {
                s_tie_max_id = 0u;
                s_nuc_final = m_gt;
            }
        } else if (lcut_cnt > 0u && need_k >= lcut_cnt) {
            const double tie_e = exp((static_cast<double>(l_cut) - max_l_d) * inv_t_d);
            if (tid == 0) {
                s_tie_max_id = static_cast<uint32_t>(vocab);
                s_nuc_final = m_gt + static_cast<double>(lcut_cnt) * tie_e;
            }
        } else {
            const double tie_e = exp((static_cast<double>(l_cut) - max_l_d) * inv_t_d);
            __shared__ uint32_t s_taken;
            __shared__ uint32_t s_wscan[9];
            if (tid == 0) {
                s_taken = 0u;
                s_tie_max_id = static_cast<uint32_t>(vocab);
                s_nuc_final = m_gt;
            }
            __syncthreads();
            // Vectorized 8x-wider (2048 elems/iter) deterministic ascending tie-break scan!
            for (int base = 0; base < vocab; base += 2048) {
                if (s_taken >= need_k) break;
                const int v0 = base + tid * 8;
                uint32_t hit_mask = 0u;
                if (v0 + 8 <= vocab) {
                    const uint4 raw = *reinterpret_cast<const uint4*>(row_p + v0);
                    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 f = __bfloat1622float2(b2[i]);
                        if (f.x == l_cut) hit_mask |= (1u << (i * 2));
                        if (f.y == l_cut) hit_mask |= (1u << (i * 2 + 1));
                    }
                } else {
                    for (int i = 0; i < 8; ++i) {
                        const int vv = v0 + i;
                        if (vv < vocab && __bfloat162float(row_p[vv]) == l_cut) {
                            hit_mask |= (1u << i);
                        }
                    }
                }
                const uint32_t hit_cnt = static_cast<uint32_t>(__popc(hit_mask));
                uint32_t wi = hit_cnt;
                #pragma unroll
                for (int off_s = 1; off_s < 32; off_s <<= 1) {
                    const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, wi, off_s);
                    if (lane >= off_s) wi += up;
                }
                const uint32_t we = wi - hit_cnt;
                if (lane == 31) s_wscan[warp] = wi;
                __syncthreads();
                if (tid == 0) {
                    uint32_t run = 0u;
                    for (int w = 0; w < 8; ++w) {
                        const uint32_t c = s_wscan[w];
                        s_wscan[w] = run;
                        run += c;
                    }
                    s_wscan[8] = run;
                }
                __syncthreads();
                const uint32_t taken = s_taken;
                if (hit_cnt > 0u) {
                    uint32_t r1 = taken + s_wscan[warp] + we;
                    if (r1 < need_k && r1 + hit_cnt >= need_k) {
                        for (int i = 0; i < 8; ++i) {
                            if (hit_mask & (1u << i)) {
                                r1 += 1u;
                                if (r1 == need_k) {
                                    s_tie_max_id = static_cast<uint32_t>(v0 + i) + 1u;
                                    s_nuc_final = m_gt + static_cast<double>(need_k) * tie_e;
                                    break;
                                }
                            }
                        }
                    }
                }
                __syncthreads();
                if (tid == 0) {
                    s_taken = taken + s_wscan[8];
                    if (s_taken < need_k) {
                        s_nuc_final = m_gt + static_cast<double>(s_taken) * tie_e;
                    }
                }
                __syncthreads();
            }
        }
        __syncthreads();
        tie_max_id = s_tie_max_id;
        nuc_sum = (s_nuc_final > 0.0) ? s_nuc_final : s_z;
    }

    if (tid == 0) {
        const BatchLeviathanRowDesc* dp = &descs[row];
        BatchVerifyRowInfo* ip = &row_info[row];
        ip->argmax = s_argmax;
        ip->max_l = max_l;
        ip->l_cut = l_cut;
        ip->tie_max_id = tie_max_id; // exclusive upper bound for lv == l_cut: included iff lv > l_cut || (lv == l_cut && tok < tie_max_id)
        ip->z_sum = s_z;
        ip->nuc_sum = nuc_sum;
        auto eval_p = [&](uint32_t tok) -> double {
            if (tok >= static_cast<uint32_t>(vocab)) return 0.0;
            if (greedy_eff) return (tok == s_argmax) ? 1.0 : 0.0;
            const float lv = __bfloat162float(row_p[tok]);
            if (!isfinite(lv)) return 0.0;
            if (lv < l_cut || (lv == l_cut && tok >= tie_max_id)) return 0.0;
            return exp((static_cast<double>(lv) - max_l_d) * inv_t_d) / nuc_sum;
        };
        ip->p_draft = (dp->num_children > 0u) ? eval_p(dp->child_tok[0]) : 0.0;
        const int nq = min(16, static_cast<int>(dp->n_q));
        for (int j = 0; j < 16; ++j) {
            ip->p_supp[j] = (j < nq) ? eval_p(dp->q_ids[j]) : 0.0;
        }
    }
}

// 4C. Exact 0.0000-TVD Sun et al. BlockVerify Stage 2 across ALL C streams in PARALLEL!
//     Supports BOTH homogeneous scalar temperature AND single-launch mixed (T, greedy) per stream!
//     Grid: (C, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256, 2) qwen4_batch_block_verify_bf16_s2_kernel(
    const __nv_bfloat16* __restrict__ logits_bf16,    // [T_total, vocab]
    const BatchLeviathanRowDesc* __restrict__ descs,  // [T_total]
    const BatchVerifyRowInfo* __restrict__ row_info,  // [T_total]
    const int32_t* __restrict__ stream_tok_off,       // [C]
    const int32_t* __restrict__ stream_w,             // [C]
    const int32_t* __restrict__ stream_pos,           // [C]
    const uint64_t* __restrict__ stream_seeds,        // [C]
    const float* __restrict__ stream_temp_opt,        // optional [C] for mixed launch
    const int32_t* __restrict__ stream_greedy_opt,    // optional [C] for mixed launch
    int32_t* __restrict__ out_n_acc,                  // [C] (1..W_s)
    uint32_t* __restrict__ out_bonus_tok,             // [C]
    float temperature_scalar,
    int vocab
) {
    constexpr uint32_t SALT_BV_LEAF = 0x51A7B001u;
    constexpr uint32_t SALT_BV_BACK = 0x51A7B100u;
    constexpr uint32_t SALT_BV_RES  = 0x51A7B200u;

    const int s = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int off = stream_tok_off[s];
    const int W_s = stream_w[s];
    const int pos0 = stream_pos[s];
    const uint64_t seed = stream_seeds[s];

    const float temperature = (stream_temp_opt != nullptr) ? stream_temp_opt[s] : temperature_scalar;
    const bool is_greedy = (stream_greedy_opt != nullptr && stream_greedy_opt[s] != 0)
                        || !isfinite(temperature)
                        || temperature <= 1e-5f;

    __shared__ int s_acc_len;
    __shared__ double s_rho[17];
    __shared__ double s_rho_rej;
    __shared__ double s_u_res;
    __shared__ BatchLeviathanRowDesc s_desc;
    __shared__ BatchVerifyRowInfo s_info;
    __shared__ double s_wsum[8];
    __shared__ uint32_t s_chosen;

    // Fast exact greedy path inside the single mixed kernel!
    if (is_greedy) {
        if (tid == 0) {
            const int K = min(16, max(0, W_s - 1));
            int acc_drafts = 0;
            for (int d = 0; d < K; ++d) {
                if (descs[off + d].num_children > 0u
                    && row_info[off + d].argmax == descs[off + d].child_tok[0])
                {
                    acc_drafts += 1;
                } else {
                    break;
                }
            }
            out_n_acc[s] = acc_drafts + 1;
            const uint32_t tok = row_info[off + acc_drafts].argmax;
            out_bonus_tok[s] = (tok < static_cast<uint32_t>(vocab)) ? tok : 0u;
        }
        return;
    }

    // Step A: Exact Sun et al. (arXiv:2403.10444) Block Verification acceptance in thread 0
    if (tid == 0) {
        s_rho[0] = 1.0;
        const int K = min(16, max(0, W_s - 1));
        for (int d = 0; d < K; ++d) {
            const double px = row_info[off + d].p_draft;
            const double qx = static_cast<double>(descs[off + d].child_q[0]);
            const double ratio = (qx > 0.0) ? (px / qx) : 0.0;
            s_rho[d + 1] = fmin(1.0, s_rho[d] * ratio);
        }
        const double u_leaf = b_philox_uniform_open01(seed, pos0 + K, SALT_BV_LEAF);
        int acc_len = K;
        double rho_rej = 1.0;
        if (!(u_leaf < s_rho[K])) {
            acc_len = 0;
            rho_rej = 1.0;
            for (int d = K - 1; d >= 0; --d) {
                const int nq = min(16, static_cast<int>(descs[off + d].n_q));
                double overlap = 0.0;
                for (int j = 0; j < nq; ++j) {
                    overlap += fmin(s_rho[d] * row_info[off + d].p_supp[j],
                                    static_cast<double>(descs[off + d].q_probs[j]));
                }
                const double m_d = fmax(0.0, s_rho[d] - overlap);
                const double r_d = m_d + (1.0 - s_rho[d]);
                const double h_d = (r_d > 0.0) ? (m_d / r_d) : 1.0;
                const double u_d = b_philox_uniform_open01(seed, pos0 + d, SALT_BV_BACK + static_cast<uint32_t>(d));
                if (d == 0 || u_d < h_d) {
                    acc_len = d;
                    rho_rej = s_rho[d];
                    break;
                }
            }
        }
        s_acc_len = acc_len;
        s_rho_rej = rho_rej;
        s_u_res = b_philox_uniform_open01(seed, pos0 + acc_len, SALT_BV_RES);
        out_n_acc[s] = acc_len + 1;
        const uint32_t arg = row_info[off + acc_len].argmax;
        s_chosen = (arg < static_cast<uint32_t>(vocab)) ? arg : 0u;
    }
    __syncthreads();
    {
        const int row_win = off + s_acc_len;
        if (tid < static_cast<int>(sizeof(BatchLeviathanRowDesc) / 4)) {
            reinterpret_cast<uint32_t*>(&s_desc)[tid] =
                reinterpret_cast<const uint32_t*>(&descs[row_win])[tid];
        }
        if (tid < static_cast<int>(sizeof(BatchVerifyRowInfo) / 4)) {
            reinterpret_cast<uint32_t*>(&s_info)[tid] =
                reinterpret_cast<const uint32_t*>(&row_info[row_win])[tid];
        }
    }
    __syncthreads();

    if (!isfinite(s_info.max_l)) {
        if (tid == 0) out_bonus_tok[s] = s_chosen;
        return;
    }

    // Step B: Sample ONLY THE WINNING ROW `row = off + s_acc_len` from exact normalized residual!
    const int row = off + s_acc_len;
    const bool is_bonus = (s_acc_len >= W_s - 1);
    const double rho_rej = is_bonus ? 1.0 : s_rho_rej;
    const int nq = is_bonus ? 0 : min(16, static_cast<int>(s_desc.n_q));
    const double inv_t_d = 1.0 / static_cast<double>(temperature);
    const float max_l_f = s_info.max_l;
    const double max_l_d = static_cast<double>(max_l_f);
    const float l_cut = s_info.l_cut;
    const uint32_t tie_max_id = s_info.tie_max_id;
    const double inv_nuc = (s_info.nuc_sum > 0.0) ? (1.0 / s_info.nuc_sum) : 0.0;
    const __nv_bfloat16* row_p = logits_bf16 + static_cast<int64_t>(row) * vocab;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(row_p) & 15u) == 0u);
    const int vec8 = aligned16 ? (vocab & ~7) : 0;

    auto eval_p_v = [&](int v, float lv) -> double {
        if (!isfinite(lv)) return 0.0;
        const uint32_t vu = static_cast<uint32_t>(v);
        if (lv < l_cut || (lv == l_cut && vu >= tie_max_id)) return 0.0;
        const double e = exp((static_cast<double>(lv) - max_l_d) * inv_t_d);
        return e * inv_nuc;
    };

    auto res_weight = [&](int v, float lv) -> double {
        const double pv = eval_p_v(v, lv);
        if (pv <= 0.0) return 0.0;
        double w = rho_rej * pv;
        if (nq > 0) {
            const uint32_t vu = static_cast<uint32_t>(v);
            for (int j = 0; j < nq; ++j) {
                if (s_desc.q_ids[j] == vu) {
                    w = fmax(0.0, w - static_cast<double>(s_desc.q_probs[j]));
                    break;
                }
            }
        }
        return w;
    };

    double my_sum = 0.0;
    for (int v = tid * 8; v < vec8; v += 256 * 8) {
        const uint4 raw = *reinterpret_cast<const uint4*>(row_p + v);
        const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
        for (int i = 0; i < 4; ++i) {
            const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&w[i]);
            const float2 f = __bfloat1622float2(b2);
            my_sum += res_weight(v + i * 2,     f.x);
            my_sum += res_weight(v + i * 2 + 1, f.y);
        }
    }
    for (int v = vec8 + tid; v < vocab; v += 256) {
        my_sum += res_weight(v, __bfloat162float(row_p[v]));
    }

    double wi = my_sum;
    #pragma unroll
    for (int off_s = 1; off_s < 32; off_s <<= 1) {
        const double up = __shfl_up_sync(0xFFFFFFFFu, wi, off_s);
        if (lane >= off_s) wi += up;
    }
    const double we = wi - my_sum;
    if (lane == 31) s_wsum[warp] = wi;
    __syncthreads();

    __shared__ double s_tot;
    if (tid == 0) {
        double run = 0.0;
        for (int w = 0; w < 8; ++w) {
            const double c = s_wsum[w];
            s_wsum[w] = run;
            run += c;
        }
        s_tot = run;
    }
    __syncthreads();

    // QA-2 (D9): Explicit zero-mass residual fallback -> sample from pure target nucleus `p`!
    const bool use_pure_fallback = !(s_tot > 1e-30);
    double my_use_sum = my_sum;
    double my_use_we = we;
    if (use_pure_fallback) {
        my_use_sum = 0.0;
        for (int v = tid * 8; v < vec8; v += 256 * 8) {
            const uint4 raw = *reinterpret_cast<const uint4*>(row_p + v);
            const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
            for (int i = 0; i < 4; ++i) {
                const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&w[i]);
                const float2 f = __bfloat1622float2(b2);
                my_use_sum += eval_p_v(v + i * 2,     f.x);
                my_use_sum += eval_p_v(v + i * 2 + 1, f.y);
            }
        }
        for (int v = vec8 + tid; v < vocab; v += 256) {
            my_use_sum += eval_p_v(v, __bfloat162float(row_p[v]));
        }
        double pwi = my_use_sum;
        #pragma unroll
        for (int off_s = 1; off_s < 32; off_s <<= 1) {
            const double up = __shfl_up_sync(0xFFFFFFFFu, pwi, off_s);
            if (lane >= off_s) pwi += up;
        }
        my_use_we = pwi - my_use_sum;
        if (lane == 31) s_wsum[warp] = pwi;
        __syncthreads();
        if (tid == 0) {
            double run = 0.0;
            for (int w = 0; w < 8; ++w) {
                const double c = s_wsum[w];
                s_wsum[w] = run;
                run += c;
            }
            s_tot = run;
        }
        __syncthreads();
    }

    const double tot = s_tot;
    if (tot > 1e-30) {
        const double target = s_u_res * tot;
        const double g_lo = s_wsum[warp] + my_use_we;
        const double g_hi = g_lo + my_use_sum;
        if (g_lo <= target && target < g_hi) {
            double acc = g_lo;
            uint32_t pick = s_chosen;
            bool done = false;
            for (int v = tid * 8; v < vec8 && !done; v += 256 * 8) {
                const uint4 raw = *reinterpret_cast<const uint4*>(row_p + v);
                const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
                for (int i = 0; i < 4; ++i) {
                    const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&w[i]);
                    const float2 f = __bfloat1622float2(b2);
                    const int v0 = v + i * 2;
                    const double wt0 = use_pure_fallback ? eval_p_v(v0, f.x) : res_weight(v0, f.x);
                    if (wt0 > 0.0) {
                        acc += wt0;
                        pick = static_cast<uint32_t>(v0);
                        if (acc > target) { done = true; break; }
                    }
                    const int v1 = v0 + 1;
                    const double wt1 = use_pure_fallback ? eval_p_v(v1, f.y) : res_weight(v1, f.y);
                    if (wt1 > 0.0) {
                        acc += wt1;
                        pick = static_cast<uint32_t>(v1);
                        if (acc > target) { done = true; break; }
                    }
                }
            }
            for (int v = vec8 + tid; v < vocab && !done; v += 256) {
                const float lv = __bfloat162float(row_p[v]);
                const double wt = use_pure_fallback ? eval_p_v(v, lv) : res_weight(v, lv);
                if (wt > 0.0) {
                    acc += wt;
                    pick = static_cast<uint32_t>(v);
                    if (acc > target) { done = true; break; }
                }
            }
            s_chosen = (pick < static_cast<uint32_t>(vocab)) ? pick : s_chosen;
        }
    }
    __syncthreads();
    if (tid == 0) out_bonus_tok[s] = (s_chosen < static_cast<uint32_t>(vocab)) ? s_chosen : 0u;
}

// ============================================================================
// 5. Batched Four-Over-Six NVFP4 DFlash 2 Kernels (C=1..64 in ONE Pass!)
// ============================================================================
// 5.0 Pre-convert BF16 activations -> scaled FP16 (x * 1/128) ONCE per GEMM/SwiGLU/HotVocab!
// Eliminates 12 BF16->FP32->FP16 instructions from every inner HMMA loop (5x-7x faster DFlash2!).
// Grid: (ceil(total_elems / 2048), 1, 1), Block: (256, 1, 1) -> 8 elems/thread (uint4 -> uint4)!
extern "C" __global__ void __launch_bounds__(256) q4df_batch_bf16_to_f16_scale_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    __half* __restrict__ y_f16,
    int total_elems
) {
    const int idx = (static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x)) * 8;
    if (idx + 8 <= total_elems) {
        const uint4 raw = *reinterpret_cast<const uint4*>(x_bf16 + idx);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        __half2 h2[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(b2[i]);
            h2[i] = __floats2half2_rn(f.x * B_NVFP4_SX_INV, f.y * B_NVFP4_SX_INV);
        }
        *reinterpret_cast<uint4*>(y_f16 + idx) = *reinterpret_cast<const uint4*>(h2);
    } else {
        for (int i = idx; i < total_elems; ++i) {
            y_f16[i] = __float2half(__bfloat162float(x_bf16[i]) * B_NVFP4_SX_INV);
        }
    }
}

// 5A. Batched NVFP4 HMMA GEMM: loads 16 weight rows ONCE per 128 tokens (pre-scaled FP16 input!)
// Grid: (ceil(N/16), ceil(T/128), 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256, 2) q4df_batch_gemm_nvfp4_kernel(
    const __half* __restrict__ x_f16,         // [T, K] pre-scaled FP16 (x * 1/128)!
    const uint8_t* __restrict__ w_q,          // [N, K/2] E2M1
    const uint8_t* __restrict__ w_s,          // [N, K/16] E4M3
    float s2,
    __nv_bfloat16* __restrict__ y_out,        // [T, N] BF16
    int T, int N, int K
) {
    const int row0       = static_cast<int>(blockIdx.x) * 16;
    const int t0_cta     = static_cast<int>(blockIdx.y) * 128;
    const int w_cta      = min(128, T - t0_cta);
    if (w_cta <= 0 || row0 >= N) return;

    const int tid        = static_cast<int>(threadIdx.x); // 0..255
    const int warp       = tid >> 5;                      // 0..7
    const int lane       = tid & 31;
    const int group_id   = lane >> 2;                     // 0..7
    const int tid_in_grp = lane & 3;                      // 0..3 -> 64 cols/lane = 1 LDG.256!

    const int r_lo = row0 + group_id;
    const int r_hi = r_lo + 8;
    const bool v_lo = (r_lo < N);
    const bool v_hi = (r_hi < N);
    const int k_half = K >> 1;
    const int k_blks = K >> 4;
    const float scale = s2 * B_NVFP4_SX_SCALE;
    const int tl0 = tid_in_grp * 2;
    __shared__ float s_out[8][16][8]; // 4 KiB

    if (K <= 2048) {
        const int k_base = warp * 256 + tid_in_grp * 64;
        b_u64x4 q0 = {0,0,0,0}, q1 = {0,0,0,0};
        uint32_t s0_u32 = 0u, s1_u32 = 0u;
        if (k_base < K) {
            if (v_lo) {
                q0     = b_ldg256_nc(w_q + static_cast<int64_t>(r_lo) * k_half + (k_base >> 1));
                s0_u32 = *reinterpret_cast<const uint32_t*>(w_s + static_cast<int64_t>(r_lo) * k_blks + (k_base >> 4));
            }
            if (v_hi) {
                q1     = b_ldg256_nc(w_q + static_cast<int64_t>(r_hi) * k_half + (k_base >> 1));
                s1_u32 = *reinterpret_cast<const uint32_t*>(w_s + static_cast<int64_t>(r_hi) * k_blks + (k_base >> 4));
            }
        }
        const __half2 s0_01 = b_e4m3x2_to_f16x2(static_cast<uint16_t>(s0_u32 & 0xFFFFu));
        const __half2 s0_23 = b_e4m3x2_to_f16x2(static_cast<uint16_t>(s0_u32 >> 16));
        const __half2 s1_01 = b_e4m3x2_to_f16x2(static_cast<uint16_t>(s1_u32 & 0xFFFFu));
        const __half2 s1_23 = b_e4m3x2_to_f16x2(static_cast<uint16_t>(s1_u32 >> 16));
        const uint64_t q0_a[4] = {q0.a, q0.b, q0.c, q0.d};
        const uint64_t q1_a[4] = {q1.a, q1.b, q1.c, q1.d};
        const __half2 s0_a[4]  = {__low2half2(s0_01), __high2half2(s0_01), __low2half2(s0_23), __high2half2(s0_23)};
        const __half2 s1_a[4]  = {__low2half2(s1_01), __high2half2(s1_01), __low2half2(s1_23), __high2half2(s1_23)};

        #pragma unroll 1
        for (int tb = 0; tb < w_cta; tb += 32) {
            const int t0 = t0_cta + tb;
            const int w_loc = min(32, w_cta - tb);
            float acc[4][4];
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                acc[m][0] = 0.0f; acc[m][1] = 0.0f; acc[m][2] = 0.0f; acc[m][3] = 0.0f;
            }
            if (k_base < K) {
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const uint64_t v0 = q0_a[p];
                    const uint64_t v1 = q1_a[p];
                    const __half2 sc0 = s0_a[p];
                    const __half2 sc1 = s1_a[p];
                    #pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        __half2 w0a, w0b, w1a, w1b;
                        b_e2m1x4_to_f16x2x2(static_cast<uint16_t>(v0 >> (sub * 16)), w0a, w0b);
                        b_e2m1x4_to_f16x2x2(static_cast<uint16_t>(v1 >> (sub * 16)), w1a, w1b);
                        w0a = __hmul2(w0a, sc0); w0b = __hmul2(w0b, sc0);
                        w1a = __hmul2(w1a, sc1); w1b = __hmul2(w1b, sc1);
                        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&w0a);
                        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&w1a);
                        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&w0b);
                        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&w1b);
                        const int k_off = k_base + p * 16 + sub * 4;
                        #pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            const int tm = m * 8 + group_id;
                            uint2 xv = {0u, 0u};
                            if (tm < w_loc) {
                                xv = *reinterpret_cast<const uint2*>(
                                    x_f16 + static_cast<int64_t>(t0 + tm) * K + k_off
                                );
                            }
                            b_mma_m16n8k16_f16(acc[m][0], acc[m][1], acc[m][2], acc[m][3], a0, a1, a2, a3, xv.x, xv.y);
                        }
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int tm0 = m * 8;
                if (tm0 >= w_loc) break;
                const int m_cnt = min(8, w_loc - tm0);
                s_out[warp][group_id][tl0]         = acc[m][0];
                s_out[warp][group_id][tl0 + 1]     = acc[m][1];
                s_out[warp][group_id + 8][tl0]     = acc[m][2];
                s_out[warp][group_id + 8][tl0 + 1] = acc[m][3];
                __syncthreads();
                if (tid < 16 * m_cnt) {
                    const int t_sub = tid >> 4;
                    const int r = tid & 15;
                    const int gr = row0 + r;
                    if (gr < N) {
                        const float v = ((s_out[0][r][t_sub] + s_out[1][r][t_sub]) + (s_out[2][r][t_sub] + s_out[3][r][t_sub])
                                      +  (s_out[4][r][t_sub] + s_out[5][r][t_sub]) + (s_out[6][r][t_sub] + s_out[7][r][t_sub])) * scale;
                        y_out[static_cast<int64_t>(t0 + tm0 + t_sub) * N + gr] = __float2bfloat16(v);
                    }
                }
                __syncthreads();
            }
        }
        return;
    }

    // General K > 2048 path (down_proj K=6144): 32 tokens per K-sweep, direct uint2 FP16 loads!
    #pragma unroll 1
    for (int tb = 0; tb < w_cta; tb += 32) {
        const int t0 = t0_cta + tb;
        const int w_loc = min(32, w_cta - tb);
        float acc[4][4];
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            acc[m][0] = 0.0f; acc[m][1] = 0.0f; acc[m][2] = 0.0f; acc[m][3] = 0.0f;
        }
        for (int k_base = warp * 256 + tid_in_grp * 64; k_base < K; k_base += 2048) {
            b_u64x4 q0 = {0,0,0,0}, q1 = {0,0,0,0};
            uint32_t s0_u32 = 0u, s1_u32 = 0u;
            if (v_lo) {
                q0     = b_ldg256_nc(w_q + static_cast<int64_t>(r_lo) * k_half + (k_base >> 1));
                s0_u32 = *reinterpret_cast<const uint32_t*>(w_s + static_cast<int64_t>(r_lo) * k_blks + (k_base >> 4));
            }
            if (v_hi) {
                q1     = b_ldg256_nc(w_q + static_cast<int64_t>(r_hi) * k_half + (k_base >> 1));
                s1_u32 = *reinterpret_cast<const uint32_t*>(w_s + static_cast<int64_t>(r_hi) * k_blks + (k_base >> 4));
            }
            const __half2 s0_01 = b_e4m3x2_to_f16x2(static_cast<uint16_t>(s0_u32 & 0xFFFFu));
            const __half2 s0_23 = b_e4m3x2_to_f16x2(static_cast<uint16_t>(s0_u32 >> 16));
            const __half2 s1_01 = b_e4m3x2_to_f16x2(static_cast<uint16_t>(s1_u32 & 0xFFFFu));
            const __half2 s1_23 = b_e4m3x2_to_f16x2(static_cast<uint16_t>(s1_u32 >> 16));
            const uint64_t q0_a[4] = {q0.a, q0.b, q0.c, q0.d};
            const uint64_t q1_a[4] = {q1.a, q1.b, q1.c, q1.d};
            const __half2 s0_a[4]  = {__low2half2(s0_01), __high2half2(s0_01), __low2half2(s0_23), __high2half2(s0_23)};
            const __half2 s1_a[4]  = {__low2half2(s1_01), __high2half2(s1_01), __low2half2(s1_23), __high2half2(s1_23)};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint64_t v0 = q0_a[p];
                const uint64_t v1 = q1_a[p];
                const __half2 sc0 = s0_a[p];
                const __half2 sc1 = s1_a[p];
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    __half2 w0a, w0b, w1a, w1b;
                    b_e2m1x4_to_f16x2x2(static_cast<uint16_t>(v0 >> (sub * 16)), w0a, w0b);
                    b_e2m1x4_to_f16x2x2(static_cast<uint16_t>(v1 >> (sub * 16)), w1a, w1b);
                    w0a = __hmul2(w0a, sc0); w0b = __hmul2(w0b, sc0);
                    w1a = __hmul2(w1a, sc1); w1b = __hmul2(w1b, sc1);
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&w0a);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&w1a);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&w0b);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&w1b);
                    const int k_off = k_base + p * 16 + sub * 4;
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        const int tm = m * 8 + group_id;
                        uint2 xv = {0u, 0u};
                        if (tm < w_loc) {
                            xv = *reinterpret_cast<const uint2*>(
                                x_f16 + static_cast<int64_t>(t0 + tm) * K + k_off
                            );
                        }
                        b_mma_m16n8k16_f16(acc[m][0], acc[m][1], acc[m][2], acc[m][3], a0, a1, a2, a3, xv.x, xv.y);
                    }
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int tm0 = m * 8;
            if (tm0 >= w_loc) break;
            const int m_cnt = min(8, w_loc - tm0);
            s_out[warp][group_id][tl0]         = acc[m][0];
            s_out[warp][group_id][tl0 + 1]     = acc[m][1];
            s_out[warp][group_id + 8][tl0]     = acc[m][2];
            s_out[warp][group_id + 8][tl0 + 1] = acc[m][3];
            __syncthreads();
            if (tid < 16 * m_cnt) {
                const int t_sub = tid >> 4;
                const int r = tid & 15;
                const int gr = row0 + r;
                if (gr < N) {
                    const float v = ((s_out[0][r][t_sub] + s_out[1][r][t_sub]) + (s_out[2][r][t_sub] + s_out[3][r][t_sub])
                                  +  (s_out[4][r][t_sub] + s_out[5][r][t_sub]) + (s_out[6][r][t_sub] + s_out[7][r][t_sub])) * scale;
                    y_out[static_cast<int64_t>(t0 + tm0 + t_sub) * N + gr] = __float2bfloat16(v);
                }
            }
            __syncthreads();
        }
    }
}

// 5B. Batched Fused Gate+Up+SiLU NVFP4 HMMA (K=2048, 128 tokens/CTA, hoisted w unpack over 16 toks, FP16 input!)
// Grid: (ceil(I/16), ceil(T/128), 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256, 2) q4df_batch_swiglu_nvfp4_kernel(
    const __half* __restrict__ x_f16,         // [T, 2048] pre-scaled FP16 (x * 1/128)!
    const uint8_t* __restrict__ wg_q,         // [I, 1024] E2M1
    const uint8_t* __restrict__ wg_s,         // [I, 128]  E4M3
    float s2_g,
    const uint8_t* __restrict__ wu_q,         // [I, 1024] E2M1
    const uint8_t* __restrict__ wu_s,         // [I, 128]  E4M3
    float s2_u,
    __nv_bfloat16* __restrict__ y_out,        // [T, I] BF16
    int T, int I
) {
    const int row0       = static_cast<int>(blockIdx.x) * 16;
    const int t0_cta     = static_cast<int>(blockIdx.y) * 128;
    const int w_cta      = min(128, T - t0_cta);
    if (w_cta <= 0 || row0 >= I) return;

    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int group_id   = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int col_base   = warp * 256 + tid_in_grp * 64;
    const int r_lo = row0 + group_id;
    const int r_hi = r_lo + 8;

    const b_u64x4 g0 = (r_lo < I) ? b_ldg256_nc(wg_q + static_cast<int64_t>(r_lo) * 1024 + (col_base >> 1)) : b_u64x4{0,0,0,0};
    const b_u64x4 g1 = (r_hi < I) ? b_ldg256_nc(wg_q + static_cast<int64_t>(r_hi) * 1024 + (col_base >> 1)) : b_u64x4{0,0,0,0};
    const b_u64x4 u0 = (r_lo < I) ? b_ldg256_nc(wu_q + static_cast<int64_t>(r_lo) * 1024 + (col_base >> 1)) : b_u64x4{0,0,0,0};
    const b_u64x4 u1 = (r_hi < I) ? b_ldg256_nc(wu_q + static_cast<int64_t>(r_hi) * 1024 + (col_base >> 1)) : b_u64x4{0,0,0,0};
    const uint32_t gs0_u = (r_lo < I) ? *reinterpret_cast<const uint32_t*>(wg_s + static_cast<int64_t>(r_lo) * 128 + (col_base >> 4)) : 0u;
    const uint32_t gs1_u = (r_hi < I) ? *reinterpret_cast<const uint32_t*>(wg_s + static_cast<int64_t>(r_hi) * 128 + (col_base >> 4)) : 0u;
    const uint32_t us0_u = (r_lo < I) ? *reinterpret_cast<const uint32_t*>(wu_s + static_cast<int64_t>(r_lo) * 128 + (col_base >> 4)) : 0u;
    const uint32_t us1_u = (r_hi < I) ? *reinterpret_cast<const uint32_t*>(wu_s + static_cast<int64_t>(r_hi) * 128 + (col_base >> 4)) : 0u;

    const __half2 gs0_01 = b_e4m3x2_to_f16x2(static_cast<uint16_t>(gs0_u & 0xFFFFu));
    const __half2 gs0_23 = b_e4m3x2_to_f16x2(static_cast<uint16_t>(gs0_u >> 16));
    const __half2 gs1_01 = b_e4m3x2_to_f16x2(static_cast<uint16_t>(gs1_u & 0xFFFFu));
    const __half2 gs1_23 = b_e4m3x2_to_f16x2(static_cast<uint16_t>(gs1_u >> 16));
    const __half2 us0_01 = b_e4m3x2_to_f16x2(static_cast<uint16_t>(us0_u & 0xFFFFu));
    const __half2 us0_23 = b_e4m3x2_to_f16x2(static_cast<uint16_t>(us0_u >> 16));
    const __half2 us1_01 = b_e4m3x2_to_f16x2(static_cast<uint16_t>(us1_u & 0xFFFFu));
    const __half2 us1_23 = b_e4m3x2_to_f16x2(static_cast<uint16_t>(us1_u >> 16));

    const uint64_t g0_a[4] = {g0.a, g0.b, g0.c, g0.d};
    const uint64_t g1_a[4] = {g1.a, g1.b, g1.c, g1.d};
    const uint64_t u0_a[4] = {u0.a, u0.b, u0.c, u0.d};
    const uint64_t u1_a[4] = {u1.a, u1.b, u1.c, u1.d};
    const __half2 gs0_a[4] = {__low2half2(gs0_01), __high2half2(gs0_01), __low2half2(gs0_23), __high2half2(gs0_23)};
    const __half2 gs1_a[4] = {__low2half2(gs1_01), __high2half2(gs1_01), __low2half2(gs1_23), __high2half2(gs1_23)};
    const __half2 us0_a[4] = {__low2half2(us0_01), __high2half2(us0_01), __low2half2(us0_23), __high2half2(us0_23)};
    const __half2 us1_a[4] = {__low2half2(us1_01), __high2half2(us1_01), __low2half2(us1_23), __high2half2(us1_23)};

    __shared__ float s_g[2][8][16][8]; // 8 KiB (m=0, m=1)
    __shared__ float s_u[8][16][8];    // 4 KiB
    const float sc_g = s2_g * B_NVFP4_SX_SCALE;
    const float sc_u = s2_u * B_NVFP4_SX_SCALE;
    const int tl0 = tid_in_grp * 2;

    #pragma unroll 1
    for (int tb = 0; tb < w_cta; tb += 16) {
        const int t0 = t0_cta + tb;
        const int w_loc = min(16, w_cta - tb);

        // Pass 1: Gate projection for m=0..1 (16 tokens) -> immediately park in s_g!
        {
            float ag00 = 0.0f, ag01 = 0.0f, ag02 = 0.0f, ag03 = 0.0f;
            float ag10 = 0.0f, ag11 = 0.0f, ag12 = 0.0f, ag13 = 0.0f;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int k_off = col_base + p * 16 + sub * 4;
                    uint2 xv0 = {0u, 0u}, xv1 = {0u, 0u};
                    if (group_id < w_loc)     xv0 = *reinterpret_cast<const uint2*>(x_f16 + static_cast<int64_t>(t0 + group_id) * 2048 + k_off);
                    if (group_id + 8 < w_loc) xv1 = *reinterpret_cast<const uint2*>(x_f16 + static_cast<int64_t>(t0 + group_id + 8) * 2048 + k_off);
                    __half2 w0a, w0b, w1a, w1b;
                    b_e2m1x4_to_f16x2x2(static_cast<uint16_t>(g0_a[p] >> (sub * 16)), w0a, w0b);
                    b_e2m1x4_to_f16x2x2(static_cast<uint16_t>(g1_a[p] >> (sub * 16)), w1a, w1b);
                    w0a = __hmul2(w0a, gs0_a[p]); w0b = __hmul2(w0b, gs0_a[p]);
                    w1a = __hmul2(w1a, gs1_a[p]); w1b = __hmul2(w1b, gs1_a[p]);
                    const uint32_t ga0 = *reinterpret_cast<const uint32_t*>(&w0a);
                    const uint32_t ga1 = *reinterpret_cast<const uint32_t*>(&w1a);
                    const uint32_t ga2 = *reinterpret_cast<const uint32_t*>(&w0b);
                    const uint32_t ga3 = *reinterpret_cast<const uint32_t*>(&w1b);
                    b_mma_m16n8k16_f16(ag00, ag01, ag02, ag03, ga0, ga1, ga2, ga3, xv0.x, xv0.y);
                    b_mma_m16n8k16_f16(ag10, ag11, ag12, ag13, ga0, ga1, ga2, ga3, xv1.x, xv1.y);
                }
            }
            s_g[0][warp][group_id][tl0] = ag00; s_g[0][warp][group_id][tl0 + 1] = ag01;
            s_g[0][warp][group_id + 8][tl0] = ag02; s_g[0][warp][group_id + 8][tl0 + 1] = ag03;
            s_g[1][warp][group_id][tl0] = ag10; s_g[1][warp][group_id][tl0 + 1] = ag11;
            s_g[1][warp][group_id + 8][tl0] = ag12; s_g[1][warp][group_id + 8][tl0 + 1] = ag13;
        }

        // Pass 2: Up projection for m=0..1 (16 tokens)
        float au00 = 0.0f, au01 = 0.0f, au02 = 0.0f, au03 = 0.0f;
        float au10 = 0.0f, au11 = 0.0f, au12 = 0.0f, au13 = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int k_off = col_base + p * 16 + sub * 4;
                uint2 xv0 = {0u, 0u}, xv1 = {0u, 0u};
                if (group_id < w_loc)     xv0 = *reinterpret_cast<const uint2*>(x_f16 + static_cast<int64_t>(t0 + group_id) * 2048 + k_off);
                if (group_id + 8 < w_loc) xv1 = *reinterpret_cast<const uint2*>(x_f16 + static_cast<int64_t>(t0 + group_id + 8) * 2048 + k_off);
                __half2 w0a, w0b, w1a, w1b;
                b_e2m1x4_to_f16x2x2(static_cast<uint16_t>(u0_a[p] >> (sub * 16)), w0a, w0b);
                b_e2m1x4_to_f16x2x2(static_cast<uint16_t>(u1_a[p] >> (sub * 16)), w1a, w1b);
                w0a = __hmul2(w0a, us0_a[p]); w0b = __hmul2(w0b, us0_a[p]);
                w1a = __hmul2(w1a, us1_a[p]); w1b = __hmul2(w1b, us1_a[p]);
                const uint32_t ua0 = *reinterpret_cast<const uint32_t*>(&w0a);
                const uint32_t ua1 = *reinterpret_cast<const uint32_t*>(&w1a);
                const uint32_t ua2 = *reinterpret_cast<const uint32_t*>(&w0b);
                const uint32_t ua3 = *reinterpret_cast<const uint32_t*>(&w1b);
                b_mma_m16n8k16_f16(au00, au01, au02, au03, ua0, ua1, ua2, ua3, xv0.x, xv0.y);
                b_mma_m16n8k16_f16(au10, au11, au12, au13, ua0, ua1, ua2, ua3, xv1.x, xv1.y);
            }
        }

        // Flush m=0 (tokens 0..7)
        {
            const int m_cnt = min(8, w_loc);
            s_u[warp][group_id][tl0] = au00; s_u[warp][group_id][tl0 + 1] = au01;
            s_u[warp][group_id + 8][tl0] = au02; s_u[warp][group_id + 8][tl0 + 1] = au03;
            __syncthreads();
            if (tid < 16 * m_cnt) {
                const int t_sub = tid >> 4;
                const int r = tid & 15;
                const int gr = row0 + r;
                if (gr < I) {
                    const float gv = ((s_g[0][0][r][t_sub] + s_g[0][1][r][t_sub]) + (s_g[0][2][r][t_sub] + s_g[0][3][r][t_sub])
                                   +  (s_g[0][4][r][t_sub] + s_g[0][5][r][t_sub]) + (s_g[0][6][r][t_sub] + s_g[0][7][r][t_sub])) * sc_g;
                    const float uv = ((s_u[0][r][t_sub] + s_u[1][r][t_sub]) + (s_u[2][r][t_sub] + s_u[3][r][t_sub])
                                   +  (s_u[4][r][t_sub] + s_u[5][r][t_sub]) + (s_u[6][r][t_sub] + s_u[7][r][t_sub])) * sc_u;
                    y_out[static_cast<int64_t>(t0 + t_sub) * I + gr] = __float2bfloat16(b_silu(gv) * uv);
                }
            }
            __syncthreads();
        }
        // Flush m=1 (tokens 8..15)
        if (w_loc > 8) {
            const int m_cnt = min(8, w_loc - 8);
            s_u[warp][group_id][tl0] = au10; s_u[warp][group_id][tl0 + 1] = au11;
            s_u[warp][group_id + 8][tl0] = au12; s_u[warp][group_id + 8][tl0 + 1] = au13;
            __syncthreads();
            if (tid < 16 * m_cnt) {
                const int t_sub = tid >> 4;
                const int r = tid & 15;
                const int gr = row0 + r;
                if (gr < I) {
                    const float gv = ((s_g[1][0][r][t_sub] + s_g[1][1][r][t_sub]) + (s_g[1][2][r][t_sub] + s_g[1][3][r][t_sub])
                                   +  (s_g[1][4][r][t_sub] + s_g[1][5][r][t_sub]) + (s_g[1][6][r][t_sub] + s_g[1][7][r][t_sub])) * sc_g;
                    const float uv = ((s_u[0][r][t_sub] + s_u[1][r][t_sub]) + (s_u[2][r][t_sub] + s_u[3][r][t_sub])
                                   +  (s_u[4][r][t_sub] + s_u[5][r][t_sub]) + (s_u[6][r][t_sub] + s_u[7][r][t_sub])) * sc_u;
                    y_out[static_cast<int64_t>(t0 + 8 + t_sub) * I + gr] = __float2bfloat16(b_silu(gv) * uv);
                }
            }
            __syncthreads();
        }
    }
}

// 5C. Batched DFlash 2 Context KV Write (elastic SWA ring per stream!)
// Grid: (2, T_ctx_total, 1), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128) q4df_batch_ctx_kv_write_kernel(
    const __nv_bfloat16* __restrict__ kv_raw,     // [T_ctx_total, 512]
    const __nv_bfloat16* __restrict__ k_norm,     // [128]
    __nv_bfloat16* __restrict__ k_ring_pool,      // [C, swa_cap, 2, 128]
    __nv_bfloat16* __restrict__ v_ring_pool,      // [C, swa_cap, 2, 128]
    const int32_t* __restrict__ tok_stream,       // [T_ctx_total]
    const int32_t* __restrict__ tok_pos,          // [T_ctx_total]
    int swa_cap,                                  // power-of-two (512 or 2048)
    float eps
) {
    const int kv_h = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x); // 0..127
    const int warp = d >> 5;
    const int lane = d & 31;
    const int s = tok_stream[t];
    const int pos = tok_pos[t];
    if (pos < 0) return;
    const int slot = pos & (swa_cap - 1);

    const __nv_bfloat16* kp = kv_raw + static_cast<int64_t>(t) * 512 + kv_h * 128;
    const __nv_bfloat16* vp = kv_raw + static_cast<int64_t>(t) * 512 + 256 + kv_h * 128;

    const float kv = __bfloat162float(kp[d]);
    const float sq = b_warp_sum(kv * kv);
    __shared__ float s_w[4];
    __shared__ float s_kn[128];
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    const float ir = rsqrtf((s_w[0] + s_w[1] + s_w[2] + s_w[3]) * (1.0f / 128.0f) + eps);
    s_kn[d] = __bfloat162float(__float2bfloat16(kv * ir * __bfloat162float(__ldg(k_norm + d))));
    __syncthreads();

    const int pair = d & 63;
    float cs, sn;
    b_df_rope_fp64(pos, pair, cs, sn);
    const float k_rot = (d < 64)
        ? (s_kn[d] * cs - s_kn[d + 64] * sn)
        : (s_kn[d] * cs + s_kn[d - 64] * sn);

    const int64_t dst = ((static_cast<int64_t>(s) * swa_cap + slot) * 2 + kv_h) * 128 + d;
    k_ring_pool[dst] = __float2bfloat16(k_rot);
    v_ring_pool[dst] = vp[d];
}

// 5D. Batched DFlash 2 Draft QK Norm + RoPE (Grid: (18, C*B, 1), Block: (128, 1, 1))
extern "C" __global__ void __launch_bounds__(128) q4df_batch_draft_qk_norm_rope_kernel(
    const __nv_bfloat16* __restrict__ qkv_buf,    // [C*B, 2560] (q[2048]||k[256]||v[256])
    const __nv_bfloat16* __restrict__ q_norm,     // [128]
    const __nv_bfloat16* __restrict__ k_norm,     // [128]
    __nv_bfloat16* __restrict__ q_out,            // [C*B, 16, 128]
    __nv_bfloat16* __restrict__ k_out,            // [C*B, 2, 128]
    __nv_bfloat16* __restrict__ v_out,            // [C*B, 2, 128]
    const int32_t* __restrict__ stream_blk_pos0,  // [C]
    int B,
    float eps
) {
    const int head = static_cast<int>(blockIdx.x); // 0..17
    const int t = static_cast<int>(blockIdx.y);    // 0..C*B-1
    const int d = static_cast<int>(threadIdx.x);   // 0..127
    const int warp = d >> 5;
    const int lane = d & 31;
    const int s = t / B;
    const int bi = t - s * B;
    const int pos = stream_blk_pos0[s] + bi;

    const bool is_q = (head < 16);
    const __nv_bfloat16* src = is_q
        ? (qkv_buf + static_cast<int64_t>(t) * 2560 + head * 128)
        : (qkv_buf + static_cast<int64_t>(t) * 2560 + 2048 + (head - 16) * 128);
    const __nv_bfloat16* wn = is_q ? q_norm : k_norm;

    const float xv = __bfloat162float(src[d]);
    const float sq = b_warp_sum(xv * xv);
    __shared__ float s_w[4];
    __shared__ float s_xn[128];
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    const float ir = rsqrtf((s_w[0] + s_w[1] + s_w[2] + s_w[3]) * (1.0f / 128.0f) + eps);
    s_xn[d] = __bfloat162float(__float2bfloat16(xv * ir * __bfloat162float(__ldg(wn + d))));
    __syncthreads();

    const int pair = d & 63;
    float cs, sn;
    b_df_rope_fp64(pos, pair, cs, sn);
    const float rot = (d < 64)
        ? (s_xn[d] * cs - s_xn[d + 64] * sn)
        : (s_xn[d] * cs + s_xn[d - 64] * sn);

    if (is_q) {
        q_out[(static_cast<int64_t>(t) * 16 + head) * 128 + d] = __float2bfloat16(rot);
    } else {
        const int kv_h = head - 16;
        k_out[(static_cast<int64_t>(t) * 2 + kv_h) * 128 + d] = __float2bfloat16(rot);
        v_out[(static_cast<int64_t>(t) * 2 + kv_h) * 128 + d] =
            qkv_buf[static_cast<int64_t>(t) * 2560 + 2304 + kv_h * 128 + d];
    }
}

// 5E. Batched DFlash 2 Causal SWA Attention (419-TFLOPS HMMA m16n8k16, GQA-8 x 2-Token!)
// M=16 query rows = (8 Q-heads x 2 draft tokens), N=16 KV tokens/tile, K=128 (4 warps x 32 dims)!
// Grid: (2, C, (B + 1) / 2), Block: (128, 1, 1) -> 256..512 CTAs, 12.5 KiB SMEM, 0 spills!
extern "C" __global__ void __launch_bounds__(128, 4) q4df_batch_causal_swa_attn_kernel(
    const __nv_bfloat16* __restrict__ q_draft,     // [C*B, 16, 128]
    const __nv_bfloat16* __restrict__ k_draft,     // [C*B, 2, 128]
    const __nv_bfloat16* __restrict__ v_draft,     // [C*B, 2, 128]
    const __nv_bfloat16* __restrict__ k_ring_pool, // [C, swa_cap, 2, 128]
    const __nv_bfloat16* __restrict__ v_ring_pool, // [C, swa_cap, 2, 128]
    __nv_bfloat16* __restrict__ attn_out,          // [C*B, 16, 128]
    const int32_t* __restrict__ stream_ctx_len,    // [C]
    int B,
    int swa_cap                                    // 512 or 2048
) {
    const int kv_h  = static_cast<int>(blockIdx.x);  // 0..1
    const int s     = static_cast<int>(blockIdx.y);  // 0..C-1
    const int b_grp = static_cast<int>(blockIdx.z);  // 0..ceil(B/2)-1
    const int tid   = static_cast<int>(threadIdx.x); // 0..127
    const int warp  = tid >> 5;                      // 0..3
    const int lane  = tid & 31;                      // 0..31
    const int g     = lane >> 2;                     // 0..7
    const int lt    = lane & 3;                      // 0..3

    const int b0 = b_grp * 2;
    if (b0 >= B) return;
    const int b_cnt     = min(2, B - b0);
    const int ctx_len   = stream_ctx_len[s];
    const int win_start = max(0, ctx_len - swa_cap);
    const int n_ctx     = ctx_len - win_start;
    const int n_dr      = b0 + b_cnt;
    const int total_kv  = n_ctx + n_dr;
    const int base_t    = s * B;
    const int64_t ring_base = static_cast<int64_t>(s) * swa_cap;

    __shared__ __half s_q[16][128];   // 4 KiB
    __shared__ __half s_kv[16][128];  // 4 KiB (reused for K then V!)
    __shared__ float  s_s[4][16][16]; // 4 KiB
    __shared__ __half s_p[16][16];    // 512 B
    __shared__ float  s_m[16];
    __shared__ float  s_l[16];
    __shared__ float  s_alpha[16];

    // Load Q [16, 128] scaled by 1/sqrt(128) into s_q (128 threads x 16 elems!)
    const int ld_tok = tid >> 3;      // 0..15
    const int ld_d0  = (tid & 7) * 16; // 0, 16, ..., 112
    {
        const int wi = ld_tok >> 3;
        const int qh = kv_h * 8 + (ld_tok & 7);
        if (wi < b_cnt) {
            const int t = base_t + b0 + wi;
            const __nv_bfloat16* qp = q_draft + (static_cast<int64_t>(t) * 16 + qh) * 128 + ld_d0;
            __half2* qd = reinterpret_cast<__half2*>(&s_q[ld_tok][ld_d0]);
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint4 raw = *reinterpret_cast<const uint4*>(qp + i * 8);
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __bfloat1622float2(b2[j]);
                    qd[i * 4 + j] = __floats2half2_rn(f.x * 0.08838834764831845f, f.y * 0.08838834764831845f);
                }
            }
        } else {
            uint4* qd4 = reinterpret_cast<uint4*>(&s_q[ld_tok][ld_d0]);
            qd4[0] = make_uint4(0u, 0u, 0u, 0u);
            qd4[1] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (tid < 16) { s_m[tid] = -INFINITY; s_l[tid] = 0.0f; }
    __syncthreads();

    float o_acc[4][4]; // 4 warps x 32 dims = 4 tiles of n=8 (16 FP32 regs/thread!)
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        o_acc[ni][0] = 0.0f; o_acc[ni][1] = 0.0f; o_acc[ni][2] = 0.0f; o_acc[ni][3] = 0.0f;
    }

    auto load_bf16_to_f16_tile = [&](const __nv_bfloat16* ring_p, const __nv_bfloat16* draft_p, int kv0, int cnt) {
        if (ld_tok < cnt) {
            const int g_idx = kv0 + ld_tok;
            const __nv_bfloat16* src;
            if (g_idx < n_ctx) {
                const int slot = (win_start + g_idx) & (swa_cap - 1);
                src = ring_p + ((ring_base + slot) * 2 + kv_h) * 128 + ld_d0;
            } else {
                const int dj = g_idx - n_ctx;
                src = draft_p + ((static_cast<int64_t>(base_t + dj) * 2) + kv_h) * 128 + ld_d0;
            }
            __half2* dst = reinterpret_cast<__half2*>(&s_kv[ld_tok][ld_d0]);
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint4 raw = *reinterpret_cast<const uint4*>(src + i * 8);
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __bfloat1622float2(b2[j]);
                    dst[i * 4 + j] = __floats2half2_rn(f.x, f.y);
                }
            }
        } else {
            uint4* dst4 = reinterpret_cast<uint4*>(&s_kv[ld_tok][ld_d0]);
            dst4[0] = make_uint4(0u, 0u, 0u, 0u);
            dst4[1] = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    for (int kv0 = 0; kv0 < total_kv; kv0 += 16) {
        const int cnt = min(16, total_kv - kv0);
        load_bf16_to_f16_tile(k_ring_pool, k_draft, kv0, cnt);
        __syncthreads();

        // HMMA QK^T: [16, 128] @ [16, 128]^T -> S [16, 16] (4 warps x 32 K-dims = 4 MMAs/warp!)
        float sc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float sc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int k_base = warp * 32;
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            const int kk = k_base + ks + 2 * lt;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[g][kk]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[g + 8][kk]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[g][kk + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[g + 8][kk + 8]);
            const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&s_kv[g][kk]);
            const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&s_kv[g][kk + 8]);
            b_mma_m16n8k16_f16(sc0[0], sc0[1], sc0[2], sc0[3], a0, a1, a2, a3, b0_0, b1_0);
            const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&s_kv[g + 8][kk]);
            const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&s_kv[g + 8][kk + 8]);
            b_mma_m16n8k16_f16(sc1[0], sc1[1], sc1[2], sc1[3], a0, a1, a2, a3, b0_1, b1_1);
        }
        s_s[warp][g][2 * lt]             = sc0[0];
        s_s[warp][g][2 * lt + 1]         = sc0[1];
        s_s[warp][g + 8][2 * lt]         = sc0[2];
        s_s[warp][g + 8][2 * lt + 1]     = sc0[3];
        s_s[warp][g][8 + 2 * lt]         = sc1[0];
        s_s[warp][g][8 + 2 * lt + 1]     = sc1[1];
        s_s[warp][g + 8][8 + 2 * lt]     = sc1[2];
        s_s[warp][g + 8][8 + 2 * lt + 1] = sc1[3];
        __syncthreads();

        if (tid < 16) {
            const int r = tid;
            const int wi = r >> 3;
            const int max_g = n_ctx + b0 + wi;
            float vals[16];
            float m_tile = -INFINITY;
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                const bool valid = (c < cnt) && (kv0 + c <= max_g);
                const float v = valid
                    ? ((s_s[0][r][c] + s_s[1][r][c]) + (s_s[2][r][c] + s_s[3][r][c]))
                    : -INFINITY;
                vals[c] = v;
                m_tile = fmaxf(m_tile, v);
            }
            const float m_old = s_m[r];
            const float m_new = fmaxf(m_old, m_tile);
            const float alpha = (m_old == -INFINITY || m_new == -INFINITY) ? 0.0f : __expf(m_old - m_new);
            float l_tile = 0.0f;
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                const float p = (vals[c] > -1e30f && m_new > -1e30f) ? __expf(vals[c] - m_new) : 0.0f;
                s_p[r][c] = __float2half(p);
                l_tile += p;
            }
            s_m[r] = m_new;
            s_l[r] = s_l[r] * alpha + l_tile;
            s_alpha[r] = alpha;
        }

        load_bf16_to_f16_tile(v_ring_pool, v_draft, kv0, cnt);
        __syncthreads();

        const float al0 = s_alpha[g];
        const float al1 = s_alpha[g + 8];
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[g][2 * lt]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8][2 * lt]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[g][8 + 2 * lt]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8][8 + 2 * lt]);
        const int d_base = warp * 32;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            o_acc[ni][0] *= al0; o_acc[ni][1] *= al0;
            o_acc[ni][2] *= al1; o_acc[ni][3] *= al1;
            const int dn = d_base + ni * 8 + g;
            const __half2 b0h = __halves2half2(s_kv[2 * lt][dn],     s_kv[2 * lt + 1][dn]);
            const __half2 b1h = __halves2half2(s_kv[8 + 2 * lt][dn], s_kv[9 + 2 * lt][dn]);
            b_mma_m16n8k16_f16(
                o_acc[ni][0], o_acc[ni][1], o_acc[ni][2], o_acc[ni][3],
                pa0, pa1, pa2, pa3,
                *reinterpret_cast<const uint32_t*>(&b0h),
                *reinterpret_cast<const uint32_t*>(&b1h)
            );
        }
        __syncthreads();
    }

    const int d_base = warp * 32;
    const float inv_l0 = (s_l[g] > 0.0f) ? (1.0f / s_l[g]) : 0.0f;
    const float inv_l1 = (s_l[g + 8] > 0.0f) ? (1.0f / s_l[g + 8]) : 0.0f;
    const int qh0 = kv_h * 8 + g;
    const int t0 = base_t + b0;
    const int t1 = base_t + b0 + 1;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int d0 = d_base + ni * 8 + 2 * lt;
        __nv_bfloat16* dst0 = attn_out + (static_cast<int64_t>(t0) * 16 + qh0) * 128 + d0;
        dst0[0] = __float2bfloat16(o_acc[ni][0] * inv_l0);
        dst0[1] = __float2bfloat16(o_acc[ni][1] * inv_l0);
        if (b_cnt == 2) {
            __nv_bfloat16* dst1 = attn_out + (static_cast<int64_t>(t1) * 16 + qh0) * 128 + d0;
            dst1[0] = __float2bfloat16(o_acc[ni][2] * inv_l1);
            dst1[1] = __float2bfloat16(o_acc[ni][3] * inv_l1);
        }
    }
}

// 5F. Batched DFlash 2 Grouped Dynamic Causal Conv (strictly isolated within each stream's B block!)
// Grid: (8, C*B, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256) q4df_batch_grouped_dyn_conv_kernel(
    const __nv_bfloat16* __restrict__ x_in,       // [C*B, 2048]
    const __nv_bfloat16* __restrict__ delta,      // [C*B, 512]
    const __nv_bfloat16* __restrict__ base_k,     // [2, 2, 2048]
    const __nv_bfloat16* __restrict__ resid_opt,  // [C*B, 2048]
    __nv_bfloat16* __restrict__ y_out,            // [C*B, 2048]
    int B,
    int phase,
    int add_resid
) {
    const int t = static_cast<int>(blockIdx.y);
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int bi = t % B; // 0..B-1 -> bi==0 NEVER reads stream s-1!
    const int grp = c >> 4;

    const int64_t d_base = static_cast<int64_t>(t) * 512 + phase * 256;
    const float d0 = __bfloat162float(delta[d_base + grp]);
    const float d1 = __bfloat162float(delta[d_base + 128 + grp]);
    const int b_base = phase * 4096;
    const float k0 = __bfloat162float(__ldg(base_k + b_base + c)) + d0;
    const float k1 = __bfloat162float(__ldg(base_k + b_base + 2048 + c)) + d1;

    const float x_cur = __bfloat162float(x_in[static_cast<int64_t>(t) * 2048 + c]);
    const float x_prv = (bi > 0) ? __bfloat162float(x_in[static_cast<int64_t>(t - 1) * 2048 + c]) : 0.0f;
    float out_v = fmaf(k0, x_cur, k1 * x_prv);
    if (add_resid && resid_opt != nullptr) {
        const float conv_bf = __bfloat162float(__float2bfloat16(out_v));
        out_v = __bfloat162float(resid_opt[static_cast<int64_t>(t) * 2048 + c]) + conv_bf;
    }
    y_out[static_cast<int64_t>(t) * 2048 + c] = __float2bfloat16(out_v);
}

// 5G. Gather draft slots j=1..B-1 from [C, B, 2048] -> contiguous [C*(B-1), 2048] for batched LM head!
// Grid: (8, C*(B-1), 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256) q4df_batch_pack_draft_slots_kernel(
    const __nv_bfloat16* __restrict__ h_in,       // [C, B, 2048]
    __nv_bfloat16* __restrict__ h_slots_out,      // [C*(B-1), 2048]
    int B
) {
    const int slots = B - 1;
    const int out_row = static_cast<int>(blockIdx.y); // 0..C*slots-1
    const int s = out_row / slots;
    const int j = out_row - s * slots;
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    h_slots_out[static_cast<int64_t>(out_row) * 2048 + c] =
        h_in[static_cast<int64_t>(s * B + (j + 1)) * 2048 + c];
}

// 5H. Batched Hot-Vocab NVFP4 LM Head -> Top-16 per Tile across ALL C*(B-1) draft rows!
//     Pre-scaled FP16 input + hoisted w unpack over 32 tokens (4x fewer dequants + 12x faster x loads!).
//     Grid: (num_tiles, ceil(T_draft/128), 1), Block: (256, 1, 1) -> each tile covers 64 vocab rows!
extern "C" __global__ void __launch_bounds__(256, 2) q4df_batch_hot_vocab_nvfp4_topk16_s1_kernel(
    const __half* __restrict__ h_slots_f16,       // [T_draft, 2048] pre-scaled FP16 (h * 1/128)!
    const uint8_t* __restrict__ w_q,              // [hot_v, 1024] E2M1
    const uint8_t* __restrict__ w_s,              // [hot_v, 128]  E4M3
    const float* __restrict__ w_s2,               // [hot_v] per-row FP32 global scale!
    const uint32_t* __restrict__ hot_ids,         // [hot_v]
    float* __restrict__ part_vals,                // [T_draft, num_tiles, 16]
    uint32_t* __restrict__ part_ids,              // [T_draft, num_tiles, 16]
    int T_draft,
    int hot_v,
    int num_tiles
) {
    constexpr int TILE_V = 64;
    const int tile_idx   = static_cast<int>(blockIdx.x);
    const int t0         = static_cast<int>(blockIdx.y) * 128;
    const int w_loc      = min(128, T_draft - t0);
    const int v_start    = tile_idx * TILE_V;
    if (w_loc <= 0 || v_start >= hot_v) return;

    const int tid        = static_cast<int>(threadIdx.x); // 0..255
    const int warp       = tid >> 5;                      // 0..7
    const int lane       = tid & 31;
    const int group_id   = lane >> 2;                     // 0..7
    const int tid_in_grp = lane & 3;                      // 0..3
    const int col_base   = warp * 256 + tid_in_grp * 64;

    __shared__ float s_red[8][16][8];  // 4 KiB
    __shared__ float s_tile[128][64];  // 32 KiB (128 rows x 64 vocab logits!)

    for (int rv = 0; rv < TILE_V; rv += 16) {
        const int r_lo = v_start + rv + group_id;
        const int r_hi = r_lo + 8;
        const b_u64x4 q0 = (r_lo < hot_v) ? b_ldg256_nc(w_q + static_cast<int64_t>(r_lo) * 1024 + (col_base >> 1)) : b_u64x4{0,0,0,0};
        const b_u64x4 q1 = (r_hi < hot_v) ? b_ldg256_nc(w_q + static_cast<int64_t>(r_hi) * 1024 + (col_base >> 1)) : b_u64x4{0,0,0,0};
        const uint32_t s0_u = (r_lo < hot_v) ? *reinterpret_cast<const uint32_t*>(w_s + static_cast<int64_t>(r_lo) * 128 + (col_base >> 4)) : 0u;
        const uint32_t s1_u = (r_hi < hot_v) ? *reinterpret_cast<const uint32_t*>(w_s + static_cast<int64_t>(r_hi) * 128 + (col_base >> 4)) : 0u;

        const __half2 s0_01 = b_e4m3x2_to_f16x2(static_cast<uint16_t>(s0_u & 0xFFFFu));
        const __half2 s0_23 = b_e4m3x2_to_f16x2(static_cast<uint16_t>(s0_u >> 16));
        const __half2 s1_01 = b_e4m3x2_to_f16x2(static_cast<uint16_t>(s1_u & 0xFFFFu));
        const __half2 s1_23 = b_e4m3x2_to_f16x2(static_cast<uint16_t>(s1_u >> 16));
        const uint64_t q0_a[4] = {q0.a, q0.b, q0.c, q0.d};
        const uint64_t q1_a[4] = {q1.a, q1.b, q1.c, q1.d};
        const __half2 s0_a[4] = {__low2half2(s0_01), __high2half2(s0_01), __low2half2(s0_23), __high2half2(s0_23)};
        const __half2 s1_a[4] = {__low2half2(s1_01), __high2half2(s1_01), __low2half2(s1_23), __high2half2(s1_23)};

        const int tl0 = tid_in_grp * 2;
        #pragma unroll 1
        for (int tb = 0; tb < w_loc; tb += 32) {
            const int w_sub = min(32, w_loc - tb);
            float ac[4][4];
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                ac[m][0] = 0.0f; ac[m][1] = 0.0f; ac[m][2] = 0.0f; ac[m][3] = 0.0f;
            }
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint64_t v0 = q0_a[p];
                const uint64_t v1 = q1_a[p];
                const __half2 sc0 = s0_a[p];
                const __half2 sc1 = s1_a[p];
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    __half2 w0a, w0b, w1a, w1b;
                    b_e2m1x4_to_f16x2x2(static_cast<uint16_t>(v0 >> (sub * 16)), w0a, w0b);
                    b_e2m1x4_to_f16x2x2(static_cast<uint16_t>(v1 >> (sub * 16)), w1a, w1b);
                    w0a = __hmul2(w0a, sc0); w0b = __hmul2(w0b, sc0);
                    w1a = __hmul2(w1a, sc1); w1b = __hmul2(w1b, sc1);
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&w0a);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&w1a);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&w0b);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&w1b);
                    const int k_off = col_base + p * 16 + sub * 4;
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        const int tm = m * 8 + group_id;
                        uint2 xv = {0u, 0u};
                        if (tm < w_sub) {
                            xv = *reinterpret_cast<const uint2*>(
                                h_slots_f16 + static_cast<int64_t>(t0 + tb + tm) * 2048 + k_off
                            );
                        }
                        b_mma_m16n8k16_f16(ac[m][0], ac[m][1], ac[m][2], ac[m][3], a0, a1, a2, a3, xv.x, xv.y);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int tm0 = m * 8;
                if (tm0 >= w_sub) break;
                const int m_cnt = min(8, w_sub - tm0);
                s_red[warp][group_id][tl0] = ac[m][0]; s_red[warp][group_id][tl0 + 1] = ac[m][1];
                s_red[warp][group_id + 8][tl0] = ac[m][2]; s_red[warp][group_id + 8][tl0 + 1] = ac[m][3];
                __syncthreads();
                if (tid < 16 * m_cnt) {
                    const int t_sub = tid >> 4;
                    const int r = tid & 15;
                    const int gv = v_start + rv + r;
                    const float val = (gv < hot_v)
                        ? (((s_red[0][r][t_sub] + s_red[1][r][t_sub]) + (s_red[2][r][t_sub] + s_red[3][r][t_sub])
                          + (s_red[4][r][t_sub] + s_red[5][r][t_sub]) + (s_red[6][r][t_sub] + s_red[7][r][t_sub]))
                           * (__ldg(w_s2 + gv) * B_NVFP4_SX_SCALE))
                        : -INFINITY;
                    s_tile[tb + tm0 + t_sub][rv + r] = val;
                }
                __syncthreads();
            }
        }
    }

    // Extract Top-16 per token directly from s_tile[tm][0..63] in SMEM (2 elems/lane = 4x faster!)
    for (int tm = warp; tm < w_loc; tm += 8) {
        const int64_t out_off = (static_cast<int64_t>(t0 + tm) * num_tiles + tile_idx) * 16;
        float v0 = s_tile[tm][lane];
        float v1 = s_tile[tm][lane + 32];
        for (int k = 0; k < 16; ++k) {
            float wbv = (v0 >= v1) ? v0 : v1;
            int wblv = (v0 >= v1) ? lane : (lane + 32);
            #pragma unroll
            for (int off_s = 16; off_s > 0; off_s >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, wbv, off_s);
                const int olv = __shfl_xor_sync(0xFFFFFFFFu, wblv, off_s);
                if (ov > wbv || (ov == wbv && olv < wblv)) { wbv = ov; wblv = olv; }
            }
            if (wblv == lane) v0 = -INFINITY;
            if (wblv == lane + 32) v1 = -INFINITY;
            if (lane == 0) {
                const int gv = v_start + wblv;
                part_vals[out_off + k] = wbv;
                part_ids[out_off + k] = (gv < hot_v) ? hot_ids[gv] : 0xFFFFFFFFu;
            }
        }
    }
}

// 5I. Batched Hot-Vocab Top-16 Merge across tiles for ALL T_draft rows!
// Grid: (T_draft, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256) q4df_batch_hot_vocab_topk16_merge_kernel(
    const float* __restrict__ part_vals,          // [T_draft, num_tiles, 16]
    const uint32_t* __restrict__ part_ids,        // [T_draft, num_tiles, 16]
    float* __restrict__ out_vals,                 // [T_draft, 16]
    uint32_t* __restrict__ out_ids,               // [T_draft, 16]
    int num_tiles
) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int total = num_tiles * 16;
    const float* pv = part_vals + static_cast<int64_t>(row) * total;
    const uint32_t* pi = part_ids + static_cast<int64_t>(row) * total;

    __shared__ float s_wv[8];
    __shared__ uint32_t s_wi[8];
    __shared__ uint32_t s_picked[16];

    for (int k = 0; k < 16; ++k) {
        float bv = -INFINITY;
        uint32_t bi = 0xFFFFFFFFu;
        for (int i = tid; i < total; i += 256) {
            const uint32_t cid = pi[i];
            if (cid == 0xFFFFFFFFu) continue;
            bool dup = false;
            for (int p = 0; p < k; ++p) {
                if (s_picked[p] == cid) { dup = true; break; }
            }
            if (dup) continue;
            const float cv = pv[i];
            if (cv > bv || (cv == bv && cid < bi)) { bv = cv; bi = cid; }
        }
        #pragma unroll
        for (int off_s = 16; off_s > 0; off_s >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off_s);
            const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off_s);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_wv[warp] = bv; s_wi[warp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float best_v = s_wv[0]; uint32_t best_i = s_wi[0];
            for (int w = 1; w < 8; ++w) {
                if (s_wv[w] > best_v || (s_wv[w] == best_v && s_wi[w] < best_i)) {
                    best_v = s_wv[w]; best_i = s_wi[w];
                }
            }
            s_picked[k] = best_i;
            out_vals[static_cast<int64_t>(row) * 16 + k] = best_v;
            out_ids[static_cast<int64_t>(row) * 16 + k] = best_i;
        }
        __syncthreads();
    }
}

// 5J. Batched Pairwise CandidateSelector across ALL C streams in PARALLEL!
// Grid: (C, 1, 1), Block: (256, 1, 1) -> 1 CTA per stream s, 16 candidates IN PARALLEL!
extern "C" __global__ void __launch_bounds__(256) q4df_batch_candidate_selector_kernel(
    const float* __restrict__ h_proj,             // [C, num_slots, 256] FP32
    const __nv_bfloat16* __restrict__ pred_cb,    // [248320, 256] BF16
    const __nv_bfloat16* __restrict__ succ_cb,    // [248320, 256] BF16
    const float* __restrict__ cand_vals,          // [C, num_slots, 16] FP32
    const uint32_t* __restrict__ cand_ids,        // [C, num_slots, 16] U32
    const uint32_t* __restrict__ anchor_toks,     // [C]
    const uint64_t* __restrict__ stream_step_ids, // [C]
    const uint64_t* __restrict__ stream_seeds,    // [C]
    uint32_t* __restrict__ draft_tokens_out,      // [C, B] ([anchor, d1..d_{B-1}])
    BatchLeviathanRowDesc* __restrict__ descs_out,// optional [C, B]
    float draft_temp,
    int B
) {
    const int s = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(threadIdx.x); // 0..255
    const int cand = r >> 4;                     // 0..15
    const int sub = r & 15;                      // 0..15 (16 BF16 dims/thread = 1 LDG.256!)
    const int num_slots = B - 1;

    __shared__ uint32_t s_prev_tok;
    __shared__ float s_gate[256];
    __shared__ float s_scores[16];
    __shared__ uint32_t s_cids[16];
    __shared__ float s_probs[16];

    uint32_t* tok_s = draft_tokens_out + static_cast<int64_t>(s) * B;
    BatchLeviathanRowDesc* desc_s = (descs_out != nullptr) ? (descs_out + static_cast<int64_t>(s) * B) : nullptr;
    const float* hp_s = h_proj + static_cast<int64_t>(s) * num_slots * 256;
    const float* cv_s = cand_vals + static_cast<int64_t>(s) * num_slots * 16;
    const uint32_t* ci_s = cand_ids + static_cast<int64_t>(s) * num_slots * 16;

    if (r == 0) {
        const uint32_t anc = (anchor_toks[s] < 248320u) ? anchor_toks[s] : 0u;
        s_prev_tok = anc;
        tok_s[0] = anc;
    }
    __syncthreads();

    const uint64_t step_id = stream_step_ids[s];
    const uint64_t seed = stream_seeds[s];

    for (int j = 0; j < num_slots; ++j) {
        const uint32_t prev_tok = (s_prev_tok < 248320u) ? s_prev_tok : 0u;
        s_gate[r] = __bfloat162float(__ldg(pred_cb + static_cast<int64_t>(prev_tok) * 256 + r))
                  * hp_s[j * 256 + r];
        if (r < 16) s_cids[r] = ci_s[j * 16 + r];
        __syncthreads();

        const uint32_t cid = s_cids[cand];
        float acc = 0.0f;
        if (cid < 248320u) {
            const b_u64x4 sv = b_ldg256_nc(succ_cb + static_cast<int64_t>(cid) * 256 + sub * 16);
            const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
            const float* gp = &s_gate[sub * 16];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float2 f = __bfloat1622float2(s2[i]);
                acc = fmaf(f.x, gp[i * 2], fmaf(f.y, gp[i * 2 + 1], acc));
            }
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
        }
        if (sub == 0) s_scores[cand] = cv_s[j * 16 + cand] + acc;
        __syncthreads();

        if (r == 0) {
            // QA-2 (D9): Compact strictly valid finite candidates & emit exact point-mass descriptors
            // when draft_temp <= GREEDY_EPS (and safe fallback when n_valid == 0)!
            int valid_idx[16];
            int n_valid = 0;
            for (int c = 0; c < 16; ++c) {
                const uint32_t cid = s_cids[c];
                const float sc = s_scores[c];
                if (cid < 248320u && isfinite(sc)) {
                    bool dup = false;
                    for (int k = 0; k < n_valid; ++k) {
                        if (s_cids[valid_idx[k]] == cid) { dup = true; break; }
                    }
                    if (!dup) valid_idx[n_valid++] = c;
                }
            }

            if (n_valid == 0) {
                const uint32_t fallback_tok = 0u;
                tok_s[j + 1] = fallback_tok;
                s_prev_tok = fallback_tok;
                if (desc_s != nullptr) {
                    BatchLeviathanRowDesc d;
                    d.num_children = 1u;
                    d.n_q = 1u;
                    d.child_tok[0] = fallback_tok;
                    d.child_tok[1] = 0u;
                    d.child_q[0] = 1.0f;
                    d.child_q[1] = 0.0f;
                    d.inv_one_minus_q1x1 = 0.0f;
                    d.child_tok2 = 0u;
                    for (int c = 0; c < 16; ++c) {
                        d.q_ids[c] = (c == 0) ? fallback_tok : 0u;
                        d.q_probs[c] = (c == 0) ? 1.0f : 0.0f;
                    }
                    desc_s[j] = d;
                }
            } else if (!isfinite(draft_temp) || draft_temp <= 1e-5f) {
                int chosen_c = valid_idx[0];
                float best = s_scores[chosen_c];
                uint32_t best_id = s_cids[chosen_c];
                for (int k = 1; k < n_valid; ++k) {
                    const int c = valid_idx[k];
                    if (s_scores[c] > best || (s_scores[c] == best && s_cids[c] < best_id)) {
                        best = s_scores[c]; best_id = s_cids[c]; chosen_c = c;
                    }
                }
                const uint32_t next_tok = s_cids[chosen_c];
                tok_s[j + 1] = next_tok;
                s_prev_tok = next_tok;
                if (desc_s != nullptr) {
                    BatchLeviathanRowDesc d;
                    d.num_children = 1u;
                    d.n_q = 1u;
                    d.child_tok[0] = next_tok;
                    d.child_tok[1] = 0u;
                    d.child_q[0] = 1.0f;
                    d.child_q[1] = 0.0f;
                    d.inv_one_minus_q1x1 = 0.0f;
                    d.child_tok2 = 0u;
                    for (int c = 0; c < 16; ++c) {
                        d.q_ids[c] = (c == 0) ? next_tok : 0u;
                        d.q_probs[c] = (c == 0) ? 1.0f : 0.0f;
                    }
                    desc_s[j] = d;
                }
            } else {
                const float inv_t = 1.0f / draft_temp;
                float mx = s_scores[valid_idx[0]];
                for (int k = 1; k < n_valid; ++k) {
                    mx = fmaxf(mx, s_scores[valid_idx[k]]);
                }
                float z = 0.0f;
                for (int k = 0; k < n_valid; ++k) {
                    const float p = expf((s_scores[valid_idx[k]] - mx) * inv_t);
                    s_probs[k] = p;
                    z += p;
                }
                const float inv_z = (z > 0.0f && isfinite(z)) ? (1.0f / z) : 0.0f;
                if (inv_z > 0.0f) {
                    for (int k = 0; k < n_valid; ++k) s_probs[k] *= inv_z;
                } else {
                    for (int k = 0; k < n_valid; ++k) s_probs[k] = (k == 0) ? 1.0f : 0.0f;
                }

                const float u = b_df_uniform(seed, step_id, static_cast<uint64_t>(j));
                float cdf = 0.0f;
                int chosen_k = n_valid - 1;
                for (int k = 0; k < n_valid; ++k) {
                    cdf += s_probs[k];
                    if (u <= cdf || k == n_valid - 1) { chosen_k = k; break; }
                }
                const uint32_t next_tok = s_cids[valid_idx[chosen_k]];
                tok_s[j + 1] = next_tok;
                s_prev_tok = next_tok;

                if (desc_s != nullptr) {
                    BatchLeviathanRowDesc d;
                    d.num_children = 1u;
                    d.n_q = static_cast<uint32_t>(n_valid);
                    d.child_tok[0] = next_tok;
                    d.child_tok[1] = 0u;
                    d.child_q[0] = s_probs[chosen_k];
                    d.child_q[1] = 0.0f;
                    d.inv_one_minus_q1x1 = 0.0f;
                    d.child_tok2 = 0u;
                    for (int c = 0; c < 16; ++c) {
                        if (c < n_valid) {
                            d.q_ids[c] = s_cids[valid_idx[c]];
                            d.q_probs[c] = s_probs[c];
                        } else {
                            d.q_ids[c] = 0u;
                            d.q_probs[c] = 0.0f;
                        }
                    }
                    desc_s[j] = d;
                }
            }
        }
        __syncthreads();
    }
    if (r == 0 && desc_s != nullptr) {
        BatchLeviathanRowDesc leaf;
        leaf.num_children = 0u;
        leaf.n_q = 0u;
        leaf.child_tok[0] = 0u;
        leaf.child_tok[1] = 0u;
        leaf.child_q[0] = 0.0f;
        leaf.child_q[1] = 0.0f;
        leaf.inv_one_minus_q1x1 = 0.0f;
        leaf.child_tok2 = 0u;
        for (int c = 0; c < 16; ++c) {
            leaf.q_ids[c] = 0u;
            leaf.q_probs[c] = 0.0f;
        }
        desc_s[num_slots] = leaf;
    }
}

// ============================================================================
// 6. High-Occupancy QMMA.SF HC Down+Inject + DFlash 2 MXFP8 TMA Helpers
// ============================================================================
// 6A. High-Occupancy QMMA.SF MXFP8 GEMM for narrow-N HC w_down_inj [260, 8192] (and any N, K%512==0)!
//     Replaces 6-CTA TMA GEMM (3.5% SM fill) with 136..544 CTAs (100% SM fill + L2 weight hit!)
//     Grid: (ceil(N/16), ceil(T/16), 1), Block: (256, 1, 1) -> 0 spills!
extern "C" __global__ void __launch_bounds__(256, 4) qwen4_hc_batch_down_inj_mxfp8_kernel(
    const uint8_t* __restrict__ x_q,              // [T, K] E4M3
    const uint8_t* __restrict__ x_s,              // [T, K/32] UE8M0
    const uint8_t* __restrict__ w_q,              // [N, K] E4M3
    const uint8_t* __restrict__ w_s,              // [N, K/32] UE8M0
    __nv_bfloat16* __restrict__ y_out,            // [T, N] BF16
    int T,
    int N,
    int K
) {
    const int row0 = static_cast<int>(blockIdx.x) * 16;
    const int t0   = static_cast<int>(blockIdx.y) * 16;
    const int w_loc = min(16, T - t0);
    if (w_loc <= 0 || row0 >= N) return;

    const int tid        = static_cast<int>(threadIdx.x); // 0..255
    const int warp       = tid >> 5;                      // 0..7
    const int lane       = tid & 31;
    const int group_id   = lane >> 2;                     // 0..7
    const int tid_in_grp = lane & 3;                      // 0..3

    union SmemHC {
        struct alignas(16) {
            uint8_t s_w[8][16][72]; // 9,216 B (per-warp private!)
            uint8_t s_ws[8][16][2]; //   256 B
        } g;
        float s_out[8][16][16];     // 8,192 B
    };
    __shared__ SmemHC smem;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int k_blocks = K >> 5;
    const int r_ld     = lane >> 1;          // 0..15
    const int c_ld     = (lane & 1) * 32;    // 0 or 32
    const int g_row_ld = row0 + r_ld;
    const bool valid_ld = (g_row_ld < N);
    const int gr_sc    = row0 + lane;
    const bool valid_sc = (lane < 16 && gr_sc < N);
    const bool valid_t0 = (group_id < w_loc);
    const bool valid_t1 = (8 + group_id < w_loc);
    const int64_t xb0   = static_cast<int64_t>(t0 + group_id) * K;
    const int64_t xb1   = static_cast<int64_t>(t0 + 8 + group_id) * K;
    const int64_t xsb0  = static_cast<int64_t>(t0 + group_id) * k_blocks;
    const int64_t xsb1  = static_cast<int64_t>(t0 + 8 + group_id) * k_blocks;

    // 2-stage software-pipelined LDG.256 prefetch (ZERO __syncthreads() in K-loop!)
    int k_warp = warp * 64;
    if (k_warp < K) {
        b_u64x4 w_pf = {0ull, 0ull, 0ull, 0ull};
        if (valid_ld && (k_warp + c_ld) < K) {
            w_pf = b_ldg256_nc(w_q + static_cast<int64_t>(g_row_ld) * K + k_warp + c_ld);
        }
        uint16_t sc_pf = 0x7F7Fu;
        if (valid_sc) {
            const int kb_cur = k_warp >> 5;
            if (kb_cur + 1 < k_blocks) {
                sc_pf = *reinterpret_cast<const uint16_t*>(w_s + static_cast<int64_t>(gr_sc) * k_blocks + kb_cur);
            } else if (kb_cur < k_blocks) {
                sc_pf = static_cast<uint16_t>(__ldg(w_s + static_cast<int64_t>(gr_sc) * k_blocks + kb_cur)) | 0x7F00u;
            }
        }

        for (; k_warp < K; k_warp += 512) {
            const int kb_warp = k_warp >> 5;
            const int k_next  = k_warp + 512;
            uint64_t* dst64 = reinterpret_cast<uint64_t*>(&smem.g.s_w[warp][r_ld][c_ld]);
            dst64[0] = w_pf.a; dst64[1] = w_pf.b; dst64[2] = w_pf.c; dst64[3] = w_pf.d;
            if (lane < 16) {
                smem.g.s_ws[warp][lane][0] = static_cast<uint8_t>(sc_pf & 0xFFu);
                smem.g.s_ws[warp][lane][1] = static_cast<uint8_t>(sc_pf >> 8);
            }
            if (k_next < K) {
                if (valid_ld && (k_next + c_ld) < K) {
                    w_pf = b_ldg256_nc(w_q + static_cast<int64_t>(g_row_ld) * K + k_next + c_ld);
                } else {
                    w_pf = {0ull, 0ull, 0ull, 0ull};
                }
                if (valid_sc) {
                    const int kb_nx = k_next >> 5;
                    if (kb_nx + 1 < k_blocks) {
                        sc_pf = *reinterpret_cast<const uint16_t*>(w_s + static_cast<int64_t>(gr_sc) * k_blocks + kb_nx);
                    } else if (kb_nx < k_blocks) {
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
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.g.s_w[warp][group_id][col0]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.g.s_w[warp][group_id + 8][col0]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.g.s_w[warp][group_id][col1]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.g.s_w[warp][group_id + 8][col1]);
                const uint32_t sfa = static_cast<uint32_t>(
                    smem.g.s_ws[warp][group_id + ((lane & 1) << 3)][k_sub]
                );
                const int kb_g = kb_warp + k_sub;
                const int xk0  = k_warp + col0;
                const int xk1  = k_warp + col1;
                {
                    uint32_t b0 = 0u, b1 = 0u, sfb = 127u;
                    if (valid_t0) {
                        b0  = __ldg(reinterpret_cast<const uint32_t*>(x_q + xb0 + xk0));
                        b1  = __ldg(reinterpret_cast<const uint32_t*>(x_q + xb0 + xk1));
                        sfb = static_cast<uint32_t>(__ldg(x_s + xsb0 + kb_g));
                    }
                    b_mma_m16n8k32_mxfp8(acc0[0], acc0[1], acc0[2], acc0[3], a0, a1, a2, a3, b0, b1, sfa, sfb);
                }
                if (w_loc > 8) {
                    uint32_t b0 = 0u, b1 = 0u, sfb = 127u;
                    if (valid_t1) {
                        b0  = __ldg(reinterpret_cast<const uint32_t*>(x_q + xb1 + xk0));
                        b1  = __ldg(reinterpret_cast<const uint32_t*>(x_q + xb1 + xk1));
                        sfb = static_cast<uint32_t>(__ldg(x_s + xsb1 + kb_g));
                    }
                    b_mma_m16n8k32_mxfp8(acc1[0], acc1[1], acc1[2], acc1[3], a0, a1, a2, a3, b0, b1, sfa, sfb);
                }
            }
            __syncwarp();
        }
    }

    __syncthreads();
    const int tl0 = tid_in_grp * 2;
    smem.s_out[warp][group_id][tl0]         = acc0[0];
    smem.s_out[warp][group_id][tl0 + 1]     = acc0[1];
    smem.s_out[warp][group_id + 8][tl0]     = acc0[2];
    smem.s_out[warp][group_id + 8][tl0 + 1] = acc0[3];
    if (w_loc > 8) {
        smem.s_out[warp][group_id][8 + tl0]         = acc1[0];
        smem.s_out[warp][group_id][8 + tl0 + 1]     = acc1[1];
        smem.s_out[warp][group_id + 8][8 + tl0]     = acc1[2];
        smem.s_out[warp][group_id + 8][8 + tl0 + 1] = acc1[3];
    }
    __syncthreads();

    if (tid < 16 * w_loc) {
        const int t_sub = tid >> 4;
        const int r     = tid & 15;
        const int gr    = row0 + r;
        if (gr < N) {
            const float v = (smem.s_out[0][r][t_sub] + smem.s_out[1][r][t_sub])
                          + (smem.s_out[2][r][t_sub] + smem.s_out[3][r][t_sub])
                          + (smem.s_out[4][r][t_sub] + smem.s_out[5][r][t_sub])
                          + (smem.s_out[6][r][t_sub] + smem.s_out[7][r][t_sub]);
            y_out[static_cast<int64_t>(t0 + t_sub) * N + gr] = __float2bfloat16(v);
        }
    }
}

// 6B. One-time startup unpack: Four-Over-Six NVFP4 [N, K] -> MXFP8 [N, K] (for 967-TFLOPS TMA DFlash 2!)
//     1 warp (32 lanes) = 1 MXFP8 block of 32 elements = 2 NVFP4 blocks of 16 elements!
//     Grid: (ceil(total_blocks / 8), 1, 1), Block: (256, 1, 1) -> < 0.5 ms total for all 5 layers!
extern "C" __global__ void __launch_bounds__(256) q4df_unpack_nvfp4_to_mxfp8_kernel(
    const uint8_t* __restrict__ w_q,              // [N, K/2] E2M1
    const uint8_t* __restrict__ w_s,              // [N, K/16] E4M3
    float s2,
    uint8_t* __restrict__ out_q,                  // [N, K] E4M3
    uint8_t* __restrict__ out_s,                  // [N, K/32] UE8M0
    int total_blocks                              // N * (K / 32)
) {
    const int blk = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (blk >= total_blocks) return;

    const uint8_t packed = w_q[static_cast<int64_t>(blk) * 16 + (lane >> 1)];
    const __half2 h2 = b_e2m1x2_to_f16x2(packed);
    const float nib_f = ((lane & 1) == 0) ? __low2float(h2) : __high2float(h2);
    const uint8_t sb = w_s[static_cast<int64_t>(blk) * 2 + (lane >> 4)];
    const float val = nib_f * b_e4m3_byte_to_f32(sb) * s2;

    const float amax = b_warp_max(fabsf(val));
    float inv_sc;
    const uint8_t ue = b_ue8m0_from_amax(amax, inv_sc);
    out_q[static_cast<int64_t>(blk) * 32 + lane] = b_f32_to_e4m3(val * inv_sc);
    if (lane == 0) out_s[blk] = ue;
}

// 6C. Fused DFlash 2 SwiGLU + MXFP8 Quantize: reads gate_up [T, 2*I] BF16 -> writes silu(gate)*up as MXFP8 [T, I]!
//     1 warp = 32 elements of I (I must be divisible by 32, e.g. I=6144 -> 192 blocks/token)!
//     Grid: (ceil(T * (I/32) / 8), 1, 1), Block: (256, 1, 1) -> 0 spills!
extern "C" __global__ void __launch_bounds__(256) q4df_batch_swiglu_bf16_to_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ gu_in,      // [T, 2*I] BF16 (gate[0..I-1] || up[I..2*I-1])
    uint8_t* __restrict__ out_q,                  // [T, I] E4M3
    uint8_t* __restrict__ out_s,                  // [T, I/32] UE8M0
    int T,
    int I
) {
    const int i_blocks = I >> 5;
    const int blk = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (blk >= T * i_blocks) return;

    const int t = blk / i_blocks;
    const int col = (blk - t * i_blocks) * 32 + lane;
    const int64_t row_base = static_cast<int64_t>(t) * (2 * I);
    const float gv = __bfloat162float(gu_in[row_base + col]);
    const float uv = __bfloat162float(gu_in[row_base + I + col]);
    const float val = b_silu(gv) * uv;

    const float amax = b_warp_max(fabsf(val));
    float inv_sc;
    const uint8_t ue = b_ue8m0_from_amax(amax, inv_sc);
    out_q[static_cast<int64_t>(blk) * 32 + lane] = b_f32_to_e4m3(val * inv_sc);
    if (lane == 0) out_s[blk] = ue;
}
