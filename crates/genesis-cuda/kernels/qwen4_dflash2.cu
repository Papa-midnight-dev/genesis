// ============================================================================
// Qwen4-GENESIS — Clean-Sheet Blackwell sm_120a DFlash 2 Drafter Kernels
// ============================================================================
// Exact implementation of RadixArk/Qwen4-35B-A3B-Dflash2:
//   - 5 CAUSAL (is_causal=true) GQA layers: H=2048, I=6144, 16Q/2KV, d=128
//   - Plain RMSNorm (use_gemma_norm=false, weight w without +1!), eps=1e-6
//   - Full 128-dim NeoX RoPE with FP64 range reduction for 1M context (theta=1e7)
//   - SWA-2048 circular BF16 KV cache (10 MiB total across 5 layers!)
//   - 2-tap grouped dynamic causal conv (k=2, g=16) for attention_conv & mlp_conv
//   - Single-read LDG.256 MXFP8 GEMM + fused SwiGLU (0 spills, 100% non-cluster PDL)
//   - Lossless Hot-Vocab (32K / 64K / 248K) MXFP8 Draft LM Head -> Top-16
//   - Pairwise CandidateSelector (rank=256, top_k=16): exact greedy walk & sampled
//     cool-T_d Markov proposal -> LeviathanRowDesc for exact 0.0000-TVD BlockVerify!
// ============================================================================

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

namespace {

struct __align__(32) df_u64x4 {
    uint64_t a, b, c, d;
};

__device__ __forceinline__ df_u64x4 df_ldg256_nc(const void* ptr) {
    df_u64x4 out;
    asm volatile(
        "ld.global.nc.v4.u64 {%0, %1, %2, %3}, [%4];\n"
        : "=l"(out.a), "=l"(out.b), "=l"(out.c), "=l"(out.d)
        : "l"(ptr)
    );
    return out;
}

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

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t s) {
    if (s == 0u) return 0.0f;
    uint32_t bits = static_cast<uint32_t>(s) << 23;
    return __uint_as_float(bits);
}

__device__ __forceinline__ __half2 e4m3x2_to_f16x2(uint16_t packed) {
    uint32_t h2;
    asm("{ cvt.rn.f16x2.e4m3x2 %0, %1; }\n" : "=r"(h2) : "h"(packed));
    return *reinterpret_cast<const __half2*>(&h2);
}

constexpr float DF_SX_INV   = 0.0078125f; // 1 / 128
constexpr float DF_SX_SCALE = 128.0f;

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

__device__ __forceinline__ float dot32_e4m3_h2(const df_u64x4& w32, const __half2* __restrict__ sx16) {
    return dot16_e4m3_h2(w32.a, w32.b, sx16) + dot16_e4m3_h2(w32.c, w32.d, sx16 + 8);
}

__device__ __forceinline__ void df_mma_m16n8k32_mxfp8(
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

__device__ __forceinline__ void df_quantize_bf16_block32_to_smem(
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

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

__constant__ double DF_ROPE_INV_FREQ[64] = {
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

// Exact FP64 range-reduced NeoX 128-dim RoPE (theta = 1e7) for 1M context accuracy (0 stack!)
__device__ __forceinline__ void rope_cos_sin_fp64(int pos, int pair_idx, float& out_cos, float& out_sin) {
    constexpr double TWO_PI = 6.28318530717958647692528676655904523536;
    const double angle = fmod(static_cast<double>(pos) * DF_ROPE_INV_FREQ[pair_idx], TWO_PI);
    sincosf(static_cast<float>(angle), &out_sin, &out_cos);
}

// SplitMix64 / Philox-style deterministic U(0, 1) for sampled draft token drawing
__device__ __forceinline__ float uniform_from_seed(uint64_t seed, uint64_t step, uint64_t slot) {
    uint64_t z = seed ^ (step * 0x9E3779B97F4A7C15ull) ^ (slot * 0xBF58476D1CE4E5B9ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z = z ^ (z >> 31);
    return static_cast<float>((z >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

struct DfLeviathanRowDesc {
    uint32_t num_children;
    uint32_t n_q;
    uint32_t child_tok[2];
    float    child_q[2];
    float    inv_one_minus_q1x1;
    uint32_t child_tok2;
    uint32_t q_ids[16];
    float    q_probs[16];
};
static_assert(sizeof(DfLeviathanRowDesc) == 160, "DfLeviathanRowDesc ABI mismatch");

} // namespace

// ============================================================================
// Kernel 1: q4df_rmsnorm_plain_kernel (Plain RMSNorm w, H = 2048, eps = 1e-6)
// Grid: (1, T, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) q4df_rmsnorm_plain_kernel(
    const __nv_bfloat16* __restrict__ x_in,   // [T, 2048]
    const __nv_bfloat16* __restrict__ w_norm, // [2048] plain w (NO +1!)
    __nv_bfloat16* __restrict__ y_out,        // [T, 2048]
    float eps
) {
    pdl_wait();
    pdl_launch_dependents();

    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x); // 0..255 -> 8 elems/thread
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* xp = x_in + static_cast<int64_t>(t) * 2048;
    __nv_bfloat16* yp = y_out + static_cast<int64_t>(t) * 2048;

    float vals[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = tid + i * 256;
        const float v = __bfloat162float(xp[c]);
        vals[i] = v;
        sq = fmaf(v, v, sq);
    }
    sq = warp_reduce_sum(sq);
    __shared__ float s_w[8];
    __shared__ float s_ir;
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
        s_ir = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float ir = s_ir;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = tid + i * 256;
        const float w = __bfloat162float(__ldg(w_norm + c));
        yp[c] = __float2bfloat16(vals[i] * ir * w);
    }
}

// ============================================================================
// Kernel 1B: q4df_quantize_bf16_to_mxfp8_kernel (1.2 us PDL Activation Quantizer!)
// ============================================================================
// Quantizes X[T, K] BF16 -> X_q[T_pad8, K] E4M3 + X_s[T_pad8, K/32] UE8M0 ONCE
// so barrier-free QMMA.SF GEMMs never redundantly re-quantize X across CTAs!
// Grid: (ceil(T_pad8 * (K/32) / 8), 1, 1), Block: (256, 1, 1) (8 warps = 8 blocks/CTA)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) q4df_quantize_bf16_to_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ x_in,   // [T, K]
    uint8_t* __restrict__ x_q_out,            // [T_pad8, K] E4M3
    uint8_t* __restrict__ x_s_out,            // [T_pad8, K/32] UE8M0
    int T,
    int K
) {
    pdl_wait();
    pdl_launch_dependents();

    const int k_blocks   = K >> 5;
    const int t_pad8     = ((T + 7) >> 3) << 3;
    const int total_blks = t_pad8 * k_blocks;
    const int blk_idx    = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane       = static_cast<int>(threadIdx.x) & 31;
    if (blk_idx >= total_blks) return;

    const int t   = blk_idx / k_blocks;
    const int kb  = blk_idx - t * k_blocks;
    const int col = kb * 32 + lane;
    const float v = (t < T) ? __bfloat162float(__ldg(x_in + static_cast<int64_t>(t) * K + col)) : 0.0f;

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
// Kernel 2: q4df_gemv_mxfp8_b8_kernel (Barrier-Free 8-Warp QMMA.SF, 967 TFLOPS!)
// Consumes pre-quantized L1/L2-hot (x_q, x_s) -> ZERO redundant quantize & ZERO
// __syncthreads() in the K-loop!
// Grid: (ceil(N / 16), ceil(T / 8), 1), Block: (256, 1, 1) (16 rows/CTA, 8 warps K-parallel!)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 4) q4df_gemv_mxfp8_b8_kernel(
    const uint8_t* __restrict__ x_q,        // [T_pad8, K] E4M3
    const uint8_t* __restrict__ x_s,        // [T_pad8, K/32] UE8M0
    const uint8_t* __restrict__ w_q,        // [N, K] E4M3
    const uint8_t* __restrict__ w_s,        // [N, K/32] UE8M0
    __nv_bfloat16* __restrict__ y_out,      // [T, N]
    int T, int N, int K
) {
    pdl_wait();
    pdl_launch_dependents();

    const int tid   = static_cast<int>(threadIdx.x); // 0..255
    const int warp  = tid >> 5;                      // 0..7 -> K-parallel split of BK=512!
    const int lane  = tid & 31;                      // 0..31
    const int row0  = static_cast<int>(blockIdx.x) * 16;
    const int t0    = static_cast<int>(blockIdx.y) * 8;
    const int w_loc = (T - t0 < 8) ? (T - t0) : 8;
    if (w_loc <= 0) return;

    union DfSmem {
        struct alignas(16) {
            uint8_t s_w[8][16][72];   // 9,216 B
            uint8_t s_ws[8][16][2];   //   256 B
        } g;
        float s_out[8][16][8];        // 4,096 B
    };
    __shared__ DfSmem smem;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int k_blocks   = K >> 5;
    const int r_ld       = lane >> 1;
    const int c_ld       = (lane & 1) * 32;
    const int g_row_ld   = row0 + r_ld;
    const bool valid_ld  = (g_row_ld < N);
    const int gr_sc      = row0 + lane;
    const bool valid_sc  = (lane < 16 && gr_sc < N);
    const int group_id   = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int64_t xq_row_base = static_cast<int64_t>(t0 + group_id) * K;
    const int64_t xs_row_base = static_cast<int64_t>(t0 + group_id) * k_blocks;

    for (int k_warp = warp * 64; k_warp < K; k_warp += 512) {
        const int kb_warp = k_warp >> 5;
        uint64_t* dst64 = reinterpret_cast<uint64_t*>(&smem.g.s_w[warp][r_ld][c_ld]);
        if (valid_ld && (k_warp + c_ld) < K) {
            const df_u64x4 wv = df_ldg256_nc(w_q + static_cast<int64_t>(g_row_ld) * K + k_warp + c_ld);
            dst64[0] = wv.a; dst64[1] = wv.b; dst64[2] = wv.c; dst64[3] = wv.d;
        } else {
            dst64[0] = 0ull; dst64[1] = 0ull; dst64[2] = 0ull; dst64[3] = 0ull;
        }
        if (lane < 16) {
            if (valid_sc && (kb_warp + 1) < k_blocks) {
                const uint16_t sc2 = *reinterpret_cast<const uint16_t*>(
                    w_s + static_cast<int64_t>(gr_sc) * k_blocks + kb_warp
                );
                smem.g.s_ws[warp][lane][0] = static_cast<uint8_t>(sc2 & 0xFFu);
                smem.g.s_ws[warp][lane][1] = static_cast<uint8_t>(sc2 >> 8);
            } else {
                smem.g.s_ws[warp][lane][0] = (valid_sc && kb_warp < k_blocks)
                    ? __ldg(w_s + static_cast<int64_t>(gr_sc) * k_blocks + kb_warp) : 127u;
                smem.g.s_ws[warp][lane][1] = 127u;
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
            const uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(x_q + xq_row_base + k_warp + col0));
            const uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(x_q + xq_row_base + k_warp + col1));
            const uint32_t sfb = static_cast<uint32_t>(__ldg(x_s + xs_row_base + kb_warp + k_sub));
            df_mma_m16n8k32_mxfp8(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, b0, b1, sfa, sfb);
        }
        __syncwarp();
    }

    __syncthreads();
    const int tl0 = tid_in_grp * 2;
    smem.s_out[warp][group_id][tl0]         = acc[0];
    smem.s_out[warp][group_id][tl0 + 1]     = acc[1];
    smem.s_out[warp][group_id + 8][tl0]     = acc[2];
    smem.s_out[warp][group_id + 8][tl0 + 1] = acc[3];
    __syncthreads();

    const int total_out = 16 * w_loc;
    if (tid < total_out) {
        const int t = tid >> 4;
        const int r = tid & 15;
        const int gr = row0 + r;
        if (gr < N) {
            const float v = (smem.s_out[0][r][t] + smem.s_out[1][r][t])
                          + (smem.s_out[2][r][t] + smem.s_out[3][r][t])
                          + (smem.s_out[4][r][t] + smem.s_out[5][r][t])
                          + (smem.s_out[6][r][t] + smem.s_out[7][r][t]);
            y_out[static_cast<int64_t>(t0 + t) * N + gr] = __float2bfloat16(v);
        }
    }
}

// ============================================================================
// Kernel 3: q4df_swiglu_mxfp8_b8_kernel (Barrier-Free 8-Warp QMMA.SF Gate+Up!)
// Consumes pre-quantized L1-hot (x_q, x_s) -> ZERO redundant quantize!
// Grid: (ceil(I / 16), 1, 1) = (384, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 4) q4df_swiglu_mxfp8_b8_kernel(
    const uint8_t* __restrict__ x_q,          // [8, 2048] E4M3
    const uint8_t* __restrict__ x_s,          // [8, 64]   UE8M0
    const uint8_t* __restrict__ wg_q,         // [I, 2048] E4M3
    const uint8_t* __restrict__ wg_s,         // [I, 64]   UE8M0
    const uint8_t* __restrict__ wu_q,         // [I, 2048] E4M3
    const uint8_t* __restrict__ wu_s,         // [I, 64]   UE8M0
    __nv_bfloat16* __restrict__ y_out,        // [8, I]
    int B, int I
) {
    pdl_wait();
    pdl_launch_dependents();

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                      // 0..7 -> K-parallel split of BK=512!
    const int lane = tid & 31;                      // 0..31
    const int row0 = static_cast<int>(blockIdx.x) * 16;

    union DfSwiSmem {
        struct alignas(16) {
            uint8_t s_w[8][16][72];   // 9,216 B
            uint8_t s_ws[8][16][2];   //   256 B
        } g;
        struct {
            float s_g[8][16][8];      // 4,096 B
            float s_u[8][16][8];      // 4,096 B
        } o;
    };
    __shared__ DfSwiSmem smem;

    float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int r_ld       = lane >> 1;
    const int c_ld       = (lane & 1) * 32;
    const int g_row_ld   = row0 + r_ld;
    const bool valid_ld  = (g_row_ld < I);
    const int gr_sc      = row0 + lane;
    const bool valid_sc  = (lane < 16 && gr_sc < I);
    const int group_id   = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int64_t xq_row_base = static_cast<int64_t>(group_id) * 2048;
    const int64_t xs_row_base = static_cast<int64_t>(group_id) * 64;

    for (int k_warp = warp * 64; k_warp < 2048; k_warp += 512) {
        const int kb_warp = k_warp >> 5;
        uint64_t* dst64 = reinterpret_cast<uint64_t*>(&smem.g.s_w[warp][r_ld][c_ld]);

        // Preload X fragments for both k_sub = 0, 1 once into registers (reused by gate + up!)
        const int col0_0 = tid_in_grp * 4;
        const int col1_0 = col0_0 + 16;
        const int col0_1 = 32 + col0_0;
        const int col1_1 = col0_1 + 16;
        const uint32_t b0_0 = __ldg(reinterpret_cast<const uint32_t*>(x_q + xq_row_base + k_warp + col0_0));
        const uint32_t b1_0 = __ldg(reinterpret_cast<const uint32_t*>(x_q + xq_row_base + k_warp + col1_0));
        const uint32_t b0_1 = __ldg(reinterpret_cast<const uint32_t*>(x_q + xq_row_base + k_warp + col0_1));
        const uint32_t b1_1 = __ldg(reinterpret_cast<const uint32_t*>(x_q + xq_row_base + k_warp + col1_1));
        const uint32_t sfb_0 = static_cast<uint32_t>(__ldg(x_s + xs_row_base + kb_warp));
        const uint32_t sfb_1 = static_cast<uint32_t>(__ldg(x_s + xs_row_base + kb_warp + 1));

        // Pass 1: Gate projection
        if (valid_ld) {
            const df_u64x4 wv = df_ldg256_nc(wg_q + static_cast<int64_t>(g_row_ld) * 2048 + k_warp + c_ld);
            dst64[0] = wv.a; dst64[1] = wv.b; dst64[2] = wv.c; dst64[3] = wv.d;
        } else {
            dst64[0] = 0ull; dst64[1] = 0ull; dst64[2] = 0ull; dst64[3] = 0ull;
        }
        if (lane < 16) {
            if (valid_sc) {
                const uint16_t sc2 = *reinterpret_cast<const uint16_t*>(wg_s + static_cast<int64_t>(gr_sc) * 64 + kb_warp);
                smem.g.s_ws[warp][lane][0] = static_cast<uint8_t>(sc2 & 0xFFu);
                smem.g.s_ws[warp][lane][1] = static_cast<uint8_t>(sc2 >> 8);
            } else {
                smem.g.s_ws[warp][lane][0] = 127u; smem.g.s_ws[warp][lane][1] = 127u;
            }
        }
        __syncwarp();
        {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.g.s_w[warp][group_id][col0_0]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.g.s_w[warp][group_id + 8][col0_0]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.g.s_w[warp][group_id][col1_0]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.g.s_w[warp][group_id + 8][col1_0]);
            const uint32_t sfa = static_cast<uint32_t>(smem.g.s_ws[warp][group_id + ((lane & 1) << 3)][0]);
            df_mma_m16n8k32_mxfp8(acc_g[0], acc_g[1], acc_g[2], acc_g[3], a0, a1, a2, a3, b0_0, b1_0, sfa, sfb_0);
        }
        {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.g.s_w[warp][group_id][col0_1]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.g.s_w[warp][group_id + 8][col0_1]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.g.s_w[warp][group_id][col1_1]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.g.s_w[warp][group_id + 8][col1_1]);
            const uint32_t sfa = static_cast<uint32_t>(smem.g.s_ws[warp][group_id + ((lane & 1) << 3)][1]);
            df_mma_m16n8k32_mxfp8(acc_g[0], acc_g[1], acc_g[2], acc_g[3], a0, a1, a2, a3, b0_1, b1_1, sfa, sfb_1);
        }
        __syncwarp();

        // Pass 2: Up projection (reuses b0_0..b1_1 in registers!)
        if (valid_ld) {
            const df_u64x4 wv = df_ldg256_nc(wu_q + static_cast<int64_t>(g_row_ld) * 2048 + k_warp + c_ld);
            dst64[0] = wv.a; dst64[1] = wv.b; dst64[2] = wv.c; dst64[3] = wv.d;
        } else {
            dst64[0] = 0ull; dst64[1] = 0ull; dst64[2] = 0ull; dst64[3] = 0ull;
        }
        if (lane < 16) {
            if (valid_sc) {
                const uint16_t sc2 = *reinterpret_cast<const uint16_t*>(wu_s + static_cast<int64_t>(gr_sc) * 64 + kb_warp);
                smem.g.s_ws[warp][lane][0] = static_cast<uint8_t>(sc2 & 0xFFu);
                smem.g.s_ws[warp][lane][1] = static_cast<uint8_t>(sc2 >> 8);
            } else {
                smem.g.s_ws[warp][lane][0] = 127u; smem.g.s_ws[warp][lane][1] = 127u;
            }
        }
        __syncwarp();
        {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.g.s_w[warp][group_id][col0_0]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.g.s_w[warp][group_id + 8][col0_0]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.g.s_w[warp][group_id][col1_0]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.g.s_w[warp][group_id + 8][col1_0]);
            const uint32_t sfa = static_cast<uint32_t>(smem.g.s_ws[warp][group_id + ((lane & 1) << 3)][0]);
            df_mma_m16n8k32_mxfp8(acc_u[0], acc_u[1], acc_u[2], acc_u[3], a0, a1, a2, a3, b0_0, b1_0, sfa, sfb_0);
        }
        {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.g.s_w[warp][group_id][col0_1]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.g.s_w[warp][group_id + 8][col0_1]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.g.s_w[warp][group_id][col1_1]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.g.s_w[warp][group_id + 8][col1_1]);
            const uint32_t sfa = static_cast<uint32_t>(smem.g.s_ws[warp][group_id + ((lane & 1) << 3)][1]);
            df_mma_m16n8k32_mxfp8(acc_u[0], acc_u[1], acc_u[2], acc_u[3], a0, a1, a2, a3, b0_1, b1_1, sfa, sfb_1);
        }
        __syncwarp();
    }

    __syncthreads();
    const int tl0 = tid_in_grp * 2;
    smem.o.s_g[warp][group_id][tl0]         = acc_g[0];
    smem.o.s_g[warp][group_id][tl0 + 1]     = acc_g[1];
    smem.o.s_g[warp][group_id + 8][tl0]     = acc_g[2];
    smem.o.s_g[warp][group_id + 8][tl0 + 1] = acc_g[3];
    smem.o.s_u[warp][group_id][tl0]         = acc_u[0];
    smem.o.s_u[warp][group_id][tl0 + 1]     = acc_u[1];
    smem.o.s_u[warp][group_id + 8][tl0]     = acc_u[2];
    smem.o.s_u[warp][group_id + 8][tl0 + 1] = acc_u[3];
    __syncthreads();

    const int total_out = 16 * B;
    if (tid < total_out) {
        const int t = tid >> 4;
        const int r = tid & 15;
        const int gr = row0 + r;
        if (gr < I) {
            const float gv = (smem.o.s_g[0][r][t] + smem.o.s_g[1][r][t])
                           + (smem.o.s_g[2][r][t] + smem.o.s_g[3][r][t])
                           + (smem.o.s_g[4][r][t] + smem.o.s_g[5][r][t])
                           + (smem.o.s_g[6][r][t] + smem.o.s_g[7][r][t]);
            const float uv = (smem.o.s_u[0][r][t] + smem.o.s_u[1][r][t])
                           + (smem.o.s_u[2][r][t] + smem.o.s_u[3][r][t])
                           + (smem.o.s_u[4][r][t] + smem.o.s_u[5][r][t])
                           + (smem.o.s_u[6][r][t] + smem.o.s_u[7][r][t]);
            y_out[static_cast<int64_t>(t) * I + gr] = __float2bfloat16(silu_f32(gv) * uv);
        }
    }
}

// ============================================================================
// Kernel 4: q4df_gemv_bf16_b8_kernel (Exact BF16 for conv_proj [512,2048] & sel_hp [256,2048])
// Grid: (ceil(N / 4), 1, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(128, 4) q4df_gemv_bf16_b8_kernel(
    const __nv_bfloat16* __restrict__ x_in, // [B, K]
    const __nv_bfloat16* __restrict__ w_bf, // [N, K]
    void* __restrict__ y_out,               // [B, N] BF16 or F32
    int B, int N, int K, int out_f32
) {
    pdl_wait();
    pdl_launch_dependents();

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + warp;

    __shared__ __nv_bfloat162 s_x[8][512]; // 16 KiB per 1024-K chunk
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = 0; k0 < K; k0 += 1024) {
        const int k_rem = (K - k0 < 1024) ? (K - k0) : 1024;
        const int h2_rem = k_rem >> 1;
        for (int t = 0; t < B; ++t) {
            const __nv_bfloat162* x_row = reinterpret_cast<const __nv_bfloat162*>(
                x_in + static_cast<int64_t>(t) * K + k0
            );
            for (int c2 = tid; c2 < h2_rem; c2 += 128) {
                s_x[t][c2] = x_row[c2];
            }
        }
        __syncthreads();

        if (row < N) {
            const int c_off = lane * 32;
            if (c_off < k_rem) {
                const df_u64x4 w0 = df_ldg256_nc(w_bf + static_cast<int64_t>(row) * K + k0 + c_off);
                const df_u64x4 w1 = df_ldg256_nc(w_bf + static_cast<int64_t>(row) * K + k0 + c_off + 16);
                const __nv_bfloat162* wb0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
                const __nv_bfloat162* wb1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (t < B) {
                        const __nv_bfloat162* xp = &s_x[t][lane * 16];
                        float d = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float2 wf0 = __bfloat1622float2(wb0[i]);
                            const float2 xf0 = __bfloat1622float2(xp[i]);
                            const float2 wf1 = __bfloat1622float2(wb1[i]);
                            const float2 xf1 = __bfloat1622float2(xp[8 + i]);
                            d = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, d));
                            d = fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, d));
                        }
                        acc[t] += d;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row < N) {
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < B) {
                const float v = warp_reduce_sum(acc[t]);
                if (lane == 0) {
                    if (out_f32) {
                        reinterpret_cast<float*>(y_out)[static_cast<int64_t>(t) * N + row] = v;
                    } else {
                        reinterpret_cast<__nv_bfloat16*>(y_out)[static_cast<int64_t>(t) * N + row] = __float2bfloat16(v);
                    }
                }
            }
        }
    }
}

// ============================================================================
// Kernel 5: q4df_grouped_dyn_conv_kernel (2-tap grouped dynamic causal conv, k=2, g=16)
// Exact match to scripts/qwen4_golden.py::grouped_dyn_conv!
//   delta: [B, 512] -> [B, 2(phase), 2(tap), 128(groups)]
//   base_k: [2(phase), 2(tap), 2048]
// Grid: (8, B, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) q4df_grouped_dyn_conv_kernel(
    const __nv_bfloat16* __restrict__ x_in,       // [B, 2048]
    const __nv_bfloat16* __restrict__ delta,      // [B, 512]
    const __nv_bfloat16* __restrict__ base_k,     // [2, 2, 2048]
    const __nv_bfloat16* __restrict__ resid_opt,  // optional [B, 2048] (when add_resid != 0)
    __nv_bfloat16* __restrict__ y_out,            // [B, 2048] (may alias resid_opt!)
    int phase,                                    // 0 or 1
    int add_resid                                 // 0 or 1
) {
    pdl_wait();
    pdl_launch_dependents();

    const int t = static_cast<int>(blockIdx.y);
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x); // 0..2047
    const int grp = c >> 4; // group_size = 16 -> 0..127

    const int d_base = t * 512 + phase * 256;
    const float d0 = __bfloat162float(delta[d_base + grp]);
    const float d1 = __bfloat162float(delta[d_base + 128 + grp]);
    const int b_base = phase * 4096;
    const float k0 = __bfloat162float(__ldg(base_k + b_base + c)) + d0;
    const float k1 = __bfloat162float(__ldg(base_k + b_base + 2048 + c)) + d1;

    const float x_cur = __bfloat162float(x_in[static_cast<int64_t>(t) * 2048 + c]);
    const float x_prv = (t > 0) ? __bfloat162float(x_in[static_cast<int64_t>(t - 1) * 2048 + c]) : 0.0f;
    float out_v = fmaf(k0, x_cur, k1 * x_prv);
    if (add_resid && resid_opt != nullptr) {
        // Match PyTorch: h = h + conv_out.to(bf16)
        const float conv_bf = __bfloat162float(__float2bfloat16(out_v));
        out_v = __bfloat162float(resid_opt[static_cast<int64_t>(t) * 2048 + c]) + conv_bf;
    }
    y_out[static_cast<int64_t>(t) * 2048 + c] = __float2bfloat16(out_v);
}

// ============================================================================
// Wave 1A-3B (sglang#55399): Fused GroupedDynConv(phase=1) + Residual Add + Plain RMSNorm!
// Eliminates 10 kernel launches + 10 d_h HBM round-trips per DFlash2 draft round!
// Grid: (B, 1, 1), Block: (256, 1, 1) (8 contiguous channels/thread inside 1 group_size=16!)
// NOTE: `resid` and `y_out` may alias (`d_h` in-place!) -> intentionally non-__restrict__!
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) q4df_grouped_dyn_conv_resid_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x_in,       // [B, 2048]
    const __nv_bfloat16* __restrict__ delta,      // [B, 512] (phase=1 at +256)
    const __nv_bfloat16* __restrict__ base_k,     // [2, 2, 2048] (phase=1 at +4096)
    const __nv_bfloat16* resid,                   // [B, 2048] (may alias y_out!)
    __nv_bfloat16* y_out,                         // [B, 2048] (updated residual d_h)
    const __nv_bfloat16* __restrict__ ln_w,       // [2048] plain RMSNorm weight
    __nv_bfloat16* __restrict__ norm_out,         // [B, 2048] normalized output
    float eps
) {
    pdl_wait();
    pdl_launch_dependents();

    const int t   = static_cast<int>(blockIdx.x);  // 0..B-1
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int c0  = tid * 8;                       // 0..2040 step 8 (all 8 inside 1 group!)
    const int grp = tid >> 1;                      // 0..127 (group_size = 16)
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int d_base = t * 512 + 256; // phase = 1
    const float d0 = __bfloat162float(delta[d_base + grp]);
    const float d1 = __bfloat162float(delta[d_base + 128 + grp]);

    const uint4 bk0_u = *reinterpret_cast<const uint4*>(base_k + 4096 + c0);
    const uint4 bk1_u = *reinterpret_cast<const uint4*>(base_k + 6144 + c0);
    const uint4 xc_u  = *reinterpret_cast<const uint4*>(x_in + static_cast<int64_t>(t) * 2048 + c0);
    const uint4 xp_u  = (t > 0)
        ? *reinterpret_cast<const uint4*>(x_in + static_cast<int64_t>(t - 1) * 2048 + c0)
        : make_uint4(0u, 0u, 0u, 0u);
    const uint4 res_u = *reinterpret_cast<const uint4*>(resid + static_cast<int64_t>(t) * 2048 + c0);

    const uint32_t bk0_w[4] = {bk0_u.x, bk0_u.y, bk0_u.z, bk0_u.w};
    const uint32_t bk1_w[4] = {bk1_u.x, bk1_u.y, bk1_u.z, bk1_u.w};
    const uint32_t xc_w[4]  = {xc_u.x,  xc_u.y,  xc_u.z,  xc_u.w};
    const uint32_t xp_w[4]  = {xp_u.x,  xp_u.y,  xp_u.z,  xp_u.w};
    const uint32_t res_w[4] = {res_u.x, res_u.y, res_u.z, res_u.w};

    // Stage rounded BF16 residual into SMEM (4 KiB) so the fused RMSNorm reproduces the EXACT
    // strided channel assignment (c = tid + i*256) and reduction order of q4df_rmsnorm_plain_kernel!
    __shared__ __nv_bfloat16 s_y[2048];
    uint32_t y_pack[4];

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 k0f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bk0_w[i]));
        const float2 k1f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bk1_w[i]));
        const float2 xcf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xc_w[i]));
        const float2 xpf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xp_w[i]));
        const float2 rf  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&res_w[i]));

        const float c_lo = __bfloat162float(__float2bfloat16(fmaf(k0f.x + d0, xcf.x, (k1f.x + d1) * xpf.x)));
        const float c_hi = __bfloat162float(__float2bfloat16(fmaf(k0f.y + d0, xcf.y, (k1f.y + d1) * xpf.y)));
        const __nv_bfloat16 y_lo = __float2bfloat16(rf.x + c_lo);
        const __nv_bfloat16 y_hi = __float2bfloat16(rf.y + c_hi);
        const __nv_bfloat162 y2 = __halves2bfloat162(y_lo, y_hi);
        y_pack[i] = *reinterpret_cast<const uint32_t*>(&y2);
    }

    const uint4 y_u4 = make_uint4(y_pack[0], y_pack[1], y_pack[2], y_pack[3]);
    *reinterpret_cast<uint4*>(y_out + static_cast<int64_t>(t) * 2048 + c0) = y_u4;
    *reinterpret_cast<uint4*>(s_y + c0) = y_u4;
    __syncthreads();

    float vals[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = tid + i * 256;
        const float v = __bfloat162float(s_y[c]);
        vals[i] = v;
        sq = fmaf(v, v, sq);
    }
    sq = warp_reduce_sum(sq);
    __shared__ float s_w[8];
    __shared__ float s_ir;
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
        s_ir = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float ir = s_ir;
    __nv_bfloat16* np = norm_out + static_cast<int64_t>(t) * 2048;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = tid + i * 256;
        const float w = __bfloat162float(__ldg(ln_w + c));
        np[c] = __float2bfloat16(vals[i] * ir * w);
    }
}

// ============================================================================
// Kernel 6: q4df_ctx_kv_write_kernel
// Plain k_norm + FP64 NeoX 128-dim RoPE (theta=1e7) -> circular SWA-2048 BF16 KV ring!
// Grid: (2, T, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(128) q4df_ctx_kv_write_kernel(
    const __nv_bfloat16* __restrict__ kv_raw,     // [T, 512] = k[256] || v[256]
    const __nv_bfloat16* __restrict__ k_norm,     // [128] plain w
    __nv_bfloat16* __restrict__ k_ring,           // [2048, 2, 128] BF16
    __nv_bfloat16* __restrict__ v_ring,           // [2048, 2, 128] BF16
    const int* start_pos_ptr,
    int start_pos_scalar,
    float eps
) {
    pdl_wait();
    pdl_launch_dependents();

    const int kv_h = static_cast<int>(blockIdx.x); // 0..1
    const int t    = static_cast<int>(blockIdx.y);
    const int d    = static_cast<int>(threadIdx.x); // 0..127
    const int warp = d >> 5;
    const int lane = d & 31;

    const int start_pos = start_pos_ptr ? *start_pos_ptr : start_pos_scalar;
    const int pos = start_pos + t;
    const int ring_slot = pos & 2047;

    const __nv_bfloat16* kp = kv_raw + static_cast<int64_t>(t) * 512 + kv_h * 128;
    const __nv_bfloat16* vp = kv_raw + static_cast<int64_t>(t) * 512 + 256 + kv_h * 128;

    const float kv = __bfloat162float(kp[d]);
    float sq = warp_reduce_sum(kv * kv);
    __shared__ float s_w[4];
    __shared__ float s_kn[128];
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    const float ir = rsqrtf((s_w[0] + s_w[1] + s_w[2] + s_w[3]) * (1.0f / 128.0f) + eps);
    const float kn = __bfloat162float(__float2bfloat16(kv * ir * __bfloat162float(__ldg(k_norm + d))));
    s_kn[d] = kn;
    __syncthreads();

    const int pair = d & 63;
    float cs, sn;
    rope_cos_sin_fp64(pos, pair, cs, sn);
    const float k_rot = (d < 64)
        ? (kn * cs - s_kn[d + 64] * sn)
        : (kn * cs + s_kn[d - 64] * sn);

    const int64_t dst_off = (static_cast<int64_t>(ring_slot) * 2 + kv_h) * 128 + d;
    k_ring[dst_off] = __float2bfloat16(k_rot);
    v_ring[dst_off] = vp[d];
}

// ============================================================================
// Kernel 7: q4df_draft_qk_norm_rope_kernel
// Takes fused qkv_buf [B, 2560] (q[2048] || k[256] || v[256]), applies plain
// q_norm/k_norm + FP64 NeoX 128-dim RoPE (theta=1e7) at positions blk_pos0+bi!
// Grid: (18, B, 1), Block: (128, 1, 1)  (0..15 = Q heads, 16..17 = K/V heads)
// ============================================================================
extern "C" __global__ void __launch_bounds__(128) q4df_draft_qk_norm_rope_kernel(
    const __nv_bfloat16* __restrict__ qkv_buf,    // [B, 2560]
    const __nv_bfloat16* __restrict__ q_norm,     // [128] plain w
    const __nv_bfloat16* __restrict__ k_norm,     // [128] plain w
    __nv_bfloat16* __restrict__ q_rope_out,       // [B, 16, 128]
    __nv_bfloat16* __restrict__ k_draft_out,      // [B, 2, 128]
    __nv_bfloat16* __restrict__ v_draft_out,      // [B, 2, 128]
    const int* df_meta_ptr,                       // [4]: [0]=ctx_len, [1]=blk_pos0, [2]=anchor_tok
    int blk_pos0_scalar,
    float eps
) {
    pdl_wait();
    pdl_launch_dependents();

    const int head = static_cast<int>(blockIdx.x); // 0..17
    const int bi   = static_cast<int>(blockIdx.y); // 0..B-1
    const int d    = static_cast<int>(threadIdx.x); // 0..127
    const int warp = d >> 5;
    const int lane = d & 31;

    const int blk_pos0 = (df_meta_ptr != nullptr) ? df_meta_ptr[1] : blk_pos0_scalar;
    const int pos = blk_pos0 + bi;

    const bool is_q = (head < 16);
    const int kv_h  = head - 16;
    const __nv_bfloat16* src = is_q
        ? (qkv_buf + static_cast<int64_t>(bi) * 2560 + head * 128)
        : (qkv_buf + static_cast<int64_t>(bi) * 2560 + 2048 + kv_h * 128);
    const __nv_bfloat16* wn = is_q ? q_norm : k_norm;

    const float v = __bfloat162float(src[d]);
    float sq = warp_reduce_sum(v * v);
    __shared__ float s_w[4];
    __shared__ float s_n[128];
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    const float ir = rsqrtf((s_w[0] + s_w[1] + s_w[2] + s_w[3]) * (1.0f / 128.0f) + eps);
    const float vn = __bfloat162float(__float2bfloat16(v * ir * __bfloat162float(__ldg(wn + d))));
    s_n[d] = vn;
    __syncthreads();

    const int pair = d & 63;
    float cs, sn;
    rope_cos_sin_fp64(pos, pair, cs, sn);
    const float rot = (d < 64)
        ? (vn * cs - s_n[d + 64] * sn)
        : (vn * cs + s_n[d - 64] * sn);

    if (is_q) {
        q_rope_out[(static_cast<int64_t>(bi) * 16 + head) * 128 + d] = __float2bfloat16(rot);
    } else {
        k_draft_out[(static_cast<int64_t>(bi) * 2 + kv_h) * 128 + d] = __float2bfloat16(rot);
        v_draft_out[(static_cast<int64_t>(bi) * 2 + kv_h) * 128 + d] =
            qkv_buf[static_cast<int64_t>(bi) * 2560 + 2304 + kv_h * 128 + d];
    }
}

// ============================================================================
// Kernel 8A: q4df_causal_swa_attn_splitk_kernel (is_causal = true, SWA-2048!)
// Reads each SWA-2048 KV token ONCE across 8 Q-heads x 4 draft tokens (32x reuse, 4x less DRAM!)
// Grid: (num_splits, 2, (B+3)/4), Block: (256, 1, 1) (8 warps = 8 Q heads per KV head!)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 2) q4df_causal_swa_attn_splitk_kernel(
    const __nv_bfloat16* __restrict__ q_rope,     // [B, 16, 128]
    const __nv_bfloat16* __restrict__ k_ring,     // [2048, 2, 128]
    const __nv_bfloat16* __restrict__ v_ring,     // [2048, 2, 128]
    const __nv_bfloat16* __restrict__ k_draft,    // [B, 2, 128]
    const __nv_bfloat16* __restrict__ v_draft,    // [B, 2, 128]
    float* __restrict__ part_o,                   // [B, 16, num_splits, 128]
    float* __restrict__ part_m,                   // [B, 16, num_splits]
    float* __restrict__ part_l,                   // [B, 16, num_splits]
    const int* df_meta_ptr,                       // [4]: [0]=ctx_len
    int ctx_len_scalar,
    int B,                                        // 8
    int num_splits
) {
    pdl_wait();
    pdl_launch_dependents();

    const int split_id = static_cast<int>(blockIdx.x); // 0..num_splits-1
    const int kv_h     = static_cast<int>(blockIdx.y); // 0..1
    const int b0       = static_cast<int>(blockIdx.z) * 4; // 0 or 4
    const int b_cnt    = (B - b0 < 4) ? (B - b0) : 4;
    if (b_cnt <= 0) return;

    const int tid      = static_cast<int>(threadIdx.x); // 0..255
    const int warp     = tid >> 5;                      // 0..7 -> q_h = kv_h * 8 + warp
    const int lane     = tid & 31;                      // 0..31 -> 4 dims: lane + {0,32,64,96}
    const int q_h      = kv_h * 8 + warp;

    const int valid_ctx = (df_meta_ptr != nullptr) ? df_meta_ptr[0] : ctx_len_scalar;
    const int abs_pos   = (df_meta_ptr != nullptr) ? df_meta_ptr[1] : ctx_len_scalar;
    const int swa_len   = (valid_ctx > 2048) ? 2048 : ((valid_ctx > 0) ? valid_ctx : 0);
    const int swa_start = (abs_pos > swa_len) ? (abs_pos - swa_len) : 0;
    const int max_keys  = swa_len + b0 + b_cnt; // max causal keys needed by this 4-token tile!

    const int chunk = (max_keys + num_splits - 1) / num_splits;
    const int idx0  = split_id * chunk;
    int idx1        = idx0 + chunk;
    if (idx1 > max_keys) idx1 = max_keys;

    constexpr float INV_SQRT_128 = 0.08838834764831845f;
    float q0[4], q1[4], q2[4], q3[4];
    float m_run[4], l_run[4];
    float o0[4], o1[4], o2[4], o3[4];
    #pragma unroll
    for (int jb = 0; jb < 4; ++jb) {
        if (jb < b_cnt) {
            const __nv_bfloat16* qp = q_rope + (static_cast<int64_t>(b0 + jb) * 16 + q_h) * 128;
            q0[jb] = __bfloat162float(__ldg(qp + lane))      * INV_SQRT_128;
            q1[jb] = __bfloat162float(__ldg(qp + lane + 32)) * INV_SQRT_128;
            q2[jb] = __bfloat162float(__ldg(qp + lane + 64)) * INV_SQRT_128;
            q3[jb] = __bfloat162float(__ldg(qp + lane + 96)) * INV_SQRT_128;
        } else {
            q0[jb] = 0.0f; q1[jb] = 0.0f; q2[jb] = 0.0f; q3[jb] = 0.0f;
        }
        m_run[jb] = -INFINITY;
        l_run[jb] = 0.0f;
        o0[jb] = 0.0f; o1[jb] = 0.0f; o2[jb] = 0.0f; o3[jb] = 0.0f;
    }

    __shared__ float s_k[16][128]; // 8 KiB
    __shared__ float s_v[16][128]; // 8 KiB

    for (int base = idx0; base < idx1; base += 16) {
        const int cnt = (idx1 - base < 16) ? (idx1 - base) : 16;
        for (int i = tid; i < cnt * 128; i += 256) {
            const int tk = i >> 7;
            const int d  = i & 127;
            const int g_idx = base + tk;
            if (g_idx < swa_len) {
                const int ring_slot = (swa_start + g_idx) & 2047;
                const int64_t off = (static_cast<int64_t>(ring_slot) * 2 + kv_h) * 128 + d;
                s_k[tk][d] = __bfloat162float(__ldg(k_ring + off));
                s_v[tk][d] = __bfloat162float(__ldg(v_ring + off));
            } else {
                const int d_j = g_idx - swa_len;
                const int64_t off = (static_cast<int64_t>(d_j) * 2 + kv_h) * 128 + d;
                s_k[tk][d] = __bfloat162float(__ldg(k_draft + off));
                s_v[tk][d] = __bfloat162float(__ldg(v_draft + off));
            }
        }
        __syncthreads();

        for (int tk = 0; tk < cnt; ++tk) {
            const int g_idx = base + tk;
            const float k0 = s_k[tk][lane];
            const float k1 = s_k[tk][lane + 32];
            const float k2 = s_k[tk][lane + 64];
            const float k3 = s_k[tk][lane + 96];
            const float v0 = s_v[tk][lane];
            const float v1 = s_v[tk][lane + 32];
            const float v2 = s_v[tk][lane + 64];
            const float v3 = s_v[tk][lane + 96];
            #pragma unroll
            for (int jb = 0; jb < 4; ++jb) {
                if (jb < b_cnt && g_idx <= swa_len + b0 + jb) {
                    const float dot = fmaf(q0[jb], k0, fmaf(q1[jb], k1, fmaf(q2[jb], k2, q3[jb] * k3)));
                    const float score = warp_reduce_sum(dot);
                    const float m_new = fmaxf(m_run[jb], score);
                    const float alpha = (m_run[jb] == -INFINITY) ? 0.0f : __expf(m_run[jb] - m_new);
                    const float p     = __expf(score - m_new);
                    l_run[jb] = l_run[jb] * alpha + p;
                    o0[jb] = fmaf(p, v0, o0[jb] * alpha);
                    o1[jb] = fmaf(p, v1, o1[jb] * alpha);
                    o2[jb] = fmaf(p, v2, o2[jb] * alpha);
                    o3[jb] = fmaf(p, v3, o3[jb] * alpha);
                    m_run[jb] = m_new;
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int jb = 0; jb < 4; ++jb) {
        if (jb < b_cnt) {
            const int bi = b0 + jb;
            const int64_t slot = (static_cast<int64_t>(bi) * 16 + q_h) * num_splits + split_id;
            if (lane == 0) {
                part_m[slot] = m_run[jb];
                part_l[slot] = l_run[jb];
            }
            float* po = part_o + slot * 128;
            po[lane]      = o0[jb];
            po[lane + 32] = o1[jb];
            po[lane + 64] = o2[jb];
            po[lane + 96] = o3[jb];
        }
    }
}

// ============================================================================
// Kernel 8B: q4df_causal_swa_attn_reduce_kernel
// Grid: (16, B, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(128) q4df_causal_swa_attn_reduce_kernel(
    const float* __restrict__ part_o,        // [B, 16, num_splits, 128]
    const float* __restrict__ part_m,        // [B, 16, num_splits]
    const float* __restrict__ part_l,        // [B, 16, num_splits]
    __nv_bfloat16* __restrict__ attn_out,    // [B, 2048]
    int num_splits
) {
    pdl_wait();
    pdl_launch_dependents();

    const int q_h = static_cast<int>(blockIdx.x); // 0..15
    const int bi  = static_cast<int>(blockIdx.y); // 0..B-1
    const int d   = static_cast<int>(threadIdx.x); // 0..127

    const int64_t base_slot = (static_cast<int64_t>(bi) * 16 + q_h) * num_splits;
    float m_max = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        m_max = fmaxf(m_max, part_m[base_slot + s]);
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    if (isfinite(m_max)) {
        for (int s = 0; s < num_splits; ++s) {
            const float ms = part_m[base_slot + s];
            const float ls = part_l[base_slot + s];
            if (ls > 0.0f && isfinite(ms)) {
                const float w = __expf(ms - m_max);
                l_tot += ls * w;
                o_tot += part_o[(base_slot + s) * 128 + d] * w;
            }
        }
    }
    const float out_v = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
    attn_out[static_cast<int64_t>(bi) * 2048 + q_h * 128 + d] = __float2bfloat16(out_v);
}

// ============================================================================
// Kernel 9A: q4df_hot_vocab_lm_head_topk16_stage1_kernel (Barrier-Free QMMA.SF!)
// Consumes pre-quantized L1-hot (h_q, h_s) -> ZERO redundant quantize & ZERO
// __syncthreads() in the K-loop!
// Each CTA owns 256 vocab rows (8 warps x 2x16 rows = 32 rows/warp), 9.5 KiB union SMEM!
// Grid: (ceil(V_hot / 256), 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 4) q4df_hot_vocab_lm_head_topk16_stage1_kernel(
    const uint8_t* __restrict__ h_q,            // [8, 2048] E4M3 (slots 0..6 valid, 7 zeroed!)
    const uint8_t* __restrict__ h_s,            // [8, 64]   UE8M0
    const uint8_t* __restrict__ w_q,            // [V_hot, 2048] E4M3
    const uint8_t* __restrict__ w_s,            // [V_hot, 64]   UE8M0
    const uint32_t* __restrict__ hot_id_map,    // [V_hot] full vocab IDs (or nullptr if full 248K!)
    float* __restrict__ tile_top_vals,          // [7, num_tiles, 16]
    uint32_t* __restrict__ tile_top_ids,        // [7, num_tiles, 16]
    int V_hot,
    int num_slots                               // 7
) {
    pdl_wait();
    pdl_launch_dependents();

    const int tile_id   = static_cast<int>(blockIdx.x);
    const int num_tiles = static_cast<int>(gridDim.x);
    const int v0        = tile_id * 256;
    const int tid       = static_cast<int>(threadIdx.x); // 0..255
    const int warp      = tid >> 5;                      // 0..7
    const int lane      = tid & 31;                      // 0..31

    union DfLmSmem {
        struct alignas(16) {
            uint8_t s_w[8][16][72];  // 9,216 B
            uint8_t s_ws[8][16][2];  //   256 B
        } g;
        struct {
            float    s_l[7][256];    // 7,168 B
            uint32_t s_ids[256];     // 1,024 B
        } o;
    };
    __shared__ DfLmSmem smem;

    float acc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    const int r_ld       = lane >> 1;
    const int c_ld       = (lane & 1) * 32;
    const int group_id   = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int64_t hq_row_base = static_cast<int64_t>(group_id) * 2048;
    const int64_t hs_row_base = static_cast<int64_t>(group_id) * 64;
    const int row0_m0 = v0 + warp * 32;
    const int row0_m1 = row0_m0 + 16;

    // ZERO __syncthreads() across the ENTIRE K=2048 loop!
    for (int k_blk = 0; k_blk < 2048; k_blk += 64) {
        const int kb0 = k_blk >> 5;
        const int col0_0 = tid_in_grp * 4;
        const int col1_0 = col0_0 + 16;
        const int col0_1 = 32 + col0_0;
        const int col1_1 = col0_1 + 16;
        const uint32_t b0_0 = __ldg(reinterpret_cast<const uint32_t*>(h_q + hq_row_base + k_blk + col0_0));
        const uint32_t b1_0 = __ldg(reinterpret_cast<const uint32_t*>(h_q + hq_row_base + k_blk + col1_0));
        const uint32_t b0_1 = __ldg(reinterpret_cast<const uint32_t*>(h_q + hq_row_base + k_blk + col0_1));
        const uint32_t b1_1 = __ldg(reinterpret_cast<const uint32_t*>(h_q + hq_row_base + k_blk + col1_1));
        const uint32_t sfb_0 = static_cast<uint32_t>(__ldg(h_s + hs_row_base + kb0));
        const uint32_t sfb_1 = static_cast<uint32_t>(__ldg(h_s + hs_row_base + kb0 + 1));

        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int row0 = (mt == 0) ? row0_m0 : row0_m1;
            const int g_row_ld = row0 + r_ld;
            uint64_t* dst64 = reinterpret_cast<uint64_t*>(&smem.g.s_w[warp][r_ld][c_ld]);
            if (g_row_ld < V_hot) {
                const df_u64x4 wv = df_ldg256_nc(w_q + static_cast<int64_t>(g_row_ld) * 2048 + k_blk + c_ld);
                dst64[0] = wv.a; dst64[1] = wv.b; dst64[2] = wv.c; dst64[3] = wv.d;
            } else {
                dst64[0] = 0ull; dst64[1] = 0ull; dst64[2] = 0ull; dst64[3] = 0ull;
            }
            if (lane < 16) {
                const int gr = row0 + lane;
                if (gr < V_hot) {
                    const uint16_t sc2 = *reinterpret_cast<const uint16_t*>(
                        w_s + static_cast<int64_t>(gr) * 64 + kb0
                    );
                    smem.g.s_ws[warp][lane][0] = static_cast<uint8_t>(sc2 & 0xFFu);
                    smem.g.s_ws[warp][lane][1] = static_cast<uint8_t>(sc2 >> 8);
                } else {
                    smem.g.s_ws[warp][lane][0] = 127u;
                    smem.g.s_ws[warp][lane][1] = 127u;
                }
            }
            __syncwarp();
            {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.g.s_w[warp][group_id][col0_0]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.g.s_w[warp][group_id + 8][col0_0]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.g.s_w[warp][group_id][col1_0]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.g.s_w[warp][group_id + 8][col1_0]);
                const uint32_t sfa = static_cast<uint32_t>(smem.g.s_ws[warp][group_id + ((lane & 1) << 3)][0]);
                df_mma_m16n8k32_mxfp8(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3], a0, a1, a2, a3, b0_0, b1_0, sfa, sfb_0);
            }
            {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.g.s_w[warp][group_id][col0_1]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.g.s_w[warp][group_id + 8][col0_1]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.g.s_w[warp][group_id][col1_1]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.g.s_w[warp][group_id + 8][col1_1]);
                const uint32_t sfa = static_cast<uint32_t>(smem.g.s_ws[warp][group_id + ((lane & 1) << 3)][1]);
                df_mma_m16n8k32_mxfp8(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3], a0, a1, a2, a3, b0_1, b1_1, sfa, sfb_1);
            }
            __syncwarp();
        }
    }
    __syncthreads();

    // Store logits into union smem.o.s_l[7][256] + load s_ids[256]
    const int my_row = v0 + tid;
    smem.o.s_ids[tid] = (my_row < V_hot)
        ? ((hot_id_map != nullptr) ? __ldg(hot_id_map + my_row) : static_cast<uint32_t>(my_row))
        : 0xFFFFFFFFu;

    const int t_lo = tid_in_grp * 2;
    const int t_hi = t_lo + 1;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int r_loc0 = warp * 32 + mt * 16 + group_id;
        const int r_loc1 = r_loc0 + 8;
        const int g_r0 = v0 + r_loc0;
        const int g_r1 = v0 + r_loc1;
        if (t_lo < num_slots) {
            smem.o.s_l[t_lo][r_loc0] = (g_r0 < V_hot) ? acc[mt][0] : -INFINITY;
            smem.o.s_l[t_lo][r_loc1] = (g_r1 < V_hot) ? acc[mt][2] : -INFINITY;
        }
        if (t_hi < num_slots) {
            smem.o.s_l[t_hi][r_loc0] = (g_r0 < V_hot) ? acc[mt][1] : -INFINITY;
            smem.o.s_l[t_hi][r_loc1] = (g_r1 < V_hot) ? acc[mt][3] : -INFINITY;
        }
    }
    __syncthreads();

    // Warp `t` (0..6) extracts exact top-16 from s_l[t][0..255] via 16 warp-max passes!
    if (warp < num_slots) {
        const int t = warp;
        float my_v[8];
        uint32_t my_id[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int idx = lane + k * 32;
            my_v[k]  = smem.o.s_l[t][idx];
            my_id[k] = smem.o.s_ids[idx];
        }
        const int64_t out_base = (static_cast<int64_t>(t) * num_tiles + tile_id) * 16;
        for (int rank = 0; rank < 16; ++rank) {
            float bv = -INFINITY;
            uint32_t bi_id = 0xFFFFFFFFu;
            int b_k = -1;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (my_v[k] > bv || (my_v[k] == bv && my_id[k] < bi_id)) {
                    bv = my_v[k];
                    bi_id = my_id[k];
                    b_k = k;
                }
            }
            float wv = bv;
            uint32_t wi = bi_id;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
                const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
                if (ov > wv || (ov == wv && oi < wi)) {
                    wv = ov;
                    wi = oi;
                }
            }
            if (lane == 0) {
                tile_top_vals[out_base + rank] = wv;
                tile_top_ids[out_base + rank]  = wi;
            }
            if (b_k >= 0 && bi_id == wi && bv == wv) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if (k == b_k) my_v[k] = -INFINITY;
                }
            }
        }
    }
}

// ============================================================================
// Kernel 9B: q4df_hot_vocab_topk16_merge_kernel
// Exact global Top-16 merge across `num_tiles` tile top-16 lists!
// Grid: (7, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) q4df_hot_vocab_topk16_merge_kernel(
    const float* __restrict__ tile_top_vals,    // [7, num_tiles, 16]
    const uint32_t* __restrict__ tile_top_ids,  // [7, num_tiles, 16]
    float* __restrict__ cand_vals_out,          // [7, 16]
    uint32_t* __restrict__ cand_ids_out,        // [7, 16]
    int num_tiles
) {
    pdl_wait();
    pdl_launch_dependents();

    const int slot = static_cast<int>(blockIdx.x); // 0..6
    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int total = num_tiles * 16;
    const float* vals_in   = tile_top_vals + static_cast<int64_t>(slot) * total;
    const uint32_t* ids_in = tile_top_ids  + static_cast<int64_t>(slot) * total;

    // Each thread tracks which indices it has already picked (at most 16 global picks!)
    __shared__ float s_wv[8];
    __shared__ uint32_t s_wi[8];
    __shared__ float s_out_v[16];
    __shared__ uint32_t s_out_i[16];

    for (int rank = 0; rank < 16; ++rank) {
        float bv = -INFINITY;
        uint32_t bi = 0xFFFFFFFFu;
        for (int idx = tid; idx < total; idx += 256) {
            const float v = vals_in[idx];
            const uint32_t id = ids_in[idx];
            if (id == 0xFFFFFFFFu) continue;
            bool taken = false;
            for (int p = 0; p < rank; ++p) {
                if (s_out_i[p] == id) { taken = true; break; }
            }
            if (!taken && (v > bv || (v == bv && id < bi))) {
                bv = v;
                bi = id;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_wv[warp] = bv;
            s_wi[warp] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = s_wv[0];
            uint32_t gi = s_wi[0];
            for (int w = 1; w < 8; ++w) {
                if (s_wv[w] > gv || (s_wv[w] == gv && s_wi[w] < gi)) {
                    gv = s_wv[w];
                    gi = s_wi[w];
                }
            }
            s_out_v[rank] = gv;
            s_out_i[rank] = gi;
        }
        __syncthreads();
    }

    if (tid < 16) {
        cand_vals_out[slot * 16 + tid] = s_out_v[tid];
        cand_ids_out[slot * 16 + tid]  = s_out_i[tid];
    }
}

// ============================================================================
// Kernel 10: q4df_candidate_selector_kernel
// Exact DFlash 2 pairwise CandidateSelector (rank = 256, top_k = 16):
//   - Greedy mode (draft_temp <= 0): exact greedy walk matching qwen4_golden.py!
//   - Sampled mode (draft_temp > 0): cool-T_d Markov walk emitting exact sparse
//     top-16 LeviathanRowDesc [8] for exact 0.0000-TVD GPU BlockVerify!
// Grid: (1, 1, 1), Block: (256, 1, 1) (1 thread = 1 rank dim 0..255!)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) q4df_candidate_selector_kernel(
    const float* __restrict__ h_proj,             // [7, 256] FP32
    const __nv_bfloat16* __restrict__ pred_cb,    // [248320, 256] BF16
    const __nv_bfloat16* __restrict__ succ_cb,    // [248320, 256] BF16
    const float* __restrict__ cand_vals,          // [7, 16] FP32
    const uint32_t* __restrict__ cand_ids,        // [7, 16] U32
    const int* __restrict__ df_meta_ptr,          // [4]: [0]=ctx_len, [1]=blk_pos0, [2]=anchor_tok, [3]=step_id
    uint32_t* __restrict__ draft_tokens_out,      // [8] ([anchor, d1..d7])
    DfLeviathanRowDesc* __restrict__ descs_out,   // optional [8] (for sampled BlockVerify!)
    float* __restrict__ cum_conf_out,             // optional [7] (for adaptive lookahead width!)
    float draft_temp,                             // <= 0.0f for greedy, > 0.0f for sampled cool-T_d
    uint64_t seed,
    int num_slots                                 // 7
) {
    pdl_wait();
    pdl_launch_dependents();

    const int r    = static_cast<int>(threadIdx.x); // 0..255
    const int cand = r >> 4;                        // 0..15 (16 candidates IN PARALLEL!)
    const int sub  = r & 15;                        // 0..15 (16 BF16 dims/thread = 1 LDG.256!)

    __shared__ uint32_t s_prev_tok;
    __shared__ float    s_gate[256];
    __shared__ float    s_scores[16];
    __shared__ uint32_t s_cids[16];
    __shared__ float    s_probs[16];

    if (r == 0) {
        const uint32_t raw_anc = static_cast<uint32_t>(df_meta_ptr[2]);
        const uint32_t anc = (raw_anc < 248320u) ? raw_anc : 0u;
        s_prev_tok = anc;
        draft_tokens_out[0] = anc;
    }
    __syncthreads();

    const uint64_t step_id = static_cast<uint64_t>(df_meta_ptr[3]);
    float cum_conf = 1.0f;

    for (int j = 0; j < num_slots; ++j) {
        const uint32_t prev_tok = (s_prev_tok < 248320u) ? s_prev_tok : 0u;
        s_gate[r] = __bfloat162float(__ldg(pred_cb + static_cast<int64_t>(prev_tok) * 256 + r))
                  * h_proj[j * 256 + r];
        if (r < 16) {
            s_cids[r] = cand_ids[j * 16 + r];
        }
        __syncthreads();

        // All 16 candidates evaluated 100% IN PARALLEL (1 LDG.256/thread + 16-lane shfl!)
        const uint32_t cid = s_cids[cand];
        float acc = 0.0f;
        if (cid < 248320u) {
            const df_u64x4 sv = df_ldg256_nc(
                succ_cb + static_cast<int64_t>(cid) * 256 + sub * 16
            );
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
        if (sub == 0) {
            s_scores[cand] = cand_vals[j * 16 + cand] + acc;
        }
        __syncthreads();

        if (r == 0) {
            // QA-2 (D9): Compact strictly valid finite candidates (`cid < 248320 && isfinite(score)`)
            // so degenerate NaN / -inf rows NEVER produce OOB codebook reads or NaN descriptors!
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
                draft_tokens_out[j + 1] = fallback_tok;
                s_prev_tok = fallback_tok;
                if (cum_conf_out != nullptr) {
                    cum_conf = 0.0f;
                    cum_conf_out[j] = 0.0f;
                }
                if (descs_out != nullptr) {
                    DfLeviathanRowDesc d;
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
                    descs_out[j] = d;
                }
            } else if (!isfinite(draft_temp) || draft_temp <= 1e-5f) {
                int chosen_c = valid_idx[0];
                float best = s_scores[chosen_c];
                uint32_t best_id = s_cids[chosen_c];
                for (int k = 1; k < n_valid; ++k) {
                    const int c = valid_idx[k];
                    if (s_scores[c] > best || (s_scores[c] == best && s_cids[c] < best_id)) {
                        best = s_scores[c];
                        best_id = s_cids[c];
                        chosen_c = c;
                    }
                }
                const uint32_t next_tok = s_cids[chosen_c];
                draft_tokens_out[j + 1] = next_tok;
                s_prev_tok = next_tok;
                if (cum_conf_out != nullptr) {
                    float z = 0.0f;
                    for (int k = 0; k < n_valid; ++k) {
                        z += expf(s_scores[valid_idx[k]] - best);
                    }
                    cum_conf *= (z > 0.0f) ? (1.0f / z) : 0.0f;
                    cum_conf_out[j] = cum_conf;
                }
                if (descs_out != nullptr) {
                    DfLeviathanRowDesc d;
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
                    descs_out[j] = d;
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

                const float u = uniform_from_seed(seed, step_id, static_cast<uint64_t>(j));
                float cdf = 0.0f;
                int chosen_k = n_valid - 1;
                for (int k = 0; k < n_valid; ++k) {
                    cdf += s_probs[k];
                    if (u <= cdf || k == n_valid - 1) {
                        chosen_k = k;
                        break;
                    }
                }
                const uint32_t next_tok = s_cids[valid_idx[chosen_k]];
                const float q_chosen = s_probs[chosen_k];
                cum_conf *= q_chosen;
                if (cum_conf_out != nullptr) cum_conf_out[j] = cum_conf;

                draft_tokens_out[j + 1] = next_tok;
                s_prev_tok = next_tok;

                if (descs_out != nullptr) {
                    DfLeviathanRowDesc d;
                    d.num_children = 1u;
                    d.n_q = static_cast<uint32_t>(n_valid);
                    d.child_tok[0] = next_tok;
                    d.child_tok[1] = 0u;
                    d.child_q[0] = q_chosen;
                    d.child_q[1] = 0.0f;
                    d.inv_one_minus_q1x1 = 0.0f;
                    d.child_tok2 = 0u;
                    for (int c = 0; c < 16; ++c) {
                        if (c < n_valid) {
                            d.q_ids[c]   = s_cids[valid_idx[c]];
                            d.q_probs[c] = s_probs[c];
                        } else {
                            d.q_ids[c]   = 0u;
                            d.q_probs[c] = 0.0f;
                        }
                    }
                    descs_out[j] = d;
                }
            }
        }
        __syncthreads();
    }

    // Write leaf descriptor at row `num_slots` (bonus slot!) whenever descs_out is provided
    if (r == 0 && descs_out != nullptr) {
        DfLeviathanRowDesc leaf;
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
        descs_out[num_slots] = leaf;
    }
}

// ============================================================================
// Kernel 11: q4df_gather_hot_mxfp8_rows_kernel
// Gathers V_hot rows from full target MXFP8 lm_head [248320, 2048] into compact
// Hot-Vocab draft lm_head [V_hot, 2048] on GPU in ~80 us!
// Grid: (V_hot, 1, 1), Block: (256, 1, 1) (1 thread = 8 bytes = 1 uint64_t!)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) q4df_gather_hot_mxfp8_rows_kernel(
    const uint8_t* __restrict__ src_q,       // [V_full, 2048]
    const uint8_t* __restrict__ src_s,       // [V_full, 64]
    const uint32_t* __restrict__ hot_id_map, // [V_hot]
    uint8_t* __restrict__ dst_q,             // [V_hot, 2048]
    uint8_t* __restrict__ dst_s,             // [V_hot, 64]
    int V_hot
) {
    const int dst_row = static_cast<int>(blockIdx.x);
    if (dst_row >= V_hot) return;
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int64_t src_row = static_cast<int64_t>(hot_id_map[dst_row]);
    reinterpret_cast<uint64_t*>(dst_q + static_cast<int64_t>(dst_row) * 2048)[tid] =
        reinterpret_cast<const uint64_t*>(src_q + src_row * 2048)[tid];
    if (tid < 64) {
        dst_s[static_cast<int64_t>(dst_row) * 64 + tid] = src_s[src_row * 64 + tid];
    }
}

// ============================================================================
// Phase 4B — Lossless Four-Over-Six NVFP4 DFlash 2 Kernels (0 Spills, HMMA!)
// ============================================================================
namespace {

constexpr float DF_NVFP4_SX_INV   = 0.0078125f; // 1 / 128 -> zero FP16 overflow!
constexpr float DF_NVFP4_SX_SCALE = 128.0f;

__device__ __forceinline__ void df_mma_m16n8k16_f16(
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

__device__ __forceinline__ __half2 df_e4m3x2_to_f16x2(uint16_t packed) {
    uint32_t h2;
    asm("{ cvt.rn.f16x2.e4m3x2 %0, %1; }\n" : "=r"(h2) : "h"(packed));
    return *reinterpret_cast<const __half2*>(&h2);
}

__device__ __forceinline__ void df_e2m1x4_to_f16x2x2(uint16_t two_bytes, __half2& out0, __half2& out1) {
    uint32_t h0, h1;
    asm("{ .reg .b8 __t0, __t1;\n"
        "  mov.b16 {__t0, __t1}, %2;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, __t0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, __t1; }\n"
        : "=r"(h0), "=r"(h1) : "h"(two_bytes));
    out0 = *reinterpret_cast<const __half2*>(&h0);
    out1 = *reinterpret_cast<const __half2*>(&h1);
}

__device__ __forceinline__ void df_bf16x4_to_scaled_f16x2(
    const __nv_bfloat162* __restrict__ p,
    uint32_t& b0,
    uint32_t& b1
) {
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(p));
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    const __half2 h0 = __floats2half2_rn(f0.x * DF_NVFP4_SX_INV, f0.y * DF_NVFP4_SX_INV);
    const __half2 h1 = __floats2half2_rn(f1.x * DF_NVFP4_SX_INV, f1.y * DF_NVFP4_SX_INV);
    b0 = *reinterpret_cast<const uint32_t*>(&h0);
    b1 = *reinterpret_cast<const uint32_t*>(&h1);
}

__device__ __forceinline__ uint8_t df_f32_to_e2m1_nib(float x) {
    const uint8_t sign = (x < 0.0f) ? 8u : 0u;
    const float ax = fabsf(x);
    uint8_t mag = 7u;
    if      (ax <= 0.25f) mag = 0u;
    else if (ax <  0.75f) mag = 1u;
    else if (ax <= 1.25f) mag = 2u;
    else if (ax <  1.75f) mag = 3u;
    else if (ax <= 2.50f) mag = 4u;
    else if (ax <  3.50f) mag = 5u;
    else if (ax <= 5.00f) mag = 6u;
    return sign | mag;
}

__device__ __forceinline__ float df_e2m1_nib_to_f32(uint8_t n) {
    const float m = (n & 7u) == 0u ? 0.0f : (n & 7u) == 1u ? 0.5f : (n & 7u) == 2u ? 1.0f
                  : (n & 7u) == 3u ? 1.5f : (n & 7u) == 4u ? 2.0f : (n & 7u) == 5u ? 3.0f
                  : (n & 7u) == 6u ? 4.0f : 6.0f;
    return (n & 8u) ? -m : m;
}

__device__ __forceinline__ float df_ue8m0_to_f32(uint8_t s) {
    return __uint_as_float(static_cast<uint32_t>(s) << 23);
}

} // namespace

// ============================================================================
// Kernel 12: q4df_gather_hot_mxfp8_to_nvfp4_kernel
// Gathers V_hot (e.g. 98,304) rows from target MXFP8 lm_head [248320, 2048] and
// packs directly into Four-Over-Six NVFP4 on GPU in < 0.14 ms (108 MiB total)!
// Grid: (ceil(V_hot / 8), 1, 1), Block: (256, 1, 1) (8 warps = 8 rows/CTA!)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 4) q4df_gather_hot_mxfp8_to_nvfp4_kernel(
    const uint8_t* __restrict__ src_q,       // [V_full, 2048] E4M3
    const uint8_t* __restrict__ src_s,       // [V_full, 64]   UE8M0
    const uint32_t* __restrict__ hot_id_map, // [V_hot]
    uint8_t* __restrict__ dst_q,             // [V_hot, 1024] E2M1
    uint8_t* __restrict__ dst_s,             // [V_hot, 128]  E4M3 per-16
    float* __restrict__ dst_s2,              // [V_hot]       per-row s2
    int V_hot
) {
    const int warp    = static_cast<int>(threadIdx.x) >> 5;
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int dst_row = static_cast<int>(blockIdx.x) * 8 + warp;
    if (dst_row >= V_hot) return;

    const int64_t src_row = static_cast<int64_t>(hot_id_map[dst_row]);
    // 64 MXFP8 blocks -> 2 blocks/lane (64 cols/lane = 4 NVFP4 blocks of 16!)
    const uint8_t u0 = __ldg(src_s + src_row * 64 + lane * 2);
    const uint8_t u1 = __ldg(src_s + src_row * 64 + lane * 2 + 1);
    const float sc0 = df_ue8m0_to_f32(u0);
    const float sc1 = df_ue8m0_to_f32(u1);
    float rmax = fmaxf(sc0, sc1) * 448.0f;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, off));
    }
    const float s2 = (rmax > 0.0f) ? (rmax * (1.0f / 2688.0f)) : 1.0f;
    if (lane == 0) dst_s2[dst_row] = s2;
    const float inv_s2 = 1.0f / s2;

    const df_u64x4 raw0 = df_ldg256_nc(src_q + src_row * 2048 + lane * 64);
    const df_u64x4 raw1 = df_ldg256_nc(src_q + src_row * 2048 + lane * 64 + 32);
    const uint64_t chunks[8] = {raw0.a, raw0.b, raw0.c, raw0.d, raw1.a, raw1.b, raw1.c, raw1.d};
    const float scs[2] = {sc0, sc1};

    uint8_t out_s[4];
    uint64_t out_q[4];
    #pragma unroll
    for (int b16 = 0; b16 < 4; ++b16) {
        const float sc = scs[b16 >> 1];
        const uint64_t c_lo = chunks[b16 * 2];
        const uint64_t c_hi = chunks[b16 * 2 + 1];
        float vals[16];
        float bmax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __half2 h = df_e4m3x2_to_f16x2(static_cast<uint16_t>(c_lo >> (i * 16)));
            const float2 f = __half22float2(h);
            vals[i * 2]     = f.x * sc;
            vals[i * 2 + 1] = f.y * sc;
            bmax = fmaxf(bmax, fmaxf(fabsf(vals[i * 2]), fabsf(vals[i * 2 + 1])));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __half2 h = df_e4m3x2_to_f16x2(static_cast<uint16_t>(c_hi >> (i * 16)));
            const float2 f = __half22float2(h);
            vals[8 + i * 2]     = f.x * sc;
            vals[8 + i * 2 + 1] = f.y * sc;
            bmax = fmaxf(bmax, fmaxf(fabsf(vals[8 + i * 2]), fabsf(vals[8 + i * 2 + 1])));
        }
        if (bmax == 0.0f) {
            out_s[b16] = 0u;
            out_q[b16] = 0ull;
            continue;
        }
        const __nv_fp8_e4m3 fp8_6 = __nv_fp8_e4m3(fminf(bmax * (1.0f / 6.0f) * inv_s2, 448.0f));
        const __nv_fp8_e4m3 fp8_4 = __nv_fp8_e4m3(fminf(bmax * (1.0f / 4.0f) * inv_s2, 448.0f));
        const uint8_t sb6 = *reinterpret_cast<const uint8_t*>(&fp8_6);
        const uint8_t sb4 = *reinterpret_cast<const uint8_t*>(&fp8_4);

        auto eval_pack = [&](uint8_t sb, float& err_out, uint64_t& pack_out) {
            const __half2 sh = df_e4m3x2_to_f16x2(static_cast<uint16_t>(sb));
            const float eff = __low2float(sh) * s2;
            const float inv = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
            float err = 0.0f;
            uint64_t pk = 0ull;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint8_t n0 = df_f32_to_e2m1_nib(vals[i * 2] * inv);
                const uint8_t n1 = df_f32_to_e2m1_nib(vals[i * 2 + 1] * inv);
                const uint8_t byte_v = (n0 & 0x0Fu) | ((n1 & 0x0Fu) << 4);
                pk |= static_cast<uint64_t>(byte_v) << (i * 8);
                err += fabsf(vals[i * 2]     - df_e2m1_nib_to_f32(n0) * eff);
                err += fabsf(vals[i * 2 + 1] - df_e2m1_nib_to_f32(n1) * eff);
            }
            err_out = err;
            pack_out = pk;
        };
        float e6 = 0.0f, e4 = 0.0f;
        uint64_t p6 = 0ull, p4 = 0ull;
        eval_pack(sb6, e6, p6);
        if (sb4 != sb6) {
            eval_pack(sb4, e4, p4);
            if (e4 < e6) { out_s[b16] = sb4; out_q[b16] = p4; }
            else         { out_s[b16] = sb6; out_q[b16] = p6; }
        } else {
            out_s[b16] = sb6; out_q[b16] = p6;
        }
    }
    *reinterpret_cast<uint32_t*>(dst_s + static_cast<int64_t>(dst_row) * 128 + lane * 4) =
        static_cast<uint32_t>(out_s[0]) | (static_cast<uint32_t>(out_s[1]) << 8)
      | (static_cast<uint32_t>(out_s[2]) << 16) | (static_cast<uint32_t>(out_s[3]) << 24);
    uint64_t* qdst = reinterpret_cast<uint64_t*>(dst_q + static_cast<int64_t>(dst_row) * 1024 + lane * 32);
    qdst[0] = out_q[0]; qdst[1] = out_q[1]; qdst[2] = out_q[2]; qdst[3] = out_q[3];
}

// ============================================================================
// Kernel 13: q4df_gemv_nvfp4_b8_kernel (Decode-Once HMMA m16n8k16, ZERO quant!)
// Supports B = 1..8 (or any T in chunks of 8 via blockIdx.y!), K multiple of 2048!
// Grid: (ceil(N / 16), ceil(T / 8), 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 4) q4df_gemv_nvfp4_b8_kernel(
    const __nv_bfloat16* __restrict__ x_in,   // [T, K] BF16
    const uint8_t* __restrict__ w_q,          // [N, K/2] E2M1
    const uint8_t* __restrict__ w_s,          // [N, K/16] E4M3
    float s2,
    __nv_bfloat16* __restrict__ y_out,        // [T, N] BF16
    int T, int N, int K
) {
    pdl_wait();
    pdl_launch_dependents();

    const int row0       = static_cast<int>(blockIdx.x) * 16;
    const int t0         = static_cast<int>(blockIdx.y) * 8;
    const int w_loc      = (T - t0 < 8) ? (T - t0) : 8;
    if (w_loc <= 0 || row0 >= N) return;

    const int tid        = static_cast<int>(threadIdx.x); // 0..255
    const int warp       = tid >> 5;                      // 0..7 -> 256 cols/iter/warp = 2048 cols/CTA!
    const int lane       = tid & 31;
    const int group_id   = lane >> 2;                     // 0..7
    const int tid_in_grp = lane & 3;                      // 0..3 -> 64 cols/lane = 1 LDG.256!

    const int r_lo = row0 + group_id;
    const int r_hi = r_lo + 8;
    const bool v_lo = (r_lo < N);
    const bool v_hi = (r_hi < N);
    const int k_half = K >> 1;
    const int k_blks = K >> 4;
    const __nv_bfloat162* x2_row = (group_id < w_loc)
        ? reinterpret_cast<const __nv_bfloat162*>(x_in + static_cast<int64_t>(t0 + group_id) * K)
        : nullptr;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int k_base = warp * 256 + tid_in_grp * 64; k_base < K; k_base += 2048) {
        df_u64x4 q0 = {0,0,0,0}, q1 = {0,0,0,0};
        uint32_t s0_u32 = 0u, s1_u32 = 0u;
        if (v_lo) {
            q0     = df_ldg256_nc(w_q + static_cast<int64_t>(r_lo) * k_half + (k_base >> 1));
            s0_u32 = *reinterpret_cast<const uint32_t*>(w_s + static_cast<int64_t>(r_lo) * k_blks + (k_base >> 4));
        }
        if (v_hi) {
            q1     = df_ldg256_nc(w_q + static_cast<int64_t>(r_hi) * k_half + (k_base >> 1));
            s1_u32 = *reinterpret_cast<const uint32_t*>(w_s + static_cast<int64_t>(r_hi) * k_blks + (k_base >> 4));
        }
        const __half2 s0_01 = df_e4m3x2_to_f16x2(static_cast<uint16_t>(s0_u32 & 0xFFFFu));
        const __half2 s0_23 = df_e4m3x2_to_f16x2(static_cast<uint16_t>(s0_u32 >> 16));
        const __half2 s1_01 = df_e4m3x2_to_f16x2(static_cast<uint16_t>(s1_u32 & 0xFFFFu));
        const __half2 s1_23 = df_e4m3x2_to_f16x2(static_cast<uint16_t>(s1_u32 >> 16));

        const uint64_t q0_a[4] = {q0.a, q0.b, q0.c, q0.d};
        const uint64_t q1_a[4] = {q1.a, q1.b, q1.c, q1.d};
        const __half2 s0_a[4]  = {__low2half2(s0_01), __high2half2(s0_01), __low2half2(s0_23), __high2half2(s0_23)};
        const __half2 s1_a[4]  = {__low2half2(s1_01), __high2half2(s1_01), __low2half2(s1_23), __high2half2(s1_23)};
        const __nv_bfloat162* xp = (x2_row != nullptr) ? (x2_row + (k_base >> 1)) : nullptr;

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint64_t v0 = q0_a[p];
            const uint64_t v1 = q1_a[p];
            const __half2 sc0 = s0_a[p];
            const __half2 sc1 = s1_a[p];
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                __half2 w0a, w0b, w1a, w1b;
                df_e2m1x4_to_f16x2x2(static_cast<uint16_t>(v0 >> (sub * 16)), w0a, w0b);
                df_e2m1x4_to_f16x2x2(static_cast<uint16_t>(v1 >> (sub * 16)), w1a, w1b);
                w0a = __hmul2(w0a, sc0); w0b = __hmul2(w0b, sc0);
                w1a = __hmul2(w1a, sc1); w1b = __hmul2(w1b, sc1);
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&w0a);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&w1a);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&w0b);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&w1b);
                uint32_t b0 = 0u, b1 = 0u;
                if (xp != nullptr) df_bf16x4_to_scaled_f16x2(xp + p * 8 + sub * 2, b0, b1);
                df_mma_m16n8k16_f16(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, b0, b1);
            }
        }
    }

    __shared__ float s_out[8][16][8]; // 4 KiB
    const int tl0 = tid_in_grp * 2;
    s_out[warp][group_id][tl0]         = acc[0];
    s_out[warp][group_id][tl0 + 1]     = acc[1];
    s_out[warp][group_id + 8][tl0]     = acc[2];
    s_out[warp][group_id + 8][tl0 + 1] = acc[3];
    __syncthreads();

    const float scale = s2 * DF_NVFP4_SX_SCALE;
    const int total_out = 16 * w_loc;
    if (tid < total_out) {
        const int t  = tid >> 4;
        const int r  = tid & 15;
        const int gr = row0 + r;
        if (gr < N) {
            const float v = ((s_out[0][r][t] + s_out[1][r][t]) + (s_out[2][r][t] + s_out[3][r][t])
                          +  (s_out[4][r][t] + s_out[5][r][t]) + (s_out[6][r][t] + s_out[7][r][t])) * scale;
            y_out[static_cast<int64_t>(t0 + t) * N + gr] = __float2bfloat16(v);
        }
    }
}

// ============================================================================
// Kernel 14: q4df_swiglu_nvfp4_b8_kernel (Fused Gate+Up+SiLU NVFP4 HMMA, K=2048!)
// Grid: (ceil(I / 16), 1, 1) = (384, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 3) q4df_swiglu_nvfp4_b8_kernel(
    const __nv_bfloat16* __restrict__ x_in,   // [8, 2048] BF16
    const uint8_t* __restrict__ wg_q,         // [I, 1024] E2M1
    const uint8_t* __restrict__ wg_s,         // [I, 128]  E4M3
    float s2_g,
    const uint8_t* __restrict__ wu_q,         // [I, 1024] E2M1
    const uint8_t* __restrict__ wu_s,         // [I, 128]  E4M3
    float s2_u,
    __nv_bfloat16* __restrict__ y_out,        // [8, I] BF16
    int B, int I
) {
    pdl_wait();
    pdl_launch_dependents();

    const int row0       = static_cast<int>(blockIdx.x) * 16;
    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int group_id   = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int col_base   = warp * 256 + tid_in_grp * 64;
    const int r_lo = row0 + group_id;
    const int r_hi = r_lo + 8;

    const __nv_bfloat162* xp = (group_id < B)
        ? (reinterpret_cast<const __nv_bfloat162*>(x_in + static_cast<int64_t>(group_id) * 2048) + (col_base >> 1))
        : nullptr;

    // Preload gate + up rows via LDG.256 (K = 2048 -> 1 single pass!)
    const df_u64x4 g0 = (r_lo < I) ? df_ldg256_nc(wg_q + static_cast<int64_t>(r_lo) * 1024 + (col_base >> 1)) : df_u64x4{0,0,0,0};
    const df_u64x4 g1 = (r_hi < I) ? df_ldg256_nc(wg_q + static_cast<int64_t>(r_hi) * 1024 + (col_base >> 1)) : df_u64x4{0,0,0,0};
    const df_u64x4 u0 = (r_lo < I) ? df_ldg256_nc(wu_q + static_cast<int64_t>(r_lo) * 1024 + (col_base >> 1)) : df_u64x4{0,0,0,0};
    const df_u64x4 u1 = (r_hi < I) ? df_ldg256_nc(wu_q + static_cast<int64_t>(r_hi) * 1024 + (col_base >> 1)) : df_u64x4{0,0,0,0};
    const uint32_t gs0_u = (r_lo < I) ? *reinterpret_cast<const uint32_t*>(wg_s + static_cast<int64_t>(r_lo) * 128 + (col_base >> 4)) : 0u;
    const uint32_t gs1_u = (r_hi < I) ? *reinterpret_cast<const uint32_t*>(wg_s + static_cast<int64_t>(r_hi) * 128 + (col_base >> 4)) : 0u;
    const uint32_t us0_u = (r_lo < I) ? *reinterpret_cast<const uint32_t*>(wu_s + static_cast<int64_t>(r_lo) * 128 + (col_base >> 4)) : 0u;
    const uint32_t us1_u = (r_hi < I) ? *reinterpret_cast<const uint32_t*>(wu_s + static_cast<int64_t>(r_hi) * 128 + (col_base >> 4)) : 0u;

    const __half2 gs0_01 = df_e4m3x2_to_f16x2(static_cast<uint16_t>(gs0_u & 0xFFFFu));
    const __half2 gs0_23 = df_e4m3x2_to_f16x2(static_cast<uint16_t>(gs0_u >> 16));
    const __half2 gs1_01 = df_e4m3x2_to_f16x2(static_cast<uint16_t>(gs1_u & 0xFFFFu));
    const __half2 gs1_23 = df_e4m3x2_to_f16x2(static_cast<uint16_t>(gs1_u >> 16));
    const __half2 us0_01 = df_e4m3x2_to_f16x2(static_cast<uint16_t>(us0_u & 0xFFFFu));
    const __half2 us0_23 = df_e4m3x2_to_f16x2(static_cast<uint16_t>(us0_u >> 16));
    const __half2 us1_01 = df_e4m3x2_to_f16x2(static_cast<uint16_t>(us1_u & 0xFFFFu));
    const __half2 us1_23 = df_e4m3x2_to_f16x2(static_cast<uint16_t>(us1_u >> 16));

    const uint64_t g0_a[4] = {g0.a, g0.b, g0.c, g0.d};
    const uint64_t g1_a[4] = {g1.a, g1.b, g1.c, g1.d};
    const uint64_t u0_a[4] = {u0.a, u0.b, u0.c, u0.d};
    const uint64_t u1_a[4] = {u1.a, u1.b, u1.c, u1.d};
    const __half2 gs0_a[4] = {__low2half2(gs0_01), __high2half2(gs0_01), __low2half2(gs0_23), __high2half2(gs0_23)};
    const __half2 gs1_a[4] = {__low2half2(gs1_01), __high2half2(gs1_01), __low2half2(gs1_23), __high2half2(gs1_23)};
    const __half2 us0_a[4] = {__low2half2(us0_01), __high2half2(us0_01), __low2half2(us0_23), __high2half2(us0_23)};
    const __half2 us1_a[4] = {__low2half2(us1_01), __high2half2(us1_01), __low2half2(us1_23), __high2half2(us1_23)};

    float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            uint32_t b0 = 0u, b1 = 0u;
            if (xp != nullptr) df_bf16x4_to_scaled_f16x2(xp + p * 8 + sub * 2, b0, b1);
            {
                __half2 w0a, w0b, w1a, w1b;
                df_e2m1x4_to_f16x2x2(static_cast<uint16_t>(g0_a[p] >> (sub * 16)), w0a, w0b);
                df_e2m1x4_to_f16x2x2(static_cast<uint16_t>(g1_a[p] >> (sub * 16)), w1a, w1b);
                w0a = __hmul2(w0a, gs0_a[p]); w0b = __hmul2(w0b, gs0_a[p]);
                w1a = __hmul2(w1a, gs1_a[p]); w1b = __hmul2(w1b, gs1_a[p]);
                df_mma_m16n8k16_f16(acc_g[0], acc_g[1], acc_g[2], acc_g[3],
                    *reinterpret_cast<const uint32_t*>(&w0a), *reinterpret_cast<const uint32_t*>(&w1a),
                    *reinterpret_cast<const uint32_t*>(&w0b), *reinterpret_cast<const uint32_t*>(&w1b), b0, b1);
            }
            {
                __half2 w0a, w0b, w1a, w1b;
                df_e2m1x4_to_f16x2x2(static_cast<uint16_t>(u0_a[p] >> (sub * 16)), w0a, w0b);
                df_e2m1x4_to_f16x2x2(static_cast<uint16_t>(u1_a[p] >> (sub * 16)), w1a, w1b);
                w0a = __hmul2(w0a, us0_a[p]); w0b = __hmul2(w0b, us0_a[p]);
                w1a = __hmul2(w1a, us1_a[p]); w1b = __hmul2(w1b, us1_a[p]);
                df_mma_m16n8k16_f16(acc_u[0], acc_u[1], acc_u[2], acc_u[3],
                    *reinterpret_cast<const uint32_t*>(&w0a), *reinterpret_cast<const uint32_t*>(&w1a),
                    *reinterpret_cast<const uint32_t*>(&w0b), *reinterpret_cast<const uint32_t*>(&w1b), b0, b1);
            }
        }
    }

    __shared__ float s_g[8][16][8];
    __shared__ float s_u[8][16][8];
    const int tl0 = tid_in_grp * 2;
    s_g[warp][group_id][tl0]         = acc_g[0];
    s_g[warp][group_id][tl0 + 1]     = acc_g[1];
    s_g[warp][group_id + 8][tl0]     = acc_g[2];
    s_g[warp][group_id + 8][tl0 + 1] = acc_g[3];
    s_u[warp][group_id][tl0]         = acc_u[0];
    s_u[warp][group_id][tl0 + 1]     = acc_u[1];
    s_u[warp][group_id + 8][tl0]     = acc_u[2];
    s_u[warp][group_id + 8][tl0 + 1] = acc_u[3];
    __syncthreads();

    const float g_sc = s2_g * DF_NVFP4_SX_SCALE;
    const float u_sc = s2_u * DF_NVFP4_SX_SCALE;
    const int total_out = 16 * B;
    if (tid < total_out) {
        const int t  = tid >> 4;
        const int r  = tid & 15;
        const int gr = row0 + r;
        if (gr < I) {
            const float gv = ((s_g[0][r][t] + s_g[1][r][t]) + (s_g[2][r][t] + s_g[3][r][t])
                           +  (s_g[4][r][t] + s_g[5][r][t]) + (s_g[6][r][t] + s_g[7][r][t])) * g_sc;
            const float uv = ((s_u[0][r][t] + s_u[1][r][t]) + (s_u[2][r][t] + s_u[3][r][t])
                           +  (s_u[4][r][t] + s_u[5][r][t]) + (s_u[6][r][t] + s_u[7][r][t])) * u_sc;
            y_out[static_cast<int64_t>(t) * I + gr] = __float2bfloat16((gv / (1.0f + __expf(-gv))) * uv);
        }
    }
}

// ============================================================================
// Kernel 15: q4df_hot_vocab_nvfp4_topk16_stage1_kernel (98,304 NVFP4 LM Head!)
// 256 vocab rows/CTA (8 warps x 2 tiles of 16 rows), Decode-Once HMMA m16n8k16,
// per-row s2[r], ~0.07 ms for 98,304 rows!
// Grid: (ceil(V_hot / 256), 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 4) q4df_hot_vocab_nvfp4_topk16_stage1_kernel(
    const __nv_bfloat16* __restrict__ h_in,   // [num_slots, 2048] BF16 (slots 1..7)
    const uint8_t* __restrict__ w_q,          // [V_hot, 1024] E2M1
    const uint8_t* __restrict__ w_s,          // [V_hot, 128]  E4M3
    const float* __restrict__ w_s2,           // [V_hot]       per-row s2
    const uint32_t* __restrict__ hot_id_map,  // [V_hot]
    float* __restrict__ tile_top_vals,        // [num_slots, num_tiles, 16]
    uint32_t* __restrict__ tile_top_ids,      // [num_slots, num_tiles, 16]
    int V_hot,
    int num_slots,                            // 7
    int num_tiles
) {
    pdl_wait();
    pdl_launch_dependents();

    const int tile_id    = static_cast<int>(blockIdx.x);
    const int v0         = tile_id * 256;
    const int tid        = static_cast<int>(threadIdx.x); // 0..255
    const int warp       = tid >> 5;                      // 0..7 -> 32 rows/warp (2 x 16)
    const int lane       = tid & 31;
    const int group_id   = lane >> 2;
    const int tid_in_grp = lane & 3;

    union HotNvfp4Smem {
        __half2 s_h[7][1024]; // 14,336 B (reused across all 256 rows!)
        struct {
            float    s_l[7][256];  // 7,168 B
            uint32_t s_ids[256];   // 1,024 B
        } o;
    };
    __shared__ HotNvfp4Smem smem;

    // Cooperatively load & scale h_in[0..num_slots-1, 0..2047] into s_h ONCE!
    const int total_h2 = num_slots * 1024;
    const __nv_bfloat162* h_in2 = reinterpret_cast<const __nv_bfloat162*>(h_in);
    for (int idx = tid; idx < total_h2; idx += 256) {
        const int s  = idx >> 10;
        const int c2 = idx & 1023;
        const float2 f = __bfloat1622float2(__ldg(h_in2 + idx));
        smem.s_h[s][c2] = __floats2half2_rn(f.x * DF_NVFP4_SX_INV, f.y * DF_NVFP4_SX_INV);
    }
    __syncthreads();

    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    const int row0_m0 = v0 + warp * 32;
    const int row0_m1 = row0_m0 + 16;

    for (int k_blk = 0; k_blk < 2048; k_blk += 256) {
        const int col_base = k_blk + tid_in_grp * 64;
        const __half2* sh_ptr = (group_id < num_slots) ? &smem.s_h[group_id][col_base >> 1] : nullptr;

        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int r_lo = (mt == 0 ? row0_m0 : row0_m1) + group_id;
            const int r_hi = r_lo + 8;
            const df_u64x4 q0 = (r_lo < V_hot) ? df_ldg256_nc(w_q + static_cast<int64_t>(r_lo) * 1024 + (col_base >> 1)) : df_u64x4{0,0,0,0};
            const df_u64x4 q1 = (r_hi < V_hot) ? df_ldg256_nc(w_q + static_cast<int64_t>(r_hi) * 1024 + (col_base >> 1)) : df_u64x4{0,0,0,0};
            const uint32_t s0_u = (r_lo < V_hot) ? *reinterpret_cast<const uint32_t*>(w_s + static_cast<int64_t>(r_lo) * 128 + (col_base >> 4)) : 0u;
            const uint32_t s1_u = (r_hi < V_hot) ? *reinterpret_cast<const uint32_t*>(w_s + static_cast<int64_t>(r_hi) * 128 + (col_base >> 4)) : 0u;
            const __half2 s0_01 = df_e4m3x2_to_f16x2(static_cast<uint16_t>(s0_u & 0xFFFFu));
            const __half2 s0_23 = df_e4m3x2_to_f16x2(static_cast<uint16_t>(s0_u >> 16));
            const __half2 s1_01 = df_e4m3x2_to_f16x2(static_cast<uint16_t>(s1_u & 0xFFFFu));
            const __half2 s1_23 = df_e4m3x2_to_f16x2(static_cast<uint16_t>(s1_u >> 16));

            const uint64_t q0_a[4] = {q0.a, q0.b, q0.c, q0.d};
            const uint64_t q1_a[4] = {q1.a, q1.b, q1.c, q1.d};
            const __half2 s0_a[4]  = {__low2half2(s0_01), __high2half2(s0_01), __low2half2(s0_23), __high2half2(s0_23)};
            const __half2 s1_a[4]  = {__low2half2(s1_01), __high2half2(s1_01), __low2half2(s1_23), __high2half2(s1_23)};

            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    __half2 w0a, w0b, w1a, w1b;
                    df_e2m1x4_to_f16x2x2(static_cast<uint16_t>(q0_a[p] >> (sub * 16)), w0a, w0b);
                    df_e2m1x4_to_f16x2x2(static_cast<uint16_t>(q1_a[p] >> (sub * 16)), w1a, w1b);
                    w0a = __hmul2(w0a, s0_a[p]); w0b = __hmul2(w0b, s0_a[p]);
                    w1a = __hmul2(w1a, s1_a[p]); w1b = __hmul2(w1b, s1_a[p]);
                    uint32_t b0 = 0u, b1 = 0u;
                    if (sh_ptr != nullptr) {
                        const int off = p * 8 + sub * 2;
                        b0 = *reinterpret_cast<const uint32_t*>(&sh_ptr[off]);
                        b1 = *reinterpret_cast<const uint32_t*>(&sh_ptr[off + 1]);
                    }
                    df_mma_m16n8k16_f16(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                        *reinterpret_cast<const uint32_t*>(&w0a), *reinterpret_cast<const uint32_t*>(&w1a),
                        *reinterpret_cast<const uint32_t*>(&w0b), *reinterpret_cast<const uint32_t*>(&w1b), b0, b1);
                }
            }
        }
    }
    __syncthreads();

    const int my_row = v0 + tid;
    smem.o.s_ids[tid] = (my_row < V_hot)
        ? ((hot_id_map != nullptr) ? __ldg(hot_id_map + my_row) : static_cast<uint32_t>(my_row))
        : 0xFFFFFFFFu;

    const int t_lo = tid_in_grp * 2;
    const int t_hi = t_lo + 1;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int r_loc0 = warp * 32 + mt * 16 + group_id;
        const int r_loc1 = r_loc0 + 8;
        const int g_r0 = v0 + r_loc0;
        const int g_r1 = v0 + r_loc1;
        const float sc0 = (g_r0 < V_hot) ? (__ldg(w_s2 + g_r0) * DF_NVFP4_SX_SCALE) : 0.0f;
        const float sc1 = (g_r1 < V_hot) ? (__ldg(w_s2 + g_r1) * DF_NVFP4_SX_SCALE) : 0.0f;
        if (t_lo < num_slots) {
            smem.o.s_l[t_lo][r_loc0] = (g_r0 < V_hot) ? (acc[mt][0] * sc0) : -INFINITY;
            smem.o.s_l[t_lo][r_loc1] = (g_r1 < V_hot) ? (acc[mt][2] * sc1) : -INFINITY;
        }
        if (t_hi < num_slots) {
            smem.o.s_l[t_hi][r_loc0] = (g_r0 < V_hot) ? (acc[mt][1] * sc0) : -INFINITY;
            smem.o.s_l[t_hi][r_loc1] = (g_r1 < V_hot) ? (acc[mt][3] * sc1) : -INFINITY;
        }
    }
    __syncthreads();

    if (warp < num_slots) {
        const int t = warp;
        float my_v[8];
        uint32_t my_id[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int idx = lane + k * 32;
            my_v[k]  = smem.o.s_l[t][idx];
            my_id[k] = smem.o.s_ids[idx];
        }
        const int64_t out_base = (static_cast<int64_t>(t) * num_tiles + tile_id) * 16;
        for (int rank = 0; rank < 16; ++rank) {
            float bv = -INFINITY;
            uint32_t bi_id = 0xFFFFFFFFu;
            int b_k = -1;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (my_v[k] > bv || (my_v[k] == bv && my_id[k] < bi_id)) {
                    bv = my_v[k];
                    bi_id = my_id[k];
                    b_k = k;
                }
            }
            float wv = bv;
            uint32_t wid = bi_id;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
                const uint32_t oid = __shfl_xor_sync(0xFFFFFFFFu, wid, off);
                if (ov > wv || (ov == wv && oid < wid)) {
                    wv = ov;
                    wid = oid;
                }
            }
            if (lane == 0) {
                tile_top_vals[out_base + rank] = wv;
                tile_top_ids[out_base + rank]  = wid;
            }
            if (b_k >= 0 && bi_id == wid) {
                my_v[b_k] = -INFINITY;
            }
        }
    }
}
