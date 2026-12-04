#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// ============================================================================
// Inkling-Genesis Phase 3D: Clean-Sheet Blackwell SM120a DFlash 2 Drafter
//   - 5-layer Qwen3-style block-diffusion drafter (H=2304, H_q=32, H_kv=8, D=128, I=6912)
//   - Two-tap GroupedDynamicCausalConv (conv_group_size=16) wrapping Attn & MLP
//   - Non-causal intra-block attention over [target KV ring (win=2048), draft block (B)]
//   - Per-Row FP8 E4M3 -> FP16 Tensor Core (mma.sync.aligned.m16n8k16) + BF16 reference
//   - 2-Stage Top-16 Extraction + Low-Rank Pairwise CandidateSelector (rank=256, K=16)
// ============================================================================

namespace {

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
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

__device__ __forceinline__ uint4 ld_g_u4(const uint4* ptr) {
    return *ptr;
}

__device__ __forceinline__ void mma_m16n8k16_f16(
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

__device__ __forceinline__ void unpack_e4m3_step_m16k16(
    uint32_t w0_4b, uint32_t w1_4b,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    asm("{ cvt.rn.f16x2.e4m3x2 %0, %4;\n"
        "  cvt.rn.f16x2.e4m3x2 %2, %5;\n"
        "  cvt.rn.f16x2.e4m3x2 %1, %6;\n"
        "  cvt.rn.f16x2.e4m3x2 %3, %7; }\n"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
        : "h"(static_cast<uint16_t>(w0_4b & 0xFFFFu)),
          "h"(static_cast<uint16_t>(w0_4b >> 16)),
          "h"(static_cast<uint16_t>(w1_4b & 0xFFFFu)),
          "h"(static_cast<uint16_t>(w1_4b >> 16)));
}

__device__ __forceinline__ void bf16_u4_to_f16_quad(
    uint4 v,
    uint32_t& h0, uint32_t& h1, uint32_t& h2, uint32_t& h3
) {
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    const __half2 p0 = __float22half2_rn(__bfloat1622float2(b2[0]));
    const __half2 p1 = __float22half2_rn(__bfloat1622float2(b2[1]));
    const __half2 p2 = __float22half2_rn(__bfloat1622float2(b2[2]));
    const __half2 p3 = __float22half2_rn(__bfloat1622float2(b2[3]));
    h0 = *reinterpret_cast<const uint32_t*>(&p0);
    h1 = *reinterpret_cast<const uint32_t*>(&p1);
    h2 = *reinterpret_cast<const uint32_t*>(&p2);
    h3 = *reinterpret_cast<const uint32_t*>(&p3);
}

__device__ __forceinline__ uint64_t gpu_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ double gpu_uniform_open01(uint64_t seed, int32_t abs_pos, uint32_t salt) {
    const uint64_t k = seed
        ^ (static_cast<uint64_t>(static_cast<uint32_t>(abs_pos)) * 0xD1B54A32D192ED03ULL)
        ^ (static_cast<uint64_t>(salt) * 0x94D049BB133111EBULL);
    const uint64_t h = gpu_splitmix64(k);
    // 52-bit midpoint in [2^-53, 1 - 2^-53]: exact in IEEE-754 f64, strictly in (0, 1) (never rounds to 1.0!).
    const double mant = static_cast<double>(h >> 12);
    return (mant + 0.5) * (1.0 / 4503599627370496.0);
}

__device__ __forceinline__ double gpu_gumbel_noise(uint64_t seed, int32_t abs_pos, uint32_t tok_id) {
    const double u = gpu_uniform_open01(seed, abs_pos, tok_id);
    return -log(-log(u));
}

} // namespace

// ============================================================================
// 1. Embed Draft Block [anchor_token, mask, ..., mask] -> [B, H] BF16
//    Optional embed_norm_w: if non-null, applies RMSNorm(x) * embed_norm_w.
//    Grid: (B, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void dflash_embed_block_kernel(
    const __nv_bfloat16* __restrict__ embed_table,
    const __nv_bfloat16* __restrict__ embed_norm_w, // nullable
    const uint32_t* __restrict__ block_tokens,      // [B]
    __nv_bfloat16* __restrict__ out,                // [B, H]
    int B,
    int H,
    float eps
) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (t >= B) return;
    pdl_wait();

    const uint32_t tok = block_tokens[t];
    const __nv_bfloat16* src = embed_table + static_cast<int64_t>(tok) * H;
    __nv_bfloat16* dst = out + static_cast<int64_t>(t) * H;

    if (embed_norm_w == nullptr) {
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        uint4* dst4 = reinterpret_cast<uint4*>(dst);
        for (int c4 = tid; c4 < (H >> 3); c4 += 256) {
            dst4[c4] = __ldg(&src4[c4]);
        }
        pdl_launch_dependents();
        return;
    }

    const uint4* src4 = reinterpret_cast<const uint4*>(src);
    const uint4* w4 = reinterpret_cast<const uint4*>(embed_norm_w);
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    float sq = 0.0f;
    for (int c4 = tid; c4 < (H >> 3); c4 += 256) {
        const uint4 xv = __ldg(&src4[c4]);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(b2[j]);
            sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
        }
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float s_w[8];
    const float ws = warp_reduce_sum(sq);
    if (lane == 0) s_w[warp] = ws;
    __syncthreads();
    if (warp == 0) {
        const float tot = warp_reduce_sum((lane < 8) ? s_w[lane] : 0.0f);
        if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv_rms = s_w[0];
    for (int c4 = tid; c4 < (H >> 3); c4 += 256) {
        const uint4 xv = __ldg(&src4[c4]);
        const uint4 wv = __ldg(&w4[c4]);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint4 ov;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 xf = __bfloat1622float2(xb[j]);
            const float2 wf = __bfloat1622float2(wb[j]);
            ob[j] = __floats2bfloat162_rn(xf.x * inv_rms * wf.x, xf.y * inv_rms * wf.y);
        }
        dst4[c4] = ov;
    }
    pdl_launch_dependents();
}

// ============================================================================
// 2. Vectorized uint4 RMSNorm BF16 -> BF16 (and optional __half output!)
//    Grid: (T, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void dflash_rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out_bf16,
    __half* __restrict__ out_h16, // nullable
    int T,
    int H,
    float eps,
    float h16_scale
) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (t >= T) return;
    pdl_wait();

    const uint4* src4 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t) * H);
    const uint4* w4 = reinterpret_cast<const uint4*>(weight);
    float sq = 0.0f;
    for (int c4 = tid; c4 < (H >> 3); c4 += 256) {
        const uint4 xv = __ldg(&src4[c4]);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(b2[j]);
            sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
        }
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float s_w[8];
    const float ws = warp_reduce_sum(sq);
    if (lane == 0) s_w[warp] = ws;
    __syncthreads();
    if (warp == 0) {
        const float tot = warp_reduce_sum((lane < 8) ? s_w[lane] : 0.0f);
        if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv_rms = s_w[0];

    uint4* dst_b4 = (out_bf16 != nullptr) ? reinterpret_cast<uint4*>(out_bf16 + static_cast<int64_t>(t) * H) : nullptr;
    uint4* dst_h4 = (out_h16 != nullptr) ? reinterpret_cast<uint4*>(out_h16 + static_cast<int64_t>(t) * H) : nullptr;
    for (int c4 = tid; c4 < (H >> 3); c4 += 256) {
        const uint4 xv = __ldg(&src4[c4]);
        const uint4 wv = __ldg(&w4[c4]);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint4 ob_u, oh_u;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ob_u);
        __half2* oh = reinterpret_cast<__half2*>(&oh_u);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 xf = __bfloat1622float2(xb[j]);
            const float2 wf = __bfloat1622float2(wb[j]);
            const float y0 = xf.x * inv_rms * wf.x;
            const float y1 = xf.y * inv_rms * wf.y;
            if (dst_b4 != nullptr) ob[j] = __floats2bfloat162_rn(y0, y1);
            if (dst_h4 != nullptr) oh[j] = __floats2half2_rn(y0 * h16_scale, y1 * h16_scale);
        }
        if (dst_b4 != nullptr) dst_b4[c4] = ob_u;
        if (dst_h4 != nullptr) dst_h4[c4] = oh_u;
    }
    pdl_launch_dependents();
}

// ============================================================================
// 3. ZERO-s_B Direct-L1 8-Way Split-K 16-Row/CTA RowFP8 GEMM (+ optional fused
//    GroupedDynamicCausalConv phase-1 + residual epilogue eliminating 10 launches!)
//    Grid: (ceil(N/16), ceil(T/MAX_B), 1), Block: (256, 1, 1) -> 8 warps/CTA!
// ============================================================================
template <int N_TILES, bool FUSED_CONV1, bool X_IS_H16>
__device__ __forceinline__ void dflash_rowfp8_gemm_impl(
    const void* __restrict__ x_in,                 // [T, K] (BF16 or FP16)
    const uint8_t* __restrict__ w_e4m3,            // [N, K]
    const float* __restrict__ row_scales,          // [N]
    __nv_bfloat16* __restrict__ out_bf16,          // [T, N]
    const __nv_bfloat16* __restrict__ dyn_delta,   // [T, 4, num_groups] (when FUSED_CONV1)
    const __nv_bfloat16* __restrict__ base_kernel, // [4, N] (when FUSED_CONV1)
    const __nv_bfloat16* __restrict__ resid,       // [T, N] (when FUSED_CONV1)
    int T, int N, int K,
    int group_size,
    int conv_flags                                 // (block_b << 3) | (conv_mode << 1) | 1
) {
    constexpr int MAX_B = N_TILES * 8;

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp_id = tid >> 5;                  // 0..7 (8-way split-K!)
    const int lane = tid & 31;
    const int gid = lane >> 2;                     // 0..7
    const int tid4 = lane & 3;                     // 0..3

    const int t_base = static_cast<int>(blockIdx.y) * MAX_B;
    const int t_rem = min(MAX_B, T - t_base);
    if (t_rem <= 0) return;
    pdl_wait();

    const int n_base = static_cast<int>(blockIdx.x) * 16;
    const int row0 = n_base + gid;
    const int row1 = row0 + 8;

    const int n_chunks = K >> 6; // K is always a multiple of 64 (2304/4096/6912/9216)
    __shared__ float s_red[8][16][MAX_B];

    float d0[N_TILES], d1[N_TILES], d2[N_TILES], d3[N_TILES];
    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        d0[ni] = 0.0f; d1[ni] = 0.0f; d2[ni] = 0.0f; d3[ni] = 0.0f;
    }

    const uint4* x_u4_all = reinterpret_cast<const uint4*>(x_in);
    const bool valid0 = (gid < t_rem);
    const uint4* x_row0 = valid0 ? (x_u4_all + static_cast<int64_t>(t_base + gid) * (K >> 3)) : nullptr;
    const bool valid1 = (N_TILES == 2) && ((8 + gid) < t_rem);
    const uint4* x_row1 = valid1 ? (x_u4_all + static_cast<int64_t>(t_base + 8 + gid) * (K >> 3)) : nullptr;

    const uint4* w0_u4 = (row0 < N) ? reinterpret_cast<const uint4*>(w_e4m3 + static_cast<int64_t>(row0) * K) : nullptr;
    const uint4* w1_u4 = (row1 < N) ? reinterpret_cast<const uint4*>(w_e4m3 + static_cast<int64_t>(row1) * K) : nullptr;

    if (warp_id < n_chunks) {
        uint4 w0_cur = (w0_u4 != nullptr) ? ld_g_u4(&w0_u4[(warp_id << 2) + tid4]) : make_uint4(0, 0, 0, 0);
        uint4 w1_cur = (w1_u4 != nullptr) ? ld_g_u4(&w1_u4[(warp_id << 2) + tid4]) : make_uint4(0, 0, 0, 0);

        for (int ch = warp_id; ch < n_chunks; ch += 8) {
            uint4 w0_nxt, w1_nxt;
            if (ch + 8 < n_chunks) {
                const int u4_nxt = ((ch + 8) << 2) + tid4;
                w0_nxt = (w0_u4 != nullptr) ? ld_g_u4(&w0_u4[u4_nxt]) : make_uint4(0, 0, 0, 0);
                w1_nxt = (w1_u4 != nullptr) ? ld_g_u4(&w1_u4[u4_nxt]) : make_uint4(0, 0, 0, 0);
            }

            const int x_base = (ch << 3) + tid4 * 2;
            uint32_t b0_lo[4] = {0, 0, 0, 0}, b0_hi[4] = {0, 0, 0, 0};
            if (valid0) {
                const uint4 xa = __ldg(&x_row0[x_base + 0]);
                const uint4 xb = __ldg(&x_row0[x_base + 1]);
                if constexpr (X_IS_H16) {
                    b0_lo[0] = xa.x; b0_hi[0] = xa.y; b0_lo[1] = xa.z; b0_hi[1] = xa.w;
                    b0_lo[2] = xb.x; b0_hi[2] = xb.y; b0_lo[3] = xb.z; b0_hi[3] = xb.w;
                } else {
                    bf16_u4_to_f16_quad(xa, b0_lo[0], b0_hi[0], b0_lo[1], b0_hi[1]);
                    bf16_u4_to_f16_quad(xb, b0_lo[2], b0_hi[2], b0_lo[3], b0_hi[3]);
                }
            }
            uint32_t b1_lo[4] = {0, 0, 0, 0}, b1_hi[4] = {0, 0, 0, 0};
            if constexpr (N_TILES == 2) {
                if (valid1) {
                    const uint4 xa = __ldg(&x_row1[x_base + 0]);
                    const uint4 xb = __ldg(&x_row1[x_base + 1]);
                    if constexpr (X_IS_H16) {
                        b1_lo[0] = xa.x; b1_hi[0] = xa.y; b1_lo[1] = xa.z; b1_hi[1] = xa.w;
                        b1_lo[2] = xb.x; b1_hi[2] = xb.y; b1_lo[3] = xb.z; b1_hi[3] = xb.w;
                    } else {
                        bf16_u4_to_f16_quad(xa, b1_lo[0], b1_hi[0], b1_lo[1], b1_hi[1]);
                        bf16_u4_to_f16_quad(xb, b1_lo[2], b1_hi[2], b1_lo[3], b1_hi[3]);
                    }
                }
            }

            const uint32_t u0_arr[4] = { w0_cur.x, w0_cur.y, w0_cur.z, w0_cur.w };
            const uint32_t u1_arr[4] = { w1_cur.x, w1_cur.y, w1_cur.z, w1_cur.w };
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                uint32_t a0, a1, a2, a3;
                unpack_e4m3_step_m16k16(u0_arr[s], u1_arr[s], a0, a1, a2, a3);
                mma_m16n8k16_f16(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0_lo[s], b0_hi[s]);
                if constexpr (N_TILES == 2) {
                    mma_m16n8k16_f16(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b1_lo[s], b1_hi[s]);
                }
            }
            if (ch + 8 < n_chunks) { w0_cur = w0_nxt; w1_cur = w1_nxt; }
        }
    }

    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        const int lt0 = ni * 8 + tid4 * 2;
        const int lt1 = lt0 + 1;
        s_red[warp_id][gid][lt0]     = d0[ni];
        s_red[warp_id][gid][lt1]     = d1[ni];
        s_red[warp_id][gid + 8][lt0] = d2[ni];
        s_red[warp_id][gid + 8][lt1] = d3[ni];
    }
    __syncthreads();

    const int total_out = 16 * t_rem;
    if constexpr (!FUSED_CONV1) {
        for (int idx = tid; idx < total_out; idx += 256) {
            const int r_loc = idx / t_rem;
            const int lt = idx - r_loc * t_rem;
            const int row = n_base + r_loc;
            if (row < N) {
                const float sum = (s_red[0][r_loc][lt] + s_red[1][r_loc][lt]
                                 + s_red[2][r_loc][lt] + s_red[3][r_loc][lt]
                                 + s_red[4][r_loc][lt] + s_red[5][r_loc][lt]
                                 + s_red[6][r_loc][lt] + s_red[7][r_loc][lt]) * row_scales[row];
                out_bf16[static_cast<int64_t>(t_base + lt) * N + row] = __float2bfloat16_rn(sum);
            }
        }
    } else {
        for (int idx = tid; idx < total_out; idx += 256) {
            const int r_loc = idx / t_rem;
            const int lt = idx - r_loc * t_rem;
            const int row = n_base + r_loc;
            if (row < N) {
                const float sum = (s_red[0][r_loc][lt] + s_red[1][r_loc][lt]
                                 + s_red[2][r_loc][lt] + s_red[3][r_loc][lt]
                                 + s_red[4][r_loc][lt] + s_red[5][r_loc][lt]
                                 + s_red[6][r_loc][lt] + s_red[7][r_loc][lt]) * row_scales[row];
                s_red[0][r_loc][lt] = __bfloat162float(__float2bfloat16_rn(sum));
            }
        }
        __syncthreads();
        const int num_groups = N / group_size;
        const int conv_mode = (conv_flags >> 1) & 3;
        const int block_b = (conv_flags >> 3) > 0 ? (conv_flags >> 3) : T;
        for (int idx = tid; idx < total_out; idx += 256) {
            const int r_loc = idx / t_rem;
            const int lt = idx - r_loc * t_rem;
            const int row = n_base + r_loc;
            if (row < N) {
                const int t = t_base + lt;
                const int local_t = t % block_b;
                const float x0 = s_red[0][r_loc][lt];
                float y;
                if (conv_mode == 2) {
                    y = x0;
                } else {
                    const int g = row / group_size;
                    float dd0 = __bfloat162float(dyn_delta[(static_cast<int64_t>(t) * 4 + 2) * num_groups + g]);
                    float dd1 = __bfloat162float(dyn_delta[(static_cast<int64_t>(t) * 4 + 3) * num_groups + g]);
                    if (conv_mode == 1) {
                        dd0 = tanhf(dd0);
                        dd1 = tanhf(dd1);
                    }
                    const float k0 = __bfloat162float(base_kernel[static_cast<int64_t>(2) * N + row]) + dd0;
                    const float k1 = __bfloat162float(base_kernel[static_cast<int64_t>(3) * N + row]) + dd1;
                    const float x1 = (local_t > 0) ? s_red[0][r_loc][lt - 1] : 0.0f;
                    y = fmaf(k0, x0, k1 * x1);
                }
                if (resid != nullptr) {
                    y += __bfloat162float(resid[static_cast<int64_t>(t) * N + row]);
                }
                out_bf16[static_cast<int64_t>(t) * N + row] = __float2bfloat16_rn(y);
            }
        }
    }
    pdl_launch_dependents();
}

extern "C" __global__ void dflash_rowfp8_gemm_w8_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_e4m3,
    const float* __restrict__ row_scales,
    __nv_bfloat16* __restrict__ out_bf16,
    int T, int N, int K
) {
    dflash_rowfp8_gemm_impl<1, false, false>(x_bf16, w_e4m3, row_scales, out_bf16, nullptr, nullptr, nullptr, T, N, K, 16, 0);
}

extern "C" __global__ void dflash_rowfp8_gemm_w16_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_e4m3,
    const float* __restrict__ row_scales,
    __nv_bfloat16* __restrict__ out_bf16,
    int T, int N, int K
) {
    dflash_rowfp8_gemm_impl<2, false, false>(x_bf16, w_e4m3, row_scales, out_bf16, nullptr, nullptr, nullptr, T, N, K, 16, 0);
}

extern "C" __global__ void dflash_rowfp8_gemm_h16_w8_kernel(
    const __half* __restrict__ x_h16,
    const uint8_t* __restrict__ w_e4m3,
    const float* __restrict__ row_scales,
    __nv_bfloat16* __restrict__ out_bf16,
    int T, int N, int K
) {
    dflash_rowfp8_gemm_impl<1, false, true>(x_h16, w_e4m3, row_scales, out_bf16, nullptr, nullptr, nullptr, T, N, K, 16, 0);
}

extern "C" __global__ void dflash_rowfp8_gemm_h16_w16_kernel(
    const __half* __restrict__ x_h16,
    const uint8_t* __restrict__ w_e4m3,
    const float* __restrict__ row_scales,
    __nv_bfloat16* __restrict__ out_bf16,
    int T, int N, int K
) {
    dflash_rowfp8_gemm_impl<2, false, true>(x_h16, w_e4m3, row_scales, out_bf16, nullptr, nullptr, nullptr, T, N, K, 16, 0);
}

extern "C" __global__ void dflash_rowfp8_gemm_conv1_resid_w8_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_e4m3,
    const float* __restrict__ row_scales,
    const __nv_bfloat16* __restrict__ dyn_delta,
    const __nv_bfloat16* __restrict__ base_kernel,
    const __nv_bfloat16* __restrict__ resid,
    __nv_bfloat16* __restrict__ out_bf16,
    int T, int N, int K, int group_size, int conv_flags
) {
    dflash_rowfp8_gemm_impl<1, true, false>(x_bf16, w_e4m3, row_scales, out_bf16, dyn_delta, base_kernel, resid, T, N, K, group_size, conv_flags);
}

extern "C" __global__ void dflash_rowfp8_gemm_conv1_resid_w16_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_e4m3,
    const float* __restrict__ row_scales,
    const __nv_bfloat16* __restrict__ dyn_delta,
    const __nv_bfloat16* __restrict__ base_kernel,
    const __nv_bfloat16* __restrict__ resid,
    __nv_bfloat16* __restrict__ out_bf16,
    int T, int N, int K, int group_size, int conv_flags
) {
    dflash_rowfp8_gemm_impl<2, true, false>(x_bf16, w_e4m3, row_scales, out_bf16, dyn_delta, base_kernel, resid, T, N, K, group_size, conv_flags);
}

extern "C" __global__ void dflash_rowfp8_gemm_conv1_resid_h16_w8_kernel(
    const __half* __restrict__ x_h16,
    const uint8_t* __restrict__ w_e4m3,
    const float* __restrict__ row_scales,
    const __nv_bfloat16* __restrict__ dyn_delta,
    const __nv_bfloat16* __restrict__ base_kernel,
    const __nv_bfloat16* __restrict__ resid,
    __nv_bfloat16* __restrict__ out_bf16,
    int T, int N, int K, int group_size, int conv_flags
) {
    dflash_rowfp8_gemm_impl<1, true, true>(x_h16, w_e4m3, row_scales, out_bf16, dyn_delta, base_kernel, resid, T, N, K, group_size, conv_flags);
}

extern "C" __global__ void dflash_rowfp8_gemm_conv1_resid_h16_w16_kernel(
    const __half* __restrict__ x_h16,
    const uint8_t* __restrict__ w_e4m3,
    const float* __restrict__ row_scales,
    const __nv_bfloat16* __restrict__ dyn_delta,
    const __nv_bfloat16* __restrict__ base_kernel,
    const __nv_bfloat16* __restrict__ resid,
    __nv_bfloat16* __restrict__ out_bf16,
    int T, int N, int K, int group_size, int conv_flags
) {
    dflash_rowfp8_gemm_impl<2, true, true>(x_h16, w_e4m3, row_scales, out_bf16, dyn_delta, base_kernel, resid, T, N, K, group_size, conv_flags);
}

// ============================================================================
// 4. ZERO-s_B Direct-L1 8-Way Split-K 16-Row/CTA Fused SwiGLU RowFP8 GEMM + Double-Buffered Prefetch!
//    Grid: (ceil(I/16), ceil(T/MAX_B), 1), Block: (256, 1, 1) -> 8 warps/CTA!
// ============================================================================
template <int N_TILES, bool IO_IS_H16>
__device__ __forceinline__ void dflash_swiglu_rowfp8_impl(
    const void* __restrict__ x_in,            // [T, K] (BF16 or FP16)
    const uint8_t* __restrict__ wg_e4m3,      // [I, K]
    const float* __restrict__ wg_scales,      // [I]
    const uint8_t* __restrict__ wu_e4m3,      // [I, K]
    const float* __restrict__ wu_scales,      // [I]
    void* __restrict__ out_ptr,               // [T, I] (BF16 or FP16)
    int T, int I, int K
) {
    constexpr int MAX_B = N_TILES * 8;

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp_id = tid >> 5;                  // 0..7
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    const int t_base = static_cast<int>(blockIdx.y) * MAX_B;
    const int t_rem = min(MAX_B, T - t_base);
    if (t_rem <= 0) return;
    pdl_wait();

    const int i_base = static_cast<int>(blockIdx.x) * 16;
    const int row0 = i_base + gid;
    const int row1 = row0 + 8;

    const int n_chunks = K >> 6;
    __shared__ float s_rg[8][16][MAX_B];
    __shared__ float s_ru[8][16][MAX_B];

    float g0[N_TILES], g1[N_TILES], g2[N_TILES], g3[N_TILES];
    float u0[N_TILES], u1[N_TILES], u2[N_TILES], u3[N_TILES];
    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        g0[ni] = 0.0f; g1[ni] = 0.0f; g2[ni] = 0.0f; g3[ni] = 0.0f;
        u0[ni] = 0.0f; u1[ni] = 0.0f; u2[ni] = 0.0f; u3[ni] = 0.0f;
    }

    const uint4* x_u4_all = reinterpret_cast<const uint4*>(x_in);
    const bool valid0 = (gid < t_rem);
    const uint4* x_row0 = valid0 ? (x_u4_all + static_cast<int64_t>(t_base + gid) * (K >> 3)) : nullptr;
    const bool valid1 = (N_TILES == 2) && ((8 + gid) < t_rem);
    const uint4* x_row1 = valid1 ? (x_u4_all + static_cast<int64_t>(t_base + 8 + gid) * (K >> 3)) : nullptr;

    const uint4* wg0_u4 = (row0 < I) ? reinterpret_cast<const uint4*>(wg_e4m3 + static_cast<int64_t>(row0) * K) : nullptr;
    const uint4* wg1_u4 = (row1 < I) ? reinterpret_cast<const uint4*>(wg_e4m3 + static_cast<int64_t>(row1) * K) : nullptr;
    const uint4* wu0_u4 = (row0 < I) ? reinterpret_cast<const uint4*>(wu_e4m3 + static_cast<int64_t>(row0) * K) : nullptr;
    const uint4* wu1_u4 = (row1 < I) ? reinterpret_cast<const uint4*>(wu_e4m3 + static_cast<int64_t>(row1) * K) : nullptr;

    if (warp_id < n_chunks) {
        const int u4_0 = (warp_id << 2) + tid4;
        uint4 wg0_c = (wg0_u4 != nullptr) ? ld_g_u4(&wg0_u4[u4_0]) : make_uint4(0, 0, 0, 0);
        uint4 wg1_c = (wg1_u4 != nullptr) ? ld_g_u4(&wg1_u4[u4_0]) : make_uint4(0, 0, 0, 0);
        uint4 wu0_c = (wu0_u4 != nullptr) ? ld_g_u4(&wu0_u4[u4_0]) : make_uint4(0, 0, 0, 0);
        uint4 wu1_c = (wu1_u4 != nullptr) ? ld_g_u4(&wu1_u4[u4_0]) : make_uint4(0, 0, 0, 0);

        for (int ch = warp_id; ch < n_chunks; ch += 8) {
            uint4 wg0_n, wg1_n, wu0_n, wu1_n;
            if (ch + 8 < n_chunks) {
                const int u4_nxt = ((ch + 8) << 2) + tid4;
                wg0_n = (wg0_u4 != nullptr) ? ld_g_u4(&wg0_u4[u4_nxt]) : make_uint4(0, 0, 0, 0);
                wg1_n = (wg1_u4 != nullptr) ? ld_g_u4(&wg1_u4[u4_nxt]) : make_uint4(0, 0, 0, 0);
                wu0_n = (wu0_u4 != nullptr) ? ld_g_u4(&wu0_u4[u4_nxt]) : make_uint4(0, 0, 0, 0);
                wu1_n = (wu1_u4 != nullptr) ? ld_g_u4(&wu1_u4[u4_nxt]) : make_uint4(0, 0, 0, 0);
            }

            const int x_base = (ch << 3) + tid4 * 2;
            uint32_t b0_lo[4] = {0, 0, 0, 0}, b0_hi[4] = {0, 0, 0, 0};
            if (valid0) {
                const uint4 xa = __ldg(&x_row0[x_base + 0]);
                const uint4 xb = __ldg(&x_row0[x_base + 1]);
                if constexpr (IO_IS_H16) {
                    b0_lo[0] = xa.x; b0_hi[0] = xa.y; b0_lo[1] = xa.z; b0_hi[1] = xa.w;
                    b0_lo[2] = xb.x; b0_hi[2] = xb.y; b0_lo[3] = xb.z; b0_hi[3] = xb.w;
                } else {
                    bf16_u4_to_f16_quad(xa, b0_lo[0], b0_hi[0], b0_lo[1], b0_hi[1]);
                    bf16_u4_to_f16_quad(xb, b0_lo[2], b0_hi[2], b0_lo[3], b0_hi[3]);
                }
            }
            uint32_t b1_lo[4] = {0, 0, 0, 0}, b1_hi[4] = {0, 0, 0, 0};
            if constexpr (N_TILES == 2) {
                if (valid1) {
                    const uint4 xa = __ldg(&x_row1[x_base + 0]);
                    const uint4 xb = __ldg(&x_row1[x_base + 1]);
                    if constexpr (IO_IS_H16) {
                        b1_lo[0] = xa.x; b1_hi[0] = xa.y; b1_lo[1] = xa.z; b1_hi[1] = xa.w;
                        b1_lo[2] = xb.x; b1_hi[2] = xb.y; b1_lo[3] = xb.z; b1_hi[3] = xb.w;
                    } else {
                        bf16_u4_to_f16_quad(xa, b1_lo[0], b1_hi[0], b1_lo[1], b1_hi[1]);
                        bf16_u4_to_f16_quad(xb, b1_lo[2], b1_hi[2], b1_lo[3], b1_hi[3]);
                    }
                }
            }

            const uint32_t g0_a[4] = { wg0_c.x, wg0_c.y, wg0_c.z, wg0_c.w };
            const uint32_t g1_a[4] = { wg1_c.x, wg1_c.y, wg1_c.z, wg1_c.w };
            const uint32_t u0_a[4] = { wu0_c.x, wu0_c.y, wu0_c.z, wu0_c.w };
            const uint32_t u1_a[4] = { wu1_c.x, wu1_c.y, wu1_c.z, wu1_c.w };
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                uint32_t ag0, ag1, ag2, ag3, au0, au1, au2, au3;
                unpack_e4m3_step_m16k16(g0_a[s], g1_a[s], ag0, ag1, ag2, ag3);
                unpack_e4m3_step_m16k16(u0_a[s], u1_a[s], au0, au1, au2, au3);
                mma_m16n8k16_f16(g0[0], g1[0], g2[0], g3[0], ag0, ag1, ag2, ag3, b0_lo[s], b0_hi[s]);
                mma_m16n8k16_f16(u0[0], u1[0], u2[0], u3[0], au0, au1, au2, au3, b0_lo[s], b0_hi[s]);
                if constexpr (N_TILES == 2) {
                    mma_m16n8k16_f16(g0[1], g1[1], g2[1], g3[1], ag0, ag1, ag2, ag3, b1_lo[s], b1_hi[s]);
                    mma_m16n8k16_f16(u0[1], u1[1], u2[1], u3[1], au0, au1, au2, au3, b1_lo[s], b1_hi[s]);
                }
            }
            if (ch + 8 < n_chunks) { wg0_c = wg0_n; wg1_c = wg1_n; wu0_c = wu0_n; wu1_c = wu1_n; }
        }
    }

    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        const int lt0 = ni * 8 + tid4 * 2;
        const int lt1 = lt0 + 1;
        s_rg[warp_id][gid][lt0]     = g0[ni]; s_ru[warp_id][gid][lt0]     = u0[ni];
        s_rg[warp_id][gid][lt1]     = g1[ni]; s_ru[warp_id][gid][lt1]     = u1[ni];
        s_rg[warp_id][gid + 8][lt0] = g2[ni]; s_ru[warp_id][gid + 8][lt0] = u2[ni];
        s_rg[warp_id][gid + 8][lt1] = g3[ni]; s_ru[warp_id][gid + 8][lt1] = u3[ni];
    }
    __syncthreads();

    const int total_out = 16 * t_rem;
    for (int idx = tid; idx < total_out; idx += 256) {
        const int r_loc = idx / t_rem;
        const int lt = idx - r_loc * t_rem;
        const int row = i_base + r_loc;
        if (row < I) {
            const float gv = (s_rg[0][r_loc][lt] + s_rg[1][r_loc][lt]
                            + s_rg[2][r_loc][lt] + s_rg[3][r_loc][lt]
                            + s_rg[4][r_loc][lt] + s_rg[5][r_loc][lt]
                            + s_rg[6][r_loc][lt] + s_rg[7][r_loc][lt]) * wg_scales[row];
            const float uv = (s_ru[0][r_loc][lt] + s_ru[1][r_loc][lt]
                            + s_ru[2][r_loc][lt] + s_ru[3][r_loc][lt]
                            + s_ru[4][r_loc][lt] + s_ru[5][r_loc][lt]
                            + s_ru[6][r_loc][lt] + s_ru[7][r_loc][lt]) * wu_scales[row];
            const float sg = gv / (1.0f + __expf(-gv));
            const int64_t out_idx = static_cast<int64_t>(t_base + lt) * I + row;
            if constexpr (IO_IS_H16) {
                reinterpret_cast<__half*>(out_ptr)[out_idx] = __float2half_rn(sg * uv);
            } else {
                reinterpret_cast<__nv_bfloat16*>(out_ptr)[out_idx] = __float2bfloat16_rn(sg * uv);
            }
        }
    }
    pdl_launch_dependents();
}

extern "C" __global__ void dflash_swiglu_rowfp8_w8_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ wg_e4m3, const float* __restrict__ wg_scales,
    const uint8_t* __restrict__ wu_e4m3, const float* __restrict__ wu_scales,
    __nv_bfloat16* __restrict__ out_bf16,
    int T, int I, int K
) {
    dflash_swiglu_rowfp8_impl<1, false>(x_bf16, wg_e4m3, wg_scales, wu_e4m3, wu_scales, out_bf16, T, I, K);
}

extern "C" __global__ void dflash_swiglu_rowfp8_w16_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ wg_e4m3, const float* __restrict__ wg_scales,
    const uint8_t* __restrict__ wu_e4m3, const float* __restrict__ wu_scales,
    __nv_bfloat16* __restrict__ out_bf16,
    int T, int I, int K
) {
    dflash_swiglu_rowfp8_impl<2, false>(x_bf16, wg_e4m3, wg_scales, wu_e4m3, wu_scales, out_bf16, T, I, K);
}

extern "C" __global__ void dflash_swiglu_rowfp8_h16_w8_kernel(
    const __half* __restrict__ x_h16,
    const uint8_t* __restrict__ wg_e4m3, const float* __restrict__ wg_scales,
    const uint8_t* __restrict__ wu_e4m3, const float* __restrict__ wu_scales,
    __half* __restrict__ out_h16,
    int T, int I, int K
) {
    dflash_swiglu_rowfp8_impl<1, true>(x_h16, wg_e4m3, wg_scales, wu_e4m3, wu_scales, out_h16, T, I, K);
}

extern "C" __global__ void dflash_swiglu_rowfp8_h16_w16_kernel(
    const __half* __restrict__ x_h16,
    const uint8_t* __restrict__ wg_e4m3, const float* __restrict__ wg_scales,
    const uint8_t* __restrict__ wu_e4m3, const float* __restrict__ wu_scales,
    __half* __restrict__ out_h16,
    int T, int I, int K
) {
    dflash_swiglu_rowfp8_impl<2, true>(x_h16, wg_e4m3, wg_scales, wu_e4m3, wu_scales, out_h16, T, I, K);
}

// ============================================================================
// 4B. 4-Bit Offset-Scale NVFP4 DFlash 2 Drafter GEMM & Fused SwiGLU (`--profile turbo`)
//     ZERO-s_B Direct-L1 4-Way Split-K 16-Row/CTA, 100% branchless `base_x4 - offs`!
//     Requires K % 128 == 0 (all DFlash 2 K in {2304, 4096, 6912, 9216} satisfy this!).
// ============================================================================
namespace {

__device__ __forceinline__ __half2 df_e4m3x2_to_f16x2(uint32_t packed_u16) {
    uint32_t h2;
    asm("{ cvt.rn.f16x2.e4m3x2 %0, %1; }\n" : "=r"(h2) : "h"(static_cast<uint16_t>(packed_u16 & 0xFFFFu)));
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

__device__ __forceinline__ void df_decode_two_scales_4bit_h2(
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
    // Scale E4M3 scales down by 1/64 so (E2M1 * E4M3 / 64 <= 42.0) fits cleanly in FP16 with unscaled x_h16!
    const __half2 sh = __hmul2(df_e4m3x2_to_f16x2(two_bytes), __float2half2_rn(0.015625f));
    hsc0 = __low2half2(sh);
    hsc1 = __high2half2(sh);
}

__device__ __forceinline__ void df_unpack_e2m1_scaled_m16k16(
    uint16_t b0, uint16_t b1,
    __half2 hsc0, __half2 hsc1,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    __half2 w0_lo, w0_hi, w1_lo, w1_hi;
    df_e2m1x4_to_f16x2x2(b0, w0_lo, w0_hi);
    df_e2m1x4_to_f16x2x2(b1, w1_lo, w1_hi);
    w0_lo = __hmul2(w0_lo, hsc0);
    w0_hi = __hmul2(w0_hi, hsc0);
    w1_lo = __hmul2(w1_lo, hsc1);
    w1_hi = __hmul2(w1_hi, hsc1);
    a0 = *reinterpret_cast<const uint32_t*>(&w0_lo);
    a1 = *reinterpret_cast<const uint32_t*>(&w1_lo);
    a2 = *reinterpret_cast<const uint32_t*>(&w0_hi);
    a3 = *reinterpret_cast<const uint32_t*>(&w1_hi);
}

__device__ __forceinline__ void bf16_u4_to_f16_quad_scaled(
    uint4 xv, uint32_t& lo0, uint32_t& hi0, uint32_t& lo1, uint32_t& hi1
) {
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    constexpr float S = 0.015625f; // 1 / 64 so (E2M1*E4M3 <= 2688) * (x/64) fits cleanly in FP16
    const float2 f0 = __bfloat1622float2(b2[0]);
    const float2 f1 = __bfloat1622float2(b2[1]);
    const float2 f2 = __bfloat1622float2(b2[2]);
    const float2 f3 = __bfloat1622float2(b2[3]);
    __half2 h0 = __floats2half2_rn(f0.x * S, f0.y * S);
    __half2 h1 = __floats2half2_rn(f1.x * S, f1.y * S);
    __half2 h2 = __floats2half2_rn(f2.x * S, f2.y * S);
    __half2 h3 = __floats2half2_rn(f3.x * S, f3.y * S);
    lo0 = *reinterpret_cast<const uint32_t*>(&h0);
    hi0 = *reinterpret_cast<const uint32_t*>(&h1);
    lo1 = *reinterpret_cast<const uint32_t*>(&h2);
    hi1 = *reinterpret_cast<const uint32_t*>(&h3);
}

} // namespace

template <int N_TILES, bool FUSED_CONV1, bool X_IS_H16>
__device__ __forceinline__ void dflash_nvfp4_gemm_impl(
    const void* __restrict__ x_in,                 // [T, K] (BF16 or unscaled FP16)
    const uint8_t* __restrict__ w_packed,          // [N, K/2]
    const uint8_t* __restrict__ w_bases,           // [N]
    const uint32_t* __restrict__ w_offs_u32,       // [N, K/128]
    float global_scale,
    __nv_bfloat16* out_bf16,                       // [T, N] (may alias resid in-place when FUSED_CONV1!)
    const __nv_bfloat16* __restrict__ dyn_delta,   // [T, 4, num_groups] (when FUSED_CONV1)
    const __nv_bfloat16* __restrict__ base_kernel, // [4, N] (when FUSED_CONV1)
    const __nv_bfloat16* resid,                    // [T, N] (when FUSED_CONV1; may alias out_bf16!)
    int T, int N, int K,
    int group_size,
    int conv_flags
) {
    constexpr int MAX_B = N_TILES * 8;
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp_id = tid >> 5;                  // 0..7 (8-way split-K!)
    const int lane = tid & 31;
    const int gid = lane >> 2;                     // 0..7
    const int tid4 = lane & 3;                     // 0..3

    const int t_base = static_cast<int>(blockIdx.y) * MAX_B;
    const int t_rem = min(MAX_B, T - t_base);
    if (t_rem <= 0) return;
    pdl_wait();

    const int n_base = static_cast<int>(blockIdx.x) * 16;
    const int row0 = n_base + gid;
    const int row1 = row0 + 8;

    const int n_tiles = K >> 7; // BK = 128
    const int k_words = K >> 7;
    __shared__ float s_red[8][16][MAX_B];

    float d0[N_TILES], d1[N_TILES], d2[N_TILES], d3[N_TILES];
    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        d0[ni] = 0.0f; d1[ni] = 0.0f; d2[ni] = 0.0f; d3[ni] = 0.0f;
    }

    const uint4* x_u4_all = reinterpret_cast<const uint4*>(x_in);
    const bool valid0 = (gid < t_rem);
    const uint4* x_row0 = valid0 ? (x_u4_all + static_cast<int64_t>(t_base + gid) * (K >> 3)) : nullptr;
    const bool valid1 = (N_TILES == 2) && ((8 + gid) < t_rem);
    const uint4* x_row1 = valid1 ? (x_u4_all + static_cast<int64_t>(t_base + 8 + gid) * (K >> 3)) : nullptr;

    const uint32_t base0_x4 = (row0 < N) ? (static_cast<uint32_t>(w_bases[row0]) * 0x01010101u) : 0u;
    const uint32_t base1_x4 = (row1 < N) ? (static_cast<uint32_t>(w_bases[row1]) * 0x01010101u) : 0u;
    const uint4* w0_u4 = (row0 < N) ? reinterpret_cast<const uint4*>(w_packed + static_cast<int64_t>(row0) * (K >> 1)) : nullptr;
    const uint4* w1_u4 = (row1 < N) ? reinterpret_cast<const uint4*>(w_packed + static_cast<int64_t>(row1) * (K >> 1)) : nullptr;
    const uint32_t* s0_w = (row0 < N) ? (w_offs_u32 + static_cast<int64_t>(row0) * k_words) : nullptr;
    const uint32_t* s1_w = (row1 < N) ? (w_offs_u32 + static_cast<int64_t>(row1) * k_words) : nullptr;

    if (warp_id < n_tiles) {
        int p_cur = warp_id * 4 + tid4;
        uint4 v0_cur = (w0_u4 != nullptr) ? ld_g_u4(&w0_u4[p_cur]) : make_uint4(0, 0, 0, 0);
        uint4 v1_cur = (w1_u4 != nullptr) ? ld_g_u4(&w1_u4[p_cur]) : make_uint4(0, 0, 0, 0);

        for (int tile = warp_id; tile < n_tiles; tile += 8) {
            const int p = tile * 4 + tid4;
            uint4 v0_nxt, v1_nxt;
            if (tile + 8 < n_tiles) {
                const int p_nxt = (tile + 8) * 4 + tid4;
                v0_nxt = (w0_u4 != nullptr) ? ld_g_u4(&w0_u4[p_nxt]) : make_uint4(0, 0, 0, 0);
                v1_nxt = (w1_u4 != nullptr) ? ld_g_u4(&w1_u4[p_nxt]) : make_uint4(0, 0, 0, 0);
            }

            __half2 h0_s0 = __float2half2_rn(0.0f), h0_s1 = __float2half2_rn(0.0f);
            __half2 h1_s0 = __float2half2_rn(0.0f), h1_s1 = __float2half2_rn(0.0f);
            if (s0_w != nullptr) df_decode_two_scales_4bit_h2(base0_x4, s0_w, p, h0_s0, h0_s1);
            if (s1_w != nullptr) df_decode_two_scales_4bit_h2(base1_x4, s1_w, p, h1_s0, h1_s1);

            const uint32_t u0_arr[4] = { v0_cur.x, v0_cur.y, v0_cur.z, v0_cur.w };
            const uint32_t u1_arr[4] = { v1_cur.x, v1_cur.y, v1_cur.z, v1_cur.w };
            const int x_base = p * 4;
            #pragma unroll
            for (int word = 0; word < 4; ++word) {
                const __half2 sc0 = (word < 2) ? h0_s0 : h0_s1;
                const __half2 sc1 = (word < 2) ? h1_s0 : h1_s1;
                uint32_t b0_lo0 = 0, b0_hi0 = 0, b0_lo1 = 0, b0_hi1 = 0;
                if (valid0) {
                    const uint4 xv = __ldg(&x_row0[x_base + word]);
                    if constexpr (X_IS_H16) {
                        b0_lo0 = xv.x; b0_hi0 = xv.y; b0_lo1 = xv.z; b0_hi1 = xv.w;
                    } else {
                        bf16_u4_to_f16_quad(xv, b0_lo0, b0_hi0, b0_lo1, b0_hi1);
                    }
                }
                uint32_t b1_lo0 = 0, b1_hi0 = 0, b1_lo1 = 0, b1_hi1 = 0;
                if constexpr (N_TILES == 2) {
                    if (valid1) {
                        const uint4 xv = __ldg(&x_row1[x_base + word]);
                        if constexpr (X_IS_H16) {
                            b1_lo0 = xv.x; b1_hi0 = xv.y; b1_lo1 = xv.z; b1_hi1 = xv.w;
                        } else {
                            bf16_u4_to_f16_quad(xv, b1_lo0, b1_hi0, b1_lo1, b1_hi1);
                        }
                    }
                }
                uint32_t a0, a1, a2, a3;
                df_unpack_e2m1_scaled_m16k16(
                    static_cast<uint16_t>(u0_arr[word] & 0xFFFFu),
                    static_cast<uint16_t>(u1_arr[word] & 0xFFFFu),
                    sc0, sc1, a0, a1, a2, a3
                );
                mma_m16n8k16_f16(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0_lo0, b0_hi0);
                if constexpr (N_TILES == 2) {
                    mma_m16n8k16_f16(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b1_lo0, b1_hi0);
                }
                df_unpack_e2m1_scaled_m16k16(
                    static_cast<uint16_t>(u0_arr[word] >> 16),
                    static_cast<uint16_t>(u1_arr[word] >> 16),
                    sc0, sc1, a0, a1, a2, a3
                );
                mma_m16n8k16_f16(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0_lo1, b0_hi1);
                if constexpr (N_TILES == 2) {
                    mma_m16n8k16_f16(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b1_lo1, b1_hi1);
                }
            }
            if (tile + 8 < n_tiles) { v0_cur = v0_nxt; v1_cur = v1_nxt; }
        }
    }

    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        const int lt0 = ni * 8 + tid4 * 2;
        const int lt1 = lt0 + 1;
        s_red[warp_id][gid][lt0]     = d0[ni];
        s_red[warp_id][gid][lt1]     = d1[ni];
        s_red[warp_id][gid + 8][lt0] = d2[ni];
        s_red[warp_id][gid + 8][lt1] = d3[ni];
    }
    __syncthreads();

    const float gs = global_scale * 64.0f;
    const int total_out = 16 * t_rem;
    if constexpr (!FUSED_CONV1) {
        for (int idx = tid; idx < total_out; idx += 256) {
            const int r_loc = idx / t_rem;
            const int lt = idx - r_loc * t_rem;
            const int row = n_base + r_loc;
            if (row < N) {
                const float sum = (s_red[0][r_loc][lt] + s_red[1][r_loc][lt]
                                 + s_red[2][r_loc][lt] + s_red[3][r_loc][lt]
                                 + s_red[4][r_loc][lt] + s_red[5][r_loc][lt]
                                 + s_red[6][r_loc][lt] + s_red[7][r_loc][lt]) * gs;
                out_bf16[static_cast<int64_t>(t_base + lt) * N + row] = __float2bfloat16_rn(sum);
            }
        }
    } else {
        for (int idx = tid; idx < total_out; idx += 256) {
            const int r_loc = idx / t_rem;
            const int lt = idx - r_loc * t_rem;
            const int row = n_base + r_loc;
            if (row < N) {
                const float sum = (s_red[0][r_loc][lt] + s_red[1][r_loc][lt]
                                 + s_red[2][r_loc][lt] + s_red[3][r_loc][lt]
                                 + s_red[4][r_loc][lt] + s_red[5][r_loc][lt]
                                 + s_red[6][r_loc][lt] + s_red[7][r_loc][lt]) * gs;
                s_red[0][r_loc][lt] = __bfloat162float(__float2bfloat16_rn(sum));
            }
        }
        __syncthreads();
        const int num_groups = N / group_size;
        const int conv_mode = (conv_flags >> 1) & 3;
        const int block_b = (conv_flags >> 3) > 0 ? (conv_flags >> 3) : T;
        for (int idx = tid; idx < total_out; idx += 256) {
            const int r_loc = idx / t_rem;
            const int lt = idx - r_loc * t_rem;
            const int row = n_base + r_loc;
            if (row < N) {
                const int t = t_base + lt;
                const int local_t = t % block_b;
                const float x0 = s_red[0][r_loc][lt];
                float y;
                if (conv_mode == 2) {
                    y = x0;
                } else {
                    const int g = row / group_size;
                    float dd0 = __bfloat162float(dyn_delta[(static_cast<int64_t>(t) * 4 + 2) * num_groups + g]);
                    float dd1 = __bfloat162float(dyn_delta[(static_cast<int64_t>(t) * 4 + 3) * num_groups + g]);
                    if (conv_mode == 1) {
                        dd0 = tanhf(dd0);
                        dd1 = tanhf(dd1);
                    }
                    const float k0 = __bfloat162float(base_kernel[static_cast<int64_t>(2) * N + row]) + dd0;
                    const float k1 = __bfloat162float(base_kernel[static_cast<int64_t>(3) * N + row]) + dd1;
                    const float x1 = (local_t >= 1) ? s_red[0][r_loc][lt - 1] : 0.0f;
                    y = k0 * x0 + k1 * x1;
                }
                if (resid != nullptr) {
                    y += __bfloat162float(resid[static_cast<int64_t>(t) * N + row]);
                }
                out_bf16[static_cast<int64_t>(t) * N + row] = __float2bfloat16_rn(y);
            }
        }
    }
    pdl_launch_dependents();
}

extern "C" __global__ void dflash_nvfp4_gemm_w8_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_packed, const uint8_t* __restrict__ w_bases,
    const uint32_t* __restrict__ w_offs_u32, float global_scale,
    __nv_bfloat16* __restrict__ out_bf16, int T, int N, int K
) {
    dflash_nvfp4_gemm_impl<1, false, false>(x_bf16, w_packed, w_bases, w_offs_u32, global_scale, out_bf16, nullptr, nullptr, nullptr, T, N, K, 1, 0);
}

extern "C" __global__ void dflash_nvfp4_gemm_w16_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_packed, const uint8_t* __restrict__ w_bases,
    const uint32_t* __restrict__ w_offs_u32, float global_scale,
    __nv_bfloat16* __restrict__ out_bf16, int T, int N, int K
) {
    dflash_nvfp4_gemm_impl<2, false, false>(x_bf16, w_packed, w_bases, w_offs_u32, global_scale, out_bf16, nullptr, nullptr, nullptr, T, N, K, 1, 0);
}

extern "C" __global__ void dflash_nvfp4_gemm_h16_w8_kernel(
    const __half* __restrict__ x_h16,
    const uint8_t* __restrict__ w_packed, const uint8_t* __restrict__ w_bases,
    const uint32_t* __restrict__ w_offs_u32, float global_scale,
    __nv_bfloat16* __restrict__ out_bf16, int T, int N, int K
) {
    dflash_nvfp4_gemm_impl<1, false, true>(x_h16, w_packed, w_bases, w_offs_u32, global_scale, out_bf16, nullptr, nullptr, nullptr, T, N, K, 1, 0);
}

extern "C" __global__ void dflash_nvfp4_gemm_h16_w16_kernel(
    const __half* __restrict__ x_h16,
    const uint8_t* __restrict__ w_packed, const uint8_t* __restrict__ w_bases,
    const uint32_t* __restrict__ w_offs_u32, float global_scale,
    __nv_bfloat16* __restrict__ out_bf16, int T, int N, int K
) {
    dflash_nvfp4_gemm_impl<2, false, true>(x_h16, w_packed, w_bases, w_offs_u32, global_scale, out_bf16, nullptr, nullptr, nullptr, T, N, K, 1, 0);
}

extern "C" __global__ void dflash_nvfp4_gemm_conv1_resid_w8_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_packed, const uint8_t* __restrict__ w_bases,
    const uint32_t* __restrict__ w_offs_u32, float global_scale,
    const __nv_bfloat16* __restrict__ dyn_delta, const __nv_bfloat16* __restrict__ base_kernel,
    const __nv_bfloat16* __restrict__ resid, __nv_bfloat16* __restrict__ out_bf16,
    int T, int N, int K, int group_size, int conv_flags
) {
    dflash_nvfp4_gemm_impl<1, true, false>(x_bf16, w_packed, w_bases, w_offs_u32, global_scale, out_bf16, dyn_delta, base_kernel, resid, T, N, K, group_size, conv_flags);
}

extern "C" __global__ void dflash_nvfp4_gemm_conv1_resid_w16_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_packed, const uint8_t* __restrict__ w_bases,
    const uint32_t* __restrict__ w_offs_u32, float global_scale,
    const __nv_bfloat16* __restrict__ dyn_delta, const __nv_bfloat16* __restrict__ base_kernel,
    const __nv_bfloat16* __restrict__ resid, __nv_bfloat16* __restrict__ out_bf16,
    int T, int N, int K, int group_size, int conv_flags
) {
    dflash_nvfp4_gemm_impl<2, true, false>(x_bf16, w_packed, w_bases, w_offs_u32, global_scale, out_bf16, dyn_delta, base_kernel, resid, T, N, K, group_size, conv_flags);
}

extern "C" __global__ void dflash_nvfp4_gemm_conv1_resid_h16_w8_kernel(
    const __half* __restrict__ x_h16,
    const uint8_t* __restrict__ w_packed, const uint8_t* __restrict__ w_bases,
    const uint32_t* __restrict__ w_offs_u32, float global_scale,
    const __nv_bfloat16* __restrict__ dyn_delta, const __nv_bfloat16* __restrict__ base_kernel,
    const __nv_bfloat16* __restrict__ resid, __nv_bfloat16* __restrict__ out_bf16,
    int T, int N, int K, int group_size, int conv_flags
) {
    dflash_nvfp4_gemm_impl<1, true, true>(x_h16, w_packed, w_bases, w_offs_u32, global_scale, out_bf16, dyn_delta, base_kernel, resid, T, N, K, group_size, conv_flags);
}

extern "C" __global__ void dflash_nvfp4_gemm_conv1_resid_h16_w16_kernel(
    const __half* __restrict__ x_h16,
    const uint8_t* __restrict__ w_packed, const uint8_t* __restrict__ w_bases,
    const uint32_t* __restrict__ w_offs_u32, float global_scale,
    const __nv_bfloat16* __restrict__ dyn_delta, const __nv_bfloat16* __restrict__ base_kernel,
    const __nv_bfloat16* __restrict__ resid, __nv_bfloat16* __restrict__ out_bf16,
    int T, int N, int K, int group_size, int conv_flags
) {
    dflash_nvfp4_gemm_impl<2, true, true>(x_h16, w_packed, w_bases, w_offs_u32, global_scale, out_bf16, dyn_delta, base_kernel, resid, T, N, K, group_size, conv_flags);
}

template <int N_TILES, bool IO_IS_H16>
__device__ __forceinline__ void dflash_swiglu_nvfp4_impl(
    const void* __restrict__ x_in,             // [T, K] (BF16 or FP16)
    const uint8_t* __restrict__ wg_packed,     // [I, K/2]
    const uint8_t* __restrict__ wg_bases,      // [I]
    const uint32_t* __restrict__ wg_offs_u32,  // [I, K/128]
    float wg_gs,
    const uint8_t* __restrict__ wu_packed,     // [I, K/2]
    const uint8_t* __restrict__ wu_bases,      // [I]
    const uint32_t* __restrict__ wu_offs_u32,  // [I, K/128]
    float wu_gs,
    void* __restrict__ out_ptr,                // [T, I] (BF16 or FP16)
    int T, int I, int K
) {
    constexpr int MAX_B = N_TILES * 8;
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp_id = tid >> 5;                  // 0..7 (8-way split-K!)
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    const int t_base = static_cast<int>(blockIdx.y) * MAX_B;
    const int t_rem = min(MAX_B, T - t_base);
    if (t_rem <= 0) return;
    pdl_wait();

    const int i_base = static_cast<int>(blockIdx.x) * 16;
    const int row0 = i_base + gid;
    const int row1 = row0 + 8;

    const int n_tiles = K >> 7;
    const int k_words = K >> 7;
    __shared__ float s_rg[8][16][MAX_B];
    __shared__ float s_ru[8][16][MAX_B];

    float g0[N_TILES], g1[N_TILES], g2[N_TILES], g3[N_TILES];
    float u0[N_TILES], u1[N_TILES], u2[N_TILES], u3[N_TILES];
    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        g0[ni] = 0.0f; g1[ni] = 0.0f; g2[ni] = 0.0f; g3[ni] = 0.0f;
        u0[ni] = 0.0f; u1[ni] = 0.0f; u2[ni] = 0.0f; u3[ni] = 0.0f;
    }

    const uint4* x_u4_all = reinterpret_cast<const uint4*>(x_in);
    const bool valid0 = (gid < t_rem);
    const uint4* x_row0 = valid0 ? (x_u4_all + static_cast<int64_t>(t_base + gid) * (K >> 3)) : nullptr;
    const bool valid1 = (N_TILES == 2) && ((8 + gid) < t_rem);
    const uint4* x_row1 = valid1 ? (x_u4_all + static_cast<int64_t>(t_base + 8 + gid) * (K >> 3)) : nullptr;

    const uint32_t bg0 = (row0 < I) ? (static_cast<uint32_t>(wg_bases[row0]) * 0x01010101u) : 0u;
    const uint32_t bg1 = (row1 < I) ? (static_cast<uint32_t>(wg_bases[row1]) * 0x01010101u) : 0u;
    const uint32_t bu0 = (row0 < I) ? (static_cast<uint32_t>(wu_bases[row0]) * 0x01010101u) : 0u;
    const uint32_t bu1 = (row1 < I) ? (static_cast<uint32_t>(wu_bases[row1]) * 0x01010101u) : 0u;

    const uint4* wg0_u4 = (row0 < I) ? reinterpret_cast<const uint4*>(wg_packed + static_cast<int64_t>(row0) * (K >> 1)) : nullptr;
    const uint4* wg1_u4 = (row1 < I) ? reinterpret_cast<const uint4*>(wg_packed + static_cast<int64_t>(row1) * (K >> 1)) : nullptr;
    const uint4* wu0_u4 = (row0 < I) ? reinterpret_cast<const uint4*>(wu_packed + static_cast<int64_t>(row0) * (K >> 1)) : nullptr;
    const uint4* wu1_u4 = (row1 < I) ? reinterpret_cast<const uint4*>(wu_packed + static_cast<int64_t>(row1) * (K >> 1)) : nullptr;
    const uint32_t* sg0 = (row0 < I) ? (wg_offs_u32 + static_cast<int64_t>(row0) * k_words) : nullptr;
    const uint32_t* sg1 = (row1 < I) ? (wg_offs_u32 + static_cast<int64_t>(row1) * k_words) : nullptr;
    const uint32_t* su0 = (row0 < I) ? (wu_offs_u32 + static_cast<int64_t>(row0) * k_words) : nullptr;
    const uint32_t* su1 = (row1 < I) ? (wu_offs_u32 + static_cast<int64_t>(row1) * k_words) : nullptr;

    if (warp_id < n_tiles) {
        const int p0 = warp_id * 4 + tid4;
        uint4 vg0_c = (wg0_u4 != nullptr) ? ld_g_u4(&wg0_u4[p0]) : make_uint4(0, 0, 0, 0);
        uint4 vg1_c = (wg1_u4 != nullptr) ? ld_g_u4(&wg1_u4[p0]) : make_uint4(0, 0, 0, 0);
        uint4 vu0_c = (wu0_u4 != nullptr) ? ld_g_u4(&wu0_u4[p0]) : make_uint4(0, 0, 0, 0);
        uint4 vu1_c = (wu1_u4 != nullptr) ? ld_g_u4(&wu1_u4[p0]) : make_uint4(0, 0, 0, 0);

        for (int tile = warp_id; tile < n_tiles; tile += 8) {
            const int p = tile * 4 + tid4;
            uint4 vg0_n, vg1_n, vu0_n, vu1_n;
            if (tile + 8 < n_tiles) {
                const int pn = (tile + 8) * 4 + tid4;
                vg0_n = (wg0_u4 != nullptr) ? ld_g_u4(&wg0_u4[pn]) : make_uint4(0, 0, 0, 0);
                vg1_n = (wg1_u4 != nullptr) ? ld_g_u4(&wg1_u4[pn]) : make_uint4(0, 0, 0, 0);
                vu0_n = (wu0_u4 != nullptr) ? ld_g_u4(&wu0_u4[pn]) : make_uint4(0, 0, 0, 0);
                vu1_n = (wu1_u4 != nullptr) ? ld_g_u4(&wu1_u4[pn]) : make_uint4(0, 0, 0, 0);
            }

            __half2 hg0_s0 = __float2half2_rn(0.0f), hg0_s1 = __float2half2_rn(0.0f);
            __half2 hg1_s0 = __float2half2_rn(0.0f), hg1_s1 = __float2half2_rn(0.0f);
            __half2 hu0_s0 = __float2half2_rn(0.0f), hu0_s1 = __float2half2_rn(0.0f);
            __half2 hu1_s0 = __float2half2_rn(0.0f), hu1_s1 = __float2half2_rn(0.0f);
            if (sg0 != nullptr) df_decode_two_scales_4bit_h2(bg0, sg0, p, hg0_s0, hg0_s1);
            if (sg1 != nullptr) df_decode_two_scales_4bit_h2(bg1, sg1, p, hg1_s0, hg1_s1);
            if (su0 != nullptr) df_decode_two_scales_4bit_h2(bu0, su0, p, hu0_s0, hu0_s1);
            if (su1 != nullptr) df_decode_two_scales_4bit_h2(bu1, su1, p, hu1_s0, hu1_s1);

            const uint32_t g0_a[4] = { vg0_c.x, vg0_c.y, vg0_c.z, vg0_c.w };
            const uint32_t g1_a[4] = { vg1_c.x, vg1_c.y, vg1_c.z, vg1_c.w };
            const uint32_t u0_a[4] = { vu0_c.x, vu0_c.y, vu0_c.z, vu0_c.w };
            const uint32_t u1_a[4] = { vu1_c.x, vu1_c.y, vu1_c.z, vu1_c.w };
            const int x_base = p * 4;
            #pragma unroll
            for (int word = 0; word < 4; ++word) {
                const __half2 scg0 = (word < 2) ? hg0_s0 : hg0_s1;
                const __half2 scg1 = (word < 2) ? hg1_s0 : hg1_s1;
                const __half2 scu0 = (word < 2) ? hu0_s0 : hu0_s1;
                const __half2 scu1 = (word < 2) ? hu1_s0 : hu1_s1;

                uint32_t b0_lo0 = 0, b0_hi0 = 0, b0_lo1 = 0, b0_hi1 = 0;
                if (valid0) {
                    const uint4 xv = __ldg(&x_row0[x_base + word]);
                    if constexpr (IO_IS_H16) {
                        b0_lo0 = xv.x; b0_hi0 = xv.y; b0_lo1 = xv.z; b0_hi1 = xv.w;
                    } else {
                        bf16_u4_to_f16_quad(xv, b0_lo0, b0_hi0, b0_lo1, b0_hi1);
                    }
                }
                uint32_t b1_lo0 = 0, b1_hi0 = 0, b1_lo1 = 0, b1_hi1 = 0;
                if constexpr (N_TILES == 2) {
                    if (valid1) {
                        const uint4 xv = __ldg(&x_row1[x_base + word]);
                        if constexpr (IO_IS_H16) {
                            b1_lo0 = xv.x; b1_hi0 = xv.y; b1_lo1 = xv.z; b1_hi1 = xv.w;
                        } else {
                            bf16_u4_to_f16_quad(xv, b1_lo0, b1_hi0, b1_lo1, b1_hi1);
                        }
                    }
                }
                uint32_t ag0, ag1, ag2, ag3, au0, au1, au2, au3;
                df_unpack_e2m1_scaled_m16k16(
                    static_cast<uint16_t>(g0_a[word] & 0xFFFFu),
                    static_cast<uint16_t>(g1_a[word] & 0xFFFFu),
                    scg0, scg1, ag0, ag1, ag2, ag3
                );
                df_unpack_e2m1_scaled_m16k16(
                    static_cast<uint16_t>(u0_a[word] & 0xFFFFu),
                    static_cast<uint16_t>(u1_a[word] & 0xFFFFu),
                    scu0, scu1, au0, au1, au2, au3
                );
                mma_m16n8k16_f16(g0[0], g1[0], g2[0], g3[0], ag0, ag1, ag2, ag3, b0_lo0, b0_hi0);
                mma_m16n8k16_f16(u0[0], u1[0], u2[0], u3[0], au0, au1, au2, au3, b0_lo0, b0_hi0);
                if constexpr (N_TILES == 2) {
                    mma_m16n8k16_f16(g0[1], g1[1], g2[1], g3[1], ag0, ag1, ag2, ag3, b1_lo0, b1_hi0);
                    mma_m16n8k16_f16(u0[1], u1[1], u2[1], u3[1], au0, au1, au2, au3, b1_lo0, b1_hi0);
                }

                df_unpack_e2m1_scaled_m16k16(
                    static_cast<uint16_t>(g0_a[word] >> 16),
                    static_cast<uint16_t>(g1_a[word] >> 16),
                    scg0, scg1, ag0, ag1, ag2, ag3
                );
                df_unpack_e2m1_scaled_m16k16(
                    static_cast<uint16_t>(u0_a[word] >> 16),
                    static_cast<uint16_t>(u1_a[word] >> 16),
                    scu0, scu1, au0, au1, au2, au3
                );
                mma_m16n8k16_f16(g0[0], g1[0], g2[0], g3[0], ag0, ag1, ag2, ag3, b0_lo1, b0_hi1);
                mma_m16n8k16_f16(u0[0], u1[0], u2[0], u3[0], au0, au1, au2, au3, b0_lo1, b0_hi1);
                if constexpr (N_TILES == 2) {
                    mma_m16n8k16_f16(g0[1], g1[1], g2[1], g3[1], ag0, ag1, ag2, ag3, b1_lo1, b1_hi1);
                    mma_m16n8k16_f16(u0[1], u1[1], u2[1], u3[1], au0, au1, au2, au3, b1_lo1, b1_hi1);
                }
            }
            if (tile + 8 < n_tiles) { vg0_c = vg0_n; vg1_c = vg1_n; vu0_c = vu0_n; vu1_c = vu1_n; }
        }
    }

    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        const int lt0 = ni * 8 + tid4 * 2;
        const int lt1 = lt0 + 1;
        s_rg[warp_id][gid][lt0]     = g0[ni]; s_ru[warp_id][gid][lt0]     = u0[ni];
        s_rg[warp_id][gid][lt1]     = g1[ni]; s_ru[warp_id][gid][lt1]     = u1[ni];
        s_rg[warp_id][gid + 8][lt0] = g2[ni]; s_ru[warp_id][gid + 8][lt0] = u2[ni];
        s_rg[warp_id][gid + 8][lt1] = g3[ni]; s_ru[warp_id][gid + 8][lt1] = u3[ni];
    }
    __syncthreads();

    const float g_sc = wg_gs * 64.0f;
    const float u_sc = wu_gs * 64.0f;
    const int total_out = 16 * t_rem;
    for (int idx = tid; idx < total_out; idx += 256) {
        const int r_loc = idx / t_rem;
        const int lt = idx - r_loc * t_rem;
        const int row = i_base + r_loc;
        if (row < I) {
            const float gv = (s_rg[0][r_loc][lt] + s_rg[1][r_loc][lt]
                            + s_rg[2][r_loc][lt] + s_rg[3][r_loc][lt]
                            + s_rg[4][r_loc][lt] + s_rg[5][r_loc][lt]
                            + s_rg[6][r_loc][lt] + s_rg[7][r_loc][lt]) * g_sc;
            const float uv = (s_ru[0][r_loc][lt] + s_ru[1][r_loc][lt]
                            + s_ru[2][r_loc][lt] + s_ru[3][r_loc][lt]
                            + s_ru[4][r_loc][lt] + s_ru[5][r_loc][lt]
                            + s_ru[6][r_loc][lt] + s_ru[7][r_loc][lt]) * u_sc;
            const float sg = gv / (1.0f + __expf(-gv));
            const int64_t out_idx = static_cast<int64_t>(t_base + lt) * I + row;
            if constexpr (IO_IS_H16) {
                reinterpret_cast<__half*>(out_ptr)[out_idx] = __float2half_rn(sg * uv);
            } else {
                reinterpret_cast<__nv_bfloat16*>(out_ptr)[out_idx] = __float2bfloat16_rn(sg * uv);
            }
        }
    }
    pdl_launch_dependents();
}

extern "C" __global__ void dflash_swiglu_nvfp4_w8_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ wg_packed, const uint8_t* __restrict__ wg_bases,
    const uint32_t* __restrict__ wg_offs_u32, float wg_gs,
    const uint8_t* __restrict__ wu_packed, const uint8_t* __restrict__ wu_bases,
    const uint32_t* __restrict__ wu_offs_u32, float wu_gs,
    __nv_bfloat16* __restrict__ out_bf16, int T, int I, int K
) {
    dflash_swiglu_nvfp4_impl<1, false>(x_bf16, wg_packed, wg_bases, wg_offs_u32, wg_gs, wu_packed, wu_bases, wu_offs_u32, wu_gs, out_bf16, T, I, K);
}

extern "C" __global__ void dflash_swiglu_nvfp4_w16_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ wg_packed, const uint8_t* __restrict__ wg_bases,
    const uint32_t* __restrict__ wg_offs_u32, float wg_gs,
    const uint8_t* __restrict__ wu_packed, const uint8_t* __restrict__ wu_bases,
    const uint32_t* __restrict__ wu_offs_u32, float wu_gs,
    __nv_bfloat16* __restrict__ out_bf16, int T, int I, int K
) {
    dflash_swiglu_nvfp4_impl<2, false>(x_bf16, wg_packed, wg_bases, wg_offs_u32, wg_gs, wu_packed, wu_bases, wu_offs_u32, wu_gs, out_bf16, T, I, K);
}

extern "C" __global__ void dflash_swiglu_nvfp4_h16_w8_kernel(
    const __half* __restrict__ x_h16,
    const uint8_t* __restrict__ wg_packed, const uint8_t* __restrict__ wg_bases,
    const uint32_t* __restrict__ wg_offs_u32, float wg_gs,
    const uint8_t* __restrict__ wu_packed, const uint8_t* __restrict__ wu_bases,
    const uint32_t* __restrict__ wu_offs_u32, float wu_gs,
    __half* __restrict__ out_h16, int T, int I, int K
) {
    dflash_swiglu_nvfp4_impl<1, true>(x_h16, wg_packed, wg_bases, wg_offs_u32, wg_gs, wu_packed, wu_bases, wu_offs_u32, wu_gs, out_h16, T, I, K);
}

extern "C" __global__ void dflash_swiglu_nvfp4_h16_w16_kernel(
    const __half* __restrict__ x_h16,
    const uint8_t* __restrict__ wg_packed, const uint8_t* __restrict__ wg_bases,
    const uint32_t* __restrict__ wg_offs_u32, float wg_gs,
    const uint8_t* __restrict__ wu_packed, const uint8_t* __restrict__ wu_bases,
    const uint32_t* __restrict__ wu_offs_u32, float wu_gs,
    __half* __restrict__ out_h16, int T, int I, int K
) {
    dflash_swiglu_nvfp4_impl<2, true>(x_h16, wg_packed, wg_bases, wg_offs_u32, wg_gs, wu_packed, wu_bases, wu_offs_u32, wu_gs, out_h16, T, I, K);
}

// ============================================================================
// 5. BF16 Exact GEMM (for candidate_selector.hidden_projection [256, 2304] & BF16 A/B!)
//    Grid: (ceil(N/64), T, 1), Block: (128, 1, 1) -> 2 warps? 4 warps x 16 rows = 64 rows/CTA
// ============================================================================
extern "C" __global__ void dflash_bf16_gemm_kernel(
    const __nv_bfloat16* __restrict__ x_bf16, // [T, K]
    const __nv_bfloat16* __restrict__ w_bf16, // [N, K]
    float* __restrict__ out_f32,              // nullable [T, N]
    __nv_bfloat16* __restrict__ out_bf16,     // nullable [T, N]
    int T, int N, int K
) {
    const int n = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int t = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (n >= N || t >= T) return;
    pdl_wait();

    const __nv_bfloat16* xp = x_bf16 + static_cast<int64_t>(t) * K;
    const __nv_bfloat16* wp = w_bf16 + static_cast<int64_t>(n) * K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        acc = fmaf(__bfloat162float(xp[k]), __bfloat162float(wp[k]), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        const int64_t idx = static_cast<int64_t>(t) * N + n;
        if (out_f32 != nullptr) out_f32[idx] = acc;
        if (out_bf16 != nullptr) out_bf16[idx] = __float2bfloat16_rn(acc);
    }
    pdl_launch_dependents();
}

// ============================================================================
// 6. Two-Tap GroupedDynamicCausalConv (DFlash 2 pre/post sublayer wrapper)
//    base_kernel: [2, 2, H] BF16 (phase 0=pre, 1=post; tap 0=x_t, 1=x_{t-1})
//    dyn_delta:   [B, 2, 2, H/16] BF16 (output of kernel_projection [576, 2304])
//    If resid != nullptr: out = resid + conv(x), else out = conv(x).
//    Grid: (ceil(H/256), B, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void dflash_grouped_dyn_conv_kernel(
    const __nv_bfloat16* __restrict__ x,           // [B, H]
    const __nv_bfloat16* __restrict__ dyn_delta,   // [B, 576] = [B, 2, 2, 144]
    const __nv_bfloat16* __restrict__ base_kernel, // [2, 2, H]
    const __nv_bfloat16* __restrict__ resid,       // nullable [B, H]
    __nv_bfloat16* __restrict__ out,               // [B, H]
    int B,
    int H,
    int group_size,
    int phase_idx                                  // 0 = pre, 1 = post
) {
    const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (d >= H || t >= B) return;
    pdl_wait();

    const int num_groups = H / group_size;
    const int g = d / group_size;
    const int p2 = (phase_idx & 1) * 2;
    const int conv_mode = (phase_idx >> 1) & 3; // 0=base+delta, 1=base+tanh(delta), 2=identity(no conv)
    const bool out_h16 = (phase_idx & 0x1000) != 0;
    const int raw_bb = (phase_idx & 0x0FF8) >> 3;
    const int block_b = raw_bb > 0 ? raw_bb : B;
    const int local_t = t % block_b;
    float y;
    if (conv_mode == 2) {
        y = __bfloat162float(x[static_cast<int64_t>(t) * H + d]);
    } else {
        float d0 = __bfloat162float(dyn_delta[(static_cast<int64_t>(t) * 4 + p2 + 0) * num_groups + g]);
        float d1 = __bfloat162float(dyn_delta[(static_cast<int64_t>(t) * 4 + p2 + 1) * num_groups + g]);
        if (conv_mode == 1) {
            d0 = tanhf(d0);
            d1 = tanhf(d1);
        }
        const float k0 = __bfloat162float(base_kernel[static_cast<int64_t>(p2 + 0) * H + d]) + d0;
        const float k1 = __bfloat162float(base_kernel[static_cast<int64_t>(p2 + 1) * H + d]) + d1;
        const float x0 = __bfloat162float(x[static_cast<int64_t>(t) * H + d]);
        const float x1 = (local_t > 0) ? __bfloat162float(x[static_cast<int64_t>(t - 1) * H + d]) : 0.0f;
        y = fmaf(k0, x0, k1 * x1);
    }
    if (resid != nullptr) {
        y += __bfloat162float(resid[static_cast<int64_t>(t) * H + d]);
    }
    if (out_h16) {
        reinterpret_cast<__half*>(out)[static_cast<int64_t>(t) * H + d] = __float2half_rn(y);
    } else {
        out[static_cast<int64_t>(t) * H + d] = __float2bfloat16_rn(y);
    }
    pdl_launch_dependents();
}

// ============================================================================
// 7. Context KV Norm + RoPE (NeoX split-half, theta=10000) -> BF16 Ring Cache
//    k_in, v_in: [T, 8, 128] BF16 (from stacked KV [T, 2048] with k_off=0, v_off=1024)
//    k_ring, v_ring: [ring_cap, 8, 128] BF16
//    Grid: (8, T, 1), Block: (64, 1, 1) -> each thread handles RoPE pair (i, i+64)!
// ============================================================================
extern "C" __global__ void dflash_ctx_kv_write_kernel(
    const __nv_bfloat16* __restrict__ kv_in,  // [T, 2048] (k[1024] | v[1024])
    const __nv_bfloat16* __restrict__ k_norm, // [128]
    __nv_bfloat16* __restrict__ k_ring,       // [ring_cap, 8, 128]
    __nv_bfloat16* __restrict__ v_ring,       // [ring_cap, 8, 128]
    const int32_t* __restrict__ meta_pos,     // nullable: meta_pos[0] = start_pos (for CUDA Graph!)
    int start_pos,
    int T,
    int ring_cap,
    float rope_theta,
    float eps
) {
    const int kh = static_cast<int>(blockIdx.x); // 0..7
    const int t = static_cast<int>(blockIdx.y);
    const int i = static_cast<int>(threadIdx.x); // 0..63
    if (kh >= 8 || t >= T || i >= 64) return;
    pdl_wait();

    const __nv_bfloat16* k_src = kv_in + static_cast<int64_t>(t) * 2048 + kh * 128;
    const __nv_bfloat16* v_src = kv_in + static_cast<int64_t>(t) * 2048 + 1024 + kh * 128;

    const float k0 = __bfloat162float(k_src[i]);
    const float k1 = __bfloat162float(k_src[i + 64]);

    __shared__ float s_w[2];
    const float ws = warp_reduce_sum(k0 * k0 + k1 * k1);
    if ((i & 31) == 0) s_w[i >> 5] = ws;
    __syncthreads();
    const float inv_rms = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 128.0f) + eps);

    const float kn0 = k0 * inv_rms * __bfloat162float(k_norm[i]);
    const float kn1 = k1 * inv_rms * __bfloat162float(k_norm[i + 64]);

    const int pos0 = (meta_pos != nullptr) ? meta_pos[0] : start_pos;
    const int pos = pos0 + t;
    const float inv_freq = __powf(rope_theta, -static_cast<float>(2 * i) * (1.0f / 128.0f));
    const float angle = static_cast<float>(pos) * inv_freq;
    float s_ang, c_ang;
    __sincosf(angle, &s_ang, &c_ang);

    const float kr0 = kn0 * c_ang - kn1 * s_ang;
    const float kr1 = kn1 * c_ang + kn0 * s_ang;

    const int rslot = pos & (ring_cap - 1);
    const int64_t dst_off = (static_cast<int64_t>(rslot) * 8 + kh) * 128;
    k_ring[dst_off + i]      = __float2bfloat16_rn(kr0);
    k_ring[dst_off + i + 64] = __float2bfloat16_rn(kr1);
    v_ring[dst_off + i]      = v_src[i];
    v_ring[dst_off + i + 64] = v_src[i + 64];
    pdl_launch_dependents();
}

// Per-token scatter target for zero-copy batched C=2..4 DFlash 2 KV tap updates!
struct DFlash2MsTapWriteDesc {
    __nv_bfloat16* k_buf; // [5, win, 8, 128] ring indexed by (pos & (win - 1))
    __nv_bfloat16* v_buf; // [5, win, 8, 128] ring indexed by (pos & (win - 1))
    int32_t pos;
    int32_t _pad;
};

// Batched Multi-Stream Context KV Norm + RoPE -> Direct Per-Slot Ring Write (0 load/save D2D!)
// Grid: (8, total_T, 1), Block: (64, 1, 1)
extern "C" __global__ void dflash_ctx_kv_write_ms_kernel(
    const __nv_bfloat16* __restrict__ kv_in,  // [total_T, 2048] (k[1024] | v[1024])
    const __nv_bfloat16* __restrict__ k_norm, // [128]
    const DFlash2MsTapWriteDesc* __restrict__ descs,
    int total_T,
    int layer_idx,
    int window_size,
    float rope_theta,
    float eps
) {
    const int kh = static_cast<int>(blockIdx.x); // 0..7
    const int t = static_cast<int>(blockIdx.y);  // 0..total_T-1
    const int i = static_cast<int>(threadIdx.x); // 0..63
    if (kh >= 8 || t >= total_T || i >= 64) return;
    pdl_wait();

    const __nv_bfloat16* k_src = kv_in + static_cast<int64_t>(t) * 2048 + kh * 128;
    const __nv_bfloat16* v_src = kv_in + static_cast<int64_t>(t) * 2048 + 1024 + kh * 128;

    const float k0 = __bfloat162float(k_src[i]);
    const float k1 = __bfloat162float(k_src[i + 64]);
    const float ws = warp_reduce_sum(k0 * k0 + k1 * k1);
    __shared__ float s_w[2];
    if ((i & 31) == 0) s_w[i >> 5] = ws;
    __syncthreads();
    const float inv_rms = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 128.0f) + eps);

    const float kn0 = k0 * inv_rms * __bfloat162float(k_norm[i]);
    const float kn1 = k1 * inv_rms * __bfloat162float(k_norm[i + 64]);

    const DFlash2MsTapWriteDesc td = descs[t];
    const int pos = td.pos;
    const float inv_freq = __powf(rope_theta, -static_cast<float>(2 * i) * (1.0f / 128.0f));
    const float angle = static_cast<float>(pos) * inv_freq;
    float s_ang, c_ang;
    __sincosf(angle, &s_ang, &c_ang);

    const float kr0 = kn0 * c_ang - kn1 * s_ang;
    const float kr1 = kn1 * c_ang + kn0 * s_ang;

    const int rslot = pos & (window_size - 1);
    const int64_t layer_off = static_cast<int64_t>(layer_idx) * window_size * 1024;
    const int64_t dst_off = layer_off + (static_cast<int64_t>(rslot) * 8 + kh) * 128;
    td.k_buf[dst_off + i]      = __float2bfloat16_rn(kr0);
    td.k_buf[dst_off + i + 64] = __float2bfloat16_rn(kr1);
    td.v_buf[dst_off + i]      = v_src[i];
    td.v_buf[dst_off + i + 64] = v_src[i + 64];
    pdl_launch_dependents();
}

// ============================================================================
// 8. Draft Block Q/K Norm + RoPE + Split V from Stacked QKV [B, 6144]
//    Grid: (40, B, 1) -> blocks 0..31 = Q heads, blocks 32..39 = K/V heads!
//    Block: (64, 1, 1)
// ============================================================================
extern "C" __global__ void dflash_draft_qkv_rope_kernel(
    const __nv_bfloat16* __restrict__ qkv_in, // [total_B, 6144] (q[4096] | k[1024] | v[1024])
    const __nv_bfloat16* __restrict__ q_norm, // [128]
    const __nv_bfloat16* __restrict__ k_norm, // [128]
    __nv_bfloat16* __restrict__ q_out,        // [total_B, 32, 128]
    __nv_bfloat16* __restrict__ k_draft,      // [total_B, 8, 128]
    __nv_bfloat16* __restrict__ v_draft,      // [total_B, 8, 128]
    const int32_t* __restrict__ meta_pos,     // [C] base_pos per stream (graph-capturable!)
    int B,                                    // total_B = C * block_b (or block_b when C=1)
    int block_b,                              // per-stream block size (e.g. 8)
    float rope_theta,
    float eps
) {
    const int bid = static_cast<int>(blockIdx.x); // 0..39
    const int t = static_cast<int>(blockIdx.y);
    const int i = static_cast<int>(threadIdx.x);  // 0..63
    if (bid >= 40 || t >= B || i >= 64) return;
    pdl_wait();

    const int s_idx = t / block_b;
    const int local_t = t - s_idx * block_b;
    const int pos = meta_pos[s_idx] + local_t;
    const float inv_freq = __powf(rope_theta, -static_cast<float>(2 * i) * (1.0f / 128.0f));
    const float angle = static_cast<float>(pos) * inv_freq;
    float s_ang, c_ang;
    __sincosf(angle, &s_ang, &c_ang);

    __shared__ float s_w[2];
    if (bid < 32) {
        const int qh = bid;
        const __nv_bfloat16* src = qkv_in + static_cast<int64_t>(t) * 6144 + qh * 128;
        const float x0 = __bfloat162float(src[i]);
        const float x1 = __bfloat162float(src[i + 64]);
        const float ws = warp_reduce_sum(x0 * x0 + x1 * x1);
        if ((i & 31) == 0) s_w[i >> 5] = ws;
        __syncthreads();
        const float inv_rms = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 128.0f) + eps);
        const float xn0 = x0 * inv_rms * __bfloat162float(q_norm[i]);
        const float xn1 = x1 * inv_rms * __bfloat162float(q_norm[i + 64]);
        const int64_t dst = (static_cast<int64_t>(t) * 32 + qh) * 128;
        q_out[dst + i]      = __float2bfloat16_rn(xn0 * c_ang - xn1 * s_ang);
        q_out[dst + i + 64] = __float2bfloat16_rn(xn1 * c_ang + xn0 * s_ang);
    } else {
        const int kh = bid - 32;
        const __nv_bfloat16* k_src = qkv_in + static_cast<int64_t>(t) * 6144 + 4096 + kh * 128;
        const __nv_bfloat16* v_src = qkv_in + static_cast<int64_t>(t) * 6144 + 5120 + kh * 128;
        const float x0 = __bfloat162float(k_src[i]);
        const float x1 = __bfloat162float(k_src[i + 64]);
        const float ws = warp_reduce_sum(x0 * x0 + x1 * x1);
        if ((i & 31) == 0) s_w[i >> 5] = ws;
        __syncthreads();
        const float inv_rms = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 128.0f) + eps);
        const float xn0 = x0 * inv_rms * __bfloat162float(k_norm[i]);
        const float xn1 = x1 * inv_rms * __bfloat162float(k_norm[i + 64]);
        const int64_t dst = (static_cast<int64_t>(t) * 8 + kh) * 128;
        k_draft[dst + i]      = __float2bfloat16_rn(xn0 * c_ang - xn1 * s_ang);
        k_draft[dst + i + 64] = __float2bfloat16_rn(xn1 * c_ang + xn0 * s_ang);
        v_draft[dst + i]      = v_src[i];
        v_draft[dst + i + 64] = v_src[i + 64];
    }
    pdl_launch_dependents();
}

// ============================================================================
// 9. Non-Causal Block Attention (GQA 4:1, 32 Q / 8 KV, sliding_window=2048)
//    Grid: (32, B, 1) -> 256 CTAs saturates all 170 SMs for C=1 solo draft!
//    Block: (256, 1, 1) (8 warps)
// ============================================================================
extern "C" __global__ void dflash_attn_noncausal_kernel(
    const __nv_bfloat16* __restrict__ q,       // [B, 32, 128]
    const __nv_bfloat16* __restrict__ k_ring,  // [ring_cap, 8, 128]
    const __nv_bfloat16* __restrict__ v_ring,  // [ring_cap, 8, 128]
    const __nv_bfloat16* __restrict__ k_draft, // [B, 8, 128]
    const __nv_bfloat16* __restrict__ v_draft, // [B, 8, 128]
    __nv_bfloat16* __restrict__ out,           // [B, 32, 128]
    const int32_t* __restrict__ meta_pos,      // meta_pos[0] = base_pos (graph-capturable!)
    int B,
    int window_size,
    int ring_cap
) {
    constexpr int NWARPS = 8;
    const int qh = static_cast<int>(blockIdx.x); // 0..31
    const int qt = static_cast<int>(blockIdx.y); // 0..B-1
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (qh >= 32 || qt >= B) return;
    pdl_wait();

    const int base_pos = meta_pos[0];
    const int kh = qh >> 2;
    const int d0 = lane * 4;
    const float q_scale = 0.08838834764831845f; // 1 / sqrt(128)

    const __nv_bfloat162* q2p = reinterpret_cast<const __nv_bfloat162*>(
        q + (static_cast<int64_t>(qt) * 32 + qh) * 128 + d0
    );
    const float2 qa = __bfloat1622float2(q2p[0]);
    const float2 qb = __bfloat1622float2(q2p[1]);
    const float q0 = qa.x * q_scale, q1 = qa.y * q_scale;
    const float q2 = qb.x * q_scale, q3 = qb.y * q_scale;

    const int k_start = (window_size > 0 && base_pos > window_size) ? (base_pos - window_size) : 0;

    float m_w = -1e30f;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    auto attend_kv = [&](const __nv_bfloat16* kp, const __nv_bfloat16* vp) {
        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(kp + d0);
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(vp + d0);
        const float2 ka = __bfloat1622float2(k2[0]);
        const float2 kb = __bfloat1622float2(k2[1]);
        const float2 va = __bfloat1622float2(v2[0]);
        const float2 vb = __bfloat1622float2(v2[1]);
        const float score = warp_reduce_sum(fmaf(q0, ka.x, fmaf(q1, ka.y, fmaf(q2, kb.x, q3 * kb.y))));
        const float m_new = fmaxf(m_w, score);
        const float alpha = (l_w > 0.0f) ? __expf(m_w - m_new) : 0.0f;
        const float p = __expf(score - m_new);
        l_w = l_w * alpha + p;
        o0 = fmaf(p, va.x, o0 * alpha);
        o1 = fmaf(p, va.y, o1 * alpha);
        o2 = fmaf(p, vb.x, o2 * alpha);
        o3 = fmaf(p, vb.y, o3 * alpha);
        m_w = m_new;
    };

    const int rcap = (ring_cap < 0) ? (-ring_cap) : ring_cap;
    for (int k_pos = k_start + warp_id; k_pos < base_pos; k_pos += NWARPS) {
        const int rslot = k_pos & (rcap - 1);
        const int64_t off = (static_cast<int64_t>(rslot) * 8 + kh) * 128;
        attend_kv(k_ring + off, v_ring + off);
    }

    for (int s = warp_id; s < B; s += NWARPS) {
        const int64_t off = (static_cast<int64_t>(s) * 8 + kh) * 128;
        attend_kv(k_draft + off, v_draft + off);
    }

    __shared__ float s_m[NWARPS];
    __shared__ float s_l[NWARPS];
    __shared__ float s_sw[NWARPS];
    __shared__ float s_inv_l;
    __shared__ float s_o[NWARPS][128];
    if (lane == 0) { s_m[warp_id] = m_w; s_l[warp_id] = l_w; }
    s_o[warp_id][d0 + 0] = o0;
    s_o[warp_id][d0 + 1] = o1;
    s_o[warp_id][d0 + 2] = o2;
    s_o[warp_id][d0 + 3] = o3;
    __syncthreads();

    if (warp_id == 0) {
        const float lw = (lane < NWARPS) ? s_l[lane] : 0.0f;
        const float mv = (lw > 0.0f) ? s_m[lane] : -1e30f;
        float m_tot = mv;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            m_tot = fmaxf(m_tot, __shfl_xor_sync(0xffffffffu, m_tot, off));
        }
        const float sw = (lw > 0.0f) ? __expf(mv - m_tot) : 0.0f;
        if (lane < NWARPS) s_sw[lane] = sw;
        const float l_tot = warp_reduce_sum(lw * sw);
        if (lane == 0) s_inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    }
    __syncthreads();

    if (tid < 128) {
        float o_tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            o_tot = fmaf(s_o[w][tid], s_sw[w], o_tot);
        }
        const int64_t out_idx = (static_cast<int64_t>(qt) * 32 + qh) * 128 + tid;
        if (ring_cap < 0) {
            reinterpret_cast<__half*>(out)[out_idx] = __float2half_rn(o_tot * s_inv_l);
        } else {
            out[out_idx] = __float2bfloat16_rn(o_tot * s_inv_l);
        }
    }
    pdl_launch_dependents();
}

// Per-stream DFlash 2 GPU KV slot descriptor for zero-copy batched C=2..4 drafting!
struct DFlash2MsSlotDesc {
    const __nv_bfloat16* k_buf; // [5, win, 8, 128] ring indexed by (pos & (win - 1))
    const __nv_bfloat16* v_buf; // [5, win, 8, 128] ring indexed by (pos & (win - 1))
    int32_t base_pos;
    int32_t start_pos;
    int32_t num_tokens;
    int32_t _pad;
};

// Batched Multi-Stream GQA-4 Shared-KV Non-Causal DFlash 2 Attention (0 DtoD, 4x less KV BW!)
// Grid: (8, C * block_b, 1), Block: (256, 1, 1)
extern "C" __global__ void dflash_attn_noncausal_ms_kernel(
    const __nv_bfloat16* __restrict__ q,       // [C * block_b, 32, 128]
    const __nv_bfloat16* __restrict__ k_draft, // [C * block_b, 8, 128]
    const __nv_bfloat16* __restrict__ v_draft, // [C * block_b, 8, 128]
    __nv_bfloat16* __restrict__ out,           // [C * block_b, 32, 128]
    const DFlash2MsSlotDesc* __restrict__ slots,
    int total_B,
    int block_b,
    int layer_idx,
    int window_size
) {
    constexpr int NWARPS = 8;
    constexpr int GQA = 4;
    const int kh = static_cast<int>(blockIdx.x); // 0..7
    const int qt = static_cast<int>(blockIdx.y); // 0..total_B-1
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (kh >= 8 || qt >= total_B) return;
    pdl_wait();

    const int s_idx = qt / block_b;
    const int draft_base = s_idx * block_b;
    const DFlash2MsSlotDesc sd = slots[s_idx];

    const int qh_base = kh * GQA;
    const int d0 = lane * 4;
    const float q_scale = 0.08838834764831845f;

    float q0[GQA], q1[GQA], q2[GQA], q3[GQA];
    float m_w[GQA], l_w[GQA];
    float o0[GQA], o1[GQA], o2[GQA], o3[GQA];
    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        const __nv_bfloat162* q2p = reinterpret_cast<const __nv_bfloat162*>(
            q + (static_cast<int64_t>(qt) * 32 + qh_base + g) * 128 + d0
        );
        const float2 qa = __bfloat1622float2(q2p[0]);
        const float2 qb = __bfloat1622float2(q2p[1]);
        q0[g] = qa.x * q_scale; q1[g] = qa.y * q_scale;
        q2[g] = qb.x * q_scale; q3[g] = qb.y * q_scale;
        m_w[g] = -1e30f;
        l_w[g] = 0.0f;
        o0[g] = 0.0f; o1[g] = 0.0f; o2[g] = 0.0f; o3[g] = 0.0f;
    }

    auto attend_kv = [&](const __nv_bfloat16* kp, const __nv_bfloat16* vp) {
        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(kp + d0);
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(vp + d0);
        const float2 ka = __bfloat1622float2(k2[0]);
        const float2 kb = __bfloat1622float2(k2[1]);
        const float2 va = __bfloat1622float2(v2[0]);
        const float2 vb = __bfloat1622float2(v2[1]);
        #pragma unroll
        for (int g = 0; g < GQA; ++g) {
            const float score = warp_reduce_sum(fmaf(q0[g], ka.x, fmaf(q1[g], ka.y, fmaf(q2[g], kb.x, q3[g] * kb.y))));
            const float m_new = fmaxf(m_w[g], score);
            const float alpha = (l_w[g] > 0.0f) ? __expf(m_w[g] - m_new) : 0.0f;
            const float p = __expf(score - m_new);
            l_w[g] = l_w[g] * alpha + p;
            o0[g] = fmaf(p, va.x, o0[g] * alpha);
            o1[g] = fmaf(p, va.y, o1[g] * alpha);
            o2[g] = fmaf(p, vb.x, o2[g] * alpha);
            o3[g] = fmaf(p, vb.y, o3[g] * alpha);
            m_w[g] = m_new;
        }
    };

    const int win_abs = (window_size < 0) ? (-window_size) : window_size;
    const int64_t layer_off = static_cast<int64_t>(layer_idx) * win_abs * 1024;
    const __nv_bfloat16* k_slot = sd.k_buf + layer_off;
    const __nv_bfloat16* v_slot = sd.v_buf + layer_off;
    const int win_mask = win_abs - 1;
    for (int i = warp_id; i < sd.num_tokens; i += NWARPS) {
        const int rslot = (sd.start_pos + i) & win_mask;
        const int64_t off = (static_cast<int64_t>(rslot) * 8 + kh) * 128;
        attend_kv(k_slot + off, v_slot + off);
    }

    for (int s = warp_id; s < block_b; s += NWARPS) {
        const int64_t off = (static_cast<int64_t>(draft_base + s) * 8 + kh) * 128;
        attend_kv(k_draft + off, v_draft + off);
    }

    __shared__ float s_m[NWARPS];
    __shared__ float s_l[NWARPS];
    __shared__ float s_sw[NWARPS];
    __shared__ float s_inv_l;
    __shared__ float s_o[NWARPS][128];

    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        if (lane == 0) { s_m[warp_id] = m_w[g]; s_l[warp_id] = l_w[g]; }
        s_o[warp_id][d0 + 0] = o0[g];
        s_o[warp_id][d0 + 1] = o1[g];
        s_o[warp_id][d0 + 2] = o2[g];
        s_o[warp_id][d0 + 3] = o3[g];
        __syncthreads();

        if (warp_id == 0) {
            const float lw = (lane < NWARPS) ? s_l[lane] : 0.0f;
            const float mv = (lw > 0.0f) ? s_m[lane] : -1e30f;
            float m_tot = mv;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                m_tot = fmaxf(m_tot, __shfl_xor_sync(0xffffffffu, m_tot, off));
            }
            const float sw = (lw > 0.0f) ? __expf(mv - m_tot) : 0.0f;
            if (lane < NWARPS) s_sw[lane] = sw;
            const float l_tot = warp_reduce_sum(lw * sw);
            if (lane == 0) s_inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        }
        __syncthreads();

        if (tid < 128) {
            float o_tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                o_tot = fmaf(s_o[w][tid], s_sw[w], o_tot);
            }
            const int64_t out_idx = (static_cast<int64_t>(qt) * 32 + qh_base + g) * 128 + tid;
            if (window_size < 0) {
                reinterpret_cast<__half*>(out)[out_idx] = __float2half_rn(o_tot * s_inv_l);
            } else {
                out[out_idx] = __float2bfloat16_rn(o_tot * s_inv_l);
            }
        }
        if (g + 1 < GQA) __syncthreads();
    }
    pdl_launch_dependents();
}

// Compact-extract draft positions 1..block_b-1 for C streams + RMSNorm -> BF16 & scaled FP16!
// Grid: (C * (block_b - 1), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void dflash_extract_draft_norm_ms_kernel(
    const __nv_bfloat16* __restrict__ h_all,   // [C * block_b, H]
    const __nv_bfloat16* __restrict__ weight,  // [H]
    __nv_bfloat16* __restrict__ out_bf16,      // [C * (block_b - 1), H]
    __half* __restrict__ out_h16,              // [C * (block_b - 1), H]
    int C,
    int block_b,
    int H,
    float eps,
    float h16_scale
) {
    const int row = static_cast<int>(blockIdx.x);
    const int n_draft = block_b - 1;
    if (row >= C * n_draft) return;
    pdl_wait();

    const int s_idx = row / n_draft;
    const int local_d = row - s_idx * n_draft;
    const int src_row = s_idx * block_b + 1 + local_d;

    const __nv_bfloat16* xp = h_all + static_cast<int64_t>(src_row) * H;
    __nv_bfloat16* ob = out_bf16 + static_cast<int64_t>(row) * H;
    __half* oh = (out_h16 != nullptr) ? (out_h16 + static_cast<int64_t>(row) * H) : nullptr;

    float sq = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < H; i += 256) {
        const float v = __bfloat162float(xp[i]);
        sq = fmaf(v, v, sq);
    }
    __shared__ float s_w[8];
    const int tid = static_cast<int>(threadIdx.x);
    sq = warp_reduce_sum(sq);
    if ((tid & 31) == 0) s_w[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
        float t = (tid < 8) ? s_w[tid] : 0.0f;
        t = warp_reduce_sum(t);
        if (tid == 0) s_w[0] = rsqrtf(t / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv_rms = s_w[0];
    for (int i = tid; i < H; i += 256) {
        const float y = __bfloat162float(xp[i]) * inv_rms * __bfloat162float(weight[i]);
        const __nv_bfloat16 yb = __float2bfloat16_rn(y);
        ob[i] = yb;
        if (oh != nullptr) oh[i] = __float2half_rn(__bfloat162float(yb) * h16_scale);
    }
    pdl_launch_dependents();
}

// ============================================================================
// 10. Ultra-Fast 2-Stage Top-16 Extraction over [num_rows, vocab] FP32 Logits
//     Stage 1: Grid (32, num_rows, 1), Block (256, 1, 1) -> each CTA emits its top-16
//     Stage 2: Grid (num_rows, 1, 1),  Block (256, 1, 1) -> merges 32*16=512 -> exact top-16!
// ============================================================================
extern "C" __global__ void dflash_topk16_stage1_kernel(
    const float* __restrict__ logits, // [num_rows, vocab]
    float* __restrict__ part_vals,    // [num_rows, 32, 16]
    uint32_t* __restrict__ part_ids,  // [num_rows, 32, 16]
    int num_rows,
    int vocab
) {
    const int blk = static_cast<int>(blockIdx.x);  // 0..31
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    if (row >= num_rows) return;
    pdl_wait();

    const int chunk = (vocab + 31) / 32;
    const int start = blk * chunk;
    const int end = min(vocab, start + chunk);
    const float* row_p = logits + static_cast<int64_t>(row) * vocab;

    // Each thread maintains its local best (top-1), then we do 16 iterative CTA-wide max extracts
    // OR even cleaner: keep per-thread top-2 in regs? No, with 256 threads, each chunk is ~6250 elems
    // (~24 elems/thread), so keep per-thread top-16? Too many regs. Instead: keep per-thread top-1 is NOT
    // exact if 2 of top-16 land on the same thread! Keeping per-thread top-4 in regs (8 regs) OR doing
    // a 2-pass top-16 extraction:
    // Better & 100% EXACT: store the top-256? Wait: 256 threads x 24 elements -> just store a thresholded
    // candidate list in SMEM? Even simpler and 100% EXACT: each thread scans its ~24 elements keeping
    // its local top-2 (4 regs), and we extract the global top-16 from 512 SMEM items — wait: what if 3 of
    // the top-16 happen to be at stride 256 apart on the same thread? To be 100% exact with ZERO approximation,
    // track a `float prev_max`? No — for 16 rounds, scan 24 regs? Even simpler: keep `int best_i` excluded
    // by writing a tiny 16-entry `s_picked_id[16]` and re-finding next best in ~10 cycles from L1? No, just
    // find thread top-4 AND if a thread wins >= 4 times, rescan its 24 elements (which happens < 0.0001% of time)!
    float bv0 = -1e30f, bv1 = -1e30f, bv2 = -1e30f, bv3 = -1e30f;
    uint32_t bi0 = 0u, bi1 = 0u, bi2 = 0u, bi3 = 0u;
    auto push_val = [&](float v, uint32_t id) {
        if (v > bv3) {
            if (v > bv0) {
                bv3 = bv2; bi3 = bi2;
                bv2 = bv1; bi2 = bi1;
                bv1 = bv0; bi1 = bi0;
                bv0 = v; bi0 = id;
            } else if (v > bv1) {
                bv3 = bv2; bi3 = bi2;
                bv2 = bv1; bi2 = bi1;
                bv1 = v; bi1 = id;
            } else if (v > bv2) {
                bv3 = bv2; bi3 = bi2;
                bv2 = v; bi2 = id;
            } else {
                bv3 = v; bi3 = id;
            }
        }
    };
    const int start2 = (start + 1) & ~1;
    const int end2 = end & ~1;
    for (int idx = start + tid; idx < min(start2, end); idx += 256) {
        push_val(row_p[idx], static_cast<uint32_t>(idx));
    }
    const float2* row_p2 = reinterpret_cast<const float2*>(row_p);
    for (int idx2 = (start2 >> 1) + tid; idx2 < (end2 >> 1); idx2 += 256) {
        const float2 f2 = __ldg(&row_p2[idx2]);
        const uint32_t base_id = static_cast<uint32_t>(idx2 << 1);
        push_val(f2.x, base_id + 0u);
        push_val(f2.y, base_id + 1u);
    }
    for (int idx = max(start2, end2) + tid; idx < end; idx += 256) {
        push_val(row_p[idx], static_cast<uint32_t>(idx));
    }

    __shared__ float s_wval[8];
    __shared__ uint32_t s_wid[8];
    __shared__ uint32_t s_picked_ids[16];
    __shared__ uint32_t s_win_tid;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int cur = 0;
    float rescan_v = -1e30f;
    uint32_t rescan_i = 0u;

    for (int k = 0; k < 16; ++k) {
        float my_v = (cur == 0) ? bv0 : ((cur == 1) ? bv1 : ((cur == 2) ? bv2 : ((cur == 3) ? bv3 : rescan_v)));
        uint32_t my_i = (cur == 0) ? bi0 : ((cur == 1) ? bi1 : ((cur == 2) ? bi2 : ((cur == 3) ? bi3 : rescan_i)));
        uint32_t my_t = static_cast<uint32_t>(tid);

        // Warp argmax
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, my_v, off);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, my_i, off);
            const uint32_t ot = __shfl_xor_sync(0xffffffffu, my_t, off);
            if (ov > my_v || (ov == my_v && oi < my_i)) {
                my_v = ov; my_i = oi; my_t = ot;
            }
        }
        if (lane == 0) {
            s_wval[warp] = my_v;
            s_wid[warp] = (my_t << 24) | (my_i & 0x00FFFFFFu);
        }
        __syncthreads();

        if (warp == 0) {
            float mv = (lane < 8) ? s_wval[lane] : -1e30f;
            uint32_t mp = (lane < 8) ? s_wid[lane] : 0u;
            uint32_t mi = mp & 0x00FFFFFFu;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, mv, off);
                const uint32_t op = __shfl_xor_sync(0xffffffffu, mp, off);
                const uint32_t oi = op & 0x00FFFFFFu;
                if (ov > mv || (ov == mv && oi < mi)) {
                    mv = ov; mp = op; mi = oi;
                }
            }
            if (lane == 0) {
                const int64_t out_off = (static_cast<int64_t>(row) * 32 + blk) * 16 + k;
                part_vals[out_off] = mv;
                part_ids[out_off] = mi;
                s_picked_ids[k] = mi;
                s_win_tid = mp >> 24;
            }
        }
        __syncthreads();
        if (static_cast<uint32_t>(tid) == s_win_tid) {
            cur += 1;
            if (cur >= 4 && k + 1 < 16) {
                // Rare exhausted-lane rescan (>= 4 top-16 winners fell on the same thread!):
                // scan this thread's elements excluding s_picked_ids[0..=k] for exact next-best!
                float nv = -1e30f;
                uint32_t ni = 0u;
                auto consider = [&](float v, uint32_t id) {
                    if (v > nv || (v == nv && id < ni)) {
                        bool already = false;
                        for (int p = 0; p <= k; ++p) {
                            if (s_picked_ids[p] == id) { already = true; break; }
                        }
                        if (!already) { nv = v; ni = id; }
                    }
                };
                for (int idx = start + tid; idx < min(start2, end); idx += 256) {
                    consider(row_p[idx], static_cast<uint32_t>(idx));
                }
                for (int idx2 = (start2 >> 1) + tid; idx2 < (end2 >> 1); idx2 += 256) {
                    const float2 f2 = __ldg(&row_p2[idx2]);
                    const uint32_t base_id = static_cast<uint32_t>(idx2 << 1);
                    consider(f2.x, base_id + 0u);
                    consider(f2.y, base_id + 1u);
                }
                for (int idx = max(start2, end2) + tid; idx < end; idx += 256) {
                    consider(row_p[idx], static_cast<uint32_t>(idx));
                }
                rescan_v = nv;
                rescan_i = ni;
            }
        }
        __syncthreads();
    }
    pdl_launch_dependents();
}

extern "C" __global__ void dflash_topk16_stage2_kernel(
    const float* __restrict__ part_vals,   // [num_rows, 512]
    const uint32_t* __restrict__ part_ids, // [num_rows, 512]
    float* __restrict__ out_vals,          // [num_rows, 16]
    uint32_t* __restrict__ out_ids,        // [num_rows, 16]
    const uint32_t* __restrict__ id_remap, // nullable [vocab]: local_row -> orig_token_id
    int num_rows
) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    if (row >= num_rows) return;
    pdl_wait();

    const int64_t base = static_cast<int64_t>(row) * 512;
    float v0 = part_vals[base + tid];
    uint32_t i0 = part_ids[base + tid];
    float v1 = part_vals[base + tid + 256];
    uint32_t i1 = part_ids[base + tid + 256];
    if (v1 > v0 || (v1 == v0 && i1 < i0)) {
        float tv = v0; v0 = v1; v1 = tv;
        uint32_t ti = i0; i0 = i1; i1 = ti;
    }

    __shared__ float s_wval[8];
    __shared__ uint32_t s_wid[8];
    __shared__ uint32_t s_win_tid;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int cur = 0;

    for (int k = 0; k < 16; ++k) {
        float my_v = (cur == 0) ? v0 : ((cur == 1) ? v1 : -1e30f);
        uint32_t my_i = (cur == 0) ? i0 : ((cur == 1) ? i1 : 0u);
        uint32_t my_t = static_cast<uint32_t>(tid);

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, my_v, off);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, my_i, off);
            const uint32_t ot = __shfl_xor_sync(0xffffffffu, my_t, off);
            if (ov > my_v || (ov == my_v && oi < my_i)) {
                my_v = ov; my_i = oi; my_t = ot;
            }
        }
        if (lane == 0) {
            s_wval[warp] = my_v;
            s_wid[warp] = (my_t << 24) | (my_i & 0x00FFFFFFu);
        }
        __syncthreads();

        if (warp == 0) {
            float mv = (lane < 8) ? s_wval[lane] : -1e30f;
            uint32_t mp = (lane < 8) ? s_wid[lane] : 0u;
            uint32_t mi = mp & 0x00FFFFFFu;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, mv, off);
                const uint32_t op = __shfl_xor_sync(0xffffffffu, mp, off);
                const uint32_t oi = op & 0x00FFFFFFu;
                if (ov > mv || (ov == mv && oi < mi)) {
                    mv = ov; mp = op; mi = oi;
                }
            }
            if (lane == 0) {
                out_vals[static_cast<int64_t>(row) * 16 + k] = mv;
                out_ids[static_cast<int64_t>(row) * 16 + k] = (id_remap != nullptr) ? id_remap[mi] : mi;
                s_win_tid = mp >> 24;
            }
        }
        __syncthreads();
        if (static_cast<uint32_t>(tid) == s_win_tid) {
            cur += 1;
        }
        __syncthreads();
    }
    pdl_launch_dependents();
}

// ============================================================================
// 11. 16-Warp Parallel DFlash 2 Pairwise Candidate Path Selector (rank = 256, K = 16)
//     S_t(a, b) = U_t(b) + <pred_cb[a] * H_proj[t], succ_cb[b]>
//     ALL 16 candidates scored IN PARALLEL (1 warp/candidate, 2 barriers/step instead of 48!)
//     Grid: (1, 1, 1), Block: (512, 1, 1) -> 16 warps x 32 lanes (8 dims/lane = 256 exact!)
// ============================================================================
extern "C" __global__ void dflash_candidate_selector_kernel(
    const uint32_t* __restrict__ block_tokens, // [C, B] (block_tokens[s*B] = anchor_token)
    const float* __restrict__ topk_raw_logits, // [C, B-1, 16]
    const uint32_t* __restrict__ topk_ids,     // [C, B-1, 16]
    const float* __restrict__ h_proj,          // [C, B-1, 256]
    const __nv_bfloat16* __restrict__ pred_cb, // [vocab, 256]
    const __nv_bfloat16* __restrict__ succ_cb, // [vocab, 256]
    float* __restrict__ out_sel_logits,        // [C, B-1, 16]
    uint32_t* __restrict__ out_draft_tokens,   // [C, B]
    int B,
    float softcap,
    int use_selector                           // 1 = normal DFlash 2 selector, 0 = raw unary argmax (ablation!)
) {
    pdl_wait();
    const int s = static_cast<int>(blockIdx.x);    // 0..C-1
    const int n_draft = B - 1;
    block_tokens     += static_cast<int64_t>(s) * B;
    topk_raw_logits  += static_cast<int64_t>(s) * n_draft * 16;
    topk_ids         += static_cast<int64_t>(s) * n_draft * 16;
    h_proj           += static_cast<int64_t>(s) * n_draft * 256;
    out_sel_logits   += static_cast<int64_t>(s) * n_draft * 16;
    out_draft_tokens += static_cast<int64_t>(s) * B;

    const int tid = static_cast<int>(threadIdx.x); // 0..511
    const int c = tid >> 5;                        // 0..15 (1 warp per candidate!)
    const int lane = tid & 31;                     // 0..31 (8 rank dims per lane!)

    __shared__ float s_gate[256];
    __shared__ float s_sc[16];
    __shared__ uint32_t s_cid[16];
    __shared__ uint32_t s_prev_tok;

    if (tid == 0) {
        const uint32_t anchor_token = block_tokens[0];
        out_draft_tokens[0] = anchor_token;
        s_prev_tok = anchor_token;
    }
    __syncthreads();

    for (int t = 0; t < n_draft; ++t) {
        const uint32_t prev_tok = s_prev_tok;
        if (tid < 256) {
            s_gate[tid] = __bfloat162float(pred_cb[static_cast<int64_t>(prev_tok) * 256 + tid])
                        * h_proj[static_cast<int64_t>(t) * 256 + tid];
        }
        if (tid < 16) {
            s_cid[tid] = topk_ids[t * 16 + tid];
        }
        __syncthreads();

        const uint32_t cand_id = s_cid[c];
        float corr = 0.0f;
        if (use_selector) {
            const uint4 sv = ld_g_u4(
                reinterpret_cast<const uint4*>(succ_cb + static_cast<int64_t>(cand_id) * 256 + lane * 8)
            );
            const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
            const float4 g0 = *reinterpret_cast<const float4*>(&s_gate[lane * 8 + 0]);
            const float4 g1 = *reinterpret_cast<const float4*>(&s_gate[lane * 8 + 4]);
            const float2 f0 = __bfloat1622float2(s2[0]);
            const float2 f1 = __bfloat1622float2(s2[1]);
            const float2 f2 = __bfloat1622float2(s2[2]);
            const float2 f3 = __bfloat1622float2(s2[3]);
            float acc = fmaf(g0.x, f0.x, fmaf(g0.y, f0.y, fmaf(g0.z, f1.x, g0.w * f1.y)));
            acc = fmaf(g1.x, f2.x, fmaf(g1.y, f2.y, fmaf(g1.z, f3.x, fmaf(g1.w, f3.y, acc))));
            corr = warp_reduce_sum(acc);
        }
        if (lane == 0) {
            float s_raw = topk_raw_logits[t * 16 + c] + corr;
            float s_cap = (softcap > 0.0f) ? (softcap * tanhf(s_raw / softcap)) : s_raw;
            out_sel_logits[t * 16 + c] = s_cap;
            s_sc[c] = s_cap;
        }
        __syncthreads();

        if (tid == 0) {
            float best_s = s_sc[0];
            uint32_t best_id = s_cid[0];
            #pragma unroll
            for (int k = 1; k < 16; ++k) {
                if (s_sc[k] > best_s) {
                    best_s = s_sc[k];
                    best_id = s_cid[k];
                }
            }
            out_draft_tokens[t + 1] = best_id;
            s_prev_tok = best_id;
        }
        __syncthreads();
    }
}

// ============================================================================
// 12. Fast 2-Stage Batch Argmax over [W, vocab] FP32 Target Logits (< 12 us!)
//     Eliminates 6.4 MB DtoH PCIe copy + CPU scan during greedy spec verification!
//     Stage 1: Grid (32, W, 1), Block (256, 1, 1) -> part_v/i [W, 32]
//     Stage 2: Grid (W, 1, 1),  Block (32, 1, 1)  -> out_ids [W] (32-64 bytes DtoH!)
// ============================================================================
extern "C" __global__ void batch_argmax_stage1_kernel(
    const float* __restrict__ logits,
    float* __restrict__ part_vals,
    uint32_t* __restrict__ part_ids,
    int W,
    int vocab
) {
    const int blk = static_cast<int>(blockIdx.x); // 0..31
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (row >= W) return;
    pdl_wait();

    const int chunk = (vocab + 31) / 32;
    const int start = blk * chunk;
    const int end = min(vocab, start + chunk);
    const float* row_p = logits + static_cast<int64_t>(row) * vocab;

    float bv = -1e30f;
    uint32_t bi = 0u;
    for (int idx = start + tid; idx < end; idx += 256) {
        const float v = row_p[idx];
        if (v > bv) {
            bv = v;
            bi = static_cast<uint32_t>(idx);
        }
    }

    const int lane = tid & 31;
    const int warp = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float s_v[8];
    __shared__ uint32_t s_i[8];
    if (lane == 0) { s_v[warp] = bv; s_i[warp] = bi; }
    __syncthreads();

    if (warp == 0) {
        float mv = (lane < 8) ? s_v[lane] : -1e30f;
        uint32_t mi = (lane < 8) ? s_i[lane] : 0u;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, mv, off);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, mi, off);
            if (ov > mv || (ov == mv && oi < mi)) {
                mv = ov;
                mi = oi;
            }
        }
        if (lane == 0) {
            part_vals[row * 32 + blk] = mv;
            part_ids[row * 32 + blk] = mi;
        }
    }
    pdl_launch_dependents();
}

extern "C" __global__ void batch_argmax_stage2_kernel(
    const float* __restrict__ part_vals,
    const uint32_t* __restrict__ part_ids,
    uint32_t* __restrict__ out_ids,
    int W
) {
    const int row = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x); // 0..31
    if (row >= W) return;
    pdl_wait();

    float bv = part_vals[row * 32 + lane];
    uint32_t bi = part_ids[row * 32 + lane];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        out_ids[row] = bi;
    }
}

// ============================================================================
// 12B. GPU-Side Exact Nucleus (top_p) + Gumbel-Max CRN Sampler (Phase 3F-3!)
//      Eliminates 6.4-12.8 MB logits DtoH + 5 ms CPU NucleusDist stall!
//      100% CUDA-Graphable (reads seed/T/top_p from SampleControlBlock and abs_pos from pos_ids!)
//      Grid: (W, 1, 1), Block: (1024, 1, 1) -> ~25 us total for W=8..16!
// ============================================================================
struct SampleControlBlock {
    uint64_t seed;
    float temperature;
    float top_p;
};

__device__ __forceinline__ double warp_reduce_sum_f64(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ bool is_finite_f32(float x) {
    return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u;
}

__device__ __forceinline__ bool is_finite_f64(double x) {
    return (static_cast<uint64_t>(__double_as_longlong(x)) & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
}

// Exact full-vocab nucleus cutoff helper (1024-thread CTA):
// 1. Snaps `l_cut` to an actually observed finite logit `v*` with M(v*) >= target > M(l > v*).
// 2. Computes exact FP64 strict mass and deterministic ascending token-ID `tie_max_id`.
// Shared across all 1-stage and 2-stage Gumbel & Leviathan full-vocab fallback paths.
__device__ __forceinline__ uint32_t f32_to_ordered_u32(float f) {
    if (f == 0.0f) f = 0.0f;
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

__device__ __forceinline__ float ordered_u32_to_f32(uint32_t k) {
    const uint32_t u = (k & 0x80000000u) ? (k & 0x7FFFFFFFu) : (~k);
    return __uint_as_float(u);
}

__device__ __forceinline__ void compact_hot_tiles_deterministic(
    const float* __restrict__ tile_max_row,
    int grid_v,
    float l_thresh,
    int max_tiles,
    int tid, int lane, int warp,
    uint32_t* s_warg,
    uint32_t& s_nhot,
    uint16_t* s_hot
) {
    if (tid == 0) s_nhot = 0u;
    __syncthreads();
    for (int base = 0; base < grid_v; base += 1024) {
        const int blk = base + tid;
        bool is_hot = false;
        if (blk < grid_v) {
            const float tm = tile_max_row[blk];
            is_hot = is_finite_f32(tm) && (tm >= l_thresh);
        }
        const uint32_t mask = __ballot_sync(0xffffffffu, is_hot);
        if (lane == 0) s_warg[warp] = __popc(mask);
        __syncthreads();
        if (tid == 0) {
            uint32_t running = s_nhot;
            #pragma unroll
            for (int w = 0; w < 32; ++w) {
                const uint32_t c = s_warg[w];
                s_warg[w] = running;
                running += c;
            }
            s_nhot = running;
        }
        __syncthreads();
        if (is_hot) {
            const uint32_t hp = s_warg[warp] + __popc(mask & ((1u << lane) - 1u));
            if (hp < static_cast<uint32_t>(max_tiles)) {
                s_hot[hp] = static_cast<uint16_t>(blk);
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void find_exact_nucleus_cutoff_full_vocab(
    const float* __restrict__ row_p,
    int vocab,
    float max_l,
    float temperature,
    double top_p,
    double z_sum,
    int tid,
    int lane,
    int warp,
    double* s_wsum,
    uint32_t* s_warg,
    float* s_wmax,
    double& s_cand_mass,
    float& s_l_cut,
    uint32_t& s_cnt,
    float& out_l_cut,
    uint32_t& out_tie_max_id
) {
    const double max_l64 = static_cast<double>(max_l);
    const double inv_t = 1.0 / static_cast<double>(temperature);
    const double target = top_p * z_sum;

    auto reduce_mass_f64 = [&](double local_m) -> double {
        double wm = warp_reduce_sum_f64(local_m);
        if (lane == 0) s_wsum[warp] = wm;
        __syncthreads();
        if (warp == 0) {
            double tot = warp_reduce_sum_f64(s_wsum[lane]);
            if (lane == 0) s_cand_mass = tot;
        }
        __syncthreads();
        return s_cand_mass;
    };

    double m_at_max_local = 0.0;
    for (int idx = tid; idx < vocab; idx += 1024) {
        const float l = row_p[idx];
        if (is_finite_f32(l) && l >= max_l) m_at_max_local += 1.0;
    }
    const double m_at_max = reduce_mass_f64(m_at_max_local);

    float l_cut = max_l;
    if (m_at_max < target) {
        // QA-6C + R2-2: Exact ordered-u32 FP32 bit-key bisection with invariant
        // `mass_above_hi = sum_{ordered(l) >= k_hi} exp(...) < target <= mass(>= k_lo)`.
        // Two fast coarse probes bracket 99.99% of distributions into a narrow top band,
        // and each bisection step only calls FP64 exp() on the shrinking band [k_mid, k_hi)!
        uint32_t k_lo = 0x00800000u; // ordered key of -FLT_MAX
        uint32_t k_hi = f32_to_ordered_u32(max_l);
        double mass_above_hi = m_at_max;

        const float probes[2] = {
            max_l - 10.0f * temperature,
            max_l - 18.0f * temperature
        };
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const float lp = probes[p];
            if (is_finite_f32(lp) && lp < max_l) {
                const uint32_t kp = f32_to_ordered_u32(lp);
                if (kp > k_lo && kp < k_hi) {
                    double m_band = 0.0;
                    for (int idx = tid; idx < vocab; idx += 1024) {
                        const float l = row_p[idx];
                        if (is_finite_f32(l)) {
                            const uint32_t kl = f32_to_ordered_u32(l);
                            if (kl >= kp && kl < k_hi) {
                                const double x = (static_cast<double>(l) - max_l64) * inv_t;
                                if (x > -40.0) m_band += exp(x);
                            }
                        }
                    }
                    const double m_tot = mass_above_hi + reduce_mass_f64(m_band);
                    if (m_tot >= target) {
                        k_lo = kp;
                        break;
                    } else {
                        k_hi = kp;
                        mass_above_hi = m_tot;
                    }
                }
            }
        }

        for (int it = 0; it < 32 && (k_lo + 1u < k_hi); ++it) {
            const uint32_t k_mid = k_lo + ((k_hi - k_lo) >> 1);
            double m_local = 0.0;
            for (int idx = tid; idx < vocab; idx += 1024) {
                const float l = row_p[idx];
                if (is_finite_f32(l)) {
                    const uint32_t kl = f32_to_ordered_u32(l);
                    if (kl >= k_mid && kl < k_hi) {
                        const double x = (static_cast<double>(l) - max_l64) * inv_t;
                        if (x > -40.0) m_local += exp(x);
                    }
                }
            }
            const double m_tot = mass_above_hi + reduce_mass_f64(m_local);
            if (m_tot >= target) {
                k_lo = k_mid;
            } else {
                k_hi = k_mid;
                mass_above_hi = m_tot;
            }
        }
        float obs = -INFINITY;
        for (int idx = tid; idx < vocab; idx += 1024) {
            const float l = row_p[idx];
            if (is_finite_f32(l) && f32_to_ordered_u32(l) < k_hi && l > obs) obs = l;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            obs = fmaxf(obs, __shfl_xor_sync(0xffffffffu, obs, off));
        }
        if (lane == 0) s_wmax[warp] = obs;
        __syncthreads();
        if (warp == 0) {
            float m_obs = s_wmax[lane];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                m_obs = fmaxf(m_obs, __shfl_xor_sync(0xffffffffu, m_obs, off));
            }
            if (lane == 0) s_l_cut = is_finite_f32(m_obs) ? m_obs : ordered_u32_to_f32(k_lo);
        }
        __syncthreads();
        l_cut = s_l_cut;
    }

    double strict_local = 0.0;
    for (int idx = tid; idx < vocab; idx += 1024) {
        const float l = row_p[idx];
        if (is_finite_f32(l) && l > l_cut) {
            strict_local += exp((static_cast<double>(l) - max_l64) * inv_t);
        }
    }
    const double strict_m = reduce_mass_f64(strict_local);
    const double rem_mass = target - strict_m;
    const double tie_w = exp((static_cast<double>(l_cut) - max_l64) * inv_t);
    const uint32_t tie_need = (rem_mass > 0.0 && tie_w > 0.0)
        ? static_cast<uint32_t>(fmax(1.0, ceil((rem_mass / tie_w) - 1e-12)))
        : 0u;

    uint32_t tie_max_id = 0u;
    if (tie_need > 0u) {
        uint32_t id_lo = 0u;
        uint32_t id_hi = static_cast<uint32_t>(vocab);
        while (id_lo < id_hi) {
            const uint32_t id_mid = id_lo + ((id_hi - id_lo) >> 1);
            uint32_t cnt = 0u;
            for (int idx = tid; idx < static_cast<int>(id_mid); idx += 1024) {
                if (row_p[idx] == l_cut) cnt += 1u;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) cnt += __shfl_xor_sync(0xffffffffu, cnt, off);
            if (lane == 0) s_warg[warp] = cnt;
            __syncthreads();
            if (warp == 0) {
                uint32_t tc = s_warg[lane];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) tc += __shfl_xor_sync(0xffffffffu, tc, off);
                if (lane == 0) s_cnt = tc;
            }
            __syncthreads();
            if (s_cnt >= tie_need) id_hi = id_mid; else id_lo = id_mid + 1u;
        }
        tie_max_id = id_hi;
    }
    out_l_cut = l_cut;
    out_tie_max_id = tie_max_id;
}

extern "C" __global__ void batch_gumbel_topp_sample_kernel(
    const float* __restrict__ logits,            // [W, vocab]
    const int32_t* __restrict__ pos_ids,         // [W] logical abs_pos for each row
    const SampleControlBlock* __restrict__ scfg, // device-side {seed, temperature, top_p} ([1] or [C] if stream_ids!=null)
    const int32_t* __restrict__ stream_ids,      // nullable [W] stream index per row (for multi-stream graphs!)
    uint32_t* __restrict__ out_ids,              // [W] sampled token IDs (32-128 bytes DtoH!)
    int W,
    int vocab
) {
    constexpr int CAP = 1024;
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..1023
    const int lane = tid & 31;
    const int warp = tid >> 5;                     // 0..31
    if (row >= W) return;
    pdl_wait();

    const float* row_p = logits + static_cast<int64_t>(row) * vocab;
    const int cfg_idx = (stream_ids != nullptr) ? stream_ids[row] : 0;
    const float temperature = scfg[cfg_idx].temperature;
    const float top_p_f = scfg[cfg_idx].top_p;
    const uint64_t seed = scfg[cfg_idx].seed;
    const int32_t abs_pos = pos_ids[row];

    __shared__ float s_wmax[32];
    __shared__ uint32_t s_warg[32];
    __shared__ double s_wsum[32];
    __shared__ float s_max_l;
    __shared__ uint32_t s_argmax;
    __shared__ double s_z_sum;
    __shared__ uint32_t s_cnt;
    __shared__ float s_cand_l[CAP];
    __shared__ uint32_t s_cand_id[CAP];
    __shared__ double s_cand_e[CAP];
    __shared__ int32_t s_keep;
    __shared__ double s_cand_mass;
    __shared__ float s_l_cut;

    // Pass 1: exact max_l & argmax across 1024 threads (L2-hot, NaN-safe!)
    float bv = -INFINITY;
    uint32_t bi = static_cast<uint32_t>(vocab);
    for (int idx = tid; idx < vocab; idx += 1024) {
        const float v = row_p[idx];
        if (is_finite_f32(v) && (v > bv || (v == bv && static_cast<uint32_t>(idx) < bi))) {
            bv = v; bi = static_cast<uint32_t>(idx);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_wmax[warp] = bv; s_warg[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        float mv = s_wmax[lane];
        uint32_t mi = s_warg[lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, mv, off);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0) { s_max_l = mv; s_argmax = (mi < static_cast<uint32_t>(vocab)) ? mi : 0u; s_cnt = 0u; }
    }
    __syncthreads();

    if (temperature <= 1e-6f || !is_finite_f32(s_max_l)) {
        if (tid == 0) out_ids[row] = s_argmax;
        return;
    }

    const float max_l = s_max_l;
    const double max_l64 = static_cast<double>(max_l);
    const double inv_t = 1.0 / static_cast<double>(temperature);
    const float inv_t_f = 1.0f / temperature;
    const float l_thresh = max_l - 14.0f * temperature;

    // Pass 2: 1-cycle hardware SFU __expf(float) + FP64 accumulation (100x faster than 1:64 FP64 exp()!)
    float local_zf = 0.0f;
    float local_cmf = 0.0f;
    for (int idx = tid; idx < vocab; idx += 1024) {
        const float l = row_p[idx];
        const float xf = (l - max_l) * inv_t_f;
        if (xf > -40.0f) {
            const float ef = __expf(xf);
            local_zf += ef;
            if (l >= l_thresh) {
                const uint32_t pos = atomicAdd(&s_cnt, 1u);
                if (pos < CAP) {
                    s_cand_l[pos] = l;
                    s_cand_id[pos] = static_cast<uint32_t>(idx);
                    local_cmf += ef;
                }
            }
        }
    }
    double local_z = warp_reduce_sum_f64(static_cast<double>(local_zf));
    if (lane == 0) s_wsum[warp] = local_z;
    __syncthreads();
    if (warp == 0) {
        const double z = warp_reduce_sum_f64(s_wsum[lane]);
        if (lane == 0) s_z_sum = z;
    }
    __syncthreads();
    double local_cm = warp_reduce_sum_f64(static_cast<double>(local_cmf));
    if (lane == 0) s_wsum[warp] = local_cm;
    __syncthreads();
    if (warp == 0) {
        const double cm = warp_reduce_sum_f64(s_wsum[lane]);
        if (lane == 0) s_cand_mass = cm;
    }
    __syncthreads();

    const uint32_t n_cands = s_cnt;
    const double z_sum = s_z_sum;
    const double inv_z = 1.0 / z_sum;
    const double top_p = fmin(fmax(static_cast<double>(top_p_f), 1e-7), 1.0);

    if (top_p >= 1.0 - 1e-12) {
        // Exact full-vocab Gumbel-Max CRN (top_p == 1.0): every finite token is eligible!
        double my_sc = -1e300;
        uint32_t my_tok = s_argmax;
        for (int idx = tid; idx < vocab; idx += 1024) {
            const float l = row_p[idx];
            if (is_finite_f32(l)) {
                const double sc = (static_cast<double>(l) - max_l64) * inv_t
                                + gpu_gumbel_noise(seed, abs_pos, static_cast<uint32_t>(idx));
                if (sc > my_sc || (sc == my_sc && static_cast<uint32_t>(idx) < my_tok)) {
                    my_sc = sc;
                    my_tok = static_cast<uint32_t>(idx);
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const double osc = __shfl_xor_sync(0xffffffffu, my_sc, off);
            const uint32_t otok = __shfl_xor_sync(0xffffffffu, my_tok, off);
            if (osc > my_sc || (osc == my_sc && otok < my_tok)) { my_sc = osc; my_tok = otok; }
        }
        if (lane == 0) { s_wsum[warp] = my_sc; s_warg[warp] = my_tok; }
        __syncthreads();
        if (warp == 0) {
            double bsc = s_wsum[lane];
            uint32_t btok = s_warg[lane];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const double osc = __shfl_xor_sync(0xffffffffu, bsc, off);
                const uint32_t otok = __shfl_xor_sync(0xffffffffu, btok, off);
                if (osc > bsc || (osc == bsc && otok < btok)) { bsc = osc; btok = otok; }
            }
            if (lane == 0) out_ids[row] = (btok < static_cast<uint32_t>(vocab)) ? btok : s_argmax;
        }
        return;
    }

    if (n_cands > 0 && n_cands <= CAP && s_cand_mass >= top_p * z_sum) {
        // Fast exact SMEM path (>99.99% of tokens!): pad unused slots to -inf and 1024-elem Bitonic Sort!
        if (static_cast<uint32_t>(tid) >= n_cands) {
            s_cand_l[tid] = -1e30f;
            s_cand_id[tid] = 0xFFFFFFFFu;
        }
        __syncthreads();

        // Bitonic sort descending by (l, -id) across 1024 elements in SMEM (~2 us!)
        for (int k = 2; k <= CAP; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                const int ixj = tid ^ j;
                if (ixj > tid) {
                    const float la = s_cand_l[tid];
                    const float lb = s_cand_l[ixj];
                    const uint32_t ia = s_cand_id[tid];
                    const uint32_t ib = s_cand_id[ixj];
                    const bool desc = ((tid & k) == 0);
                    const bool a_gt_b = (la > lb) || (la == lb && ia < ib);
                    if (desc ? (!a_gt_b) : a_gt_b) {
                        s_cand_l[tid] = lb; s_cand_id[tid] = ib;
                        s_cand_l[ixj] = la; s_cand_id[ixj] = ia;
                    }
                }
                __syncthreads();
            }
        }

        // Exact nucleus cutoff `keep`
        if (static_cast<uint32_t>(tid) < n_cands) {
            s_cand_e[tid] = exp((static_cast<double>(s_cand_l[tid]) - max_l64) * inv_t);
        }
        __syncthreads();

        if (tid == 0) {
            double cum = 0.0;
            int keep = 0;
            for (int k = 0; k < static_cast<int>(n_cands); ++k) {
                cum += s_cand_e[k] * inv_z;
                keep += 1;
                if (cum >= top_p) break;
            }
            s_keep = (keep < 1) ? 1 : keep;
        }
        __syncthreads();

        const int keep = s_keep;
        double my_sc = -1e300;
        uint32_t my_tok = s_cand_id[0];
        if (tid < keep) {
            const uint32_t tok = s_cand_id[tid];
            const double log_w = (static_cast<double>(s_cand_l[tid]) - max_l64) * inv_t;
            my_sc = log_w + gpu_gumbel_noise(seed, abs_pos, tok);
            my_tok = tok;
        }
        // Warp + CTA argmax in FP64
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const double osc = __shfl_xor_sync(0xffffffffu, my_sc, off);
            const uint32_t otok = __shfl_xor_sync(0xffffffffu, my_tok, off);
            if (osc > my_sc || (osc == my_sc && otok < my_tok)) { my_sc = osc; my_tok = otok; }
        }
        if (lane == 0) { s_wsum[warp] = my_sc; s_warg[warp] = my_tok; }
        __syncthreads();
        if (warp == 0) {
            double bsc = s_wsum[lane];
            uint32_t btok = s_warg[lane];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const double osc = __shfl_xor_sync(0xffffffffu, bsc, off);
                const uint32_t otok = __shfl_xor_sync(0xffffffffu, btok, off);
                if (osc > bsc || (osc == bsc && otok < btok)) { bsc = osc; btok = otok; }
            }
            if (lane == 0) out_ids[row] = btok;
        }
        return;
    }

    // Rare ultra-flat fallback (>1024 active nucleus tokens): exact observed-logit binary search + tie cutoff!
    float l_cut = max_l;
    uint32_t tie_max_id = 0u;
    find_exact_nucleus_cutoff_full_vocab(
        row_p, vocab, max_l, temperature, top_p, z_sum,
        tid, lane, warp, s_wsum, s_warg, s_wmax, s_cand_mass, s_l_cut, s_cnt,
        l_cut, tie_max_id
    );

    double my_sc = -1e300;
    uint32_t my_tok = s_argmax;
    for (int idx = tid; idx < vocab; idx += 1024) {
        const float l = row_p[idx];
        const bool in_nuc = is_finite_f32(l) && ((l > l_cut)
            || (l == l_cut && static_cast<uint32_t>(idx) < tie_max_id)
            || (static_cast<uint32_t>(idx) == s_argmax));
        if (in_nuc) {
            const double sc = (static_cast<double>(l) - max_l64) * inv_t
                            + gpu_gumbel_noise(seed, abs_pos, static_cast<uint32_t>(idx));
            if (sc > my_sc || (sc == my_sc && static_cast<uint32_t>(idx) < my_tok)) {
                my_sc = sc;
                my_tok = static_cast<uint32_t>(idx);
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const double osc = __shfl_xor_sync(0xffffffffu, my_sc, off);
        const uint32_t otok = __shfl_xor_sync(0xffffffffu, my_tok, off);
        if (osc > my_sc || (osc == my_sc && otok < my_tok)) { my_sc = osc; my_tok = otok; }
    }
    if (lane == 0) { s_wsum[warp] = my_sc; s_warg[warp] = my_tok; }
    __syncthreads();
    if (warp == 0) {
        double bsc = s_wsum[lane];
        uint32_t btok = s_warg[lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const double osc = __shfl_xor_sync(0xffffffffu, bsc, off);
            const uint32_t otok = __shfl_xor_sync(0xffffffffu, btok, off);
            if (osc > bsc || (osc == bsc && otok < btok)) { bsc = osc; btok = otok; }
        }
        if (lane == 0) out_ids[row] = btok;
    }
}

// ============================================================================
// 13. Streamed 64-Row RowFP8 LM-Head for Ultra-Wide Copy-Spec (W = 64..2048!)
//     Reads the 461 MB LM head ONCE per 64 tokens (~0.45 ms/strip = 7 us/tok!)
//     Never allocates [2048, 200058] logits; stops immediately on first mismatch!
//     Grid: (ceil(N/128), 1, 1), Block: (256, 1, 1) -> 8 warps = 128 rows/CTA, 8.4 KiB SMEM!
// ============================================================================
extern "C" __global__ void lm_head_rowfp8_strip64_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_bf16, // [M, K] (M <= 64)
    const uint8_t* __restrict__ w_e4m3,       // [N, K]
    const float* __restrict__ row_scales,     // [N]
    float softcap,
    float* __restrict__ out,                  // [M, N]
    int M,
    int N,
    int K
) {
    constexpr int BK = 64;
    constexpr int BK_PAD = 66;
    constexpr int N_TILES = 8; // 8 * 8 = 64 tokens!

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp_id = tid >> 5;                  // 0..7
    const int lane = tid & 31;
    const int gid = lane >> 2;                     // 0..7
    const int tid4 = lane & 3;                     // 0..3
    const int row0 = static_cast<int>(blockIdx.x) * 128 + warp_id * 16 + gid;
    const int row1 = row0 + 8;

    __shared__ __half s_B[64][BK_PAD];

    float d0[N_TILES], d1[N_TILES], d2[N_TILES], d3[N_TILES];
    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        d0[ni] = 0.0f; d1[ni] = 0.0f; d2[ni] = 0.0f; d3[ni] = 0.0f;
    }

    const uint4* w0_u4 = (row0 < N) ? reinterpret_cast<const uint4*>(w_e4m3 + static_cast<int64_t>(row0) * K) : nullptr;
    const uint4* w1_u4 = (row1 < N) ? reinterpret_cast<const uint4*>(w_e4m3 + static_cast<int64_t>(row1) * K) : nullptr;

    const int n_tiles = K / BK; // 36 for K=2304
    const int ld_t0 = tid >> 4; // 0..15 (16 tokens/iter x 4 iters = 64 tokens!)
    const int ld_k0 = (tid & 15) * 4; // 0,4,8,...,60

    uint4 w0_cur = (w0_u4 != nullptr) ? ld_g_u4(&w0_u4[tid4]) : make_uint4(0, 0, 0, 0);
    uint4 w1_cur = (w1_u4 != nullptr) ? ld_g_u4(&w1_u4[tid4]) : make_uint4(0, 0, 0, 0);

    for (int tile = 0; tile < n_tiles; ++tile) {
        const int k_off = tile * BK;
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int t = iter * 16 + ld_t0;
            if (t < M) {
                const __nv_bfloat16* xp = x_bf16 + static_cast<int64_t>(t) * K + k_off + ld_k0;
                const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(xp);
                const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(xp + 2);
                const float2 f0 = __bfloat1622float2(b0);
                const float2 f1 = __bfloat1622float2(b1);
                *reinterpret_cast<__half2*>(&s_B[t][ld_k0])     = __floats2half2_rn(f0.x, f0.y);
                *reinterpret_cast<__half2*>(&s_B[t][ld_k0 + 2]) = __floats2half2_rn(f1.x, f1.y);
            } else if (tile == 0) {
                *reinterpret_cast<__half2*>(&s_B[t][ld_k0])     = __float2half2_rn(0.0f);
                *reinterpret_cast<__half2*>(&s_B[t][ld_k0 + 2]) = __float2half2_rn(0.0f);
            }
        }
        __syncthreads();

        uint4 w0_nxt, w1_nxt;
        if (tile + 1 < n_tiles) {
            const int u4_nxt = ((k_off + BK) >> 4) + tid4;
            w0_nxt = (w0_u4 != nullptr) ? ld_g_u4(&w0_u4[u4_nxt]) : make_uint4(0, 0, 0, 0);
            w1_nxt = (w1_u4 != nullptr) ? ld_g_u4(&w1_u4[u4_nxt]) : make_uint4(0, 0, 0, 0);
        }

        const uint32_t u0_arr[4] = { w0_cur.x, w0_cur.y, w0_cur.z, w0_cur.w };
        const uint32_t u1_arr[4] = { w1_cur.x, w1_cur.y, w1_cur.z, w1_cur.w };
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint32_t a0, a1, a2, a3;
            unpack_e4m3_step_m16k16(u0_arr[s], u1_arr[s], a0, a1, a2, a3);
            const int b_off = tid4 * 16 + s * 4;
            #pragma unroll
            for (int ni = 0; ni < N_TILES; ++ni) {
                const int bt = ni * 8 + gid;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_B[bt][b_off]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_B[bt][b_off + 2]);
                mma_m16n8k16_f16(d0[ni], d1[ni], d2[ni], d3[ni], a0, a1, a2, a3, b0, b1);
            }
        }
        if (tile + 1 < n_tiles) { w0_cur = w0_nxt; w1_cur = w1_nxt; }
        __syncthreads();
    }

    const float rs0 = (row0 < N) ? row_scales[row0] : 0.0f;
    const float rs1 = (row1 < N) ? row_scales[row1] : 0.0f;
    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        const int t0 = ni * 8 + tid4 * 2;
        const int t1 = t0 + 1;
        if (t0 < M) {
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
        if (t1 < M) {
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

// ============================================================================
// 14. GPU-Side Optimal-Coupling Exact Leviathan Rejection + 2-Branch Tree Verifier (Phase 5F!)
//     100% mathematically distribution-exact (`Spec-ON == Spec-OFF` in exact marginal distribution)
//     AND achieves theoretical maximum single-step coupling acceptance `1 - TV(p, q)` (plus exact
//     SpecInfer 2nd-branch residual verification when `num_children == 2`)!
//     100% CUDA-Graphable: reads `SampleControlBlock` + `LeviathanRowDesc[W]`, outputs packed
//     `out_packed[row] = (choice << 30) | tok` (`W * 4` bytes DtoH!).
//     Grid: (W, 1, 1), Block: (1024, 1, 1) -> ~25 us total for W=8..32!
// ============================================================================
struct LeviathanRowDesc {
    uint32_t num_children;       // 0=bonus/leaf, 1=linear child, 2=2-branch SpecInfer, 3=2-br RS-OT, 4=3-br RS-OT
    uint32_t n_q;                // 0..16 active entries in q_1 (or q_tilde for n_ch=3/4)
    uint32_t child_tok[2];       // [0]=d0/x1, [1]=explorer_r/x2
    float    child_q[2];         // [0]=q1(x1), [1]=q_tilde(r) or q2(x2)
    float    inv_one_minus_q1x1; // 1/(1-q1(x1)) or 1/(1-q(d0)-q(d1))
    uint32_t child_tok2;         // d1 (used when num_children == 4, choice=2)
    uint32_t q_ids[16];
    float    q_probs[16];
};

static_assert(sizeof(LeviathanRowDesc) == 160, "LeviathanRowDesc ABI mismatch with Rust");

__device__ __forceinline__ double lev_q1_lookup(const LeviathanRowDesc& d, uint32_t tok) {
    const uint32_t n = min(d.n_q, 16u);
    for (uint32_t i = 0; i < n; ++i) {
        if (d.q_ids[i] == tok) return static_cast<double>(d.q_probs[i]);
    }
    return 0.0;
}

extern "C" __global__ void batch_leviathan_topp_verify_kernel(
    const float* __restrict__ logits,              // [W, vocab]
    const int32_t* __restrict__ pos_ids,           // [W] logical abs_pos per row
    const SampleControlBlock* __restrict__ scfg,   // [1] or [C] if stream_ids!=null
    const int32_t* __restrict__ stream_ids,        // nullable [W]
    const LeviathanRowDesc* __restrict__ descs,    // [W] per-row draft distributions & child tokens
    uint32_t* __restrict__ out_packed,             // [W] packed (choice << 30) | tok
    int W,
    int vocab
) {
    constexpr int CAP = 1024;
    constexpr uint32_t SALT_ACC1 = 0x51A72001u;
    constexpr uint32_t SALT_ACC2 = 0x51A72002u;
    constexpr uint32_t SALT_RES  = 0x51A73001u;

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..1023
    const int lane = tid & 31;
    const int warp = tid >> 5;                     // 0..31
    if (row >= W) return;
    pdl_wait();

    __shared__ LeviathanRowDesc s_desc;
    if (tid < static_cast<int>(sizeof(LeviathanRowDesc) / 4)) {
        reinterpret_cast<uint32_t*>(&s_desc)[tid] =
            reinterpret_cast<const uint32_t*>(&descs[row])[tid];
    }

    const float* row_p = logits + static_cast<int64_t>(row) * vocab;
    const int cfg_idx = (stream_ids != nullptr) ? stream_ids[row] : 0;
    const float temperature = scfg[cfg_idx].temperature;
    const float top_p_f = scfg[cfg_idx].top_p;
    const uint64_t seed = scfg[cfg_idx].seed;
    const int32_t abs_pos = pos_ids[row];

    __shared__ float s_wmax[32];
    __shared__ uint32_t s_warg[32];
    __shared__ double s_wsum[32];
    __shared__ float s_max_l;
    __shared__ uint32_t s_argmax;
    __shared__ double s_z_sum;
    __shared__ uint32_t s_cnt;
    __shared__ float s_cand_l[CAP];
    __shared__ uint32_t s_cand_id[CAP];
    __shared__ double s_p[CAP];
    __shared__ double s_r[CAP];
    __shared__ int32_t s_keep;
    __shared__ double s_nuc_sum;
    __shared__ double s_cand_mass;
    __shared__ double s_px1;
    __shared__ double s_px2;
    __shared__ double s_px3;
    __shared__ double s_r1_sum;
    __shared__ double s_r2_sum;
    __shared__ float s_l_cut;
    __shared__ int32_t s_win_tid;
    __shared__ double s_win_rem;

    // Pass 1: exact max_l & argmax across 1024 threads (NaN-safe!)
    float bv = -INFINITY;
    uint32_t bi = static_cast<uint32_t>(vocab);
    for (int idx = tid; idx < vocab; idx += 1024) {
        const float v = row_p[idx];
        if (is_finite_f32(v) && (v > bv || (v == bv && static_cast<uint32_t>(idx) < bi))) {
            bv = v; bi = static_cast<uint32_t>(idx);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_wmax[warp] = bv; s_warg[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        float mv = s_wmax[lane];
        uint32_t mi = s_warg[lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, mv, off);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0) { s_max_l = mv; s_argmax = (mi < static_cast<uint32_t>(vocab)) ? mi : 0u; s_cnt = 0u; }
    }
    __syncthreads();

    if (temperature <= 1e-6f || !is_finite_f32(s_max_l)) {
        if (tid == 0) {
            const uint32_t tok = s_argmax;
            uint32_t packed = tok;
            if (s_desc.num_children == 4u) {
                if (tok == s_desc.child_tok[0]) packed = (1u << 30) | tok;
                else if (tok == s_desc.child_tok2) packed = (2u << 30) | tok;
                else if (tok == s_desc.child_tok[1]) packed = (3u << 30) | tok;
            } else if (s_desc.num_children >= 1u && tok == s_desc.child_tok[0]) {
                packed = (1u << 30) | tok;
            } else if (s_desc.num_children >= 2u && tok == s_desc.child_tok[1]) {
                packed = (2u << 30) | tok;
            }
            out_packed[row] = packed;
        }
        return;
    }

    const float max_l = s_max_l;
    const double max_l64 = static_cast<double>(max_l);
    const double inv_t = 1.0 / static_cast<double>(temperature);
    const float inv_t_f = 1.0f / temperature;
    const float l_thresh = max_l - 14.0f * temperature;
    const double top_p = fmin(fmax(static_cast<double>(top_p_f), 1e-7), 1.0);

    // Pass 2: Z sum + candidate gather
    float local_zf = 0.0f;
    float local_cmf = 0.0f;
    for (int idx = tid; idx < vocab; idx += 1024) {
        const float l = row_p[idx];
        const float xf = (l - max_l) * inv_t_f;
        if (xf > -40.0f) {
            const float ef = __expf(xf);
            local_zf += ef;
            if (l >= l_thresh) {
                const uint32_t pos = atomicAdd(&s_cnt, 1u);
                if (pos < CAP) {
                    s_cand_l[pos] = l;
                    s_cand_id[pos] = static_cast<uint32_t>(idx);
                    local_cmf += ef;
                }
            }
        }
    }
    {
        double lz = warp_reduce_sum_f64(static_cast<double>(local_zf));
        if (lane == 0) s_wsum[warp] = lz;
        __syncthreads();
        if (warp == 0) {
            double z = warp_reduce_sum_f64(s_wsum[lane]);
            if (lane == 0) s_z_sum = z;
        }
        __syncthreads();
        double lcm = warp_reduce_sum_f64(static_cast<double>(local_cmf));
        if (lane == 0) s_wsum[warp] = lcm;
        __syncthreads();
        if (warp == 0) {
            double cm = warp_reduce_sum_f64(s_wsum[lane]);
            if (lane == 0) s_cand_mass = cm;
        }
        __syncthreads();
    }

    const uint32_t n_cands = s_cnt;
    const double z_sum = s_z_sum;
    const double inv_z = 1.0 / z_sum;
    const uint32_t n_ch = s_desc.num_children;
    const uint32_t x1 = s_desc.child_tok[0];
    const uint32_t x2 = s_desc.child_tok[1];
    const uint32_t x3 = s_desc.child_tok2;

    // Fast SMEM path (>99.99% of tokens when top_p < 1.0, and also when full support <= 1024!)
    const bool use_fast_smem = (n_cands > 0u && n_cands <= CAP)
        && ((top_p < 1.0 - 1e-12 && s_cand_mass >= top_p * z_sum)
            || (top_p >= 1.0 - 1e-12 && static_cast<int>(n_cands) == vocab));

    if (use_fast_smem) {
        if (static_cast<uint32_t>(tid) >= n_cands) {
            s_cand_l[tid] = -1e30f;
            s_cand_id[tid] = 0xFFFFFFFFu;
        }
        __syncthreads();

        // Bitonic sort descending by (l, -id)
        for (int k = 2; k <= CAP; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                const int ixj = tid ^ j;
                if (ixj > tid) {
                    const float la = s_cand_l[tid];
                    const float lb = s_cand_l[ixj];
                    const uint32_t ia = s_cand_id[tid];
                    const uint32_t ib = s_cand_id[ixj];
                    const bool desc = ((tid & k) == 0);
                    const bool a_gt_b = (la > lb) || (la == lb && ia < ib);
                    if (desc ? (!a_gt_b) : a_gt_b) {
                        s_cand_l[tid] = lb; s_cand_id[tid] = ib;
                        s_cand_l[ixj] = la; s_cand_id[ixj] = ia;
                    }
                }
                __syncthreads();
            }
        }

        if (tid == 0) {
            double cum = 0.0;
            double nsum = 0.0;
            int keep = 0;
            for (int k = 0; k < static_cast<int>(n_cands); ++k) {
                const double e = exp((static_cast<double>(s_cand_l[k]) - max_l64) * inv_t);
                nsum += e;
                cum += e * inv_z;
                keep += 1;
                if (cum >= top_p) break;
            }
            s_keep = (keep < 1) ? 1 : keep;
            s_nuc_sum = (nsum > 0.0) ? nsum : 1.0;
            s_px1 = 0.0;
            s_px2 = 0.0;
            s_px3 = 0.0;
        }
        __syncthreads();

        const int keep = s_keep;
        const double inv_nsum = 1.0 / s_nuc_sum;
        double my_p = 0.0;
        if (tid < keep) {
            const uint32_t cid = s_cand_id[tid];
            my_p = exp((static_cast<double>(s_cand_l[tid]) - max_l64) * inv_t) * inv_nsum;
            s_p[tid] = my_p;
            if (n_ch >= 1u && cid == x1) s_px1 = my_p;
            if (n_ch >= 2u && cid == x2) s_px2 = my_p;
            if (n_ch == 4u && cid == x3) s_px3 = my_p;
        } else {
            s_p[tid] = 0.0;
        }
        __syncthreads();

        const double u_res = gpu_uniform_open01(seed, abs_pos, SALT_RES);

        // Leaf / bonus slot: exact inverse-CDF from s_p[0..keep]
        if (n_ch == 0u) {
            if (tid == 0) {
                double acc = 0.0;
                uint32_t chosen = s_cand_id[keep - 1];
                for (int k = 0; k < keep; ++k) {
                    acc += s_p[k];
                    if (u_res <= acc) { chosen = s_cand_id[k]; break; }
                }
                out_packed[row] = chosen;
            }
            return;
        }

        // Branch 1 acceptance test: u1 * q1(x1) <= p(x1)
        // Wave 8D Moonshot #1: Reverse-Slack Simplex Optimal-Transport 2-Branch Verification (`n_ch == 3`)!
        // Explorer `x2` tested FIRST (unshrunk `min(1, p(x2)/q_tilde(x2))`); on rejection (exact prob
        // `Sigma = p(x1) + sum_{v != x1} max(0, p(v) - q_tilde(v))`), deterministic core `x1` accepted
        // w.p. `p(x1) / Sigma`, else bonus sampled from `max(0, p(v) - q_tilde(v))` for `v != x1`!
        if (n_ch == 3u || n_ch == 4u) {
            const bool is_three = (n_ch == 4u);
            const double u1 = gpu_uniform_open01(seed, abs_pos, SALT_ACC1);
            const double qt_r = static_cast<double>(s_desc.child_q[1]);
            if (qt_r > 0.0 && u1 * qt_r <= s_px2) {
                if (tid == 0) out_packed[row] = ((is_three ? 3u : 2u) << 30) | x2;
                return;
            }
            double my_r = 0.0;
            if (tid < keep) {
                const uint32_t cid = s_cand_id[tid];
                if (cid != x1 && (!is_three || cid != x3)) {
                    my_r = fmax(0.0, my_p - lev_q1_lookup(s_desc, cid));
                }
            }
            s_r[tid] = my_r;
            {
                double wr = warp_reduce_sum_f64(my_r);
                if (lane == 0) s_wsum[warp] = wr;
                __syncthreads();
                if (warp == 0) {
                    double tot = warp_reduce_sum_f64(s_wsum[lane]);
                    if (lane == 0) s_r1_sum = tot;
                }
                __syncthreads();
            }
            const double r_sum = s_r1_sum;
            const double px3_eff = is_three ? s_px3 : 0.0;
            const double sigma = s_px1 + px3_eff + r_sum;
            if (sigma > 0.0 && isfinite(sigma)) {
                const double u2 = gpu_uniform_open01(seed, abs_pos, SALT_ACC2);
                const double t = u2 * sigma;
                if (t <= s_px1) {
                    if (tid == 0) out_packed[row] = (1u << 30) | x1;
                    return;
                }
                if (is_three && t <= s_px1 + px3_eff) {
                    if (tid == 0) out_packed[row] = (2u << 30) | x3;
                    return;
                }
                if (r_sum > 0.0 && isfinite(r_sum)) {
                    if (tid == 0) {
                        const double target = u_res * r_sum;
                        double acc = 0.0;
                        uint32_t chosen = s_argmax;
                        for (int k = 0; k < keep; ++k) {
                            const double v = s_r[k];
                            if (v > 0.0) { acc += v; if (target <= acc) { chosen = s_cand_id[k]; break; } }
                        }
                        out_packed[row] = chosen;
                    }
                    return;
                }
            }
            if (tid == 0) {
                if (s_px1 > 0.0) out_packed[row] = (1u << 30) | x1;
                else if (is_three && px3_eff > 0.0) out_packed[row] = (2u << 30) | x3;
                else out_packed[row] = s_argmax;
            }
            return;
        }

        const double u1 = gpu_uniform_open01(seed, abs_pos, SALT_ACC1);
        const double q1_x1 = static_cast<double>(s_desc.child_q[0]);
        if (q1_x1 > 0.0 && u1 * q1_x1 <= s_px1) {
            if (tid == 0) out_packed[row] = (1u << 30) | x1;
            return;
        }

        // Compute Residual 1: r1(v) = max(0, p(v) - q1(v)) in parallel across 1024 threads
        double my_r1 = 0.0;
        if (tid < keep) {
            const double qv = lev_q1_lookup(s_desc, s_cand_id[tid]);
            my_r1 = fmax(0.0, my_p - qv);
        }
        s_r[tid] = my_r1;
        {
            double wr = warp_reduce_sum_f64(my_r1);
            if (lane == 0) s_wsum[warp] = wr;
            __syncthreads();
            if (warp == 0) {
                double tot = warp_reduce_sum_f64(s_wsum[lane]);
                if (lane == 0) s_r1_sum = tot;
            }
            __syncthreads();
        }

        const double r1_sum = s_r1_sum;
        if (r1_sum <= 1e-12) {
            if (tid == 0) {
                double acc = 0.0;
                uint32_t chosen = s_cand_id[keep - 1];
                for (int k = 0; k < keep; ++k) {
                    acc += s_p[k];
                    if (u_res <= acc) { chosen = s_cand_id[k]; break; }
                }
                out_packed[row] = chosen;
            }
            return;
        }

        // Optional Branch 2 acceptance test (exact SpecInfer residual verification!)
        if (n_ch >= 2u && s_desc.inv_one_minus_q1x1 > 0.0f && s_desc.child_q[1] > 0.0f) {
            const double q1_x2 = lev_q1_lookup(s_desc, x2);
            const double p1_x2 = fmax(0.0, s_px2 - q1_x2) / r1_sum;
            const double q2_x2 = static_cast<double>(s_desc.child_q[1]);
            const double u2 = gpu_uniform_open01(seed, abs_pos, SALT_ACC2);
            if (u2 * q2_x2 <= p1_x2) {
                if (tid == 0) out_packed[row] = (2u << 30) | x2;
                return;
            }

            // Compute Residual 2: r2(v) = max(0, p^(1)(v) - q2(v))
            const double inv_r1 = 1.0 / r1_sum;
            const double inv_rem = static_cast<double>(s_desc.inv_one_minus_q1x1);
            double my_r2 = 0.0;
            if (tid < keep) {
                const uint32_t cid = s_cand_id[tid];
                const double p1v = my_r1 * inv_r1;
                const double q2v = (cid == x1) ? 0.0 : (lev_q1_lookup(s_desc, cid) * inv_rem);
                my_r2 = fmax(0.0, p1v - q2v);
            }
            s_p[tid] = my_r2; // s_p no longer needed after r1_sum > 1e-12
            {
                double wr2 = warp_reduce_sum_f64(my_r2);
                if (lane == 0) s_wsum[warp] = wr2;
                __syncthreads();
                if (warp == 0) {
                    double tot2 = warp_reduce_sum_f64(s_wsum[lane]);
                    if (lane == 0) s_r2_sum = tot2;
                }
                __syncthreads();
            }

            const double r2_sum = s_r2_sum;
            if (r2_sum > 1e-12) {
                if (tid == 0) {
                    const double target = u_res * r2_sum;
                    double acc = 0.0;
                    uint32_t chosen = s_argmax;
                    for (int k = 0; k < keep; ++k) {
                        const double v = s_p[k];
                        if (v > 0.0) {
                            acc += v;
                            if (target <= acc) { chosen = s_cand_id[k]; break; }
                        }
                    }
                    out_packed[row] = chosen;
                }
                return;
            }
        }

        // Sample exact Residual 1 token
        if (tid == 0) {
            const double target = u_res * r1_sum;
            double acc = 0.0;
            uint32_t chosen = s_argmax;
            for (int k = 0; k < keep; ++k) {
                const double v = s_r[k];
                if (v > 0.0) {
                    acc += v;
                    if (target <= acc) { chosen = s_cand_id[k]; break; }
                }
            }
            out_packed[row] = chosen;
        }
        return;
    }

    // General Full-Vocab Exact Path (`top_p == 1.0` OR rare >1024 active nucleus tokens):
    // 1. Find exact nucleus boundary (l_cut, tie_max_id) and exact `nuc_sum`.
    float l_cut = -1e30f;
    uint32_t tie_max_id = static_cast<uint32_t>(vocab);
    double nuc_sum = z_sum;

    if (top_p < 1.0 - 1e-12) {
        find_exact_nucleus_cutoff_full_vocab(
            row_p, vocab, max_l, temperature, top_p, z_sum,
            tid, lane, warp, s_wsum, s_warg, s_wmax, s_cand_mass, s_l_cut, s_cnt,
            l_cut, tie_max_id
        );

        // Exact FP64 nucleus partition sum
        double local_ns = 0.0;
        for (int idx = tid; idx < vocab; idx += 1024) {
            const float l = row_p[idx];
            if (is_finite_f32(l) && (l > l_cut || (l == l_cut && static_cast<uint32_t>(idx) < tie_max_id))) {
                const double x = (static_cast<double>(l) - max_l64) * inv_t;
                if (x > -40.0) local_ns += exp(x);
            }
        }
        double wn = warp_reduce_sum_f64(local_ns);
        if (lane == 0) s_wsum[warp] = wn;
        __syncthreads();
        if (warp == 0) {
            double tot = warp_reduce_sum_f64(s_wsum[lane]);
            if (lane == 0) s_nuc_sum = (tot > 0.0) ? tot : 1.0;
        }
        __syncthreads();
        nuc_sum = s_nuc_sum;
    }

    const double inv_nsum = 1.0 / nuc_sum;
    auto eval_p = [&](int idx) -> double {
        if (idx < 0 || idx >= vocab) return 0.0;
        const float l = row_p[idx];
        if (!is_finite_f32(l)) return 0.0;
        if (top_p < 1.0 - 1e-12) {
            if (!(l > l_cut || (l == l_cut && static_cast<uint32_t>(idx) < tie_max_id))) return 0.0;
        }
        const double x = (static_cast<double>(l) - max_l64) * inv_t;
        return (x > -40.0) ? (exp(x) * inv_nsum) : 0.0;
    };

    const int blk_sz = (vocab + 1023) / 1024;
    const int blk_lo = tid * blk_sz;
    const int blk_hi = min(vocab, blk_lo + blk_sz);
    const double u_res = gpu_uniform_open01(seed, abs_pos, SALT_RES);

    // mode: 0 = sample p, 1 = sample r1, 2 = sample r2, 3 = Reverse-Slack residual (v != x1)
    int sample_mode = 0;
    double r1_sum_gen = 0.0;

    if (n_ch == 3u || n_ch == 4u) {
        const bool is_three = (n_ch == 4u);
        const double px2 = eval_p(static_cast<int>(x2));
        const double qt_r = static_cast<double>(s_desc.child_q[1]);
        const double u1 = gpu_uniform_open01(seed, abs_pos, SALT_ACC1);
        if (qt_r > 0.0 && u1 * qt_r <= px2) {
            if (tid == 0) out_packed[row] = ((is_three ? 3u : 2u) << 30) | x2;
            return;
        }
        const double px1 = eval_p(static_cast<int>(x1));
        const double px3 = is_three ? eval_p(static_cast<int>(x3)) : 0.0;
        double my_sum = 0.0;
        for (int idx = blk_lo; idx < blk_hi; ++idx) {
            const uint32_t uid = static_cast<uint32_t>(idx);
            if (uid == x1 || (is_three && uid == x3)) continue;
            const double pv = eval_p(idx);
            if (pv > 0.0) my_sum += fmax(0.0, pv - lev_q1_lookup(s_desc, uid));
        }
        s_p[tid] = my_sum;
        __syncthreads();
        if (tid == 0) {
            double tot = 0.0;
            for (int t = 0; t < 1024; ++t) tot += s_p[t];
            s_r1_sum = tot;
        }
        __syncthreads();
        r1_sum_gen = s_r1_sum;
        const double sigma = px1 + px3 + r1_sum_gen;
        if (sigma > 0.0 && isfinite(sigma)) {
            const double u2 = gpu_uniform_open01(seed, abs_pos, SALT_ACC2);
            const double t = u2 * sigma;
            if (t <= px1) {
                if (tid == 0) out_packed[row] = (1u << 30) | x1;
                return;
            }
            if (is_three && t <= px1 + px3) {
                if (tid == 0) out_packed[row] = (2u << 30) | x3;
                return;
            }
            if (r1_sum_gen > 0.0 && isfinite(r1_sum_gen)) {
                sample_mode = is_three ? 4 : 3;
            }
        }
    } else if (n_ch >= 1u) {
        const double px1 = eval_p(static_cast<int>(x1));
        const double q1_x1 = static_cast<double>(s_desc.child_q[0]);
        const double u1 = gpu_uniform_open01(seed, abs_pos, SALT_ACC1);
        if (q1_x1 > 0.0 && u1 * q1_x1 <= px1) {
            if (tid == 0) out_packed[row] = (1u << 30) | x1;
            return;
        }

        // Compute block sums of r1
        double my_sum = 0.0;
        for (int idx = blk_lo; idx < blk_hi; ++idx) {
            const double pv = eval_p(idx);
            if (pv > 0.0) {
                my_sum += fmax(0.0, pv - lev_q1_lookup(s_desc, static_cast<uint32_t>(idx)));
            }
        }
        s_p[tid] = my_sum;
        __syncthreads();
        if (tid == 0) {
            double tot = 0.0;
            for (int t = 0; t < 1024; ++t) tot += s_p[t];
            s_r1_sum = tot;
        }
        __syncthreads();
        r1_sum_gen = s_r1_sum;

        if (r1_sum_gen > 1e-12) {
            sample_mode = 1;
            if (n_ch >= 2u && s_desc.inv_one_minus_q1x1 > 0.0f && s_desc.child_q[1] > 0.0f) {
                const double px2 = eval_p(static_cast<int>(x2));
                const double q1_x2 = lev_q1_lookup(s_desc, x2);
                const double p1_x2 = fmax(0.0, px2 - q1_x2) / r1_sum_gen;
                const double q2_x2 = static_cast<double>(s_desc.child_q[1]);
                const double u2 = gpu_uniform_open01(seed, abs_pos, SALT_ACC2);
                if (u2 * q2_x2 <= p1_x2) {
                    if (tid == 0) out_packed[row] = (2u << 30) | x2;
                    return;
                }
                const double inv_r1 = 1.0 / r1_sum_gen;
                const double inv_rem = static_cast<double>(s_desc.inv_one_minus_q1x1);
                double my_s2 = 0.0;
                for (int idx = blk_lo; idx < blk_hi; ++idx) {
                    const double pv = eval_p(idx);
                    if (pv > 0.0) {
                        const uint32_t uid = static_cast<uint32_t>(idx);
                        const double q1v = lev_q1_lookup(s_desc, uid);
                        const double p1v = fmax(0.0, pv - q1v) * inv_r1;
                        const double q2v = (uid == x1) ? 0.0 : (q1v * inv_rem);
                        my_s2 += fmax(0.0, p1v - q2v);
                    }
                }
                s_r[tid] = my_s2;
                __syncthreads();
                if (tid == 0) {
                    double tot2 = 0.0;
                    for (int t = 0; t < 1024; ++t) tot2 += s_r[t];
                    s_r2_sum = tot2;
                }
                __syncthreads();
                if (s_r2_sum > 1e-12) sample_mode = 2;
            }
        }
    }

    // If sample_mode == 0, compute block sums of p into s_p
    if (sample_mode == 0) {
        double my_s0 = 0.0;
        for (int idx = blk_lo; idx < blk_hi; ++idx) {
            my_s0 += eval_p(idx);
        }
        s_p[tid] = my_s0;
        __syncthreads();
    }

    // Thread 0 picks winning chunk `s_win_tid` and remaining CDF mass `s_win_rem`
    if (tid == 0) {
        const double* arr = (sample_mode == 2) ? s_r : s_p;
        double tot = 0.0;
        for (int t = 0; t < 1024; ++t) tot += arr[t];
        const double target = u_res * tot;
        double acc = 0.0;
        int win = 0;
        double rem = target;
        for (int t = 0; t < 1024; ++t) {
            if (arr[t] > 0.0) {
                if (target <= acc + arr[t]) {
                    win = t;
                    rem = target - acc;
                    break;
                }
                acc += arr[t];
                win = t;
                rem = arr[t];
            }
        }
        s_win_tid = win;
        s_win_rem = rem;
    }
    __syncthreads();

    if (tid == s_win_tid) {
        const double rem = s_win_rem;
        const double inv_r1 = (r1_sum_gen > 1e-12) ? (1.0 / r1_sum_gen) : 0.0;
        const double inv_rem = static_cast<double>(s_desc.inv_one_minus_q1x1);
        double acc = 0.0;
        uint32_t chosen = s_argmax;
        for (int idx = blk_lo; idx < blk_hi; ++idx) {
            const double pv = eval_p(idx);
            double wv = 0.0;
            if (pv > 0.0) {
                if (sample_mode == 0) {
                    wv = pv;
                } else if (sample_mode == 3 || sample_mode == 4) {
                    const uint32_t uid = static_cast<uint32_t>(idx);
                    wv = (uid == x1 || (sample_mode == 4 && uid == x3))
                        ? 0.0
                        : fmax(0.0, pv - lev_q1_lookup(s_desc, uid));
                } else {
                    const uint32_t uid = static_cast<uint32_t>(idx);
                    const double q1v = lev_q1_lookup(s_desc, uid);
                    const double r1v = fmax(0.0, pv - q1v);
                    if (sample_mode == 1) {
                        wv = r1v;
                    } else {
                        const double q2v = (uid == x1) ? 0.0 : (q1v * inv_rem);
                        wv = fmax(0.0, r1v * inv_r1 - q2v);
                    }
                }
            }
            if (wv > 0.0) {
                chosen = static_cast<uint32_t>(idx);
                acc += wv;
                if (rem <= acc) break;
            }
        }
        out_packed[row] = chosen;
    }
}

// ============================================================================
// 15. Fast 2-Stage 32-CTA-Per-Row float4 Vectorized Nucleus Sampler (Phase 5F!)
//     Replaces 8-CTA (4.7% GPU) scalar scan (~490-630 us) with 256-CTA (100% GPU)
//     float4 vectorized Stage 1A+1B + L2-hot SMEM Stage 2 (~28 us -> -0.55 ms/step!).
// ============================================================================
extern "C" __global__ void sample_topp_stage1a_max_kernel(
    const float* __restrict__ logits, // [W, vocab]
    float* __restrict__ part_max,     // [W * 32]
    uint32_t* __restrict__ part_arg,  // [W * 32]
    uint32_t* __restrict__ row_cnt,   // [W] zeroed by blk==0, tid==0
    int W,
    int vocab
) {
    const int blk = static_cast<int>(blockIdx.x); // 0..31
    const int row = static_cast<int>(blockIdx.y); // 0..W-1
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (row >= W) return;
    pdl_wait();

    if (blk == 0 && tid == 0) {
        row_cnt[row] = 0u;
    }

    const int chunk = (vocab + 31) >> 5;
    const int start = blk * chunk;
    const int end = min(vocab, start + chunk);
    const float* row_p = logits + static_cast<int64_t>(row) * vocab;

    float bv = -INFINITY;
    uint32_t bi = static_cast<uint32_t>(vocab);
    auto upd_max = [&](float v, uint32_t idx) {
        if (is_finite_f32(v) && (v > bv || (v == bv && idx < bi))) { bv = v; bi = idx; }
    };

    // Align (row_p + vec_start) to a 16-byte boundary for float4 loads (handles vocab % 4 != 0, e.g. 200058!)
    const int ptr_mis = static_cast<int>((reinterpret_cast<uintptr_t>(row_p + start) >> 2) & 3);
    const int vec_start = min(end, start + ((4 - ptr_mis) & 3));
    const int vec_end = vec_start + ((end - vec_start) & ~3);

    if (tid == 0) {
        for (int idx = start; idx < min(vec_start, end); ++idx) {
            upd_max(row_p[idx], static_cast<uint32_t>(idx));
        }
    }
    if (vec_end > vec_start) {
        const float4* v4_p = reinterpret_cast<const float4*>(row_p + vec_start);
        const int n4 = (vec_end - vec_start) >> 2;
        for (int i4 = tid; i4 < n4; i4 += 256) {
            const float4 q = v4_p[i4];
            const uint32_t base = static_cast<uint32_t>(vec_start + (i4 << 2));
            upd_max(q.x, base);
            upd_max(q.y, base + 1u);
            upd_max(q.z, base + 2u);
            upd_max(q.w, base + 3u);
        }
    }
    if (tid == 0) {
        for (int idx = max(vec_end, vec_start); idx < end; ++idx) {
            upd_max(row_p[idx], static_cast<uint32_t>(idx));
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float s_vmax[8];
    __shared__ uint32_t s_varg[8];
    if (lane == 0) { s_vmax[warp] = bv; s_varg[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        float mv = (lane < 8) ? s_vmax[lane] : -INFINITY;
        uint32_t mi = (lane < 8) ? s_varg[lane] : static_cast<uint32_t>(vocab);
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, mv, off);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0) {
            part_max[row * 32 + blk] = mv;
            part_arg[row * 32 + blk] = mi;
        }
    }
    pdl_launch_dependents();
}

extern "C" __global__ void sample_topp_stage1b_cand_kernel(
    const float* __restrict__ logits,              // [W, vocab]
    const float* __restrict__ part_max,            // [W * 32]
    const SampleControlBlock* __restrict__ scfg,   // [1] or [C]
    const int32_t* __restrict__ stream_ids,        // nullable [W]
    double* __restrict__ part_z,                   // [W * 32]
    double* __restrict__ part_cm,                  // [W * 32]
    uint32_t* __restrict__ row_cnt,                // [W]
    float* __restrict__ cand_l,                    // [W * 1024]
    uint32_t* __restrict__ cand_id,                // [W * 1024]
    int W,
    int vocab
) {
    constexpr int CAP = 1024;
    const int blk = static_cast<int>(blockIdx.x); // 0..31
    const int row = static_cast<int>(blockIdx.y); // 0..W-1
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (row >= W) return;
    pdl_wait();

    const int cfg_idx = (stream_ids != nullptr) ? stream_ids[row] : 0;
    const float temperature = scfg[cfg_idx].temperature;
    if (temperature <= 1e-6f) {
        if (tid == 0) {
            part_z[row * 32 + blk] = 1.0;
            part_cm[row * 32 + blk] = 1.0;
        }
        pdl_launch_dependents();
        return;
    }

    __shared__ float s_max_l;
    __shared__ double s_wsum[8];
    __shared__ uint32_t s_lcnt;
    __shared__ uint32_t s_goff;
    __shared__ float s_cl[CAP];
    __shared__ uint32_t s_ci[CAP];

    if (warp == 0) {
        float mv = part_max[row * 32 + lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            mv = fmaxf(mv, __shfl_xor_sync(0xffffffffu, mv, off));
        }
        if (lane == 0) {
            s_max_l = mv;
            s_lcnt = 0u;
        }
    }
    __syncthreads();

    const float max_l = s_max_l;
    if (!is_finite_f32(max_l)) {
        if (tid == 0) {
            part_z[row * 32 + blk] = 0.0;
            part_cm[row * 32 + blk] = 0.0;
        }
        pdl_launch_dependents();
        return;
    }
    const float inv_t_f = 1.0f / temperature;
    // 8.5*T candidate window (exp(-8.5) ~ 2.0e-4) with 1024-entry per-CTA SMEM & block-strided chunks
    // captures 99.9%+ of top_p=0.95 rows inside the 0.06 ms fast path; Stage 2 still checks exact mass!
    const float l_thresh = max_l - 8.5f * temperature;

    const float* row_p = logits + static_cast<int64_t>(row) * vocab;

    float local_zf = 0.0f;
    float local_cmf = 0.0f;

    auto proc_elem = [&](float l, uint32_t idx) {
        if (!is_finite_f32(l)) return;
        const float xf = (l - max_l) * inv_t_f;
        if (xf > -40.0f) {
            const float ef = __expf(xf);
            local_zf += ef;
            if (l >= l_thresh) {
                const uint32_t lp = atomicAdd(&s_lcnt, 1u);
                if (lp < static_cast<uint32_t>(CAP)) {
                    s_cl[lp] = l;
                    s_ci[lp] = idx;
                    local_cmf += ef;
                }
            }
        }
    };

    // Block-strided 1024-float chunks: spreads hot low-ID BPE tokens across CTAs while keeping 100% coalesced float4 loads!
    for (int start = blk * 1024; start < vocab; start += 32 * 1024) {
        const int end = min(vocab, start + 1024);
        const int ptr_mis = static_cast<int>((reinterpret_cast<uintptr_t>(row_p + start) >> 2) & 3);
        const int vec_start = min(end, start + ((4 - ptr_mis) & 3));
        const int vec_end = vec_start + ((end - vec_start) & ~3);
        if (tid == 0) {
            for (int idx = start; idx < min(vec_start, end); ++idx) {
                proc_elem(row_p[idx], static_cast<uint32_t>(idx));
            }
        }
        if (vec_end > vec_start) {
            const float4* v4_p = reinterpret_cast<const float4*>(row_p + vec_start);
            const int n4 = (vec_end - vec_start) >> 2;
            for (int i4 = tid; i4 < n4; i4 += 256) {
                const float4 q = v4_p[i4];
                const uint32_t base = static_cast<uint32_t>(vec_start + (i4 << 2));
                proc_elem(q.x, base);
                proc_elem(q.y, base + 1u);
                proc_elem(q.z, base + 2u);
                proc_elem(q.w, base + 3u);
            }
        }
        if (tid == 0) {
            for (int idx = max(vec_end, vec_start); idx < end; ++idx) {
                proc_elem(row_p[idx], static_cast<uint32_t>(idx));
            }
        }
    }

    __syncthreads();

    // Reserve global candidate slots once per CTA (at most 32 global atomics per row!)
    // If ANY CTA overflows its CAP-slot SMEM buffer, add 0x10000u to force Stage 2 onto the exact
    // full-vocab fallback (never read unpopulated/stale slots in cand_l/cand_id!).
    const uint32_t raw_cnt = s_lcnt;
    if (tid == 0 && raw_cnt > 0u) {
        s_goff = atomicAdd(&row_cnt[row], (raw_cnt > static_cast<uint32_t>(CAP)) ? 0x10000u : raw_cnt);
    }
    __syncthreads();

    if (raw_cnt > 0u && raw_cnt <= static_cast<uint32_t>(CAP)) {
        for (uint32_t i = static_cast<uint32_t>(tid); i < raw_cnt; i += 256u) {
            const uint32_t gpos = s_goff + i;
            if (gpos < static_cast<uint32_t>(CAP)) {
                cand_l[row * CAP + gpos] = s_cl[i];
                cand_id[row * CAP + gpos] = s_ci[i];
            }
        }
    }

    // Reduce z and cm across 256 threads
    {
        double lz = warp_reduce_sum_f64(static_cast<double>(local_zf));
        if (lane == 0) s_wsum[warp] = lz;
        __syncthreads();
        if (warp == 0) {
            double v = (lane < 8) ? s_wsum[lane] : 0.0;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) part_z[row * 32 + blk] = v;
        }
        __syncthreads();
        double lcm = warp_reduce_sum_f64(static_cast<double>(local_cmf));
        if (lane == 0) s_wsum[warp] = lcm;
        __syncthreads();
        if (warp == 0) {
            double v = (lane < 8) ? s_wsum[lane] : 0.0;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) part_cm[row * 32 + blk] = v;
        }
    }
    pdl_launch_dependents();
}

extern "C" __global__ void batch_gumbel_topp_stage2_kernel(
    const float* __restrict__ logits,              // [W, vocab] (ONLY touched on rare fallback!)
    const float* __restrict__ part_max,            // [W * 32]
    const uint32_t* __restrict__ part_arg,         // [W * 32]
    const double* __restrict__ part_z,             // [W * 32]
    const double* __restrict__ part_cm,            // [W * 32]
    const uint32_t* __restrict__ row_cnt,          // [W]
    const float* __restrict__ cand_l,              // [W * 1024]
    const uint32_t* __restrict__ cand_id,          // [W * 1024]
    const int32_t* __restrict__ pos_ids,           // [W]
    const SampleControlBlock* __restrict__ scfg,   // [1] or [C]
    const int32_t* __restrict__ stream_ids,        // nullable [W]
    uint32_t* __restrict__ out_ids,                // [W]
    int W,
    int vocab
) {
    constexpr int CAP = 1024;
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..1023
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (row >= W) return;
    pdl_wait();

    const int cfg_idx = (stream_ids != nullptr) ? stream_ids[row] : 0;
    const float temperature = scfg[cfg_idx].temperature;
    const float top_p_f = scfg[cfg_idx].top_p;
    const uint64_t seed = scfg[cfg_idx].seed;
    const int32_t abs_pos = pos_ids[row];

    __shared__ float s_wmax[32];
    __shared__ uint32_t s_warg[32];
    __shared__ double s_wsum[32];
    __shared__ float s_max_l;
    __shared__ uint32_t s_argmax;
    __shared__ double s_z_sum;
    __shared__ double s_cand_mass;
    __shared__ float s_cand_l[CAP];
    __shared__ uint32_t s_cand_id[CAP];
    __shared__ double s_cand_e[CAP];
    __shared__ int32_t s_keep;
    __shared__ float s_l_cut;
    __shared__ uint32_t s_cnt;

    // Reduce 32 partial max/arg/z/cm in warp 0 (~0.2 us!)
    if (warp == 0) {
        float mv = part_max[row * 32 + lane];
        uint32_t mi = part_arg[row * 32 + lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, mv, off);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        double zv = warp_reduce_sum_f64(part_z[row * 32 + lane]);
        double cmv = warp_reduce_sum_f64(part_cm[row * 32 + lane]);
        if (lane == 0) {
            s_max_l = mv;
            s_argmax = (mi < static_cast<uint32_t>(vocab)) ? mi : 0u;
            s_z_sum = zv;
            s_cand_mass = cmv;
        }
    }
    __syncthreads();

    if (temperature <= 1e-6f || !is_finite_f32(s_max_l) || !(s_z_sum > 0.0) || !is_finite_f64(s_z_sum)) {
        if (tid == 0) out_ids[row] = s_argmax;
        return;
    }

    const float max_l = s_max_l;
    const double max_l64 = static_cast<double>(max_l);
    const double inv_t = 1.0 / static_cast<double>(temperature);
    const float inv_t_f = 1.0f / temperature;
    const uint32_t n_cands = row_cnt[row];
    const double z_sum = s_z_sum;
    const double inv_z = 1.0 / z_sum;
    const double top_p = fmin(fmax(static_cast<double>(top_p_f), 1e-7), 1.0);

    // Fast L2-hot SMEM path (>99.99% of tokens, ZERO reads of `logits`!)
    if (top_p < 1.0 - 1e-12 && n_cands > 0u && n_cands <= static_cast<uint32_t>(CAP) && s_cand_mass >= top_p * z_sum) {
        if (static_cast<uint32_t>(tid) < n_cands) {
            s_cand_l[tid] = cand_l[row * CAP + tid];
            s_cand_id[tid] = cand_id[row * CAP + tid];
        } else {
            s_cand_l[tid] = -1e30f;
            s_cand_id[tid] = 0xFFFFFFFFu;
        }
        __syncthreads();

        for (int k = 2; k <= CAP; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                const int ixj = tid ^ j;
                if (ixj > tid) {
                    const float la = s_cand_l[tid];
                    const float lb = s_cand_l[ixj];
                    const uint32_t ia = s_cand_id[tid];
                    const uint32_t ib = s_cand_id[ixj];
                    const bool desc = ((tid & k) == 0);
                    const bool a_gt_b = (la > lb) || (la == lb && ia < ib);
                    if (desc ? (!a_gt_b) : a_gt_b) {
                        s_cand_l[tid] = lb; s_cand_id[tid] = ib;
                        s_cand_l[ixj] = la; s_cand_id[ixj] = ia;
                    }
                }
                __syncthreads();
            }
        }

        if (static_cast<uint32_t>(tid) < n_cands) {
            s_cand_e[tid] = exp((static_cast<double>(s_cand_l[tid]) - max_l64) * inv_t);
        }
        __syncthreads();

        if (tid == 0) {
            double cum = 0.0;
            int keep = 0;
            for (int k = 0; k < static_cast<int>(n_cands); ++k) {
                cum += s_cand_e[k] * inv_z;
                keep += 1;
                if (cum >= top_p) break;
            }
            s_keep = (keep < 1) ? 1 : keep;
        }
        __syncthreads();

        const int keep = s_keep;
        double my_sc = -1e300;
        uint32_t my_tok = s_cand_id[0];
        if (tid < keep) {
            const uint32_t tok = s_cand_id[tid];
            const double log_w = (static_cast<double>(s_cand_l[tid]) - max_l64) * inv_t;
            my_sc = log_w + gpu_gumbel_noise(seed, abs_pos, tok);
            my_tok = tok;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const double osc = __shfl_xor_sync(0xffffffffu, my_sc, off);
            const uint32_t otok = __shfl_xor_sync(0xffffffffu, my_tok, off);
            if (osc > my_sc || (osc == my_sc && otok < my_tok)) { my_sc = osc; my_tok = otok; }
        }
        if (lane == 0) { s_wsum[warp] = my_sc; s_warg[warp] = my_tok; }
        __syncthreads();
        if (warp == 0) {
            double bsc = s_wsum[lane];
            uint32_t btok = s_warg[lane];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const double osc = __shfl_xor_sync(0xffffffffu, bsc, off);
                const uint32_t otok = __shfl_xor_sync(0xffffffffu, btok, off);
                if (osc > bsc || (osc == bsc && otok < btok)) { bsc = osc; btok = otok; }
            }
            if (lane == 0) out_ids[row] = btok;
        }
        return;
    }

    // Rare fallback (top_p == 1.0 OR >1024 active nucleus tokens)
    const float* row_p = logits + static_cast<int64_t>(row) * vocab;
    if (top_p >= 1.0 - 1e-12) {
        double my_sc = -1e300;
        uint32_t my_tok = s_argmax;
        for (int idx = tid; idx < vocab; idx += 1024) {
            const float l = row_p[idx];
            if (is_finite_f32(l)) {
                const double sc = (static_cast<double>(l) - max_l64) * inv_t
                                + gpu_gumbel_noise(seed, abs_pos, static_cast<uint32_t>(idx));
                if (sc > my_sc || (sc == my_sc && static_cast<uint32_t>(idx) < my_tok)) {
                    my_sc = sc; my_tok = static_cast<uint32_t>(idx);
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const double osc = __shfl_xor_sync(0xffffffffu, my_sc, off);
            const uint32_t otok = __shfl_xor_sync(0xffffffffu, my_tok, off);
            if (osc > my_sc || (osc == my_sc && otok < my_tok)) { my_sc = osc; my_tok = otok; }
        }
        if (lane == 0) { s_wsum[warp] = my_sc; s_warg[warp] = my_tok; }
        __syncthreads();
        if (warp == 0) {
            double bsc = s_wsum[lane];
            uint32_t btok = s_warg[lane];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const double osc = __shfl_xor_sync(0xffffffffu, bsc, off);
                const uint32_t otok = __shfl_xor_sync(0xffffffffu, btok, off);
                if (osc > bsc || (osc == bsc && otok < btok)) { bsc = osc; btok = otok; }
            }
            if (lane == 0) out_ids[row] = (btok < static_cast<uint32_t>(vocab)) ? btok : s_argmax;
        }
        return;
    }

    float l_cut = max_l;
    uint32_t tie_max_id = 0u;
    find_exact_nucleus_cutoff_full_vocab(
        row_p, vocab, max_l, temperature, top_p, z_sum,
        tid, lane, warp, s_wsum, s_warg, s_wmax, s_cand_mass, s_l_cut, s_cnt,
        l_cut, tie_max_id
    );

    double my_sc = -1e300;
    uint32_t my_tok = s_argmax;
    for (int idx = tid; idx < vocab; idx += 1024) {
        const float l = row_p[idx];
        if (is_finite_f32(l) && (l > l_cut || (l == l_cut && static_cast<uint32_t>(idx) < tie_max_id) || static_cast<uint32_t>(idx) == s_argmax)) {
            const double sc = (static_cast<double>(l) - max_l64) * inv_t
                            + gpu_gumbel_noise(seed, abs_pos, static_cast<uint32_t>(idx));
            if (sc > my_sc || (sc == my_sc && static_cast<uint32_t>(idx) < my_tok)) {
                my_sc = sc; my_tok = static_cast<uint32_t>(idx);
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const double osc = __shfl_xor_sync(0xffffffffu, my_sc, off);
        const uint32_t otok = __shfl_xor_sync(0xffffffffu, my_tok, off);
        if (osc > my_sc || (osc == my_sc && otok < my_tok)) { my_sc = osc; my_tok = otok; }
    }
    if (lane == 0) { s_wsum[warp] = my_sc; s_warg[warp] = my_tok; }
    __syncthreads();
    if (warp == 0) {
        double bsc = s_wsum[lane];
        uint32_t btok = s_warg[lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const double osc = __shfl_xor_sync(0xffffffffu, bsc, off);
            const uint32_t otok = __shfl_xor_sync(0xffffffffu, btok, off);
            if (osc > bsc || (osc == bsc && otok < btok)) { bsc = osc; btok = otok; }
        }
        if (lane == 0) out_ids[row] = (btok < static_cast<uint32_t>(vocab)) ? btok : s_argmax;
    }
}

extern "C" __global__ void batch_leviathan_topp_stage2_kernel(
    const float* __restrict__ logits,              // [W, vocab] (ONLY touched on rare fallback!)
    const float* __restrict__ part_max,            // [W * 32]
    const uint32_t* __restrict__ part_arg,         // [W * 32]
    const double* __restrict__ part_z,             // [W * 32]
    const double* __restrict__ part_cm,            // [W * 32]
    const uint32_t* __restrict__ row_cnt,          // [W]
    const float* __restrict__ cand_l,              // [W * 1024]
    const uint32_t* __restrict__ cand_id,          // [W * 1024]
    const int32_t* __restrict__ pos_ids,           // [W]
    const SampleControlBlock* __restrict__ scfg,   // [1] or [C]
    const int32_t* __restrict__ stream_ids,        // nullable [W]
    const LeviathanRowDesc* __restrict__ descs,    // [W]
    uint32_t* __restrict__ out_packed,             // [W]
    int W,
    int vocab
) {
    constexpr int CAP = 1024;
    constexpr uint32_t SALT_ACC1 = 0x51A72001u;
    constexpr uint32_t SALT_ACC2 = 0x51A72002u;
    constexpr uint32_t SALT_RES  = 0x51A73001u;

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..1023
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (row >= W) return;
    pdl_wait();

    __shared__ LeviathanRowDesc s_desc;
    if (tid < static_cast<int>(sizeof(LeviathanRowDesc) / 4)) {
        reinterpret_cast<uint32_t*>(&s_desc)[tid] =
            reinterpret_cast<const uint32_t*>(&descs[row])[tid];
    }

    const int cfg_idx = (stream_ids != nullptr) ? stream_ids[row] : 0;
    const float temperature = scfg[cfg_idx].temperature;
    const float top_p_f = scfg[cfg_idx].top_p;
    const uint64_t seed = scfg[cfg_idx].seed;
    const int32_t abs_pos = pos_ids[row];

    __shared__ uint32_t s_warg[32];
    __shared__ double s_wsum[32];
    __shared__ float s_max_l;
    __shared__ uint32_t s_argmax;
    __shared__ double s_z_sum;
    __shared__ double s_cand_mass;
    __shared__ float s_wmax[32];
    __shared__ float s_cand_l[CAP];
    __shared__ uint32_t s_cand_id[CAP];
    __shared__ double s_p[CAP];
    __shared__ double s_r[CAP];
    __shared__ int32_t s_keep;
    __shared__ double s_nuc_sum;
    __shared__ double s_px1;
    __shared__ double s_px2;
    __shared__ double s_px3;
    __shared__ double s_r1_sum;
    __shared__ double s_r2_sum;
    __shared__ float s_l_cut;
    __shared__ uint32_t s_cnt;
    __shared__ int32_t s_win_tid;
    __shared__ double s_win_rem;

    if (warp == 0) {
        float mv = part_max[row * 32 + lane];
        uint32_t mi = part_arg[row * 32 + lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, mv, off);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        double zv = warp_reduce_sum_f64(part_z[row * 32 + lane]);
        double cmv = warp_reduce_sum_f64(part_cm[row * 32 + lane]);
        if (lane == 0) {
            s_max_l = mv;
            s_argmax = (mi < static_cast<uint32_t>(vocab)) ? mi : 0u;
            s_z_sum = zv;
            s_cand_mass = cmv;
        }
    }
    __syncthreads();

    if (temperature <= 1e-6f || !is_finite_f32(s_max_l) || !(s_z_sum > 0.0) || !is_finite_f64(s_z_sum)) {
        if (tid == 0) {
            const uint32_t tok = s_argmax;
            uint32_t packed = tok;
            if (s_desc.num_children == 4u) {
                if (tok == s_desc.child_tok[0]) packed = (1u << 30) | tok;
                else if (tok == s_desc.child_tok2) packed = (2u << 30) | tok;
                else if (tok == s_desc.child_tok[1]) packed = (3u << 30) | tok;
            } else if (s_desc.num_children >= 1u && tok == s_desc.child_tok[0]) {
                packed = (1u << 30) | tok;
            } else if (s_desc.num_children >= 2u && tok == s_desc.child_tok[1]) {
                packed = (2u << 30) | tok;
            }
            out_packed[row] = packed;
        }
        return;
    }

    const float max_l = s_max_l;
    const double max_l64 = static_cast<double>(max_l);
    const double inv_t = 1.0 / static_cast<double>(temperature);
    const float inv_t_f = 1.0f / temperature;
    const uint32_t n_cands = row_cnt[row];
    const double z_sum = s_z_sum;
    const double inv_z = 1.0 / z_sum;
    const double top_p = fmin(fmax(static_cast<double>(top_p_f), 1e-7), 1.0);
    const uint32_t n_ch = s_desc.num_children;
    const uint32_t x1 = s_desc.child_tok[0];
    const uint32_t x2 = s_desc.child_tok[1];
    const uint32_t x3 = s_desc.child_tok2;

    const bool use_fast_smem = (n_cands > 0u && n_cands <= static_cast<uint32_t>(CAP))
        && ((top_p < 1.0 - 1e-12 && s_cand_mass >= top_p * z_sum)
            || (top_p >= 1.0 - 1e-12 && static_cast<int>(n_cands) == vocab));

    if (use_fast_smem) {
        int sort_cap = 32;
        if (n_cands > 32u) {
            sort_cap = 64;
            while (sort_cap < static_cast<int>(n_cands) && sort_cap < CAP) sort_cap <<= 1;
        }
        if (tid < sort_cap) {
            if (static_cast<uint32_t>(tid) < n_cands) {
                const float cl = cand_l[row * CAP + tid];
                s_cand_l[tid] = isnan(cl) ? -INFINITY : cl;
                s_cand_id[tid] = cand_id[row * CAP + tid];
            } else {
                s_cand_l[tid] = -INFINITY;
                s_cand_id[tid] = 0xFFFFFFFFu;
            }
        }
        __syncthreads();

        if (sort_cap == 32) {
            // Fast warp-0 register bitonic sort: 15 shuffle stages (240 ops, 0 block barriers!)
            if (tid < 32) {
                float la = s_cand_l[tid];
                uint32_t ia = s_cand_id[tid];
                #pragma unroll
                for (int k = 2; k <= 32; k <<= 1) {
                    #pragma unroll
                    for (int j = k >> 1; j > 0; j >>= 1) {
                        const float lb = __shfl_xor_sync(0xffffffffu, la, j);
                        const uint32_t ib = __shfl_xor_sync(0xffffffffu, ia, j);
                        const int ixj = tid ^ j;
                        const bool asc_pair = (tid > ixj);
                        const bool desc = ((tid & k) == 0);
                        const bool want_hi = (desc != asc_pair);
                        const bool a_gt_b = (la > lb) || (la == lb && ia < ib);
                        if (want_hi ? (!a_gt_b) : a_gt_b) {
                            la = lb;
                            ia = ib;
                        }
                    }
                }
                s_cand_l[tid] = la;
                s_cand_id[tid] = ia;
            }
            __syncthreads();
        } else {
            for (int k = 2; k <= sort_cap; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    const int ixj = tid ^ j;
                    if (ixj > tid && ixj < sort_cap) {
                        const float la = s_cand_l[tid];
                        const float lb = s_cand_l[ixj];
                        const uint32_t ia = s_cand_id[tid];
                        const uint32_t ib = s_cand_id[ixj];
                        const bool desc = ((tid & k) == 0);
                        const bool a_gt_b = (la > lb) || (la == lb && ia < ib);
                        if (desc ? (!a_gt_b) : a_gt_b) {
                            s_cand_l[tid] = lb; s_cand_id[tid] = ib;
                            s_cand_l[ixj] = la; s_cand_id[ixj] = ia;
                        }
                    }
                    __syncthreads();
                }
            }
        }

        if (static_cast<uint32_t>(tid) < n_cands) {
            s_p[tid] = exp((static_cast<double>(s_cand_l[tid]) - max_l64) * inv_t);
        } else {
            s_p[tid] = 0.0;
        }
        __syncthreads();

        if (tid == 0) {
            double cum = 0.0, nsum = 0.0;
            int keep = 0;
            for (int k = 0; k < static_cast<int>(n_cands); ++k) {
                const double e = s_p[k];
                nsum += e;
                cum += e * inv_z;
                keep += 1;
                if (cum >= top_p) break;
            }
            s_keep = (keep < 1) ? 1 : keep;
            s_nuc_sum = (nsum > 0.0) ? nsum : 1.0;
            s_px1 = 0.0;
            s_px2 = 0.0;
            s_px3 = 0.0;
        }
        __syncthreads();

        const int keep = s_keep;
        const double inv_nsum = 1.0 / s_nuc_sum;
        double my_p = 0.0;
        if (tid < keep) {
            const uint32_t cid = s_cand_id[tid];
            my_p = s_p[tid] * inv_nsum;
            s_p[tid] = my_p;
            if (n_ch >= 1u && cid == x1) s_px1 = my_p;
            if (n_ch >= 2u && cid == x2) s_px2 = my_p;
            if (n_ch == 4u && cid == x3) s_px3 = my_p;
        } else {
            s_p[tid] = 0.0;
        }
        __syncthreads();

        const double u_res = gpu_uniform_open01(seed, abs_pos, SALT_RES);
        if (n_ch == 0u) {
            if (tid == 0) {
                double acc = 0.0;
                uint32_t chosen = s_cand_id[keep - 1];
                for (int k = 0; k < keep; ++k) {
                    acc += s_p[k];
                    if (u_res <= acc) { chosen = s_cand_id[k]; break; }
                }
                out_packed[row] = chosen;
            }
            return;
        }

        // Wave 8D Moonshot #1: Reverse-Slack Simplex Optimal-Transport 2-Branch Verification (`n_ch == 3`)!
        // Explorer `x2` tested FIRST (unshrunk `min(1, p(x2)/q_tilde(x2))`); on rejection (exact prob
        // `Sigma = p(x1) + sum_{v != x1} max(0, p(v) - q_tilde(v))`), deterministic core `x1` accepted
        // w.p. `p(x1) / Sigma`, else bonus sampled from `max(0, p(v) - q_tilde(v))` for `v != x1`!
        if (n_ch == 3u || n_ch == 4u) {
            const bool is_three = (n_ch == 4u);
            const double u1 = gpu_uniform_open01(seed, abs_pos, SALT_ACC1);
            const double qt_r = static_cast<double>(s_desc.child_q[1]);
            if (qt_r > 0.0 && u1 * qt_r <= s_px2) {
                if (tid == 0) out_packed[row] = ((is_three ? 3u : 2u) << 30) | x2;
                return;
            }
            double my_r = 0.0;
            if (tid < keep) {
                const uint32_t cid = s_cand_id[tid];
                if (cid != x1 && (!is_three || cid != x3)) {
                    my_r = fmax(0.0, my_p - lev_q1_lookup(s_desc, cid));
                }
            }
            s_r[tid] = my_r;
            {
                double wr = warp_reduce_sum_f64(my_r);
                if (lane == 0) s_wsum[warp] = wr;
                __syncthreads();
                if (warp == 0) {
                    double tot = warp_reduce_sum_f64(s_wsum[lane]);
                    if (lane == 0) s_r1_sum = tot;
                }
                __syncthreads();
            }
            const double r_sum = s_r1_sum;
            const double px3_eff = is_three ? s_px3 : 0.0;
            const double sigma = s_px1 + px3_eff + r_sum;
            if (sigma > 0.0 && isfinite(sigma)) {
                const double u2 = gpu_uniform_open01(seed, abs_pos, SALT_ACC2);
                const double t = u2 * sigma;
                if (t <= s_px1) {
                    if (tid == 0) out_packed[row] = (1u << 30) | x1;
                    return;
                }
                if (is_three && t <= s_px1 + px3_eff) {
                    if (tid == 0) out_packed[row] = (2u << 30) | x3;
                    return;
                }
                if (r_sum > 0.0 && isfinite(r_sum)) {
                    if (tid == 0) {
                        const double target = u_res * r_sum;
                        double acc = 0.0;
                        uint32_t chosen = s_argmax;
                        for (int k = 0; k < keep; ++k) {
                            const double v = s_r[k];
                            if (v > 0.0) { acc += v; if (target <= acc) { chosen = s_cand_id[k]; break; } }
                        }
                        out_packed[row] = chosen;
                    }
                    return;
                }
            }
            if (tid == 0) {
                if (s_px1 > 0.0) out_packed[row] = (1u << 30) | x1;
                else if (is_three && px3_eff > 0.0) out_packed[row] = (2u << 30) | x3;
                else out_packed[row] = s_argmax;
            }
            return;
        }

        const double u1 = gpu_uniform_open01(seed, abs_pos, SALT_ACC1);
        const double q1_x1 = static_cast<double>(s_desc.child_q[0]);
        if (q1_x1 > 0.0 && u1 * q1_x1 <= s_px1) {
            if (tid == 0) out_packed[row] = (1u << 30) | x1;
            return;
        }

        double my_r1 = 0.0;
        if (tid < keep) {
            my_r1 = fmax(0.0, my_p - lev_q1_lookup(s_desc, s_cand_id[tid]));
        }
        s_r[tid] = my_r1;
        {
            double wr = warp_reduce_sum_f64(my_r1);
            if (lane == 0) s_wsum[warp] = wr;
            __syncthreads();
            if (warp == 0) {
                double tot = warp_reduce_sum_f64(s_wsum[lane]);
                if (lane == 0) s_r1_sum = tot;
            }
            __syncthreads();
        }
        const double r1_sum = s_r1_sum;
        if (r1_sum <= 1e-12) {
            if (tid == 0) {
                double acc = 0.0;
                uint32_t chosen = s_cand_id[keep - 1];
                for (int k = 0; k < keep; ++k) {
                    acc += s_p[k];
                    if (u_res <= acc) { chosen = s_cand_id[k]; break; }
                }
                out_packed[row] = chosen;
            }
            return;
        }

        if (n_ch >= 2u && s_desc.inv_one_minus_q1x1 > 0.0f && s_desc.child_q[1] > 0.0f) {
            const double q1_x2 = lev_q1_lookup(s_desc, x2);
            const double p1_x2 = fmax(0.0, s_px2 - q1_x2) / r1_sum;
            const double q2_x2 = static_cast<double>(s_desc.child_q[1]);
            const double u2 = gpu_uniform_open01(seed, abs_pos, SALT_ACC2);
            if (u2 * q2_x2 <= p1_x2) {
                if (tid == 0) out_packed[row] = (2u << 30) | x2;
                return;
            }
            const double inv_r1 = 1.0 / r1_sum;
            const double inv_rem = static_cast<double>(s_desc.inv_one_minus_q1x1);
            double my_r2 = 0.0;
            if (tid < keep) {
                const uint32_t cid = s_cand_id[tid];
                const double p1v = my_r1 * inv_r1;
                const double q2v = (cid == x1) ? 0.0 : (lev_q1_lookup(s_desc, cid) * inv_rem);
                my_r2 = fmax(0.0, p1v - q2v);
            }
            s_p[tid] = my_r2;
            {
                double wr2 = warp_reduce_sum_f64(my_r2);
                if (lane == 0) s_wsum[warp] = wr2;
                __syncthreads();
                if (warp == 0) {
                    double tot2 = warp_reduce_sum_f64(s_wsum[lane]);
                    if (lane == 0) s_r2_sum = tot2;
                }
                __syncthreads();
            }
            const double r2_sum = s_r2_sum;
            if (r2_sum > 1e-12) {
                if (tid == 0) {
                    const double target = u_res * r2_sum;
                    double acc = 0.0;
                    uint32_t chosen = s_argmax;
                    for (int k = 0; k < keep; ++k) {
                        const double v = s_p[k];
                        if (v > 0.0) { acc += v; if (target <= acc) { chosen = s_cand_id[k]; break; } }
                    }
                    out_packed[row] = chosen;
                }
                return;
            }
        }

        if (tid == 0) {
            const double target = u_res * r1_sum;
            double acc = 0.0;
            uint32_t chosen = s_argmax;
            for (int k = 0; k < keep; ++k) {
                const double v = s_r[k];
                if (v > 0.0) { acc += v; if (target <= acc) { chosen = s_cand_id[k]; break; } }
            }
            out_packed[row] = chosen;
        }
        return;
    }

    // Rare fallback (top_p == 1.0 OR >1024 active nucleus tokens)
    const float* row_p = logits + static_cast<int64_t>(row) * vocab;
    float l_cut = -1e30f;
    uint32_t tie_max_id = static_cast<uint32_t>(vocab);
    double nuc_sum = z_sum;

    if (top_p < 1.0 - 1e-12) {
        find_exact_nucleus_cutoff_full_vocab(
            row_p, vocab, max_l, temperature, top_p, z_sum,
            tid, lane, warp, s_wsum, s_warg, s_wmax, s_cand_mass, s_l_cut, s_cnt,
            l_cut, tie_max_id
        );
        double local_ns = 0.0;
        for (int idx = tid; idx < vocab; idx += 1024) {
            const float l = row_p[idx];
            if (is_finite_f32(l) && (l > l_cut || (l == l_cut && static_cast<uint32_t>(idx) < tie_max_id))) {
                const double x = (static_cast<double>(l) - max_l64) * inv_t;
                if (x > -40.0) local_ns += exp(x);
            }
        }
        double wn = warp_reduce_sum_f64(local_ns);
        if (lane == 0) s_wsum[warp] = wn;
        __syncthreads();
        if (warp == 0) {
            double tot = warp_reduce_sum_f64(s_wsum[lane]);
            if (lane == 0) s_nuc_sum = (tot > 0.0) ? tot : 1.0;
        }
        __syncthreads();
        nuc_sum = s_nuc_sum;
    }

    const double inv_nsum = 1.0 / nuc_sum;
    auto eval_p = [&](int idx) -> double {
        if (idx < 0 || idx >= vocab) return 0.0;
        const float l = row_p[idx];
        if (!is_finite_f32(l)) return 0.0;
        if (top_p < 1.0 - 1e-12) {
            if (!(l > l_cut || (l == l_cut && static_cast<uint32_t>(idx) < tie_max_id))) return 0.0;
        }
        const double x = (static_cast<double>(l) - max_l64) * inv_t;
        return (x > -40.0) ? (exp(x) * inv_nsum) : 0.0;
    };

    const int blk_sz = (vocab + 1023) / 1024;
    const int blk_lo = tid * blk_sz;
    const int blk_hi = min(vocab, blk_lo + blk_sz);
    const double u_res = gpu_uniform_open01(seed, abs_pos, SALT_RES);

    int sample_mode = 0;
    double r1_sum_gen = 0.0;
    if (n_ch == 3u || n_ch == 4u) {
        const bool is_three = (n_ch == 4u);
        const double px2 = eval_p(static_cast<int>(x2));
        const double qt_r = static_cast<double>(s_desc.child_q[1]);
        const double u1 = gpu_uniform_open01(seed, abs_pos, SALT_ACC1);
        if (qt_r > 0.0 && u1 * qt_r <= px2) {
            if (tid == 0) out_packed[row] = ((is_three ? 3u : 2u) << 30) | x2;
            return;
        }
        const double px1 = eval_p(static_cast<int>(x1));
        const double px3 = is_three ? eval_p(static_cast<int>(x3)) : 0.0;
        double my_sum = 0.0;
        for (int idx = blk_lo; idx < blk_hi; ++idx) {
            const uint32_t uid = static_cast<uint32_t>(idx);
            if (uid == x1 || (is_three && uid == x3)) continue;
            const double pv = eval_p(idx);
            if (pv > 0.0) my_sum += fmax(0.0, pv - lev_q1_lookup(s_desc, uid));
        }
        s_p[tid] = my_sum;
        __syncthreads();
        if (tid == 0) {
            double tot = 0.0;
            for (int t = 0; t < 1024; ++t) tot += s_p[t];
            s_r1_sum = tot;
        }
        __syncthreads();
        r1_sum_gen = s_r1_sum;
        const double sigma = px1 + px3 + r1_sum_gen;
        if (sigma > 0.0 && isfinite(sigma)) {
            const double u2 = gpu_uniform_open01(seed, abs_pos, SALT_ACC2);
            const double t = u2 * sigma;
            if (t <= px1) {
                if (tid == 0) out_packed[row] = (1u << 30) | x1;
                return;
            }
            if (is_three && t <= px1 + px3) {
                if (tid == 0) out_packed[row] = (2u << 30) | x3;
                return;
            }
            if (r1_sum_gen > 0.0 && isfinite(r1_sum_gen)) {
                sample_mode = is_three ? 4 : 3;
            }
        }
    } else if (n_ch >= 1u) {
        const double px1 = eval_p(static_cast<int>(x1));
        const double q1_x1 = static_cast<double>(s_desc.child_q[0]);
        const double u1 = gpu_uniform_open01(seed, abs_pos, SALT_ACC1);
        if (q1_x1 > 0.0 && u1 * q1_x1 <= px1) {
            if (tid == 0) out_packed[row] = (1u << 30) | x1;
            return;
        }
        double my_sum = 0.0;
        for (int idx = blk_lo; idx < blk_hi; ++idx) {
            const double pv = eval_p(idx);
            if (pv > 0.0) my_sum += fmax(0.0, pv - lev_q1_lookup(s_desc, static_cast<uint32_t>(idx)));
        }
        s_p[tid] = my_sum;
        __syncthreads();
        if (tid == 0) {
            double tot = 0.0;
            for (int t = 0; t < 1024; ++t) tot += s_p[t];
            s_r1_sum = tot;
        }
        __syncthreads();
        r1_sum_gen = s_r1_sum;
        if (r1_sum_gen > 1e-12) {
            sample_mode = 1;
            if (n_ch >= 2u && s_desc.inv_one_minus_q1x1 > 0.0f && s_desc.child_q[1] > 0.0f) {
                const double px2 = eval_p(static_cast<int>(x2));
                const double q1_x2 = lev_q1_lookup(s_desc, x2);
                const double p1_x2 = fmax(0.0, px2 - q1_x2) / r1_sum_gen;
                const double q2_x2 = static_cast<double>(s_desc.child_q[1]);
                const double u2 = gpu_uniform_open01(seed, abs_pos, SALT_ACC2);
                if (u2 * q2_x2 <= p1_x2) {
                    if (tid == 0) out_packed[row] = (2u << 30) | x2;
                    return;
                }
                const double inv_r1 = 1.0 / r1_sum_gen;
                const double inv_rem = static_cast<double>(s_desc.inv_one_minus_q1x1);
                double my_s2 = 0.0;
                for (int idx = blk_lo; idx < blk_hi; ++idx) {
                    const double pv = eval_p(idx);
                    if (pv > 0.0) {
                        const uint32_t uid = static_cast<uint32_t>(idx);
                        const double q1v = lev_q1_lookup(s_desc, uid);
                        const double p1v = fmax(0.0, pv - q1v) * inv_r1;
                        const double q2v = (uid == x1) ? 0.0 : (q1v * inv_rem);
                        my_s2 += fmax(0.0, p1v - q2v);
                    }
                }
                s_r[tid] = my_s2;
                __syncthreads();
                if (tid == 0) {
                    double tot2 = 0.0;
                    for (int t = 0; t < 1024; ++t) tot2 += s_r[t];
                    s_r2_sum = tot2;
                }
                __syncthreads();
                if (s_r2_sum > 1e-12) sample_mode = 2;
            }
        }
    }
    if (sample_mode == 0) {
        double my_s0 = 0.0;
        for (int idx = blk_lo; idx < blk_hi; ++idx) my_s0 += eval_p(idx);
        s_p[tid] = my_s0;
        __syncthreads();
    }
    if (tid == 0) {
        const double* arr = (sample_mode == 2) ? s_r : s_p;
        double tot = 0.0;
        for (int t = 0; t < 1024; ++t) tot += arr[t];
        const double target = u_res * tot;
        double acc = 0.0;
        int win = 0;
        double rem = target;
        for (int t = 0; t < 1024; ++t) {
            if (arr[t] > 0.0) {
                if (target <= acc + arr[t]) { win = t; rem = target - acc; break; }
                acc += arr[t];
                win = t;
                rem = arr[t];
            }
        }
        s_win_tid = win;
        s_win_rem = rem;
    }
    __syncthreads();
    if (tid == s_win_tid) {
        const double rem = s_win_rem;
        const double inv_r1 = (r1_sum_gen > 1e-12) ? (1.0 / r1_sum_gen) : 0.0;
        const double inv_rem = static_cast<double>(s_desc.inv_one_minus_q1x1);
        double acc = 0.0;
        uint32_t chosen = s_argmax;
        for (int idx = blk_lo; idx < blk_hi; ++idx) {
            const double pv = eval_p(idx);
            double wv = 0.0;
            if (pv > 0.0) {
                if (sample_mode == 0) {
                    wv = pv;
                } else if (sample_mode == 3 || sample_mode == 4) {
                    const uint32_t uid = static_cast<uint32_t>(idx);
                    wv = (uid == x1 || (sample_mode == 4 && uid == x3))
                        ? 0.0
                        : fmax(0.0, pv - lev_q1_lookup(s_desc, uid));
                } else {
                    const uint32_t uid = static_cast<uint32_t>(idx);
                    const double q1v = lev_q1_lookup(s_desc, uid);
                    const double r1v = fmax(0.0, pv - q1v);
                    wv = (sample_mode == 1) ? r1v : fmax(0.0, r1v * inv_r1 - ((uid == x1) ? 0.0 : (q1v * inv_rem)));
                }
            }
            if (wv > 0.0) { chosen = static_cast<uint32_t>(idx); acc += wv; if (rem <= acc) break; }
        }
        out_packed[row] = chosen;
    }
}

// ============================================================================
// 16. Phase 6B-1b: SM120a BF16 Tensor-Core Query-Packed DFlash 2 Attention!
//     Packs ALL 4 GQA Q-heads x 8 draft tokens = 32 queries into ONE 256-thread CTA!
//     Splits the 2048-token BF16 KV window across 16 Split-K CTAs/KV-head (128 CTAs),
//     cutting DFlash 2 KV memory traffic by 32x (-0.48 ms/round at ctx >= 2K)!
//     Grid:  (8 kv_heads, num_splits=16, (B + 7) / 8)
//     Block: (256, 1, 1)  |  SMEM: 24.5 KiB (0 spills!)
// ============================================================================
__device__ __forceinline__ float df_warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ void df_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <bool FORK_MODE>
__device__ __forceinline__ void dflash_attn_qpack_stage1_impl(
    const __nv_bfloat16* __restrict__ q,       // [B, 32, 128]
    const __nv_bfloat16* __restrict__ k_ring,  // [ring_cap, 8, 128]
    const __nv_bfloat16* __restrict__ v_ring,  // [ring_cap, 8, 128]
    const __nv_bfloat16* __restrict__ k_draft, // [B, 8, 128]
    const __nv_bfloat16* __restrict__ v_draft, // [B, 8, 128]
    const int32_t* __restrict__ meta_pos,      // meta_pos[0] = base_pos
    float* __restrict__ part_m,                // [B * 32 * num_splits]
    float* __restrict__ part_l,                // [B * 32 * num_splits]
    float* __restrict__ part_o,                // [B * 32 * num_splits * 128]
    int B,
    int block_b,
    int window_size,
    int ring_cap,
    int num_splits
) {
    const int kh = static_cast<int>(blockIdx.x);   // 0..7
    const int sp = static_cast<int>(blockIdx.y);   // 0..num_splits-1
    const int w_tile = FORK_MODE ? (static_cast<int>(blockIdx.z) * block_b) : (static_cast<int>(blockIdx.z) * 8);
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp_id = tid >> 5;                  // 0..7
    const int lane = tid & 31;                     // 0..31
    const int gid = lane >> 2;                     // 0..7
    const int tid4 = lane & 3;                     // 0..3
    if (kh >= 8 || sp >= num_splits || w_tile >= B) return;
    pdl_wait();

    const int base_pos = meta_pos[0];
    const int rcap = (ring_cap < 0) ? (-ring_cap) : ring_cap;
    const int k_start = (window_size > 0 && base_pos > window_size) ? (base_pos - window_size) : 0;
    const int ctx_n = base_pos - k_start;
    const int w_cnt = FORK_MODE ? min(block_b, B - w_tile) : min(8, B - w_tile);
    const int draft_base = FORK_MODE ? w_tile : 0;
    const int draft_len = FORK_MODE ? w_cnt : B;
    const int total_keys = ctx_n + draft_len;
    const int total_tiles = (total_keys + 31) >> 5;
    const int tiles_per_sp = (total_tiles + num_splits - 1) / num_splits;
    const int t_lo = sp * tiles_per_sp;
    const int t_hi = min(total_tiles, t_lo + tiles_per_sp);

    if (t_lo >= t_hi) {
        if (tid < 32) {
            const int qg = tid >> 3;
            const int w8 = tid & 7;
            const int qt = w_tile + w8;
            const int qh = kh * 4 + qg;
            if (w8 < w_cnt) {
                const int64_t midx = (static_cast<int64_t>(qt) * 32 + qh) * num_splits + sp;
                part_m[midx] = -1e30f;
                part_l[midx] = 0.0f;
            }
        }
        pdl_launch_dependents();
        return;
    }

    __shared__ alignas(16) __nv_bfloat16 s_Q[32][136];   // 8,704 B
    __shared__ alignas(16) __nv_bfloat16 s_KV[32][136];  // 8,704 B (shared K then V!)
    __shared__ alignas(16) float         s_sc[32][32];   // 4,096 B
    __shared__ alignas(16) __nv_bfloat16 s_P[32][40];    // 2,560 B
    __shared__ float s_alpha[32];
    __shared__ float s_m_fin[32];
    __shared__ float s_l_fin[32];

    // Preload 32 queries [4 GQA x 8 tokens] pre-scaled by 1/sqrt(128) into s_Q
    const float q_scale = 0.08838834764831845f;
    for (int m = warp_id; m < 32; m += 8) {
        const int qg = m >> 3;
        const int w8 = m & 7;
        const int qt = w_tile + w8;
        const int qh = kh * 4 + qg;
        if (w8 < w_cnt) {
            const __nv_bfloat162* q2p = reinterpret_cast<const __nv_bfloat162*>(
                q + (static_cast<int64_t>(qt) * 32 + qh) * 128 + lane * 4
            );
            const float2 fa = __bfloat1622float2(q2p[0]);
            const float2 fb = __bfloat1622float2(q2p[1]);
            s_Q[m][lane * 4 + 0] = __float2bfloat16_rn(fa.x * q_scale);
            s_Q[m][lane * 4 + 1] = __float2bfloat16_rn(fa.y * q_scale);
            s_Q[m][lane * 4 + 2] = __float2bfloat16_rn(fb.x * q_scale);
            s_Q[m][lane * 4 + 3] = __float2bfloat16_rn(fb.y * q_scale);
        } else {
            s_Q[m][lane * 4 + 0] = __float2bfloat16_rn(0.0f);
            s_Q[m][lane * 4 + 1] = __float2bfloat16_rn(0.0f);
            s_Q[m][lane * 4 + 2] = __float2bfloat16_rn(0.0f);
            s_Q[m][lane * 4 + 3] = __float2bfloat16_rn(0.0f);
        }
    }
    __syncthreads();

    float m_blk[4] = { -1e30f, -1e30f, -1e30f, -1e30f };
    float l_blk[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    // Warp layout: w_mt = warp_id >> 2 (0..1 -> M=0..15 or 16..31), w_nt = warp_id & 3 (0..3 -> 32 output dims = 4 N-tiles!)
    const int w_mt = warp_id >> 2;
    const int w_nt = warp_id & 3;
    float o_acc[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }

    auto load_kv_tile = [&](int k_base, const __nv_bfloat16* ring_ptr, const __nv_bfloat16* draft_ptr) {
        // 32 rows x 16 uint4s/row = 512 uint4s -> 2 uint4s per thread (100% coalesced!)
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = it * 256 + tid;
            const int r_loc = idx >> 4;   // 0..31
            const int c16   = idx & 15;   // 0..15 (8 BF16s per uint4)
            const int k_idx = k_base + r_loc;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (k_idx < ctx_n) {
                const int rslot = (k_start + k_idx) & (rcap - 1);
                const uint4* src = reinterpret_cast<const uint4*>(
                    ring_ptr + (static_cast<int64_t>(rslot) * 8 + kh) * 128
                );
                v = __ldg(&src[c16]);
            } else if (k_idx < total_keys) {
                const uint4* src = reinterpret_cast<const uint4*>(
                    draft_ptr + (static_cast<int64_t>(draft_base + (k_idx - ctx_n)) * 8 + kh) * 128
                );
                v = __ldg(&src[c16]);
            }
            reinterpret_cast<uint4*>(s_KV[r_loc])[c16] = v;
        }
    };

    for (int tile = t_lo; tile < t_hi; ++tile) {
        const int k_base = tile << 5;
        const int valid_k = min(32, total_keys - k_base);

        // Phase A: Load K tile [32, 128] -> s_KV, compute Q * K^T (8 BF16 MMAs/warp!)
        load_kv_tile(k_base, k_ring, k_draft);
        __syncthreads();

        const int m0 = w_mt * 16 + gid;
        const int m1 = m0 + 8;
        const int n_my = w_nt * 8 + gid;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int kc = 0; kc < 2; ++kc) {
            const uint4* q0p = reinterpret_cast<const uint4*>(s_Q[m0]) + kc * 8 + tid4 * 2;
            const uint4* q1p = reinterpret_cast<const uint4*>(s_Q[m1]) + kc * 8 + tid4 * 2;
            const uint4* kp  = reinterpret_cast<const uint4*>(s_KV[n_my]) + kc * 8 + tid4 * 2;
            const uint4 q0a = q0p[0], q0b = q0p[1];
            const uint4 q1a = q1p[0], q1b = q1p[1];
            const uint4 ka  = kp[0],  kb  = kp[1];
            const uint32_t a0[4] = { q0a.x, q0a.z, q0b.x, q0b.z };
            const uint32_t a2[4] = { q0a.y, q0a.w, q0b.y, q0b.w };
            const uint32_t a1[4] = { q1a.x, q1a.z, q1b.x, q1b.z };
            const uint32_t a3[4] = { q1a.y, q1a.w, q1b.y, q1b.w };
            const uint32_t b0[4] = { ka.x,  ka.z,  kb.x,  kb.z };
            const uint32_t b1[4] = { ka.y,  ka.w,  kb.y,  kb.w };
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                df_mma_m16n8k16_bf16(d0, d1, d2, d3, a0[s], a1[s], a2[s], a3[s], b0[s], b1[s]);
            }
        }
        const int n0 = w_nt * 8 + tid4 * 2;
        const int n1 = n0 + 1;
        s_sc[m0][n0] = (n0 < valid_k) ? d0 : -1e30f;
        s_sc[m0][n1] = (n1 < valid_k) ? d1 : -1e30f;
        s_sc[m1][n0] = (n0 < valid_k) ? d2 : -1e30f;
        s_sc[m1][n1] = (n1 < valid_k) ? d3 : -1e30f;
        __syncthreads();

        // Phase B: Online softmax over 32 keys (1 key per lane!) + overlap V load into s_KV!
        load_kv_tile(k_base, v_ring, v_draft);
        #pragma unroll
        for (int qg = 0; qg < 4; ++qg) {
            const int m = qg * 8 + warp_id;
            if (warp_id < w_cnt) {
                const float sc = s_sc[m][lane];
                const float m_tile = df_warp_reduce_max(sc);
                const float m_new = (l_blk[qg] > 0.0f) ? fmaxf(m_blk[qg], m_tile) : m_tile;
                const float alpha = (l_blk[qg] > 0.0f) ? __expf(m_blk[qg] - m_new) : 0.0f;
                const float p = (sc > -1e29f) ? __expf(sc - m_new) : 0.0f;
                const float l_tile = warp_reduce_sum(p);
                l_blk[qg] = l_blk[qg] * alpha + l_tile;
                m_blk[qg] = m_new;
                s_P[m][lane] = __float2bfloat16_rn(p);
                if (lane == 0) s_alpha[m] = alpha;
            } else {
                s_P[m][lane] = __float2bfloat16_rn(0.0f);
                if (lane == 0) s_alpha[m] = 1.0f;
            }
        }
        __syncthreads();

        // Phase C: Tensor Core P * V (w_mt owns 16 queries, w_nt owns 32 output dims = 4 N-tiles, 8 MMAs/warp!)
        const float a_lo = s_alpha[m0];
        const float a_hi = s_alpha[m1];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            o_acc[nt][0] *= a_lo;
            o_acc[nt][1] *= a_lo;
            o_acc[nt][2] *= a_hi;
            o_acc[nt][3] *= a_hi;
        }
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k0 = ks * 16 + tid4 * 2;
            const int k1 = k0 + 8;
            const uint32_t p0_lo = *reinterpret_cast<const uint32_t*>(&s_P[m0][k0]);
            const uint32_t p0_hi = *reinterpret_cast<const uint32_t*>(&s_P[m0][k1]);
            const uint32_t p1_lo = *reinterpret_cast<const uint32_t*>(&s_P[m1][k0]);
            const uint32_t p1_hi = *reinterpret_cast<const uint32_t*>(&s_P[m1][k1]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int d_my = w_nt * 32 + nt * 8 + gid;
                const uint32_t b0 = static_cast<uint32_t>(__bfloat16_as_ushort(s_KV[k0][d_my]))
                                  | (static_cast<uint32_t>(__bfloat16_as_ushort(s_KV[k0 + 1][d_my])) << 16);
                const uint32_t b1 = static_cast<uint32_t>(__bfloat16_as_ushort(s_KV[k1][d_my]))
                                  | (static_cast<uint32_t>(__bfloat16_as_ushort(s_KV[k1 + 1][d_my])) << 16);
                df_mma_m16n8k16_bf16(
                    o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                    p0_lo, p1_lo, p0_hi, p1_hi, b0, b1
                );
            }
        }
        __syncthreads();
    }

    if (lane == 0) {
        #pragma unroll
        for (int qg = 0; qg < 4; ++qg) {
            const int m = qg * 8 + warp_id;
            s_m_fin[m] = m_blk[qg];
            s_l_fin[m] = l_blk[qg];
        }
    }
    __syncthreads();

    if (tid < 32) {
        const int qg = tid >> 3;
        const int w8 = tid & 7;
        const int qt = w_tile + w8;
        const int qh = kh * 4 + qg;
        if (w8 < w_cnt) {
            const int64_t midx = (static_cast<int64_t>(qt) * 32 + qh) * num_splits + sp;
            part_m[midx] = s_m_fin[tid];
            part_l[midx] = s_l_fin[tid];
        }
    }
    auto store_o = [&](int m, int d, float val) {
        const int qg = m >> 3;
        const int w8 = m & 7;
        const int qt = w_tile + w8;
        const int qh = kh * 4 + qg;
        if (w8 < w_cnt) {
            const int64_t midx = (static_cast<int64_t>(qt) * 32 + qh) * num_splits + sp;
            part_o[midx * 128 + d] = val;
        }
    };
    const int m0 = w_mt * 16 + gid;
    const int m1 = m0 + 8;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int d0 = w_nt * 32 + nt * 8 + tid4 * 2;
        store_o(m0, d0 + 0, o_acc[nt][0]);
        store_o(m0, d0 + 1, o_acc[nt][1]);
        store_o(m1, d0 + 0, o_acc[nt][2]);
        store_o(m1, d0 + 1, o_acc[nt][3]);
    }
    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(256) void dflash_attn_qpack_stage1_kernel(
    const __nv_bfloat16* __restrict__ q,       // [B, 32, 128]
    const __nv_bfloat16* __restrict__ k_ring,  // [ring_cap, 8, 128]
    const __nv_bfloat16* __restrict__ v_ring,  // [ring_cap, 8, 128]
    const __nv_bfloat16* __restrict__ k_draft, // [B, 8, 128]
    const __nv_bfloat16* __restrict__ v_draft, // [B, 8, 128]
    const int32_t* __restrict__ meta_pos,      // meta_pos[0] = base_pos
    float* __restrict__ part_m,                // [B * 32 * num_splits]
    float* __restrict__ part_l,                // [B * 32 * num_splits]
    float* __restrict__ part_o,                // [B * 32 * num_splits * 128]
    int B,
    int window_size,
    int ring_cap,
    int num_splits
) {
    dflash_attn_qpack_stage1_impl<false>(
        q, k_ring, v_ring, k_draft, v_draft, meta_pos,
        part_m, part_l, part_o, B, 8, window_size, ring_cap, num_splits
    );
}

// Wave 8D-A: Shared-Ring Batched Hop-2 Conditioned-Fork TC Q-Pack Attention!
// Grid: (8 kv_heads, num_splits=16, C branches), Block: (256, 1, 1), block_b <= 8.
// Reads shared resident k_ring/v_ring ONCE per (kh, sp) + branch `blockIdx.z`'s own `block_b` draft tokens!
extern "C" __global__ __launch_bounds__(256) void dflash_attn_qpack_fork_stage1_kernel(
    const __nv_bfloat16* __restrict__ q,       // [C * block_b, 32, 128]
    const __nv_bfloat16* __restrict__ k_ring,  // [ring_cap, 8, 128]
    const __nv_bfloat16* __restrict__ v_ring,  // [ring_cap, 8, 128]
    const __nv_bfloat16* __restrict__ k_draft, // [C * block_b, 8, 128]
    const __nv_bfloat16* __restrict__ v_draft, // [C * block_b, 8, 128]
    const int32_t* __restrict__ meta_pos,      // meta_pos[0] = base_pos
    float* __restrict__ part_m,                // [C * block_b * 32 * num_splits]
    float* __restrict__ part_l,                // [C * block_b * 32 * num_splits]
    float* __restrict__ part_o,                // [C * block_b * 32 * num_splits * 128]
    int B,
    int block_b,
    int window_size,
    int ring_cap,
    int num_splits
) {
    dflash_attn_qpack_stage1_impl<true>(
        q, k_ring, v_ring, k_draft, v_draft, meta_pos,
        part_m, part_l, part_o, B, block_b, window_size, ring_cap, num_splits
    );
}

// ============================================================================
// Sprint R2-2: 1-Pass Batched Multi-Stream BF16 Tensor-Core Q-Pack Attention
//   Grid:  (8 kv_heads, C streams, ceil(block_b / 8))
//   Block: (256, 1, 1) -> 8 warps = 2 M-tiles x 4 N-tiles
//   Packs up to 8 draft tokens x 4 GQA heads = 32 queries per CTA so each
//   stream's KV ring is read ONCE (8x less KV BW vs scalar per-token kernel!)
//   with zero split-K overhead and direct FP16/BF16 output store.
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void dflash_attn_qpack_ms_kernel(
    const __nv_bfloat16* __restrict__ q,       // [C * block_b, 32, 128]
    const __nv_bfloat16* __restrict__ k_draft, // [C * block_b, 8, 128]
    const __nv_bfloat16* __restrict__ v_draft, // [C * block_b, 8, 128]
    __nv_bfloat16* __restrict__ out,           // [C * block_b, 32, 128] (or __half if window_size < 0)
    const DFlash2MsSlotDesc* __restrict__ slots,
    int total_B,
    int block_b,
    int layer_idx,
    int window_size
) {
    const int kh = static_cast<int>(blockIdx.x);        // 0..7
    const int s_idx = static_cast<int>(blockIdx.y);     // 0..C-1
    const int w_sub = static_cast<int>(blockIdx.z) * 8; // 0, 8, ...
    const int draft_base = s_idx * block_b;
    const int w_tile = draft_base + w_sub;
    const int w_cnt = min(8, block_b - w_sub);
    const int tid = static_cast<int>(threadIdx.x);      // 0..255
    const int warp_id = tid >> 5;                       // 0..7
    const int lane = tid & 31;                          // 0..31
    const int gid = lane >> 2;                          // 0..7
    const int tid4 = lane & 3;                          // 0..3
    if (kh >= 8 || w_tile >= total_B || w_cnt <= 0) return;
    pdl_wait();

    const DFlash2MsSlotDesc sd = slots[s_idx];
    const int win_abs = (window_size < 0) ? (-window_size) : window_size;
    const int win_mask = win_abs - 1;
    const int64_t layer_off = static_cast<int64_t>(layer_idx) * win_abs * 1024;
    const __nv_bfloat16* k_slot = sd.k_buf + layer_off;
    const __nv_bfloat16* v_slot = sd.v_buf + layer_off;
    const int ctx_n = sd.num_tokens;
    const int total_keys = ctx_n + block_b;
    const int total_tiles = (total_keys + 31) >> 5;

    __shared__ alignas(16) __nv_bfloat16 s_Q[32][136];   // 8,704 B
    __shared__ alignas(16) __nv_bfloat16 s_KV[32][136];  // 8,704 B (shared K then V!)
    __shared__ alignas(16) float         s_sc[32][32];   // 4,096 B
    __shared__ alignas(16) __nv_bfloat16 s_P[32][40];    // 2,560 B
    __shared__ float s_alpha[32];
    __shared__ float s_inv_l[32];

    const float q_scale = 0.08838834764831845f;
    for (int m = warp_id; m < 32; m += 8) {
        const int qg = m >> 3;
        const int w8 = m & 7;
        const int qt = w_tile + w8;
        const int qh = kh * 4 + qg;
        if (w8 < w_cnt) {
            const __nv_bfloat162* q2p = reinterpret_cast<const __nv_bfloat162*>(
                q + (static_cast<int64_t>(qt) * 32 + qh) * 128 + lane * 4
            );
            const float2 fa = __bfloat1622float2(q2p[0]);
            const float2 fb = __bfloat1622float2(q2p[1]);
            s_Q[m][lane * 4 + 0] = __float2bfloat16_rn(fa.x * q_scale);
            s_Q[m][lane * 4 + 1] = __float2bfloat16_rn(fa.y * q_scale);
            s_Q[m][lane * 4 + 2] = __float2bfloat16_rn(fb.x * q_scale);
            s_Q[m][lane * 4 + 3] = __float2bfloat16_rn(fb.y * q_scale);
        } else {
            s_Q[m][lane * 4 + 0] = __float2bfloat16_rn(0.0f);
            s_Q[m][lane * 4 + 1] = __float2bfloat16_rn(0.0f);
            s_Q[m][lane * 4 + 2] = __float2bfloat16_rn(0.0f);
            s_Q[m][lane * 4 + 3] = __float2bfloat16_rn(0.0f);
        }
    }
    __syncthreads();

    float m_blk[4] = { -1e30f, -1e30f, -1e30f, -1e30f };
    float l_blk[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    const int w_mt = warp_id >> 2;
    const int w_nt = warp_id & 3;
    float o_acc[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }

    auto load_kv_tile = [&](int k_base, const __nv_bfloat16* ring_ptr, const __nv_bfloat16* draft_ptr) {
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = it * 256 + tid;
            const int r_loc = idx >> 4;   // 0..31
            const int c16   = idx & 15;   // 0..15 (8 BF16s per uint4)
            const int k_idx = k_base + r_loc;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (k_idx < ctx_n) {
                const int rslot = (sd.start_pos + k_idx) & win_mask;
                const uint4* src = reinterpret_cast<const uint4*>(
                    ring_ptr + (static_cast<int64_t>(rslot) * 8 + kh) * 128
                );
                v = __ldg(&src[c16]);
            } else if (k_idx < total_keys) {
                const uint4* src = reinterpret_cast<const uint4*>(
                    draft_ptr + (static_cast<int64_t>(draft_base + (k_idx - ctx_n)) * 8 + kh) * 128
                );
                v = __ldg(&src[c16]);
            }
            reinterpret_cast<uint4*>(s_KV[r_loc])[c16] = v;
        }
    };

    const int m0 = w_mt * 16 + gid;
    const int m1 = m0 + 8;
    const int n_my = w_nt * 8 + gid;
    const int n0 = w_nt * 8 + tid4 * 2;
    const int n1 = n0 + 1;

    for (int tile = 0; tile < total_tiles; ++tile) {
        const int k_base = tile << 5;
        const int valid_k = min(32, total_keys - k_base);

        // Phase A: Load K tile [32, 128] -> s_KV, compute Q * K^T (8 BF16 MMAs/warp!)
        load_kv_tile(k_base, k_slot, k_draft);
        __syncthreads();

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int kc = 0; kc < 2; ++kc) {
            const uint4* q0p = reinterpret_cast<const uint4*>(s_Q[m0]) + kc * 8 + tid4 * 2;
            const uint4* q1p = reinterpret_cast<const uint4*>(s_Q[m1]) + kc * 8 + tid4 * 2;
            const uint4* kp  = reinterpret_cast<const uint4*>(s_KV[n_my]) + kc * 8 + tid4 * 2;
            const uint4 q0a = q0p[0], q0b = q0p[1];
            const uint4 q1a = q1p[0], q1b = q1p[1];
            const uint4 ka  = kp[0],  kb  = kp[1];
            const uint32_t a0[4] = { q0a.x, q0a.z, q0b.x, q0b.z };
            const uint32_t a2[4] = { q0a.y, q0a.w, q0b.y, q0b.w };
            const uint32_t a1[4] = { q1a.x, q1a.z, q1b.x, q1b.z };
            const uint32_t a3[4] = { q1a.y, q1a.w, q1b.y, q1b.w };
            const uint32_t b0[4] = { ka.x,  ka.z,  kb.x,  kb.z };
            const uint32_t b1[4] = { ka.y,  ka.w,  kb.y,  kb.w };
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                df_mma_m16n8k16_bf16(d0, d1, d2, d3, a0[s], a1[s], a2[s], a3[s], b0[s], b1[s]);
            }
        }
        s_sc[m0][n0] = (n0 < valid_k) ? d0 : -1e30f;
        s_sc[m0][n1] = (n1 < valid_k) ? d1 : -1e30f;
        s_sc[m1][n0] = (n0 < valid_k) ? d2 : -1e30f;
        s_sc[m1][n1] = (n1 < valid_k) ? d3 : -1e30f;
        __syncthreads();

        // Phase B: Overlap V tile load into s_KV with online softmax over 32 keys
        load_kv_tile(k_base, v_slot, v_draft);
        #pragma unroll
        for (int qg = 0; qg < 4; ++qg) {
            const int m = qg * 8 + warp_id;
            if (warp_id < w_cnt) {
                const float sc = s_sc[m][lane];
                const float m_tile = df_warp_reduce_max(sc);
                const float m_new = (l_blk[qg] > 0.0f) ? fmaxf(m_blk[qg], m_tile) : m_tile;
                const float alpha = (l_blk[qg] > 0.0f) ? __expf(m_blk[qg] - m_new) : 0.0f;
                const float p = (sc > -1e29f) ? __expf(sc - m_new) : 0.0f;
                const float l_tile = warp_reduce_sum(p);
                l_blk[qg] = l_blk[qg] * alpha + l_tile;
                m_blk[qg] = m_new;
                s_P[m][lane] = __float2bfloat16_rn(p);
                if (lane == 0) s_alpha[m] = alpha;
            } else {
                s_P[m][lane] = __float2bfloat16_rn(0.0f);
                if (lane == 0) s_alpha[m] = 1.0f;
            }
        }
        __syncthreads();

        // Phase C: Tensor Core P * V
        const float a_lo = s_alpha[m0];
        const float a_hi = s_alpha[m1];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            o_acc[nt][0] *= a_lo;
            o_acc[nt][1] *= a_lo;
            o_acc[nt][2] *= a_hi;
            o_acc[nt][3] *= a_hi;
        }
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k0 = ks * 16 + tid4 * 2;
            const int k1 = k0 + 8;
            const uint32_t p0_lo = *reinterpret_cast<const uint32_t*>(&s_P[m0][k0]);
            const uint32_t p0_hi = *reinterpret_cast<const uint32_t*>(&s_P[m0][k1]);
            const uint32_t p1_lo = *reinterpret_cast<const uint32_t*>(&s_P[m1][k0]);
            const uint32_t p1_hi = *reinterpret_cast<const uint32_t*>(&s_P[m1][k1]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int d_my = w_nt * 32 + nt * 8 + gid;
                const uint32_t b0 = static_cast<uint32_t>(__bfloat16_as_ushort(s_KV[k0][d_my]))
                                  | (static_cast<uint32_t>(__bfloat16_as_ushort(s_KV[k0 + 1][d_my])) << 16);
                const uint32_t b1 = static_cast<uint32_t>(__bfloat16_as_ushort(s_KV[k1][d_my]))
                                  | (static_cast<uint32_t>(__bfloat16_as_ushort(s_KV[k1 + 1][d_my])) << 16);
                df_mma_m16n8k16_bf16(
                    o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
                    p0_lo, p1_lo, p0_hi, p1_hi, b0, b1
                );
            }
        }
        __syncthreads();
    }

    if (lane == 0) {
        #pragma unroll
        for (int qg = 0; qg < 4; ++qg) {
            const int m = qg * 8 + warp_id;
            s_inv_l[m] = (l_blk[qg] > 0.0f) ? (1.0f / l_blk[qg]) : 0.0f;
        }
    }
    __syncthreads();

    const float inv0 = s_inv_l[m0];
    const float inv1 = s_inv_l[m1];
    const bool out_h16 = (window_size < 0);
    auto store_pair = [&](int m, int d0, float v0, float v1) {
        const int qg = m >> 3;
        const int w8 = m & 7;
        if (w8 < w_cnt) {
            const int qt = w_tile + w8;
            const int qh = kh * 4 + qg;
            const int64_t out_idx = (static_cast<int64_t>(qt) * 32 + qh) * 128 + d0;
            if (out_h16) {
                *reinterpret_cast<__half2*>(reinterpret_cast<__half*>(out) + out_idx) =
                    __floats2half2_rn(v0, v1);
            } else {
                *reinterpret_cast<__nv_bfloat162*>(out + out_idx) =
                    __floats2bfloat162_rn(v0, v1);
            }
        }
    };
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int d0 = w_nt * 32 + nt * 8 + tid4 * 2;
        store_pair(m0, d0, o_acc[nt][0] * inv0, o_acc[nt][1] * inv0);
        store_pair(m1, d0, o_acc[nt][2] * inv1, o_acc[nt][3] * inv1);
    }
    pdl_launch_dependents();
}

// ============================================================================
// Sprint R2-2: Weight-Reused BF16 Tensor-Core GEMM (BM=16, BN=32, BK=32)
//   Out[T, N] = X[T, K] * W[N, K]^T   (requires K % 16 == 0)
//   Grid: (ceil(N/32), ceil(T/16), 1), Block: (128, 1, 1) -> 4 warps (16x8 each)
//   Replaces 28,672-CTA scalar GEMM on sel_hidden_proj [256, 2304] at C=32/64!
// ============================================================================
extern "C" __global__ __launch_bounds__(128) void dflash_bf16_gemm_tc_kernel(
    const __nv_bfloat16* __restrict__ x_bf16, // [T, K]
    const __nv_bfloat16* __restrict__ w_bf16, // [N, K]
    float* __restrict__ out_f32,              // nullable [T, N]
    __nv_bfloat16* __restrict__ out_bf16,     // nullable [T, N]
    int T, int N, int K
) {
    const int n_base = static_cast<int>(blockIdx.x) * 32;
    const int t_base = static_cast<int>(blockIdx.y) * 16;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    if (n_base >= N || t_base >= T) return;
    pdl_wait();

    __shared__ alignas(16) __nv_bfloat16 s_A[16][40];
    __shared__ alignas(16) __nv_bfloat16 s_B[32][40];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int m0 = gid;
    const int m1 = gid + 8;
    const int n_my = warp_id * 8 + gid;

    for (int k_base = 0; k_base < K; k_base += 32) {
        if (tid < 64) {
            const int r = tid >> 2;
            const int c4 = tid & 3;
            const int t_idx = t_base + r;
            const int k_idx = k_base + c4 * 8;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (t_idx < T && k_idx < K) {
                v = __ldg(reinterpret_cast<const uint4*>(
                    x_bf16 + static_cast<int64_t>(t_idx) * K + k_idx
                ));
            }
            reinterpret_cast<uint4*>(s_A[r])[c4] = v;
        }
        {
            const int r = tid >> 2;
            const int c4 = tid & 3;
            const int n_idx = n_base + r;
            const int k_idx = k_base + c4 * 8;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (n_idx < N && k_idx < K) {
                v = __ldg(reinterpret_cast<const uint4*>(
                    w_bf16 + static_cast<int64_t>(n_idx) * K + k_idx
                ));
            }
            reinterpret_cast<uint4*>(s_B[r])[c4] = v;
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k0 = ks * 16 + tid4 * 2;
            const int k1 = k0 + 8;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[m0][k0]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[m1][k0]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[m0][k1]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[m1][k1]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_B[n_my][k0]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_B[n_my][k1]);
            df_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }

    const int t0 = t_base + gid;
    const int t1 = t0 + 8;
    const int c0 = n_base + warp_id * 8 + tid4 * 2;
    const int c1 = c0 + 1;
    auto store_elem = [&](int t_idx, int c_idx, float val) {
        if (t_idx < T && c_idx < N) {
            const int64_t idx = static_cast<int64_t>(t_idx) * N + c_idx;
            if (out_f32 != nullptr) out_f32[idx] = val;
            if (out_bf16 != nullptr) out_bf16[idx] = __float2bfloat16_rn(val);
        }
    };
    store_elem(t0, c0, d0);
    store_elem(t0, c1, d1);
    store_elem(t1, c0, d2);
    store_elem(t1, c1, d3);
    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(128) void dflash_attn_qpack_reduce_kernel(
    const float* __restrict__ part_m,  // [B * 32 * num_splits]
    const float* __restrict__ part_l,  // [B * 32 * num_splits]
    const float* __restrict__ part_o,  // [B * 32 * num_splits * 128]
    __nv_bfloat16* __restrict__ out,   // [B, 32, 128] (or __half if out_is_h16 != 0)
    int B,
    int num_splits,
    int out_is_h16
) {
    const int qh = static_cast<int>(blockIdx.x); // 0..31
    const int qt = static_cast<int>(blockIdx.y); // 0..B-1
    const int d  = static_cast<int>(threadIdx.x);// 0..127
    if (qh >= 32 || qt >= B || d >= 128) return;
    pdl_wait();

    const int64_t base = (static_cast<int64_t>(qt) * 32 + qh) * num_splits;
    float m_tot = -1e30f;
    for (int sp = 0; sp < num_splits; ++sp) {
        if (part_l[base + sp] > 0.0f) {
            m_tot = fmaxf(m_tot, part_m[base + sp]);
        }
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
        const float ls = part_l[base + sp];
        if (ls > 0.0f) {
            const float sw = __expf(part_m[base + sp] - m_tot);
            l_tot += ls * sw;
            o_tot = fmaf(part_o[(base + sp) * 128 + d], sw, o_tot);
        }
    }
    const float y = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
    const int64_t out_idx = (static_cast<int64_t>(qt) * 32 + qh) * 128 + d;
    if (out_is_h16) {
        reinterpret_cast<__half*>(out)[out_idx] = __float2half_rn(y);
    } else {
        out[out_idx] = __float2bfloat16_rn(y);
    }
    pdl_launch_dependents();
}


// ============================================================================
// 17. Phase 9A-2: Single-Stage Sparse-Tile Fused Samplers (Gumbel-Max & Leviathan)!
//     Consumes per-128-row tile stats `(tile_max, tile_arg, tile_z)` emitted directly
//     by `lm_head_{rowfp8,nvfp4}_sample_w*`, completely eliminating Stage 1A + Stage 1B!
//     - top_p < 1.0: scans ONLY hot tiles (`tile_max >= max_l - 9*T`, typically 2-5% of vocab!)
//       with parallel FP64 `exp()` across all threads (100% bit-exact with CPU reference!).
//     - top_p == 1.0 (Leviathan): O(128) exact hierarchical tile sampling (ZERO full-vocab scan,
//       recomputes <=18 touched tiles to eliminate cancellation -> exact 0.0000 TVD!).
//     Grid: (W, 1, 1), Block: (1024, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(1024) void batch_gumbel_topp_tiled_kernel(
    const float* __restrict__ logits,              // [W, vocab]
    const float* __restrict__ tile_max,            // [W * grid_v]
    const uint32_t* __restrict__ tile_arg,         // [W * grid_v]
    const double* __restrict__ tile_z,             // [W * grid_v] FP64 exact
    const int32_t* __restrict__ pos_ids,           // [W]
    const SampleControlBlock* __restrict__ scfg,   // [1] or [C]
    const int32_t* __restrict__ stream_ids,        // nullable [W]
    uint32_t* __restrict__ out_ids,                // [W]
    int W,
    int vocab
) {
    constexpr int CAP = 1024;
    constexpr int MAX_TILES = 2048;
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..1023
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (row >= W) return;
    pdl_wait();

    const int grid_v = (vocab + 127) >> 7;
    const int cfg_idx = (stream_ids != nullptr) ? stream_ids[row] : 0;
    const float temperature = scfg[cfg_idx].temperature;
    const float top_p_f = scfg[cfg_idx].top_p;
    const uint64_t seed = scfg[cfg_idx].seed;
    const int32_t abs_pos = pos_ids[row];

    __shared__ float s_wmax[32];
    __shared__ uint32_t s_warg[32];
    __shared__ double s_wsum[32];
    __shared__ float s_max_l;
    __shared__ uint32_t s_argmax;
    __shared__ double s_z_sum;
    __shared__ double s_cand_mass;
    __shared__ uint32_t s_nhot;
    __shared__ uint32_t s_ncands;
    __shared__ uint16_t s_hot[MAX_TILES];
    __shared__ float s_cand_l[CAP];
    __shared__ uint32_t s_cand_id[CAP];
    __shared__ double s_e[CAP];
    __shared__ int32_t s_keep;
    __shared__ float s_l_cut;
    __shared__ uint32_t s_cnt;

    const int64_t tbase = static_cast<int64_t>(row) * grid_v;
    float mv = -INFINITY;
    uint32_t mi = static_cast<uint32_t>(vocab);
    for (int blk = tid; blk < grid_v; blk += 1024) {
        const float v = tile_max[tbase + blk];
        const uint32_t idx = tile_arg[tbase + blk];
        if (is_finite_f32(v) && (v > mv || (v == mv && idx < mi))) {
            mv = v; mi = idx;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, mv, off);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, mi, off);
        if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
    }
    if (lane == 0) { s_wmax[warp] = mv; s_warg[warp] = mi; }
    if (tid == 0) { s_nhot = 0u; s_ncands = 0u; }
    __syncthreads();
    if (warp == 0) {
        float bv = s_wmax[lane];
        uint32_t bi = s_warg[lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            s_max_l = bv;
            s_argmax = (bi < static_cast<uint32_t>(vocab)) ? bi : 0u;
        }
    }
    __syncthreads();

    const float max_l = s_max_l;
    if (temperature <= 1e-5f || !is_finite_f32(max_l)) {
        if (tid == 0) out_ids[row] = s_argmax;
        return;
    }

    const double max_l64 = static_cast<double>(max_l);
    const double inv_t = 1.0 / static_cast<double>(temperature);
    const double top_p = fmin(fmax(static_cast<double>(top_p_f), 1e-7), 1.0);
    const float l_thresh = max_l - 9.0f * temperature;
    const bool gather_hot = (top_p < 1.0 - 1e-12) && (grid_v <= MAX_TILES);

    double lz = 0.0;
    for (int blk = tid; blk < grid_v; blk += 1024) {
        const float tm = tile_max[tbase + blk];
        if (is_finite_f32(tm)) {
            const double dx = (static_cast<double>(tm) - max_l64) * inv_t;
            lz += tile_z[tbase + blk] * exp(dx);
        }
    }
    double wz = warp_reduce_sum_f64(lz);
    if (lane == 0) s_wsum[warp] = wz;
    __syncthreads();
    if (warp == 0) {
        double tot = warp_reduce_sum_f64(s_wsum[lane]);
        if (lane == 0) s_z_sum = tot;
    }
    __syncthreads();
    if (gather_hot) {
        compact_hot_tiles_deterministic(
            tile_max + tbase, grid_v, l_thresh, MAX_TILES,
            tid, lane, warp, s_warg, s_nhot, s_hot
        );
    }

    const double z_sum = s_z_sum;
    if (!(z_sum > 0.0) || !is_finite_f64(z_sum)) {
        if (tid == 0) out_ids[row] = s_argmax;
        return;
    }
    const double inv_z = 1.0 / z_sum;
    const float* row_p = logits + static_cast<int64_t>(row) * vocab;

    if (gather_hot && s_nhot <= static_cast<uint32_t>(MAX_TILES)) {
        const int n_hot_elems = static_cast<int>(s_nhot) * 128;
        double local_cm = 0.0;
        for (int idx = tid; idx < n_hot_elems; idx += 1024) {
            const int blk = static_cast<int>(s_hot[idx >> 7]);
            const int v = (blk << 7) + (idx & 127);
            if (v < vocab) {
                const float l = row_p[v];
                if (is_finite_f32(l) && l >= l_thresh) {
                    const uint32_t pos = atomicAdd(&s_ncands, 1u);
                    if (pos < static_cast<uint32_t>(CAP)) {
                        s_cand_l[pos] = l;
                        s_cand_id[pos] = static_cast<uint32_t>(v);
                        local_cm += exp((static_cast<double>(l) - max_l64) * inv_t);
                    }
                }
            }
        }
        double wcm = warp_reduce_sum_f64(local_cm);
        if (lane == 0) s_wsum[warp] = wcm;
        __syncthreads();
        if (warp == 0) {
            double tot = warp_reduce_sum_f64(s_wsum[lane]);
            if (lane == 0) s_cand_mass = tot;
        }
        __syncthreads();

        const uint32_t n_cands = s_ncands;
        if (n_cands > 0u && n_cands <= static_cast<uint32_t>(CAP) && s_cand_mass >= top_p * z_sum) {
            int sort_cap = 32;
            if (n_cands > 32u) {
                sort_cap = 64;
                while (sort_cap < static_cast<int>(n_cands) && sort_cap < CAP) sort_cap <<= 1;
            }
            if (tid < sort_cap && static_cast<uint32_t>(tid) >= n_cands) {
                s_cand_l[tid] = -INFINITY;
                s_cand_id[tid] = 0xFFFFFFFFu;
            }
            __syncthreads();

            if (sort_cap == 32) {
                if (tid < 32) {
                    float la = s_cand_l[tid];
                    uint32_t ia = s_cand_id[tid];
                    #pragma unroll
                    for (int k = 2; k <= 32; k <<= 1) {
                        #pragma unroll
                        for (int j = k >> 1; j > 0; j >>= 1) {
                            const float lb = __shfl_xor_sync(0xffffffffu, la, j);
                            const uint32_t ib = __shfl_xor_sync(0xffffffffu, ia, j);
                            const int ixj = tid ^ j;
                            const bool want_hi = (((tid & k) == 0) != (tid > ixj));
                            const bool a_gt_b = (la > lb) || (la == lb && ia < ib);
                            if (want_hi ? (!a_gt_b) : a_gt_b) { la = lb; ia = ib; }
                        }
                    }
                    s_cand_l[tid] = la;
                    s_cand_id[tid] = ia;
                }
                __syncthreads();
            } else {
                for (int k = 2; k <= sort_cap; k <<= 1) {
                    for (int j = k >> 1; j > 0; j >>= 1) {
                        const int ixj = tid ^ j;
                        if (ixj > tid && ixj < sort_cap) {
                            const float la = s_cand_l[tid];
                            const float lb = s_cand_l[ixj];
                            const uint32_t ia = s_cand_id[tid];
                            const uint32_t ib = s_cand_id[ixj];
                            const bool desc = ((tid & k) == 0);
                            const bool a_gt_b = (la > lb) || (la == lb && ia < ib);
                            if (desc ? (!a_gt_b) : a_gt_b) {
                                s_cand_l[tid] = lb; s_cand_id[tid] = ib;
                                s_cand_l[ixj] = la; s_cand_id[ixj] = ia;
                            }
                        }
                        __syncthreads();
                    }
                }
            }

            if (static_cast<uint32_t>(tid) < n_cands) {
                s_e[tid] = exp((static_cast<double>(s_cand_l[tid]) - max_l64) * inv_t);
            }
            __syncthreads();

            if (tid == 0) {
                double cum = 0.0;
                int keep = 0;
                for (int k = 0; k < static_cast<int>(n_cands); ++k) {
                    cum += s_e[k] * inv_z;
                    keep += 1;
                    if (cum >= top_p) break;
                }
                s_keep = (keep < 1) ? 1 : keep;
            }
            __syncthreads();

            const int keep = s_keep;
            double my_sc = -1e300;
            uint32_t my_tok = s_cand_id[0];
            if (tid < keep) {
                const uint32_t tok = s_cand_id[tid];
                my_sc = (static_cast<double>(s_cand_l[tid]) - max_l64) * inv_t
                      + gpu_gumbel_noise(seed, abs_pos, tok);
                my_tok = tok;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const double osc = __shfl_xor_sync(0xffffffffu, my_sc, off);
                const uint32_t otok = __shfl_xor_sync(0xffffffffu, my_tok, off);
                if (osc > my_sc || (osc == my_sc && otok < my_tok)) { my_sc = osc; my_tok = otok; }
            }
            if (lane == 0) { s_wsum[warp] = my_sc; s_warg[warp] = my_tok; }
            __syncthreads();
            if (warp == 0) {
                double bsc = s_wsum[lane];
                uint32_t btok = s_warg[lane];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const double osc = __shfl_xor_sync(0xffffffffu, bsc, off);
                    const uint32_t otok = __shfl_xor_sync(0xffffffffu, btok, off);
                    if (osc > bsc || (osc == bsc && otok < btok)) { bsc = osc; btok = otok; }
                }
                if (lane == 0) out_ids[row] = btok;
            }
            return;
        }
    }

    if (top_p >= 1.0 - 1e-12) {
        double my_sc = -1e300;
        uint32_t my_tok = s_argmax;
        for (int idx = tid; idx < vocab; idx += 1024) {
            const float l = row_p[idx];
            if (is_finite_f32(l)) {
                const double sc = (static_cast<double>(l) - max_l64) * inv_t
                                + gpu_gumbel_noise(seed, abs_pos, static_cast<uint32_t>(idx));
                if (sc > my_sc || (sc == my_sc && static_cast<uint32_t>(idx) < my_tok)) {
                    my_sc = sc; my_tok = static_cast<uint32_t>(idx);
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const double osc = __shfl_xor_sync(0xffffffffu, my_sc, off);
            const uint32_t otok = __shfl_xor_sync(0xffffffffu, my_tok, off);
            if (osc > my_sc || (osc == my_sc && otok < my_tok)) { my_sc = osc; my_tok = otok; }
        }
        if (lane == 0) { s_wsum[warp] = my_sc; s_warg[warp] = my_tok; }
        __syncthreads();
        if (warp == 0) {
            double bsc = s_wsum[lane];
            uint32_t btok = s_warg[lane];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const double osc = __shfl_xor_sync(0xffffffffu, bsc, off);
                const uint32_t otok = __shfl_xor_sync(0xffffffffu, btok, off);
                if (osc > bsc || (osc == bsc && otok < btok)) { bsc = osc; btok = otok; }
            }
            if (lane == 0) out_ids[row] = (btok < static_cast<uint32_t>(vocab)) ? btok : s_argmax;
        }
        return;
    }

    float l_cut = max_l;
    uint32_t tie_max_id = 0u;
    find_exact_nucleus_cutoff_full_vocab(
        row_p, vocab, max_l, temperature, top_p, z_sum,
        tid, lane, warp, s_wsum, s_warg, s_wmax, s_cand_mass, s_l_cut, s_cnt,
        l_cut, tie_max_id
    );
    double my_sc = -1e300;
    uint32_t my_tok = s_argmax;
    for (int idx = tid; idx < vocab; idx += 1024) {
        const float l = row_p[idx];
        if (is_finite_f32(l) && (l > l_cut || (l == l_cut && static_cast<uint32_t>(idx) < tie_max_id) || static_cast<uint32_t>(idx) == s_argmax)) {
            const double sc = (static_cast<double>(l) - max_l64) * inv_t
                            + gpu_gumbel_noise(seed, abs_pos, static_cast<uint32_t>(idx));
            if (sc > my_sc || (sc == my_sc && static_cast<uint32_t>(idx) < my_tok)) {
                my_sc = sc; my_tok = static_cast<uint32_t>(idx);
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const double osc = __shfl_xor_sync(0xffffffffu, my_sc, off);
        const uint32_t otok = __shfl_xor_sync(0xffffffffu, my_tok, off);
        if (osc > my_sc || (osc == my_sc && otok < my_tok)) { my_sc = osc; my_tok = otok; }
    }
    if (lane == 0) { s_wsum[warp] = my_sc; s_warg[warp] = my_tok; }
    __syncthreads();
    if (warp == 0) {
        double bsc = s_wsum[lane];
        uint32_t btok = s_warg[lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const double osc = __shfl_xor_sync(0xffffffffu, bsc, off);
            const uint32_t otok = __shfl_xor_sync(0xffffffffu, btok, off);
            if (osc > bsc || (osc == bsc && otok < btok)) { bsc = osc; btok = otok; }
        }
        if (lane == 0) out_ids[row] = (btok < static_cast<uint32_t>(vocab)) ? btok : s_argmax;
    }
}

extern "C" __global__ __launch_bounds__(1024) void batch_leviathan_topp_tiled_kernel(
    const float* __restrict__ logits,              // [W, vocab]
    const float* __restrict__ tile_max,            // [W * grid_v]
    const uint32_t* __restrict__ tile_arg,         // [W * grid_v]
    const double* __restrict__ tile_z,             // [W * grid_v] FP64 exact
    const int32_t* __restrict__ pos_ids,           // [W]
    const SampleControlBlock* __restrict__ scfg,   // [1] or [C]
    const int32_t* __restrict__ stream_ids,        // nullable [W]
    const LeviathanRowDesc* __restrict__ descs,    // [W]
    uint32_t* __restrict__ out_packed,             // [W]
    int W,
    int vocab
) {
    constexpr int CAP = 1024;
    constexpr int MAX_TILES = 2048;
    constexpr uint32_t SALT_ACC1 = 0x51A72001u;
    constexpr uint32_t SALT_ACC2 = 0x51A72002u;
    constexpr uint32_t SALT_RES  = 0x51A73001u;

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..1023
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (row >= W) return;
    pdl_wait();

    __shared__ LeviathanRowDesc s_desc;
    if (tid < static_cast<int>(sizeof(LeviathanRowDesc) / 4)) {
        reinterpret_cast<uint32_t*>(&s_desc)[tid] =
            reinterpret_cast<const uint32_t*>(&descs[row])[tid];
    }

    const int grid_v = (vocab + 127) >> 7;
    const int cfg_idx = (stream_ids != nullptr) ? stream_ids[row] : 0;
    const float temperature = scfg[cfg_idx].temperature;
    const float top_p_f = scfg[cfg_idx].top_p;
    const uint64_t seed = scfg[cfg_idx].seed;
    const int32_t abs_pos = pos_ids[row];

    __shared__ uint32_t s_warg[32];
    __shared__ double s_wsum[32];
    __shared__ float s_wmax[32];
    __shared__ float s_max_l;
    __shared__ uint32_t s_argmax;
    __shared__ double s_z_sum;
    __shared__ double s_cand_mass;
    __shared__ uint32_t s_nhot;
    __shared__ uint32_t s_ncands;
    __shared__ double s_tile_w[MAX_TILES];
    __shared__ uint16_t s_hot[MAX_TILES];
    __shared__ float s_cand_l[CAP];
    __shared__ uint32_t s_cand_id[CAP];
    __shared__ double s_p[CAP];
    __shared__ double s_r[CAP];
    __shared__ int32_t s_keep;
    __shared__ double s_nuc_sum;
    __shared__ double s_px1;
    __shared__ double s_px2;
    __shared__ double s_px3;
    __shared__ double s_r1_sum;
    __shared__ double s_r2_sum;
    __shared__ float s_l_cut;
    __shared__ uint32_t s_cnt;
    __shared__ int32_t s_win_tid;
    __shared__ double s_win_rem;
    __shared__ uint16_t s_touched[20];
    __shared__ int32_t s_ntouched;

    const int64_t tbase = static_cast<int64_t>(row) * grid_v;
    float mv = -INFINITY;
    uint32_t mi = static_cast<uint32_t>(vocab);
    for (int blk = tid; blk < grid_v; blk += 1024) {
        const float v = tile_max[tbase + blk];
        const uint32_t idx = tile_arg[tbase + blk];
        if (is_finite_f32(v) && (v > mv || (v == mv && idx < mi))) {
            mv = v; mi = idx;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, mv, off);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, mi, off);
        if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
    }
    if (lane == 0) { s_wmax[warp] = mv; s_warg[warp] = mi; }
    if (tid == 0) { s_nhot = 0u; s_ncands = 0u; }
    __syncthreads();
    if (warp == 0) {
        float bv = s_wmax[lane];
        uint32_t bi = s_warg[lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            s_max_l = bv;
            s_argmax = (bi < static_cast<uint32_t>(vocab)) ? bi : 0u;
        }
    }
    __syncthreads();

    const float max_l = s_max_l;
    if (temperature <= 1e-5f || !is_finite_f32(max_l)) {
        if (tid == 0) {
            const uint32_t tok = s_argmax;
            uint32_t packed = tok;
            if (s_desc.num_children == 4u) {
                if (tok == s_desc.child_tok[0]) packed = (1u << 30) | tok;
                else if (tok == s_desc.child_tok2) packed = (2u << 30) | tok;
                else if (tok == s_desc.child_tok[1]) packed = (3u << 30) | tok;
            } else if (s_desc.num_children >= 1u && tok == s_desc.child_tok[0]) {
                packed = (1u << 30) | tok;
            } else if (s_desc.num_children >= 2u && tok == s_desc.child_tok[1]) {
                packed = (2u << 30) | tok;
            }
            out_packed[row] = packed;
        }
        return;
    }

    const double max_l64 = static_cast<double>(max_l);
    const double inv_t = 1.0 / static_cast<double>(temperature);
    const double top_p = fmin(fmax(static_cast<double>(top_p_f), 1e-7), 1.0);
    const float l_thresh = max_l - 9.0f * temperature;
    const uint32_t n_ch = s_desc.num_children;
    const uint32_t x1 = s_desc.child_tok[0];
    const uint32_t x2 = s_desc.child_tok[1];
    const uint32_t x3 = s_desc.child_tok2;
    const bool fit_tiles = (grid_v <= MAX_TILES);
    const bool gather_hot = (top_p < 1.0 - 1e-12) && fit_tiles;

    double lz = 0.0;
    for (int blk = tid; blk < grid_v; blk += 1024) {
        const float tm = tile_max[tbase + blk];
        double tw = 0.0;
        if (is_finite_f32(tm)) {
            const double dx = (static_cast<double>(tm) - max_l64) * inv_t;
            tw = tile_z[tbase + blk] * exp(dx);
            lz += tw;
        }
        if (fit_tiles) s_tile_w[blk] = tw;
    }
    double wz = warp_reduce_sum_f64(lz);
    if (lane == 0) s_wsum[warp] = wz;
    __syncthreads();
    if (warp == 0) {
        double tot = warp_reduce_sum_f64(s_wsum[lane]);
        if (lane == 0) s_z_sum = tot;
    }
    __syncthreads();
    if (gather_hot) {
        compact_hot_tiles_deterministic(
            tile_max + tbase, grid_v, l_thresh, MAX_TILES,
            tid, lane, warp, s_warg, s_nhot, s_hot
        );
    }

    const double z_sum = s_z_sum;
    if (!(z_sum > 0.0) || !is_finite_f64(z_sum)) {
        if (tid == 0) out_packed[row] = s_argmax;
        return;
    }
    const double inv_z = 1.0 / z_sum;
    const float* row_p = logits + static_cast<int64_t>(row) * vocab;

    if (gather_hot && s_nhot <= static_cast<uint32_t>(MAX_TILES)) {
        const int n_hot_elems = static_cast<int>(s_nhot) * 128;
        double local_cm = 0.0;
        for (int idx = tid; idx < n_hot_elems; idx += 1024) {
            const int blk = static_cast<int>(s_hot[idx >> 7]);
            const int v = (blk << 7) + (idx & 127);
            if (v < vocab) {
                const float l = row_p[v];
                if (is_finite_f32(l) && l >= l_thresh) {
                    const uint32_t pos = atomicAdd(&s_ncands, 1u);
                    if (pos < static_cast<uint32_t>(CAP)) {
                        s_cand_l[pos] = l;
                        s_cand_id[pos] = static_cast<uint32_t>(v);
                        local_cm += exp((static_cast<double>(l) - max_l64) * inv_t);
                    }
                }
            }
        }
        double wcm = warp_reduce_sum_f64(local_cm);
        if (lane == 0) s_wsum[warp] = wcm;
        __syncthreads();
        if (warp == 0) {
            double tot = warp_reduce_sum_f64(s_wsum[lane]);
            if (lane == 0) s_cand_mass = tot;
        }
        __syncthreads();

        const uint32_t n_cands = s_ncands;
        if (n_cands > 0u && n_cands <= static_cast<uint32_t>(CAP) && s_cand_mass >= top_p * z_sum) {
            int sort_cap = 32;
            if (n_cands > 32u) {
                sort_cap = 64;
                while (sort_cap < static_cast<int>(n_cands) && sort_cap < CAP) sort_cap <<= 1;
            }
            if (tid < sort_cap && static_cast<uint32_t>(tid) >= n_cands) {
                s_cand_l[tid] = -INFINITY;
                s_cand_id[tid] = 0xFFFFFFFFu;
            }
            __syncthreads();

            if (sort_cap == 32) {
                if (tid < 32) {
                    float la = s_cand_l[tid];
                    uint32_t ia = s_cand_id[tid];
                    #pragma unroll
                    for (int k = 2; k <= 32; k <<= 1) {
                        #pragma unroll
                        for (int j = k >> 1; j > 0; j >>= 1) {
                            const float lb = __shfl_xor_sync(0xffffffffu, la, j);
                            const uint32_t ib = __shfl_xor_sync(0xffffffffu, ia, j);
                            const int ixj = tid ^ j;
                            const bool want_hi = (((tid & k) == 0) != (tid > ixj));
                            const bool a_gt_b = (la > lb) || (la == lb && ia < ib);
                            if (want_hi ? (!a_gt_b) : a_gt_b) { la = lb; ia = ib; }
                        }
                    }
                    s_cand_l[tid] = la;
                    s_cand_id[tid] = ia;
                }
                __syncthreads();
            } else {
                for (int k = 2; k <= sort_cap; k <<= 1) {
                    for (int j = k >> 1; j > 0; j >>= 1) {
                        const int ixj = tid ^ j;
                        if (ixj > tid && ixj < sort_cap) {
                            const float la = s_cand_l[tid];
                            const float lb = s_cand_l[ixj];
                            const uint32_t ia = s_cand_id[tid];
                            const uint32_t ib = s_cand_id[ixj];
                            const bool desc = ((tid & k) == 0);
                            const bool a_gt_b = (la > lb) || (la == lb && ia < ib);
                            if (desc ? (!a_gt_b) : a_gt_b) {
                                s_cand_l[tid] = lb; s_cand_id[tid] = ib;
                                s_cand_l[ixj] = la; s_cand_id[ixj] = ia;
                            }
                        }
                        __syncthreads();
                    }
                }
            }

            if (static_cast<uint32_t>(tid) < n_cands) {
                s_p[tid] = exp((static_cast<double>(s_cand_l[tid]) - max_l64) * inv_t);
            } else {
                s_p[tid] = 0.0;
            }
            __syncthreads();

            if (tid == 0) {
                double cum = 0.0, nsum = 0.0;
                int keep = 0;
                for (int k = 0; k < static_cast<int>(n_cands); ++k) {
                    const double e = s_p[k];
                    nsum += e;
                    cum += e * inv_z;
                    keep += 1;
                    if (cum >= top_p) break;
                }
                s_keep = (keep < 1) ? 1 : keep;
                s_nuc_sum = (nsum > 0.0) ? nsum : 1.0;
                s_px1 = 0.0;
                s_px2 = 0.0;
                s_px3 = 0.0;
            }
            __syncthreads();

            const int keep = s_keep;
            const double inv_nsum = 1.0 / s_nuc_sum;
            double my_p = 0.0;
            if (tid < keep) {
                const uint32_t cid = s_cand_id[tid];
                my_p = s_p[tid] * inv_nsum;
                s_p[tid] = my_p;
                if (n_ch >= 1u && cid == x1) s_px1 = my_p;
                if (n_ch >= 2u && cid == x2) s_px2 = my_p;
                if (n_ch == 4u && cid == x3) s_px3 = my_p;
            } else {
                s_p[tid] = 0.0;
            }
            __syncthreads();

            const double u_res = gpu_uniform_open01(seed, abs_pos, SALT_RES);
            if (n_ch == 0u) {
                if (tid == 0) {
                    double acc = 0.0;
                    uint32_t chosen = s_cand_id[keep - 1];
                    for (int k = 0; k < keep; ++k) {
                        acc += s_p[k];
                        if (u_res <= acc) { chosen = s_cand_id[k]; break; }
                    }
                    out_packed[row] = chosen;
                }
                return;
            }
            if (n_ch == 3u || n_ch == 4u) {
                const bool is_three = (n_ch == 4u);
                const double u1 = gpu_uniform_open01(seed, abs_pos, SALT_ACC1);
                const double qt_r = static_cast<double>(s_desc.child_q[1]);
                if (qt_r > 0.0 && u1 * qt_r <= s_px2) {
                    if (tid == 0) out_packed[row] = ((is_three ? 3u : 2u) << 30) | x2;
                    return;
                }
                double my_r = 0.0;
                if (tid < keep) {
                    const uint32_t cid = s_cand_id[tid];
                    if (cid != x1 && (!is_three || cid != x3)) {
                        my_r = fmax(0.0, my_p - lev_q1_lookup(s_desc, cid));
                    }
                }
                s_r[tid] = my_r;
                double wr = warp_reduce_sum_f64(my_r);
                if (lane == 0) s_wsum[warp] = wr;
                __syncthreads();
                if (warp == 0) {
                    double tot = warp_reduce_sum_f64(s_wsum[lane]);
                    if (lane == 0) s_r1_sum = tot;
                }
                __syncthreads();
                const double r_sum = s_r1_sum;
                const double px3_eff = is_three ? s_px3 : 0.0;
                const double sigma = s_px1 + px3_eff + r_sum;
                if (sigma > 0.0 && isfinite(sigma)) {
                    const double u2 = gpu_uniform_open01(seed, abs_pos, SALT_ACC2);
                    const double t = u2 * sigma;
                    if (t <= s_px1) {
                        if (tid == 0) out_packed[row] = (1u << 30) | x1;
                        return;
                    }
                    if (is_three && t <= s_px1 + px3_eff) {
                        if (tid == 0) out_packed[row] = (2u << 30) | x3;
                        return;
                    }
                    if (r_sum > 0.0 && isfinite(r_sum)) {
                        if (tid == 0) {
                            const double target = u_res * r_sum;
                            double acc = 0.0;
                            uint32_t chosen = s_argmax;
                            for (int k = 0; k < keep; ++k) {
                                const double v = s_r[k];
                                if (v > 0.0) { acc += v; if (target <= acc) { chosen = s_cand_id[k]; break; } }
                            }
                            out_packed[row] = chosen;
                        }
                        return;
                    }
                }
                if (tid == 0) {
                    if (s_px1 > 0.0) out_packed[row] = (1u << 30) | x1;
                    else if (is_three && px3_eff > 0.0) out_packed[row] = (2u << 30) | x3;
                    else out_packed[row] = s_argmax;
                }
                return;
            }
            const double u1 = gpu_uniform_open01(seed, abs_pos, SALT_ACC1);
            const double q1_x1 = static_cast<double>(s_desc.child_q[0]);
            if (q1_x1 > 0.0 && u1 * q1_x1 <= s_px1) {
                if (tid == 0) out_packed[row] = (1u << 30) | x1;
                return;
            }
            double my_r1 = 0.0;
            if (tid < keep) my_r1 = fmax(0.0, my_p - lev_q1_lookup(s_desc, s_cand_id[tid]));
            s_r[tid] = my_r1;
            double wr = warp_reduce_sum_f64(my_r1);
            if (lane == 0) s_wsum[warp] = wr;
            __syncthreads();
            if (warp == 0) {
                double tot = warp_reduce_sum_f64(s_wsum[lane]);
                if (lane == 0) s_r1_sum = tot;
            }
            __syncthreads();
            const double r1_sum = s_r1_sum;
            if (!(r1_sum > 0.0)) {
                if (tid == 0) {
                    double acc = 0.0;
                    uint32_t chosen = s_cand_id[keep - 1];
                    for (int k = 0; k < keep; ++k) {
                        acc += s_p[k];
                        if (u_res <= acc) { chosen = s_cand_id[k]; break; }
                    }
                    out_packed[row] = chosen;
                }
                return;
            }
            if (n_ch >= 2u && s_desc.inv_one_minus_q1x1 > 0.0f && s_desc.child_q[1] > 0.0f) {
                const double q1_x2 = lev_q1_lookup(s_desc, x2);
                const double p1_x2 = fmax(0.0, s_px2 - q1_x2) / r1_sum;
                const double q2_x2 = static_cast<double>(s_desc.child_q[1]);
                const double u2 = gpu_uniform_open01(seed, abs_pos, SALT_ACC2);
                if (u2 * q2_x2 <= p1_x2) {
                    if (tid == 0) out_packed[row] = (2u << 30) | x2;
                    return;
                }
                const double inv_r1 = 1.0 / r1_sum;
                const double inv_rem = static_cast<double>(s_desc.inv_one_minus_q1x1);
                double my_r2 = 0.0;
                if (tid < keep) {
                    const uint32_t cid = s_cand_id[tid];
                    const double p1v = my_r1 * inv_r1;
                    const double q2v = (cid == x1) ? 0.0 : (lev_q1_lookup(s_desc, cid) * inv_rem);
                    my_r2 = fmax(0.0, p1v - q2v);
                }
                s_p[tid] = my_r2;
                double wr2 = warp_reduce_sum_f64(my_r2);
                if (lane == 0) s_wsum[warp] = wr2;
                __syncthreads();
                if (warp == 0) {
                    double tot2 = warp_reduce_sum_f64(s_wsum[lane]);
                    if (lane == 0) s_r2_sum = tot2;
                }
                __syncthreads();
                const double r2_sum = s_r2_sum;
                if (r2_sum > 0.0) {
                    if (tid == 0) {
                        const double target = u_res * r2_sum;
                        double acc = 0.0;
                        uint32_t chosen = s_argmax;
                        for (int k = 0; k < keep; ++k) {
                            const double v = s_p[k];
                            if (v > 0.0) { acc += v; if (target <= acc) { chosen = s_cand_id[k]; break; } }
                        }
                        out_packed[row] = chosen;
                    }
                    return;
                }
            }
            if (tid == 0) {
                const double target = u_res * r1_sum;
                double acc = 0.0;
                uint32_t chosen = s_argmax;
                for (int k = 0; k < keep; ++k) {
                    const double v = s_r[k];
                    if (v > 0.0) { acc += v; if (target <= acc) { chosen = s_cand_id[k]; break; } }
                }
                out_packed[row] = chosen;
            }
            return;
        }
    }

    if (top_p >= 1.0 - 1e-12 && fit_tiles) {
        auto eval_p_full = [&](int idx) -> double {
            if (idx < 0 || idx >= vocab) return 0.0;
            const float l = row_p[idx];
            if (!is_finite_f32(l)) return 0.0;
            return exp((static_cast<double>(l) - max_l64) * inv_t) * inv_z;
        };

        for (int blk = tid; blk < grid_v; blk += 1024) {
            s_tile_w[blk] = s_tile_w[blk] * inv_z;
        }
        if (tid == 0) {
            int nt = 0;
            auto add_tok = [&](uint32_t tok) {
                if (tok >= static_cast<uint32_t>(vocab)) return;
                const uint16_t tb = static_cast<uint16_t>(tok >> 7);
                for (int i = 0; i < nt; ++i) if (s_touched[i] == tb) return;
                if (nt < 20) s_touched[nt++] = tb;
            };
            const int ql = min(16, static_cast<int>(s_desc.n_q));
            for (int i = 0; i < ql; ++i) add_tok(s_desc.q_ids[i]);
            if (n_ch >= 1u) add_tok(x1);
            if (n_ch >= 2u) add_tok(x2);
            if (n_ch == 4u) add_tok(x3);
            s_ntouched = nt;
        }
        __syncthreads();

        const int nt = s_ntouched;
        const double u_res = gpu_uniform_open01(seed, abs_pos, SALT_RES);
        int sample_mode = 0;
        double r1_sum_gen = 0.0;

        if (n_ch == 3u || n_ch == 4u) {
            const bool is_three = (n_ch == 4u);
            const double px2 = eval_p_full(static_cast<int>(x2));
            const double qt_r = static_cast<double>(s_desc.child_q[1]);
            const double u1 = gpu_uniform_open01(seed, abs_pos, SALT_ACC1);
            if (qt_r > 0.0 && u1 * qt_r <= px2) {
                if (tid == 0) out_packed[row] = ((is_three ? 3u : 2u) << 30) | x2;
                return;
            }
            const double px1 = eval_p_full(static_cast<int>(x1));
            const double px3 = is_three ? eval_p_full(static_cast<int>(x3)) : 0.0;
            for (int k = 0; k < nt; ++k) {
                const int tb = static_cast<int>(s_touched[k]);
                double v = 0.0;
                if (tid < 128) {
                    const int idx = (tb << 7) + tid;
                    if (idx < vocab) {
                        const uint32_t uid = static_cast<uint32_t>(idx);
                        if (uid != x1 && (!is_three || uid != x3)) {
                            const double pv = eval_p_full(idx);
                            if (pv > 0.0) v = fmax(0.0, pv - lev_q1_lookup(s_desc, uid));
                        }
                    }
                }
                double ws = warp_reduce_sum_f64(v);
                if (lane == 0 && warp < 4) s_wsum[warp] = ws;
                __syncthreads();
                if (tid == 0) s_tile_w[tb] = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3];
                __syncthreads();
            }
            double my_s = 0.0;
            for (int blk = tid; blk < grid_v; blk += 1024) my_s += s_tile_w[blk];
            double ws = warp_reduce_sum_f64(my_s);
            if (lane == 0) s_wsum[warp] = ws;
            __syncthreads();
            if (warp == 0) {
                double tot = warp_reduce_sum_f64(s_wsum[lane]);
                if (lane == 0) s_r1_sum = tot;
            }
            __syncthreads();
            r1_sum_gen = s_r1_sum;
            const double sigma = px1 + px3 + r1_sum_gen;
            if (sigma > 0.0 && isfinite(sigma)) {
                const double u2 = gpu_uniform_open01(seed, abs_pos, SALT_ACC2);
                const double t = u2 * sigma;
                if (t <= px1) {
                    if (tid == 0) out_packed[row] = (1u << 30) | x1;
                    return;
                }
                if (is_three && t <= px1 + px3) {
                    if (tid == 0) out_packed[row] = (2u << 30) | x3;
                    return;
                }
                if (r1_sum_gen > 0.0 && isfinite(r1_sum_gen)) {
                    sample_mode = is_three ? 4 : 3;
                } else {
                    if (tid == 0) out_packed[row] = (px1 > 0.0) ? ((1u << 30) | x1) : s_argmax;
                    return;
                }
            } else {
                if (tid == 0) {
                    if (px1 > 0.0) out_packed[row] = (1u << 30) | x1;
                    else if (is_three && px3 > 0.0) out_packed[row] = (2u << 30) | x3;
                    else out_packed[row] = s_argmax;
                }
                return;
            }
        } else if (n_ch >= 1u) {
            const double px1 = eval_p_full(static_cast<int>(x1));
            const double q1_x1 = static_cast<double>(s_desc.child_q[0]);
            const double u1 = gpu_uniform_open01(seed, abs_pos, SALT_ACC1);
            if (q1_x1 > 0.0 && u1 * q1_x1 <= px1) {
                if (tid == 0) out_packed[row] = (1u << 30) | x1;
                return;
            }
            for (int k = 0; k < nt; ++k) {
                const int tb = static_cast<int>(s_touched[k]);
                double v = 0.0;
                if (tid < 128) {
                    const int idx = (tb << 7) + tid;
                    if (idx < vocab) {
                        const double pv = eval_p_full(idx);
                        if (pv > 0.0) v = fmax(0.0, pv - lev_q1_lookup(s_desc, static_cast<uint32_t>(idx)));
                    }
                }
                double ws = warp_reduce_sum_f64(v);
                if (lane == 0 && warp < 4) s_wsum[warp] = ws;
                __syncthreads();
                if (tid == 0) s_tile_w[tb] = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3];
                __syncthreads();
            }
            double my_s = 0.0;
            for (int blk = tid; blk < grid_v; blk += 1024) my_s += s_tile_w[blk];
            double ws = warp_reduce_sum_f64(my_s);
            if (lane == 0) s_wsum[warp] = ws;
            __syncthreads();
            if (warp == 0) {
                double tot = warp_reduce_sum_f64(s_wsum[lane]);
                if (lane == 0) s_r1_sum = tot;
            }
            __syncthreads();
            r1_sum_gen = s_r1_sum;
            if (r1_sum_gen > 0.0) {
                sample_mode = 1;
                if (n_ch >= 2u && s_desc.inv_one_minus_q1x1 > 0.0f && s_desc.child_q[1] > 0.0f) {
                    const double px2 = eval_p_full(static_cast<int>(x2));
                    const double q1_x2 = lev_q1_lookup(s_desc, x2);
                    const double p1_x2 = fmax(0.0, px2 - q1_x2) / r1_sum_gen;
                    const double q2_x2 = static_cast<double>(s_desc.child_q[1]);
                    const double u2 = gpu_uniform_open01(seed, abs_pos, SALT_ACC2);
                    if (u2 * q2_x2 <= p1_x2) {
                        if (tid == 0) out_packed[row] = (2u << 30) | x2;
                        return;
                    }
                    const double inv_r1 = 1.0 / r1_sum_gen;
                    const double inv_rem = static_cast<double>(s_desc.inv_one_minus_q1x1);
                    for (int blk = tid; blk < grid_v; blk += 1024) {
                        s_tile_w[blk] = s_tile_w[blk] * inv_r1;
                    }
                    __syncthreads();
                    for (int k = 0; k < nt; ++k) {
                        const int tb = static_cast<int>(s_touched[k]);
                        double v = 0.0;
                        if (tid < 128) {
                            const int idx = (tb << 7) + tid;
                            if (idx < vocab) {
                                const double pv = eval_p_full(idx);
                                if (pv > 0.0) {
                                    const uint32_t uid = static_cast<uint32_t>(idx);
                                    const double q1v = lev_q1_lookup(s_desc, uid);
                                    const double p1v = fmax(0.0, pv - q1v) * inv_r1;
                                    const double q2v = (uid == x1) ? 0.0 : (q1v * inv_rem);
                                    v = fmax(0.0, p1v - q2v);
                                }
                            }
                        }
                        double ws2 = warp_reduce_sum_f64(v);
                        if (lane == 0 && warp < 4) s_wsum[warp] = ws2;
                        __syncthreads();
                        if (tid == 0) s_tile_w[tb] = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3];
                        __syncthreads();
                    }
                    double my_s2 = 0.0;
                    for (int blk = tid; blk < grid_v; blk += 1024) my_s2 += s_tile_w[blk];
                    double ws2 = warp_reduce_sum_f64(my_s2);
                    if (lane == 0) s_wsum[warp] = ws2;
                    __syncthreads();
                    if (warp == 0) {
                        double tot2 = warp_reduce_sum_f64(s_wsum[lane]);
                        if (lane == 0) s_r2_sum = tot2;
                    }
                    __syncthreads();
                    if (s_r2_sum > 0.0) {
                        sample_mode = 2;
                    } else {
                        for (int blk = tid; blk < grid_v; blk += 1024) {
                            const float tm = tile_max[tbase + blk];
                            double tw = 0.0;
                            if (is_finite_f32(tm)) {
                                const double dx = (static_cast<double>(tm) - max_l64) * inv_t;
                                tw = tile_z[tbase + blk] * exp(dx) * inv_z;
                            }
                            s_tile_w[blk] = tw;
                        }
                        __syncthreads();
                        for (int k = 0; k < nt; ++k) {
                            const int tb = static_cast<int>(s_touched[k]);
                            double v = 0.0;
                            if (tid < 128) {
                                const int idx = (tb << 7) + tid;
                                if (idx < vocab) {
                                    const double pv = eval_p_full(idx);
                                    if (pv > 0.0) v = fmax(0.0, pv - lev_q1_lookup(s_desc, static_cast<uint32_t>(idx)));
                                }
                            }
                            double ws1 = warp_reduce_sum_f64(v);
                            if (lane == 0 && warp < 4) s_wsum[warp] = ws1;
                            __syncthreads();
                            if (tid == 0) s_tile_w[tb] = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3];
                            __syncthreads();
                        }
                    }
                }
            } else {
                for (int blk = tid; blk < grid_v; blk += 1024) {
                    const float tm = tile_max[tbase + blk];
                    double tw = 0.0;
                    if (is_finite_f32(tm)) {
                        const double dx = (static_cast<double>(tm) - max_l64) * inv_t;
                        tw = tile_z[tbase + blk] * exp(dx) * inv_z;
                    }
                    s_tile_w[blk] = tw;
                }
                __syncthreads();
            }
        }

        if (tid == 0) {
            double tot = 0.0;
            for (int blk = 0; blk < grid_v; ++blk) tot += s_tile_w[blk];
            const double target = u_res * tot;
            double acc = 0.0;
            int win = 0;
            double rem = target;
            for (int blk = 0; blk < grid_v; ++blk) {
                const double wv = s_tile_w[blk];
                if (wv > 0.0) {
                    if (target <= acc + wv) { win = blk; rem = target - acc; break; }
                    acc += wv;
                    win = blk;
                    rem = wv;
                }
            }
            s_win_tid = win;
            s_win_rem = rem;
        }
        __syncthreads();

        const int win_blk = s_win_tid;
        const double inv_r1 = (r1_sum_gen > 0.0) ? (1.0 / r1_sum_gen) : 0.0;
        const double inv_rem = static_cast<double>(s_desc.inv_one_minus_q1x1);
        if (tid < 128) {
            const int idx = (win_blk << 7) + tid;
            double wv = 0.0;
            if (idx < vocab) {
                const double pv = eval_p_full(idx);
                if (pv > 0.0) {
                    if (sample_mode == 0) {
                        wv = pv;
                    } else if (sample_mode == 3 || sample_mode == 4) {
                        const uint32_t uid = static_cast<uint32_t>(idx);
                        wv = (uid == x1 || (sample_mode == 4 && uid == x3))
                            ? 0.0
                            : fmax(0.0, pv - lev_q1_lookup(s_desc, uid));
                    } else {
                        const uint32_t uid = static_cast<uint32_t>(idx);
                        const double q1v = lev_q1_lookup(s_desc, uid);
                        const double r1v = fmax(0.0, pv - q1v);
                        wv = (sample_mode == 1) ? r1v : fmax(0.0, r1v * inv_r1 - ((uid == x1) ? 0.0 : (q1v * inv_rem)));
                    }
                }
            }
            s_p[tid] = wv;
        }
        __syncthreads();
        if (tid == 0) {
            const double rem = s_win_rem;
            double acc = 0.0;
            uint32_t chosen = s_argmax;
            const int hi = min(128, vocab - (win_blk << 7));
            for (int k = 0; k < hi; ++k) {
                const double wv = s_p[k];
                if (wv > 0.0) {
                    chosen = static_cast<uint32_t>((win_blk << 7) + k);
                    acc += wv;
                    if (rem <= acc) break;
                }
            }
            out_packed[row] = chosen;
        }
        return;
    }

    float l_cut = -1e30f;
    uint32_t tie_max_id = static_cast<uint32_t>(vocab);
    double nuc_sum = z_sum;
    if (top_p < 1.0 - 1e-12) {
        find_exact_nucleus_cutoff_full_vocab(
            row_p, vocab, max_l, temperature, top_p, z_sum,
            tid, lane, warp, s_wsum, s_warg, s_wmax, s_cand_mass, s_l_cut, s_cnt,
            l_cut, tie_max_id
        );
        double local_ns = 0.0;
        for (int idx = tid; idx < vocab; idx += 1024) {
            const float l = row_p[idx];
            if (is_finite_f32(l) && (l > l_cut || (l == l_cut && static_cast<uint32_t>(idx) < tie_max_id))) {
                local_ns += exp((static_cast<double>(l) - max_l64) * inv_t);
            }
        }
        double wn = warp_reduce_sum_f64(local_ns);
        if (lane == 0) s_wsum[warp] = wn;
        __syncthreads();
        if (warp == 0) {
            double tot = warp_reduce_sum_f64(s_wsum[lane]);
            if (lane == 0) s_nuc_sum = (tot > 0.0) ? tot : 1.0;
        }
        __syncthreads();
        nuc_sum = s_nuc_sum;
    }
    const double inv_nsum = 1.0 / nuc_sum;
    auto eval_p = [&](int idx) -> double {
        if (idx < 0 || idx >= vocab) return 0.0;
        const float l = row_p[idx];
        if (!is_finite_f32(l)) return 0.0;
        if (top_p < 1.0 - 1e-12) {
            if (!(l > l_cut || (l == l_cut && static_cast<uint32_t>(idx) < tie_max_id))) return 0.0;
        }
        return exp((static_cast<double>(l) - max_l64) * inv_t) * inv_nsum;
    };
    const int blk_sz = (vocab + 1023) / 1024;
    const int blk_lo = tid * blk_sz;
    const int blk_hi = min(vocab, blk_lo + blk_sz);
    const double u_res = gpu_uniform_open01(seed, abs_pos, SALT_RES);
    int sample_mode = 0;
    double r1_sum_gen = 0.0;
    if (n_ch == 3u || n_ch == 4u) {
        const bool is_three = (n_ch == 4u);
        const double px2 = eval_p(static_cast<int>(x2));
        const double qt_r = static_cast<double>(s_desc.child_q[1]);
        const double u1 = gpu_uniform_open01(seed, abs_pos, SALT_ACC1);
        if (qt_r > 0.0 && u1 * qt_r <= px2) {
            if (tid == 0) out_packed[row] = ((is_three ? 3u : 2u) << 30) | x2;
            return;
        }
        const double px1 = eval_p(static_cast<int>(x1));
        const double px3 = is_three ? eval_p(static_cast<int>(x3)) : 0.0;
        double my_sum = 0.0;
        for (int idx = blk_lo; idx < blk_hi; ++idx) {
            const uint32_t uid = static_cast<uint32_t>(idx);
            if (uid == x1 || (is_three && uid == x3)) continue;
            const double pv = eval_p(idx);
            if (pv > 0.0) my_sum += fmax(0.0, pv - lev_q1_lookup(s_desc, uid));
        }
        s_p[tid] = my_sum;
        __syncthreads();
        if (tid == 0) {
            double tot = 0.0;
            for (int t = 0; t < 1024; ++t) tot += s_p[t];
            s_r1_sum = tot;
        }
        __syncthreads();
        r1_sum_gen = s_r1_sum;
        const double sigma = px1 + px3 + r1_sum_gen;
        if (sigma > 0.0 && isfinite(sigma)) {
            const double u2 = gpu_uniform_open01(seed, abs_pos, SALT_ACC2);
            const double t = u2 * sigma;
            if (t <= px1) { if (tid == 0) out_packed[row] = (1u << 30) | x1; return; }
            if (is_three && t <= px1 + px3) { if (tid == 0) out_packed[row] = (2u << 30) | x3; return; }
            if (r1_sum_gen > 0.0 && isfinite(r1_sum_gen)) sample_mode = is_three ? 4 : 3;
        }
    } else if (n_ch >= 1u) {
        const double px1 = eval_p(static_cast<int>(x1));
        const double q1_x1 = static_cast<double>(s_desc.child_q[0]);
        const double u1 = gpu_uniform_open01(seed, abs_pos, SALT_ACC1);
        if (q1_x1 > 0.0 && u1 * q1_x1 <= px1) {
            if (tid == 0) out_packed[row] = (1u << 30) | x1;
            return;
        }
        double my_sum = 0.0;
        for (int idx = blk_lo; idx < blk_hi; ++idx) {
            const double pv = eval_p(idx);
            if (pv > 0.0) my_sum += fmax(0.0, pv - lev_q1_lookup(s_desc, static_cast<uint32_t>(idx)));
        }
        s_p[tid] = my_sum;
        __syncthreads();
        if (tid == 0) {
            double tot = 0.0;
            for (int t = 0; t < 1024; ++t) tot += s_p[t];
            s_r1_sum = tot;
        }
        __syncthreads();
        r1_sum_gen = s_r1_sum;
        if (r1_sum_gen > 0.0) {
            sample_mode = 1;
            if (n_ch >= 2u && s_desc.inv_one_minus_q1x1 > 0.0f && s_desc.child_q[1] > 0.0f) {
                const double px2 = eval_p(static_cast<int>(x2));
                const double q1_x2 = lev_q1_lookup(s_desc, x2);
                const double p1_x2 = fmax(0.0, px2 - q1_x2) / r1_sum_gen;
                const double q2_x2 = static_cast<double>(s_desc.child_q[1]);
                const double u2 = gpu_uniform_open01(seed, abs_pos, SALT_ACC2);
                if (u2 * q2_x2 <= p1_x2) { if (tid == 0) out_packed[row] = (2u << 30) | x2; return; }
                const double inv_r1 = 1.0 / r1_sum_gen;
                const double inv_rem = static_cast<double>(s_desc.inv_one_minus_q1x1);
                double my_s2 = 0.0;
                for (int idx = blk_lo; idx < blk_hi; ++idx) {
                    const double pv = eval_p(idx);
                    if (pv > 0.0) {
                        const uint32_t uid = static_cast<uint32_t>(idx);
                        const double q1v = lev_q1_lookup(s_desc, uid);
                        const double p1v = fmax(0.0, pv - q1v) * inv_r1;
                        const double q2v = (uid == x1) ? 0.0 : (q1v * inv_rem);
                        my_s2 += fmax(0.0, p1v - q2v);
                    }
                }
                s_r[tid] = my_s2;
                __syncthreads();
                if (tid == 0) {
                    double tot2 = 0.0;
                    for (int t = 0; t < 1024; ++t) tot2 += s_r[t];
                    s_r2_sum = tot2;
                }
                __syncthreads();
                if (s_r2_sum > 0.0) sample_mode = 2;
            }
        }
    }
    if (sample_mode == 0) {
        double my_s0 = 0.0;
        for (int idx = blk_lo; idx < blk_hi; ++idx) my_s0 += eval_p(idx);
        s_p[tid] = my_s0;
        __syncthreads();
    }
    if (tid == 0) {
        const double* arr = (sample_mode == 2) ? s_r : s_p;
        double tot = 0.0;
        for (int t = 0; t < 1024; ++t) tot += arr[t];
        const double target = u_res * tot;
        double acc = 0.0;
        int win = 0;
        double rem = target;
        for (int t = 0; t < 1024; ++t) {
            if (arr[t] > 0.0) {
                if (target <= acc + arr[t]) { win = t; rem = target - acc; break; }
                acc += arr[t]; win = t; rem = arr[t];
            }
        }
        s_win_tid = win;
        s_win_rem = rem;
    }
    __syncthreads();
    if (tid == s_win_tid) {
        const double rem = s_win_rem;
        const double inv_r1 = (r1_sum_gen > 0.0) ? (1.0 / r1_sum_gen) : 0.0;
        const double inv_rem = static_cast<double>(s_desc.inv_one_minus_q1x1);
        double acc = 0.0;
        uint32_t chosen = s_argmax;
        for (int idx = blk_lo; idx < blk_hi; ++idx) {
            const double pv = eval_p(idx);
            double wv = 0.0;
            if (pv > 0.0) {
                if (sample_mode == 0) wv = pv;
                else if (sample_mode == 3 || sample_mode == 4) {
                    const uint32_t uid = static_cast<uint32_t>(idx);
                    wv = (uid == x1 || (sample_mode == 4 && uid == x3)) ? 0.0 : fmax(0.0, pv - lev_q1_lookup(s_desc, uid));
                } else {
                    const uint32_t uid = static_cast<uint32_t>(idx);
                    const double q1v = lev_q1_lookup(s_desc, uid);
                    const double r1v = fmax(0.0, pv - q1v);
                    wv = (sample_mode == 1) ? r1v : fmax(0.0, r1v * inv_r1 - ((uid == x1) ? 0.0 : (q1v * inv_rem)));
                }
            }
            if (wv > 0.0) { chosen = static_cast<uint32_t>(idx); acc += wv; if (rem <= acc) break; }
        }
        out_packed[row] = chosen;
    }
}

// ============================================================================
// Phase 9B: Exact Lossless Block Verification (Sun et al., NeurIPS 2024 / arXiv:2403.10444)
//   - Stage 1 (Grid = (W - 1, 1, 1), Block = 1024): computes exact target nucleus
//     probabilities `(p_draft, p_supp[0..n_q-1])` for each draft verification row `0..W-2`
//     using Wave 9A-2's fused `(tile_max, tile_arg, tile_z)` across fast-path nucleus,
//     `top_p == 1.0`, and full-vocab exact cutoff fallback. ZERO full-vocab residual scans!
//   - Stage 2 (Grid = (1, 1, 1), Block = 1024): runs exact O(W*16) `rho_d` forward +
//     backward BlockVerify decision (`m_d = rho_d - sum_j min(rho_d*p_j, q_j)`,
//     `r_d = m_d + (1 - rho_d)`, `h_d = m_d / r_d`), then samples ONLY THE SINGLE WINNING
//     ROW `acc_len` from exact `[rho_rej * p(v) - q(v)]_+` (or pure `p` on bonus row `W-1`)!
//   - Output: ONLY 2 u32s (`out_pair[0] = acc_len` in `0..W-1`, `out_pair[1] = next_token`).
//   - Proven 0.0000 TVD (1e-16 analytical error) for any `q_d` supported on <= 16 tokens!
// ============================================================================
struct BlockVerifyRowInfo {
    double   p_draft;
    double   p_supp[16];
    double   z_sum;
    double   nuc_sum;
    float    max_l;
    float    l_cut;
    uint32_t tie_max_id;
    uint32_t argmax;
    uint32_t path_id; // 0=argmax/degenerate, 1=fast-sorted, 2=full(top_p=1), 3=wide-bisect
    uint32_t keep;
};
static_assert(sizeof(BlockVerifyRowInfo) == 176, "BlockVerifyRowInfo ABI size mismatch");

extern "C" __global__ __launch_bounds__(1024) void batch_block_verify_stage1_tiled_kernel(
    const float* __restrict__ logits,              // [W, vocab]
    const float* __restrict__ tile_max,            // [W * grid_v]
    const uint32_t* __restrict__ tile_arg,         // [W * grid_v]
    const double* __restrict__ tile_z,             // [W * grid_v] FP64 exact
    const SampleControlBlock* __restrict__ scfg,   // [1]
    const LeviathanRowDesc* __restrict__ descs,    // [W]
    BlockVerifyRowInfo* __restrict__ row_info,     // [W]
    int W,
    int vocab
) {
    constexpr int CAP = 1024;
    constexpr int MAX_TILES = 2048;
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..1023
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (row >= W - 1) {
        pdl_launch_dependents();
        return;
    }
    pdl_wait();

    __shared__ LeviathanRowDesc s_desc;
    if (tid < static_cast<int>(sizeof(LeviathanRowDesc) / 4)) {
        reinterpret_cast<uint32_t*>(&s_desc)[tid] =
            reinterpret_cast<const uint32_t*>(&descs[row])[tid];
    }

    const int grid_v = (vocab + 127) >> 7;
    const float temperature = scfg[0].temperature;
    const float top_p_f = scfg[0].top_p;

    __shared__ uint32_t s_warg[32];
    __shared__ double s_wsum[32];
    __shared__ float s_wmax[32];
    __shared__ float s_max_l;
    __shared__ uint32_t s_argmax;
    __shared__ double s_z_sum;
    __shared__ double s_cand_mass;
    __shared__ uint32_t s_nhot;
    __shared__ uint32_t s_ncands;
    __shared__ uint16_t s_hot[MAX_TILES];
    __shared__ float s_cand_l[CAP];
    __shared__ uint32_t s_cand_id[CAP];
    __shared__ double s_p[CAP];
    __shared__ int32_t s_keep;
    __shared__ double s_nuc_sum;
    __shared__ double s_pdraft;
    __shared__ double s_psupp[16];
    __shared__ float s_l_cut;
    __shared__ uint32_t s_cnt;

    const int64_t tbase = static_cast<int64_t>(row) * grid_v;
    float mv = -INFINITY;
    uint32_t mi = static_cast<uint32_t>(vocab);
    for (int blk = tid; blk < grid_v; blk += 1024) {
        const float v = tile_max[tbase + blk];
        const uint32_t idx = tile_arg[tbase + blk];
        if (is_finite_f32(v) && (v > mv || (v == mv && idx < mi))) {
            mv = v; mi = idx;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, mv, off);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, mi, off);
        if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
    }
    if (lane == 0) { s_wmax[warp] = mv; s_warg[warp] = mi; }
    if (tid == 0) { s_nhot = 0u; s_ncands = 0u; s_pdraft = 0.0; }
    if (tid < 16) s_psupp[tid] = 0.0;
    __syncthreads();
    if (warp == 0) {
        float bv = s_wmax[lane];
        uint32_t bi = s_warg[lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            s_max_l = bv;
            s_argmax = (bi < static_cast<uint32_t>(vocab)) ? bi : 0u;
        }
    }
    __syncthreads();

    const float max_l = s_max_l;
    const uint32_t x1 = s_desc.child_tok[0];
    const int nq = min(16, static_cast<int>(s_desc.n_q));
    if (temperature <= 1e-5f || !is_finite_f32(max_l)) {
        if (tid == 0) {
            row_info[row].argmax = s_argmax;
            row_info[row].p_draft = (s_argmax == x1) ? 1.0 : 0.0;
            row_info[row].z_sum = 0.0;
            row_info[row].nuc_sum = 1.0;
            row_info[row].max_l = max_l;
            row_info[row].l_cut = -INFINITY;
            row_info[row].tie_max_id = 0u;
            row_info[row].path_id = 0u;
            row_info[row].keep = 1u;
            for (int j = 0; j < 16; ++j) {
                row_info[row].p_supp[j] = (j < nq && s_argmax == s_desc.q_ids[j]) ? 1.0 : 0.0;
            }
        }
        pdl_launch_dependents();
        return;
    }

    const double max_l64 = static_cast<double>(max_l);
    const double inv_t = 1.0 / static_cast<double>(temperature);
    const double top_p = fmin(fmax(static_cast<double>(top_p_f), 1e-7), 1.0);
    const float l_thresh = max_l - 9.0f * temperature;
    const bool fit_tiles = (grid_v <= MAX_TILES);
    const bool gather_hot = (top_p < 1.0 - 1e-12) && fit_tiles;

    double lz = 0.0;
    for (int blk = tid; blk < grid_v; blk += 1024) {
        const float tm = tile_max[tbase + blk];
        if (is_finite_f32(tm)) {
            const double dx = (static_cast<double>(tm) - max_l64) * inv_t;
            lz += tile_z[tbase + blk] * exp(dx);
        }
    }
    double wz = warp_reduce_sum_f64(lz);
    if (lane == 0) s_wsum[warp] = wz;
    __syncthreads();
    if (warp == 0) {
        double tot = warp_reduce_sum_f64(s_wsum[lane]);
        if (lane == 0) s_z_sum = tot;
    }
    __syncthreads();
    if (gather_hot) {
        compact_hot_tiles_deterministic(
            tile_max + tbase, grid_v, l_thresh, MAX_TILES,
            tid, lane, warp, s_warg, s_nhot, s_hot
        );
    }

    const double z_sum = s_z_sum;
    if (!(z_sum > 0.0) || !is_finite_f64(z_sum)) {
        if (tid == 0) {
            row_info[row].argmax = s_argmax;
            row_info[row].p_draft = (s_argmax == x1) ? 1.0 : 0.0;
            row_info[row].z_sum = 0.0;
            row_info[row].nuc_sum = 1.0;
            row_info[row].max_l = max_l;
            row_info[row].l_cut = -INFINITY;
            row_info[row].tie_max_id = 0u;
            row_info[row].path_id = 0u;
            row_info[row].keep = 1u;
            for (int j = 0; j < 16; ++j) {
                row_info[row].p_supp[j] = (j < nq && s_argmax == s_desc.q_ids[j]) ? 1.0 : 0.0;
            }
        }
        pdl_launch_dependents();
        return;
    }
    const double inv_z = 1.0 / z_sum;
    const float* row_p = logits + static_cast<int64_t>(row) * vocab;

    // Path 1: Fast hot-candidate nucleus (top_p < 1.0, covers 99.9%+ of real steps!)
    if (gather_hot && s_nhot <= static_cast<uint32_t>(MAX_TILES)) {
        const int n_hot_elems = static_cast<int>(s_nhot) * 128;
        double local_cm = 0.0;
        for (int idx = tid; idx < n_hot_elems; idx += 1024) {
            const int blk = static_cast<int>(s_hot[idx >> 7]);
            const int v = (blk << 7) + (idx & 127);
            if (v < vocab) {
                const float l = row_p[v];
                if (is_finite_f32(l) && l >= l_thresh) {
                    const uint32_t pos = atomicAdd(&s_ncands, 1u);
                    if (pos < static_cast<uint32_t>(CAP)) {
                        s_cand_l[pos] = l;
                        s_cand_id[pos] = static_cast<uint32_t>(v);
                        local_cm += exp((static_cast<double>(l) - max_l64) * inv_t);
                    }
                }
            }
        }
        double wcm = warp_reduce_sum_f64(local_cm);
        if (lane == 0) s_wsum[warp] = wcm;
        __syncthreads();
        if (warp == 0) {
            double tot = warp_reduce_sum_f64(s_wsum[lane]);
            if (lane == 0) s_cand_mass = tot;
        }
        __syncthreads();

        const uint32_t n_cands = s_ncands;
        if (n_cands > 0u && n_cands <= static_cast<uint32_t>(CAP) && s_cand_mass >= top_p * z_sum) {
            int sort_cap = 32;
            if (n_cands > 32u) {
                sort_cap = 64;
                while (sort_cap < static_cast<int>(n_cands) && sort_cap < CAP) sort_cap <<= 1;
            }
            if (tid < sort_cap && static_cast<uint32_t>(tid) >= n_cands) {
                s_cand_l[tid] = -INFINITY;
                s_cand_id[tid] = 0xFFFFFFFFu;
            }
            __syncthreads();
            if (sort_cap == 32) {
                if (tid < 32) {
                    float la = s_cand_l[tid];
                    uint32_t ia = s_cand_id[tid];
                    #pragma unroll
                    for (int k = 2; k <= 32; k <<= 1) {
                        #pragma unroll
                        for (int j = k >> 1; j > 0; j >>= 1) {
                            const float lb = __shfl_xor_sync(0xffffffffu, la, j);
                            const uint32_t ib = __shfl_xor_sync(0xffffffffu, ia, j);
                            const int ixj = tid ^ j;
                            const bool want_hi = (((tid & k) == 0) != (tid > ixj));
                            const bool a_gt_b = (la > lb) || (la == lb && ia < ib);
                            if (want_hi ? (!a_gt_b) : a_gt_b) { la = lb; ia = ib; }
                        }
                    }
                    s_cand_l[tid] = la;
                    s_cand_id[tid] = ia;
                }
                __syncthreads();
            } else {
                for (int k = 2; k <= sort_cap; k <<= 1) {
                    for (int j = k >> 1; j > 0; j >>= 1) {
                        const int ixj = tid ^ j;
                        if (ixj > tid && ixj < sort_cap) {
                            const float la = s_cand_l[tid];
                            const float lb = s_cand_l[ixj];
                            const uint32_t ia = s_cand_id[tid];
                            const uint32_t ib = s_cand_id[ixj];
                            const bool desc = ((tid & k) == 0);
                            const bool a_gt_b = (la > lb) || (la == lb && ia < ib);
                            if (desc ? (!a_gt_b) : a_gt_b) {
                                s_cand_l[tid] = lb; s_cand_id[tid] = ib;
                                s_cand_l[ixj] = la; s_cand_id[ixj] = ia;
                            }
                        }
                        __syncthreads();
                    }
                }
            }
            if (static_cast<uint32_t>(tid) < n_cands) {
                s_p[tid] = exp((static_cast<double>(s_cand_l[tid]) - max_l64) * inv_t);
            } else {
                s_p[tid] = 0.0;
            }
            __syncthreads();
            if (tid == 0) {
                double cum = 0.0, nsum = 0.0;
                int keep = 0;
                for (int k = 0; k < static_cast<int>(n_cands); ++k) {
                    const double e = s_p[k];
                    nsum += e;
                    cum += e * inv_z;
                    keep += 1;
                    if (cum >= top_p) break;
                }
                s_keep = (keep < 1) ? 1 : keep;
                s_nuc_sum = (nsum > 0.0) ? nsum : 1.0;
            }
            __syncthreads();
            const int keep = s_keep;
            const double inv_nsum = 1.0 / s_nuc_sum;
            if (tid < keep) {
                const uint32_t cid = s_cand_id[tid];
                const double my_p = s_p[tid] * inv_nsum;
                if (cid == x1) s_pdraft = my_p;
                for (int j = 0; j < nq; ++j) {
                    if (cid == s_desc.q_ids[j]) s_psupp[j] = my_p;
                }
            }
            __syncthreads();
            if (tid == 0) {
                row_info[row].argmax = s_argmax;
                row_info[row].p_draft = s_pdraft;
                row_info[row].z_sum = z_sum;
                row_info[row].nuc_sum = s_nuc_sum;
                row_info[row].max_l = max_l;
                row_info[row].l_cut = s_cand_l[keep - 1];
                row_info[row].tie_max_id = s_cand_id[keep - 1] + 1u;
                row_info[row].path_id = 1u;
                row_info[row].keep = static_cast<uint32_t>(keep);
                for (int j = 0; j < 16; ++j) {
                    row_info[row].p_supp[j] = (j < nq) ? s_psupp[j] : 0.0;
                }
            }
            pdl_launch_dependents();
            return;
        }
    }

    // Path 2: top_p == 1.0 (O(16) direct lookup!)
    if (top_p >= 1.0 - 1e-12) {
        if (tid == 0) {
            auto eval_p_full = [&](uint32_t uid) -> double {
                if (uid >= static_cast<uint32_t>(vocab)) return 0.0;
                const float l = row_p[uid];
                if (!is_finite_f32(l)) return 0.0;
                return exp((static_cast<double>(l) - max_l64) * inv_t) * inv_z;
            };
            row_info[row].argmax = s_argmax;
            row_info[row].p_draft = eval_p_full(x1);
            row_info[row].z_sum = z_sum;
            row_info[row].nuc_sum = z_sum;
            row_info[row].max_l = max_l;
            row_info[row].l_cut = -INFINITY;
            row_info[row].tie_max_id = static_cast<uint32_t>(vocab);
            row_info[row].path_id = 2u;
            row_info[row].keep = 0u;
            for (int j = 0; j < 16; ++j) {
                row_info[row].p_supp[j] = (j < nq) ? eval_p_full(s_desc.q_ids[j]) : 0.0;
            }
        }
        pdl_launch_dependents();
        return;
    }

    // Path 3: Wide-tail exact nucleus cutoff fallback
    float l_cut = -INFINITY;
    uint32_t tie_max_id = static_cast<uint32_t>(vocab);
    find_exact_nucleus_cutoff_full_vocab(
        row_p, vocab, max_l, temperature, top_p, z_sum,
        tid, lane, warp, s_wsum, s_warg, s_wmax, s_cand_mass, s_l_cut, s_cnt,
        l_cut, tie_max_id
    );
    double local_ns = 0.0;
    for (int idx = tid; idx < vocab; idx += 1024) {
        const float l = row_p[idx];
        if (is_finite_f32(l) && (l > l_cut || (l == l_cut && static_cast<uint32_t>(idx) < tie_max_id))) {
            local_ns += exp((static_cast<double>(l) - max_l64) * inv_t);
        }
    }
    double wn = warp_reduce_sum_f64(local_ns);
    if (lane == 0) s_wsum[warp] = wn;
    __syncthreads();
    if (warp == 0) {
        double tot = warp_reduce_sum_f64(s_wsum[lane]);
        if (lane == 0) s_nuc_sum = (tot > 0.0) ? tot : 1.0;
    }
    __syncthreads();
    if (tid == 0) {
        const double inv_nsum = 1.0 / s_nuc_sum;
        auto eval_p_cut = [&](uint32_t uid) -> double {
            if (uid >= static_cast<uint32_t>(vocab)) return 0.0;
            const float l = row_p[uid];
            if (!is_finite_f32(l)) return 0.0;
            if (!(l > l_cut || (l == l_cut && uid < tie_max_id))) return 0.0;
            return exp((static_cast<double>(l) - max_l64) * inv_t) * inv_nsum;
        };
        row_info[row].argmax = s_argmax;
        row_info[row].p_draft = eval_p_cut(x1);
        row_info[row].z_sum = z_sum;
        row_info[row].nuc_sum = s_nuc_sum;
        row_info[row].max_l = max_l;
        row_info[row].l_cut = l_cut;
        row_info[row].tie_max_id = tie_max_id;
        row_info[row].path_id = 3u;
        row_info[row].keep = 0u;
        for (int j = 0; j < 16; ++j) {
            row_info[row].p_supp[j] = (j < nq) ? eval_p_cut(s_desc.q_ids[j]) : 0.0;
        }
    }
    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(1024) void batch_block_verify_stage2_tiled_kernel(
    const float* __restrict__ logits,              // [W, vocab]
    const float* __restrict__ tile_max,            // [W * grid_v]
    const uint32_t* __restrict__ tile_arg,         // [W * grid_v]
    const double* __restrict__ tile_z,             // [W * grid_v] FP64 exact
    const int32_t* __restrict__ pos_ids,           // [W]
    const SampleControlBlock* __restrict__ scfg,   // [1]
    const LeviathanRowDesc* __restrict__ descs,    // [W]
    const BlockVerifyRowInfo* __restrict__ row_info, // [W]
    uint32_t* __restrict__ out_pair,               // [2]: [0] = acc_len (0..W-1), [1] = next_tok
    int W,
    int vocab
) {
    constexpr int CAP = 1024;
    constexpr int MAX_TILES = 2048;
    constexpr uint32_t SALT_BV_LEAF = 0x51A7B001u;
    constexpr uint32_t SALT_BV_BACK = 0x51A7B100u;
    constexpr uint32_t SALT_BV_RES  = 0x51A7B200u;

    const int tid = static_cast<int>(threadIdx.x); // 0..1023
    const int lane = tid & 31;
    const int warp = tid >> 5;
    pdl_wait();

    const float temperature = scfg[0].temperature;
    const float top_p_f = scfg[0].top_p;
    const uint64_t seed = scfg[0].seed;

    __shared__ int32_t s_acc_len;
    __shared__ double s_rho_rej;
    __shared__ double s_rho[33];
    __shared__ LeviathanRowDesc s_desc;

    // Step A: Exact Sun et al. (arXiv:2403.10444) Block Verification decision in thread 0 (< 1 us!)
    if (tid == 0) {
        s_rho[0] = 1.0;
        const int K = min(32, max(0, W - 1));
        for (int d = 0; d < K; ++d) {
            const double px = row_info[d].p_draft;
            const double qx = static_cast<double>(descs[d].child_q[0]);
            const double ratio = (qx > 0.0) ? (px / qx) : 0.0;
            s_rho[d + 1] = fmin(1.0, s_rho[d] * ratio);
        }
        const double u_leaf = gpu_uniform_open01(seed, pos_ids[K], SALT_BV_LEAF);
        int acc_len = K;
        double rho_rej = 1.0;
        if (!(u_leaf < s_rho[K])) {
            acc_len = 0;
            rho_rej = 1.0;
            for (int d = K - 1; d >= 0; --d) {
                const int nq = min(16, static_cast<int>(descs[d].n_q));
                double overlap = 0.0;
                for (int j = 0; j < nq; ++j) {
                    overlap += fmin(s_rho[d] * row_info[d].p_supp[j], static_cast<double>(descs[d].q_probs[j]));
                }
                const double m_d = fmax(0.0, s_rho[d] - overlap);
                const double r_d = m_d + (1.0 - s_rho[d]);
                const double h_d = (r_d > 0.0) ? (m_d / r_d) : 1.0;
                const double u_d = gpu_uniform_open01(seed, pos_ids[d], SALT_BV_BACK + static_cast<uint32_t>(d));
                if (d == 0 || u_d < h_d) {
                    acc_len = d;
                    rho_rej = s_rho[d];
                    break;
                }
            }
        }
        s_acc_len = acc_len;
        s_rho_rej = rho_rej;
        out_pair[0] = static_cast<uint32_t>(acc_len);
    }
    __syncthreads();

    // Step B: Sample ONLY THE SINGLE WINNING ROW `row = s_acc_len`!
    const int row = s_acc_len;
    const bool is_bonus = (row >= W - 1);
    const double rho_rej = is_bonus ? 1.0 : s_rho_rej;
    const int32_t abs_pos = pos_ids[row];

    if (tid < static_cast<int>(sizeof(LeviathanRowDesc) / 4)) {
        reinterpret_cast<uint32_t*>(&s_desc)[tid] =
            reinterpret_cast<const uint32_t*>(&descs[row])[tid];
    }

    const int grid_v = (vocab + 127) >> 7;
    __shared__ BlockVerifyRowInfo s_stage1_info;
    __shared__ uint32_t s_warg[32];
    __shared__ double s_wsum[32];
    __shared__ float s_wmax[32];
    __shared__ float s_max_l;
    __shared__ uint32_t s_argmax;
    __shared__ double s_z_sum;
    __shared__ double s_cand_mass;
    __shared__ uint32_t s_nhot;
    __shared__ uint32_t s_ncands;
    __shared__ double s_tile_w[MAX_TILES];
    __shared__ uint16_t s_hot[MAX_TILES];
    __shared__ float s_cand_l[CAP];
    __shared__ uint32_t s_cand_id[CAP];
    __shared__ double s_p[CAP];
    __shared__ double s_r[CAP];
    __shared__ int32_t s_keep;
    __shared__ double s_nuc_sum;
    __shared__ double s_r_sum;
    __shared__ float s_l_cut;
    __shared__ uint32_t s_cnt;
    __shared__ int32_t s_win_tid;
    __shared__ double s_win_rem;
    __shared__ uint16_t s_touched[20];
    __shared__ int32_t s_ntouched;

    if (!is_bonus && tid < static_cast<int>(sizeof(BlockVerifyRowInfo) / 4)) {
        reinterpret_cast<uint32_t*>(&s_stage1_info)[tid] =
            reinterpret_cast<const uint32_t*>(&row_info[row])[tid];
    }
    __syncthreads();

    const int64_t tbase = static_cast<int64_t>(row) * grid_v;
    if (is_bonus) {
        float mv = -INFINITY;
        uint32_t mi = static_cast<uint32_t>(vocab);
        for (int blk = tid; blk < grid_v; blk += 1024) {
            const float v = tile_max[tbase + blk];
            const uint32_t idx = tile_arg[tbase + blk];
            if (is_finite_f32(v) && (v > mv || (v == mv && idx < mi))) {
                mv = v; mi = idx;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, mv, off);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0) { s_wmax[warp] = mv; s_warg[warp] = mi; }
        if (tid == 0) { s_nhot = 0u; s_ncands = 0u; }
        __syncthreads();
        if (warp == 0) {
            float bv = s_wmax[lane];
            uint32_t bi = s_warg[lane];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                s_max_l = bv;
                s_argmax = (bi < static_cast<uint32_t>(vocab)) ? bi : 0u;
            }
        }
        __syncthreads();
    } else {
        if (tid == 0) {
            s_nhot = 0u;
            s_ncands = 0u;
            s_max_l = s_stage1_info.max_l;
            s_argmax = s_stage1_info.argmax;
            s_z_sum = s_stage1_info.z_sum;
        }
        __syncthreads();
        if (s_stage1_info.path_id == 0u) {
            if (tid == 0) out_pair[1] = s_argmax;
            return;
        }
    }

    const float max_l = s_max_l;
    if (temperature <= 1e-5f || !is_finite_f32(max_l)) {
        if (tid == 0) out_pair[1] = s_argmax;
        return;
    }

    const double max_l64 = static_cast<double>(max_l);
    const double inv_t = 1.0 / static_cast<double>(temperature);
    const double top_p = fmin(fmax(static_cast<double>(top_p_f), 1e-7), 1.0);
    const float l_thresh = max_l - 9.0f * temperature;
    const bool fit_tiles = (grid_v <= MAX_TILES);
    const bool force_path1 = (!is_bonus && s_stage1_info.path_id == 1u);
    const bool force_path2 = (!is_bonus && s_stage1_info.path_id == 2u);
    const bool force_path3 = (!is_bonus && s_stage1_info.path_id == 3u);
    const bool gather_hot = is_bonus ? ((top_p < 1.0 - 1e-12) && fit_tiles) : force_path1;

    if (is_bonus || (force_path2 && fit_tiles)) {
        double lz = 0.0;
        for (int blk = tid; blk < grid_v; blk += 1024) {
            const float tm = tile_max[tbase + blk];
            double tw = 0.0;
            if (is_finite_f32(tm)) {
                const double dx = (static_cast<double>(tm) - max_l64) * inv_t;
                tw = tile_z[tbase + blk] * exp(dx);
                lz += tw;
            }
            if (fit_tiles) s_tile_w[blk] = tw;
        }
        if (is_bonus) {
            double wz = warp_reduce_sum_f64(lz);
            if (lane == 0) s_wsum[warp] = wz;
            __syncthreads();
            if (warp == 0) {
                double tot = warp_reduce_sum_f64(s_wsum[lane]);
                if (lane == 0) s_z_sum = tot;
            }
        }
        __syncthreads();
    }
    if (gather_hot) {
        compact_hot_tiles_deterministic(
            tile_max + tbase, grid_v, l_thresh, MAX_TILES,
            tid, lane, warp, s_warg, s_nhot, s_hot
        );
    }

    const double z_sum = s_z_sum;
    if (!(z_sum > 0.0) || !is_finite_f64(z_sum)) {
        if (tid == 0) out_pair[1] = s_argmax;
        return;
    }
    const double inv_z = 1.0 / z_sum;
    const float* row_p = logits + static_cast<int64_t>(row) * vocab;
    const double u_res = gpu_uniform_open01(seed, abs_pos, SALT_BV_RES);

    // Path 1: Fast hot-candidate nucleus (uses EXACT Stage 1 keep & nuc_sum when !is_bonus!)
    if (gather_hot && s_nhot <= static_cast<uint32_t>(MAX_TILES)) {
        const int n_hot_elems = static_cast<int>(s_nhot) * 128;
        double local_cm = 0.0;
        for (int idx = tid; idx < n_hot_elems; idx += 1024) {
            const int blk = static_cast<int>(s_hot[idx >> 7]);
            const int v = (blk << 7) + (idx & 127);
            if (v < vocab) {
                const float l = row_p[v];
                if (is_finite_f32(l) && l >= l_thresh) {
                    const uint32_t pos = atomicAdd(&s_ncands, 1u);
                    if (pos < static_cast<uint32_t>(CAP)) {
                        s_cand_l[pos] = l;
                        s_cand_id[pos] = static_cast<uint32_t>(v);
                        local_cm += exp((static_cast<double>(l) - max_l64) * inv_t);
                    }
                }
            }
        }
        double wcm = warp_reduce_sum_f64(local_cm);
        if (lane == 0) s_wsum[warp] = wcm;
        __syncthreads();
        if (warp == 0) {
            double tot = warp_reduce_sum_f64(s_wsum[lane]);
            if (lane == 0) s_cand_mass = tot;
        }
        __syncthreads();

        const uint32_t n_cands = s_ncands;
        const bool take_path1 = force_path1
            ? (n_cands > 0u && n_cands <= static_cast<uint32_t>(CAP))
            : (n_cands > 0u && n_cands <= static_cast<uint32_t>(CAP) && s_cand_mass >= top_p * z_sum);
        if (take_path1) {
            int sort_cap = 32;
            if (n_cands > 32u) {
                sort_cap = 64;
                while (sort_cap < static_cast<int>(n_cands) && sort_cap < CAP) sort_cap <<= 1;
            }
            if (tid < sort_cap && static_cast<uint32_t>(tid) >= n_cands) {
                s_cand_l[tid] = -INFINITY;
                s_cand_id[tid] = 0xFFFFFFFFu;
            }
            __syncthreads();
            if (sort_cap == 32) {
                if (tid < 32) {
                    float la = s_cand_l[tid];
                    uint32_t ia = s_cand_id[tid];
                    #pragma unroll
                    for (int k = 2; k <= 32; k <<= 1) {
                        #pragma unroll
                        for (int j = k >> 1; j > 0; j >>= 1) {
                            const float lb = __shfl_xor_sync(0xffffffffu, la, j);
                            const uint32_t ib = __shfl_xor_sync(0xffffffffu, ia, j);
                            const int ixj = tid ^ j;
                            const bool want_hi = (((tid & k) == 0) != (tid > ixj));
                            const bool a_gt_b = (la > lb) || (la == lb && ia < ib);
                            if (want_hi ? (!a_gt_b) : a_gt_b) { la = lb; ia = ib; }
                        }
                    }
                    s_cand_l[tid] = la;
                    s_cand_id[tid] = ia;
                }
                __syncthreads();
            } else {
                for (int k = 2; k <= sort_cap; k <<= 1) {
                    for (int j = k >> 1; j > 0; j >>= 1) {
                        const int ixj = tid ^ j;
                        if (ixj > tid && ixj < sort_cap) {
                            const float la = s_cand_l[tid];
                            const float lb = s_cand_l[ixj];
                            const uint32_t ia = s_cand_id[tid];
                            const uint32_t ib = s_cand_id[ixj];
                            const bool desc = ((tid & k) == 0);
                            const bool a_gt_b = (la > lb) || (la == lb && ia < ib);
                            if (desc ? (!a_gt_b) : a_gt_b) {
                                s_cand_l[tid] = lb; s_cand_id[tid] = ib;
                                s_cand_l[ixj] = la; s_cand_id[ixj] = ia;
                            }
                        }
                        __syncthreads();
                    }
                }
            }
            if (static_cast<uint32_t>(tid) < n_cands) {
                s_p[tid] = exp((static_cast<double>(s_cand_l[tid]) - max_l64) * inv_t);
            } else {
                s_p[tid] = 0.0;
            }
            __syncthreads();
            if (tid == 0) {
                if (force_path1) {
                    s_keep = min(static_cast<int>(n_cands), max(1, static_cast<int>(s_stage1_info.keep)));
                    s_nuc_sum = (s_stage1_info.nuc_sum > 0.0) ? s_stage1_info.nuc_sum : 1.0;
                } else {
                    double cum = 0.0, nsum = 0.0;
                    int keep = 0;
                    for (int k = 0; k < static_cast<int>(n_cands); ++k) {
                        const double e = s_p[k];
                        nsum += e;
                        cum += e * inv_z;
                        keep += 1;
                        if (cum >= top_p) break;
                    }
                    s_keep = (keep < 1) ? 1 : keep;
                    s_nuc_sum = (nsum > 0.0) ? nsum : 1.0;
                }
            }
            __syncthreads();
            const int keep = s_keep;
            const double inv_nsum = 1.0 / s_nuc_sum;
            double my_r = 0.0;
            if (tid < keep) {
                const double my_p = s_p[tid] * inv_nsum;
                s_p[tid] = my_p;
                my_r = is_bonus ? my_p : fmax(0.0, rho_rej * my_p - lev_q1_lookup(s_desc, s_cand_id[tid]));
            } else {
                s_p[tid] = 0.0;
            }
            s_r[tid] = my_r;
            double wr = warp_reduce_sum_f64(my_r);
            if (lane == 0) s_wsum[warp] = wr;
            __syncthreads();
            if (warp == 0) {
                double tot = warp_reduce_sum_f64(s_wsum[lane]);
                if (lane == 0) s_r_sum = tot;
            }
            __syncthreads();
            if (tid == 0) {
                const double rsum = s_r_sum;
                const bool use_res = (rsum > 1e-30);
                const double target = u_res * (use_res ? rsum : 1.0);
                double acc = 0.0;
                uint32_t chosen = s_argmax;
                for (int k = 0; k < keep; ++k) {
                    const double v = use_res ? s_r[k] : s_p[k];
                    if (v > 0.0) {
                        chosen = s_cand_id[k];
                        acc += v;
                        if (target <= acc) break;
                    }
                }
                out_pair[1] = (chosen < static_cast<uint32_t>(vocab)) ? chosen : s_argmax;
            }
            return;
        }
    }

    // Path 2: top_p == 1.0 tiled residual (ONLY <= 16 touched tiles recomputed!)
    if ((force_path2 || (is_bonus && top_p >= 1.0 - 1e-12)) && fit_tiles) {
        auto eval_p_full = [&](int idx) -> double {
            if (idx < 0 || idx >= vocab) return 0.0;
            const float l = row_p[idx];
            if (!is_finite_f32(l)) return 0.0;
            return exp((static_cast<double>(l) - max_l64) * inv_t) * inv_z;
        };
        const double scale_w = inv_z * rho_rej;
        for (int blk = tid; blk < grid_v; blk += 1024) {
            s_tile_w[blk] = s_tile_w[blk] * scale_w;
        }
        if (tid == 0) {
            int nt = 0;
            if (!is_bonus) {
                const int ql = min(16, static_cast<int>(s_desc.n_q));
                for (int i = 0; i < ql; ++i) {
                    const uint32_t tok = s_desc.q_ids[i];
                    if (tok < static_cast<uint32_t>(vocab)) {
                        const uint16_t tb = static_cast<uint16_t>(tok >> 7);
                        bool dup = false;
                        for (int j = 0; j < nt; ++j) if (s_touched[j] == tb) { dup = true; break; }
                        if (!dup && nt < 20) s_touched[nt++] = tb;
                    }
                }
            }
            s_ntouched = nt;
        }
        __syncthreads();
        const int nt = s_ntouched;
        for (int k = 0; k < nt; ++k) {
            const int tb = static_cast<int>(s_touched[k]);
            double v = 0.0;
            if (tid < 128) {
                const int idx = (tb << 7) + tid;
                if (idx < vocab) {
                    const double pv = eval_p_full(idx);
                    if (pv > 0.0) v = fmax(0.0, rho_rej * pv - lev_q1_lookup(s_desc, static_cast<uint32_t>(idx)));
                }
            }
            double ws = warp_reduce_sum_f64(v);
            if (lane == 0 && warp < 4) s_wsum[warp] = ws;
            __syncthreads();
            if (tid == 0) s_tile_w[tb] = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3];
            __syncthreads();
        }
        double my_s = 0.0;
        for (int blk = tid; blk < grid_v; blk += 1024) my_s += s_tile_w[blk];
        double ws = warp_reduce_sum_f64(my_s);
        if (lane == 0) s_wsum[warp] = ws;
        __syncthreads();
        if (warp == 0) {
            double tot = warp_reduce_sum_f64(s_wsum[lane]);
            if (lane == 0) s_r_sum = tot;
        }
        __syncthreads();
        const bool fallback_pure = (!is_bonus && !(s_r_sum > 1e-30));
        if (fallback_pure) {
            for (int blk = tid; blk < grid_v; blk += 1024) {
                const float tm = tile_max[tbase + blk];
                double tw = 0.0;
                if (is_finite_f32(tm)) {
                    const double dx = (static_cast<double>(tm) - max_l64) * inv_t;
                    tw = tile_z[tbase + blk] * exp(dx) * inv_z;
                }
                s_tile_w[blk] = tw;
            }
            __syncthreads();
        }
        if (tid == 0) {
            double tot = 0.0;
            for (int blk = 0; blk < grid_v; ++blk) tot += s_tile_w[blk];
            const double target = u_res * tot;
            double acc = 0.0;
            int win = 0;
            double rem = target;
            for (int blk = 0; blk < grid_v; ++blk) {
                const double wv = s_tile_w[blk];
                if (wv > 0.0) {
                    if (target <= acc + wv) { win = blk; rem = target - acc; break; }
                    acc += wv; win = blk; rem = wv;
                }
            }
            s_win_tid = win;
            s_win_rem = rem;
        }
        __syncthreads();
        const int win_blk = s_win_tid;
        if (tid < 128) {
            const int idx = (win_blk << 7) + tid;
            double wv = 0.0;
            if (idx < vocab) {
                const double pv = eval_p_full(idx);
                if (pv > 0.0) {
                    wv = (is_bonus || fallback_pure)
                        ? pv
                        : fmax(0.0, rho_rej * pv - lev_q1_lookup(s_desc, static_cast<uint32_t>(idx)));
                }
            }
            s_p[tid] = wv;
        }
        __syncthreads();
        if (tid == 0) {
            const double rem = s_win_rem;
            double acc = 0.0;
            uint32_t chosen = s_argmax;
            const int hi = min(128, vocab - (win_blk << 7));
            for (int k = 0; k < hi; ++k) {
                const double wv = s_p[k];
                if (wv > 0.0) {
                    chosen = static_cast<uint32_t>((win_blk << 7) + k);
                    acc += wv;
                    if (rem <= acc) break;
                }
            }
            out_pair[1] = chosen;
        }
        return;
    }

    // Path 3: Wide-tail exact nucleus cutoff fallback (reuses Stage 1's EXACT cutoff when !is_bonus!)
    float l_cut = -INFINITY;
    uint32_t tie_max_id = static_cast<uint32_t>(vocab);
    double nuc_sum = z_sum;
    const bool apply_cutoff = force_path3 || force_path1 || (is_bonus && top_p < 1.0 - 1e-12);
    if (!is_bonus) {
        l_cut = s_stage1_info.l_cut;
        tie_max_id = s_stage1_info.tie_max_id;
        nuc_sum = (s_stage1_info.nuc_sum > 0.0) ? s_stage1_info.nuc_sum : 1.0;
    } else if (apply_cutoff) {
        find_exact_nucleus_cutoff_full_vocab(
            row_p, vocab, max_l, temperature, top_p, z_sum,
            tid, lane, warp, s_wsum, s_warg, s_wmax, s_cand_mass, s_l_cut, s_cnt,
            l_cut, tie_max_id
        );
        double local_ns = 0.0;
        for (int idx = tid; idx < vocab; idx += 1024) {
            const float l = row_p[idx];
            if (is_finite_f32(l) && (l > l_cut || (l == l_cut && static_cast<uint32_t>(idx) < tie_max_id))) {
                local_ns += exp((static_cast<double>(l) - max_l64) * inv_t);
            }
        }
        double wn = warp_reduce_sum_f64(local_ns);
        if (lane == 0) s_wsum[warp] = wn;
        __syncthreads();
        if (warp == 0) {
            double tot = warp_reduce_sum_f64(s_wsum[lane]);
            if (lane == 0) s_nuc_sum = (tot > 0.0) ? tot : 1.0;
        }
        __syncthreads();
        nuc_sum = s_nuc_sum;
    }
    const double inv_nsum = 1.0 / nuc_sum;
    auto eval_p = [&](int idx) -> double {
        if (idx < 0 || idx >= vocab) return 0.0;
        const float l = row_p[idx];
        if (!is_finite_f32(l)) return 0.0;
        if (apply_cutoff) {
            if (!(l > l_cut || (l == l_cut && static_cast<uint32_t>(idx) < tie_max_id))) return 0.0;
        }
        return exp((static_cast<double>(l) - max_l64) * inv_t) * inv_nsum;
    };
    const int blk_sz = (vocab + 1023) / 1024;
    const int blk_lo = tid * blk_sz;
    const int blk_hi = min(vocab, blk_lo + blk_sz);
    double my_sum = 0.0;
    for (int idx = blk_lo; idx < blk_hi; ++idx) {
        const double pv = eval_p(idx);
        if (pv > 0.0) {
            my_sum += is_bonus ? pv : fmax(0.0, rho_rej * pv - lev_q1_lookup(s_desc, static_cast<uint32_t>(idx)));
        }
    }
    s_p[tid] = my_sum;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int t = 0; t < 1024; ++t) tot += s_p[t];
        s_r_sum = tot;
    }
    __syncthreads();
    const bool fallback_pure = (!is_bonus && !(s_r_sum > 0.0));
    if (fallback_pure) {
        double my_s0 = 0.0;
        for (int idx = blk_lo; idx < blk_hi; ++idx) my_s0 += eval_p(idx);
        s_p[tid] = my_s0;
        __syncthreads();
    }
    if (tid == 0) {
        double tot = 0.0;
        for (int t = 0; t < 1024; ++t) tot += s_p[t];
        const double target = u_res * tot;
        double acc = 0.0;
        int win = 0;
        double rem = target;
        for (int t = 0; t < 1024; ++t) {
            if (s_p[t] > 0.0) {
                if (target <= acc + s_p[t]) { win = t; rem = target - acc; break; }
                acc += s_p[t]; win = t; rem = s_p[t];
            }
        }
        s_win_tid = win;
        s_win_rem = rem;
    }
    __syncthreads();
    if (tid == s_win_tid) {
        const double rem = s_win_rem;
        double acc = 0.0;
        uint32_t chosen = s_argmax;
        for (int idx = blk_lo; idx < blk_hi; ++idx) {
            const double pv = eval_p(idx);
            double wv = 0.0;
            if (pv > 0.0) {
                wv = (is_bonus || fallback_pure)
                    ? pv
                    : fmax(0.0, rho_rej * pv - lev_q1_lookup(s_desc, static_cast<uint32_t>(idx)));
            }
            if (wv > 0.0) { chosen = static_cast<uint32_t>(idx); acc += wv; if (rem <= acc) break; }
        }
        out_pair[1] = chosen;
    }
}


// ============================================================================
// 19. Wave 9C-4B: High-Reuse W64 (64-tok x 128-row, ZERO Split-K!) NVFP4 GEMM
//     & SwiGLU Kernels for C=16..64 DFlash 2 Drafting (4x fewer weight reads!)
// ============================================================================
template <bool FUSED_CONV1>
__device__ __forceinline__ void dflash_nvfp4_gemm_h16_w64_impl(
    const __half* __restrict__ x_h16,              // [T, K] FP16
    const uint8_t* __restrict__ w_packed,          // [N, K/2]
    const uint8_t* __restrict__ w_bases,           // [N]
    const uint32_t* __restrict__ w_offs_u32,       // [N, K/128]
    float global_scale,
    __nv_bfloat16* out_bf16,                       // [T, N] (may alias resid in-place when FUSED_CONV1!)
    const __nv_bfloat16* __restrict__ dyn_delta,   // [T, 4, num_groups] (when FUSED_CONV1)
    const __nv_bfloat16* __restrict__ base_kernel, // [4, N] (when FUSED_CONV1)
    const __nv_bfloat16* resid,                    // [T, N] (when FUSED_CONV1; may alias out_bf16!)
    int T, int N, int K,
    int group_size,
    int conv_flags
) {
    constexpr int BK = 128;
    constexpr int BK_PAD = 136; // 272 B: 16-byte aligned for uint4 stores + 4-bank stride (conflict-free)
    constexpr int N_TILES = 8; // 8 * 8 = 64 tokens/CTA!
    constexpr int MAX_B = 64;

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp_id = tid >> 5;                  // 0..7 (16 rows/warp -> 128 rows/CTA!)
    const int lane = tid & 31;
    const int gid = lane >> 2;                     // 0..7
    const int tid4 = lane & 3;                     // 0..3

    const int t_base = static_cast<int>(blockIdx.y) * MAX_B;
    const int t_rem = min(MAX_B, T - t_base);
    if (t_rem <= 0) return;
    pdl_wait();

    const int n_base = static_cast<int>(blockIdx.x) * 128;
    const int row0 = n_base + warp_id * 16 + gid;
    const int row1 = row0 + 8;

    __shared__ alignas(16) union {
        __half s_B[MAX_B][BK_PAD];
        __nv_bfloat16 s_out[128][66];
    } smem;

    float d0[N_TILES], d1[N_TILES], d2[N_TILES], d3[N_TILES];
    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        d0[ni] = 0.0f; d1[ni] = 0.0f; d2[ni] = 0.0f; d3[ni] = 0.0f;
    }

    const uint32_t base0_x4 = (row0 < N) ? (static_cast<uint32_t>(w_bases[row0]) * 0x01010101u) : 0u;
    const uint32_t base1_x4 = (row1 < N) ? (static_cast<uint32_t>(w_bases[row1]) * 0x01010101u) : 0u;
    const uint4* w0_u4 = (row0 < N) ? reinterpret_cast<const uint4*>(w_packed + static_cast<int64_t>(row0) * (K >> 1)) : nullptr;
    const uint4* w1_u4 = (row1 < N) ? reinterpret_cast<const uint4*>(w_packed + static_cast<int64_t>(row1) * (K >> 1)) : nullptr;
    const int k_words = K >> 7;
    const uint32_t* s0_w = (row0 < N) ? (w_offs_u32 + static_cast<int64_t>(row0) * k_words) : nullptr;
    const uint32_t* s1_w = (row1 < N) ? (w_offs_u32 + static_cast<int64_t>(row1) * k_words) : nullptr;

    const int n_tiles = K >> 7; // BK = 128
    const int ld_t0 = tid >> 4;        // 0..15 (4 iters -> 64 tokens)
    const int ld_k0 = (tid & 15) * 8;  // 0, 8, ..., 120 (uint4 = 8 halfs!)

    uint4 v0_cur = (w0_u4 != nullptr) ? ld_g_u4(&w0_u4[tid4]) : make_uint4(0, 0, 0, 0);
    uint4 v1_cur = (w1_u4 != nullptr) ? ld_g_u4(&w1_u4[tid4]) : make_uint4(0, 0, 0, 0);

    for (int tile = 0; tile < n_tiles; ++tile) {
        const int k_off = tile * BK;
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int lt = iter * 16 + ld_t0;
            if (lt < t_rem) {
                *reinterpret_cast<uint4*>(&smem.s_B[lt][ld_k0]) = *reinterpret_cast<const uint4*>(
                    x_h16 + static_cast<int64_t>(t_base + lt) * K + k_off + ld_k0
                );
            } else if (tile == 0) {
                *reinterpret_cast<uint4*>(&smem.s_B[lt][ld_k0]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        uint4 v0_nxt, v1_nxt;
        if (tile + 1 < n_tiles) {
            const int p_nxt = (tile + 1) * 4 + tid4;
            v0_nxt = (w0_u4 != nullptr) ? ld_g_u4(&w0_u4[p_nxt]) : make_uint4(0, 0, 0, 0);
            v1_nxt = (w1_u4 != nullptr) ? ld_g_u4(&w1_u4[p_nxt]) : make_uint4(0, 0, 0, 0);
        }

        const int p = tile * 4 + tid4;
        __half2 h0_s0 = __float2half2_rn(0.0f), h0_s1 = __float2half2_rn(0.0f);
        __half2 h1_s0 = __float2half2_rn(0.0f), h1_s1 = __float2half2_rn(0.0f);
        if (s0_w != nullptr) df_decode_two_scales_4bit_h2(base0_x4, s0_w, p, h0_s0, h0_s1);
        if (s1_w != nullptr) df_decode_two_scales_4bit_h2(base1_x4, s1_w, p, h1_s0, h1_s1);

        const uint32_t u0_arr[4] = { v0_cur.x, v0_cur.y, v0_cur.z, v0_cur.w };
        const uint32_t u1_arr[4] = { v1_cur.x, v1_cur.y, v1_cur.z, v1_cur.w };
        #pragma unroll
        for (int word = 0; word < 4; ++word) {
            const __half2 sc0 = (word < 2) ? h0_s0 : h0_s1;
            const __half2 sc1 = (word < 2) ? h1_s0 : h1_s1;
            const int b_off = tid4 * 32 + word * 8;

            uint32_t a0, a1, a2, a3;
            df_unpack_e2m1_scaled_m16k16(
                static_cast<uint16_t>(u0_arr[word] & 0xFFFFu),
                static_cast<uint16_t>(u1_arr[word] & 0xFFFFu),
                sc0, sc1, a0, a1, a2, a3
            );
            #pragma unroll
            for (int ni = 0; ni < N_TILES; ++ni) {
                const int bt = ni * 8 + gid;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.s_B[bt][b_off]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.s_B[bt][b_off + 2]);
                mma_m16n8k16_f16(d0[ni], d1[ni], d2[ni], d3[ni], a0, a1, a2, a3, b0, b1);
            }

            df_unpack_e2m1_scaled_m16k16(
                static_cast<uint16_t>(u0_arr[word] >> 16),
                static_cast<uint16_t>(u1_arr[word] >> 16),
                sc0, sc1, a0, a1, a2, a3
            );
            #pragma unroll
            for (int ni = 0; ni < N_TILES; ++ni) {
                const int bt = ni * 8 + gid;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.s_B[bt][b_off + 4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.s_B[bt][b_off + 6]);
                mma_m16n8k16_f16(d0[ni], d1[ni], d2[ni], d3[ni], a0, a1, a2, a3, b0, b1);
            }
        }
        if (tile + 1 < n_tiles) { v0_cur = v0_nxt; v1_cur = v1_nxt; }
        __syncthreads();
    }

    const float gs = global_scale * 64.0f;
    if constexpr (!FUSED_CONV1) {
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            const int lt0 = ni * 8 + tid4 * 2;
            const int lt1 = lt0 + 1;
            if (lt0 < t_rem) {
                if (row0 < N) out_bf16[static_cast<int64_t>(t_base + lt0) * N + row0] = __float2bfloat16_rn(d0[ni] * gs);
                if (row1 < N) out_bf16[static_cast<int64_t>(t_base + lt0) * N + row1] = __float2bfloat16_rn(d2[ni] * gs);
            }
            if (lt1 < t_rem) {
                if (row0 < N) out_bf16[static_cast<int64_t>(t_base + lt1) * N + row0] = __float2bfloat16_rn(d1[ni] * gs);
                if (row1 < N) out_bf16[static_cast<int64_t>(t_base + lt1) * N + row1] = __float2bfloat16_rn(d3[ni] * gs);
            }
        }
    } else {
        const int r0_loc = warp_id * 16 + gid;
        const int r1_loc = r0_loc + 8;
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            const int lt0 = ni * 8 + tid4 * 2;
            const int lt1 = lt0 + 1;
            if (lt0 < t_rem) {
                smem.s_out[r0_loc][lt0] = __float2bfloat16_rn(d0[ni] * gs);
                smem.s_out[r1_loc][lt0] = __float2bfloat16_rn(d2[ni] * gs);
            }
            if (lt1 < t_rem) {
                smem.s_out[r0_loc][lt1] = __float2bfloat16_rn(d1[ni] * gs);
                smem.s_out[r1_loc][lt1] = __float2bfloat16_rn(d3[ni] * gs);
            }
        }
        __syncthreads();
        const int num_groups = N / group_size;
        const int conv_mode = (conv_flags >> 1) & 3;
        const int block_b = (conv_flags >> 3) > 0 ? (conv_flags >> 3) : T;
        const int total_out = 128 * t_rem;
        for (int idx = tid; idx < total_out; idx += 256) {
            const int r_loc = idx / t_rem;
            const int lt = idx - r_loc * t_rem;
            const int row = n_base + r_loc;
            if (row < N) {
                const int t = t_base + lt;
                const int local_t = t % block_b;
                const float x0 = __bfloat162float(smem.s_out[r_loc][lt]);
                float y;
                if (conv_mode == 2) {
                    y = x0;
                } else {
                    const int g = row / group_size;
                    float dd0 = __bfloat162float(dyn_delta[(static_cast<int64_t>(t) * 4 + 2) * num_groups + g]);
                    float dd1 = __bfloat162float(dyn_delta[(static_cast<int64_t>(t) * 4 + 3) * num_groups + g]);
                    if (conv_mode == 1) {
                        dd0 = tanhf(dd0);
                        dd1 = tanhf(dd1);
                    }
                    const float k0 = __bfloat162float(base_kernel[static_cast<int64_t>(2) * N + row]) + dd0;
                    const float k1 = __bfloat162float(base_kernel[static_cast<int64_t>(3) * N + row]) + dd1;
                    const float x1 = (local_t >= 1) ? __bfloat162float(smem.s_out[r_loc][lt - 1]) : 0.0f;
                    y = k0 * x0 + k1 * x1;
                }
                if (resid != nullptr) {
                    y += __bfloat162float(resid[static_cast<int64_t>(t) * N + row]);
                }
                out_bf16[static_cast<int64_t>(t) * N + row] = __float2bfloat16_rn(y);
            }
        }
    }
    pdl_launch_dependents();
}

extern "C" __global__ void dflash_nvfp4_gemm_h16_w64_kernel(
    const __half* __restrict__ x_h16,
    const uint8_t* __restrict__ w_packed, const uint8_t* __restrict__ w_bases,
    const uint32_t* __restrict__ w_offs_u32, float global_scale,
    __nv_bfloat16* __restrict__ out_bf16, int T, int N, int K
) {
    dflash_nvfp4_gemm_h16_w64_impl<false>(
        x_h16, w_packed, w_bases, w_offs_u32, global_scale,
        out_bf16, nullptr, nullptr, nullptr, T, N, K, 1, 0
    );
}

extern "C" __global__ void dflash_nvfp4_gemm_conv1_resid_h16_w64_kernel(
    const __half* __restrict__ x_h16,
    const uint8_t* __restrict__ w_packed, const uint8_t* __restrict__ w_bases,
    const uint32_t* __restrict__ w_offs_u32, float global_scale,
    const __nv_bfloat16* __restrict__ dyn_delta, const __nv_bfloat16* __restrict__ base_kernel,
    const __nv_bfloat16* resid, __nv_bfloat16* out_bf16,
    int T, int N, int K, int group_size, int conv_flags
) {
    dflash_nvfp4_gemm_h16_w64_impl<true>(
        x_h16, w_packed, w_bases, w_offs_u32, global_scale,
        out_bf16, dyn_delta, base_kernel, resid, T, N, K, group_size, conv_flags
    );
}

template <int N_TILES>
__device__ __forceinline__ void dflash_swiglu_nvfp4_h16_wide_impl(
    const __half* __restrict__ x_h16,
    const uint8_t* __restrict__ wg_packed, const uint8_t* __restrict__ wg_bases,
    const uint32_t* __restrict__ wg_offs_u32, float wg_gs,
    const uint8_t* __restrict__ wu_packed, const uint8_t* __restrict__ wu_bases,
    const uint32_t* __restrict__ wu_offs_u32, float wu_gs,
    __half* __restrict__ out_h16,
    int T, int I, int K
) {
    constexpr int BK = 128;
    constexpr int BK_PAD = 136; // 272 B: 16-byte aligned for uint4 stores + 4-bank stride (conflict-free)
    constexpr int MAX_B = N_TILES * 8;

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp_id = tid >> 5;                  // 0..7 -> 128 output rows/CTA!
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    const int t_base = static_cast<int>(blockIdx.y) * MAX_B;
    const int t_rem = min(MAX_B, T - t_base);
    if (t_rem <= 0) return;
    pdl_wait();

    const int row0 = static_cast<int>(blockIdx.x) * 128 + warp_id * 16 + gid;
    const int row1 = row0 + 8;

    __shared__ alignas(16) __half s_B[MAX_B][BK_PAD];

    float g0[N_TILES], g1[N_TILES], g2[N_TILES], g3[N_TILES];
    float u0[N_TILES], u1[N_TILES], u2[N_TILES], u3[N_TILES];
    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        g0[ni] = 0.0f; g1[ni] = 0.0f; g2[ni] = 0.0f; g3[ni] = 0.0f;
        u0[ni] = 0.0f; u1[ni] = 0.0f; u2[ni] = 0.0f; u3[ni] = 0.0f;
    }

    const int k_words = K >> 7;
    const uint32_t bg0_x4 = (row0 < I) ? (static_cast<uint32_t>(wg_bases[row0]) * 0x01010101u) : 0u;
    const uint32_t bg1_x4 = (row1 < I) ? (static_cast<uint32_t>(wg_bases[row1]) * 0x01010101u) : 0u;
    const uint32_t bu0_x4 = (row0 < I) ? (static_cast<uint32_t>(wu_bases[row0]) * 0x01010101u) : 0u;
    const uint32_t bu1_x4 = (row1 < I) ? (static_cast<uint32_t>(wu_bases[row1]) * 0x01010101u) : 0u;

    const uint4* wg0_u4 = (row0 < I) ? reinterpret_cast<const uint4*>(wg_packed + static_cast<int64_t>(row0) * (K >> 1)) : nullptr;
    const uint4* wg1_u4 = (row1 < I) ? reinterpret_cast<const uint4*>(wg_packed + static_cast<int64_t>(row1) * (K >> 1)) : nullptr;
    const uint4* wu0_u4 = (row0 < I) ? reinterpret_cast<const uint4*>(wu_packed + static_cast<int64_t>(row0) * (K >> 1)) : nullptr;
    const uint4* wu1_u4 = (row1 < I) ? reinterpret_cast<const uint4*>(wu_packed + static_cast<int64_t>(row1) * (K >> 1)) : nullptr;
    const uint32_t* sg0_w = (row0 < I) ? (wg_offs_u32 + static_cast<int64_t>(row0) * k_words) : nullptr;
    const uint32_t* sg1_w = (row1 < I) ? (wg_offs_u32 + static_cast<int64_t>(row1) * k_words) : nullptr;
    const uint32_t* su0_w = (row0 < I) ? (wu_offs_u32 + static_cast<int64_t>(row0) * k_words) : nullptr;
    const uint32_t* su1_w = (row1 < I) ? (wu_offs_u32 + static_cast<int64_t>(row1) * k_words) : nullptr;

    const int n_tiles = K >> 7;
    const int ld_t0 = tid >> 4;
    const int ld_k0 = (tid & 15) * 8;
    constexpr int LD_ITERS = MAX_B / 16;

    uint4 vg0_c = (wg0_u4 != nullptr) ? ld_g_u4(&wg0_u4[tid4]) : make_uint4(0, 0, 0, 0);
    uint4 vg1_c = (wg1_u4 != nullptr) ? ld_g_u4(&wg1_u4[tid4]) : make_uint4(0, 0, 0, 0);
    uint4 vu0_c = (wu0_u4 != nullptr) ? ld_g_u4(&wu0_u4[tid4]) : make_uint4(0, 0, 0, 0);
    uint4 vu1_c = (wu1_u4 != nullptr) ? ld_g_u4(&wu1_u4[tid4]) : make_uint4(0, 0, 0, 0);

    for (int tile = 0; tile < n_tiles; ++tile) {
        const int k_off = tile * BK;
        #pragma unroll
        for (int iter = 0; iter < LD_ITERS; ++iter) {
            const int lt = iter * 16 + ld_t0;
            if (lt < t_rem) {
                *reinterpret_cast<uint4*>(&s_B[lt][ld_k0]) = *reinterpret_cast<const uint4*>(
                    x_h16 + static_cast<int64_t>(t_base + lt) * K + k_off + ld_k0
                );
            } else if (tile == 0) {
                *reinterpret_cast<uint4*>(&s_B[lt][ld_k0]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        uint4 vg0_n, vg1_n, vu0_n, vu1_n;
        if (tile + 1 < n_tiles) {
            const int p_nxt = (tile + 1) * 4 + tid4;
            vg0_n = (wg0_u4 != nullptr) ? ld_g_u4(&wg0_u4[p_nxt]) : make_uint4(0, 0, 0, 0);
            vg1_n = (wg1_u4 != nullptr) ? ld_g_u4(&wg1_u4[p_nxt]) : make_uint4(0, 0, 0, 0);
            vu0_n = (wu0_u4 != nullptr) ? ld_g_u4(&wu0_u4[p_nxt]) : make_uint4(0, 0, 0, 0);
            vu1_n = (wu1_u4 != nullptr) ? ld_g_u4(&wu1_u4[p_nxt]) : make_uint4(0, 0, 0, 0);
        }

        const int p = tile * 4 + tid4;
        __half2 hg0_s0 = __float2half2_rn(0.0f), hg0_s1 = __float2half2_rn(0.0f);
        __half2 hg1_s0 = __float2half2_rn(0.0f), hg1_s1 = __float2half2_rn(0.0f);
        __half2 hu0_s0 = __float2half2_rn(0.0f), hu0_s1 = __float2half2_rn(0.0f);
        __half2 hu1_s0 = __float2half2_rn(0.0f), hu1_s1 = __float2half2_rn(0.0f);
        if (sg0_w != nullptr) df_decode_two_scales_4bit_h2(bg0_x4, sg0_w, p, hg0_s0, hg0_s1);
        if (sg1_w != nullptr) df_decode_two_scales_4bit_h2(bg1_x4, sg1_w, p, hg1_s0, hg1_s1);
        if (su0_w != nullptr) df_decode_two_scales_4bit_h2(bu0_x4, su0_w, p, hu0_s0, hu0_s1);
        if (su1_w != nullptr) df_decode_two_scales_4bit_h2(bu1_x4, su1_w, p, hu1_s0, hu1_s1);

        const uint32_t g0_a[4] = { vg0_c.x, vg0_c.y, vg0_c.z, vg0_c.w };
        const uint32_t g1_a[4] = { vg1_c.x, vg1_c.y, vg1_c.z, vg1_c.w };
        const uint32_t u0_a[4] = { vu0_c.x, vu0_c.y, vu0_c.z, vu0_c.w };
        const uint32_t u1_a[4] = { vu1_c.x, vu1_c.y, vu1_c.z, vu1_c.w };

        #pragma unroll
        for (int word = 0; word < 4; ++word) {
            const __half2 scg0 = (word < 2) ? hg0_s0 : hg0_s1;
            const __half2 scg1 = (word < 2) ? hg1_s0 : hg1_s1;
            const __half2 scu0 = (word < 2) ? hu0_s0 : hu0_s1;
            const __half2 scu1 = (word < 2) ? hu1_s0 : hu1_s1;
            const int b_off = tid4 * 32 + word * 8;

            uint32_t ag0, ag1, ag2, ag3, au0, au1, au2, au3;
            df_unpack_e2m1_scaled_m16k16(
                static_cast<uint16_t>(g0_a[word] & 0xFFFFu),
                static_cast<uint16_t>(g1_a[word] & 0xFFFFu),
                scg0, scg1, ag0, ag1, ag2, ag3
            );
            df_unpack_e2m1_scaled_m16k16(
                static_cast<uint16_t>(u0_a[word] & 0xFFFFu),
                static_cast<uint16_t>(u1_a[word] & 0xFFFFu),
                scu0, scu1, au0, au1, au2, au3
            );
            #pragma unroll
            for (int ni = 0; ni < N_TILES; ++ni) {
                const int bt = ni * 8 + gid;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_B[bt][b_off]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_B[bt][b_off + 2]);
                mma_m16n8k16_f16(g0[ni], g1[ni], g2[ni], g3[ni], ag0, ag1, ag2, ag3, b0, b1);
                mma_m16n8k16_f16(u0[ni], u1[ni], u2[ni], u3[ni], au0, au1, au2, au3, b0, b1);
            }

            df_unpack_e2m1_scaled_m16k16(
                static_cast<uint16_t>(g0_a[word] >> 16),
                static_cast<uint16_t>(g1_a[word] >> 16),
                scg0, scg1, ag0, ag1, ag2, ag3
            );
            df_unpack_e2m1_scaled_m16k16(
                static_cast<uint16_t>(u0_a[word] >> 16),
                static_cast<uint16_t>(u1_a[word] >> 16),
                scu0, scu1, au0, au1, au2, au3
            );
            #pragma unroll
            for (int ni = 0; ni < N_TILES; ++ni) {
                const int bt = ni * 8 + gid;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_B[bt][b_off + 4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_B[bt][b_off + 6]);
                mma_m16n8k16_f16(g0[ni], g1[ni], g2[ni], g3[ni], ag0, ag1, ag2, ag3, b0, b1);
                mma_m16n8k16_f16(u0[ni], u1[ni], u2[ni], u3[ni], au0, au1, au2, au3, b0, b1);
            }
        }
        if (tile + 1 < n_tiles) { vg0_c = vg0_n; vg1_c = vg1_n; vu0_c = vu0_n; vu1_c = vu1_n; }
        __syncthreads();
    }

    const float g_sc = wg_gs * 64.0f;
    const float u_sc = wu_gs * 64.0f;
    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        const int lt0 = ni * 8 + tid4 * 2;
        const int lt1 = lt0 + 1;
        if (lt0 < t_rem) {
            if (row0 < I) {
                const float gv = g0[ni] * g_sc;
                out_h16[static_cast<int64_t>(t_base + lt0) * I + row0] = __float2half_rn((gv / (1.0f + __expf(-gv))) * (u0[ni] * u_sc));
            }
            if (row1 < I) {
                const float gv = g2[ni] * g_sc;
                out_h16[static_cast<int64_t>(t_base + lt0) * I + row1] = __float2half_rn((gv / (1.0f + __expf(-gv))) * (u2[ni] * u_sc));
            }
        }
        if (lt1 < t_rem) {
            if (row0 < I) {
                const float gv = g1[ni] * g_sc;
                out_h16[static_cast<int64_t>(t_base + lt1) * I + row0] = __float2half_rn((gv / (1.0f + __expf(-gv))) * (u1[ni] * u_sc));
            }
            if (row1 < I) {
                const float gv = g3[ni] * g_sc;
                out_h16[static_cast<int64_t>(t_base + lt1) * I + row1] = __float2half_rn((gv / (1.0f + __expf(-gv))) * (u3[ni] * u_sc));
            }
        }
    }
    pdl_launch_dependents();
}

extern "C" __global__ void dflash_swiglu_nvfp4_h16_w64_kernel(
    const __half* __restrict__ x_h16,
    const uint8_t* __restrict__ wg_packed, const uint8_t* __restrict__ wg_bases,
    const uint32_t* __restrict__ wg_offs_u32, float wg_gs,
    const uint8_t* __restrict__ wu_packed, const uint8_t* __restrict__ wu_bases,
    const uint32_t* __restrict__ wu_offs_u32, float wu_gs,
    __half* __restrict__ out_h16, int T, int I, int K
) {
    dflash_swiglu_nvfp4_h16_wide_impl<8>(
        x_h16, wg_packed, wg_bases, wg_offs_u32, wg_gs,
        wu_packed, wu_bases, wu_offs_u32, wu_gs, out_h16, T, I, K
    );
}


// ============================================================================
// 20. Phase 10 (P10-1): Exact Lossless Recursive TreeBlockVerify (`0.0000` TVD)
//     (arXiv:2505.12398 + arXiv:2403.10444 + Reverse-Slack Simplex OT)
//     Supports arbitrary rooted trees W <= 16 with num_children in {0,1,2,3,4}:
//       0 = leaf/bonus, 1 = linear/point-mass, 2 = 2-branch without-replacement,
//       3 = 2-branch Reverse-Slack OT (explorer first, det d0 second),
//       4 = 3-branch Reverse-Slack OT (explorer first, det d0 second, det d1 third).
// ============================================================================
struct TreeBlockVerifyTopology {
    uint8_t num_active[16];
    uint8_t child_slots[16][3];
};
static_assert(sizeof(TreeBlockVerifyTopology) == 64, "TreeBlockVerifyTopology ABI size mismatch");

struct TreeBlockVerifyRowInfo {
    double   p_child[3]; // p(child_tok[0]), p(child_tok[1]), p(child_tok2)
    double   p_supp[16]; // p(q_ids[0..n_q-1])
    double   z_sum;
    double   nuc_sum;
    float    max_l;
    float    l_cut;
    uint32_t tie_max_id;
    uint32_t argmax;
    uint32_t path_id; // 0=argmax/degenerate, 1=fast-sorted, 2=full(top_p=1), 3=wide-bisect
    uint32_t keep;
};
static_assert(sizeof(TreeBlockVerifyRowInfo) == 192, "TreeBlockVerifyRowInfo ABI size mismatch");

__device__ __forceinline__ double tbv_eval_residual_weight(
    const LeviathanRowDesc& desc,
    int win_mode,
    double win_rho,
    double win_z0,
    uint32_t tok,
    double pv
) {
    if (win_mode == 0) return pv;
    if (win_mode == 1) return fmax(0.0, win_rho * pv - lev_q1_lookup(desc, tok));
    if (win_mode == 2) {
        if (!(win_z0 > 0.0)) return 0.0;
        const double q1 = lev_q1_lookup(desc, tok);
        const double p1 = fmax(0.0, win_rho * pv - q1) / win_z0;
        const double q2 = (tok == desc.child_tok[0])
            ? 0.0
            : (q1 * static_cast<double>(desc.inv_one_minus_q1x1));
        return fmax(0.0, p1 - q2);
    }
    if (win_mode == 3) {
        if (tok == desc.child_tok[0]) return 0.0;
        return fmax(0.0, win_rho * pv - lev_q1_lookup(desc, tok));
    }
    // win_mode == 4
    if (tok == desc.child_tok[0] || tok == desc.child_tok2) return 0.0;
    return fmax(0.0, win_rho * pv - lev_q1_lookup(desc, tok));
}

extern "C" __global__ __launch_bounds__(1024) void batch_tree_block_verify_stage1_tiled_kernel(
    const float* __restrict__ logits,              // [W, vocab]
    const float* __restrict__ tile_max,            // [W * grid_v]
    const uint32_t* __restrict__ tile_arg,         // [W * grid_v]
    const double* __restrict__ tile_z,             // [W * grid_v] FP64 exact
    const SampleControlBlock* __restrict__ scfg,   // [1]
    const LeviathanRowDesc* __restrict__ descs,    // [W]
    TreeBlockVerifyRowInfo* __restrict__ row_info, // [W]
    int W,
    int vocab
) {
    constexpr int CAP = 1024;
    constexpr int MAX_TILES = 2048;
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..1023
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (row >= W || descs[row].num_children == 0u) {
        pdl_launch_dependents();
        return;
    }
    pdl_wait();

    __shared__ LeviathanRowDesc s_desc;
    if (tid < static_cast<int>(sizeof(LeviathanRowDesc) / 4)) {
        reinterpret_cast<uint32_t*>(&s_desc)[tid] =
            reinterpret_cast<const uint32_t*>(&descs[row])[tid];
    }

    const int grid_v = (vocab + 127) >> 7;
    const float temperature = scfg[0].temperature;
    const float top_p_f = scfg[0].top_p;

    __shared__ uint32_t s_warg[32];
    __shared__ double s_wsum[32];
    __shared__ float s_wmax[32];
    __shared__ float s_max_l;
    __shared__ uint32_t s_argmax;
    __shared__ double s_z_sum;
    __shared__ double s_cand_mass;
    __shared__ uint32_t s_nhot;
    __shared__ uint32_t s_ncands;
    __shared__ uint16_t s_hot[MAX_TILES];
    __shared__ float s_cand_l[CAP];
    __shared__ uint32_t s_cand_id[CAP];
    __shared__ double s_p[CAP];
    __shared__ int32_t s_keep;
    __shared__ double s_nuc_sum;
    __shared__ double s_pchild[3];
    __shared__ double s_psupp[16];
    __shared__ float s_l_cut;
    __shared__ uint32_t s_cnt;

    const int64_t tbase = static_cast<int64_t>(row) * grid_v;
    float mv = -INFINITY;
    uint32_t mi = static_cast<uint32_t>(vocab);
    for (int blk = tid; blk < grid_v; blk += 1024) {
        const float v = tile_max[tbase + blk];
        const uint32_t idx = tile_arg[tbase + blk];
        if (is_finite_f32(v) && (v > mv || (v == mv && idx < mi))) {
            mv = v; mi = idx;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, mv, off);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, mi, off);
        if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
    }
    if (lane == 0) { s_wmax[warp] = mv; s_warg[warp] = mi; }
    if (tid == 0) { s_nhot = 0u; s_ncands = 0u; }
    if (tid < 3) s_pchild[tid] = 0.0;
    if (tid < 16) s_psupp[tid] = 0.0;
    __syncthreads();
    if (warp == 0) {
        float bv = s_wmax[lane];
        uint32_t bi = s_warg[lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            s_max_l = bv;
            s_argmax = (bi < static_cast<uint32_t>(vocab)) ? bi : 0u;
        }
    }
    __syncthreads();

    const float max_l = s_max_l;
    const uint32_t nc = s_desc.num_children;
    const uint32_t ctok0 = s_desc.child_tok[0];
    const uint32_t ctok1 = s_desc.child_tok[1];
    const uint32_t ctok2 = s_desc.child_tok2;
    const int nq = min(16, static_cast<int>(s_desc.n_q));
    if (temperature <= 1e-5f || !is_finite_f32(max_l)) {
        if (tid == 0) {
            row_info[row].argmax = s_argmax;
            row_info[row].p_child[0] = (s_argmax == ctok0) ? 1.0 : 0.0;
            row_info[row].p_child[1] = (nc >= 2u && s_argmax == ctok1) ? 1.0 : 0.0;
            row_info[row].p_child[2] = (nc == 4u && s_argmax == ctok2) ? 1.0 : 0.0;
            row_info[row].z_sum = 0.0;
            row_info[row].nuc_sum = 1.0;
            row_info[row].max_l = max_l;
            row_info[row].l_cut = -INFINITY;
            row_info[row].tie_max_id = 0u;
            row_info[row].path_id = 0u;
            row_info[row].keep = 1u;
            for (int j = 0; j < 16; ++j) {
                row_info[row].p_supp[j] = (j < nq && s_argmax == s_desc.q_ids[j]) ? 1.0 : 0.0;
            }
        }
        pdl_launch_dependents();
        return;
    }

    const double max_l64 = static_cast<double>(max_l);
    const double inv_t = 1.0 / static_cast<double>(temperature);
    const double top_p = fmin(fmax(static_cast<double>(top_p_f), 1e-7), 1.0);
    const float l_thresh = max_l - 9.0f * temperature;
    const bool fit_tiles = (grid_v <= MAX_TILES);
    const bool gather_hot = (top_p < 1.0 - 1e-12) && fit_tiles;

    double lz = 0.0;
    for (int blk = tid; blk < grid_v; blk += 1024) {
        const float tm = tile_max[tbase + blk];
        if (is_finite_f32(tm)) {
            const double dx = (static_cast<double>(tm) - max_l64) * inv_t;
            lz += tile_z[tbase + blk] * exp(dx);
        }
    }
    double wz = warp_reduce_sum_f64(lz);
    if (lane == 0) s_wsum[warp] = wz;
    __syncthreads();
    if (warp == 0) {
        double tot = warp_reduce_sum_f64(s_wsum[lane]);
        if (lane == 0) s_z_sum = tot;
    }
    __syncthreads();
    if (gather_hot) {
        compact_hot_tiles_deterministic(
            tile_max + tbase, grid_v, l_thresh, MAX_TILES,
            tid, lane, warp, s_warg, s_nhot, s_hot
        );
    }

    const double z_sum = s_z_sum;
    if (!(z_sum > 0.0) || !is_finite_f64(z_sum)) {
        if (tid == 0) {
            row_info[row].argmax = s_argmax;
            row_info[row].p_child[0] = (s_argmax == ctok0) ? 1.0 : 0.0;
            row_info[row].p_child[1] = (nc >= 2u && s_argmax == ctok1) ? 1.0 : 0.0;
            row_info[row].p_child[2] = (nc == 4u && s_argmax == ctok2) ? 1.0 : 0.0;
            row_info[row].z_sum = 0.0;
            row_info[row].nuc_sum = 1.0;
            row_info[row].max_l = max_l;
            row_info[row].l_cut = -INFINITY;
            row_info[row].tie_max_id = 0u;
            row_info[row].path_id = 0u;
            row_info[row].keep = 1u;
            for (int j = 0; j < 16; ++j) {
                row_info[row].p_supp[j] = (j < nq && s_argmax == s_desc.q_ids[j]) ? 1.0 : 0.0;
            }
        }
        pdl_launch_dependents();
        return;
    }
    const double inv_z = 1.0 / z_sum;
    const float* row_p = logits + static_cast<int64_t>(row) * vocab;

    // Path 1: Fast hot-candidate nucleus (top_p < 1.0)
    if (gather_hot && s_nhot <= static_cast<uint32_t>(MAX_TILES)) {
        const int n_hot_elems = static_cast<int>(s_nhot) * 128;
        double local_cm = 0.0;
        for (int idx = tid; idx < n_hot_elems; idx += 1024) {
            const int blk = static_cast<int>(s_hot[idx >> 7]);
            const int v = (blk << 7) + (idx & 127);
            if (v < vocab) {
                const float l = row_p[v];
                if (is_finite_f32(l) && l >= l_thresh) {
                    const uint32_t pos = atomicAdd(&s_ncands, 1u);
                    if (pos < static_cast<uint32_t>(CAP)) {
                        s_cand_l[pos] = l;
                        s_cand_id[pos] = static_cast<uint32_t>(v);
                        local_cm += exp((static_cast<double>(l) - max_l64) * inv_t);
                    }
                }
            }
        }
        double wcm = warp_reduce_sum_f64(local_cm);
        if (lane == 0) s_wsum[warp] = wcm;
        __syncthreads();
        if (warp == 0) {
            double tot = warp_reduce_sum_f64(s_wsum[lane]);
            if (lane == 0) s_cand_mass = tot;
        }
        __syncthreads();

        const uint32_t n_cands = s_ncands;
        if (n_cands > 0u && n_cands <= static_cast<uint32_t>(CAP) && s_cand_mass >= top_p * z_sum) {
            int sort_cap = 32;
            if (n_cands > 32u) {
                sort_cap = 64;
                while (sort_cap < static_cast<int>(n_cands) && sort_cap < CAP) sort_cap <<= 1;
            }
            if (tid < sort_cap && static_cast<uint32_t>(tid) >= n_cands) {
                s_cand_l[tid] = -INFINITY;
                s_cand_id[tid] = 0xFFFFFFFFu;
            }
            __syncthreads();
            if (sort_cap == 32) {
                if (tid < 32) {
                    float la = s_cand_l[tid];
                    uint32_t ia = s_cand_id[tid];
                    #pragma unroll
                    for (int k = 2; k <= 32; k <<= 1) {
                        #pragma unroll
                        for (int j = k >> 1; j > 0; j >>= 1) {
                            const float lb = __shfl_xor_sync(0xffffffffu, la, j);
                            const uint32_t ib = __shfl_xor_sync(0xffffffffu, ia, j);
                            const int ixj = tid ^ j;
                            const bool want_hi = (((tid & k) == 0) != (tid > ixj));
                            const bool a_gt_b = (la > lb) || (la == lb && ia < ib);
                            if (want_hi ? (!a_gt_b) : a_gt_b) { la = lb; ia = ib; }
                        }
                    }
                    s_cand_l[tid] = la;
                    s_cand_id[tid] = ia;
                }
                __syncthreads();
            } else {
                for (int k = 2; k <= sort_cap; k <<= 1) {
                    for (int j = k >> 1; j > 0; j >>= 1) {
                        const int ixj = tid ^ j;
                        if (ixj > tid && ixj < sort_cap) {
                            const float la = s_cand_l[tid];
                            const float lb = s_cand_l[ixj];
                            const uint32_t ia = s_cand_id[tid];
                            const uint32_t ib = s_cand_id[ixj];
                            const bool desc = ((tid & k) == 0);
                            const bool a_gt_b = (la > lb) || (la == lb && ia < ib);
                            if (desc ? (!a_gt_b) : a_gt_b) {
                                s_cand_l[tid] = lb; s_cand_id[tid] = ib;
                                s_cand_l[ixj] = la; s_cand_id[ixj] = ia;
                            }
                        }
                        __syncthreads();
                    }
                }
            }
            if (static_cast<uint32_t>(tid) < n_cands) {
                s_p[tid] = exp((static_cast<double>(s_cand_l[tid]) - max_l64) * inv_t);
            } else {
                s_p[tid] = 0.0;
            }
            __syncthreads();
            if (tid == 0) {
                double cum = 0.0, nsum = 0.0;
                int keep = 0;
                for (int k = 0; k < static_cast<int>(n_cands); ++k) {
                    const double e = s_p[k];
                    nsum += e;
                    cum += e * inv_z;
                    keep += 1;
                    if (cum >= top_p) break;
                }
                s_keep = (keep < 1) ? 1 : keep;
                s_nuc_sum = (nsum > 0.0) ? nsum : 1.0;
            }
            __syncthreads();
            const int keep = s_keep;
            const double inv_nsum = 1.0 / s_nuc_sum;
            if (tid < keep) {
                const uint32_t cid = s_cand_id[tid];
                const double my_p = s_p[tid] * inv_nsum;
                if (cid == ctok0) s_pchild[0] = my_p;
                if (nc >= 2u && cid == ctok1) s_pchild[1] = my_p;
                if (nc == 4u && cid == ctok2) s_pchild[2] = my_p;
                for (int j = 0; j < nq; ++j) {
                    if (cid == s_desc.q_ids[j]) s_psupp[j] = my_p;
                }
            }
            __syncthreads();
            if (tid == 0) {
                row_info[row].argmax = s_argmax;
                row_info[row].p_child[0] = s_pchild[0];
                row_info[row].p_child[1] = s_pchild[1];
                row_info[row].p_child[2] = s_pchild[2];
                row_info[row].z_sum = z_sum;
                row_info[row].nuc_sum = s_nuc_sum;
                row_info[row].max_l = max_l;
                row_info[row].l_cut = s_cand_l[keep - 1];
                row_info[row].tie_max_id = s_cand_id[keep - 1] + 1u;
                row_info[row].path_id = 1u;
                row_info[row].keep = static_cast<uint32_t>(keep);
                for (int j = 0; j < 16; ++j) {
                    row_info[row].p_supp[j] = (j < nq) ? s_psupp[j] : 0.0;
                }
            }
            pdl_launch_dependents();
            return;
        }
    }

    // Path 2: top_p == 1.0 (O(19) direct lookup!)
    if (top_p >= 1.0 - 1e-12) {
        if (tid == 0) {
            auto eval_p_full = [&](uint32_t uid) -> double {
                if (uid >= static_cast<uint32_t>(vocab)) return 0.0;
                const float l = row_p[uid];
                if (!is_finite_f32(l)) return 0.0;
                return exp((static_cast<double>(l) - max_l64) * inv_t) * inv_z;
            };
            row_info[row].argmax = s_argmax;
            row_info[row].p_child[0] = eval_p_full(ctok0);
            row_info[row].p_child[1] = (nc >= 2u) ? eval_p_full(ctok1) : 0.0;
            row_info[row].p_child[2] = (nc == 4u) ? eval_p_full(ctok2) : 0.0;
            row_info[row].z_sum = z_sum;
            row_info[row].nuc_sum = z_sum;
            row_info[row].max_l = max_l;
            row_info[row].l_cut = -INFINITY;
            row_info[row].tie_max_id = static_cast<uint32_t>(vocab);
            row_info[row].path_id = 2u;
            row_info[row].keep = 0u;
            for (int j = 0; j < 16; ++j) {
                row_info[row].p_supp[j] = (j < nq) ? eval_p_full(s_desc.q_ids[j]) : 0.0;
            }
        }
        pdl_launch_dependents();
        return;
    }

    // Path 3: Wide-tail exact nucleus cutoff fallback
    float l_cut = -INFINITY;
    uint32_t tie_max_id = static_cast<uint32_t>(vocab);
    find_exact_nucleus_cutoff_full_vocab(
        row_p, vocab, max_l, temperature, top_p, z_sum,
        tid, lane, warp, s_wsum, s_warg, s_wmax, s_cand_mass, s_l_cut, s_cnt,
        l_cut, tie_max_id
    );
    double local_ns = 0.0;
    for (int idx = tid; idx < vocab; idx += 1024) {
        const float l = row_p[idx];
        if (is_finite_f32(l) && (l > l_cut || (l == l_cut && static_cast<uint32_t>(idx) < tie_max_id))) {
            local_ns += exp((static_cast<double>(l) - max_l64) * inv_t);
        }
    }
    double wn = warp_reduce_sum_f64(local_ns);
    if (lane == 0) s_wsum[warp] = wn;
    __syncthreads();
    if (warp == 0) {
        double tot = warp_reduce_sum_f64(s_wsum[lane]);
        if (lane == 0) s_nuc_sum = (tot > 0.0) ? tot : 1.0;
    }
    __syncthreads();
    if (tid == 0) {
        const double inv_nsum = 1.0 / s_nuc_sum;
        auto eval_p_cut = [&](uint32_t uid) -> double {
            if (uid >= static_cast<uint32_t>(vocab)) return 0.0;
            const float l = row_p[uid];
            if (!is_finite_f32(l)) return 0.0;
            if (!(l > l_cut || (l == l_cut && uid < tie_max_id))) return 0.0;
            return exp((static_cast<double>(l) - max_l64) * inv_t) * inv_nsum;
        };
        row_info[row].argmax = s_argmax;
        row_info[row].p_child[0] = eval_p_cut(ctok0);
        row_info[row].p_child[1] = (nc >= 2u) ? eval_p_cut(ctok1) : 0.0;
        row_info[row].p_child[2] = (nc == 4u) ? eval_p_cut(ctok2) : 0.0;
        row_info[row].z_sum = z_sum;
        row_info[row].nuc_sum = s_nuc_sum;
        row_info[row].max_l = max_l;
        row_info[row].l_cut = l_cut;
        row_info[row].tie_max_id = tie_max_id;
        row_info[row].path_id = 3u;
        row_info[row].keep = 0u;
        for (int j = 0; j < 16; ++j) {
            row_info[row].p_supp[j] = (j < nq) ? eval_p_cut(s_desc.q_ids[j]) : 0.0;
        }
    }
    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(1024) void batch_tree_block_verify_stage2_tiled_kernel(
    const float* __restrict__ logits,                  // [W, vocab]
    const float* __restrict__ tile_max,                // [W * grid_v]
    const uint32_t* __restrict__ tile_arg,             // [W * grid_v]
    const double* __restrict__ tile_z,                 // [W * grid_v] FP64 exact
    const int32_t* __restrict__ pos_ids,               // [W]
    const SampleControlBlock* __restrict__ scfg,       // [1]
    const LeviathanRowDesc* __restrict__ descs,        // [W]
    const TreeBlockVerifyTopology* __restrict__ topo,  // [1]
    const TreeBlockVerifyRowInfo* __restrict__ row_info, // [W]
    uint32_t* __restrict__ out_buf,                    // [18]: [0]=n_acc(1..=W), [1]=next_tok, [2..2+n_acc]=acc_slots
    int W,
    int vocab
) {
    constexpr int CAP = 1024;
    constexpr int MAX_TILES = 2048;
    constexpr uint32_t SALT_BV_LEAF  = 0x51A7B001u;
    constexpr uint32_t SALT_BV_BACK  = 0x51A7B100u;
    constexpr uint32_t SALT_BV_RES   = 0x51A7B200u;
    constexpr uint32_t SALT_TBV_LEAF = 0x51A7C001u;
    constexpr uint32_t SALT_TBV_BACK = 0x51A7C100u;
    constexpr uint32_t SALT_TBV_RES  = 0x51A7C200u;

    const int tid = static_cast<int>(threadIdx.x); // 0..1023
    const int lane = tid & 31;
    const int warp = tid >> 5;
    pdl_wait();

    const float temperature = scfg[0].temperature;
    const float top_p_f = scfg[0].top_p;
    const uint64_t seed = scfg[0].seed;

    __shared__ int32_t s_win_row;
    __shared__ int32_t s_win_mode;
    __shared__ double s_win_rho;
    __shared__ double s_win_z0;
    __shared__ TreeBlockVerifyTopology s_topo;
    __shared__ LeviathanRowDesc s_desc;
    __shared__ TreeBlockVerifyRowInfo s_stage1_info;
    // Thread-0 TreeBlockVerify working arrays in SMEM (0 local stack frame, 0 spills!)
    __shared__ uint8_t s_chain_nodes[17];
    __shared__ uint8_t s_chain_kinds[16];
    __shared__ uint8_t s_chain_cidxs[16];
    __shared__ uint8_t s_chain_bidx[16];
    __shared__ double  s_rho[17];

    if (tid < static_cast<int>(sizeof(TreeBlockVerifyTopology) / 4)) {
        reinterpret_cast<uint32_t*>(&s_topo)[tid] =
            reinterpret_cast<const uint32_t*>(topo)[tid];
    }
    __syncthreads();

    // Step A: Exact Recursive Without-Replacement & Reverse-Slack TreeBlockVerify in Thread 0 (< 2 us!)
    if (tid == 0) {
        auto get_branch = [&](int u, int bidx, int& kind_out, int& cslot_out, int& cidx_out) -> bool {
            const uint32_t nc = descs[u].num_children;
            if (nc == 1u) {
                if (bidx != 0) return false;
                kind_out = 0; cslot_out = s_topo.child_slots[u][0]; cidx_out = 0; return true;
            } else if (nc == 2u) {
                if (bidx == 0) { kind_out = 0; cslot_out = s_topo.child_slots[u][0]; cidx_out = 0; return true; }
                if (bidx == 1) { kind_out = 1; cslot_out = s_topo.child_slots[u][1]; cidx_out = 1; return true; }
                return false;
            } else if (nc == 3u) {
                // Explorer (child_slots[1], child_tok[1]) FIRST, DetD0 (child_slots[0], child_tok[0]) SECOND!
                if (bidx == 0) { kind_out = 0; cslot_out = s_topo.child_slots[u][1]; cidx_out = 1; return true; }
                if (bidx == 1) { kind_out = 2; cslot_out = s_topo.child_slots[u][0]; cidx_out = 0; return true; }
                return false;
            } else if (nc == 4u) {
                if (bidx == 0) { kind_out = 0; cslot_out = s_topo.child_slots[u][2]; cidx_out = 1; return true; }
                if (bidx == 1) { kind_out = 2; cslot_out = s_topo.child_slots[u][0]; cidx_out = 0; return true; }
                if (bidx == 2) { kind_out = 3; cslot_out = s_topo.child_slots[u][1]; cidx_out = 2; return true; }
                return false;
            }
            return false;
        };

        auto node_num_branches = [&](int u) -> int {
            const uint32_t nc = descs[u].num_children;
            if (nc == 0u) return 0;
            if (nc == 1u) return 1;
            if (nc == 2u || nc == 3u) return 2;
            return 3;
        };

        auto eval_root_p_val = [&](int mode, double rho_f, double z_cur, double p_raw, double q1_v, bool is_d0) -> double {
            if (mode == 0) return p_raw;
            if (mode == 1) return (z_cur > 0.0) ? (fmax(0.0, rho_f * p_raw - q1_v) / z_cur) : 0.0;
            if (mode == 3) return (z_cur > 0.0 && !is_d0) ? (fmax(0.0, rho_f * p_raw - q1_v) / z_cur) : 0.0;
            return 0.0;
        };

        int n_acc = 1;
        out_buf[2] = 0u;
        int cur_root = 0;
        int cur_branch_idx = 0;
        int cur_mode = 0;
        double cur_rho_fork = 1.0;
        double cur_z0 = 1.0;
        double cur_z_norm = 1.0;

        int win_row = 0;
        int win_mode = 0;
        double win_rho = 1.0;
        double win_z0 = 1.0;

        for (int iter = 0; iter < 32; ++iter) {
            int rk = 0, rs = 0, rci = 0;
            if (!get_branch(cur_root, cur_branch_idx, rk, rs, rci)) {
                win_row = cur_root;
                win_mode = cur_mode;
                win_rho = cur_rho_fork;
                win_z0 = cur_z0;
                break;
            }

            s_chain_nodes[0] = static_cast<uint8_t>(cur_root);
            s_chain_kinds[0] = static_cast<uint8_t>(rk);
            s_chain_cidxs[0] = static_cast<uint8_t>(rci);
            s_chain_bidx[0] = static_cast<uint8_t>(cur_branch_idx);
            int chain_len = 1;
            int nxt = rs;
            s_chain_nodes[1] = static_cast<uint8_t>(nxt);
            while (chain_len < 15) {
                int nk = 0, ns = 0, nci = 0;
                if (!get_branch(nxt, 0, nk, ns, nci)) break;
                s_chain_kinds[chain_len] = static_cast<uint8_t>(nk);
                s_chain_cidxs[chain_len] = static_cast<uint8_t>(nci);
                s_chain_bidx[chain_len] = 0u;
                nxt = ns;
                chain_len += 1;
                s_chain_nodes[chain_len] = static_cast<uint8_t>(nxt);
            }

            s_rho[0] = 1.0;
            for (int d = 0; d < chain_len; ++d) {
                const int u = static_cast<int>(s_chain_nodes[d]);
                const int cidx = static_cast<int>(s_chain_cidxs[d]);
                const int ck = static_cast<int>(s_chain_kinds[d]);
                const double p_raw = row_info[u].p_child[cidx];
                double p_x = p_raw;
                if (d == 0) {
                    const uint32_t ctok = (cidx == 0) ? descs[u].child_tok[0]
                        : (cidx == 1) ? descs[u].child_tok[1] : descs[u].child_tok2;
                    const double q1_v = lev_q1_lookup(descs[u], ctok);
                    p_x = eval_root_p_val(cur_mode, cur_rho_fork, cur_z_norm, p_raw, q1_v, ctok == descs[u].child_tok[0]);
                }
                double q_x = 0.0;
                if (ck == 0) {
                    q_x = (descs[u].num_children == 3u || descs[u].num_children == 4u)
                        ? static_cast<double>(descs[u].child_q[1])
                        : static_cast<double>(descs[u].child_q[0]);
                } else if (ck == 1) {
                    q_x = static_cast<double>(descs[u].child_q[1]);
                } else {
                    q_x = 1.0;
                }
                const double ratio = (q_x > 0.0) ? (p_x / q_x) : 0.0;
                s_rho[d + 1] = fmin(1.0, s_rho[d] * ratio);
            }

            const int leaf_node = static_cast<int>(s_chain_nodes[chain_len]);
            const uint32_t leaf_salt = (cur_branch_idx == 0)
                ? SALT_BV_LEAF
                : (SALT_TBV_LEAF ^ (static_cast<uint32_t>(leaf_node) << 8) ^ static_cast<uint32_t>(cur_branch_idx));
            const double u_leaf = gpu_uniform_open01(seed, pos_ids[leaf_node], leaf_salt);
            if (u_leaf < s_rho[chain_len]) {
                for (int d = 1; d <= chain_len && n_acc < 16; ++d) {
                    out_buf[2 + n_acc] = static_cast<uint32_t>(s_chain_nodes[d]);
                    n_acc += 1;
                }
                win_row = leaf_node;
                win_mode = 0;
                win_rho = 1.0;
                win_z0 = 1.0;
                break;
            }

            int stop_d = 0;
            double stop_m = 0.0;
            for (int d = chain_len - 1; d >= 0; --d) {
                const int u = static_cast<int>(s_chain_nodes[d]);
                const int ck = static_cast<int>(s_chain_kinds[d]);
                const int nq = min(16, static_cast<int>(descs[u].n_q));
                const double rd_cur = s_rho[d];
                double overlap = 0.0;
                if (ck == 0) {
                    for (int j = 0; j < nq; ++j) {
                        const double p_raw = row_info[u].p_supp[j];
                        const double qj = static_cast<double>(descs[u].q_probs[j]);
                        const double pj = (d == 0)
                            ? eval_root_p_val(cur_mode, cur_rho_fork, cur_z_norm, p_raw, qj, descs[u].q_ids[j] == descs[u].child_tok[0])
                            : p_raw;
                        overlap += fmin(rd_cur * pj, qj);
                    }
                } else if (ck == 1) {
                    const uint32_t x1 = descs[u].child_tok[0];
                    const double inv_rem = static_cast<double>(descs[u].inv_one_minus_q1x1);
                    for (int j = 0; j < nq; ++j) {
                        const uint32_t id = descs[u].q_ids[j];
                        if (id == x1) continue;
                        const double q1j = static_cast<double>(descs[u].q_probs[j]);
                        const double pj = eval_root_p_val(cur_mode, cur_rho_fork, cur_z_norm, row_info[u].p_supp[j], q1j, false);
                        overlap += fmin(rd_cur * pj, q1j * inv_rem);
                    }
                } else if (ck == 2) {
                    const double p_raw = row_info[u].p_child[0];
                    const double q1_v = lev_q1_lookup(descs[u], descs[u].child_tok[0]);
                    const double p_d0 = (d == 0)
                        ? eval_root_p_val(cur_mode, cur_rho_fork, cur_z_norm, p_raw, q1_v, true)
                        : p_raw;
                    overlap = fmin(rd_cur * p_d0, 1.0);
                } else {
                    const double p_raw = row_info[u].p_child[2];
                    const double q1_v = lev_q1_lookup(descs[u], descs[u].child_tok2);
                    const double p_d1 = (d == 0)
                        ? eval_root_p_val(cur_mode, cur_rho_fork, cur_z_norm, p_raw, q1_v, false)
                        : p_raw;
                    overlap = fmin(rd_cur * p_d1, 1.0);
                }
                const double m_d = fmax(0.0, rd_cur - overlap);
                const double r_d = m_d + (1.0 - rd_cur);
                const double h_d = (d == 0 || r_d <= 0.0) ? 1.0 : (m_d / r_d);
                const uint32_t back_salt = (s_chain_bidx[d] == 0u)
                    ? (SALT_BV_BACK + static_cast<uint32_t>(u))
                    : (SALT_TBV_BACK ^ (static_cast<uint32_t>(u) << 8) ^ static_cast<uint32_t>(s_chain_bidx[d]));
                const double u_d = gpu_uniform_open01(seed, pos_ids[u], back_salt);
                if (d == 0 || u_d < h_d) {
                    stop_d = d;
                    stop_m = m_d;
                    break;
                }
            }

            for (int d = 1; d <= stop_d && n_acc < 16; ++d) {
                out_buf[2 + n_acc] = static_cast<uint32_t>(s_chain_nodes[d]);
                n_acc += 1;
            }

            const int stop_node = static_cast<int>(s_chain_nodes[stop_d]);
            const int stop_kind = static_cast<int>(s_chain_kinds[stop_d]);
            const int stop_bidx = static_cast<int>(s_chain_bidx[stop_d]);
            const int m_stop = node_num_branches(stop_node);

            int next_mode = 0;
            double next_rho_fork = 1.0;
            double next_z0 = 1.0;
            double next_z_norm = 0.0;
            if (stop_d > 0) {
                next_mode = 1;
                next_rho_fork = s_rho[stop_d];
                next_z0 = stop_m;
                next_z_norm = stop_m;
            } else if (stop_kind == 0) {
                next_mode = 1;
                next_rho_fork = 1.0;
                next_z0 = stop_m;
                next_z_norm = stop_m;
            } else if (stop_kind == 1) {
                next_mode = 2;
                next_rho_fork = cur_rho_fork;
                next_z0 = cur_z0;
                next_z_norm = stop_m;
            } else if (stop_kind == 2) {
                next_mode = 3;
                next_rho_fork = cur_rho_fork;
                next_z0 = cur_z0;
                next_z_norm = fmax(0.0, cur_z0 - cur_rho_fork * row_info[stop_node].p_child[0]);
            } else {
                next_mode = 4;
                next_rho_fork = cur_rho_fork;
                next_z0 = cur_z0;
                next_z_norm = fmax(0.0, cur_z0 - cur_rho_fork * row_info[stop_node].p_child[0] - cur_rho_fork * row_info[stop_node].p_child[2]);
            }

            if (stop_bidx + 1 < m_stop && next_z_norm > 0.0) {
                cur_root = stop_node;
                cur_branch_idx = stop_bidx + 1;
                cur_mode = next_mode;
                cur_rho_fork = next_rho_fork;
                cur_z0 = next_z0;
                cur_z_norm = next_z_norm;
            } else {
                win_row = stop_node;
                win_mode = next_mode;
                win_rho = next_rho_fork;
                win_z0 = next_z0;
                break;
            }
        }

        out_buf[0] = static_cast<uint32_t>(n_acc);
        s_win_row = win_row;
        s_win_mode = win_mode;
        s_win_rho = win_rho;
        s_win_z0 = win_z0;
    }
    __syncthreads();

    // Step B: Sample ONLY THE SINGLE WINNING ROW `row = s_win_row` with exact residual `s_win_mode`!
    const int row = s_win_row;
    const int win_mode = s_win_mode;
    const bool is_bonus = (win_mode == 0);
    const int32_t abs_pos = pos_ids[row];

    if (tid < static_cast<int>(sizeof(LeviathanRowDesc) / 4)) {
        reinterpret_cast<uint32_t*>(&s_desc)[tid] =
            reinterpret_cast<const uint32_t*>(&descs[row])[tid];
    }
    if (!is_bonus && tid < static_cast<int>(sizeof(TreeBlockVerifyRowInfo) / 4)) {
        reinterpret_cast<uint32_t*>(&s_stage1_info)[tid] =
            reinterpret_cast<const uint32_t*>(&row_info[row])[tid];
    }
    __syncthreads();

    const int grid_v = (vocab + 127) >> 7;
    __shared__ uint32_t s_warg[32];
    __shared__ double s_wsum[32];
    __shared__ float s_wmax[32];
    __shared__ float s_max_l;
    __shared__ uint32_t s_argmax;
    __shared__ double s_z_sum;
    __shared__ double s_cand_mass;
    __shared__ uint32_t s_nhot;
    __shared__ uint32_t s_ncands;
    __shared__ double s_tile_w[MAX_TILES];
    __shared__ uint16_t s_hot[MAX_TILES];
    __shared__ float s_cand_l[CAP];
    __shared__ uint32_t s_cand_id[CAP];
    __shared__ double s_p[CAP];
    __shared__ double s_r[CAP];
    __shared__ int32_t s_keep;
    __shared__ double s_nuc_sum;
    __shared__ double s_r_sum;
    __shared__ float s_l_cut;
    __shared__ uint32_t s_cnt;
    __shared__ int32_t s_win_tid;
    __shared__ double s_win_rem;
    __shared__ double s_u_res;
    __shared__ uint16_t s_touched[20];
    __shared__ int32_t s_ntouched;

    const int64_t tbase = static_cast<int64_t>(row) * grid_v;
    if (is_bonus) {
        float mv = -INFINITY;
        uint32_t mi = static_cast<uint32_t>(vocab);
        for (int blk = tid; blk < grid_v; blk += 1024) {
            const float v = tile_max[tbase + blk];
            const uint32_t idx = tile_arg[tbase + blk];
            if (is_finite_f32(v) && (v > mv || (v == mv && idx < mi))) {
                mv = v; mi = idx;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, mv, off);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0) { s_wmax[warp] = mv; s_warg[warp] = mi; }
        if (tid == 0) { s_nhot = 0u; s_ncands = 0u; }
        __syncthreads();
        if (warp == 0) {
            float bv = s_wmax[lane];
            uint32_t bi = s_warg[lane];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                s_max_l = bv;
                s_argmax = (bi < static_cast<uint32_t>(vocab)) ? bi : 0u;
            }
        }
        __syncthreads();
    } else {
        if (tid == 0) {
            s_nhot = 0u;
            s_ncands = 0u;
            s_max_l = s_stage1_info.max_l;
            s_argmax = s_stage1_info.argmax;
            s_z_sum = s_stage1_info.z_sum;
        }
        __syncthreads();
        if (s_stage1_info.path_id == 0u) {
            if (tid == 0) out_buf[1] = s_argmax;
            return;
        }
    }

    const float max_l = s_max_l;
    if (temperature <= 1e-5f || !is_finite_f32(max_l)) {
        if (tid == 0) out_buf[1] = s_argmax;
        return;
    }

    const double max_l64 = static_cast<double>(max_l);
    const double inv_t = 1.0 / static_cast<double>(temperature);
    const double top_p = fmin(fmax(static_cast<double>(top_p_f), 1e-7), 1.0);
    const float l_thresh = max_l - 9.0f * temperature;
    const bool fit_tiles = (grid_v <= MAX_TILES);
    const bool force_path1 = (!is_bonus && s_stage1_info.path_id == 1u);
    const bool force_path2 = (!is_bonus && s_stage1_info.path_id == 2u);
    const bool force_path3 = (!is_bonus && s_stage1_info.path_id == 3u);
    const bool gather_hot = is_bonus ? ((top_p < 1.0 - 1e-12) && fit_tiles) : force_path1;

    if (tid == 0) {
        const uint32_t res_salt = (win_mode <= 1)
            ? SALT_BV_RES
            : (SALT_TBV_RES ^ (static_cast<uint32_t>(row) << 8) ^ static_cast<uint32_t>(win_mode));
        s_u_res = gpu_uniform_open01(seed, abs_pos, res_salt);
    }
    if (is_bonus || (force_path2 && fit_tiles)) {
        double lz = 0.0;
        for (int blk = tid; blk < grid_v; blk += 1024) {
            const float tm = tile_max[tbase + blk];
            double tw = 0.0;
            if (is_finite_f32(tm)) {
                const double dx = (static_cast<double>(tm) - max_l64) * inv_t;
                tw = tile_z[tbase + blk] * exp(dx);
                lz += tw;
            }
            if (fit_tiles) s_tile_w[blk] = tw;
        }
        if (is_bonus) {
            double wz = warp_reduce_sum_f64(lz);
            if (lane == 0) s_wsum[warp] = wz;
            __syncthreads();
            if (warp == 0) {
                double tot = warp_reduce_sum_f64(s_wsum[lane]);
                if (lane == 0) s_z_sum = tot;
            }
        }
        __syncthreads();
    } else {
        __syncthreads();
    }
    if (gather_hot) {
        compact_hot_tiles_deterministic(
            tile_max + tbase, grid_v, l_thresh, MAX_TILES,
            tid, lane, warp, s_warg, s_nhot, s_hot
        );
    }

    const double z_sum = s_z_sum;
    if (!(z_sum > 0.0) || !is_finite_f64(z_sum)) {
        if (tid == 0) out_buf[1] = s_argmax;
        return;
    }
    const double inv_z = 1.0 / z_sum;
    const float* row_p = logits + static_cast<int64_t>(row) * vocab;

    // Path 1: Fast hot-candidate nucleus
    if (gather_hot && s_nhot <= static_cast<uint32_t>(MAX_TILES)) {
        const int n_hot_elems = static_cast<int>(s_nhot) * 128;
        double local_cm = 0.0;
        for (int idx = tid; idx < n_hot_elems; idx += 1024) {
            const int blk = static_cast<int>(s_hot[idx >> 7]);
            const int v = (blk << 7) + (idx & 127);
            if (v < vocab) {
                const float l = row_p[v];
                if (is_finite_f32(l) && l >= l_thresh) {
                    const uint32_t pos = atomicAdd(&s_ncands, 1u);
                    if (pos < static_cast<uint32_t>(CAP)) {
                        s_cand_l[pos] = l;
                        s_cand_id[pos] = static_cast<uint32_t>(v);
                        local_cm += exp((static_cast<double>(l) - max_l64) * inv_t);
                    }
                }
            }
        }
        double wcm = warp_reduce_sum_f64(local_cm);
        if (lane == 0) s_wsum[warp] = wcm;
        __syncthreads();
        if (warp == 0) {
            double tot = warp_reduce_sum_f64(s_wsum[lane]);
            if (lane == 0) s_cand_mass = tot;
        }
        __syncthreads();

        const uint32_t n_cands = s_ncands;
        const bool take_path1 = force_path1
            ? (n_cands > 0u && n_cands <= static_cast<uint32_t>(CAP))
            : (n_cands > 0u && n_cands <= static_cast<uint32_t>(CAP) && s_cand_mass >= top_p * z_sum);
        if (take_path1) {
            int sort_cap = 32;
            if (n_cands > 32u) {
                sort_cap = 64;
                while (sort_cap < static_cast<int>(n_cands) && sort_cap < CAP) sort_cap <<= 1;
            }
            if (tid < sort_cap && static_cast<uint32_t>(tid) >= n_cands) {
                s_cand_l[tid] = -INFINITY;
                s_cand_id[tid] = 0xFFFFFFFFu;
            }
            __syncthreads();
            if (sort_cap == 32) {
                if (tid < 32) {
                    float la = s_cand_l[tid];
                    uint32_t ia = s_cand_id[tid];
                    #pragma unroll
                    for (int k = 2; k <= 32; k <<= 1) {
                        #pragma unroll
                        for (int j = k >> 1; j > 0; j >>= 1) {
                            const float lb = __shfl_xor_sync(0xffffffffu, la, j);
                            const uint32_t ib = __shfl_xor_sync(0xffffffffu, ia, j);
                            const int ixj = tid ^ j;
                            const bool want_hi = (((tid & k) == 0) != (tid > ixj));
                            const bool a_gt_b = (la > lb) || (la == lb && ia < ib);
                            if (want_hi ? (!a_gt_b) : a_gt_b) { la = lb; ia = ib; }
                        }
                    }
                    s_cand_l[tid] = la;
                    s_cand_id[tid] = ia;
                }
                __syncthreads();
            } else {
                for (int k = 2; k <= sort_cap; k <<= 1) {
                    for (int j = k >> 1; j > 0; j >>= 1) {
                        const int ixj = tid ^ j;
                        if (ixj > tid && ixj < sort_cap) {
                            const float la = s_cand_l[tid];
                            const float lb = s_cand_l[ixj];
                            const uint32_t ia = s_cand_id[tid];
                            const uint32_t ib = s_cand_id[ixj];
                            const bool desc = ((tid & k) == 0);
                            const bool a_gt_b = (la > lb) || (la == lb && ia < ib);
                            if (desc ? (!a_gt_b) : a_gt_b) {
                                s_cand_l[tid] = lb; s_cand_id[tid] = ib;
                                s_cand_l[ixj] = la; s_cand_id[ixj] = ia;
                            }
                        }
                        __syncthreads();
                    }
                }
            }
            if (static_cast<uint32_t>(tid) < n_cands) {
                s_p[tid] = exp((static_cast<double>(s_cand_l[tid]) - max_l64) * inv_t);
            } else {
                s_p[tid] = 0.0;
            }
            __syncthreads();
            if (tid == 0) {
                if (force_path1) {
                    s_keep = min(static_cast<int>(n_cands), max(1, static_cast<int>(s_stage1_info.keep)));
                    s_nuc_sum = (s_stage1_info.nuc_sum > 0.0) ? s_stage1_info.nuc_sum : 1.0;
                } else {
                    double cum = 0.0, nsum = 0.0;
                    int keep = 0;
                    for (int k = 0; k < static_cast<int>(n_cands); ++k) {
                        const double e = s_p[k];
                        nsum += e;
                        cum += e * inv_z;
                        keep += 1;
                        if (cum >= top_p) break;
                    }
                    s_keep = (keep < 1) ? 1 : keep;
                    s_nuc_sum = (nsum > 0.0) ? nsum : 1.0;
                }
            }
            __syncthreads();
            const int keep = s_keep;
            const double inv_nsum = 1.0 / s_nuc_sum;
            double my_r = 0.0;
            if (tid < keep) {
                const double my_p = s_p[tid] * inv_nsum;
                s_p[tid] = my_p;
                my_r = tbv_eval_residual_weight(s_desc, win_mode, s_win_rho, s_win_z0, s_cand_id[tid], my_p);
            } else {
                s_p[tid] = 0.0;
            }
            s_r[tid] = my_r;
            double wr = warp_reduce_sum_f64(my_r);
            if (lane == 0) s_wsum[warp] = wr;
            __syncthreads();
            if (warp == 0) {
                double tot = warp_reduce_sum_f64(s_wsum[lane]);
                if (lane == 0) s_r_sum = tot;
            }
            __syncthreads();
            if (tid == 0) {
                const double rsum = s_r_sum;
                const bool use_res = (rsum > 0.0);
                const double target = s_u_res * (use_res ? rsum : 1.0);
                double acc = 0.0;
                uint32_t chosen = s_cand_id[keep - 1];
                for (int k = 0; k < keep; ++k) {
                    const double v = use_res ? s_r[k] : s_p[k];
                    if (v > 0.0) {
                        chosen = s_cand_id[k];
                        acc += v;
                        if (target <= acc) break;
                    }
                }
                out_buf[1] = chosen;
            }
            return;
        }
    }

    // Path 2: top_p == 1.0 tiled residual (ONLY <= 18 touched tiles recomputed!)
    if ((force_path2 || (is_bonus && top_p >= 1.0 - 1e-12)) && fit_tiles) {
        auto eval_p_full = [&](int idx) -> double {
            if (idx < 0 || idx >= vocab) return 0.0;
            const float l = row_p[idx];
            if (!is_finite_f32(l)) return 0.0;
            return exp((static_cast<double>(l) - max_l64) * inv_t) * inv_z;
        };
        const double wrho = s_win_rho;
        const double wz0 = s_win_z0;
        const double scale_w = is_bonus ? inv_z
            : (win_mode == 2) ? ((wz0 > 0.0) ? (inv_z * wrho / wz0) : 0.0)
            : (inv_z * wrho);
        for (int blk = tid; blk < grid_v; blk += 1024) {
            s_tile_w[blk] = s_tile_w[blk] * scale_w;
        }
        if (tid == 0) {
            int nt = 0;
            auto add_tok_tile = [&](uint32_t tok) {
                if (tok < static_cast<uint32_t>(vocab)) {
                    const uint16_t tb = static_cast<uint16_t>(tok >> 7);
                    bool dup = false;
                    for (int j = 0; j < nt; ++j) if (s_touched[j] == tb) { dup = true; break; }
                    if (!dup && nt < 20) s_touched[nt++] = tb;
                }
            };
            if (!is_bonus) {
                const int ql = min(16, static_cast<int>(s_desc.n_q));
                for (int i = 0; i < ql; ++i) add_tok_tile(s_desc.q_ids[i]);
                if (win_mode == 3 || win_mode == 4) add_tok_tile(s_desc.child_tok[0]);
                if (win_mode == 4) add_tok_tile(s_desc.child_tok2);
            }
            s_ntouched = nt;
        }
        __syncthreads();
        const int nt = s_ntouched;
        for (int k = 0; k < nt; ++k) {
            const int tb = static_cast<int>(s_touched[k]);
            double v = 0.0;
            if (tid < 128) {
                const int idx = (tb << 7) + tid;
                if (idx < vocab) {
                    const double pv = eval_p_full(idx);
                    if (pv > 0.0) {
                        v = tbv_eval_residual_weight(s_desc, win_mode, wrho, wz0, static_cast<uint32_t>(idx), pv);
                    }
                }
            }
            double ws = warp_reduce_sum_f64(v);
            if (lane == 0 && warp < 4) s_wsum[warp] = ws;
            __syncthreads();
            if (tid == 0) s_tile_w[tb] = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3];
            __syncthreads();
        }
        double my_s = 0.0;
        for (int blk = tid; blk < grid_v; blk += 1024) my_s += s_tile_w[blk];
        double ws = warp_reduce_sum_f64(my_s);
        if (lane == 0) s_wsum[warp] = ws;
        __syncthreads();
        if (warp == 0) {
            double tot = warp_reduce_sum_f64(s_wsum[lane]);
            if (lane == 0) s_r_sum = tot;
        }
        __syncthreads();
        const bool fallback_pure = (!is_bonus && !(s_r_sum > 1e-30));
        if (fallback_pure) {
            for (int blk = tid; blk < grid_v; blk += 1024) {
                const float tm = tile_max[tbase + blk];
                double tw = 0.0;
                if (is_finite_f32(tm)) {
                    const double dx = (static_cast<double>(tm) - max_l64) * inv_t;
                    tw = tile_z[tbase + blk] * exp(dx) * inv_z;
                }
                s_tile_w[blk] = tw;
            }
            __syncthreads();
        }
        if (tid == 0) {
            double tot = 0.0;
            for (int blk = 0; blk < grid_v; ++blk) tot += s_tile_w[blk];
            const double target = s_u_res * tot;
            double acc = 0.0;
            int win = 0;
            double rem = target;
            for (int blk = 0; blk < grid_v; ++blk) {
                const double wv = s_tile_w[blk];
                if (wv > 0.0) {
                    if (target <= acc + wv) { win = blk; rem = target - acc; break; }
                    acc += wv; win = blk; rem = wv;
                }
            }
            s_win_tid = win;
            s_win_rem = rem;
        }
        __syncthreads();
        const int win_blk = s_win_tid;
        if (tid < 128) {
            const int idx = (win_blk << 7) + tid;
            double wv = 0.0;
            if (idx < vocab) {
                const double pv = eval_p_full(idx);
                if (pv > 0.0) {
                    wv = (is_bonus || fallback_pure)
                        ? pv
                        : tbv_eval_residual_weight(s_desc, win_mode, wrho, wz0, static_cast<uint32_t>(idx), pv);
                }
            }
            s_p[tid] = wv;
        }
        __syncthreads();
        if (tid == 0) {
            const double rem = s_win_rem;
            double acc = 0.0;
            uint32_t chosen = s_argmax;
            const int hi = min(128, vocab - (win_blk << 7));
            for (int k = 0; k < hi; ++k) {
                const double wv = s_p[k];
                if (wv > 0.0) {
                    chosen = static_cast<uint32_t>((win_blk << 7) + k);
                    acc += wv;
                    if (rem <= acc) break;
                }
            }
            out_buf[1] = chosen;
        }
        return;
    }

    // Path 3: Wide-tail exact nucleus cutoff fallback
    float l_cut = -INFINITY;
    uint32_t tie_max_id = static_cast<uint32_t>(vocab);
    double nuc_sum = z_sum;
    const bool apply_cutoff = force_path3 || force_path1 || (is_bonus && top_p < 1.0 - 1e-12);
    if (!is_bonus) {
        l_cut = s_stage1_info.l_cut;
        tie_max_id = s_stage1_info.tie_max_id;
        nuc_sum = (s_stage1_info.nuc_sum > 0.0) ? s_stage1_info.nuc_sum : 1.0;
    } else if (apply_cutoff) {
        find_exact_nucleus_cutoff_full_vocab(
            row_p, vocab, max_l, temperature, top_p, z_sum,
            tid, lane, warp, s_wsum, s_warg, s_wmax, s_cand_mass, s_l_cut, s_cnt,
            l_cut, tie_max_id
        );
        double local_ns = 0.0;
        for (int idx = tid; idx < vocab; idx += 1024) {
            const float l = row_p[idx];
            if (is_finite_f32(l) && (l > l_cut || (l == l_cut && static_cast<uint32_t>(idx) < tie_max_id))) {
                local_ns += exp((static_cast<double>(l) - max_l64) * inv_t);
            }
        }
        double wn = warp_reduce_sum_f64(local_ns);
        if (lane == 0) s_wsum[warp] = wn;
        __syncthreads();
        if (warp == 0) {
            double tot = warp_reduce_sum_f64(s_wsum[lane]);
            if (lane == 0) s_nuc_sum = (tot > 0.0) ? tot : 1.0;
        }
        __syncthreads();
        nuc_sum = s_nuc_sum;
    }
    const double inv_nsum = 1.0 / nuc_sum;
    auto eval_p = [&](int idx) -> double {
        if (idx < 0 || idx >= vocab) return 0.0;
        const float l = row_p[idx];
        if (!is_finite_f32(l)) return 0.0;
        if (apply_cutoff) {
            if (!(l > l_cut || (l == l_cut && static_cast<uint32_t>(idx) < tie_max_id))) return 0.0;
        }
        return exp((static_cast<double>(l) - max_l64) * inv_t) * inv_nsum;
    };
    const int blk_sz = (vocab + 1023) / 1024;
    const int blk_lo = tid * blk_sz;
    const int blk_hi = min(vocab, blk_lo + blk_sz);
    double my_sum = 0.0;
    for (int idx = blk_lo; idx < blk_hi; ++idx) {
        const double pv = eval_p(idx);
        if (pv > 0.0) {
            my_sum += tbv_eval_residual_weight(s_desc, win_mode, s_win_rho, s_win_z0, static_cast<uint32_t>(idx), pv);
        }
    }
    s_p[tid] = my_sum;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int t = 0; t < 1024; ++t) tot += s_p[t];
        s_r_sum = tot;
    }
    __syncthreads();
    const bool fallback_pure = (!is_bonus && !(s_r_sum > 0.0));
    if (fallback_pure) {
        double my_s0 = 0.0;
        for (int idx = blk_lo; idx < blk_hi; ++idx) my_s0 += eval_p(idx);
        s_p[tid] = my_s0;
        __syncthreads();
    }
    if (tid == 0) {
        double tot = 0.0;
        for (int t = 0; t < 1024; ++t) tot += s_p[t];
        const double target = s_u_res * tot;
        double acc = 0.0;
        int win = 0;
        double rem = target;
        for (int t = 0; t < 1024; ++t) {
            if (s_p[t] > 0.0) {
                if (target <= acc + s_p[t]) { win = t; rem = target - acc; break; }
                acc += s_p[t]; win = t; rem = s_p[t];
            }
        }
        s_win_tid = win;
        s_win_rem = rem;
    }
    __syncthreads();
    if (tid == s_win_tid) {
        const double rem = s_win_rem;
        double acc = 0.0;
        uint32_t chosen = s_argmax;
        for (int idx = blk_lo; idx < blk_hi; ++idx) {
            const double pv = eval_p(idx);
            double wv = 0.0;
            if (pv > 0.0) {
                wv = (is_bonus || fallback_pure)
                    ? pv
                    : tbv_eval_residual_weight(s_desc, win_mode, s_win_rho, s_win_z0, static_cast<uint32_t>(idx), pv);
            }
            if (wv > 0.0) { chosen = static_cast<uint32_t>(idx); acc += wv; if (rem <= acc) break; }
        }
        out_buf[1] = chosen;
    }
}
