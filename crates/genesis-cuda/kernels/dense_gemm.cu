#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ uint32_t pack_bf16x2(const __nv_bfloat16 a, const __nv_bfloat16 b) {
    uint16_t ua = *reinterpret_cast<const uint16_t*>(&a);
    uint16_t ub = *reinterpret_cast<const uint16_t*>(&b);
    return static_cast<uint32_t>(ua) | (static_cast<uint32_t>(ub) << 16);
}

// SM120a BF16 Tensor Core MMA: D[16x8] = A[16x16] * B[8x16]^T + C[16x8]
__device__ __forceinline__ void mma_m16n8k16_bf16(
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
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// SM120a full-rate (967.2 TFLOP/s) MXFP8 block-scaled MMA:
// D[16x8] = (A_e4m3[16x32] * sA_ue8m0) * (B_e4m3[8x32] * sB_ue8m0)^T + C[16x8]
// scale_vec::1X: one UE8M0 scale byte per row for k=32 (packed in low 8 bits of sA/sB per MMA lane).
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

} // namespace

// ============================================================================
// 1. High-bandwidth BF16 GEMV (small-M: M <= 8, Y[M, N] = X[M, K] @ W[N, K]^T)
//    4 warps per block (4 output rows per block), vectorized 128-bit loads when K%8==0.
//    Grid:  (ceil(N / 4), M, 1)
//    Block: (128, 1, 1)
// ============================================================================
template <bool OUT_F32>
__device__ __forceinline__ void gemv_bf16_impl(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    void* __restrict__ out,
    int M, int N, int K
) {
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int n = static_cast<int>(blockIdx.x) * 4 + warp_id;
    const int m = static_cast<int>(blockIdx.y);
    if (n >= N || m >= M) {
        return;
    }

    const __nv_bfloat16* xm = x + static_cast<int64_t>(m) * K;
    const __nv_bfloat16* wn = w + static_cast<int64_t>(n) * K;
    float acc = 0.0f;

    if ((K & 7) == 0) {
        const int vec_k = K >> 3;
        const uint4* xv = reinterpret_cast<const uint4*>(xm);
        const uint4* wv = reinterpret_cast<const uint4*>(wn);
        for (int i = lane; i < vec_k; i += 32) {
            const uint4 xu = xv[i];
            const uint4 wu = wv[i];
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xu);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wu);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 xf = __bfloat1622float2(x2[j]);
                const float2 wf = __bfloat1622float2(w2[j]);
                acc = fmaf(xf.x, wf.x, acc);
                acc = fmaf(xf.y, wf.y, acc);
            }
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            acc = fmaf(__bfloat162float(xm[k]), __bfloat162float(wn[k]), acc);
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        const int64_t idx = static_cast<int64_t>(m) * N + n;
        if constexpr (OUT_F32) {
            reinterpret_cast<float*>(out)[idx] = acc;
        } else {
            reinterpret_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(acc);
        }
    }
}

extern "C" __global__ void gemv_bf16_to_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K
) {
    gemv_bf16_impl<false>(x, w, out, M, N, K);
}

extern "C" __global__ void gemv_bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ out,
    int M, int N, int K
) {
    gemv_bf16_impl<true>(x, w, out, M, N, K);
}

__device__ __forceinline__ uint32_t smem_u32_dg(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_16b_zero(void* smem_dst, const void* gmem_src, bool pred) {
    const uint32_t dst = smem_u32_dg(smem_dst);
    const int src_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(dst), "l"(gmem_src), "r"(src_bytes) : "memory"
    );
}

__device__ __forceinline__ void ldmatrix_x4_dg(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    uint32_t saddr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(saddr)
    );
}

// ============================================================================
// 2. SM120a High-Speed BF16 Tensor Core GEMM (Y[M, N] = X[M, K] @ W[N, K]^T)
//    Fast path (K % 64 == 0): BM=64, BN=64, BK=64, 2-stage cp.async.cg 16B loads,
//    XOR-swizzled 32 KiB SMEM (3 CTAs/SM), ldmatrix.x4 + mma.m16n8k16.f32.bf16!
//    General fallback (K % 64 != 0): BK=32 scalar-safe path.
//    Grid:  (ceil(N / 64), ceil(M / 64), 1)
//    Block: (256, 1, 1)
// ============================================================================
template <bool OUT_F32, bool ACCUM = false>
__device__ __forceinline__ void gemm_bf16_tc_impl(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    void* __restrict__ C,
    int M, int N, int K,
    int ld_c,
    int col_off
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK_FAST = 64;

    __shared__ __align__(128) __nv_bfloat16 smem_A[2][BM][BK_FAST];
    __shared__ __align__(128) __nv_bfloat16 smem_B[2][BN][BK_FAST];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1; // 0..3 -> rows [warp_m*16 .. +16)
    const int warp_n = warp_id & 1;  // 0..1 -> cols [warp_n*32 .. +32)

    const int block_m = static_cast<int>(blockIdx.y) * BM;
    const int block_n = static_cast<int>(blockIdx.x) * BN;

    float acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        acc[ni][0] = 0.0f;
        acc[ni][1] = 0.0f;
        acc[ni][2] = 0.0f;
        acc[ni][3] = 0.0f;
    }

    const int group_id = lane >> 2;
    const int thread_in_group = lane & 3;

    if ((K & 63) == 0 && K > 0) {
        const int num_k = K >> 6; // K / 64
        // 256 threads load 64x64 BF16 = 512 uint4s = 2 loads/thread for A and 2 for B
        const int lr0 = tid >> 3;          // 0..31
        const int lr1 = lr0 + 32;          // 32..63
        const int lc = tid & 7;            // 0..7 (8-BF16 = 16B chunk)
        const int lc_swz0 = lc ^ (lr0 & 7);
        const int lc_swz1 = lc ^ (lr1 & 7);

        const bool va0 = (block_m + lr0 < M);
        const bool va1 = (block_m + lr1 < M);
        const bool vb0 = (block_n + lr0 < N);
        const bool vb1 = (block_n + lr1 < N);

        const int64_t a_row0 = static_cast<int64_t>(min(block_m + lr0, M - 1)) * K;
        const int64_t a_row1 = static_cast<int64_t>(min(block_m + lr1, M - 1)) * K;
        const int64_t b_row0 = static_cast<int64_t>(min(block_n + lr0, N - 1)) * K;
        const int64_t b_row1 = static_cast<int64_t>(min(block_n + lr1, N - 1)) * K;

        const int ra_ld = warp_m * 16 + (lane & 15);
        const int ca_sub = lane >> 4; // 0 or 1
        const int rb_ld_base = warp_n * 32 + ((lane >> 4) << 3) + (lane & 7);
        const int cb_sub = (lane >> 3) & 1; // 0 or 1

        auto issue_stage = [&](int ks_tile, int stg) {
            const int k0 = ks_tile * BK_FAST + lc * 8;
            cp_async_16b_zero(&smem_A[stg][lr0][lc_swz0 * 8], A + a_row0 + k0, va0);
            cp_async_16b_zero(&smem_A[stg][lr1][lc_swz1 * 8], A + a_row1 + k0, va1);
            cp_async_16b_zero(&smem_B[stg][lr0][lc_swz0 * 8], B + b_row0 + k0, vb0);
            cp_async_16b_zero(&smem_B[stg][lr1][lc_swz1 * 8], B + b_row1 + k0, vb1);
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        };

        issue_stage(0, 0);
        for (int kt = 0; kt < num_k; ++kt) {
            const int cur = kt & 1;
            if (kt + 1 < num_k) {
                issue_stage(kt + 1, cur ^ 1);
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int ca = (ks << 1) + ca_sub;
                const int ca_swz = ca ^ (ra_ld & 7);
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4_dg(a0, a1, a2, a3, smem_u32_dg(&smem_A[cur][ra_ld][ca_swz * 8]));

                #pragma unroll
                for (int nb = 0; nb < 2; ++nb) {
                    const int rb = rb_ld_base + nb * 16;
                    const int cb = (ks << 1) + cb_sub;
                    const int cb_swz = cb ^ (rb & 7);
                    uint32_t b00, b01, b10, b11;
                    ldmatrix_x4_dg(b00, b01, b10, b11, smem_u32_dg(&smem_B[cur][rb][cb_swz * 8]));
                    mma_m16n8k16_bf16(acc[nb * 2][0], acc[nb * 2][1], acc[nb * 2][2], acc[nb * 2][3], a0, a1, a2, a3, b00, b01);
                    mma_m16n8k16_bf16(acc[nb * 2 + 1][0], acc[nb * 2 + 1][1], acc[nb * 2 + 1][2], acc[nb * 2 + 1][3], a0, a1, a2, a3, b10, b11);
                }
            }
            __syncthreads();
        }
    } else {
        constexpr int BK = 32;
        for (int k0 = 0; k0 < K; k0 += BK) {
            #pragma unroll
            for (int idx = tid; idx < BM * BK; idx += 256) {
                const int r = idx / BK;
                const int c = idx % BK;
                const int gm = block_m + r;
                const int gk = k0 + c;
                smem_A[0][r][c] = (gm < M && gk < K) ? A[static_cast<int64_t>(gm) * K + gk] : __float2bfloat16(0.0f);
            }
            #pragma unroll
            for (int idx = tid; idx < BN * BK; idx += 256) {
                const int r = idx / BK;
                const int c = idx % BK;
                const int gn = block_n + r;
                const int gk = k0 + c;
                smem_B[0][r][c] = (gn < N && gk < K) ? B[static_cast<int64_t>(gn) * K + gk] : __float2bfloat16(0.0f);
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int kk = ks * 16;
                const int row_a0 = warp_m * 16 + group_id;
                const int row_a1 = row_a0 + 8;
                const int col_a0 = kk + thread_in_group * 2;
                const int col_a1 = col_a0 + 8;

                const uint32_t a0 = pack_bf16x2(smem_A[0][row_a0][col_a0], smem_A[0][row_a0][col_a0 + 1]);
                const uint32_t a1 = pack_bf16x2(smem_A[0][row_a1][col_a0], smem_A[0][row_a1][col_a0 + 1]);
                const uint32_t a2 = pack_bf16x2(smem_A[0][row_a0][col_a1], smem_A[0][row_a0][col_a1 + 1]);
                const uint32_t a3 = pack_bf16x2(smem_A[0][row_a1][col_a1], smem_A[0][row_a1][col_a1 + 1]);

                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int row_b = warp_n * 32 + ni * 8 + group_id;
                    const uint32_t b0 = pack_bf16x2(smem_B[0][row_b][col_a0], smem_B[0][row_b][col_a0 + 1]);
                    const uint32_t b1 = pack_bf16x2(smem_B[0][row_b][col_a1], smem_B[0][row_b][col_a1 + 1]);
                    mma_m16n8k16_bf16(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3], a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();
        }
    }

    const int gm0 = block_m + warp_m * 16 + group_id;
    const int gm1 = gm0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int gn0 = block_n + warp_n * 32 + ni * 8 + thread_in_group * 2;
        const int gn1 = gn0 + 1;
        if constexpr (!OUT_F32) {
            if (gn1 < N) {
                if (gm0 < M) {
                    *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(C) + static_cast<int64_t>(gm0) * ld_c + col_off + gn0) =
                        __float22bfloat162_rn(make_float2(acc[ni][0], acc[ni][1]));
                }
                if (gm1 < M) {
                    *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(C) + static_cast<int64_t>(gm1) * ld_c + col_off + gn0) =
                        __float22bfloat162_rn(make_float2(acc[ni][2], acc[ni][3]));
                }
                continue;
            }
        } else if (gn1 < N && ((col_off & 1) == 0)) {
            if (gm0 < M) {
                float2* dst0 = reinterpret_cast<float2*>(reinterpret_cast<float*>(C) + static_cast<int64_t>(gm0) * ld_c + col_off + gn0);
                if constexpr (ACCUM) {
                    const float2 prev = *dst0;
                    *dst0 = make_float2(prev.x + acc[ni][0], prev.y + acc[ni][1]);
                } else {
                    *dst0 = make_float2(acc[ni][0], acc[ni][1]);
                }
            }
            if (gm1 < M) {
                float2* dst1 = reinterpret_cast<float2*>(reinterpret_cast<float*>(C) + static_cast<int64_t>(gm1) * ld_c + col_off + gn0);
                if constexpr (ACCUM) {
                    const float2 prev = *dst1;
                    *dst1 = make_float2(prev.x + acc[ni][2], prev.y + acc[ni][3]);
                } else {
                    *dst1 = make_float2(acc[ni][2], acc[ni][3]);
                }
            }
            continue;
        }
        auto write_elem = [&](int r, int c, float val) {
            if (r < M && c < N) {
                const int64_t idx = static_cast<int64_t>(r) * ld_c + col_off + c;
                if constexpr (OUT_F32) {
                    if constexpr (ACCUM) {
                        reinterpret_cast<float*>(C)[idx] += val;
                    } else {
                        reinterpret_cast<float*>(C)[idx] = val;
                    }
                } else {
                    reinterpret_cast<__nv_bfloat16*>(C)[idx] = __float2bfloat16_rn(val);
                }
            }
        };
        write_elem(gm0, gn0, acc[ni][0]);
        write_elem(gm0, gn1, acc[ni][1]);
        write_elem(gm1, gn0, acc[ni][2]);
        write_elem(gm1, gn1, acc[ni][3]);
    }
}

extern "C" __global__ void gemm_bf16_to_bf16_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K
) {
    gemm_bf16_tc_impl<false, false>(A, B, C, M, N, K, N, 0);
}

extern "C" __global__ void gemm_bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K
) {
    gemm_bf16_tc_impl<true, false>(A, B, C, M, N, K, N, 0);
}

extern "C" __global__ void gemm_bf16_to_f32_accum_strided_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K,
    int ld_c,
    int col_off
) {
    gemm_bf16_tc_impl<true, true>(A, B, C, M, N, K, ld_c, col_off);
}

// ============================================================================
// 3. SM120a MXFP8 Quantizer & Full-Rate (967.2 TFLOP/s) Block-Scaled GEMM
//    Quantizes BF16 [M, K] -> F8_E4M3 [M, K] + UE8M0 scales [M, K/32]
// ============================================================================
extern "C" __global__ void quantize_bf16_to_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ scale_out,
    int M, int K
) {
    // 1 warp (32 threads) processes one 32-element MXFP8 block.
    const int k_blocks = K >> 5;
    const int block_idx = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5)
                        + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int total_blocks = M * k_blocks;
    if (block_idx >= total_blocks) {
        return;
    }

    const int64_t elem_idx = static_cast<int64_t>(block_idx) * 32 + lane;
    const float v = __bfloat162float(x[elem_idx]);
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }

    // UE8M0 exponent: smallest power-of-2 >= amax / 448.0 (ceil_log2)
    uint8_t ue8m0 = 127;
    float inv_scale = 1.0f;
    if (amax > 0.0f) {
        // Scale needed: amax / 448.0 -> ceil to power of 2
        const float needed = amax * (1.0f / 448.0f);
        uint32_t bits = __float_as_uint(needed);
        int exp_unbiased = static_cast<int>((bits >> 23) & 0xFF) - 127;
        if ((bits & 0x7FFFFFu) != 0) {
            exp_unbiased += 1;
        }
        int biased = exp_unbiased + 127;
        if (biased < 1) biased = 1;
        if (biased > 254) biased = 254;
        ue8m0 = static_cast<uint8_t>(biased);
        // 2^(-exp_unbiased)
        inv_scale = __uint_as_float(static_cast<uint32_t>(254 - biased) << 23);
    }

    if (lane == 0) {
        scale_out[block_idx] = ue8m0;
    }

    const __nv_fp8_e4m3 q = __nv_fp8_e4m3(v * inv_scale);
    q_out[elem_idx] = *reinterpret_cast<const uint8_t*>(&q);
}

// SM120a MXFP8 Block-Scaled Tensor Core GEMM:
//   A_q: [M, K] (uint8 E4M3), A_s: [M, K/32] (uint8 UE8M0)
//   B_q: [N, K] (uint8 E4M3), B_s: [N, K/32] (uint8 UE8M0)
//   C:   [M, N] (FP32)
//   CTA tile: BM = 64, BN = 64, BK = 32; 8 warps (256 threads).
//   Grid:  (ceil(N / 64), ceil(M / 64), 1)
//   Block: (256, 1, 1)
extern "C" __global__ void gemm_mxfp8_to_f32_kernel(
    const uint8_t* __restrict__ A_q,
    const uint8_t* __restrict__ A_s,
    const uint8_t* __restrict__ B_q,
    const uint8_t* __restrict__ B_s,
    float* __restrict__ C,
    int M, int N, int K
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int STRIDE = BK + 16; // bank-conflict-free 4-byte aligned stride

    __shared__ uint8_t smem_Aq[BM][STRIDE];
    __shared__ uint8_t smem_Bq[BN][STRIDE];
    __shared__ uint8_t smem_As[BM];
    __shared__ uint8_t smem_Bs[BN];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1; // 0..3
    const int warp_n = warp_id & 1;  // 0..1

    const int block_m = static_cast<int>(blockIdx.y) * BM;
    const int block_n = static_cast<int>(blockIdx.x) * BN;
    const int k_blocks = K >> 5;

    float acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        acc[ni][0] = 0.0f;
        acc[ni][1] = 0.0f;
        acc[ni][2] = 0.0f;
        acc[ni][3] = 0.0f;
    }

    const int group_id = lane >> 2;
    const int thread_in_group = lane & 3;

    for (int kb = 0; kb < k_blocks; ++kb) {
        const int k0 = kb * BK;
        #pragma unroll
        for (int idx = tid; idx < BM * BK; idx += 256) {
            const int r = idx / BK;
            const int c = idx % BK;
            const int gm = block_m + r;
            smem_Aq[r][c] = (gm < M) ? A_q[static_cast<int64_t>(gm) * K + k0 + c] : 0u;
        }
        #pragma unroll
        for (int idx = tid; idx < BN * BK; idx += 256) {
            const int r = idx / BK;
            const int c = idx % BK;
            const int gn = block_n + r;
            smem_Bq[r][c] = (gn < N) ? B_q[static_cast<int64_t>(gn) * K + k0 + c] : 0u;
        }
        if (tid < BM) {
            const int gm = block_m + tid;
            smem_As[tid] = (gm < M) ? A_s[static_cast<int64_t>(gm) * k_blocks + kb] : 127u;
        }
        if (tid < BN) {
            const int gn = block_n + tid;
            smem_Bs[tid] = (gn < N) ? B_s[static_cast<int64_t>(gn) * k_blocks + kb] : 127u;
        }
        __syncthreads();

        // Load A[16x32] fragments for m16n8k32:
        // a0: rows 0..7,  k 0..15  (lane (g, t) -> row g,     k = 4*t..4*t+3)
        // a1: rows 8..15, k 0..15  (lane (g, t) -> row g+8,   k = 4*t..4*t+3)
        // a2: rows 0..7,  k 16..31 (lane (g, t) -> row g,     k = 16+4*t..16+4*t+3)
        // a3: rows 8..15, k 16..31 (lane (g, t) -> row g+8,   k = 16+4*t..16+4*t+3)
        const int row_a0 = warp_m * 16 + group_id;
        const int row_a1 = row_a0 + 8;
        const int col0 = thread_in_group * 4;
        const int col1 = col0 + 16;

        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem_Aq[row_a0][col0]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem_Aq[row_a1][col0]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem_Aq[row_a0][col1]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem_Aq[row_a1][col1]);

        // SM120a CuTe SFALayout = ((2,2,8), 32) : ((8,0,1), 16)
        // Even lane (lane & 1 == 0) supplies row = group_id (0..7); odd lane (lane & 1 == 1) supplies row = group_id + 8 (8..15).
        // SFBLayout = ((4,8), 32) : ((0,1), 8) -> all 4 lanes in group_id supply col = group_id (0..7).
        const int row_sfa = warp_m * 16 + group_id + ((lane & 1) << 3);
        const uint32_t sfa = static_cast<uint32_t>(smem_As[row_sfa]);

        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int row_b = warp_n * 32 + ni * 8 + group_id;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem_Bq[row_b][col0]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem_Bq[row_b][col1]);
            const uint32_t sfb = static_cast<uint32_t>(smem_Bs[row_b]);
            mma_m16n8k32_mxfp8(
                acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3],
                a0, a1, a2, a3, b0, b1, sfa, sfb
            );
        }
        __syncthreads();
    }

    const int gm0 = block_m + warp_m * 16 + group_id;
    const int gm1 = gm0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int gn0 = block_n + warp_n * 32 + ni * 8 + thread_in_group * 2;
        const int gn1 = gn0 + 1;
        if (gm0 < M && gn0 < N) C[static_cast<int64_t>(gm0) * N + gn0] = acc[ni][0];
        if (gm0 < M && gn1 < N) C[static_cast<int64_t>(gm0) * N + gn1] = acc[ni][1];
        if (gm1 < M && gn0 < N) C[static_cast<int64_t>(gm1) * N + gn0] = acc[ni][2];
        if (gm1 < M && gn1 < N) C[static_cast<int64_t>(gm1) * N + gn1] = acc[ni][3];
    }
}
