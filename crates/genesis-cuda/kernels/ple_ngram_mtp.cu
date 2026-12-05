// ============================================================================
// Qwen4-GENESIS — PLE (Per-Layer N-Gram Embeddings) Kernels (sm_120a, RTX 5090)
// ============================================================================
// Clean-sheet implementation of Qwen4 Layer 1 PLE (before layers.1.attn_hyper_connection):
//   1. ple_dequant_fp8_kernel:
//        Dequantizes single-cudaMemcpyAsync FP8 E4M3 PLE rows [T, 2048] * weight_scale -> BF16
//   2. ple_norm_gate_and_normconv_kernel:
//        - Grouped Gemma (1+w) norm_key(key_proj(emb)) and norm_query(R) (group_size=2048)
//        - Per-stream dot product g_s = dot(k_s, q_s) / sqrt(2048)
//        - EXACT oracle signed-sqrt (NO copysignf!):
//            sg = (g > 0 ? 1 : (g < 0 ? -1 : 0)) * sqrt(max(|g|, 1e-6))
//        - u = sigmoid(sg) * v ([T, 4, 2048] -> [T, 8192])
//        - Grouped Gemma (1+w) norm_conv(u)
//   3. ple_dilated_conv_inject_kernel + ple_commit_conv_ring_kernel:
//        - Dilated causal conv1d (kernel_size=4, dilation=3, 9-frame ring [9, 8192] BF16)
//        - Position-addressed (pos % 9), transactional read-only during verify / prefill
//        - R += u + silu(conv_out)
// ============================================================================

#include <cuda_bf16.h>
#include <cuda_fp16.h>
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

__device__ __forceinline__ float e4m3_byte_to_f32(uint8_t b) {
    uint16_t packed = static_cast<uint16_t>(b);
    uint32_t h2;
    asm("{ cvt.rn.f16x2.e4m3x2 %0, %1; }\n" : "=r"(h2) : "h"(packed));
    __half2 hh = *reinterpret_cast<const __half2*>(&h2);
    return __half2float(__low2half(hh));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

} // namespace

// ============================================================================
// Kernel 1: ple_dequant_fp8_kernel
// ============================================================================
// Grid: (8, T, 1), Block: (256, 1, 1)  (8 * 256 = 2048)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) ple_dequant_fp8_kernel(
    const uint8_t* ple_fp8,                    // [T, 2048] E4M3
    __nv_bfloat16* ple_emb_out,                // [T, 2048] BF16
    float weight_scale,
    int use_pdl
) {
    (void)use_pdl;
    pdl_wait();
    pdl_launch_dependents();

    const int t = static_cast<int>(blockIdx.y);
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int64_t idx = static_cast<int64_t>(t) * 2048 + c;
    float v = e4m3_byte_to_f32(ple_fp8[idx]) * weight_scale;
    ple_emb_out[idx] = __float2bfloat16(v);

}

// ============================================================================
// Kernel 2: ple_norm_gate_and_normconv_kernel
// ============================================================================
// Fuses all 3 grouped (1+w) RMSNorms (norm_key, norm_query, norm_conv),
// stream dot product, exact signed-sqrt gate (NO copysignf!), and u = sig(sg)*v.
// Grid:  (4, T, 1)    -- 1 CTA per stream s=0..3
// Block: (256, 1, 1)  -- 8 channels per thread (256 * 8 = 2048)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) ple_norm_gate_and_normconv_kernel(
    const __nv_bfloat16* key_raw,                  // [T, 4, 2048] = key_proj(emb)
    const __nv_bfloat16* val_raw,                  // [T, 2048]    = value_proj(emb)
    const __nv_bfloat16* R,                        // [T, 4, 2048]
    const __nv_bfloat16* __restrict__ w_norm_key,  // [4, 2048] Gemma (1+w)
    const __nv_bfloat16* __restrict__ w_norm_qry,  // [4, 2048] Gemma (1+w)
    const __nv_bfloat16* __restrict__ w_norm_conv, // [4, 2048] Gemma (1+w)
    __nv_bfloat16* u_out,                          // [T, 4, 2048]
    __nv_bfloat16* u_norm_out,                     // [T, 4, 2048]
    float eps,
    int use_pdl,
    int kv_row_stride                              // 0 => default (key=8192, val=2048); 10240 => fused!
) {
    (void)use_pdl;
    pdl_wait();
    pdl_launch_dependents();

    const int s = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int64_t ts_off = (static_cast<int64_t>(t) * 4 + s) * 2048;
    const int64_t k_str = (kv_row_stride > 0) ? kv_row_stride : 8192;
    const int64_t v_str = (kv_row_stride > 0) ? kv_row_stride : 2048;
    const __nv_bfloat16* k_ptr = key_raw + static_cast<int64_t>(t) * k_str + s * 2048;
    const __nv_bfloat16* r_ptr = R + ts_off;
    const __nv_bfloat16* v_ptr = val_raw + static_cast<int64_t>(t) * v_str;
    const __nv_bfloat16* wk_ptr = w_norm_key + s * 2048;
    const __nv_bfloat16* wq_ptr = w_norm_qry + s * 2048;
    const __nv_bfloat16* wc_ptr = w_norm_conv + s * 2048;

    float k_reg[8];
    float r_reg[8];
    float sq_k = 0.0f;
    float sq_r = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int c = tid + i * 256;
        float kv = __bfloat162float(k_ptr[c]);
        float rv = __bfloat162float(r_ptr[c]);
        k_reg[i] = kv;
        r_reg[i] = rv;
        sq_k = fmaf(kv, kv, sq_k);
        sq_r = fmaf(rv, rv, sq_r);
    }

    sq_k = warp_reduce_sum(sq_k);
    sq_r = warp_reduce_sum(sq_r);
    __shared__ float s_w1[8];
    __shared__ float s_w2[8];
    __shared__ float s_scalars[4];
    if (lane == 0) {
        s_w1[warp] = sq_k;
        s_w2[warp] = sq_r;
    }
    __syncthreads();

    if (tid == 0) {
        float tk = s_w1[0] + s_w1[1] + s_w1[2] + s_w1[3] + s_w1[4] + s_w1[5] + s_w1[6] + s_w1[7];
        float tr = s_w2[0] + s_w2[1] + s_w2[2] + s_w2[3] + s_w2[4] + s_w2[5] + s_w2[6] + s_w2[7];
        s_scalars[0] = rsqrtf(tk * (1.0f / 2048.0f) + eps);
        s_scalars[1] = rsqrtf(tr * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();

    const float ir_k = s_scalars[0];
    const float ir_r = s_scalars[1];

    // Normalized key & query dot product (matching BF16 intermediate rounding)
    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int c = tid + i * 256;
        float kn = __bfloat162float(__float2bfloat16(k_reg[i] * ir_k * (1.0f + __bfloat162float(wk_ptr[c]))));
        float qn = __bfloat162float(__float2bfloat16(r_reg[i] * ir_r * (1.0f + __bfloat162float(wq_ptr[c]))));
        dot = fmaf(kn, qn, dot);
    }

    dot = warp_reduce_sum(dot);
    if (lane == 0) s_w1[warp] = dot;
    __syncthreads();

    if (tid == 0) {
        float total_dot = s_w1[0] + s_w1[1] + s_w1[2] + s_w1[3] + s_w1[4] + s_w1[5] + s_w1[6] + s_w1[7];
        // Scale by 1 / sqrt(2048) = 0.02209708691207961f
        float g = total_dot * 0.02209708691207961f;
        // CRITICAL ORACLE FIX (NO copysignf!): g == 0.0 MUST produce sg == 0.0!
        float sign_g = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
        float sg = sign_g * sqrtf(fmaxf(fabsf(g), 1e-6f));
        s_scalars[2] = 1.0f / (1.0f + expf(-sg));
    }
    __syncthreads();

    const float sig_g = s_scalars[2];

    // Compute u = sigmoid(sg) * value and RMS of u for norm_conv
    float u_reg[8];
    float sq_u = 0.0f;
    __nv_bfloat16* u_dst = u_out + ts_off;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int c = tid + i * 256;
        float v = __bfloat162float(v_ptr[c]);
        __nv_bfloat16 u_bf = __float2bfloat16(sig_g * v);
        u_dst[c] = u_bf;
        float uf = __bfloat162float(u_bf);
        u_reg[i] = uf;
        sq_u = fmaf(uf, uf, sq_u);
    }

    sq_u = warp_reduce_sum(sq_u);
    if (lane == 0) s_w1[warp] = sq_u;
    __syncthreads();

    if (tid == 0) {
        float tu = s_w1[0] + s_w1[1] + s_w1[2] + s_w1[3] + s_w1[4] + s_w1[5] + s_w1[6] + s_w1[7];
        s_scalars[3] = rsqrtf(tu * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();

    const float ir_u = s_scalars[3];
    __nv_bfloat16* un_dst = u_norm_out + ts_off;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int c = tid + i * 256;
        float un = u_reg[i] * ir_u * (1.0f + __bfloat162float(wc_ptr[c]));
        un_dst[c] = __float2bfloat16(un);
    }

}

// ============================================================================
// Kernel 3A: ple_dilated_conv_inject_kernel
// ============================================================================
// Exact dilated causal conv1d (kernel_size=4, dilation=3, 9-frame ring [9, 8192] BF16):
//   taps at (pos-9, pos-6, pos-3, pos), zero-padded for p < 0!
//   ple_out = u + silu(conv_out), R += ple_out.
//   If commit_inline != 0 AND T == 1, updates conv_ring[pos % 9, c] AFTER reading pos-9.
//   For T > 1 or speculative verify, pass commit_inline = 0 (conv_ring stays 100% READ-ONLY!)
//   and call ple_commit_conv_ring_kernel with n_acc after acceptance!
// Grid:  (32, T, 1)    -- 32 * 256 = 8192 channels
// Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) ple_dilated_conv_inject_kernel(
    const __nv_bfloat16* u_in,                    // [T, 8192]
    const __nv_bfloat16* u_norm_in,               // [T, 8192]
    const __nv_bfloat16* __restrict__ conv_w,     // [8192, 4] BF16 (depthwise conv1d.weight [8192,1,4])
    __nv_bfloat16* conv_ring,                     // [9, 8192] BF16 (indexed by pos % 9)
    __nv_bfloat16* R,                             // [T, 8192] in-place (R += ple_out)
    __nv_bfloat16* ple_out_opt,                   // optional [T, 8192] debug/golden tap
    const int* start_pos_ptr,
    int start_pos_scalar,
    int commit_inline,                            // 1 ONLY when T == 1 and immediate commit desired
    int use_pdl
) {
    (void)use_pdl;
    pdl_wait();
    pdl_launch_dependents();

    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int start_pos = start_pos_ptr ? *start_pos_ptr : start_pos_scalar;
    const int pos = start_pos + t;

    const __nv_bfloat16* w_ptr = conv_w + static_cast<int64_t>(c) * 4;
    const float w0 = __bfloat162float(w_ptr[0]);
    const float w1 = __bfloat162float(w_ptr[1]);
    const float w2 = __bfloat162float(w_ptr[2]);
    const float w3 = __bfloat162float(w_ptr[3]);

    auto read_tap = [&](int p) -> float {
        if (p < 0) return 0.0f;
        if (p >= start_pos) {
            return __bfloat162float(u_norm_in[static_cast<int64_t>(p - start_pos) * 8192 + c]);
        }
        return __bfloat162float(conv_ring[static_cast<int64_t>(p % 9) * 8192 + c]);
    };

    const float x0 = read_tap(pos - 9);
    const float x1 = read_tap(pos - 6);
    const float x2 = read_tap(pos - 3);
    const __nv_bfloat16 x3_bf = u_norm_in[static_cast<int64_t>(t) * 8192 + c];
    const float x3 = __bfloat162float(x3_bf);

    float conv_val = fmaf(w0, x0, fmaf(w1, x1, fmaf(w2, x2, w3 * x3)));
    float silu_c = conv_val / (1.0f + expf(-conv_val));
    float u_val = __bfloat162float(u_in[static_cast<int64_t>(t) * 8192 + c]);
    __nv_bfloat16 ple_bf = __float2bfloat16(u_val + silu_c);

    if (ple_out_opt != nullptr) {
        ple_out_opt[static_cast<int64_t>(t) * 8192 + c] = ple_bf;
    }

    const int64_t r_idx = static_cast<int64_t>(t) * 8192 + c;
    float r_old = __bfloat162float(R[r_idx]);
    R[r_idx] = __float2bfloat16(r_old + __bfloat162float(ple_bf));

    if (commit_inline != 0 && t == 0) {
        conv_ring[static_cast<int64_t>(pos % 9) * 8192 + c] = x3_bf;
    }

}

// ============================================================================
// Kernel 3B: ple_commit_conv_ring_kernel
// ============================================================================
// Commits the last min(9, n_acc) accepted tokens into conv_ring[9, 8192] at (pos % 9).
// Grid: (32, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) ple_commit_conv_ring_kernel(
    const __nv_bfloat16* u_norm_in,               // [W, 8192]
    __nv_bfloat16* conv_ring,                     // [9, 8192]
    const int* start_pos_ptr,
    int start_pos_scalar,
    const int* n_acc_ptr,
    int n_acc_scalar,
    int use_pdl
) {
    (void)use_pdl;
    pdl_wait();
    pdl_launch_dependents();

    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int start_pos = start_pos_ptr ? *start_pos_ptr : start_pos_scalar;
    const int n_acc = n_acc_ptr ? *n_acc_ptr : n_acc_scalar;
    if (n_acc > 0) {
        const int first_t = (n_acc > 9) ? (n_acc - 9) : 0;
        for (int t = first_t; t < n_acc; ++t) {
            int pos = start_pos + t;
            conv_ring[static_cast<int64_t>(pos % 9) * 8192 + c] =
                u_norm_in[static_cast<int64_t>(t) * 8192 + c];
        }
    }

}

// ============================================================================
// Kernel 3C: qwen4_commit_all_rings_kernel (1-Launch Fused 41-CTA Ring Commit!)
// Replaces 41 eager ungraphed commit launches (1 PLE + 30 GDN + 10 QSA = ~0.20 ms)
// with ONE single parallel wave (~3 us), 100% bit-identical to all 41 original kernels!
// Table layout: ptrs[82] = (src_0, dst_0, ..., src_40, dst_40):
//   - bid == 0      : PLE conv_ring (src=d_ple_u_norm [W,8192], dst=ple_conv_ring [9,8192])
//   - bid == 1..30  : GDN conv_ring (src=verify_qkvz [W,12288], dst=conv_ring [4,8192])
//   - bid == 31..40 : QSA tail_raw_k (src=verify_idx_qk [W,640], dst=tail_raw_k [3,128])
// Grid: (41, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) qwen4_commit_all_rings_kernel(
    const uint64_t* __restrict__ ptr_table,       // [82] static device pointers
    const int* start_pos_ptr,
    int start_pos_scalar,
    const int* n_acc_ptr,
    int n_acc_scalar
) {
    pdl_wait();
    pdl_launch_dependents();

    const int bid = static_cast<int>(blockIdx.x); // 0..40
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int start_pos = start_pos_ptr ? *start_pos_ptr : start_pos_scalar;
    const int n_acc = n_acc_ptr ? *n_acc_ptr : n_acc_scalar;
    if (n_acc <= 0) return;

    const __nv_bfloat16* src = reinterpret_cast<const __nv_bfloat16*>(ptr_table[bid * 2]);
    __nv_bfloat16* dst       = reinterpret_cast<__nv_bfloat16*>(ptr_table[bid * 2 + 1]);

    if (bid == 0) {
        // PLE conv_ring [9, 8192] BF16: 256 threads x 4 uint4 = 8192 BF16!
        const int first_t = (n_acc > 9) ? (n_acc - 9) : 0;
        for (int t = first_t; t < n_acc; ++t) {
            const int slot = (start_pos + t) % 9;
            const uint4* s4 = reinterpret_cast<const uint4*>(src + static_cast<int64_t>(t) * 8192);
            uint4* d4       = reinterpret_cast<uint4*>(dst + static_cast<int64_t>(slot) * 8192);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                d4[tid + k * 256] = s4[tid + k * 256];
            }
        }
    } else if (bid <= 30) {
        // 30x GDN conv_ring [4, 8192] BF16 from verify_qkvz [W, 12288]
        const int first_t = (n_acc > 4) ? (n_acc - 4) : 0;
        for (int t = first_t; t < n_acc; ++t) {
            const int slot = (start_pos + t) & 3;
            const uint4* s4 = reinterpret_cast<const uint4*>(src + static_cast<int64_t>(t) * 12288);
            uint4* d4       = reinterpret_cast<uint4*>(dst + static_cast<int64_t>(slot) * 8192);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                d4[tid + k * 256] = s4[tid + k * 256];
            }
        }
    } else {
        // 10x QSA tail_raw_k [3, 128] BF16 from verify_idx_qk [W, 640] (offset +512)
        if (tid < 128) {
            const int rem0    = start_pos & 3;
            const int total   = rem0 + n_acc;
            const int new_rem = total & 3;
            const int base_v  = total - new_rem;
            __nv_bfloat16 staged[3];
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                if (k < new_rem) {
                    const int v_idx = base_v + k;
                    staged[k] = (v_idx < rem0)
                        ? dst[v_idx * 128 + tid]
                        : src[static_cast<int64_t>(v_idx - rem0) * 640 + 512 + tid];
                }
            }
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                if (k < new_rem) {
                    dst[k * 128 + tid] = staged[k];
                }
            }
        }
    }
}

// ============================================================================
// Kernel 4: mtp_pre_fc_norm_kernel
// Exact Qwen4 MTP pre-FC Gemma (1+w) RMSNorms:
//   - blockIdx.x == 0: next_emb [T, 2048] normalized over 2048 -> emb_norm_out [T, 2048]
//   - blockIdx.x == 1: R_39 [T, 8192] normalized UNGROUPED over 8192 -> h_norm_out [T, 8192]
// Grid: (2, T, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) mtp_pre_fc_norm_kernel(
    const __nv_bfloat16* __restrict__ next_emb,  // [T, 2048]
    const __nv_bfloat16* __restrict__ r_39,      // [T, 8192]
    const __nv_bfloat16* __restrict__ w_pne,     // [2048] Gemma (1+w)
    const __nv_bfloat16* __restrict__ w_pnh,     // [8192] Gemma (1+w) UNGROUPED!
    __nv_bfloat16* __restrict__ emb_norm_out,    // [T, 2048]
    __nv_bfloat16* __restrict__ h_norm_out,      // [T, 8192]
    float eps
) {
    pdl_wait();
    pdl_launch_dependents();

    const int mode = static_cast<int>(blockIdx.x); // 0 = emb(2048), 1 = hidden(8192)
    const int t    = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_w[8];
    __shared__ float s_ir;

    if (mode == 0) {
        const __nv_bfloat16* src = next_emb + static_cast<int64_t>(t) * 2048;
        __nv_bfloat16* dst       = emb_norm_out + static_cast<int64_t>(t) * 2048;
        float vals[8];
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = __bfloat162float(src[tid + i * 256]);
            vals[i] = v;
            sq = fmaf(v, v, sq);
        }
        sq = warp_reduce_sum(sq);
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
            const float w = 1.0f + __bfloat162float(__ldg(w_pne + c));
            dst[c] = __float2bfloat16(vals[i] * ir * w);
        }
    } else {
        const __nv_bfloat16* src = r_39 + static_cast<int64_t>(t) * 8192;
        __nv_bfloat16* dst       = h_norm_out + static_cast<int64_t>(t) * 8192;
        float sq = 0.0f;
        for (int c = tid; c < 8192; c += 256) {
            const float v = __bfloat162float(src[c]);
            sq = fmaf(v, v, sq);
        }
        sq = warp_reduce_sum(sq);
        if (lane == 0) s_w[warp] = sq;
        __syncthreads();
        if (tid == 0) {
            const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
            s_ir = rsqrtf(tot * (1.0f / 8192.0f) + eps);
        }
        __syncthreads();
        const float ir = s_ir;
        for (int c = tid; c < 8192; c += 256) {
            const float v = __bfloat162float(src[c]);
            const float w = 1.0f + __bfloat162float(__ldg(w_pnh + c));
            dst[c] = __float2bfloat16(v * ir * w);
        }
    }
}

// ============================================================================
// Kernel 5: mtp_fuse_and_rms_stats_kernel
// fused[t, s, c] = e_proj[t, c] + h_proj[t, s, c], AND computes per-stream inv_rms[t, s]!
// Grid: (4, T, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256) mtp_fuse_and_rms_stats_kernel(
    const __nv_bfloat16* __restrict__ e_proj,    // [T, 2048]
    const __nv_bfloat16* __restrict__ h_proj,    // [T, 4, 2048]
    __nv_bfloat16* __restrict__ fused_out,       // [T, 4, 2048]
    float* __restrict__ inv_rms_out,             // [T, 4]
    float eps
) {
    pdl_wait();
    pdl_launch_dependents();

    const int s    = static_cast<int>(blockIdx.x);
    const int t    = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* ep = e_proj + static_cast<int64_t>(t) * 2048;
    const __nv_bfloat16* hp = h_proj + (static_cast<int64_t>(t) * 4 + s) * 2048;
    __nv_bfloat16* dst      = fused_out + (static_cast<int64_t>(t) * 4 + s) * 2048;

    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = tid + i * 256;
        const __nv_bfloat16 bf = __float2bfloat16(__bfloat162float(ep[c]) + __bfloat162float(hp[c]));
        dst[c] = bf;
        const float f = __bfloat162float(bf);
        sq = fmaf(f, f, sq);
    }
    sq = warp_reduce_sum(sq);
    __shared__ float s_w[8];
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
        inv_rms_out[static_cast<int64_t>(t) * 4 + s] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
}
