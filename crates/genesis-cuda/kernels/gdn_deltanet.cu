#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// ============================================================================
// Qwen4-GENESIS Phase 2 — Kernel 1: Gated DeltaNet (`gdn_deltanet.cu`, 30 Layers)
//   - Canonical V-contiguous FP32 state: S[B, 32, 128_K, 128_V] (128B-aligned)
//   - Coherent 256-bit ld.global.v4.u64 / st.global.v4.u64 on mutable state S
//   - C <= 2 decode: [128 K, 16 V] tile, Grid=(8, 32, B), 128 thr, 16 S-regs/thr
//   - C >= 8 decode: [128 K, 128 V] tile, Grid=(32, B, 1), 256 thr, 64 S-regs/thr
//                    with in-CTA fused plain-w RMSNormGated(sigmoid(z))
//   - Phase-4 Replay-at-Next-Step diary hook (1R + 1W S traffic, 0 snapshots)
//   - Chunk-64 WY prefill keeping (I + T)^-1 triangular solve in FP32
//   - Homogeneous non-cluster PDL (clusterDim = 1)
// ============================================================================

namespace {

struct alignas(32) f32x8 {
    float v[8];
};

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

// Coherent 256-bit load for mutable state S (NEVER ld.global.nc!).
__device__ __forceinline__ f32x8 ld256_coherent_f32x8(const float* ptr) {
    uint64_t a, b, c, d;
#if __CUDA_ARCH__ >= 1000
    asm volatile("ld.global.v4.u64 {%0, %1, %2, %3}, [%4];\n"
                 : "=l"(a), "=l"(b), "=l"(c), "=l"(d)
                 : "l"(ptr)
                 : "memory");
#else
    const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
    uint4 lo = p4[0];
    uint4 hi = p4[1];
    a = static_cast<uint64_t>(lo.x) | (static_cast<uint64_t>(lo.y) << 32);
    b = static_cast<uint64_t>(lo.z) | (static_cast<uint64_t>(lo.w) << 32);
    c = static_cast<uint64_t>(hi.x) | (static_cast<uint64_t>(hi.y) << 32);
    d = static_cast<uint64_t>(hi.z) | (static_cast<uint64_t>(hi.w) << 32);
#endif
    f32x8 out;
    out.v[0] = __uint_as_float(static_cast<uint32_t>(a));
    out.v[1] = __uint_as_float(static_cast<uint32_t>(a >> 32));
    out.v[2] = __uint_as_float(static_cast<uint32_t>(b));
    out.v[3] = __uint_as_float(static_cast<uint32_t>(b >> 32));
    out.v[4] = __uint_as_float(static_cast<uint32_t>(c));
    out.v[5] = __uint_as_float(static_cast<uint32_t>(c >> 32));
    out.v[6] = __uint_as_float(static_cast<uint32_t>(d));
    out.v[7] = __uint_as_float(static_cast<uint32_t>(d >> 32));
    return out;
}

// Coherent 256-bit store for mutable state S.
__device__ __forceinline__ void st256_coherent_f32x8(float* ptr, const f32x8& x) {
    uint64_t a = static_cast<uint64_t>(__float_as_uint(x.v[0])) |
                 (static_cast<uint64_t>(__float_as_uint(x.v[1])) << 32);
    uint64_t b = static_cast<uint64_t>(__float_as_uint(x.v[2])) |
                 (static_cast<uint64_t>(__float_as_uint(x.v[3])) << 32);
    uint64_t c = static_cast<uint64_t>(__float_as_uint(x.v[4])) |
                 (static_cast<uint64_t>(__float_as_uint(x.v[5])) << 32);
    uint64_t d = static_cast<uint64_t>(__float_as_uint(x.v[6])) |
                 (static_cast<uint64_t>(__float_as_uint(x.v[7])) << 32);
#if __CUDA_ARCH__ >= 1000
    asm volatile("st.global.v4.u64 [%4], {%0, %1, %2, %3};\n"
                 :
                 : "l"(a), "l"(b), "l"(c), "l"(d), "l"(ptr)
                 : "memory");
#else
    uint4* p4 = reinterpret_cast<uint4*>(ptr);
    p4[0] = make_uint4(static_cast<uint32_t>(a), static_cast<uint32_t>(a >> 32),
                       static_cast<uint32_t>(b), static_cast<uint32_t>(b >> 32));
    p4[1] = make_uint4(static_cast<uint32_t>(c), static_cast<uint32_t>(c >> 32),
                       static_cast<uint32_t>(d), static_cast<uint32_t>(d >> 32));
#endif
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float softplus_f32(float x) {
    if (x > 20.0f) return x;
    return log1pf(expf(x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

} // namespace

// ============================================================================
// 1. Position-addressed causal depthwise conv1d (k=4, d=1) + SiLU + Q/K/V split
//    Handles decode (T=1..8 with device pos_ptr) and prefill (T=1..N).
//    Grid: (8192 / 256 = 32, T, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void gdn_conv1d_silu_split_kernel(
    const __nv_bfloat16* qkv_in,                   // [T, 8192] mutable activation
    const __nv_bfloat16* __restrict__ conv_w,      // [8192, 4] immutable weight
    __nv_bfloat16* conv_ring,                      // [ring_cap, 8192] mutable ring
    __nv_bfloat16* q_out,                          // [T, 2048]
    __nv_bfloat16* k_out,                          // [T, 2048]
    __nv_bfloat16* v_out,                          // [T, 4096]
    const int32_t* pos_base_ptr,                   // mutable step meta
    int32_t base_pos_arg,
    int32_t T,
    int32_t ring_cap,
    int32_t write_ring                             // 1 = commit current inputs to ring, 0 = read-only verify
) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (c >= 8192 || t >= T) return;
    pdl_wait();
    pdl_launch_dependents();

    const int32_t base_pos = (pos_base_ptr != nullptr) ? (*pos_base_ptr) : base_pos_arg;
    const int32_t pos = base_pos + t;

    // Load 4 conv weights for channel c
    const __nv_bfloat16* wptr = conv_w + static_cast<int64_t>(c) * 4;
    const float w0 = __bfloat162float(wptr[0]);
    const float w1 = __bfloat162float(wptr[1]);
    const float w2 = __bfloat162float(wptr[2]);
    const float w3 = __bfloat162float(wptr[3]);

    // Fetch 4 causal taps [pos-3, pos-2, pos-1, pos].
    // Any tap in [base_pos .. pos] is read directly from `qkv_in` (so ring is read-only safe for T>1!).
    // Any tap in [0 .. base_pos-1] is read from `conv_ring[tap % ring_cap, c]`.
    float x[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int32_t tp = pos - 3 + j;
        if (tp < 0) {
            x[j] = 0.0f;
        } else if (tp >= base_pos) {
            const int32_t dt = tp - base_pos;
            x[j] = __bfloat162float(qkv_in[static_cast<int64_t>(dt) * 8192 + c]);
        } else {
            const int32_t slot = tp % ring_cap;
            x[j] = __bfloat162float(conv_ring[static_cast<int64_t>(slot) * 8192 + c]);
        }
    }

    const float acc = fmaf(w3, x[3], fmaf(w2, x[2], fmaf(w1, x[1], w0 * x[0])));
    const __nv_bfloat16 y = __float2bfloat16_rn(silu_f32(acc));

    if (c < 2048) {
        q_out[static_cast<int64_t>(t) * 2048 + c] = y;
    } else if (c < 4096) {
        k_out[static_cast<int64_t>(t) * 2048 + (c - 2048)] = y;
    } else {
        v_out[static_cast<int64_t>(t) * 4096 + (c - 4096)] = y;
    }

    // Write inline ONLY when T == 1 (1 CTA per channel -> strictly after reading pos-3, zero race!).
    // For T > 1 or speculative verify, pass write_ring = 0 and call gdn_conv1d_commit_ring_kernel.
    if (write_ring && T == 1) {
        const int32_t slot = pos % ring_cap;
        conv_ring[static_cast<int64_t>(slot) * 8192 + c] = qkv_in[static_cast<int64_t>(t) * 8192 + c];
    }
}

extern "C" __global__ void gdn_conv1d_commit_ring_kernel(
    const __nv_bfloat16* qkv_in,                   // [W, in_stride]
    __nv_bfloat16* conv_ring,                      // [ring_cap, 8192]
    const int32_t* pos_base_ptr,
    int32_t base_pos_arg,
    int32_t n_acc,
    int32_t ring_cap,
    int32_t in_stride
) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= 8192 || n_acc <= 0) return;
    pdl_wait();
    pdl_launch_dependents();
    const int32_t base_pos = (pos_base_ptr != nullptr) ? (*pos_base_ptr) : base_pos_arg;
    const int32_t first_t = (n_acc > ring_cap) ? (n_acc - ring_cap) : 0;
    for (int32_t t = first_t; t < n_acc; ++t) {
        const int32_t slot = (base_pos + t) % ring_cap;
        conv_ring[static_cast<int64_t>(slot) * 8192 + c] = qkv_in[static_cast<int64_t>(t) * in_stride + c];
    }
}

// ============================================================================
// 2. C <= 2 Decode Kernel: [128 K, 16 V] tile, 16 S-regs/thread, coherent v4.u64
//    Grid: (8, 32, B) -> 256 CTAs/layer at B=1, Block: (128, 1, 1)
//    Supports Phase-4 Replay-at-Next-Step diary (`k_prev > 0`) with 1R+1W S traffic!
// ============================================================================
extern "C" __global__ void __launch_bounds__(128, 4) gdn_recurrence_decode_c1_kernel(
    float* S_state,                                // [B, 32, 128_K, 128_V] FP32 (V-contiguous)
    const __nv_bfloat16* q_in,                     // [B, 16, 128]
    const __nv_bfloat16* k_in,                     // [B, 16, 128]
    const __nv_bfloat16* v_in,                     // [B, 32, 128]
    const __nv_bfloat16* a_in,                     // [B, 32]
    const __nv_bfloat16* b_in,                     // [B, 32]
    const __nv_bfloat16* __restrict__ A_log,       // [32]
    const __nv_bfloat16* __restrict__ dt_bias,     // [32]
    float* core_out,                               // [B, 32, 128] FP32
    // Phase-4 Replay-at-Next-Step diary (pass nullptr / k_prev=0 for standard W=1)
    const float* diary_k,                          // [B, k_prev, 32, 128] or nullptr
    const float* diary_delta,                      // [B, k_prev, 32, 128] or nullptr
    const float* diary_alpha,                      // [B, k_prev, 32] or nullptr
    int32_t k_prev,
    int32_t write_state                            // 1 = persist updated S, 0 = read-only verify
) {
    const int v_tile = static_cast<int>(blockIdx.x); // 0..7 -> v_base = v_tile * 16
    const int h_v    = static_cast<int>(blockIdx.y); // 0..31
    const int b_idx  = static_cast<int>(blockIdx.z); // 0..B-1
    const int tid    = static_cast<int>(threadIdx.x); // 0..127
    const int h_k    = h_v >> 1; // CRITICAL: repeat_interleave(2), NOT h_v % 16!
    const int v_base = v_tile * 16;

    pdl_wait();
    pdl_launch_dependents();

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_v[16];
    __shared__ float s_red[4][16];
    __shared__ float s_scalars[2]; // [0] = alpha, [1] = beta

    // 1. Load Q[128], K[128] (1 elem per thread) + FP32 L2Norm (`eps = 1e-6`) + Q /= sqrt(128)
    const float q_raw = __bfloat162float(q_in[(static_cast<int64_t>(b_idx) * 16 + h_k) * 128 + tid]);
    const float k_raw = __bfloat162float(k_in[(static_cast<int64_t>(b_idx) * 16 + h_k) * 128 + tid]);
    float q_sq = warp_reduce_sum(q_raw * q_raw);
    float k_sq = warp_reduce_sum(k_raw * k_raw);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    if (lane_id == 0) {
        s_red[warp_id][0] = q_sq;
        s_red[warp_id][1] = k_sq;
    }
    if (tid < 16) {
        s_v[tid] = __bfloat162float(v_in[(static_cast<int64_t>(b_idx) * 32 + h_v) * 128 + v_base + tid]);
    }
    if (tid == 0) {
        const float a_val = __bfloat162float(a_in[static_cast<int64_t>(b_idx) * 32 + h_v]);
        const float b_val = __bfloat162float(b_in[static_cast<int64_t>(b_idx) * 32 + h_v]);
        const float alog  = __bfloat162float(A_log[h_v]);
        const float dtb   = __bfloat162float(dt_bias[h_v]);
        const float g     = -expf(alog) * softplus_f32(a_val + dtb);
        s_scalars[0] = expf(g);
        s_scalars[1] = sigmoid_f32(b_val);
    }
    __syncthreads();

    const float tot_q_sq = s_red[0][0] + s_red[1][0] + s_red[2][0] + s_red[3][0];
    const float tot_k_sq = s_red[0][1] + s_red[1][1] + s_red[2][1] + s_red[3][1];
    // Q *= 1/sqrt(128) = 0.08838834764831845f AFTER FP32 L2Norm!
    s_q[tid] = q_raw * rsqrtf(tot_q_sq + 1e-6f) * 0.08838834764831845f;
    s_k[tid] = k_raw * rsqrtf(tot_k_sq + 1e-6f);
    __syncthreads();

    // 2. Map 128 threads -> 64 k-pairs x 2 v-halves (each thread owns 2 k-rows x 8 contiguous v-cols = 16 FP32 regs!)
    const int k0    = tid >> 1;      // 0..63
    const int k1    = k0 + 64;       // 64..127
    const int v_off = (tid & 1) * 8; // 0 or 8 within v_tile

    float* S_head = S_state + (static_cast<int64_t>(b_idx) * 32 + h_v) * 16384;
    f32x8 s0 = ld256_coherent_f32x8(S_head + static_cast<int64_t>(k0) * 128 + v_base + v_off);
    f32x8 s1 = ld256_coherent_f32x8(S_head + static_cast<int64_t>(k1) * 128 + v_base + v_off);

    // 3. Optional Phase-4 Replay-at-Next-Step diary (elementwise in registers, 0 extra S loads!)
    if (k_prev > 0 && diary_k != nullptr && diary_delta != nullptr && diary_alpha != nullptr) {
        for (int r = 0; r < k_prev; ++r) {
            const float a_r  = diary_alpha[(static_cast<int64_t>(b_idx) * k_prev + r) * 32 + h_v];
            const int64_t kb = ((static_cast<int64_t>(b_idx) * k_prev + r) * 32 + h_v) * 128;
            const float kr0  = diary_k[kb + k0];
            const float kr1  = diary_k[kb + k1];
            const f32x8 dr   = ld256_coherent_f32x8(diary_delta + kb + v_base + v_off);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                s0.v[j] = fmaf(a_r, s0.v[j], kr0 * dr.v[j]);
                s1.v[j] = fmaf(a_r, s1.v[j], kr1 * dr.v[j]);
            }
        }
    }

    // 4. Decay S and compute kv_mem = S^T @ k
    const float alpha = s_scalars[0];
    const float beta  = s_scalars[1];
    const float kv_k0 = s_k[k0];
    const float kv_k1 = s_k[k1];
    const float qv_q0 = s_q[k0];
    const float qv_q1 = s_q[k1];

    float kv_acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        s0.v[j] *= alpha;
        s1.v[j] *= alpha;
        kv_acc[j] = fmaf(s1.v[j], kv_k1, s0.v[j] * kv_k0);
        // Reduce across the 16 k-threads inside each warp (stride 2 because lane&1 is v_half!)
        kv_acc[j] += __shfl_xor_sync(0xffffffffu, kv_acc[j], 16);
        kv_acc[j] += __shfl_xor_sync(0xffffffffu, kv_acc[j], 8);
        kv_acc[j] += __shfl_xor_sync(0xffffffffu, kv_acc[j], 4);
        kv_acc[j] += __shfl_xor_sync(0xffffffffu, kv_acc[j], 2);
    }
    if ((lane_id >> 1) == 0) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            s_red[warp_id][v_off + j] = kv_acc[j];
        }
    }
    __syncthreads();

    // 5. Delta update S += k (x) delta, store updated S coherently, and compute o = S^T @ q
    float o_acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float kv_m = s_red[0][v_off + j] + s_red[1][v_off + j] +
                           s_red[2][v_off + j] + s_red[3][v_off + j];
        const float delta = beta * (s_v[v_off + j] - kv_m);
        s0.v[j] = fmaf(kv_k0, delta, s0.v[j]);
        s1.v[j] = fmaf(kv_k1, delta, s1.v[j]);
        o_acc[j] = fmaf(s1.v[j], qv_q1, s0.v[j] * qv_q0);
    }

    if (write_state) {
        st256_coherent_f32x8(S_head + static_cast<int64_t>(k0) * 128 + v_base + v_off, s0);
        st256_coherent_f32x8(S_head + static_cast<int64_t>(k1) * 128 + v_base + v_off, s1);
    }

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        o_acc[j] += __shfl_xor_sync(0xffffffffu, o_acc[j], 16);
        o_acc[j] += __shfl_xor_sync(0xffffffffu, o_acc[j], 8);
        o_acc[j] += __shfl_xor_sync(0xffffffffu, o_acc[j], 4);
        o_acc[j] += __shfl_xor_sync(0xffffffffu, o_acc[j], 2);
    }
    __syncthreads();
    if ((lane_id >> 1) == 0) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            s_red[warp_id][v_off + j] = o_acc[j];
        }
    }
    __syncthreads();

    if (tid < 16) {
        const float o_val = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
        core_out[(static_cast<int64_t>(b_idx) * 32 + h_v) * 128 + v_base + tid] = o_val;
    }
    __syncthreads();
}

// ============================================================================
// 3. Plain-w RMSNormGated(o, z, act=sigmoid) — SOLE Qwen4 RMSNorm without +1!
//    Grid: (32, T, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ void gdn_rmsnorm_gated_sigmoid_kernel(
    const float* core_out,                         // [T, 32, 128] FP32
    const __nv_bfloat16* z_in,                     // [T, 32, 128] BF16
    const __nv_bfloat16* __restrict__ norm_w,      // [128] BF16 (PLAIN w, NO +1!)
    __nv_bfloat16* out_bf16,                       // [T, 32, 128] BF16
    int32_t T
) {
    const int h_v = static_cast<int>(blockIdx.x); // 0..31
    const int t   = static_cast<int>(blockIdx.y); // 0..T-1
    const int d   = static_cast<int>(threadIdx.x); // 0..127
    if (t >= T) return;
    pdl_wait();
    pdl_launch_dependents();

    __shared__ float s_wsum[4];
    const int64_t idx = (static_cast<int64_t>(t) * 32 + h_v) * 128 + d;
    // Match modeling_qwen4_moe.py: core_attn_out is cast to bf16 before RMSNormGated!
    const float o_f = __bfloat162float(__float2bfloat16_rn(core_out[idx]));
    const float sq  = warp_reduce_sum(o_f * o_f);
    if ((d & 31) == 0) {
        s_wsum[d >> 5] = sq;
    }
    __syncthreads();
    const float mean_sq = (s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3]) * (1.0f / 128.0f);
    const float inv_rms = rsqrtf(mean_sq + 1e-6f);
    const float normed_bf16 = __bfloat162float(__float2bfloat16_rn(o_f * inv_rms));
    const float w = __bfloat162float(norm_w[d]); // PLAIN w (NO +1)!
    const float z = __bfloat162float(z_in[idx]);
    const float res = (w * normed_bf16) * sigmoid_f32(z);
    out_bf16[idx] = __float2bfloat16_rn(res);
}

// ============================================================================
// 4. C >= 8 Decode Kernel: [128 K, 128 V] single-CTA per (h_v, b) with in-CTA
//    fused plain-w RMSNormGated(sigmoid(z))!
//    Grid: (32, B, 1), Block: (256, 1, 1), 64 S-regs/thread (0 spills!)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 2) gdn_recurrence_decode_c8_fused_kernel(
    float* S_state,                                // [B, 32, 128_K, 128_V] FP32
    const __nv_bfloat16* q_in,                     // [B, 16, 128]
    const __nv_bfloat16* k_in,                     // [B, 16, 128]
    const __nv_bfloat16* v_in,                     // [B, 32, 128]
    const __nv_bfloat16* z_in,                     // [B, 32, 128]
    const __nv_bfloat16* a_in,                     // [B, 32]
    const __nv_bfloat16* b_in,                     // [B, 32]
    const __nv_bfloat16* __restrict__ A_log,       // [32]
    const __nv_bfloat16* __restrict__ dt_bias,     // [32]
    const __nv_bfloat16* __restrict__ norm_w,      // [128] PLAIN w (NO +1!)
    __nv_bfloat16* out_bf16,                       // [B, 32, 128] BF16
    int32_t write_state
) {
    const int h_v   = static_cast<int>(blockIdx.x); // 0..31
    const int b_idx = static_cast<int>(blockIdx.y); // 0..B-1
    const int tid   = static_cast<int>(threadIdx.x); // 0..255
    const int h_k   = h_v >> 1;
    pdl_wait();
    pdl_launch_dependents();

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_v[128];
    __shared__ float s_buf[128];
    __shared__ float s_red[8];
    __shared__ float s_scalars[2];

    // 1. Load Q, K, V and compute L2 norms
    if (tid < 128) {
        const float qr = __bfloat162float(q_in[(static_cast<int64_t>(b_idx) * 16 + h_k) * 128 + tid]);
        const float kr = __bfloat162float(k_in[(static_cast<int64_t>(b_idx) * 16 + h_k) * 128 + tid]);
        s_q[tid] = qr;
        s_k[tid] = kr;
        s_v[tid] = __bfloat162float(v_in[(static_cast<int64_t>(b_idx) * 32 + h_v) * 128 + tid]);
        const float qsq = warp_reduce_sum(qr * qr);
        const float ksq = warp_reduce_sum(kr * kr);
        if ((tid & 31) == 0) {
            s_red[tid >> 5] = qsq;
            s_red[4 + (tid >> 5)] = ksq;
        }
    } else if (tid == 128) {
        const float av = __bfloat162float(a_in[static_cast<int64_t>(b_idx) * 32 + h_v]);
        const float bv = __bfloat162float(b_in[static_cast<int64_t>(b_idx) * 32 + h_v]);
        const float g  = -expf(__bfloat162float(A_log[h_v])) * softplus_f32(av + __bfloat162float(dt_bias[h_v]));
        s_scalars[0] = expf(g);
        s_scalars[1] = sigmoid_f32(bv);
    }
    __syncthreads();

    if (tid < 128) {
        const float qinv = rsqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3] + 1e-6f) * 0.08838834764831845f;
        const float kinv = rsqrtf(s_red[4] + s_red[5] + s_red[6] + s_red[7] + 1e-6f);
        s_q[tid] *= qinv;
        s_k[tid] *= kinv;
    }
    __syncthreads();

    // 2. Partition [128 K, 128 V] across 256 threads:
    //    Each thread owns 16 K-rows x 4 V-cols? Better for coherent v4.u64:
    //    16 V-groups (v_off = (tid & 15) * 8 -> 8 contiguous V-cols!) x 16 K-groups (k_g = tid >> 4 -> 8 K-rows each!).
    //    8 K-rows x 8 V-cols = 64 FP32 S-regs/thread, every load/store is coherent v4.u64!
    const int v_off = (tid & 15) * 8; // 0, 8, ..., 120
    const int k_g   = tid >> 4;       // 0..15 (16 k-groups, each owns k = k_g + p*16, p=0..7)
    const float alpha = s_scalars[0];
    const float beta  = s_scalars[1];
    float* S_head = S_state + (static_cast<int64_t>(b_idx) * 32 + h_v) * 16384;

    f32x8 sr[8];
    float kv_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int kr = k_g + p * 16;
        sr[p] = ld256_coherent_f32x8(S_head + static_cast<int64_t>(kr) * 128 + v_off);
        const float kv = s_k[kr];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sr[p].v[j] *= alpha;
            kv_acc[j] = fmaf(sr[p].v[j], kv, kv_acc[j]);
        }
    }

    // Reduce kv_acc across 16 k_g groups via SMEM (reusing s_buf + warp shuffle across k_g_lo = tid>>4 & 1)
    // Within each warp: lanes 0..15 have k_g = 2*w, lanes 16..31 have k_g = 2*w + 1 (same v_off = lane&15!).
    __shared__ float s_kg_red[8][128]; // 4 KiB
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        kv_acc[j] += __shfl_xor_sync(0xffffffffu, kv_acc[j], 16);
    }
    if ((tid & 16) == 0) {
        const int w = tid >> 5;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            s_kg_red[w][v_off + j] = kv_acc[j];
        }
    }
    __syncthreads();

    float delta[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_kg_red[w][v_off + j];
        delta[j] = beta * (s_v[v_off + j] - tot);
    }

    float o_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int kr = k_g + p * 16;
        const float kv = s_k[kr];
        const float qv = s_q[kr];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sr[p].v[j] = fmaf(kv, delta[j], sr[p].v[j]);
            o_acc[j] = fmaf(sr[p].v[j], qv, o_acc[j]);
        }
        if (write_state) {
            st256_coherent_f32x8(S_head + static_cast<int64_t>(kr) * 128 + v_off, sr[p]);
        }
    }

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        o_acc[j] += __shfl_xor_sync(0xffffffffu, o_acc[j], 16);
    }
    __syncthreads();
    if ((tid & 16) == 0) {
        const int w = tid >> 5;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            s_kg_red[w][v_off + j] = o_acc[j];
        }
    }
    __syncthreads();

    // In-CTA fused plain-w RMSNormGated(sigmoid(z))
    if (tid < 128) {
        float o_val = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) o_val += s_kg_red[w][tid];
        o_val = __bfloat162float(__float2bfloat16_rn(o_val));
        s_buf[tid] = o_val;
        const float wsq = warp_reduce_sum(o_val * o_val);
        if ((tid & 31) == 0) s_red[tid >> 5] = wsq;
    }
    __syncthreads();

    if (tid < 128) {
        const float inv_rms = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + 1e-6f);
        const float normed = __bfloat162float(__float2bfloat16_rn(s_buf[tid] * inv_rms));
        const int64_t idx = (static_cast<int64_t>(b_idx) * 32 + h_v) * 128 + tid;
        const float res = (__bfloat162float(norm_w[tid]) * normed) * sigmoid_f32(__bfloat162float(z_in[idx]));
        out_bf16[idx] = __float2bfloat16_rn(res);
    }
    __syncthreads();
}

// ============================================================================
// 5. Chunked WY Prefill Kernel (C = 16 exact associative WY chunks, keeps
//    (I + T)^-1 triangular solve in FP32 with safe exp(G_t - G_i) for i <= t
//    and 100%-coalesced V-contiguous FP32 S updates; 0 spills!).
//    Grid: (32, 1, 1) -> 1 CTA per value head h_v, Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(128, 2) gdn_prefill_chunk_wy_kernel(
    float* S_state,                                // [32, 128_K, 128_V] FP32 (updated in place)
    const __nv_bfloat16* q_in,                     // [T, 16, 128]
    const __nv_bfloat16* k_in,                     // [T, 16, 128]
    const __nv_bfloat16* v_in,                     // [T, 32, 128]
    const __nv_bfloat16* a_in,                     // [T, 32]
    const __nv_bfloat16* b_in,                     // [T, 32]
    const __nv_bfloat16* __restrict__ A_log,       // [32]
    const __nv_bfloat16* __restrict__ dt_bias,     // [32]
    float* core_out,                               // [T, 32, 128] FP32
    int32_t T
) {
    constexpr int C = 16;
    const int h_v = static_cast<int>(blockIdx.x); // 0..31
    const int h_k = h_v >> 1;
    const int tid = static_cast<int>(threadIdx.x); // 0..127 (owns col = tid!)
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    pdl_wait();
    pdl_launch_dependents();

    const float exp_alog = expf(__bfloat162float(A_log[h_v]));
    const float dtb = __bfloat162float(dt_bias[h_v]);
    float* S_head = S_state + static_cast<int64_t>(h_v) * 16384;

    __shared__ float s_Q[C][128];   // 8 KiB
    __shared__ float s_K[C][128];   // 8 KiB
    __shared__ float s_W[C][128];   // 8 KiB (W = (I+L)^-1 (beta*exp(G)*K))
    __shared__ float s_L[C][C];     // 1 KiB (strictly lower triangular WY matrix)
    __shared__ float s_P[C][C];     // 1 KiB (lower triangular QK^T * exp(G_t - G_i))
    __shared__ float s_G[C];        // cumulative log-decay
    __shared__ float s_beta[C];
    __shared__ float s_red[8];

    for (int t0 = 0; t0 < T; t0 += C) {
        const int len = (T - t0 < C) ? (T - t0) : C;

        // 1. Load Q, K, V for chunk [t0 .. t0 + len), L2-norm Q & K in FP32, Q /= sqrt(128)
        float u_col[C]; // Thread tid owns column `tid` of U -> V_new across t=0..C-1!
        #pragma unroll
        for (int t = 0; t < C; ++t) {
            u_col[t] = 0.0f;
        }
        if (tid < len) {
            const int tt = t0 + tid;
            const float av = __bfloat162float(a_in[static_cast<int64_t>(tt) * 32 + h_v]);
            const float bv = __bfloat162float(b_in[static_cast<int64_t>(tt) * 32 + h_v]);
            s_beta[tid] = sigmoid_f32(bv);
            s_G[tid] = -exp_alog * softplus_f32(av + dtb);
        }
        __syncthreads();
        if (tid == 0) {
            float acc_g = 0.0f;
            for (int t = 0; t < len; ++t) {
                acc_g += s_G[t];
                s_G[t] = acc_g;
            }
        }
        __syncthreads();

        for (int t = 0; t < len; ++t) {
            const int tt = t0 + t;
            const float qr = __bfloat162float(q_in[(static_cast<int64_t>(tt) * 16 + h_k) * 128 + tid]);
            const float kr = __bfloat162float(k_in[(static_cast<int64_t>(tt) * 16 + h_k) * 128 + tid]);
            const float vr = __bfloat162float(v_in[(static_cast<int64_t>(tt) * 32 + h_v) * 128 + tid]);
            const float qsq = warp_reduce_sum(qr * qr);
            const float ksq = warp_reduce_sum(kr * kr);
            if (lane_id == 0) {
                s_red[warp_id] = qsq;
                s_red[4 + warp_id] = ksq;
            }
            __syncthreads();
            const float qn = qr * rsqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3] + 1e-6f) * 0.08838834764831845f;
            const float kn = kr * rsqrtf(s_red[4] + s_red[5] + s_red[6] + s_red[7] + 1e-6f);
            const float bt = s_beta[t];
            const float eg = expf(s_G[t]);
            s_Q[t][tid] = qn;
            s_K[t][tid] = kn;
            s_W[t][tid] = bt * eg * kn;
            u_col[t] = bt * vr;
            __syncthreads();
        }

        // 2. Build lower-triangular L[t, i] (i < t) and P[t, i] (i <= t) using safe exp(G_t - G_i)
        //    128 threads = 4 warps; each warp handles (t, i) pairs across 128 dims via warp_reduce_sum.
        for (int pair = warp_id; pair < len * len; pair += 4) {
            const int t = pair / len;
            const int i = pair % len;
            if (i <= t) {
                float dot_kk = 0.0f;
                float dot_qk = 0.0f;
                #pragma unroll
                for (int k = lane_id; k < 128; k += 32) {
                    const float ki = s_K[i][k];
                    dot_kk = fmaf(s_K[t][k], ki, dot_kk);
                    dot_qk = fmaf(s_Q[t][k], ki, dot_qk);
                }
                dot_kk = warp_reduce_sum(dot_kk);
                dot_qk = warp_reduce_sum(dot_qk);
                if (lane_id == 0) {
                    const float pdecay = expf(s_G[t] - s_G[i]); // safe: i <= t => G_t - G_i <= 0!
                    s_L[t][i] = (i < t) ? (s_beta[t] * dot_kk * pdecay) : 0.0f;
                    s_P[t][i] = dot_qk * pdecay;
                }
            } else if (lane_id == 0) {
                s_L[t][i] = 0.0f;
                s_P[t][i] = 0.0f;
            }
        }
        __syncthreads();

        // 3. Exact FP32 unit-lower-triangular forward substitution:
        //    (I + L) U = beta * V  (in thread-local u_col[0..len-1])
        //    (I + L) W = beta * exp(G) * K (in s_W[0..len-1][tid])
        for (int t = 1; t < len; ++t) {
            float ut = u_col[t];
            float wt = s_W[t][tid];
            for (int i = 0; i < t; ++i) {
                const float lti = s_L[t][i];
                ut = fmaf(-lti, u_col[i], ut);
                wt = fmaf(-lti, s_W[i][tid], wt);
            }
            u_col[t] = ut;
            s_W[t][tid] = wt;
        }
        __syncthreads();

        // 4. Stream S[:, tid] once to compute WS = W @ S and QS = (Q * exp(G)) @ S
        float ws[C];
        float qs[C];
        #pragma unroll
        for (int t = 0; t < C; ++t) {
            ws[t] = 0.0f;
            qs[t] = 0.0f;
        }
        for (int k = 0; k < 128; ++k) {
            const float s_kv = S_head[static_cast<int64_t>(k) * 128 + tid];
            for (int t = 0; t < len; ++t) {
                ws[t] = fmaf(s_W[t][k], s_kv, ws[t]);
                qs[t] = fmaf(s_Q[t][k], s_kv, qs[t]);
            }
        }

        // 5. V_new[t, tid] = U[t, tid] - WS[t]; O[t, tid] = exp(G_t) * QS[t] + sum_{i<=t} P[t, i] * V_new[i, tid]
        for (int t = 0; t < len; ++t) {
            u_col[t] -= ws[t];
        }
        for (int t = 0; t < len; ++t) {
            float o_val = qs[t] * expf(s_G[t]);
            for (int i = 0; i <= t; ++i) {
                o_val = fmaf(s_P[t][i], u_col[i], o_val);
            }
            core_out[(static_cast<int64_t>(t0 + t) * 32 + h_v) * 128 + tid] = o_val;
        }

        // 6. Update S_head[:, tid] = exp(G_{len-1}) * S + sum_t (k[t] * exp(G_{len-1} - G_t)) * V_new[t, tid]
        const float g_last = s_G[len - 1];
        const float chunk_decay = expf(g_last);
        // Scale s_K in place with exp(g_last - G_t)
        for (int t = 0; t < len; ++t) {
            s_K[t][tid] *= expf(g_last - s_G[t]);
        }
        __syncthreads();

        for (int k = 0; k < 128; ++k) {
            float s_kv = S_head[static_cast<int64_t>(k) * 128 + tid] * chunk_decay;
            for (int t = 0; t < len; ++t) {
                s_kv = fmaf(s_K[t][k], u_col[t], s_kv);
            }
            S_head[static_cast<int64_t>(k) * 128 + tid] = s_kv;
        }
        __syncthreads();
    }
}

// ============================================================================
// 6. T == 1 Fused Conv1d(ring_cap=4) + SiLU + GDN C=1 Recurrence Kernel!
//    Eliminates 30 gdn_conv1d_silu_split launches per step (-0.115 ms)!
//    Uses ring_cap = 4 so write slot (pos & 3) is 100% DISJOINT from all 3
//    read slots {(pos-3)&3, (pos-2)&3, (pos-1)&3} -> ZERO cross-CTA races!
//    Grid: (8, 32, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(128, 4) gdn_conv1d_recurrence_decode_c1_kernel(
    float* S_state,                                // [32, 128_K, 128_V] FP32
    const __nv_bfloat16* qkv_in,                   // [8192] BF16
    const __nv_bfloat16* __restrict__ conv_w,      // [8192, 4] BF16
    __nv_bfloat16* conv_ring,                      // [4, 8192] BF16 (ring_cap == 4!)
    const __nv_bfloat16* a_in,                     // [32] BF16
    const __nv_bfloat16* b_in,                     // [32] BF16
    const __nv_bfloat16* __restrict__ A_log,       // [32] BF16
    const __nv_bfloat16* __restrict__ dt_bias,     // [32] BF16
    float* core_out,                               // [32, 128] FP32
    // Optional atomic last-tile fused plain-w RMSNormGated(sigmoid(z)) (eliminates 30 launches!)
    const __nv_bfloat16* z_in_opt,                 // [32, 128] BF16 or nullptr
    const __nv_bfloat16* __restrict__ norm_w_opt,  // [128] BF16 plain w (NO +1!) or nullptr
    __nv_bfloat16* normed_out_opt,                 // [32, 128] BF16 or nullptr
    float* head_sq_opt,                            // [32] FP32 zero-init scratch or nullptr
    int32_t* head_done_opt,                        // [32] I32 zero-init scratch or nullptr
    const int32_t* pos_base_ptr,
    int32_t base_pos_arg
) {
    const int v_tile = static_cast<int>(blockIdx.x); // 0..7
    const int h_v    = static_cast<int>(blockIdx.y); // 0..31
    const int tid    = static_cast<int>(threadIdx.x); // 0..127
    const int h_k    = h_v >> 1;
    const int v_base = v_tile * 16;

    // Pre-issue coherent S_head reads? Wait: S_state is mutable (same layer across steps),
    // so read S_state AFTER pdl_wait(). Preload immutable conv_w for q & k BEFORE pdl_wait()!
    const int c_q = h_k * 128 + tid;
    const int c_k = 2048 + c_q;
    const uint64_t wq_raw = __ldg(reinterpret_cast<const uint64_t*>(conv_w + static_cast<int64_t>(c_q) * 4));
    const uint64_t wk_raw = __ldg(reinterpret_cast<const uint64_t*>(conv_w + static_cast<int64_t>(c_k) * 4));

    pdl_wait();
    pdl_launch_dependents();

    const int32_t pos = (pos_base_ptr != nullptr) ? (*pos_base_ptr) : base_pos_arg;
    const int32_t s_m3 = (pos - 3) & 3;
    const int32_t s_m2 = (pos - 2) & 3;
    const int32_t s_m1 = (pos - 1) & 3;
    const int32_t s_cur = pos & 3;

    auto conv_tap = [&](int c, uint64_t w4_raw, bool do_write_ring) -> float {
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w4_raw);
        float2 w01 = __bfloat1622float2(w2[0]);
        float2 w23 = __bfloat1622float2(w2[1]);
        float x0 = (pos >= 3) ? __bfloat162float(conv_ring[static_cast<int64_t>(s_m3) * 8192 + c]) : 0.0f;
        float x1 = (pos >= 2) ? __bfloat162float(conv_ring[static_cast<int64_t>(s_m2) * 8192 + c]) : 0.0f;
        float x2 = (pos >= 1) ? __bfloat162float(conv_ring[static_cast<int64_t>(s_m1) * 8192 + c]) : 0.0f;
        __nv_bfloat16 x3_bf = qkv_in[c];
        float x3 = __bfloat162float(x3_bf);
        if (do_write_ring) {
            conv_ring[static_cast<int64_t>(s_cur) * 8192 + c] = x3_bf;
        }
        float acc = fmaf(w23.y, x3, fmaf(w23.x, x2, fmaf(w01.y, x1, w01.x * x0)));
        return __bfloat162float(__float2bfloat16_rn(silu_f32(acc)));
    };

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_v[16];
    __shared__ float s_red[4][16];
    __shared__ float s_scalars[2];

    const bool write_qk = (v_tile == 0 && (h_v & 1) == 0);
    const float q_raw = conv_tap(c_q, wq_raw, write_qk);
    const float k_raw = conv_tap(c_k, wk_raw, write_qk);

    float q_sq = warp_reduce_sum(q_raw * q_raw);
    float k_sq = warp_reduce_sum(k_raw * k_raw);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    if (lane_id == 0) {
        s_red[warp_id][0] = q_sq;
        s_red[warp_id][1] = k_sq;
    }
    if (tid < 16) {
        const int c_v = 4096 + h_v * 128 + v_base + tid;
        const uint64_t wv_raw = __ldg(reinterpret_cast<const uint64_t*>(conv_w + static_cast<int64_t>(c_v) * 4));
        s_v[tid] = conv_tap(c_v, wv_raw, true);
    }
    if (tid == 0) {
        const float a_val = __bfloat162float(a_in[h_v]);
        const float b_val = __bfloat162float(b_in[h_v]);
        const float alog  = __bfloat162float(__ldg(A_log + h_v));
        const float dtb   = __bfloat162float(__ldg(dt_bias + h_v));
        const float g     = -expf(alog) * softplus_f32(a_val + dtb);
        s_scalars[0] = expf(g);
        s_scalars[1] = sigmoid_f32(b_val);
    }
    __syncthreads();

    const float tot_q_sq = s_red[0][0] + s_red[1][0] + s_red[2][0] + s_red[3][0];
    const float tot_k_sq = s_red[0][1] + s_red[1][1] + s_red[2][1] + s_red[3][1];
    s_q[tid] = q_raw * rsqrtf(tot_q_sq + 1e-6f) * 0.08838834764831845f;
    s_k[tid] = k_raw * rsqrtf(tot_k_sq + 1e-6f);
    __syncthreads();

    const int k0    = tid >> 1;
    const int k1    = k0 + 64;
    const int v_off = (tid & 1) * 8;

    float* S_head = S_state + static_cast<int64_t>(h_v) * 16384;
    f32x8 s0 = ld256_coherent_f32x8(S_head + static_cast<int64_t>(k0) * 128 + v_base + v_off);
    f32x8 s1 = ld256_coherent_f32x8(S_head + static_cast<int64_t>(k1) * 128 + v_base + v_off);

    const float alpha = s_scalars[0];
    const float beta  = s_scalars[1];
    const float kv_k0 = s_k[k0];
    const float kv_k1 = s_k[k1];
    const float qv_q0 = s_q[k0];
    const float qv_q1 = s_q[k1];

    float kv_acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        s0.v[j] *= alpha;
        s1.v[j] *= alpha;
        kv_acc[j] = fmaf(s1.v[j], kv_k1, s0.v[j] * kv_k0);
        kv_acc[j] += __shfl_xor_sync(0xffffffffu, kv_acc[j], 16);
        kv_acc[j] += __shfl_xor_sync(0xffffffffu, kv_acc[j], 8);
        kv_acc[j] += __shfl_xor_sync(0xffffffffu, kv_acc[j], 4);
        kv_acc[j] += __shfl_xor_sync(0xffffffffu, kv_acc[j], 2);
    }
    if ((lane_id >> 1) == 0) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            s_red[warp_id][v_off + j] = kv_acc[j];
        }
    }
    __syncthreads();

    float o_acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float kv_m = s_red[0][v_off + j] + s_red[1][v_off + j] +
                           s_red[2][v_off + j] + s_red[3][v_off + j];
        const float delta = beta * (s_v[v_off + j] - kv_m);
        s0.v[j] = fmaf(kv_k0, delta, s0.v[j]);
        s1.v[j] = fmaf(kv_k1, delta, s1.v[j]);
        o_acc[j] = fmaf(s1.v[j], qv_q1, s0.v[j] * qv_q0);
    }

    st256_coherent_f32x8(S_head + static_cast<int64_t>(k0) * 128 + v_base + v_off, s0);
    st256_coherent_f32x8(S_head + static_cast<int64_t>(k1) * 128 + v_base + v_off, s1);

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        o_acc[j] += __shfl_xor_sync(0xffffffffu, o_acc[j], 16);
        o_acc[j] += __shfl_xor_sync(0xffffffffu, o_acc[j], 8);
        o_acc[j] += __shfl_xor_sync(0xffffffffu, o_acc[j], 4);
        o_acc[j] += __shfl_xor_sync(0xffffffffu, o_acc[j], 2);
    }
    __syncthreads();
    if ((lane_id >> 1) == 0) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            s_red[warp_id][v_off + j] = o_acc[j];
        }
    }
    __syncthreads();

    if (tid < 16) {
        const float o_val = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
        core_out[h_v * 128 + v_base + tid] = o_val;
        // QA-1 (D3): ALL 16 writer threads must publish their global `core_out` store
        // before thread 0 signals completion via `atomicAdd(&head_done_opt[h_v], 1)`.
        __threadfence();
    }
    __syncthreads();

    // Optional atomic last-tile fused plain-w RMSNormGated(sigmoid(z)) (ZERO spin-loop, -30 launches!)
    // Uses device-scope acq_rel arrival counter and deterministic 4-warp SMEM RMS reduction
    // across all 128 floats of core_out (100% bit-deterministic across runs!).
    if (normed_out_opt != nullptr && z_in_opt != nullptr && norm_w_opt != nullptr &&
        head_sq_opt != nullptr && head_done_opt != nullptr) {
        __shared__ int s_is_last;
        __shared__ float s_sq4[4];
        if (tid == 0) {
            int prev;
            asm volatile(
                "atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n"
                : "=r"(prev)
                : "l"(&head_done_opt[h_v])
                : "memory"
            );
            s_is_last = (prev == 7) ? 1 : 0;
        }
        __syncthreads();
        if (s_is_last) {
            const float o_bf = __bfloat162float(__float2bfloat16_rn(core_out[h_v * 128 + tid]));
            float sq_w = o_bf * o_bf;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sq_w += __shfl_xor_sync(0xFFFFFFFFu, sq_w, off);
            }
            if (lane_id == 0) s_sq4[warp_id] = sq_w;
            __syncthreads();
            const float tot_sq = (s_sq4[0] + s_sq4[1]) + (s_sq4[2] + s_sq4[3]);
            const float inv_rms = rsqrtf(tot_sq * (1.0f / 128.0f) + 1e-6f);
            const float norm_bf = __bfloat162float(__float2bfloat16_rn(o_bf * inv_rms));
            const float nw = __bfloat162float(__ldg(norm_w_opt + tid));
            const float z_val = __bfloat162float(z_in_opt[h_v * 128 + tid]);
            normed_out_opt[h_v * 128 + tid] = __float2bfloat16_rn((nw * norm_bf) * sigmoid_f32(z_val));
            __syncthreads();
            if (tid == 0) {
                head_sq_opt[h_v] = 0.0f;
                asm volatile(
                    "st.release.gpu.global.s32 [%0], 0;\n"
                    :
                    : "l"(&head_done_opt[h_v])
                    : "memory"
                );
            }
        }
    }

    __syncthreads();
}

// ============================================================================
// 7. Phase 3: Multi-Chunk Tensor-Core (m16n8k16 BF16->FP32) chunk=64 WY GDN Prefill
// ============================================================================

__device__ __forceinline__ void mma_m16n8k16_f16_f32(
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

__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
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

// Phase 5A Fast chunk=64 WY Prep:
//   - 256 threads (8 warps) x 2 CTAs/SM (49,664 B <= 50,688 B!) = 16 warps/SM (4x Phase 3!)
//   - FP16 m16n8k16 (419 TFLOPS, 2x BF16!) for KK^T and QK^T (unit-norm Q/K -> +3 mantissa bits!)
//   - Parallel 4-block 16x16 exact FP32 triangular inverse A = (I + L)^{-1} (18x less serial depth!)
//   - 256-thread exact FP32 W = A @ W_init and U = A @ (beta * V) with pre-scaled s_V!
extern "C" __global__ void __launch_bounds__(256, 2) gdn_prefill_wy_prep_c64_kernel(
    const __nv_bfloat16* __restrict__ q_in,        // [T, 16, 128]
    const __nv_bfloat16* __restrict__ k_in,        // [T, 16, 128]
    const __nv_bfloat16* __restrict__ v_in,        // [T, 32, 128]
    const __nv_bfloat16* __restrict__ a_in,        // [T, ab_stride] (a at offset 0)
    const __nv_bfloat16* __restrict__ b_in,        // [T, ab_stride] (b at offset 0 of b_in!)
    const __nv_bfloat16* __restrict__ A_log,       // [32]
    const __nv_bfloat16* __restrict__ dt_bias,     // [32]
    __nv_bfloat16* __restrict__ w_out,             // [T, 32, 128]
    __nv_bfloat16* __restrict__ u_out,             // [T, 32, 128]
    __nv_bfloat16* __restrict__ q_scaled_out,      // [T, 32, 128]
    __nv_bfloat16* __restrict__ k_scaled_out,      // [T, 32, 128]
    __nv_bfloat16* __restrict__ p_out,             // [num_chunks, 32, 64, 64]
    float* __restrict__ chunk_decay_out,           // [num_chunks, 32]
    int32_t T,
    int32_t ab_stride
) {
    constexpr int C = 64;
    const int chunk_id = static_cast<int>(blockIdx.x);
    const int h_v = static_cast<int>(blockIdx.y); // 0..31
    const int h_k = h_v >> 1;
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5; // 0..7
    const int lane = tid & 31;
    const int t0 = chunk_id * C;
    const int len = (T - t0 < C) ? (T - t0) : C;
    if (len <= 0) return;

    // Compact Dynamic SMEM (49,664 B <= 50,688 B -> 2 CTAs/SM on RTX 5090!):
    //   Phase A (Step 1-2):
    //     [0 .. 16,384):      s_Q[64][128] FP16
    //     [16,384 .. 32,768): s_K[64][128] FP16
    //     [32,768 .. 49,152): s_L[64][64]  FP32
    //     [49,152 .. 49,664): s_G[64], s_beta[64] FP32
    //   Phase B (Step 3, s_Q & s_K dead):
    //     [0 .. 16,384):      s_Ainv[64][64] FP32
    //     [16,384 .. 32,768): s_W[64][128]   BF16 (W_init)
    //     [32,768 .. 49,152): s_L[64][64] -> overwritten by s_V[64][128] BF16 (beta * V)!
    extern __shared__ __align__(16) uint8_t smem_raw[];
    __half (*s_Q)[128]  = reinterpret_cast<__half (*)[128]>(smem_raw);
    __half (*s_K)[128]  = reinterpret_cast<__half (*)[128]>(smem_raw + 16384);
    float (*s_L)[64]    = reinterpret_cast<float (*)[64]>(smem_raw + 32768);
    float* s_G          = reinterpret_cast<float*>(smem_raw + 49152);
    float* s_beta       = s_G + 64;

    const float exp_alog = expf(__bfloat162float(__ldg(A_log + h_v)));
    const float dtb = __bfloat162float(__ldg(dt_bias + h_v));

    if (tid < C) {
        if (tid < len) {
            const int tt = t0 + tid;
            const float av = __bfloat162float(a_in[static_cast<int64_t>(tt) * ab_stride + h_v]);
            const float bv = __bfloat162float(b_in[static_cast<int64_t>(tt) * ab_stride + h_v]);
            s_beta[tid] = sigmoid_f32(bv);
            s_G[tid] = -exp_alog * softplus_f32(av + dtb);
        } else {
            s_beta[tid] = 0.0f;
            s_G[tid] = 0.0f;
        }
    }
    __syncthreads();
    if (tid == 0) {
        float acc_g = 0.0f;
        for (int t = 0; t < len; ++t) {
            acc_g += s_G[t];
            s_G[t] = acc_g;
        }
        chunk_decay_out[static_cast<int64_t>(chunk_id) * 32 + h_v] = expf(s_G[len - 1]);
    }
    __syncthreads();
    const float g_last = s_G[len - 1];

    // Step 1: 8-warp vectorized uint2 Q/K L2-norm -> FP16 s_Q / s_K (8 warps = 8 iters instead of 16!)
    const int d4 = lane * 4;
    for (int t = warp; t < C; t += 8) {
        if (t < len) {
            const int tt = t0 + t;
            const int64_t src_k = (static_cast<int64_t>(tt) * 16 + h_k) * 128 + d4;
            const uint2 qr_u = *reinterpret_cast<const uint2*>(q_in + src_k);
            const uint2 kr_u = *reinterpret_cast<const uint2*>(k_in + src_k);
            const __nv_bfloat162* qb2 = reinterpret_cast<const __nv_bfloat162*>(&qr_u);
            const __nv_bfloat162* kb2 = reinterpret_cast<const __nv_bfloat162*>(&kr_u);
            const float2 q0 = __bfloat1622float2(qb2[0]);
            const float2 q1 = __bfloat1622float2(qb2[1]);
            const float2 k0 = __bfloat1622float2(kb2[0]);
            const float2 k1 = __bfloat1622float2(kb2[1]);
            const float qsq = warp_reduce_sum(q0.x * q0.x + q0.y * q0.y + q1.x * q1.x + q1.y * q1.y);
            const float ksq = warp_reduce_sum(k0.x * k0.x + k0.y * k0.y + k1.x * k1.x + k1.y * k1.y);
            const float qs_inv = rsqrtf(qsq + 1e-6f) * 0.08838834764831845f;
            const float ks_inv = rsqrtf(ksq + 1e-6f);
            const float gt = s_G[t];
            const float eg = expf(gt);
            const float egl = expf(g_last - gt);
            const float bt_eg = s_beta[t] * eg;

            const float qn0 = q0.x * qs_inv, qn1 = q0.y * qs_inv, qn2 = q1.x * qs_inv, qn3 = q1.y * qs_inv;
            const float kn0 = k0.x * ks_inv, kn1 = k0.y * ks_inv, kn2 = k1.x * ks_inv, kn3 = k1.y * ks_inv;

            __half2 sq2[2] = {__floats2half2_rn(qn0, qn1), __floats2half2_rn(qn2, qn3)};
            __half2 sk2[2] = {__floats2half2_rn(kn0, kn1), __floats2half2_rn(kn2, kn3)};
            *reinterpret_cast<uint2*>(&s_Q[t][d4]) = *reinterpret_cast<const uint2*>(sq2);
            *reinterpret_cast<uint2*>(&s_K[t][d4]) = *reinterpret_cast<const uint2*>(sk2);

            const int64_t dst = (static_cast<int64_t>(tt) * 32 + h_v) * 128 + d4;
            __nv_bfloat162 qsc2[2] = {__float22bfloat162_rn(make_float2(qn0 * eg, qn1 * eg)), __float22bfloat162_rn(make_float2(qn2 * eg, qn3 * eg))};
            __nv_bfloat162 ksc2[2] = {__float22bfloat162_rn(make_float2(kn0 * egl, kn1 * egl)), __float22bfloat162_rn(make_float2(kn2 * egl, kn3 * egl))};
            __nv_bfloat162 w02[2]  = {__float22bfloat162_rn(make_float2(kn0 * bt_eg, kn1 * bt_eg)), __float22bfloat162_rn(make_float2(kn2 * bt_eg, kn3 * bt_eg))};
            *reinterpret_cast<uint2*>(q_scaled_out + dst) = *reinterpret_cast<const uint2*>(qsc2);
            *reinterpret_cast<uint2*>(k_scaled_out + dst) = *reinterpret_cast<const uint2*>(ksc2);
            *reinterpret_cast<uint2*>(w_out + dst)        = *reinterpret_cast<const uint2*>(w02);
        } else {
            *reinterpret_cast<uint2*>(&s_Q[t][d4]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&s_K[t][d4]) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    // Step 2: 8-Warp FP16 Tensor-Core (419 TFLOPS m16n8k16!) KK^T -> s_L[64][64] & QK^T -> p_out!
    const int g = lane >> 2;
    const int lt = lane & 3;
    const int warp_m = warp >> 1; // 0..3 -> 16 rows
    const int warp_n = warp & 1;  // 0..1 -> 4 nt tiles (32 cols)
    const int r_base = warp_m * 16;
    __nv_bfloat16* p_dst = p_out + (static_cast<int64_t>(chunk_id) * 32 + h_v) * 4096;

    #pragma unroll
    for (int nt_loc = 0; nt_loc < 4; ++nt_loc) {
        const int c_base = (warp_n * 4 + nt_loc) * 8;
        float dk0 = 0.0f, dk1 = 0.0f, dk2 = 0.0f, dk3 = 0.0f;
        float dq0 = 0.0f, dq1 = 0.0f, dq2 = 0.0f, dq3 = 0.0f;
        // Skip upper-triangular tiles completely! (c_base > r_base + 15 => strictly above diagonal!)
        if (c_base <= r_base + 15) {
            #pragma unroll
            for (int k0 = 0; k0 < 128; k0 += 16) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_K[c_base + g][k0 + 2 * lt]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_K[c_base + g][k0 + 8 + 2 * lt]);
                {
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_K[r_base + g][k0 + 2 * lt]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_K[r_base + g + 8][k0 + 2 * lt]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_K[r_base + g][k0 + 8 + 2 * lt]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_K[r_base + g + 8][k0 + 8 + 2 * lt]);
                    mma_m16n8k16_f16_f32(dk0, dk1, dk2, dk3, a0, a1, a2, a3, b0, b1);
                }
                {
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[r_base + g][k0 + 2 * lt]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[r_base + g + 8][k0 + 2 * lt]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[r_base + g][k0 + 8 + 2 * lt]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[r_base + g + 8][k0 + 8 + 2 * lt]);
                    mma_m16n8k16_f16_f32(dq0, dq1, dq2, dq3, a0, a1, a2, a3, b0, b1);
                }
            }
        }

        const int r0 = r_base + g;
        const int r1 = r0 + 8;
        const int c0 = c_base + 2 * lt;
        const int c1 = c0 + 1;

        auto emit_elem = [&](int r, int c, float v_kk, float v_qk) {
            float l_val = 0.0f;
            float p_val = 0.0f;
            if (r < len && c <= r) {
                const float pd = expf(s_G[r] - s_G[c]);
                p_val = v_qk * pd;
                if (c < r) l_val = s_beta[r] * v_kk * pd;
            }
            s_L[r][c] = l_val;
            p_dst[r * 64 + c] = __float2bfloat16_rn(p_val);
        };
        emit_elem(r0, c0, dk0, dq0);
        emit_elem(r0, c1, dk1, dq1);
        emit_elem(r1, c0, dk2, dq2);
        emit_elem(r1, c1, dk3, dq3);
    }
    __syncthreads();

    // Step 3: Parallel 4-Block 16x16 Exact FP32 Unit-Lower-Triangular Inverse A = (I + L)^{-1}!
    //   Max serial depth = 105 FMAs (vs 1,953 FMAs before = 18.6x less serial depth!), ALL 256 threads active!
    float (*s_Ainv)[64]       = reinterpret_cast<float (*)[64]>(smem_raw);
    __nv_bfloat16 (*s_W)[128] = reinterpret_cast<__nv_bfloat16 (*)[128]>(smem_raw + 16384);
    __nv_bfloat16 (*s_V)[128] = reinterpret_cast<__nv_bfloat16 (*)[128]>(smem_raw + 32768);

    // Zero s_Ainv[64][64] (4096 floats -> 16 floats/thread)
    for (int idx = tid; idx < 4096; idx += 256) {
        s_Ainv[idx >> 6][idx & 63] = 0.0f;
    }
    __syncthreads();

    // 3A. Invert all 4 diagonal 16x16 blocks D_b = (I + L_{bb})^{-1} in parallel (64 threads!)
    if (tid < 64) {
        const int blk = tid >> 4;   // 0..3
        const int lc  = tid & 15;   // 0..15
        const int b0  = blk * 16;
        const int col = b0 + lc;
        const int b_end = min(b0 + 16, len);
        if (col < b_end) {
            s_Ainv[col][col] = 1.0f;
            for (int r = col + 1; r < b_end; ++r) {
                float sum = 0.0f;
                for (int k = col; k < r; ++k) {
                    sum = fmaf(-s_L[r][k], s_Ainv[k][col], sum);
                }
                s_Ainv[r][col] = sum;
            }
        }
    }
    __syncthreads();

    // Helper: 256 threads compute 16x16 block M = L_{bi,bj} @ A_{bj,bk}, then A_{bi,bk} = -D_{bi} @ M
    // Using s_W[0..16, 0..64] (dead until Step 3D!) as temp FP32 scratch s_T[3][16][16] (3 KiB)!
    float (*s_T)[16][16] = reinterpret_cast<float (*)[16][16]>(smem_raw + 16384);

    // 3B. Level-1 off-diagonal blocks (1,0), (2,1), (3,2) in parallel!
    //     Each block has 256 elements; 256 threads do 3 passes of 16 FMAs each!
    {
        const int lr = tid >> 4; // 0..15
        const int lc = tid & 15; // 0..15
        #pragma unroll
        for (int b = 0; b < 3; ++b) {
            const int r = (b + 1) * 16 + lr;
            const int c = b * 16 + lc;
            float sum = 0.0f;
            if (r < len && c < len) {
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    sum = fmaf(s_L[r][b * 16 + k], s_Ainv[b * 16 + k][c], sum);
                }
            }
            s_T[b][lr][lc] = sum;
        }
    }
    __syncthreads();
    {
        const int lr = tid >> 4;
        const int lc = tid & 15;
        #pragma unroll
        for (int b = 0; b < 3; ++b) {
            const int i0 = (b + 1) * 16;
            const int j0 = b * 16;
            const int r = i0 + lr;
            const int c = j0 + lc;
            if (r < len && c < len) {
                float sum = 0.0f;
                for (int k = 0; k <= lr; ++k) {
                    sum = fmaf(-s_Ainv[r][i0 + k], s_T[b][k][lc], sum);
                }
                s_Ainv[r][c] = sum;
            }
        }
    }
    __syncthreads();

    // 3C. Level-2 off-diagonal blocks (2,0) & (3,1) in parallel!
    {
        const int lr = tid >> 4;
        const int lc = tid & 15;
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int i0 = (b + 2) * 16;
            const int m0 = (b + 1) * 16;
            const int j0 = b * 16;
            const int r = i0 + lr;
            const int c = j0 + lc;
            float sum = 0.0f;
            if (r < len && c < len) {
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    sum = fmaf(s_L[r][j0 + k], s_Ainv[j0 + k][c], sum);
                    sum = fmaf(s_L[r][m0 + k], s_Ainv[m0 + k][c], sum);
                }
            }
            s_T[b][lr][lc] = sum;
        }
    }
    __syncthreads();
    {
        const int lr = tid >> 4;
        const int lc = tid & 15;
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int i0 = (b + 2) * 16;
            const int j0 = b * 16;
            const int r = i0 + lr;
            const int c = j0 + lc;
            if (r < len && c < len) {
                float sum = 0.0f;
                for (int k = 0; k <= lr; ++k) {
                    sum = fmaf(-s_Ainv[r][i0 + k], s_T[b][k][lc], sum);
                }
                s_Ainv[r][c] = sum;
            }
        }
    }
    __syncthreads();

    // 3D. Level-3 off-diagonal block (3,0)!
    {
        const int lr = tid >> 4;
        const int lc = tid & 15;
        const int r = 48 + lr;
        const int c = lc;
        float sum = 0.0f;
        if (r < len && c < len) {
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                sum = fmaf(s_L[r][k],      s_Ainv[k][c],      sum);
                sum = fmaf(s_L[r][16 + k], s_Ainv[16 + k][c], sum);
                sum = fmaf(s_L[r][32 + k], s_Ainv[32 + k][c], sum);
            }
        }
        s_T[0][lr][lc] = sum;
    }
    __syncthreads();
    {
        const int lr = tid >> 4;
        const int lc = tid & 15;
        const int r = 48 + lr;
        const int c = lc;
        if (r < len && c < len) {
            float sum = 0.0f;
            for (int k = 0; k <= lr; ++k) {
                sum = fmaf(-s_Ainv[r][48 + k], s_T[0][k][lc], sum);
            }
            s_Ainv[r][c] = sum;
        }
    }
    __syncthreads();

    // Step 4-5: Exact 24-bit FP32 lower-triangular matmul W = A_inv @ W_init, U = A_inv @ (beta * V)!
    //   - Keeps s_Ainv[64][64] in EXACT FP32 (0 truncation error on triangular cancellation!)
    //   - Loads s_W[64][128] & s_V[64][128] row-major BF16 (ZERO transpose, ZERO SMEM bank conflicts!)
    //   - 256 threads x 2 CTAs/SM = 16 warps/SM -> ~0.35 ms across all 30 layers @ 4K, 0 spills!
    for (int t = warp; t < len; t += 8) {
        const int c0 = lane * 4;
        const int64_t off = (static_cast<int64_t>(t0 + t) * 32 + h_v) * 128 + c0;
        *reinterpret_cast<uint2*>(&s_W[t][c0]) = *reinterpret_cast<const uint2*>(w_out + off);
        const uint2 vu = *reinterpret_cast<const uint2*>(v_in + off);
        const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vu);
        const float bt = s_beta[t];
        const float2 v0 = __bfloat1622float2(vb[0]);
        const float2 v1 = __bfloat1622float2(vb[1]);
        __nv_bfloat162 vo[2] = {
            __float22bfloat162_rn(make_float2(v0.x * bt, v0.y * bt)),
            __float22bfloat162_rn(make_float2(v1.x * bt, v1.y * bt)),
        };
        *reinterpret_cast<uint2*>(&s_V[t][c0]) = *reinterpret_cast<const uint2*>(vo);
    }
    __syncthreads();

    const int r_par = tid >> 7;  // 0 or 1
    const int col   = tid & 127; // 0..127 (100% coalesced, bank-conflict-free!)
    for (int r = r_par; r < len; r += 2) {
        float dw = 0.0f;
        float du = 0.0f;
        for (int k = 0; k <= r; ++k) {
            const float a = s_Ainv[r][k];
            dw = fmaf(a, __bfloat162float(s_W[k][col]), dw);
            du = fmaf(a, __bfloat162float(s_V[k][col]), du);
        }
        const int64_t dst = (static_cast<int64_t>(t0 + r) * 32 + h_v) * 128 + col;
        w_out[dst] = __float2bfloat16_rn(dw);
        u_out[dst] = __float2bfloat16_rn(du);
    }
}

// Phase 5A Fast 1-Wave chunk=64 WY State Scan:
//   - 32 V-cols/CTA (grid = (4, 32, 1) = 128 CTAs <= 170 SMs -> 100% SINGLE WAVE, ZERO stragglers!)
//   - 256 threads (8 warps = 4 M-warps x 2 V-warps: 2x faster W/Q/P/K loads, 2x less L2 traffic!)
//   - FP16 m16n8k16 (419 TFLOPS) with exact FP32 S_reg[2][2][4] across all chunks!
extern "C" __global__ void __launch_bounds__(256, 2) gdn_prefill_wy_state_c64_kernel(
    float* S_state,                                // [32, 128_K, 128_V] FP32 (updated in place!)
    const __nv_bfloat16* __restrict__ w_in,        // [T, 32, 128]
    const __nv_bfloat16* __restrict__ u_in,        // [T, 32, 128]
    const __nv_bfloat16* __restrict__ q_scaled_in, // [T, 32, 128]
    const __nv_bfloat16* __restrict__ k_scaled_in, // [T, 32, 128]
    const __nv_bfloat16* __restrict__ p_in,        // [num_chunks, 32, 64, 64]
    const float* __restrict__ chunk_decay_in,      // [num_chunks, 32]
    float* __restrict__ core_out,                  // [T, 32, 128] FP32
    int32_t T
) {
    constexpr int C = 64;
    const int v_tile = static_cast<int>(blockIdx.x); // 0..3 -> 32 V-cols per CTA!
    const int h_v = static_cast<int>(blockIdx.y);    // 0..31
    const int tid = static_cast<int>(threadIdx.x);   // 0..255
    const int warp = tid >> 5;                       // 0..7
    const int warp_m = warp & 3;                     // 0..3 -> 16 T-rows / 32 K-rows
    const int warp_v = warp >> 2;                    // 0..1 -> 16 V-cols within 32-col CTA!
    const int lane = tid & 31;
    const int g = lane >> 2;                         // 0..7
    const int lt = lane & 3;                         // 0..3
    const int v_base = v_tile * 32;
    const int v_off = warp_v * 16;

    __shared__ union {
        __nv_bfloat16 mat64[64][136];   // 17,408 B
        __nv_bfloat16 kt128[128][72];   // 18,432 B
    } s_A;
    __shared__ __nv_bfloat16 s_ST[32][136];     // 8,704 B
    __shared__ __nv_bfloat16 s_VnewT[32][72];   // 4,608 B
    // Total SMEM = 31,744 B -> 2 CTAs/SM!

    float* S_head = S_state + static_cast<int64_t>(h_v) * 16384;

    // Hold S_head[128_K, 32_V] 100% in FP32 warp registers across ALL chunks of T (16 regs/thread!)
    float S_reg[2][2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int kr0 = warp_m * 32 + mi * 16 + g;
        const int kr1 = kr0 + 8;
        #pragma unroll
        for (int vi = 0; vi < 2; ++vi) {
            const int vc = v_base + v_off + vi * 8 + 2 * lt;
            S_reg[mi][vi][0] = S_head[static_cast<int64_t>(kr0) * 128 + vc];
            S_reg[mi][vi][1] = S_head[static_cast<int64_t>(kr0) * 128 + vc + 1];
            S_reg[mi][vi][2] = S_head[static_cast<int64_t>(kr1) * 128 + vc];
            S_reg[mi][vi][3] = S_head[static_cast<int64_t>(kr1) * 128 + vc + 1];
        }
    }

    const int tr0 = warp_m * 16 + g;
    const int tr1 = tr0 + 8;
    const int vc_loc = 2 * lt;

    const int num_chunks = (T + C - 1) / C;
    for (int chunk_id = 0; chunk_id < num_chunks; ++chunk_id) {
        const int t0 = chunk_id * C;
        const int len = (T - t0 < C) ? (T - t0) : C;
        const float decay = chunk_decay_in[static_cast<int64_t>(chunk_id) * 32 + h_v];

        // 1. Pack S_reg [128, 32] -> s_ST [32, 128] BF16 + direct uint2 load W [64, 128] -> s_A BF16 (0 conversion!)
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int kr0 = warp_m * 32 + mi * 16 + g;
            const int kr1 = kr0 + 8;
            #pragma unroll
            for (int vi = 0; vi < 2; ++vi) {
                const int vl = v_off + vi * 8 + vc_loc;
                s_ST[vl][kr0]     = __float2bfloat16_rn(S_reg[mi][vi][0]);
                s_ST[vl + 1][kr0] = __float2bfloat16_rn(S_reg[mi][vi][1]);
                s_ST[vl][kr1]     = __float2bfloat16_rn(S_reg[mi][vi][2]);
                s_ST[vl + 1][kr1] = __float2bfloat16_rn(S_reg[mi][vi][3]);
            }
        }
        for (int t = warp; t < C; t += 8) {
            const int c0 = lane * 4;
            if (t < len) {
                const int64_t src = (static_cast<int64_t>(t0 + t) * 32 + h_v) * 128 + c0;
                *reinterpret_cast<uint2*>(&s_A.mat64[t][c0]) = *reinterpret_cast<const uint2*>(w_in + src);
            } else {
                *reinterpret_cast<uint2*>(&s_A.mat64[t][c0]) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        // 2. V_new[64, 32] = U[64, 32] - W[64, 128] @ S[128, 32] -> s_VnewT[32, 64] BF16
        float ws[2][4] = {{0,0,0,0}, {0,0,0,0}};
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A.mat64[tr0][k0 + 2 * lt]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A.mat64[tr1][k0 + 2 * lt]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A.mat64[tr0][k0 + 8 + 2 * lt]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A.mat64[tr1][k0 + 8 + 2 * lt]);
            #pragma unroll
            for (int vi = 0; vi < 2; ++vi) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_ST[v_off + vi * 8 + g][k0 + 2 * lt]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_ST[v_off + vi * 8 + g][k0 + 8 + 2 * lt]);
                mma_m16n8k16_bf16_f32(ws[vi][0], ws[vi][1], ws[vi][2], ws[vi][3], a0, a1, a2, a3, b0, b1);
            }
        }
        #pragma unroll
        for (int vi = 0; vi < 2; ++vi) {
            const int vl = v_off + vi * 8 + vc_loc;
            const int vg = v_base + vl;
            if (tr0 < len) {
                const float2 uf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
                    u_in + (static_cast<int64_t>(t0 + tr0) * 32 + h_v) * 128 + vg));
                s_VnewT[vl][tr0]     = __float2bfloat16_rn(uf.x - ws[vi][0]);
                s_VnewT[vl + 1][tr0] = __float2bfloat16_rn(uf.y - ws[vi][1]);
            } else {
                s_VnewT[vl][tr0]     = __float2bfloat16_rn(0.0f);
                s_VnewT[vl + 1][tr0] = __float2bfloat16_rn(0.0f);
            }
            if (tr1 < len) {
                const float2 uf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
                    u_in + (static_cast<int64_t>(t0 + tr1) * 32 + h_v) * 128 + vg));
                s_VnewT[vl][tr1]     = __float2bfloat16_rn(uf.x - ws[vi][2]);
                s_VnewT[vl + 1][tr1] = __float2bfloat16_rn(uf.y - ws[vi][3]);
            } else {
                s_VnewT[vl][tr1]     = __float2bfloat16_rn(0.0f);
                s_VnewT[vl + 1][tr1] = __float2bfloat16_rn(0.0f);
            }
        }
        __syncthreads();

        // 3. Direct uint2 load Q_scaled [64, 128] -> s_A BF16 (8 warps!), compute O[64, 32] = Q_scaled @ S
        for (int t = warp; t < C; t += 8) {
            const int c0 = lane * 4;
            if (t < len) {
                const int64_t src = (static_cast<int64_t>(t0 + t) * 32 + h_v) * 128 + c0;
                *reinterpret_cast<uint2*>(&s_A.mat64[t][c0]) = *reinterpret_cast<const uint2*>(q_scaled_in + src);
            } else {
                *reinterpret_cast<uint2*>(&s_A.mat64[t][c0]) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        float o_reg[2][4] = {{0,0,0,0}, {0,0,0,0}};
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A.mat64[tr0][k0 + 2 * lt]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A.mat64[tr1][k0 + 2 * lt]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A.mat64[tr0][k0 + 8 + 2 * lt]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A.mat64[tr1][k0 + 8 + 2 * lt]);
            #pragma unroll
            for (int vi = 0; vi < 2; ++vi) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_ST[v_off + vi * 8 + g][k0 + 2 * lt]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_ST[v_off + vi * 8 + g][k0 + 8 + 2 * lt]);
                mma_m16n8k16_bf16_f32(o_reg[vi][0], o_reg[vi][1], o_reg[vi][2], o_reg[vi][3], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();

        // 4. Direct load P [64, 64] -> s_A BF16 (8 warps!), accumulate O += P @ V_new and store core_out!
        const __nv_bfloat16* p_src = p_in + (static_cast<int64_t>(chunk_id) * 32 + h_v) * 4096;
        for (int t = warp; t < C; t += 8) {
            const int c0 = lane * 2;
            *reinterpret_cast<uint32_t*>(&s_A.mat64[t][c0]) =
                *reinterpret_cast<const uint32_t*>(p_src + t * 64 + c0);
        }
        __syncthreads();

        #pragma unroll
        for (int k0 = 0; k0 < 64; k0 += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A.mat64[tr0][k0 + 2 * lt]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A.mat64[tr1][k0 + 2 * lt]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A.mat64[tr0][k0 + 8 + 2 * lt]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A.mat64[tr1][k0 + 8 + 2 * lt]);
            #pragma unroll
            for (int vi = 0; vi < 2; ++vi) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_VnewT[v_off + vi * 8 + g][k0 + 2 * lt]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_VnewT[v_off + vi * 8 + g][k0 + 8 + 2 * lt]);
                mma_m16n8k16_bf16_f32(o_reg[vi][0], o_reg[vi][1], o_reg[vi][2], o_reg[vi][3], a0, a1, a2, a3, b0, b1);
            }
        }
        #pragma unroll
        for (int vi = 0; vi < 2; ++vi) {
            const int vg = v_base + v_off + vi * 8 + vc_loc;
            if (tr0 < len) {
                float* dst0 = core_out + (static_cast<int64_t>(t0 + tr0) * 32 + h_v) * 128 + vg;
                dst0[0] = o_reg[vi][0];
                dst0[1] = o_reg[vi][1];
            }
            if (tr1 < len) {
                float* dst1 = core_out + (static_cast<int64_t>(t0 + tr1) * 32 + h_v) * 128 + vg;
                dst1[0] = o_reg[vi][2];
                dst1[1] = o_reg[vi][3];
            }
        }
        __syncthreads();

        // 5. Direct load K_scaled [64, 128] transposed into s_A.kt128[128][72] BF16 (8 warps!)
        for (int t = warp; t < C; t += 8) {
            const int c0 = lane * 4;
            if (t < len) {
                const uint2 ku = *reinterpret_cast<const uint2*>(
                    k_scaled_in + (static_cast<int64_t>(t0 + t) * 32 + h_v) * 128 + c0
                );
                const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&ku);
                s_A.kt128[c0 + 0][t] = kb[0];
                s_A.kt128[c0 + 1][t] = kb[1];
                s_A.kt128[c0 + 2][t] = kb[2];
                s_A.kt128[c0 + 3][t] = kb[3];
            } else {
                const __nv_bfloat16 bz = __float2bfloat16_rn(0.0f);
                s_A.kt128[c0 + 0][t] = bz;
                s_A.kt128[c0 + 1][t] = bz;
                s_A.kt128[c0 + 2][t] = bz;
                s_A.kt128[c0 + 3][t] = bz;
            }
        }
        __syncthreads();

        // 6. S_reg[2][2][4] = decay * S_reg + K_scaled^T @ V_new (exact FP32 accumulation!)
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int kr0 = warp_m * 32 + mi * 16 + g;
            const int kr1 = kr0 + 8;
            #pragma unroll
            for (int vi = 0; vi < 2; ++vi) {
                S_reg[mi][vi][0] *= decay;
                S_reg[mi][vi][1] *= decay;
                S_reg[mi][vi][2] *= decay;
                S_reg[mi][vi][3] *= decay;
            }
            #pragma unroll
            for (int k0 = 0; k0 < 64; k0 += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A.kt128[kr0][k0 + 2 * lt]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A.kt128[kr1][k0 + 2 * lt]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A.kt128[kr0][k0 + 8 + 2 * lt]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A.kt128[kr1][k0 + 8 + 2 * lt]);
                #pragma unroll
                for (int vi = 0; vi < 2; ++vi) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_VnewT[v_off + vi * 8 + g][k0 + 2 * lt]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_VnewT[v_off + vi * 8 + g][k0 + 8 + 2 * lt]);
                    mma_m16n8k16_bf16_f32(
                        S_reg[mi][vi][0], S_reg[mi][vi][1], S_reg[mi][vi][2], S_reg[mi][vi][3],
                        a0, a1, a2, a3, b0, b1
                    );
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int kr0 = warp_m * 32 + mi * 16 + g;
        const int kr1 = kr0 + 8;
        #pragma unroll
        for (int vi = 0; vi < 2; ++vi) {
            const int vc = v_base + v_off + vi * 8 + vc_loc;
            S_head[static_cast<int64_t>(kr0) * 128 + vc]     = S_reg[mi][vi][0];
            S_head[static_cast<int64_t>(kr0) * 128 + vc + 1] = S_reg[mi][vi][1];
            S_head[static_cast<int64_t>(kr1) * 128 + vc]     = S_reg[mi][vi][2];
            S_head[static_cast<int64_t>(kr1) * 128 + vc + 1] = S_reg[mi][vi][3];
        }
    }
}

// ============================================================================
// 8. Phase 3 Fast Prefill Conv1d + SiLU + Split + Ring Commit (ZERO slice_rows!)
//    Reads fused qkvz_in [T, in_stride] directly (in_stride = 12288 or 8192)!
//    Each CTA owns 128 channels x 64 tokens with 3-tap register shift window:
//      - Loads conv_w ONCE per 64 tokens (64x fewer weight reads!)
//      - Reads each qkvz_in token ONCE instead of 4x!
//      - Grid: (64, ceil(T/64), 1), Block: (128, 1, 1) -> 32x fewer CTAs!
// ============================================================================
extern "C" __global__ void __launch_bounds__(128, 4) gdn_conv1d_silu_split_prefill_kernel(
    const __nv_bfloat16* __restrict__ qkvz_in,     // [T, in_stride] (qkv at offset 0..8191)
    const __nv_bfloat16* __restrict__ conv_w,      // [8192, 4]
    __nv_bfloat16* conv_ring,                      // [ring_cap, 8192]
    __nv_bfloat16* __restrict__ q_out,             // [T, 2048]
    __nv_bfloat16* __restrict__ k_out,             // [T, 2048]
    __nv_bfloat16* __restrict__ v_out,             // [T, 4096]
    const int32_t* pos_base_ptr,                   // optional device-side base_pos (for static CUDA Graph!)
    int32_t base_pos_arg,
    int32_t T,
    int32_t in_stride,
    int32_t ring_cap
) {
    const int c = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    const int t0 = static_cast<int>(blockIdx.y) * 64;
    if (c >= 8192 || t0 >= T) return;
    pdl_wait();
    pdl_launch_dependents();
    const int32_t base_pos = (pos_base_ptr != nullptr) ? (*pos_base_ptr) : base_pos_arg;
    const int t_end = (t0 + 64 < T) ? (t0 + 64) : T;

    const uint64_t w_raw = __ldg(reinterpret_cast<const uint64_t*>(conv_w + static_cast<int64_t>(c) * 4));
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w_raw);
    const float2 w01 = __bfloat1622float2(wb[0]);
    const float2 w23 = __bfloat1622float2(wb[1]);

    auto load_tap = [&](int32_t pos) -> float {
        if (pos < 0) return 0.0f;
        if (pos >= base_pos) {
            return __bfloat162float(qkvz_in[static_cast<int64_t>(pos - base_pos) * in_stride + c]);
        }
        return __bfloat162float(conv_ring[static_cast<int64_t>(pos % ring_cap) * 8192 + c]);
    };

    float x0 = load_tap(base_pos + t0 - 3);
    float x1 = load_tap(base_pos + t0 - 2);
    float x2 = load_tap(base_pos + t0 - 1);

    for (int t = t0; t < t_end; ++t) {
        const __nv_bfloat16 cur_bf = qkvz_in[static_cast<int64_t>(t) * in_stride + c];
        const float x3 = __bfloat162float(cur_bf);
        const float acc = fmaf(w23.y, x3, fmaf(w23.x, x2, fmaf(w01.y, x1, w01.x * x0)));
        const __nv_bfloat16 y = __float2bfloat16_rn(silu_f32(acc));
        if (c < 2048) {
            q_out[static_cast<int64_t>(t) * 2048 + c] = y;
        } else if (c < 4096) {
            k_out[static_cast<int64_t>(t) * 2048 + (c - 2048)] = y;
        } else {
            v_out[static_cast<int64_t>(t) * 4096 + (c - 4096)] = y;
        }
        x0 = x1;
        x1 = x2;
        x2 = x3;
    }
}

// ============================================================================
// 9. Phase 3 Fast Fused Plain-w RMSNormGated(sigmoid(z)) -> MXFP8 Activation!
//    Reads core_out [T, 32, 128] FP32 + z directly from qkvz_in [T, z_stride] + z_offset!
//    1 warp per (t, h_v): 4 dims/lane = 128 dims -> ZERO __syncthreads()!
//    8 lanes = 32 contiguous dims = 1 exact MXFP8 block -> fuses quantize_bf16_to_mxfp8!
//    Grid: (8, T, 1), Block: (128, 1, 1) (4 heads per CTA!)
// ============================================================================
__device__ __forceinline__ uint16_t gdn_cvt_e4m3x2_f32(float a, float b) {
    uint16_t out;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(out) : "f"(a), "f"(b));
    return out;
}

extern "C" __global__ void __launch_bounds__(128, 4) gdn_rmsnorm_gated_sigmoid_mxfp8_prefill_kernel(
    const float* __restrict__ core_out,            // [T, 32, 128] FP32
    const __nv_bfloat16* __restrict__ z_base_in,   // [T, z_stride] BF16 (already +z_offset!)
    const __nv_bfloat16* __restrict__ norm_w,      // [128] BF16 (PLAIN w, NO +1!)
    __nv_bfloat16* __restrict__ out_bf16_opt,      // [T, 4096] BF16 or nullptr
    uint8_t* __restrict__ act_q_opt,               // [T, 4096] E4M3 or nullptr
    uint8_t* __restrict__ act_s_opt,               // [T, 128]  UE8M0 or nullptr
    int32_t z_stride,
    int32_t T
) {
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;                     // 0..3 -> 4 heads/CTA
    const int lane = tid & 31;                     // 0..31 -> 4 dims/lane
    const int h_v = static_cast<int>(blockIdx.x) * 4 + warp;
    const int t = static_cast<int>(blockIdx.y);
    if (h_v >= 32 || t >= T) return;
    pdl_wait();
    pdl_launch_dependents();

    const int d0 = lane * 4;
    const int64_t o_idx = (static_cast<int64_t>(t) * 32 + h_v) * 128 + d0;
    const float4 cf = *reinterpret_cast<const float4*>(core_out + o_idx);
    const float o0 = __bfloat162float(__float2bfloat16_rn(cf.x));
    const float o1 = __bfloat162float(__float2bfloat16_rn(cf.y));
    const float o2 = __bfloat162float(__float2bfloat16_rn(cf.z));
    const float o3 = __bfloat162float(__float2bfloat16_rn(cf.w));

    const float sq = warp_reduce_sum(o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3);
    const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + 1e-6f);

    const uint2 w_u = *reinterpret_cast<const uint2*>(norm_w + d0);
    const uint2 z_u = *reinterpret_cast<const uint2*>(z_base_in + static_cast<int64_t>(t) * z_stride + h_v * 128 + d0);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w_u);
    const __nv_bfloat162* zb = reinterpret_cast<const __nv_bfloat162*>(&z_u);
    const float2 w01 = __bfloat1622float2(wb[0]);
    const float2 w23 = __bfloat1622float2(wb[1]);
    const float2 z01 = __bfloat1622float2(zb[0]);
    const float2 z23 = __bfloat1622float2(zb[1]);

    const float r0 = (w01.x * __bfloat162float(__float2bfloat16_rn(o0 * inv_rms))) * sigmoid_f32(z01.x);
    const float r1 = (w01.y * __bfloat162float(__float2bfloat16_rn(o1 * inv_rms))) * sigmoid_f32(z01.y);
    const float r2 = (w23.x * __bfloat162float(__float2bfloat16_rn(o2 * inv_rms))) * sigmoid_f32(z23.x);
    const float r3 = (w23.y * __bfloat162float(__float2bfloat16_rn(o3 * inv_rms))) * sigmoid_f32(z23.y);

    const __nv_bfloat162 out01 = __float22bfloat162_rn(make_float2(r0, r1));
    const __nv_bfloat162 out23 = __float22bfloat162_rn(make_float2(r2, r3));

    if (out_bf16_opt != nullptr) {
        __nv_bfloat162 tmp[2] = {out01, out23};
        *reinterpret_cast<uint2*>(out_bf16_opt + o_idx) = *reinterpret_cast<const uint2*>(tmp);
    }
    if (act_q_opt != nullptr && act_s_opt != nullptr) {
        const float2 f01 = __bfloat1622float2(out01);
        const float2 f23 = __bfloat1622float2(out23);
        float amax = fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y)));
        // 8 lanes = 32 dims = 1 exact MXFP8 block!
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        uint8_t ue8m0 = 127u;
        float inv_scale = 1.0f;
        if (amax > 0.0f) {
            const float needed = amax * (1.0f / 448.0f);
            const uint32_t bits = __float_as_uint(needed);
            int exp_u = static_cast<int>((bits >> 23) & 0xFF) - 127;
            if ((bits & 0x7FFFFFu) != 0) exp_u += 1;
            int biased = exp_u + 127;
            if (biased < 1) biased = 1;
            if (biased > 254) biased = 254;
            ue8m0 = static_cast<uint8_t>(biased);
            inv_scale = __uint_as_float(static_cast<uint32_t>(254 - biased) << 23);
        }
        const int blk_in_head = lane >> 3; // 0..3
        if ((lane & 7) == 0) {
            act_s_opt[(static_cast<int64_t>(t) * 32 + h_v) * 4 + blk_in_head] = ue8m0;
        }
        const uint16_t p0 = gdn_cvt_e4m3x2_f32(f01.x * inv_scale, f01.y * inv_scale);
        const uint16_t p1 = gdn_cvt_e4m3x2_f32(f23.x * inv_scale, f23.y * inv_scale);
        *reinterpret_cast<uint32_t*>(act_q_opt + o_idx) = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    }
}

// ============================================================================
// 10. Wave 2 Coalesced LDG.256/STG.256 GDN Verify Replay (256 CTAs, 128 thr/CTA!)
//   - Matches W=1 gdn_conv1d_recurrence_decode_c1_kernel exact 100% coalesced
//     ld256_coherent_f32x8 / st256_coherent_f32x8 layout (4x less S_state HBM traffic!)
//   - 4x fewer CTAs (256 vs 1024 -> 1.5 waves on RTX 5090, 4x less q/k/diary traffic!)
//   - Exact same 4-warp + butterfly-shuffle FP32 reduction tree as W=1 (0-ULP bit-exact!)
// Grid: (8, 32, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(128, 6) gdn_verify_replay_b8_kernel(
    float* S_state,                                // [32, 128_K, 128_V] FP32 (V-contiguous)
    const __nv_bfloat16* __restrict__ q_in,        // [W, 16, 128]
    const __nv_bfloat16* __restrict__ k_in,        // [W, 16, 128]
    const __nv_bfloat16* __restrict__ v_in,        // [W, 32, 128]
    const __nv_bfloat16* __restrict__ a_in,        // [W, ab_stride] (a at offset 0)
    const __nv_bfloat16* __restrict__ b_in,        // [W, ab_stride] (b at offset 0 of b_in!)
    const __nv_bfloat16* __restrict__ A_log,       // [32]
    const __nv_bfloat16* __restrict__ dt_bias,     // [32]
    float* __restrict__ core_out,                  // [W, 32, 128] FP32
    float* diary_k,                                // [2, diary_cap, 32, 128] (or nullptr)
    float* diary_delta,                            // [2, diary_cap, 32, 128] (or nullptr)
    float* diary_alpha,                            // [2, diary_cap, 32]      (or nullptr)
    const int32_t* replay_meta_ptr,                // optional device [4]: [0]=k_prev, [1]=rd_slot(0/1), [2]=write_anchor
    int32_t k_prev_scalar,
    int32_t rd_slot_scalar,
    int32_t write_anchor_scalar,
    int32_t diary_cap,                             // max slots per buffer (e.g. 16)
    int32_t ab_stride,                             // 32 or 64
    int32_t W
) {
    const int v_tile  = static_cast<int>(blockIdx.x); // 0..7 -> 16 V-cols/CTA!
    const int h_v     = static_cast<int>(blockIdx.y); // 0..31
    const int tid     = static_cast<int>(threadIdx.x); // 0..127
    const int warp_id = tid >> 5;                      // 0..3
    const int lane_id = tid & 31;                      // 0..31
    const int h_k     = h_v >> 1;                      // repeat_interleave(2)
    const int v_base  = v_tile * 16;
    const int k0      = tid >> 1;                      // 0..63
    const int k1      = k0 + 64;                       // 64..127
    const int v_off   = (tid & 1) * 8;                 // 0 or 8 -> 8 contiguous V-floats = 32B sector!

    pdl_wait();
    pdl_launch_dependents();

    const int32_t k_prev       = (replay_meta_ptr != nullptr) ? replay_meta_ptr[0] : k_prev_scalar;
    const int32_t rd_slot      = (replay_meta_ptr != nullptr) ? (replay_meta_ptr[1] & 1) : (rd_slot_scalar & 1);
    const int32_t write_anchor = (replay_meta_ptr != nullptr) ? replay_meta_ptr[2] : write_anchor_scalar;
    const int32_t wr_slot      = rd_slot ^ 1;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_v[16];
    __shared__ float s_norm[4][2];
    __shared__ float s_kv[4][16];
    __shared__ float s_o[2][4][16]; // double-buffered -> eliminates end-of-iter barrier!
    __shared__ float s_scalars[2];

    float exp_alog = 0.0f;
    float dtb      = 0.0f;
    if (tid == 0) {
        exp_alog = expf(__bfloat162float(__ldg(A_log + h_v)));
        dtb      = __bfloat162float(__ldg(dt_bias + h_v));
    }

    // 100% coalesced 256-bit (32B sector) S_state read!
    float* S_head = S_state + static_cast<int64_t>(h_v) * 16384;
    f32x8 s0 = ld256_coherent_f32x8(S_head + static_cast<int64_t>(k0) * 128 + v_base + v_off);
    f32x8 s1 = ld256_coherent_f32x8(S_head + static_cast<int64_t>(k1) * 128 + v_base + v_off);

    // Step A: Replay 0..k_prev-1 accepted updates from rd_slot in registers!
    if (k_prev > 0 && diary_k != nullptr && diary_delta != nullptr && diary_alpha != nullptr) {
        const int64_t rd_base_vec = static_cast<int64_t>(rd_slot) * diary_cap * 32 * 128;
        const int64_t rd_base_alp = static_cast<int64_t>(rd_slot) * diary_cap * 32;
        for (int r = 0; r < k_prev; ++r) {
            const int64_t row_off = rd_base_vec + (static_cast<int64_t>(r) * 32 + h_v) * 128;
            s_k[tid] = __ldg(diary_k + row_off + tid);
            if (tid < 16) s_v[tid] = __ldg(diary_delta + row_off + v_base + tid);
            if (tid == 0) s_scalars[0] = __ldg(diary_alpha + rd_base_alp + static_cast<int64_t>(r) * 32 + h_v);
            __syncthreads();
            const float a_r  = s_scalars[0];
            const float k0_r = s_k[k0];
            const float k1_r = s_k[k1];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float dj = s_v[v_off + j];
                s0.v[j] = fmaf(k0_r, dj, a_r * s0.v[j]);
                s1.v[j] = fmaf(k1_r, dj, a_r * s1.v[j]);
            }
            __syncthreads();
        }
        if (!write_anchor) {
            st256_coherent_f32x8(S_head + static_cast<int64_t>(k0) * 128 + v_base + v_off, s0);
            st256_coherent_f32x8(S_head + static_cast<int64_t>(k1) * 128 + v_base + v_off, s1);
        }
    }

    const int64_t wr_base_vec = static_cast<int64_t>(wr_slot) * diary_cap * 32 * 128;
    const int64_t wr_base_alp = static_cast<int64_t>(wr_slot) * diary_cap * 32;

    // Step B & C: Rollout t = 0..W-1 with 100% coalesced S_state + W=1 bit-exact reductions!
    for (int t = 0; t < W; ++t) {
        const int obuf = t & 1;
        const int64_t qk_off = (static_cast<int64_t>(t) * 16 + h_k) * 128 + tid;
        const float q_raw = __bfloat162float(q_in[qk_off]);
        const float k_raw = __bfloat162float(k_in[qk_off]);
        const float q_sq  = warp_reduce_sum(q_raw * q_raw);
        const float k_sq  = warp_reduce_sum(k_raw * k_raw);
        if (lane_id == 0) {
            s_norm[warp_id][0] = q_sq;
            s_norm[warp_id][1] = k_sq;
        }
        if (tid < 16) {
            s_v[tid] = __bfloat162float(v_in[(static_cast<int64_t>(t) * 32 + h_v) * 128 + v_base + tid]);
        }
        if (tid == 0) {
            const float av = __bfloat162float(a_in[static_cast<int64_t>(t) * ab_stride + h_v]);
            const float bv = __bfloat162float(b_in[static_cast<int64_t>(t) * ab_stride + h_v]);
            s_scalars[0] = __expf(-exp_alog * softplus_f32(av + dtb));
            s_scalars[1] = 1.0f / (1.0f + __expf(-bv));
        }
        __syncthreads();

        const float tot_q_sq = s_norm[0][0] + s_norm[1][0] + s_norm[2][0] + s_norm[3][0];
        const float tot_k_sq = s_norm[0][1] + s_norm[1][1] + s_norm[2][1] + s_norm[3][1];
        s_q[tid] = q_raw * rsqrtf(tot_q_sq + 1e-6f) * 0.08838834764831845f;
        s_k[tid] = k_raw * rsqrtf(tot_k_sq + 1e-6f);
        __syncthreads();

        const float alpha_t = s_scalars[0];
        const float beta_t  = s_scalars[1];
        const float kv_k0   = s_k[k0];
        const float kv_k1   = s_k[k1];
        const float qv_q0   = s_q[k0];
        const float qv_q1   = s_q[k1];

        float kv_acc[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            s0.v[j] *= alpha_t;
            s1.v[j] *= alpha_t;
            kv_acc[j] = fmaf(s1.v[j], kv_k1, s0.v[j] * kv_k0);
            kv_acc[j] += __shfl_xor_sync(0xffffffffu, kv_acc[j], 16);
            kv_acc[j] += __shfl_xor_sync(0xffffffffu, kv_acc[j], 8);
            kv_acc[j] += __shfl_xor_sync(0xffffffffu, kv_acc[j], 4);
            kv_acc[j] += __shfl_xor_sync(0xffffffffu, kv_acc[j], 2);
        }
        if ((lane_id >> 1) == 0) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) s_kv[warp_id][v_off + j] = kv_acc[j];
        }
        __syncthreads();

        float o_acc[8];
        float delta_reg[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float kv_m = s_kv[0][v_off + j] + s_kv[1][v_off + j]
                             + s_kv[2][v_off + j] + s_kv[3][v_off + j];
            const float delta = beta_t * (s_v[v_off + j] - kv_m);
            delta_reg[j] = delta;
            s0.v[j] = fmaf(kv_k0, delta, s0.v[j]);
            s1.v[j] = fmaf(kv_k1, delta, s1.v[j]);
            o_acc[j] = fmaf(s1.v[j], qv_q1, s0.v[j] * qv_q0);
        }

        if (t == 0 && write_anchor) {
            st256_coherent_f32x8(S_head + static_cast<int64_t>(k0) * 128 + v_base + v_off, s0);
            st256_coherent_f32x8(S_head + static_cast<int64_t>(k1) * 128 + v_base + v_off, s1);
        } else {
            const int d_idx = write_anchor ? (t - 1) : t;
            if (diary_k != nullptr && diary_delta != nullptr && diary_alpha != nullptr &&
                d_idx >= 0 && d_idx < diary_cap) {
                const int64_t row_off = wr_base_vec + (static_cast<int64_t>(d_idx) * 32 + h_v) * 128;
                if (v_tile == 0) {
                    diary_k[row_off + tid] = s_k[tid];
                    if (tid == 0) {
                        diary_alpha[wr_base_alp + static_cast<int64_t>(d_idx) * 32 + h_v] = alpha_t;
                    }
                }
                if (tid < 2) {
                    float* dd = diary_delta + row_off + v_base + v_off;
                    *reinterpret_cast<float4*>(dd)     = make_float4(delta_reg[0], delta_reg[1], delta_reg[2], delta_reg[3]);
                    *reinterpret_cast<float4*>(dd + 4) = make_float4(delta_reg[4], delta_reg[5], delta_reg[6], delta_reg[7]);
                }
            }
        }

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            o_acc[j] += __shfl_xor_sync(0xffffffffu, o_acc[j], 16);
            o_acc[j] += __shfl_xor_sync(0xffffffffu, o_acc[j], 8);
            o_acc[j] += __shfl_xor_sync(0xffffffffu, o_acc[j], 4);
            o_acc[j] += __shfl_xor_sync(0xffffffffu, o_acc[j], 2);
        }
        if ((lane_id >> 1) == 0) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) s_o[obuf][warp_id][v_off + j] = o_acc[j];
        }
        __syncthreads();

        if (tid < 16) {
            const float o_val = s_o[obuf][0][tid] + s_o[obuf][1][tid]
                              + s_o[obuf][2][tid] + s_o[obuf][3][tid];
            core_out[(static_cast<int64_t>(t) * 32 + h_v) * 128 + v_base + tid] = o_val;
        }
    }
}

// ============================================================================
// Wave 2 Fused Conv1d+SiLU + Coalesced LDG.256/STG.256 GDN Verify Replay!
//   - Eliminates 30 gdn_conv1d_silu_split_prefill launches (-30 graph nodes, -0.082 ms!)
//   - Zero d_gdn_q/k/v HBM writes/reads; 100% bit-exact BF16-rounded SiLU conv taps!
// Grid: (8, 32, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(128, 6) gdn_conv1d_verify_replay_b8_kernel(
    float* S_state,                                // [32, 128_K, 128_V] FP32 (V-contiguous)
    const __nv_bfloat16* __restrict__ qkvz_in,     // [W, 12288] BF16 (q:0..2047, k:2048..4095, v:4096..8191)
    const __nv_bfloat16* __restrict__ conv_w,      // [8192, 4] BF16
    const __nv_bfloat16* __restrict__ conv_ring,   // [4, 8192] BF16 (read-only during verify!)
    const __nv_bfloat16* __restrict__ a_in,        // [W, ab_stride]
    const __nv_bfloat16* __restrict__ b_in,        // [W, ab_stride]
    const __nv_bfloat16* __restrict__ A_log,       // [32]
    const __nv_bfloat16* __restrict__ dt_bias,     // [32]
    float* __restrict__ core_out,                  // [W, 32, 128] FP32
    float* diary_k,                                // [2, diary_cap, 32, 128]
    float* diary_delta,                            // [2, diary_cap, 32, 128]
    float* diary_alpha,                            // [2, diary_cap, 32]
    const int32_t* pos_base_ptr,                   // device [1]: base_pos
    const int32_t* replay_meta_ptr,                // device [4]: [0]=k_prev, [1]=rd_slot, [2]=write_anchor
    int32_t diary_cap,
    int32_t ab_stride,
    int32_t W
) {
    const int v_tile  = static_cast<int>(blockIdx.x); // 0..7 -> 16 V-cols/CTA!
    const int h_v     = static_cast<int>(blockIdx.y); // 0..31
    const int tid     = static_cast<int>(threadIdx.x); // 0..127
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int h_k     = h_v >> 1;
    const int v_base  = v_tile * 16;
    const int k0      = tid >> 1;
    const int k1      = k0 + 64;
    const int v_off   = (tid & 1) * 8;

    // Preload immutable conv_w for q, k (and v for tid < 16) BEFORE pdl_wait()!
    const int c_q = h_k * 128 + tid;
    const int c_k = 2048 + c_q;
    const int c_v = 4096 + h_v * 128 + v_base + (tid & 15);
    const uint64_t wq_raw = __ldg(reinterpret_cast<const uint64_t*>(conv_w + static_cast<int64_t>(c_q) * 4));
    const uint64_t wk_raw = __ldg(reinterpret_cast<const uint64_t*>(conv_w + static_cast<int64_t>(c_k) * 4));
    uint64_t wv_raw = 0ull;
    if (tid < 16) {
        wv_raw = __ldg(reinterpret_cast<const uint64_t*>(conv_w + static_cast<int64_t>(c_v) * 4));
    }

    pdl_wait();
    pdl_launch_dependents();

    const int32_t base_pos     = *pos_base_ptr;
    const int32_t k_prev       = replay_meta_ptr[0];
    const int32_t rd_slot      = replay_meta_ptr[1] & 1;
    const int32_t write_anchor = replay_meta_ptr[2];
    const int32_t wr_slot      = rd_slot ^ 1;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_v[16];
    __shared__ float s_norm[4][2];
    __shared__ float s_kv[4][16];
    __shared__ float s_o[2][4][16];
    __shared__ float s_scalars[2];

    float exp_alog = 0.0f;
    float dtb      = 0.0f;
    if (tid == 0) {
        exp_alog = expf(__bfloat162float(__ldg(A_log + h_v)));
        dtb      = __bfloat162float(__ldg(dt_bias + h_v));
    }

    float* S_head = S_state + static_cast<int64_t>(h_v) * 16384;
    f32x8 s0 = ld256_coherent_f32x8(S_head + static_cast<int64_t>(k0) * 128 + v_base + v_off);
    f32x8 s1 = ld256_coherent_f32x8(S_head + static_cast<int64_t>(k1) * 128 + v_base + v_off);

    // Step A: Replay 0..k_prev-1 accepted updates from rd_slot
    if (k_prev > 0 && diary_k != nullptr && diary_delta != nullptr && diary_alpha != nullptr) {
        const int64_t rd_base_vec = static_cast<int64_t>(rd_slot) * diary_cap * 32 * 128;
        const int64_t rd_base_alp = static_cast<int64_t>(rd_slot) * diary_cap * 32;
        for (int r = 0; r < k_prev; ++r) {
            const int64_t row_off = rd_base_vec + (static_cast<int64_t>(r) * 32 + h_v) * 128;
            s_k[tid] = __ldg(diary_k + row_off + tid);
            if (tid < 16) s_v[tid] = __ldg(diary_delta + row_off + v_base + tid);
            if (tid == 0) s_scalars[0] = __ldg(diary_alpha + rd_base_alp + static_cast<int64_t>(r) * 32 + h_v);
            __syncthreads();
            const float a_r  = s_scalars[0];
            const float k0_r = s_k[k0];
            const float k1_r = s_k[k1];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float dj = s_v[v_off + j];
                s0.v[j] = fmaf(k0_r, dj, a_r * s0.v[j]);
                s1.v[j] = fmaf(k1_r, dj, a_r * s1.v[j]);
            }
            __syncthreads();
        }
        if (!write_anchor) {
            st256_coherent_f32x8(S_head + static_cast<int64_t>(k0) * 128 + v_base + v_off, s0);
            st256_coherent_f32x8(S_head + static_cast<int64_t>(k1) * 128 + v_base + v_off, s1);
        }
    }

    // Initialize 3-tap shift registers from read-only conv_ring (4 slots, ring_cap == 4!)
    const int32_t rm3 = (base_pos - 3) & 3;
    const int32_t rm2 = (base_pos - 2) & 3;
    const int32_t rm1 = (base_pos - 1) & 3;
    float qx0 = (base_pos >= 3) ? __bfloat162float(conv_ring[static_cast<int64_t>(rm3) * 8192 + c_q]) : 0.0f;
    float qx1 = (base_pos >= 2) ? __bfloat162float(conv_ring[static_cast<int64_t>(rm2) * 8192 + c_q]) : 0.0f;
    float qx2 = (base_pos >= 1) ? __bfloat162float(conv_ring[static_cast<int64_t>(rm1) * 8192 + c_q]) : 0.0f;
    float kx0 = (base_pos >= 3) ? __bfloat162float(conv_ring[static_cast<int64_t>(rm3) * 8192 + c_k]) : 0.0f;
    float kx1 = (base_pos >= 2) ? __bfloat162float(conv_ring[static_cast<int64_t>(rm2) * 8192 + c_k]) : 0.0f;
    float kx2 = (base_pos >= 1) ? __bfloat162float(conv_ring[static_cast<int64_t>(rm1) * 8192 + c_k]) : 0.0f;
    float vx0 = 0.0f, vx1 = 0.0f, vx2 = 0.0f;
    if (tid < 16) {
        vx0 = (base_pos >= 3) ? __bfloat162float(conv_ring[static_cast<int64_t>(rm3) * 8192 + c_v]) : 0.0f;
        vx1 = (base_pos >= 2) ? __bfloat162float(conv_ring[static_cast<int64_t>(rm2) * 8192 + c_v]) : 0.0f;
        vx2 = (base_pos >= 1) ? __bfloat162float(conv_ring[static_cast<int64_t>(rm1) * 8192 + c_v]) : 0.0f;
    }

    auto eval_conv = [](uint64_t wr, float x0, float x1, float x2, float x3) -> float {
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wr);
        const float2 w01 = __bfloat1622float2(wb[0]);
        const float2 w23 = __bfloat1622float2(wb[1]);
        const float acc = fmaf(w23.y, x3, fmaf(w23.x, x2, fmaf(w01.y, x1, w01.x * x0)));
        return __bfloat162float(__float2bfloat16_rn(silu_f32(acc)));
    };

    const int64_t wr_base_vec = static_cast<int64_t>(wr_slot) * diary_cap * 32 * 128;
    const int64_t wr_base_alp = static_cast<int64_t>(wr_slot) * diary_cap * 32;

    for (int t = 0; t < W; ++t) {
        const int obuf = t & 1;
        const int64_t row_qkvz = static_cast<int64_t>(t) * 12288;
        const float qx3 = __bfloat162float(qkvz_in[row_qkvz + c_q]);
        const float kx3 = __bfloat162float(qkvz_in[row_qkvz + c_k]);
        const float q_raw = eval_conv(wq_raw, qx0, qx1, qx2, qx3);
        const float k_raw = eval_conv(wk_raw, kx0, kx1, kx2, kx3);
        qx0 = qx1; qx1 = qx2; qx2 = qx3;
        kx0 = kx1; kx1 = kx2; kx2 = kx3;

        const float q_sq = warp_reduce_sum(q_raw * q_raw);
        const float k_sq = warp_reduce_sum(k_raw * k_raw);
        if (lane_id == 0) {
            s_norm[warp_id][0] = q_sq;
            s_norm[warp_id][1] = k_sq;
        }
        if (tid < 16) {
            const float vx3 = __bfloat162float(qkvz_in[row_qkvz + c_v]);
            s_v[tid] = eval_conv(wv_raw, vx0, vx1, vx2, vx3);
            vx0 = vx1; vx1 = vx2; vx2 = vx3;
        }
        if (tid == 0) {
            const float av = __bfloat162float(a_in[static_cast<int64_t>(t) * ab_stride + h_v]);
            const float bv = __bfloat162float(b_in[static_cast<int64_t>(t) * ab_stride + h_v]);
            s_scalars[0] = __expf(-exp_alog * softplus_f32(av + dtb));
            s_scalars[1] = 1.0f / (1.0f + __expf(-bv));
        }
        __syncthreads();

        const float tot_q_sq = s_norm[0][0] + s_norm[1][0] + s_norm[2][0] + s_norm[3][0];
        const float tot_k_sq = s_norm[0][1] + s_norm[1][1] + s_norm[2][1] + s_norm[3][1];
        s_q[tid] = q_raw * rsqrtf(tot_q_sq + 1e-6f) * 0.08838834764831845f;
        s_k[tid] = k_raw * rsqrtf(tot_k_sq + 1e-6f);
        __syncthreads();

        const float alpha_t = s_scalars[0];
        const float beta_t  = s_scalars[1];
        const float kv_k0   = s_k[k0];
        const float kv_k1   = s_k[k1];
        const float qv_q0   = s_q[k0];
        const float qv_q1   = s_q[k1];

        float kv_acc[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            s0.v[j] *= alpha_t;
            s1.v[j] *= alpha_t;
            kv_acc[j] = fmaf(s1.v[j], kv_k1, s0.v[j] * kv_k0);
            kv_acc[j] += __shfl_xor_sync(0xffffffffu, kv_acc[j], 16);
            kv_acc[j] += __shfl_xor_sync(0xffffffffu, kv_acc[j], 8);
            kv_acc[j] += __shfl_xor_sync(0xffffffffu, kv_acc[j], 4);
            kv_acc[j] += __shfl_xor_sync(0xffffffffu, kv_acc[j], 2);
        }
        if ((lane_id >> 1) == 0) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) s_kv[warp_id][v_off + j] = kv_acc[j];
        }
        __syncthreads();

        float o_acc[8];
        float delta_reg[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float kv_m = s_kv[0][v_off + j] + s_kv[1][v_off + j]
                             + s_kv[2][v_off + j] + s_kv[3][v_off + j];
            const float delta = beta_t * (s_v[v_off + j] - kv_m);
            delta_reg[j] = delta;
            s0.v[j] = fmaf(kv_k0, delta, s0.v[j]);
            s1.v[j] = fmaf(kv_k1, delta, s1.v[j]);
            o_acc[j] = fmaf(s1.v[j], qv_q1, s0.v[j] * qv_q0);
        }

        if (t == 0 && write_anchor) {
            st256_coherent_f32x8(S_head + static_cast<int64_t>(k0) * 128 + v_base + v_off, s0);
            st256_coherent_f32x8(S_head + static_cast<int64_t>(k1) * 128 + v_base + v_off, s1);
        } else {
            const int d_idx = write_anchor ? (t - 1) : t;
            if (diary_k != nullptr && diary_delta != nullptr && diary_alpha != nullptr &&
                d_idx >= 0 && d_idx < diary_cap) {
                const int64_t row_off = wr_base_vec + (static_cast<int64_t>(d_idx) * 32 + h_v) * 128;
                if (v_tile == 0) {
                    diary_k[row_off + tid] = s_k[tid];
                    if (tid == 0) {
                        diary_alpha[wr_base_alp + static_cast<int64_t>(d_idx) * 32 + h_v] = alpha_t;
                    }
                }
                if (tid < 2) {
                    float* dd = diary_delta + row_off + v_base + v_off;
                    *reinterpret_cast<float4*>(dd)     = make_float4(delta_reg[0], delta_reg[1], delta_reg[2], delta_reg[3]);
                    *reinterpret_cast<float4*>(dd + 4) = make_float4(delta_reg[4], delta_reg[5], delta_reg[6], delta_reg[7]);
                }
            }
        }

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            o_acc[j] += __shfl_xor_sync(0xffffffffu, o_acc[j], 16);
            o_acc[j] += __shfl_xor_sync(0xffffffffu, o_acc[j], 8);
            o_acc[j] += __shfl_xor_sync(0xffffffffu, o_acc[j], 4);
            o_acc[j] += __shfl_xor_sync(0xffffffffu, o_acc[j], 2);
        }
        if ((lane_id >> 1) == 0) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) s_o[obuf][warp_id][v_off + j] = o_acc[j];
        }
        __syncthreads();

        if (tid < 16) {
            const float o_val = s_o[obuf][0][tid] + s_o[obuf][1][tid]
                              + s_o[obuf][2][tid] + s_o[obuf][3][tid];
            core_out[(static_cast<int64_t>(t) * 32 + h_v) * 128 + v_base + tid] = o_val;
        }
    }
}

// ============================================================================
// Wave 3 Fused Conv1d+SiLU + GDN Verify Replay + Last-Tile RMSNormGated + MXFP8!
//   - Eliminates 30 gdn_rmsnorm_gated_sigmoid_mxfp8_prefill launches (-30 graph nodes!)
//   - Last of the 8 v_tiles per head_v (atom.acq_rel == 7) immediately runs the exact
//     4-warp RMSNormGated(sigmoid(z)) + MXFP8 quantization straight from L2-hot core_out!
// Grid: (8, 32, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(128, 6) gdn_conv1d_verify_replay_rmsnorm_mxfp8_b8_kernel(
    float* S_state,                                // [32, 128_K, 128_V] FP32
    const __nv_bfloat16* __restrict__ qkvz_in,     // [W, 12288] BF16 (q:0..2047, k:2048..4095, v:4096..8191, z:8192..12287)
    const __nv_bfloat16* __restrict__ conv_w,      // [8192, 4] BF16
    const __nv_bfloat16* __restrict__ conv_ring,   // [4, 8192] BF16
    const __nv_bfloat16* __restrict__ a_in,        // [W, ab_stride]
    const __nv_bfloat16* __restrict__ b_in,        // [W, ab_stride]
    const __nv_bfloat16* __restrict__ A_log,       // [32]
    const __nv_bfloat16* __restrict__ dt_bias,     // [32]
    const __nv_bfloat16* __restrict__ norm_w,      // [128] plain w (NO +1!)
    float* core_out,                               // [W, 32, 128] FP32
    uint8_t* __restrict__ act_q_out,               // [W, 4096] E4M3
    uint8_t* __restrict__ act_s_out,               // [W, 128]  UE8M0
    int32_t* head_done,                            // [32] self-resetting I32 counter
    float* diary_k,                                // [2, diary_cap, 32, 128]
    float* diary_delta,                            // [2, diary_cap, 32, 128]
    float* diary_alpha,                            // [2, diary_cap, 32]
    const int32_t* pos_base_ptr,                   // device [1]: base_pos
    const int32_t* replay_meta_ptr,                // device [4]: [0]=k_prev, [1]=rd_slot, [2]=write_anchor
    int32_t diary_cap,
    int32_t ab_stride,
    int32_t W
) {
    const int v_tile  = static_cast<int>(blockIdx.x); // 0..7
    const int h_v     = static_cast<int>(blockIdx.y); // 0..31
    const int tid     = static_cast<int>(threadIdx.x); // 0..127
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int h_k     = h_v >> 1;
    const int v_base  = v_tile * 16;
    const int k0      = tid >> 1;
    const int k1      = k0 + 64;
    const int v_off   = (tid & 1) * 8;

    const int c_q = h_k * 128 + tid;
    const int c_k = 2048 + c_q;
    const int c_v = 4096 + h_v * 128 + v_base + (tid & 15);
    const uint64_t wq_raw = __ldg(reinterpret_cast<const uint64_t*>(conv_w + static_cast<int64_t>(c_q) * 4));
    const uint64_t wk_raw = __ldg(reinterpret_cast<const uint64_t*>(conv_w + static_cast<int64_t>(c_k) * 4));
    uint64_t wv_raw = 0ull;
    if (tid < 16) {
        wv_raw = __ldg(reinterpret_cast<const uint64_t*>(conv_w + static_cast<int64_t>(c_v) * 4));
    }

    pdl_wait();
    pdl_launch_dependents();

    const int32_t base_pos     = *pos_base_ptr;
    const int32_t k_prev       = replay_meta_ptr[0];
    const int32_t rd_slot      = replay_meta_ptr[1] & 1;
    const int32_t write_anchor = replay_meta_ptr[2];
    const int32_t wr_slot      = rd_slot ^ 1;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_v[2][16];
    __shared__ float s_norm[4][2];
    __shared__ float s_kv[4][16];
    __shared__ float s_o[2][4][16];
    __shared__ float s_scalars[2];
    __shared__ float s_head_param[2];
    __shared__ int   s_is_last;

    if (tid == 0) {
        s_head_param[0] = expf(__bfloat162float(__ldg(A_log + h_v)));
        s_head_param[1] = __bfloat162float(__ldg(dt_bias + h_v));
    }

    float* S_head = S_state + static_cast<int64_t>(h_v) * 16384;
    f32x8 s0 = ld256_coherent_f32x8(S_head + static_cast<int64_t>(k0) * 128 + v_base + v_off);
    f32x8 s1 = ld256_coherent_f32x8(S_head + static_cast<int64_t>(k1) * 128 + v_base + v_off);

    if (k_prev > 0 && diary_k != nullptr && diary_delta != nullptr && diary_alpha != nullptr) {
        const int64_t rd_base_vec = static_cast<int64_t>(rd_slot) * diary_cap * 32 * 128;
        const int64_t rd_base_alp = static_cast<int64_t>(rd_slot) * diary_cap * 32;
        for (int r = 0; r < k_prev; ++r) {
            const int64_t row_off = rd_base_vec + (static_cast<int64_t>(r) * 32 + h_v) * 128;
            s_k[tid] = __ldg(diary_k + row_off + tid);
            if (tid < 16) s_v[0][tid] = __ldg(diary_delta + row_off + v_base + tid);
            if (tid == 0) s_scalars[0] = __ldg(diary_alpha + rd_base_alp + static_cast<int64_t>(r) * 32 + h_v);
            __syncthreads();
            const float a_r  = s_scalars[0];
            const float k0_r = s_k[k0];
            const float k1_r = s_k[k1];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float dj = s_v[0][v_off + j];
                s0.v[j] = fmaf(k0_r, dj, a_r * s0.v[j]);
                s1.v[j] = fmaf(k1_r, dj, a_r * s1.v[j]);
            }
            __syncthreads();
        }
        if (!write_anchor) {
            st256_coherent_f32x8(S_head + static_cast<int64_t>(k0) * 128 + v_base + v_off, s0);
            st256_coherent_f32x8(S_head + static_cast<int64_t>(k1) * 128 + v_base + v_off, s1);
        }
    }

    const int32_t rm3 = (base_pos - 3) & 3;
    const int32_t rm2 = (base_pos - 2) & 3;
    const int32_t rm1 = (base_pos - 1) & 3;
    float qx0 = (base_pos >= 3) ? __bfloat162float(conv_ring[static_cast<int64_t>(rm3) * 8192 + c_q]) : 0.0f;
    float qx1 = (base_pos >= 2) ? __bfloat162float(conv_ring[static_cast<int64_t>(rm2) * 8192 + c_q]) : 0.0f;
    float qx2 = (base_pos >= 1) ? __bfloat162float(conv_ring[static_cast<int64_t>(rm1) * 8192 + c_q]) : 0.0f;
    float kx0 = (base_pos >= 3) ? __bfloat162float(conv_ring[static_cast<int64_t>(rm3) * 8192 + c_k]) : 0.0f;
    float kx1 = (base_pos >= 2) ? __bfloat162float(conv_ring[static_cast<int64_t>(rm2) * 8192 + c_k]) : 0.0f;
    float kx2 = (base_pos >= 1) ? __bfloat162float(conv_ring[static_cast<int64_t>(rm1) * 8192 + c_k]) : 0.0f;
    float vx0 = 0.0f, vx1 = 0.0f, vx2 = 0.0f;
    if (tid < 16) {
        vx0 = (base_pos >= 3) ? __bfloat162float(conv_ring[static_cast<int64_t>(rm3) * 8192 + c_v]) : 0.0f;
        vx1 = (base_pos >= 2) ? __bfloat162float(conv_ring[static_cast<int64_t>(rm2) * 8192 + c_v]) : 0.0f;
        vx2 = (base_pos >= 1) ? __bfloat162float(conv_ring[static_cast<int64_t>(rm1) * 8192 + c_v]) : 0.0f;
    }

    auto eval_conv = [](uint64_t wr, float x0, float x1, float x2, float x3) -> float {
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wr);
        const float2 w01 = __bfloat1622float2(wb[0]);
        const float2 w23 = __bfloat1622float2(wb[1]);
        const float acc = fmaf(w23.y, x3, fmaf(w23.x, x2, fmaf(w01.y, x1, w01.x * x0)));
        return __bfloat162float(__float2bfloat16_rn(silu_f32(acc)));
    };

    const int64_t wr_base_vec = static_cast<int64_t>(wr_slot) * diary_cap * 32 * 128;
    const int64_t wr_base_alp = static_cast<int64_t>(wr_slot) * diary_cap * 32;

    for (int t = 0; t < W; ++t) {
        const int obuf = t & 1;
        const int64_t row_qkvz = static_cast<int64_t>(t) * 12288;
        const float qx3 = __bfloat162float(qkvz_in[row_qkvz + c_q]);
        const float kx3 = __bfloat162float(qkvz_in[row_qkvz + c_k]);
        const float q_raw = eval_conv(wq_raw, qx0, qx1, qx2, qx3);
        const float k_raw = eval_conv(wk_raw, kx0, kx1, kx2, kx3);
        qx0 = qx1; qx1 = qx2; qx2 = qx3;
        kx0 = kx1; kx1 = kx2; kx2 = kx3;

        const float q_sq = warp_reduce_sum(q_raw * q_raw);
        const float k_sq = warp_reduce_sum(k_raw * k_raw);
        if (lane_id == 0) {
            s_norm[warp_id][0] = q_sq;
            s_norm[warp_id][1] = k_sq;
        }
        if (tid < 16) {
            const float vx3 = __bfloat162float(qkvz_in[row_qkvz + c_v]);
            s_v[obuf][tid] = eval_conv(wv_raw, vx0, vx1, vx2, vx3);
            vx0 = vx1; vx1 = vx2; vx2 = vx3;
        }
        if (tid == 0) {
            const float av = __bfloat162float(a_in[static_cast<int64_t>(t) * ab_stride + h_v]);
            const float bv = __bfloat162float(b_in[static_cast<int64_t>(t) * ab_stride + h_v]);
            s_scalars[0] = __expf(-s_head_param[0] * softplus_f32(av + s_head_param[1]));
            s_scalars[1] = 1.0f / (1.0f + __expf(-bv));
        }
        // Barrier #1: publishes s_norm, s_v, s_scalars AND prior token's s_o[obuf ^ 1]!
        __syncthreads();

        if (t > 0 && tid < 16) {
            const int prev_obuf = obuf ^ 1;
            const float o_val = s_o[prev_obuf][0][tid] + s_o[prev_obuf][1][tid]
                              + s_o[prev_obuf][2][tid] + s_o[prev_obuf][3][tid];
            core_out[(static_cast<int64_t>(t - 1) * 32 + h_v) * 128 + v_base + tid] = o_val;
        }

        const float tot_q_sq = s_norm[0][0] + s_norm[1][0] + s_norm[2][0] + s_norm[3][0];
        const float tot_k_sq = s_norm[0][1] + s_norm[1][1] + s_norm[2][1] + s_norm[3][1];
        s_q[tid] = q_raw * rsqrtf(tot_q_sq + 1e-6f) * 0.08838834764831845f;
        s_k[tid] = k_raw * rsqrtf(tot_k_sq + 1e-6f);
        __syncthreads();

        const float alpha_t = s_scalars[0];
        const float beta_t  = s_scalars[1];
        const float kv_k0   = s_k[k0];
        const float kv_k1   = s_k[k1];
        const float qv_q0   = s_q[k0];
        const float qv_q1   = s_q[k1];

        float kv_acc[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            s0.v[j] *= alpha_t;
            s1.v[j] *= alpha_t;
            kv_acc[j] = fmaf(s1.v[j], kv_k1, s0.v[j] * kv_k0);
            kv_acc[j] += __shfl_xor_sync(0xffffffffu, kv_acc[j], 16);
            kv_acc[j] += __shfl_xor_sync(0xffffffffu, kv_acc[j], 8);
            kv_acc[j] += __shfl_xor_sync(0xffffffffu, kv_acc[j], 4);
            kv_acc[j] += __shfl_xor_sync(0xffffffffu, kv_acc[j], 2);
        }
        if ((lane_id >> 1) == 0) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) s_kv[warp_id][v_off + j] = kv_acc[j];
        }
        __syncthreads();

        float o_acc[8];
        float delta_reg[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float kv_m = s_kv[0][v_off + j] + s_kv[1][v_off + j]
                             + s_kv[2][v_off + j] + s_kv[3][v_off + j];
            const float delta = beta_t * (s_v[obuf][v_off + j] - kv_m);
            delta_reg[j] = delta;
            s0.v[j] = fmaf(kv_k0, delta, s0.v[j]);
            s1.v[j] = fmaf(kv_k1, delta, s1.v[j]);
            o_acc[j] = fmaf(s1.v[j], qv_q1, s0.v[j] * qv_q0);
        }

        if (t == 0 && write_anchor) {
            st256_coherent_f32x8(S_head + static_cast<int64_t>(k0) * 128 + v_base + v_off, s0);
            st256_coherent_f32x8(S_head + static_cast<int64_t>(k1) * 128 + v_base + v_off, s1);
        } else {
            const int d_idx = write_anchor ? (t - 1) : t;
            if (diary_k != nullptr && diary_delta != nullptr && diary_alpha != nullptr &&
                d_idx >= 0 && d_idx < diary_cap) {
                const int64_t row_off = wr_base_vec + (static_cast<int64_t>(d_idx) * 32 + h_v) * 128;
                if (v_tile == 0) {
                    diary_k[row_off + tid] = s_k[tid];
                    if (tid == 0) {
                        diary_alpha[wr_base_alp + static_cast<int64_t>(d_idx) * 32 + h_v] = alpha_t;
                    }
                }
                if (tid < 2) {
                    float* dd = diary_delta + row_off + v_base + v_off;
                    *reinterpret_cast<float4*>(dd)     = make_float4(delta_reg[0], delta_reg[1], delta_reg[2], delta_reg[3]);
                    *reinterpret_cast<float4*>(dd + 4) = make_float4(delta_reg[4], delta_reg[5], delta_reg[6], delta_reg[7]);
                }
            }
        }

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            o_acc[j] += __shfl_xor_sync(0xffffffffu, o_acc[j], 16);
            o_acc[j] += __shfl_xor_sync(0xffffffffu, o_acc[j], 8);
            o_acc[j] += __shfl_xor_sync(0xffffffffu, o_acc[j], 4);
            o_acc[j] += __shfl_xor_sync(0xffffffffu, o_acc[j], 2);
        }
        if ((lane_id >> 1) == 0) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) s_o[obuf][warp_id][v_off + j] = o_acc[j];
        }
    }

    // Final barrier publishes last token's s_o[(W-1)&1] -> flush core_out[W-1] + __threadfence()!
    __syncthreads();
    if (W > 0 && tid < 16) {
        const int last_obuf = (W - 1) & 1;
        const float o_val = s_o[last_obuf][0][tid] + s_o[last_obuf][1][tid]
                          + s_o[last_obuf][2][tid] + s_o[last_obuf][3][tid];
        core_out[(static_cast<int64_t>(W - 1) * 32 + h_v) * 128 + v_base + tid] = o_val;
        __threadfence();
    }
    __syncthreads();
    if (tid == 0) {
        int prev;
        asm volatile(
            "atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n"
            : "=r"(prev)
            : "l"(&head_done[h_v])
            : "memory"
        );
        s_is_last = (prev == 7) ? 1 : 0;
    }
    __syncthreads();

    if (s_is_last) {
        const int d0 = lane_id * 4;
        const uint2 w_u = __ldg(reinterpret_cast<const uint2*>(norm_w + d0));
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w_u);
        const float2 w01 = __bfloat1622float2(wb[0]);
        const float2 w23 = __bfloat1622float2(wb[1]);

        for (int t = warp_id; t < W; t += 4) {
            const int64_t o_idx = (static_cast<int64_t>(t) * 32 + h_v) * 128 + d0;
            float4 cf;
            asm volatile(
                "ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                : "=f"(cf.x), "=f"(cf.y), "=f"(cf.z), "=f"(cf.w)
                : "l"(core_out + o_idx)
            );
            const float o0 = __bfloat162float(__float2bfloat16_rn(cf.x));
            const float o1 = __bfloat162float(__float2bfloat16_rn(cf.y));
            const float o2 = __bfloat162float(__float2bfloat16_rn(cf.z));
            const float o3 = __bfloat162float(__float2bfloat16_rn(cf.w));

            const float sq = warp_reduce_sum(o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3);
            const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + 1e-6f);

            const uint2 z_u = *reinterpret_cast<const uint2*>(
                qkvz_in + static_cast<int64_t>(t) * 12288 + 8192 + h_v * 128 + d0
            );
            const __nv_bfloat162* zb = reinterpret_cast<const __nv_bfloat162*>(&z_u);
            const float2 z01 = __bfloat1622float2(zb[0]);
            const float2 z23 = __bfloat1622float2(zb[1]);

            const float r0 = (w01.x * __bfloat162float(__float2bfloat16_rn(o0 * inv_rms))) * sigmoid_f32(z01.x);
            const float r1 = (w01.y * __bfloat162float(__float2bfloat16_rn(o1 * inv_rms))) * sigmoid_f32(z01.y);
            const float r2 = (w23.x * __bfloat162float(__float2bfloat16_rn(o2 * inv_rms))) * sigmoid_f32(z23.x);
            const float r3 = (w23.y * __bfloat162float(__float2bfloat16_rn(o3 * inv_rms))) * sigmoid_f32(z23.y);

            const __nv_bfloat162 out01 = __float22bfloat162_rn(make_float2(r0, r1));
            const __nv_bfloat162 out23 = __float22bfloat162_rn(make_float2(r2, r3));
            const float2 f01 = __bfloat1622float2(out01);
            const float2 f23 = __bfloat1622float2(out23);

            float amax = fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));

            uint8_t ue8m0 = 127u;
            float inv_scale = 1.0f;
            if (amax > 0.0f) {
                const float needed = amax * (1.0f / 448.0f);
                const uint32_t bits = __float_as_uint(needed);
                int exp_u = static_cast<int>((bits >> 23) & 0xFFu) - 127;
                if ((bits & 0x7FFFFFu) != 0u) exp_u += 1;
                int biased = exp_u + 127;
                if (biased < 1) biased = 1;
                if (biased > 254) biased = 254;
                ue8m0 = static_cast<uint8_t>(biased);
                inv_scale = __uint_as_float(static_cast<uint32_t>(254 - biased) << 23);
            }
            const uint16_t p0 = gdn_cvt_e4m3x2_f32(f01.x * inv_scale, f01.y * inv_scale);
            const uint16_t p1 = gdn_cvt_e4m3x2_f32(f23.x * inv_scale, f23.y * inv_scale);
            *reinterpret_cast<uint32_t*>(act_q_out + o_idx) =
                static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
            if ((lane_id & 7) == 0) {
                act_s_out[o_idx >> 5] = ue8m0;
            }
        }
        __syncthreads();
        if (tid == 0) {
            asm volatile(
                "st.release.gpu.global.s32 [%0], 0;\n"
                :
                : "l"(&head_done[h_v])
                : "memory"
            );
        }
    }
}

// Explicit flush_pending_commit(): commits 0..k_prev-1 accepted diary entries into S_state (B_V = 4, 1,024 CTAs)!
// Grid: (32, 32, 1), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128, 6) gdn_flush_diary_b8_kernel(
    float* S_state,                                // [32, 128_K, 128_V] FP32
    const float* __restrict__ diary_k,             // [2, diary_cap, 32, 128]
    const float* __restrict__ diary_delta,         // [2, diary_cap, 32, 128]
    const float* __restrict__ diary_alpha,         // [2, diary_cap, 32]
    const int32_t* replay_meta_ptr,                // optional [4]: [0]=k_prev, [1]=rd_slot
    int32_t k_prev_scalar,
    int32_t rd_slot_scalar,
    int32_t diary_cap
) {
    const int v_tile = static_cast<int>(blockIdx.x); // 0..31
    const int h_v    = static_cast<int>(blockIdx.y); // 0..31
    const int tid    = static_cast<int>(threadIdx.x);
    const int v_base = v_tile * 4;

    pdl_wait();
    pdl_launch_dependents();

    const int32_t k_prev  = (replay_meta_ptr != nullptr) ? replay_meta_ptr[0] : k_prev_scalar;
    const int32_t rd_slot = (replay_meta_ptr != nullptr) ? (replay_meta_ptr[1] & 1) : (rd_slot_scalar & 1);
    if (k_prev <= 0) return;

    float* S_head = S_state + static_cast<int64_t>(h_v) * 16384;
    float4 s = *reinterpret_cast<const float4*>(S_head + static_cast<int64_t>(tid) * 128 + v_base);

    const int64_t rd_base_vec = static_cast<int64_t>(rd_slot) * diary_cap * 32 * 128;
    const int64_t rd_base_alp = static_cast<int64_t>(rd_slot) * diary_cap * 32;
    for (int r = 0; r < k_prev; ++r) {
        const float a_r = diary_alpha[rd_base_alp + static_cast<int64_t>(r) * 32 + h_v];
        const int64_t row_off = rd_base_vec + (static_cast<int64_t>(r) * 32 + h_v) * 128;
        const float k_r = diary_k[row_off + tid];
        const float4 d_r = *reinterpret_cast<const float4*>(diary_delta + row_off + v_base);
        s.x = fmaf(k_r, d_r.x, a_r * s.x);
        s.y = fmaf(k_r, d_r.y, a_r * s.y);
        s.z = fmaf(k_r, d_r.z, a_r * s.z);
        s.w = fmaf(k_r, d_r.w, a_r * s.w);
    }
    *reinterpret_cast<float4*>(S_head + static_cast<int64_t>(tid) * 128 + v_base) = s;
}
