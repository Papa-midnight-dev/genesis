#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// Per-stream GPU state descriptor uploaded ONCE per multi-stream verify step (~640 B total for C<=8!).
// Keeps the entire 48-visit C=2..4 multi-stream verify forward pass 100% statically CUDA-Graphable!
struct MsStreamDesc {
    const int32_t*       page_table;   // Global-8 page table for this stream
    const __nv_bfloat16* conv_base;    // [48 * 19968] BF16 read-only committed sconv4 histories
    __nv_bfloat16*       tape_base;    // [48 * 16 * 6656] BF16 transactional sconv4 tape
    __nv_bfloat16*       tap_base;     // [16 * 4 * 2304] BF16 DFlash 2 hidden taps
    uint8_t*             swa_k_base;   // [40 * ring_pages * 8 * 64 * 128] FP8 E4M3
    uint8_t*             swa_v_base;   // [40 * ring_pages * 8 * 128 * 64] FP8 E4M3 colv
    float*               swa_ks_base;  // [40 * ring_pages * 8 * 64] FP32
    int32_t              seq_len;      // committed seq_len BEFORE this step
    int32_t              tok_off;      // starting token offset in [0..T)
    int32_t              tok_len;      // per-stream B_c in 1..=16
    int32_t              _pad;
};

// Per-token stream routing metadata uploaded ONCE per step (`<= 32 * 16 = 512 B`).
struct MsTokenMeta {
    int32_t stream_idx; // 0..C-1
    int32_t local_idx;  // 0..B_c-1
    int32_t abs_pos;    // seq_len + local_idx
    int32_t _pad;
};

namespace {

constexpr float V_COL_SCALE = 1.0f / 32.0f;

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

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ float reduce16_bcast(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return __shfl_sync(0xffffffffu, v, 0);
}

__device__ __forceinline__ void unpack4_e4m3_f32(
    uint32_t packed, float& f0, float& f1, float& f2, float& f3
) {
    const uint16_t lo = static_cast<uint16_t>(packed & 0xFFFFu);
    const uint16_t hi = static_cast<uint16_t>(packed >> 16);
    uint32_t h0, h1;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(lo));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(hi));
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    f0 = a.x; f1 = a.y; f2 = b.x; f3 = b.y;
}

__device__ __forceinline__ void load_v4_colv_f32(
    const uint8_t* __restrict__ v_cache,
    int page_id, int kh, int d0, int slot,
    float& f0, float& f1, float& f2, float& f3
) {
    const int64_t base = ((static_cast<int64_t>(page_id) * 8 + kh) * 128 + d0) * 64 + slot;
    const uint32_t b0 = v_cache[base + 0 * 64];
    const uint32_t b1 = v_cache[base + 1 * 64];
    const uint32_t b2 = v_cache[base + 2 * 64];
    const uint32_t b3 = v_cache[base + 3 * 64];
    const uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    unpack4_e4m3_f32(packed, f0, f1, f2, f3);
}

__device__ __forceinline__ float load_ms_anc_bf16(
    const __nv_bfloat16* __restrict__ raw,
    const __nv_bfloat16* __restrict__ hist,
    int32_t a,
    int tok_off,
    int c,
    int channels
) {
    if (a >= 0) return __bfloat162float(raw[static_cast<int64_t>(tok_off + a) * channels + c]);
    if (a == -2) return __bfloat162float(hist[0 * channels + c]);
    if (a == -3) return __bfloat162float(hist[1 * channels + c]);
    if (a == -4) return __bfloat162float(hist[2 * channels + c]);
    return 0.0f;
}

} // namespace

// ============================================================================
// 1. Single-Launch Multi-Stream Q/R Clip+LogScale + K/V sconv4 + K/V Tape + K Clip + V Norm + FP8 KV Append!
//    Grid: (40, T, 1), Block: (128, 1, 1)
//    - bid  0..23: Q (128d) + R (16d) scale + L2 clip + optional Global log-scaling
//    - bid 24..31: K static/dynamic sconv4 + tape_k + L2 clip + FP8 KV append (Global paged OR SWA ring)
//    - bid 32..39: V static/dynamic sconv4 + tape_v + RMSNorm(no gamma) + FP8 colv KV append
//    100% bit-exact with solo `fused_qkvr_sconv_clip_kv_append_kernel`!
// ============================================================================
extern "C" __global__ void ms_qkvr_sconv_clip_kv_append_kernel(
    __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ q_scale,
    __nv_bfloat16* __restrict__ r,
    const __nv_bfloat16* __restrict__ r_scale,
    const __nv_bfloat16* __restrict__ k_raw,
    const __nv_bfloat16* __restrict__ k_sw,
    const float* __restrict__ k_dyn_w,
    const __nv_bfloat16* __restrict__ v_raw,
    const __nv_bfloat16* __restrict__ v_sw,
    const float* __restrict__ v_dyn_w,
    const int32_t* __restrict__ ancestors,
    uint8_t* __restrict__ g_k_pages,      // Global KV only (nullptr for SWA)
    float* __restrict__ g_k_scales,       // Global KV only (nullptr for SWA)
    uint8_t* __restrict__ g_v_pages,      // Global KV only (nullptr for SWA)
    const MsStreamDesc* __restrict__ streams,
    const MsTokenMeta* __restrict__ tok_meta,
    int T,
    int visit_idx,
    int is_global,
    int swa_idx,
    int swa_ring_pages,
    float qk_thresh,
    float rel_thresh,
    float log_alpha,
    float log_n_floor,
    float eps
) {
    pdl_wait();
    const int bid = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    const int warp_id = d >> 5;
    const int lane = d & 31;
    if (t >= T) return;

    const MsTokenMeta tm = tok_meta[t];
    if (tm.stream_idx < 0) return;
    const MsStreamDesc sd = streams[tm.stream_idx];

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
            const float pos = static_cast<float>(tm.abs_pos + 1);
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
        const __nv_bfloat16* k_hist = sd.conv_base + static_cast<int64_t>(visit_idx) * 19968;
        const int32_t a1 = ancestors[t * 3 + 0];
        const int32_t a2 = ancestors[t * 3 + 1];
        const int32_t a3 = ancestors[t * 3 + 2];

        const __nv_bfloat16 raw_bf = k_raw[static_cast<int64_t>(t) * 1024 + c];
        // Write transactional K tape for commit_multi_stream_slot!
        __nv_bfloat16* tape_k = sd.tape_base + static_cast<int64_t>(visit_idx) * 16 * 6656 + 16 * 2304;
        tape_k[static_cast<int64_t>(tm.local_idx) * 1024 + c] = raw_bf;

        const float x0 = __bfloat162float(raw_bf);
        const float x1 = load_ms_anc_bf16(k_raw, k_hist, a1, sd.tok_off, c, 1024);
        const float x2 = load_ms_anc_bf16(k_raw, k_hist, a2, sd.tok_off, c, 1024);
        const float x3 = load_ms_anc_bf16(k_raw, k_hist, a3, sd.tok_off, c, 1024);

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

        uint8_t* k_dst;
        float* ks_dst;
        int page_id, slot;
        if (is_global) {
            k_dst = g_k_pages;
            ks_dst = g_k_scales;
            page_id = sd.page_table[tm.abs_pos >> 6];
            slot = tm.abs_pos & 63;
        } else {
            const int64_t swa_k_stride = static_cast<int64_t>(swa_ring_pages) * 8 * 64 * 128;
            const int64_t swa_ks_stride = static_cast<int64_t>(swa_ring_pages) * 8 * 64;
            k_dst = sd.swa_k_base + static_cast<int64_t>(swa_idx) * swa_k_stride;
            ks_dst = sd.swa_ks_base + static_cast<int64_t>(swa_idx) * swa_ks_stride;
            const int ring_cap = swa_ring_pages * 64;
            const int rpos = tm.abs_pos % ring_cap;
            page_id = rpos >> 6;
            slot = rpos & 63;
        }
        const int64_t sc_off = (static_cast<int64_t>(page_id) * 8 + kh) * 64 + slot;
        if (d == 0) ks_dst[sc_off] = (gmax > 0.0f) ? sc : 0.0f;
        k_dst[sc_off * 128 + d] = *reinterpret_cast<const uint8_t*>(&kq);
    } else {
        const int vh = bid - 32;
        const int c = vh * 128 + d;
        const __nv_bfloat16* v_hist = sd.conv_base + static_cast<int64_t>(visit_idx) * 19968 + 3072;
        const int32_t a1 = ancestors[t * 3 + 0];
        const int32_t a2 = ancestors[t * 3 + 1];
        const int32_t a3 = ancestors[t * 3 + 2];

        const __nv_bfloat16 raw_bf = v_raw[static_cast<int64_t>(t) * 1024 + c];
        __nv_bfloat16* tape_v = sd.tape_base + static_cast<int64_t>(visit_idx) * 16 * 6656 + 16 * 3328;
        tape_v[static_cast<int64_t>(tm.local_idx) * 1024 + c] = raw_bf;

        const float x0 = __bfloat162float(raw_bf);
        const float x1 = load_ms_anc_bf16(v_raw, v_hist, a1, sd.tok_off, c, 1024);
        const float x2 = load_ms_anc_bf16(v_raw, v_hist, a2, sd.tok_off, c, 1024);
        const float x3 = load_ms_anc_bf16(v_raw, v_hist, a3, sd.tok_off, c, 1024);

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

        const __nv_fp8_e4m3 vq = __nv_fp8_e4m3(vv * 32.0f);

        uint8_t* v_dst;
        int page_id, slot;
        if (is_global) {
            v_dst = g_v_pages;
            page_id = sd.page_table[tm.abs_pos >> 6];
            slot = tm.abs_pos & 63;
        } else {
            const int64_t swa_v_stride = static_cast<int64_t>(swa_ring_pages) * 8 * 128 * 64;
            v_dst = sd.swa_v_base + static_cast<int64_t>(swa_idx) * swa_v_stride;
            const int ring_cap = swa_ring_pages * 64;
            const int rpos = tm.abs_pos % ring_cap;
            page_id = rpos >> 6;
            slot = rpos & 63;
        }
        v_dst[((static_cast<int64_t>(page_id) * 8 + vh) * 128 + d) * 64 + slot] = *reinterpret_cast<const uint8_t*>(&vq);
    }
    pdl_launch_dependents();
}

// ============================================================================
// 2. Single-Launch Multi-Stream GQA-3 Short Attention (Global ctx<=512 OR ALL 40 SWA layers!)
//    Grid: (8, T, 1), Block: (768, 1, 1) -> fused gate_attn + optional unscaled FP16 output!
// ============================================================================
template <bool IS_PAGED>
__device__ __forceinline__ void ms_flash_decode_short_gqa3_impl(
    const __nv_bfloat16* __restrict__ q,          // [T, 24, 128]
    const __nv_bfloat16* __restrict__ r,          // [T, 24, 16]
    const __nv_bfloat16* __restrict__ rel_proj_t, // [1024, 16]
    const float* __restrict__ sinks,              // [T, 24]
    const uint8_t* __restrict__ g_k_pages,        // Global only
    const float* __restrict__ g_k_scales,         // Global only
    const uint8_t* __restrict__ g_v_pages,        // Global only
    const MsStreamDesc* __restrict__ streams,
    const MsTokenMeta* __restrict__ tok_meta,
    const __nv_bfloat16* __restrict__ gate_attn,  // [T, 24, 128]
    __nv_bfloat16* __restrict__ out,              // [T, 24, 128] BF16 or __half
    int T, int swa_idx, int window_size, int swa_ring_pages, int rel_extent,
    float out_h16_scale
) {
    pdl_wait();
    constexpr int num_q_heads = 24;
    constexpr int num_kv_heads = 8;
    const int kh = static_cast<int>(blockIdx.x);   // 0..7
    const int qt = static_cast<int>(blockIdx.y);   // 0..T-1
    const int tid = static_cast<int>(threadIdx.x); // 0..767
    const int warp_id = tid >> 5;                  // 0..23
    const int qg = warp_id >> 3;                   // 0..2
    const int w8 = warp_id & 7;                    // 0..7
    const int lane = tid & 31;                     // 0..31
    const int qh = kh * 3 + qg;
    if (kh >= num_kv_heads || qt >= T) return;

    const MsTokenMeta tm = tok_meta[qt];
    if (tm.stream_idx < 0) {
        if (w8 < 4) {
            const int d = w8 * 32 + lane;
            const int64_t out_idx = (static_cast<int64_t>(qt) * num_q_heads + qh) * 128 + d;
            reinterpret_cast<uint16_t*>(out)[out_idx] = 0u;
        }
        pdl_launch_dependents();
        return;
    }
    const MsStreamDesc sd = streams[tm.stream_idx];
    const int q_pos = tm.abs_pos;
    const int ring_cap = swa_ring_pages * 64;
    const int k_start = (window_size > 0 && q_pos >= window_size) ? (q_pos - window_size + 1) : 0;
    const int k_end = q_pos + 1;

    const uint8_t* k_cache;
    const float* k_scales;
    const uint8_t* v_cache;
    const int32_t* page_table = sd.page_table;
    if constexpr (IS_PAGED) {
        k_cache = g_k_pages;
        k_scales = g_k_scales;
        v_cache = g_v_pages;
    } else {
        const int64_t swa_k_stride = static_cast<int64_t>(swa_ring_pages) * 8 * 64 * 128;
        const int64_t swa_ks_stride = static_cast<int64_t>(swa_ring_pages) * 8 * 64;
        const int64_t swa_v_stride = static_cast<int64_t>(swa_ring_pages) * 8 * 128 * 64;
        k_cache = sd.swa_k_base + static_cast<int64_t>(swa_idx) * swa_k_stride;
        k_scales = sd.swa_ks_base + static_cast<int64_t>(swa_idx) * swa_ks_stride;
        v_cache = sd.swa_v_base + static_cast<int64_t>(swa_idx) * swa_v_stride;
    }

    const int d0 = lane * 4;
    const float q_scale = 0.08838834764831845f;
    const __nv_bfloat162* q2p = reinterpret_cast<const __nv_bfloat162*>(
        q + (static_cast<int64_t>(qt) * num_q_heads + qh) * 128 + d0
    );
    const float2 fa = __bfloat1622float2(q2p[0]);
    const float2 fb = __bfloat1622float2(q2p[1]);
    const float q0 = fa.x * q_scale, q1 = fa.y * q_scale;
    const float q2 = fb.x * q_scale, q3 = fb.y * q_scale;

    const __nv_bfloat16* rp = r + (static_cast<int64_t>(qt) * num_q_heads + qh) * 16;
    const float rv = (lane < 16) ? __bfloat162float(rp[lane]) : 0.0f;

    const uint32_t* k_u32_base = reinterpret_cast<const uint32_t*>(k_cache);

    __shared__ float s_score[3][64];
    __shared__ float s_p[3][64];
    __shared__ float s_alpha[3];
    __shared__ float s_inv_l[3];
    __shared__ float s_out128[3][128];

    float m_blk = sinks[static_cast<int64_t>(qt) * num_q_heads + qh];
    float l_blk = 1.0f;
    float o_row[8];
    #pragma unroll
    for (int ri = 0; ri < 8; ++ri) o_row[ri] = 0.0f;

    const int hw = lane >> 4;
    const int l16 = lane & 15;

    const int p_first = k_start >> 6;
    const int p_last = (k_end - 1) >> 6;
    for (int p_idx = p_first; p_idx <= p_last; ++p_idx) {
        const int k0 = p_idx << 6;
        const int slot_lo = (k_start > k0) ? (k_start - k0) : 0;
        const int slot_hi = (k_end < k0 + 64) ? (k_end - k0) : 64;
        int page_id;
        if constexpr (IS_PAGED) {
            page_id = page_table[p_idx];
        } else {
            page_id = p_idx % swa_ring_pages;
        }
        const int64_t pk_base = (static_cast<int64_t>(page_id) * num_kv_heads + kh) * 64;

        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            const int s = iter * 8 + w8;
            if (s >= slot_lo && s < slot_hi) {
                const int64_t sc_off = pk_base + s;
                const float ks = k_scales[sc_off];
                const uint32_t kp = k_u32_base[sc_off * 32 + lane];
                float kv0, kv1, kv2, kv3;
                unpack4_e4m3_f32(kp, kv0, kv1, kv2, kv3);

                const int dist = q_pos - (k0 + s);
                const int rel_idx = (dist < rel_extent) ? dist : (rel_extent - 1);
                const float rel_b = (lane < 16)
                    ? __bfloat162float(rel_proj_t[static_cast<int64_t>(rel_idx) * 16 + lane])
                    : 0.0f;
                const float qk_lane = fmaf(q0, kv0, fmaf(q1, kv1, fmaf(q2, kv2, q3 * kv3))) * ks;
                const float r_lane = (lane < 16) ? (rv * rel_b) : 0.0f;
                const float score = warp_reduce_sum(qk_lane + r_lane);
                if (lane == 0) s_score[qg][s] = score;
            } else {
                if (lane == 0) s_score[qg][s] = -1e30f;
            }
        }
        __syncthreads();

        if (w8 == 0) {
            const int s0 = lane * 2;
            const int s1 = s0 + 1;
            const float sc0 = s_score[qg][s0];
            const float sc1 = s_score[qg][s1];
            const float m_tile = warp_reduce_max(fmaxf(sc0, sc1));
            const float m_new = fmaxf(m_blk, m_tile);
            const float alpha = __expf(m_blk - m_new);
            const float p0 = (sc0 > -1e29f) ? __expf(sc0 - m_new) : 0.0f;
            const float p1 = (sc1 > -1e29f) ? __expf(sc1 - m_new) : 0.0f;
            const float l_tile = warp_reduce_sum(p0 + p1);
            l_blk = l_blk * alpha + l_tile;
            m_blk = m_new;
            s_p[qg][s0] = p0 * V_COL_SCALE;
            s_p[qg][s1] = p1 * V_COL_SCALE;
            if (lane == 0) s_alpha[qg] = alpha;
        }
        __syncthreads();

        const float p0 = s_p[qg][l16 * 4 + 0];
        const float p1 = s_p[qg][l16 * 4 + 1];
        const float p2 = s_p[qg][l16 * 4 + 2];
        const float p3 = s_p[qg][l16 * 4 + 3];
        const float alpha = s_alpha[qg];
        const uint32_t* v_u32 = reinterpret_cast<const uint32_t*>(
            v_cache + ((static_cast<int64_t>(page_id) * num_kv_heads + kh) * 128 + w8 * 16) * 64
        );
        #pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
            const uint32_t v4 = v_u32[(ri * 2 + hw) * 16 + l16];
            const uint16_t lo16 = static_cast<uint16_t>(v4 & 0xFFFFu);
            const uint16_t hi16 = static_cast<uint16_t>(v4 >> 16);
            uint32_t h2_lo, h2_hi;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_lo) : "h"(lo16));
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_hi) : "h"(hi16));
            const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&h2_lo));
            const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&h2_hi));
            o_row[ri] = fmaf(p0, vf0.x, fmaf(p1, vf0.y, fmaf(p2, vf1.x, fmaf(p3, vf1.y, o_row[ri] * alpha))));
        }
    }

    if (w8 == 0 && lane == 0) s_inv_l[qg] = 1.0f / l_blk;
    #pragma unroll
    for (int ri = 0; ri < 8; ++ri) {
        float s = o_row[ri];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            s += __shfl_xor_sync(0xffffffffu, s, off);
        }
        if (l16 == 0) s_out128[qg][w8 * 16 + ri * 2 + hw] = s;
    }
    __syncthreads();

    if (w8 < 4) {
        const int d = w8 * 32 + lane;
        float y = s_out128[qg][d] * s_inv_l[qg];
        const int64_t out_idx = (static_cast<int64_t>(qt) * num_q_heads + qh) * 128 + d;
        if (gate_attn != nullptr) {
            const float gv = __bfloat162float(gate_attn[out_idx]);
            y *= 1.0f / (1.0f + __expf(-gv));
        }
        if (out_h16_scale > 0.0f) {
            const float y_bf = __bfloat162float(__float2bfloat16_rn(y));
            reinterpret_cast<__half*>(out)[out_idx] = __float2half_rn(y_bf * out_h16_scale);
        } else {
            out[out_idx] = __float2bfloat16_rn(y);
        }
    }
    pdl_launch_dependents();
}

extern "C" __global__ void ms_flash_decode_short_global_fp8_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ r,
    const __nv_bfloat16* __restrict__ rel_proj_t, const float* __restrict__ sinks,
    const uint8_t* __restrict__ g_k_pages, const float* __restrict__ g_k_scales,
    const uint8_t* __restrict__ g_v_pages,
    const MsStreamDesc* __restrict__ streams, const MsTokenMeta* __restrict__ tok_meta,
    const __nv_bfloat16* __restrict__ gate_attn, __nv_bfloat16* __restrict__ out,
    int T, int rel_extent, float out_h16_scale
) {
    ms_flash_decode_short_gqa3_impl<true>(
        q, r, rel_proj_t, sinks, g_k_pages, g_k_scales, g_v_pages,
        streams, tok_meta, gate_attn, out, T, 0, 0, 0, rel_extent, out_h16_scale
    );
}

extern "C" __global__ void ms_flash_decode_short_swa_fp8_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ r,
    const __nv_bfloat16* __restrict__ rel_proj_t, const float* __restrict__ sinks,
    const MsStreamDesc* __restrict__ streams, const MsTokenMeta* __restrict__ tok_meta,
    const __nv_bfloat16* __restrict__ gate_attn, __nv_bfloat16* __restrict__ out,
    int T, int swa_idx, int window_size, int swa_ring_pages, int rel_extent, float out_h16_scale
) {
    ms_flash_decode_short_gqa3_impl<false>(
        q, r, rel_proj_t, sinks, nullptr, nullptr, nullptr,
        streams, tok_meta, gate_attn, out, T, swa_idx, window_size, swa_ring_pages, rel_extent, out_h16_scale
    );
}

// ============================================================================
// 3. Single-Launch Multi-Stream Split-K Global Attention Stage 1 (ctx > 512!)
//    Grid: (8, num_splits, T), Block: (256, 1, 1) -> reduced by existing flash_decode_splitk_reduce_kernel!
// ============================================================================
extern "C" __global__ void ms_flash_decode_splitk_global_fp8_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ r,
    const __nv_bfloat16* __restrict__ rel_proj_t,
    const float* __restrict__ sinks,
    const uint8_t* __restrict__ g_k_pages,
    const float* __restrict__ g_k_scales,
    const uint8_t* __restrict__ g_v_pages,
    const MsStreamDesc* __restrict__ streams,
    const MsTokenMeta* __restrict__ tok_meta,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int T, int num_splits, int rel_extent
) {
    pdl_wait();
    constexpr int num_q_heads = 24;
    constexpr int num_kv_heads = 8;
    const int kh = static_cast<int>(blockIdx.x);   // 0..7
    const int sp = static_cast<int>(blockIdx.y);   // 0..num_splits-1
    const int qt = static_cast<int>(blockIdx.z);   // 0..T-1
    const int tid = static_cast<int>(threadIdx.x); // 0..767
    const int warp_id = tid >> 5;                  // 0..23
    const int qg = warp_id >> 3;                   // 0..2
    const int w8 = warp_id & 7;                    // 0..7
    const int lane = tid & 31;                     // 0..31
    const int qh = kh * 3 + qg;
    if (kh >= num_kv_heads || sp >= num_splits || qt >= T || qh >= num_q_heads) return;

    const MsTokenMeta tm = tok_meta[qt];
    if (tm.stream_idx < 0) {
        if (w8 < 4) {
            const int d = w8 * 32 + lane;
            const int64_t meta_idx = (static_cast<int64_t>(qt) * num_q_heads + qh) * num_splits + sp;
            if (w8 == 0 && lane == 0) {
                part_m[meta_idx] = (sp == 0) ? 0.0f : -1e30f;
                part_l[meta_idx] = (sp == 0) ? 1.0f : 0.0f;
            }
            part_o[meta_idx * 128 + d] = 0.0f;
        }
        pdl_launch_dependents();
        return;
    }
    const MsStreamDesc sd = streams[tm.stream_idx];
    const int32_t* page_table = sd.page_table;
    const int q_pos = tm.abs_pos;

    const int k_end_all = q_pos + 1;
    const int p_last_all = (k_end_all - 1) >> 6;
    const int total_pages = p_last_all + 1;
    const int p_chunk = (total_pages + num_splits - 1) / num_splits;
    const int p_lo = sp * p_chunk;
    const int p_hi = min(total_pages, p_lo + p_chunk);

    if (p_lo >= p_hi && sp > 0) {
        if (w8 == 0 && lane == 0) {
            const int64_t meta_idx = (static_cast<int64_t>(qt) * num_q_heads + qh) * num_splits + sp;
            part_m[meta_idx] = -1e30f;
            part_l[meta_idx] = 0.0f;
        }
        pdl_launch_dependents();
        return;
    }

    const int d0 = lane * 4;
    const float q_scale = 0.08838834764831845f;
    const __nv_bfloat162* q2p = reinterpret_cast<const __nv_bfloat162*>(
        q + (static_cast<int64_t>(qt) * num_q_heads + qh) * 128 + d0
    );
    const float2 fa = __bfloat1622float2(q2p[0]);
    const float2 fb = __bfloat1622float2(q2p[1]);
    const float q0 = fa.x * q_scale, q1 = fa.y * q_scale;
    const float q2 = fb.x * q_scale, q3 = fb.y * q_scale;

    const __nv_bfloat16* rp = r + (static_cast<int64_t>(qt) * num_q_heads + qh) * 16;
    const float rv = (lane < 16) ? __bfloat162float(rp[lane]) : 0.0f;
    const float rel_far_v = (lane < 16)
        ? __bfloat162float(rel_proj_t[static_cast<int64_t>(rel_extent - 1) * 16 + lane])
        : 0.0f;
    const float rdot_far = reduce16_bcast((lane < 16) ? (rv * rel_far_v) : 0.0f);

    const uint32_t* k_u32_base = reinterpret_cast<const uint32_t*>(g_k_pages);

    __shared__ float s_score[3][64];
    __shared__ float s_p[3][64];
    __shared__ float s_alpha[3];
    __shared__ float s_m_out[3];
    __shared__ float s_l_out[3];
    __shared__ float s_out128[3][128];

    float m_blk = (sp == 0) ? sinks[static_cast<int64_t>(qt) * num_q_heads + qh] : -1e30f;
    float l_blk = (sp == 0) ? 1.0f : 0.0f;
    float o_row[8];
    #pragma unroll
    for (int ri = 0; ri < 8; ++ri) o_row[ri] = 0.0f;

    const int hw = lane >> 4;
    const int l16 = lane & 15;

    for (int p_idx = p_lo; p_idx < p_hi; ++p_idx) {
        const int k0 = p_idx << 6;
        const int slot_hi = (k_end_all < k0 + 64) ? (k_end_all - k0) : 64;
        const int page_id = page_table[p_idx];
        const int64_t pk_base = (static_cast<int64_t>(page_id) * num_kv_heads + kh) * 64;

        const bool full_page = (slot_hi == 64);
        const bool is_far_page = full_page && ((q_pos - (k0 + 63)) >= rel_extent);
        if (is_far_page) {
            #pragma unroll
            for (int iter = 0; iter < 8; ++iter) {
                const int s = iter * 8 + w8;
                const int64_t sc_off = pk_base + s;
                const float ks = g_k_scales[sc_off];
                const uint32_t kp = k_u32_base[sc_off * 32 + lane];
                float kv0, kv1, kv2, kv3;
                unpack4_e4m3_f32(kp, kv0, kv1, kv2, kv3);
                const float qk_lane = fmaf(q0, kv0, fmaf(q1, kv1, fmaf(q2, kv2, q3 * kv3))) * ks;
                const float score = warp_reduce_sum(qk_lane) + rdot_far;
                if (lane == 0) s_score[qg][s] = score;
            }
        } else if (full_page) {
            #pragma unroll
            for (int iter = 0; iter < 8; ++iter) {
                const int s = iter * 8 + w8;
                const int64_t sc_off = pk_base + s;
                const float ks = g_k_scales[sc_off];
                const uint32_t kp = k_u32_base[sc_off * 32 + lane];
                float kv0, kv1, kv2, kv3;
                unpack4_e4m3_f32(kp, kv0, kv1, kv2, kv3);

                const int dist = q_pos - (k0 + s);
                const int rel_idx = (dist < rel_extent) ? dist : (rel_extent - 1);
                const float rel_b = (lane < 16)
                    ? __bfloat162float(rel_proj_t[static_cast<int64_t>(rel_idx) * 16 + lane])
                    : 0.0f;
                const float qk_lane = fmaf(q0, kv0, fmaf(q1, kv1, fmaf(q2, kv2, q3 * kv3))) * ks;
                const float r_lane = (lane < 16) ? (rv * rel_b) : 0.0f;
                const float score = warp_reduce_sum(qk_lane + r_lane);
                if (lane == 0) s_score[qg][s] = score;
            }
        } else {
            #pragma unroll
            for (int iter = 0; iter < 8; ++iter) {
                const int s = iter * 8 + w8;
                if (s < slot_hi) {
                    const int64_t sc_off = pk_base + s;
                    const float ks = g_k_scales[sc_off];
                    const uint32_t kp = k_u32_base[sc_off * 32 + lane];
                    float kv0, kv1, kv2, kv3;
                    unpack4_e4m3_f32(kp, kv0, kv1, kv2, kv3);

                    const int dist = q_pos - (k0 + s);
                    const int rel_idx = (dist < rel_extent) ? dist : (rel_extent - 1);
                    const float rel_b = (lane < 16)
                        ? __bfloat162float(rel_proj_t[static_cast<int64_t>(rel_idx) * 16 + lane])
                        : 0.0f;
                    const float qk_lane = fmaf(q0, kv0, fmaf(q1, kv1, fmaf(q2, kv2, q3 * kv3))) * ks;
                    const float r_lane = (lane < 16) ? (rv * rel_b) : 0.0f;
                    const float score = warp_reduce_sum(qk_lane + r_lane);
                    if (lane == 0) s_score[qg][s] = score;
                } else {
                    if (lane == 0) s_score[qg][s] = -1e30f;
                }
            }
        }
        asm volatile("bar.sync %0, 256;\n" :: "r"(qg + 1) : "memory");

        if (w8 == 0) {
            const int s0 = lane * 2;
            const int s1 = s0 + 1;
            const float sc0 = s_score[qg][s0];
            const float sc1 = s_score[qg][s1];
            const float m_tile = warp_reduce_max(fmaxf(sc0, sc1));
            const float m_new = (l_blk > 0.0f) ? fmaxf(m_blk, m_tile) : m_tile;
            const float alpha = (l_blk > 0.0f) ? __expf(m_blk - m_new) : 0.0f;
            const float p0 = (sc0 > -1e29f) ? __expf(sc0 - m_new) : 0.0f;
            const float p1 = (sc1 > -1e29f) ? __expf(sc1 - m_new) : 0.0f;
            const float l_tile = warp_reduce_sum(p0 + p1);
            l_blk = l_blk * alpha + l_tile;
            m_blk = m_new;
            s_p[qg][s0] = p0 * V_COL_SCALE;
            s_p[qg][s1] = p1 * V_COL_SCALE;
            if (lane == 0) s_alpha[qg] = alpha;
        }
        asm volatile("bar.sync %0, 256;\n" :: "r"(qg + 1) : "memory");

        const float p0 = s_p[qg][l16 * 4 + 0];
        const float p1 = s_p[qg][l16 * 4 + 1];
        const float p2 = s_p[qg][l16 * 4 + 2];
        const float p3 = s_p[qg][l16 * 4 + 3];
        const float alpha = s_alpha[qg];
        const uint32_t* v_u32 = reinterpret_cast<const uint32_t*>(
            g_v_pages + ((static_cast<int64_t>(page_id) * num_kv_heads + kh) * 128 + w8 * 16) * 64
        );
        #pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
            const uint32_t v4 = v_u32[(ri * 2 + hw) * 16 + l16];
            const uint16_t lo16 = static_cast<uint16_t>(v4 & 0xFFFFu);
            const uint16_t hi16 = static_cast<uint16_t>(v4 >> 16);
            uint32_t h2_lo, h2_hi;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_lo) : "h"(lo16));
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_hi) : "h"(hi16));
            const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&h2_lo));
            const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&h2_hi));
            o_row[ri] = fmaf(p0, vf0.x, fmaf(p1, vf0.y, fmaf(p2, vf1.x, fmaf(p3, vf1.y, o_row[ri] * alpha))));
        }
    }

    if (w8 == 0 && lane == 0) {
        s_m_out[qg] = m_blk;
        s_l_out[qg] = l_blk;
    }
    #pragma unroll
    for (int ri = 0; ri < 8; ++ri) {
        float s = o_row[ri];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            s += __shfl_xor_sync(0xffffffffu, s, off);
        }
        if (l16 == 0) s_out128[qg][w8 * 16 + ri * 2 + hw] = s;
    }
    asm volatile("bar.sync %0, 256;\n" :: "r"(qg + 1) : "memory");

    if (w8 < 4) {
        const int d = w8 * 32 + lane;
        const int64_t meta_idx = (static_cast<int64_t>(qt) * num_q_heads + qh) * num_splits + sp;
        if (w8 == 0 && lane == 0) {
            part_m[meta_idx] = s_m_out[qg];
            part_l[meta_idx] = s_l_out[qg];
        }
        part_o[meta_idx * 128 + d] = s_out128[qg][d];
    }
    pdl_launch_dependents();
}

// ============================================================================
// 4. Stream-Parallel Multi-Stream Post-Attn sconv4 + Boundary Snapshot + Residual + tape_a!
//    Grid: (36, c_cap + 1, 1), Block: (128, 1, 1) -> 64 contiguous channels x 2 parallel tokens/stream (6 KiB SMEM!)
//    100% coalesced full-warp 128B loads/stores, 4x fewer CTAs!
// ============================================================================
extern "C" __global__ void ms_post_attn_sconv4_resid_tape_kernel(
    const __nv_bfloat16* __restrict__ wo_out,     // [T, 2304]
    const __nv_bfloat16* __restrict__ attn_sconv, // [2304, 4]
    const int32_t* __restrict__ ancestors,        // [T, 3] (stream-local!)
    const float* __restrict__ resid_in,           // [T, 2304]
    float* __restrict__ block_state_dst,          // optional [T, 2304] (non-null at boundary!)
    float* __restrict__ resid_out,                // [T, 2304]
    const MsStreamDesc* __restrict__ streams,
    const MsTokenMeta* __restrict__ tok_meta,
    int T,
    int visit_idx,
    int hidden_size
) {
    (void)tok_meta;
    pdl_wait();
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int c_loc = tid & 63;                    // 0..63 (full-warp coalesced!)
    const int t_grp = tid >> 6;                    // 0..1
    const int c = static_cast<int>(blockIdx.x) * 64 + c_loc;
    if (c >= hidden_size) {
        pdl_launch_dependents();
        return;
    }
    const int s_idx = static_cast<int>(blockIdx.y);
    const bool is_tail = (s_idx + 1 == static_cast<int>(gridDim.y));
    const MsStreamDesc sd = streams[s_idx];

    if (is_tail) {
        const int tail_off = sd.tok_off;
        const int tail_len = sd.tok_len;
        for (int u = t_grp; u < tail_len; u += 2) {
            const int t = tail_off + u;
            if (t < T) {
                const int64_t idx = static_cast<int64_t>(t) * hidden_size + c;
                if (block_state_dst != nullptr) block_state_dst[idx] = 0.0f;
                resid_out[idx] = 0.0f;
            }
        }
        pdl_launch_dependents();
        return;
    }

    const int n_tok = sd.tok_len;
    if (n_tok <= 0) {
        pdl_launch_dependents();
        return;
    }
    const int t_off = sd.tok_off;

    __shared__ float s_xraw_f[16][64];
    __shared__ __nv_bfloat16 s_xraw_bf[16][64];

    for (int u = t_grp; u < n_tok; u += 2) {
        const __nv_bfloat16 xb = wo_out[static_cast<int64_t>(t_off + u) * hidden_size + c];
        s_xraw_bf[u][c_loc] = xb;
        s_xraw_f[u][c_loc] = __bfloat162float(xb);
    }
    __syncthreads();

    const uint2 wc_u2 = __ldg(reinterpret_cast<const uint2*>(attn_sconv + static_cast<int64_t>(c) * 4));
    const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wc_u2.x));
    const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wc_u2.y));
    const float w0 = w01.x, w1 = w01.y, w2 = w23.x, w3 = w23.y;
    const __nv_bfloat16* a_hist = sd.conv_base + static_cast<int64_t>(visit_idx) * 19968 + 6144;
    const float h0 = __bfloat162float(a_hist[0 * hidden_size + c]);
    const float h1 = __bfloat162float(a_hist[1 * hidden_size + c]);
    const float h2 = __bfloat162float(a_hist[2 * hidden_size + c]);
    __nv_bfloat16* tape_a = sd.tape_base + static_cast<int64_t>(visit_idx) * 16 * 6656;

    auto get_anc = [&](int32_t a) -> float {
        if (a >= 0) return s_xraw_f[a][c_loc];
        if (a == -2) return h0;
        if (a == -3) return h1;
        if (a == -4) return h2;
        return 0.0f;
    };

    for (int u = t_grp; u < n_tok; u += 2) {
        const int t = t_off + u;
        const float x0 = s_xraw_f[u][c_loc];
        const float x1 = get_anc(ancestors[t * 3 + 0]);
        const float x2 = get_anc(ancestors[t * 3 + 1]);
        const float x3 = get_anc(ancestors[t * 3 + 2]);
        float sc = (fmaf(w3, x0, x0) + fmaf(w2, x1, fmaf(w1, x2, w0 * x3))) * 0.4472135955f;
        sc = __bfloat162float(__float2bfloat16_rn(sc));

        const int64_t idx = static_cast<int64_t>(t) * hidden_size + c;
        if (block_state_dst != nullptr) {
            block_state_dst[idx] = resid_in[idx];
            resid_out[idx] = sc;
        } else {
            resid_out[idx] = resid_in[idx] + sc;
        }
        tape_a[static_cast<int64_t>(u) * hidden_size + c] = s_xraw_bf[u][c_loc];
    }
    pdl_launch_dependents();
}

// ============================================================================
// 5. Single-Launch Multi-Stream MoE Scatter + Post-MLP sconv4 + Residual + tape_m + DFlash2 Tap!
//    Grid: (144, 1, 1), Block: (128, 1, 1) -> 16 contiguous channels x 8 parallel tokens (T <= 32!)
// ============================================================================
extern "C" __global__ void ms_moe_scatter_sconv4_resid_tap_kernel(
    const float* __restrict__ sorted_w2_out,
    const int32_t* __restrict__ tok_to_sorted,
    const float* __restrict__ topk_weights,
    const __nv_bfloat16* __restrict__ mlp_sconv,
    const int32_t* __restrict__ ancestors,
    const float* __restrict__ resid_in,
    float* __restrict__ h_out,
    const MsStreamDesc* __restrict__ streams,
    const MsTokenMeta* __restrict__ tok_meta,
    int T,
    int visit_idx,
    int dflash_tap_slot, // -1 if no tap, else 0/1/2
    int hidden_size
) {
    pdl_wait();
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int c_loc = tid & 15;                    // 0..15
    const int t_grp = tid >> 4;                    // 0..7
    const int c = static_cast<int>(blockIdx.x) * 16 + c_loc;

    __shared__ float s_xraw_f[32][16];
    __shared__ __nv_bfloat16 s_xraw_bf[32][16];

    for (int t = t_grp; t < T; t += 8) {
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int sp = tok_to_sorted[t * 8 + k];
            const float w = topk_weights[t * 8 + k];
            sum = fmaf(w, sorted_w2_out[static_cast<int64_t>(sp) * hidden_size + c], sum);
        }
        const __nv_bfloat16 xb = __float2bfloat16_rn(sum);
        s_xraw_bf[t][c_loc] = xb;
        s_xraw_f[t][c_loc] = __bfloat162float(xb);
    }
    __syncthreads();

    const __nv_bfloat16* wc = mlp_sconv + static_cast<int64_t>(c) * 4;
    const float w0 = __bfloat162float(wc[0]);
    const float w1 = __bfloat162float(wc[1]);
    const float w2 = __bfloat162float(wc[2]);
    const float w3 = __bfloat162float(wc[3]);

    for (int t = t_grp; t < T; t += 8) {
        const MsTokenMeta tm = tok_meta[t];
        if (tm.stream_idx < 0) {
            h_out[static_cast<int64_t>(t) * hidden_size + c] = 0.0f;
            continue;
        }
        const MsStreamDesc sd = streams[tm.stream_idx];
        const __nv_bfloat16* m_hist = sd.conv_base + static_cast<int64_t>(visit_idx) * 19968 + 13056;

        auto get_anc = [&](int32_t a) -> float {
            if (a >= 0) return s_xraw_f[sd.tok_off + a][c_loc];
            if (a == -2) return __bfloat162float(m_hist[0 * hidden_size + c]);
            if (a == -3) return __bfloat162float(m_hist[1 * hidden_size + c]);
            if (a == -4) return __bfloat162float(m_hist[2 * hidden_size + c]);
            return 0.0f;
        };

        const float x0 = s_xraw_f[t][c_loc];
        const float x1 = get_anc(ancestors[t * 3 + 0]);
        const float x2 = get_anc(ancestors[t * 3 + 1]);
        const float x3 = get_anc(ancestors[t * 3 + 2]);
        float sc = (fmaf(w3, x0, x0) + fmaf(w2, x1, fmaf(w1, x2, w0 * x3))) * 0.4472135955f;
        sc = __bfloat162float(__float2bfloat16_rn(sc));

        const int64_t idx = static_cast<int64_t>(t) * hidden_size + c;
        const float hv_out = resid_in[idx] + sc;
        h_out[idx] = hv_out;

        __nv_bfloat16* tape_m = sd.tape_base + static_cast<int64_t>(visit_idx) * 16 * 6656 + 16 * 4352;
        tape_m[static_cast<int64_t>(tm.local_idx) * hidden_size + c] = s_xraw_bf[t][c_loc];

        if (dflash_tap_slot >= 0 && sd.tap_base != nullptr) {
            sd.tap_base[(static_cast<int64_t>(tm.local_idx) * 4 + dflash_tap_slot) * hidden_size + c] =
                __float2bfloat16_rn(hv_out);
        }
    }
    pdl_launch_dependents();
}

// ============================================================================
// 5b. Stream-Parallel Multi-Stream Post-MLP sconv4 + Residual + tape_m + DFlash2 Tap from BF16 `moe_out`!
//     Grid: (36, c_cap + 1, 1), Block: (128, 1, 1) -> 64 contiguous channels x 2 parallel tokens/stream (6 KiB SMEM!)
//     100% coalesced full-warp 128B loads/stores, 4x fewer CTAs!
// ============================================================================
extern "C" __global__ void ms_post_mlp_sconv4_resid_tap_kernel(
    const __nv_bfloat16* __restrict__ moe_out,    // [T, 2304]
    const __nv_bfloat16* __restrict__ mlp_sconv,  // [2304, 4]
    const int32_t* __restrict__ ancestors,        // [T, 3] (stream-local!)
    const float* __restrict__ resid_in,           // [T, 2304]
    float* __restrict__ h_out,                    // [T, 2304]
    const MsStreamDesc* __restrict__ streams,
    const MsTokenMeta* __restrict__ tok_meta,
    int T,
    int visit_idx,
    int dflash_tap_slot, // -1 if no tap, else 0/1/2
    int hidden_size
) {
    (void)tok_meta;
    pdl_wait();
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int c_loc = tid & 63;                    // 0..63 (full-warp coalesced!)
    const int t_grp = tid >> 6;                    // 0..1
    const int c = static_cast<int>(blockIdx.x) * 64 + c_loc;
    if (c >= hidden_size) {
        pdl_launch_dependents();
        return;
    }
    const int s_idx = static_cast<int>(blockIdx.y);
    const bool is_tail = (s_idx + 1 == static_cast<int>(gridDim.y));
    const MsStreamDesc sd = streams[s_idx];

    if (is_tail) {
        const int tail_off = sd.tok_off;
        const int tail_len = sd.tok_len;
        for (int u = t_grp; u < tail_len; u += 2) {
            const int t = tail_off + u;
            if (t < T) {
                h_out[static_cast<int64_t>(t) * hidden_size + c] = 0.0f;
            }
        }
        pdl_launch_dependents();
        return;
    }

    const int n_tok = sd.tok_len;
    if (n_tok <= 0) {
        pdl_launch_dependents();
        return;
    }
    const int t_off = sd.tok_off;

    __shared__ float s_xraw_f[16][64];
    __shared__ __nv_bfloat16 s_xraw_bf[16][64];

    for (int u = t_grp; u < n_tok; u += 2) {
        const __nv_bfloat16 xb = moe_out[static_cast<int64_t>(t_off + u) * hidden_size + c];
        s_xraw_bf[u][c_loc] = xb;
        s_xraw_f[u][c_loc] = __bfloat162float(xb);
    }
    __syncthreads();

    const uint2 wc_u2 = __ldg(reinterpret_cast<const uint2*>(mlp_sconv + static_cast<int64_t>(c) * 4));
    const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wc_u2.x));
    const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wc_u2.y));
    const float w0 = w01.x, w1 = w01.y, w2 = w23.x, w3 = w23.y;
    const __nv_bfloat16* m_hist = sd.conv_base + static_cast<int64_t>(visit_idx) * 19968 + 13056;
    const float h0 = __bfloat162float(m_hist[0 * hidden_size + c]);
    const float h1 = __bfloat162float(m_hist[1 * hidden_size + c]);
    const float h2 = __bfloat162float(m_hist[2 * hidden_size + c]);
    __nv_bfloat16* tape_m = sd.tape_base + static_cast<int64_t>(visit_idx) * 16 * 6656 + 16 * 4352;

    auto get_anc = [&](int32_t a) -> float {
        if (a >= 0) return s_xraw_f[a][c_loc];
        if (a == -2) return h0;
        if (a == -3) return h1;
        if (a == -4) return h2;
        return 0.0f;
    };

    for (int u = t_grp; u < n_tok; u += 2) {
        const int t = t_off + u;
        const float x0 = s_xraw_f[u][c_loc];
        const float x1 = get_anc(ancestors[t * 3 + 0]);
        const float x2 = get_anc(ancestors[t * 3 + 1]);
        const float x3 = get_anc(ancestors[t * 3 + 2]);
        float sc = (fmaf(w3, x0, x0) + fmaf(w2, x1, fmaf(w1, x2, w0 * x3))) * 0.4472135955f;
        sc = __bfloat162float(__float2bfloat16_rn(sc));

        const int64_t idx = static_cast<int64_t>(t) * hidden_size + c;
        const float hv_out = resid_in[idx] + sc;
        h_out[idx] = hv_out;

        tape_m[static_cast<int64_t>(u) * hidden_size + c] = s_xraw_bf[u][c_loc];

        if (dflash_tap_slot >= 0 && sd.tap_base != nullptr) {
            sd.tap_base[(static_cast<int64_t>(u) * 4 + dflash_tap_slot) * hidden_size + c] =
                __float2bfloat16_rn(hv_out);
        }
    }
    pdl_launch_dependents();
}

__device__ __forceinline__ void ms_qpack_mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ============================================================================
// 3b. Phase 8B: Multi-Stream Stream-Grouped Tensor-Core Q-Pack Attention!
//     Packs ALL 3 GQA Q-heads x (<= 8) tokens of each stream into ONE 256-thread CTA
//     using m16n8k16 FP16 Tensor Cores (reading each stream's KV cache ONCE instead of 8x!).
//     Grid:  (8 kv_heads, num_splits, c_cap * sub_tiles + 1)
//     Block: (256, 1, 1)  |  ~21 KiB SMEM, 0 spills!
// ============================================================================
template <bool IS_PAGED>
__device__ __forceinline__ void ms_flash_decode_qpack_gqa3_impl(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ r,
    const __nv_bfloat16* __restrict__ rel_proj_t,
    const float* __restrict__ sinks,
    const uint8_t* __restrict__ g_k_pages,
    const float* __restrict__ g_k_scales,
    const uint8_t* __restrict__ g_v_pages,
    const MsStreamDesc* __restrict__ streams,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    const __nv_bfloat16* __restrict__ gate_attn,
    __nv_bfloat16* __restrict__ direct_out,
    int T,
    int sub_tiles, // 1 for max_b <= 8, 2 for max_b <= 16
    int num_splits,
    int swa_idx,
    int window_size,
    int swa_ring_pages,
    int rel_extent,
    float out_h16_scale
) {
    pdl_wait();
    constexpr int num_q_heads = 24;
    constexpr int num_kv_heads = 8;
    constexpr float P_H16_SCALE = 1024.0f;
    constexpr float O_FIN_SCALE = V_COL_SCALE / P_H16_SCALE;

    const int kh = static_cast<int>(blockIdx.x);   // 0..7
    const int sp = static_cast<int>(blockIdx.y);   // 0..num_splits-1
    const int z = static_cast<int>(blockIdx.z);    // 0..c_cap*sub_tiles (last = tail!)
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp_id = tid >> 5;                  // 0..7
    const int lane = tid & 31;                     // 0..31
    const int gid = lane >> 2;                     // 0..7
    const int tid4 = lane & 3;                     // 0..3
    if (kh >= num_kv_heads || sp >= num_splits) return;

    // Last z-slice zeros padding tail rows stored in streams[c_cap]
    if (z + 1 == static_cast<int>(gridDim.z)) {
        const int tail_idx = (static_cast<int>(gridDim.z) - 1) / sub_tiles;
        const MsStreamDesc sd = streams[tail_idx];
        const int tail_off = sd.tok_off;
        const int tail_len = sd.tok_len;
        for (int u = 0; u < tail_len; ++u) {
            const int qt = tail_off + u;
            if (qt >= T) break;
            if (num_splits == 1 && direct_out != nullptr) {
                for (int qg = 0; qg < 3; ++qg) {
                    const int qh = kh * 3 + qg;
                    if (tid < 128) {
                        const int64_t out_idx = (static_cast<int64_t>(qt) * num_q_heads + qh) * 128 + tid;
                        reinterpret_cast<uint16_t*>(direct_out)[out_idx] = 0u;
                    }
                }
            } else {
                for (int qg = 0; qg < 3; ++qg) {
                    const int qh = kh * 3 + qg;
                    const int64_t meta_idx = (static_cast<int64_t>(qt) * num_q_heads + qh) * num_splits + sp;
                    if (tid == 0) {
                        part_m[meta_idx] = (sp == 0) ? 0.0f : -1e30f;
                        part_l[meta_idx] = (sp == 0) ? 1.0f : 0.0f;
                    }
                    if (tid < 128) {
                        part_o[meta_idx * 128 + tid] = 0.0f;
                    }
                }
            }
        }
        pdl_launch_dependents();
        return;
    }

    const int s_idx = (sub_tiles == 1) ? z : (z >> 1);
    const int w_sub = (sub_tiles == 1) ? 0 : ((z & 1) * 8);
    const MsStreamDesc sd = streams[s_idx];
    const int w_cnt = min(8, sd.tok_len - w_sub);
    if (w_cnt <= 0) {
        pdl_launch_dependents();
        return;
    }
    const int tok_base = sd.tok_off + w_sub;
    const int pos_base = sd.seq_len + w_sub;

    const uint8_t* k_cache;
    const float* k_scales;
    const uint8_t* v_cache;
    const int32_t* page_table = sd.page_table;
    if constexpr (IS_PAGED) {
        k_cache = g_k_pages;
        k_scales = g_k_scales;
        v_cache = g_v_pages;
    } else {
        const int64_t swa_k_stride = static_cast<int64_t>(swa_ring_pages) * 8 * 64 * 128;
        const int64_t swa_ks_stride = static_cast<int64_t>(swa_ring_pages) * 8 * 64;
        const int64_t swa_v_stride = static_cast<int64_t>(swa_ring_pages) * 8 * 128 * 64;
        k_cache = sd.swa_k_base + static_cast<int64_t>(swa_idx) * swa_k_stride;
        k_scales = sd.swa_ks_base + static_cast<int64_t>(swa_idx) * swa_ks_stride;
        v_cache = sd.swa_v_base + static_cast<int64_t>(swa_idx) * swa_v_stride;
    }

    const int qmin_all = pos_base;
    const int qmax_all = pos_base + w_cnt - 1;
    const int k_start_min = (window_size > 0 && qmin_all >= window_size) ? (qmin_all - window_size + 1) : 0;
    const int k_end_max = qmax_all + 1;
    const int p_first_all = k_start_min >> 6;
    const int p_last_all = (k_end_max - 1) >> 6;
    const int total_pages = p_last_all - p_first_all + 1;
    const int p_chunk = (total_pages + num_splits - 1) / num_splits;
    const int p_lo = p_first_all + sp * p_chunk;
    const int p_hi = min(p_last_all + 1, p_lo + p_chunk);

    if (p_lo >= p_hi && sp > 0) {
        if (tid < 24) {
            const int qg = tid >> 3;
            const int w8 = tid & 7;
            const int qt = tok_base + w8;
            const int qh = kh * 3 + qg;
            if (w8 < w_cnt && qt < T) {
                const int64_t meta_idx = (static_cast<int64_t>(qt) * num_q_heads + qh) * num_splits + sp;
                part_m[meta_idx] = -1e30f;
                part_l[meta_idx] = 0.0f;
            }
        }
        pdl_launch_dependents();
        return;
    }

    __shared__ float s_rdot_far[24];
    __shared__ float s_ks[64];
    __shared__ alignas(16) __half s_Q[32][136];
    __shared__ alignas(16) float s_R[24][16];
    __shared__ float s_score[24][64];
    __shared__ alignas(16) __half s_P[32][72];
    __shared__ float s_alpha[32];
    __shared__ float s_m_fin[24];
    __shared__ float s_l_fin[24];

    const float q_scale = 0.08838834764831845f;
    for (int m = warp_id; m < 32; m += 8) {
        const int qg = m >> 3;
        const int w8 = m & 7;
        const int qt = tok_base + w8;
        const int qh = kh * 3 + qg;
        const bool ok = (m < 24) && (w8 < w_cnt) && (qt < T);
        if (ok) {
            const __nv_bfloat162* q2p = reinterpret_cast<const __nv_bfloat162*>(
                q + (static_cast<int64_t>(qt) * num_q_heads + qh) * 128 + lane * 4
            );
            const float2 fa = __bfloat1622float2(q2p[0]);
            const float2 fb = __bfloat1622float2(q2p[1]);
            s_Q[m][lane * 4 + 0] = __float2half_rn(fa.x * q_scale);
            s_Q[m][lane * 4 + 1] = __float2half_rn(fa.y * q_scale);
            s_Q[m][lane * 4 + 2] = __float2half_rn(fb.x * q_scale);
            s_Q[m][lane * 4 + 3] = __float2half_rn(fb.y * q_scale);
            const float rv = (lane < 16)
                ? __bfloat162float(r[(static_cast<int64_t>(qt) * num_q_heads + qh) * 16 + lane])
                : 0.0f;
            if (lane < 16) s_R[m][lane] = rv;
            const float rf = (lane < 16)
                ? __bfloat162float(rel_proj_t[static_cast<int64_t>(rel_extent - 1) * 16 + lane])
                : 0.0f;
            const float rdot = reduce16_bcast((lane < 16) ? (rv * rf) : 0.0f);
            if (lane == 0) s_rdot_far[m] = rdot;
        } else {
            s_Q[m][lane * 4 + 0] = __float2half_rn(0.0f);
            s_Q[m][lane * 4 + 1] = __float2half_rn(0.0f);
            s_Q[m][lane * 4 + 2] = __float2half_rn(0.0f);
            s_Q[m][lane * 4 + 3] = __float2half_rn(0.0f);
            if (m >= 24) {
                s_P[m][lane * 2 + 0] = __float2half_rn(0.0f);
                s_P[m][lane * 2 + 1] = __float2half_rn(0.0f);
                if (lane == 0) s_alpha[m] = 1.0f;
            }
        }
    }
    __syncthreads();

    float m_blk[3];
    float l_blk[3];
    #pragma unroll
    for (int qg = 0; qg < 3; ++qg) {
        const int qt = tok_base + warp_id;
        const int qh = kh * 3 + qg;
        if (sp == 0 && warp_id < w_cnt && qt < T) {
            m_blk[qg] = sinks[static_cast<int64_t>(qt) * num_q_heads + qh];
            l_blk[qg] = 1.0f;
        } else {
            m_blk[qg] = -1e30f;
            l_blk[qg] = 0.0f;
        }
    }

    float o_acc[2][2][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            o_acc[mt][nt][0] = 0.0f; o_acc[mt][nt][1] = 0.0f;
            o_acc[mt][nt][2] = 0.0f; o_acc[mt][nt][3] = 0.0f;
        }
    }

    const uint4* k_u4_base = reinterpret_cast<const uint4*>(k_cache);
    const uint4* v_u4_base = reinterpret_cast<const uint4*>(v_cache);

    auto eval_rel_near = [&](int m, int dist) -> float {
        const int rel_idx = (dist < rel_extent) ? dist : (rel_extent - 1);
        const __nv_bfloat162* rpt2 = reinterpret_cast<const __nv_bfloat162*>(
            rel_proj_t + static_cast<int64_t>(rel_idx) * 16
        );
        float acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 rv2 = __bfloat1622float2(rpt2[i]);
            acc = fmaf(s_R[m][i * 2 + 0], rv2.x, fmaf(s_R[m][i * 2 + 1], rv2.y, acc));
        }
        return acc;
    };

    int ring_page = 0;
    if constexpr (!IS_PAGED) {
        ring_page = p_lo % swa_ring_pages;
    }
    for (int p_idx = p_lo; p_idx < p_hi; ++p_idx) {
        const int k0 = p_idx << 6;
        int page_id;
        if constexpr (IS_PAGED) {
            page_id = page_table[p_idx];
        } else {
            page_id = ring_page;
            if (++ring_page == swa_ring_pages) ring_page = 0;
        }
        const int64_t pk_base = (static_cast<int64_t>(page_id) * num_kv_heads + kh) * 64;
        const int64_t pv_base = (static_cast<int64_t>(page_id) * num_kv_heads + kh) * 128;

        if (tid < 64) {
            s_ks[tid] = __ldg(&k_scales[pk_base + tid]);
        }

        const int n_base = warp_id * 8;
        const int n_my = n_base + gid;
        float sc_d[2][4];
        sc_d[0][0] = 0.0f; sc_d[0][1] = 0.0f; sc_d[0][2] = 0.0f; sc_d[0][3] = 0.0f;
        sc_d[1][0] = 0.0f; sc_d[1][1] = 0.0f; sc_d[1][2] = 0.0f; sc_d[1][3] = 0.0f;

        #pragma unroll
        for (int kc = 0; kc < 2; ++kc) {
            const uint4 kv = __ldg(&k_u4_base[(pk_base + n_my) * 8 + kc * 4 + tid4]);
            const uint32_t uk[4] = { kv.x, kv.y, kv.z, kv.w };
            uint32_t bk0[4], bk1[4];
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(bk0[s]) : "h"(static_cast<uint16_t>(uk[s] & 0xFFFFu)));
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(bk1[s]) : "h"(static_cast<uint16_t>(uk[s] >> 16)));
            }
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int m0 = mt * 16 + gid;
                const int m1 = m0 + 8;
                const uint4* q0p = reinterpret_cast<const uint4*>(s_Q[m0]) + kc * 8 + tid4 * 2;
                const uint4* q1p = reinterpret_cast<const uint4*>(s_Q[m1]) + kc * 8 + tid4 * 2;
                const uint4 q0a = q0p[0], q0b = q0p[1];
                const uint4 q1a = q1p[0], q1b = q1p[1];
                const uint32_t a0[4] = { q0a.x, q0a.z, q0b.x, q0b.z };
                const uint32_t a2[4] = { q0a.y, q0a.w, q0b.y, q0b.w };
                const uint32_t a1[4] = { q1a.x, q1a.z, q1b.x, q1b.z };
                const uint32_t a3[4] = { q1a.y, q1a.w, q1b.y, q1b.w };
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    ms_qpack_mma_m16n8k16_f16(
                        sc_d[mt][0], sc_d[mt][1], sc_d[mt][2], sc_d[mt][3],
                        a0[s], a1[s], a2[s], a3[s], bk0[s], bk1[s]
                    );
                }
            }
        }
        __syncthreads();

        const int n0 = n_base + tid4 * 2;
        const int n1 = n0 + 1;
        const float ks0 = s_ks[n0];
        const float ks1 = s_ks[n1];
        const bool all_far = IS_PAGED && ((qmin_all - (k0 + 63)) >= rel_extent);

        auto store_sc = [&](int m, int n_loc, float dot, float ks) {
            if (m >= 24) return;
            const int w8 = m & 7;
            const int kp = k0 + n_loc;
            const int qp = pos_base + w8;
            const int kst = (window_size > 0 && qp >= window_size) ? (qp - window_size + 1) : 0;
            if (w8 < w_cnt && kp >= kst && kp <= qp) {
                const float rb = all_far ? s_rdot_far[m] : eval_rel_near(m, qp - kp);
                s_score[m][n_loc] = fmaf(dot, ks, rb);
            } else {
                s_score[m][n_loc] = -1e30f;
            }
        };
        store_sc(gid,      n0, sc_d[0][0], ks0);
        store_sc(gid,      n1, sc_d[0][1], ks1);
        store_sc(gid + 8,  n0, sc_d[0][2], ks0);
        store_sc(gid + 8,  n1, sc_d[0][3], ks1);
        store_sc(gid + 16, n0, sc_d[1][0], ks0);
        store_sc(gid + 16, n1, sc_d[1][1], ks1);
        __syncthreads();

        const int s0 = lane * 2;
        const int s1 = s0 + 1;
        #pragma unroll
        for (int qg = 0; qg < 3; ++qg) {
            const int m = qg * 8 + warp_id;
            if (warp_id < w_cnt) {
                const float v0 = s_score[m][s0];
                const float v1 = s_score[m][s1];
                const float m_tile = warp_reduce_max(fmaxf(v0, v1));
                if (m_tile > -1e29f) {
                    const float m_new = (l_blk[qg] > 0.0f) ? fmaxf(m_blk[qg], m_tile) : m_tile;
                    const float alpha = (l_blk[qg] > 0.0f) ? __expf(m_blk[qg] - m_new) : 0.0f;
                    const float p0 = (v0 > -1e29f) ? __expf(v0 - m_new) : 0.0f;
                    const float p1 = (v1 > -1e29f) ? __expf(v1 - m_new) : 0.0f;
                    const float l_tile = warp_reduce_sum(p0 + p1);
                    l_blk[qg] = l_blk[qg] * alpha + l_tile;
                    m_blk[qg] = m_new;
                    s_P[m][s0] = __float2half_rn(p0 * P_H16_SCALE);
                    s_P[m][s1] = __float2half_rn(p1 * P_H16_SCALE);
                    if (lane == 0) s_alpha[m] = alpha;
                } else {
                    s_P[m][s0] = __float2half_rn(0.0f);
                    s_P[m][s1] = __float2half_rn(0.0f);
                    if (lane == 0) s_alpha[m] = 1.0f;
                }
            } else {
                s_P[m][s0] = __float2half_rn(0.0f);
                s_P[m][s1] = __float2half_rn(0.0f);
                if (lane == 0) s_alpha[m] = 1.0f;
            }
        }
        __syncthreads();

        const int d_base = warp_id * 16;
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const float a_lo = s_alpha[mt * 16 + gid];
            const float a_hi = s_alpha[mt * 16 + gid + 8];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                o_acc[mt][nt][0] *= a_lo;
                o_acc[mt][nt][1] *= a_lo;
                o_acc[mt][nt][2] *= a_hi;
                o_acc[mt][nt][3] *= a_hi;
            }
        }
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int d_my = d_base + nt * 8 + gid;
            const uint4 vv = __ldg(&v_u4_base[(pv_base + d_my) * 4 + tid4]);
            const uint32_t uv[4] = { vv.x, vv.y, vv.z, vv.w };
            uint32_t bv0[4], bv1[4];
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint32_t w_nan = (((uv[s] & 0x7F7F7F7Fu) + 0x01010101u) & 0x80808080u);
                const uint32_t u_clean = uv[s] & ~((w_nan >> 7) * 0xFFu);
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(bv0[s]) : "h"(static_cast<uint16_t>(u_clean & 0xFFFFu)));
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(bv1[s]) : "h"(static_cast<uint16_t>(u_clean >> 16)));
            }
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const uint4* p0p = reinterpret_cast<const uint4*>(s_P[mt * 16 + gid]) + tid4 * 2;
                const uint4* p1p = reinterpret_cast<const uint4*>(s_P[mt * 16 + gid + 8]) + tid4 * 2;
                const uint4 p0a = p0p[0], p0b = p0p[1];
                const uint4 p1a = p1p[0], p1b = p1p[1];
                const uint32_t a0[4] = { p0a.x, p0a.z, p0b.x, p0b.z };
                const uint32_t a2[4] = { p0a.y, p0a.w, p0b.y, p0b.w };
                const uint32_t a1[4] = { p1a.x, p1a.z, p1b.x, p1b.z };
                const uint32_t a3[4] = { p1a.y, p1a.w, p1b.y, p1b.w };
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    ms_qpack_mma_m16n8k16_f16(
                        o_acc[mt][nt][0], o_acc[mt][nt][1], o_acc[mt][nt][2], o_acc[mt][nt][3],
                        a0[s], a1[s], a2[s], a3[s], bv0[s], bv1[s]
                    );
                }
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int qg = 0; qg < 3; ++qg) {
            const int m = qg * 8 + warp_id;
            s_m_fin[m] = m_blk[qg];
            s_l_fin[m] = l_blk[qg];
        }
    }
    __syncthreads();

    if (num_splits > 1 && tid < 24) {
        const int qg = tid >> 3;
        const int w8 = tid & 7;
        const int qt = tok_base + w8;
        const int qh = kh * 3 + qg;
        if (w8 < w_cnt && qt < T) {
            const int64_t meta_idx = (static_cast<int64_t>(qt) * num_q_heads + qh) * num_splits + sp;
            part_m[meta_idx] = s_m_fin[tid];
            part_l[meta_idx] = s_l_fin[tid];
        }
    }

    const int d_base = warp_id * 16;
    auto emit_elem = [&](int m, int d, float raw_o) {
        if (m >= 24) return;
        const int qg = m >> 3;
        const int w8 = m & 7;
        const int qt = tok_base + w8;
        const int qh = kh * 3 + qg;
        if (w8 >= w_cnt || qt >= T) return;
        const float o_val = raw_o * O_FIN_SCALE;
        if (num_splits == 1 && direct_out != nullptr) {
            float y = o_val / s_l_fin[m];
            const int64_t out_idx = (static_cast<int64_t>(qt) * num_q_heads + qh) * 128 + d;
            if (gate_attn != nullptr) {
                const float gv = __bfloat162float(gate_attn[out_idx]);
                y *= 1.0f / (1.0f + __expf(-gv));
            }
            if (out_h16_scale > 0.0f) {
                const float y_bf = __bfloat162float(__float2bfloat16_rn(y));
                reinterpret_cast<__half*>(direct_out)[out_idx] = __float2half_rn(y_bf * out_h16_scale);
            } else {
                direct_out[out_idx] = __float2bfloat16_rn(y);
            }
        } else {
            const int64_t meta_idx = (static_cast<int64_t>(qt) * num_q_heads + qh) * num_splits + sp;
            part_o[meta_idx * 128 + d] = o_val;
        }
    };
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int d0 = d_base + nt * 8 + tid4 * 2;
        const int d1 = d0 + 1;
        emit_elem(gid,      d0, o_acc[0][nt][0]);
        emit_elem(gid,      d1, o_acc[0][nt][1]);
        emit_elem(gid + 8,  d0, o_acc[0][nt][2]);
        emit_elem(gid + 8,  d1, o_acc[0][nt][3]);
        emit_elem(gid + 16, d0, o_acc[1][nt][0]);
        emit_elem(gid + 16, d1, o_acc[1][nt][1]);
    }
    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(256) void ms_flash_decode_qpack_global_fp8_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ r,
    const __nv_bfloat16* __restrict__ rel_proj_t,
    const float* __restrict__ sinks,
    const uint8_t* __restrict__ g_k_pages,
    const float* __restrict__ g_k_scales,
    const uint8_t* __restrict__ g_v_pages,
    const MsStreamDesc* __restrict__ streams,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    const __nv_bfloat16* __restrict__ gate_attn,
    __nv_bfloat16* __restrict__ direct_out,
    int T, int sub_tiles, int num_splits, int rel_extent, float out_h16_scale
) {
    ms_flash_decode_qpack_gqa3_impl<true>(
        q, r, rel_proj_t, sinks, g_k_pages, g_k_scales, g_v_pages,
        streams, part_m, part_l, part_o, gate_attn, direct_out,
        T, sub_tiles, num_splits, 0, 0, 0, rel_extent, out_h16_scale
    );
}

extern "C" __global__ __launch_bounds__(256) void ms_flash_decode_qpack_swa_fp8_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ r,
    const __nv_bfloat16* __restrict__ rel_proj_t,
    const float* __restrict__ sinks,
    const MsStreamDesc* __restrict__ streams,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    const __nv_bfloat16* __restrict__ gate_attn,
    __nv_bfloat16* __restrict__ direct_out,
    int T, int sub_tiles, int num_splits, int swa_idx, int window_size, int swa_ring_pages, int rel_extent, float out_h16_scale
) {
    ms_flash_decode_qpack_gqa3_impl<false>(
        q, r, rel_proj_t, sinks, nullptr, nullptr, nullptr,
        streams, part_m, part_l, part_o, gate_attn, direct_out,
        T, sub_tiles, num_splits, swa_idx, window_size, swa_ring_pages, rel_extent, out_h16_scale
    );
}

// ============================================================================
// 6. Single-Launch Multi-Stream Copy Final Normed BF16 Hidden -> Each Stream's DFlash2 Tap Slot 3!
//    Grid: (ceil(H/256), T, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void ms_copy_final_dflash_tap_kernel(
    const __nv_bfloat16* __restrict__ xq_bf16, // [T, H]
    const MsStreamDesc* __restrict__ streams,
    const MsTokenMeta* __restrict__ tok_meta,
    int T,
    int hidden_size
) {
    pdl_wait();
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (c >= hidden_size || t >= T) return;

    const MsTokenMeta tm = tok_meta[t];
    if (tm.stream_idx < 0) return;
    const MsStreamDesc sd = streams[tm.stream_idx];
    if (sd.tap_base != nullptr) {
        sd.tap_base[(static_cast<int64_t>(tm.local_idx) * 4 + 3) * hidden_size + c] =
            xq_bf16[static_cast<int64_t>(t) * hidden_size + c];
    }
    pdl_launch_dependents();
}
