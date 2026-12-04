#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
    }
    return val;
}

__device__ __forceinline__ float e4m3_u8_to_f32(uint8_t b) {
    __nv_fp8_e4m3 v = *reinterpret_cast<const __nv_fp8_e4m3*>(&b);
    return static_cast<float>(v);
}

static constexpr float V_COL_SCALE = 1.0f / 32.0f;
static constexpr float V_COL_INV_SCALE = 32.0f;

} // namespace

// ============================================================================
// 1. Append K/V into Unified 64-token FP8 E4M3 Paged Global Cache (colv V!)
//    k_pages:   [num_pages, num_kv_heads, 64, 128] (uint8 E4M3)
//    k_scales:  [num_pages, num_kv_heads, 64] (float)
//    v_pages:   [num_pages, num_kv_heads, 128, 64] (uint8 E4M3, const scale 1/32)
// ============================================================================
extern "C" __global__ void kv_append_global_fp8_paged_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    uint8_t* __restrict__ k_pages,
    float* __restrict__ k_scales,
    uint8_t* __restrict__ v_pages,
    float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table,
    int start_pos,
    int num_tokens,
    int num_kv_heads
) {
    (void)v_scales;
    const int kh = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x); // 0..127
    if (kh >= num_kv_heads || t >= num_tokens || d >= 128) return;

    const int pos = start_pos + t;
    const int page_id = page_table[pos >> 6];
    const int slot = pos & 63;

    const int64_t src_idx = (static_cast<int64_t>(t) * num_kv_heads + kh) * 128 + d;
    const float kv = __bfloat162float(k_in[src_idx]);
    const float vv = __bfloat162float(v_in[src_idx]);

    __shared__ float s_kmax[4];
    const int lane = d & 31;
    const int warp = d >> 5;
    float km = warp_reduce_max(fabsf(kv));
    if (lane == 0) s_kmax[warp] = km;
    __syncthreads();

    if (d == 0) {
        float kg = fmaxf(fmaxf(s_kmax[0], s_kmax[1]), fmaxf(s_kmax[2], s_kmax[3]));
        s_kmax[0] = (kg > 0.0f) ? (kg * (1.0f / 448.0f)) : 1.0f;
        const int64_t sc_idx = (static_cast<int64_t>(page_id) * num_kv_heads + kh) * 64 + slot;
        k_scales[sc_idx] = (kg > 0.0f) ? s_kmax[0] : 0.0f;
    }
    __syncthreads();

    const __nv_fp8_e4m3 kq = __nv_fp8_e4m3(kv / s_kmax[0]);
    const __nv_fp8_e4m3 vq = __nv_fp8_e4m3(vv * V_COL_INV_SCALE);

    const int64_t k_dst = ((static_cast<int64_t>(page_id) * num_kv_heads + kh) * 64 + slot) * 128 + d;
    const int64_t v_dst = ((static_cast<int64_t>(page_id) * num_kv_heads + kh) * 128 + d) * 64 + slot;
    k_pages[k_dst] = *reinterpret_cast<const uint8_t*>(&kq);
    v_pages[v_dst] = *reinterpret_cast<const uint8_t*>(&vq);

    // Zero unused tail slots [slot+1..64) on the final partial page so recycled pages never carry 0*NaN!
    if (t == num_tokens - 1 && slot < 63) {
        for (int s = slot + 1; s < 64; ++s) {
            const int64_t kt = ((static_cast<int64_t>(page_id) * num_kv_heads + kh) * 64 + s) * 128 + d;
            const int64_t vt = ((static_cast<int64_t>(page_id) * num_kv_heads + kh) * 128 + d) * 64 + s;
            k_pages[kt] = 0u;
            v_pages[vt] = 0u;
            if (d == 0) {
                k_scales[(static_cast<int64_t>(page_id) * num_kv_heads + kh) * 64 + s] = 0.0f;
            }
        }
    }
}

// ============================================================================
// 2. Append K/V into Unified 64-token Paged SWA Ring (colv V!)
//    k_ring:   [ring_pages, num_kv_heads, 64, 128] (uint8 E4M3)
//    k_scales: [ring_pages, num_kv_heads, 64] (float)
//    v_ring:   [ring_pages, num_kv_heads, 128, 64] (uint8 E4M3, const scale 1/32)
// ============================================================================
extern "C" __global__ void kv_append_swa_ring_fp8_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    uint8_t* __restrict__ k_ring,
    float* __restrict__ k_scales,
    uint8_t* __restrict__ v_ring,
    float* __restrict__ v_scales,
    int start_pos,
    int num_tokens,
    int num_kv_heads,
    int ring_cap
) {
    (void)v_scales;
    const int kh = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (kh >= num_kv_heads || t >= num_tokens || d >= 128) return;

    const int rpos = (start_pos + t) & (ring_cap - 1);
    const int page_id = rpos >> 6;
    const int slot = rpos & 63;

    const int64_t src_idx = (static_cast<int64_t>(t) * num_kv_heads + kh) * 128 + d;
    const float kv = __bfloat162float(k_in[src_idx]);
    const float vv = __bfloat162float(v_in[src_idx]);

    __shared__ float s_kmax[4];
    const int lane = d & 31;
    const int warp = d >> 5;
    float km = warp_reduce_max(fabsf(kv));
    if (lane == 0) s_kmax[warp] = km;
    __syncthreads();

    if (d == 0) {
        float kg = fmaxf(fmaxf(s_kmax[0], s_kmax[1]), fmaxf(s_kmax[2], s_kmax[3]));
        s_kmax[0] = (kg > 0.0f) ? (kg * (1.0f / 448.0f)) : 1.0f;
        const int64_t sc_idx = (static_cast<int64_t>(page_id) * num_kv_heads + kh) * 64 + slot;
        k_scales[sc_idx] = (kg > 0.0f) ? s_kmax[0] : 0.0f;
    }
    __syncthreads();

    const __nv_fp8_e4m3 kq = __nv_fp8_e4m3(kv / s_kmax[0]);
    const __nv_fp8_e4m3 vq = __nv_fp8_e4m3(vv * V_COL_INV_SCALE);

    const int64_t k_dst = ((static_cast<int64_t>(page_id) * num_kv_heads + kh) * 64 + slot) * 128 + d;
    const int64_t v_dst = ((static_cast<int64_t>(page_id) * num_kv_heads + kh) * 128 + d) * 64 + slot;
    k_ring[k_dst] = *reinterpret_cast<const uint8_t*>(&kq);
    v_ring[v_dst] = *reinterpret_cast<const uint8_t*>(&vq);

    if (t == num_tokens - 1 && slot < 63) {
        for (int s = slot + 1; s < 64; ++s) {
            const int64_t kt = ((static_cast<int64_t>(page_id) * num_kv_heads + kh) * 64 + s) * 128 + d;
            const int64_t vt = ((static_cast<int64_t>(page_id) * num_kv_heads + kh) * 128 + d) * 64 + s;
            k_ring[kt] = 0u;
            v_ring[vt] = 0u;
            if (d == 0) {
                k_scales[(static_cast<int64_t>(page_id) * num_kv_heads + kh) * 64 + s] = 0.0f;
            }
        }
    }
}

// ============================================================================
// 3. Hybrid Online-Softmax FlashAttention Kernel (Global 64-Token Paged FP8 & SWA Ring FP8)
//    Features:
//      - GQA 3:1 (24 Q heads / 8 KV heads, head_dim = 128)
//      - Learned per-token per-head attention sinks (exact online softmax init m=sink, l=1, o=0)
//      - On-the-fly d_rel=16 relative position bias from transposed proj_T [1024, 16] (zero scratch VRAM!)
//      - Causal masking + optional sliding window (window_size = 1024 for local, 0 for global)
//      - 4 warps (128 threads) per (q_head, q_token) with cross-warp online softmax merge!
//
//    Grid:  (num_q_heads=24, num_q_tokens=T, 1)
//    Block: (128, 1, 1)
// ============================================================================
template <bool IS_PAGED>
__device__ __forceinline__ void hybrid_attn_fp8_impl(
    const __nv_bfloat16* __restrict__ q,          // [T, num_q_heads, 128]
    const __nv_bfloat16* __restrict__ r,          // [T, num_q_heads, 16]
    const __nv_bfloat16* __restrict__ rel_proj_t, // [1024, 16] (transposed rel_logits_proj.proj)
    const float* __restrict__ sinks,              // [T, num_q_heads]
    const uint8_t* __restrict__ k_cache,          // paged: [P, 8, 64, 128] | ring: [8, ring_cap, 128]
    const float* __restrict__ k_scales,           // paged: [P, 8, 64]      | ring: [8, ring_cap]
    const uint8_t* __restrict__ v_cache,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table,       // used when IS_PAGED == true
    const int32_t* __restrict__ q_pos_ids,        // [T] logical position of each query token
    __nv_bfloat16* __restrict__ out,              // [T, num_q_heads, 128]
    int num_q_tokens,
    int num_q_heads,
    int num_kv_heads,
    int window_size,                              // 0 = global causal, >0 = SWA window (1024)
    int ring_cap,                                 // used when IS_PAGED == false
    int rel_extent                                // 1024
) {
    const int qh = static_cast<int>(blockIdx.x);
    const int qt = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;  // 0..3
    const int lane = tid & 31;     // 0..31
    if (qh >= num_q_heads || qt >= num_q_tokens) return;

    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int kh = qh / gqa_ratio;
    const int q_pos = q_pos_ids[qt];

    const int k_start = (window_size > 0 && q_pos >= window_size) ? (q_pos - window_size + 1) : 0;
    const int k_end = q_pos + 1; // inclusive causal up to q_pos

    // Load Q[qt, qh, 0..127] into 4 registers per lane (d = lane, lane+32, lane+64, lane+96)
    const __nv_bfloat16* q_ptr = q + (static_cast<int64_t>(qt) * num_q_heads + qh) * 128;
    const float q_scale = 0.08838834764831845f; // 1 / sqrt(128)
    const float q0 = __bfloat162float(q_ptr[lane]) * q_scale;
    const float q1 = __bfloat162float(q_ptr[lane + 32]) * q_scale;
    const float q2 = __bfloat162float(q_ptr[lane + 64]) * q_scale;
    const float q3 = __bfloat162float(q_ptr[lane + 96]) * q_scale;

    // Load R[qt, qh, 0..15] into lanes 0..15
    const __nv_bfloat16* r_ptr = r + (static_cast<int64_t>(qt) * num_q_heads + qh) * 16;
    const float r_val = (lane < 16) ? __bfloat162float(r_ptr[lane]) : 0.0f;

    // Online softmax state per warp
    float m_w = -1e30f;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    // Warp 0 seeds the learned attention sink (1 extra logit with zero value)
    if (warp_id == 0) {
        m_w = sinks[static_cast<int64_t>(qt) * num_q_heads + qh];
        l_w = 1.0f;
    }

    (void)v_scales;
    for (int kp = k_start + warp_id; kp < k_end; kp += 4) {
        int pid, slot;
        if constexpr (IS_PAGED) {
            pid = page_table[kp >> 6];
            slot = kp & 63;
        } else {
            const int rpos = kp & (ring_cap - 1);
            pid = rpos >> 6;
            slot = rpos & 63;
        }
        const int64_t page_kh = static_cast<int64_t>(pid) * num_kv_heads + kh;
        const int64_t sc_idx = page_kh * 64 + slot;
        const int64_t k_base = sc_idx * 128;
        const int64_t v_base = page_kh * 128 * 64 + slot;

        const float ks = k_scales[sc_idx];
        const uint8_t* k_vec = k_cache + k_base;

        float dot = 0.0f;
        dot = fmaf(q0, e4m3_u8_to_f32(k_vec[lane]), dot);
        dot = fmaf(q1, e4m3_u8_to_f32(k_vec[lane + 32]), dot);
        dot = fmaf(q2, e4m3_u8_to_f32(k_vec[lane + 64]), dot);
        dot = fmaf(q3, e4m3_u8_to_f32(k_vec[lane + 96]), dot);
        float score = warp_reduce_sum(dot) * ks;

        // Add d_rel=16 relative bias (clamped to rel_extent - 1 for distant keys — oracle-verified!)
        const int dist = q_pos - kp;
        if (dist >= 0) {
            const int r_idx = (dist < rel_extent) ? dist : (rel_extent - 1);
            float rb = 0.0f;
            if (lane < 16) {
                rb = r_val * __bfloat162float(rel_proj_t[static_cast<int64_t>(r_idx) * 16 + lane]);
            }
            score += warp_reduce_sum(rb);
        }

        // Online softmax update
        const float m_new = fmaxf(m_w, score);
        const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        const float beta = expf(score - m_new);
        l_w = l_w * alpha + beta;
        m_w = m_new;

        const float bv = beta * V_COL_SCALE;
        o0 = fmaf(bv, e4m3_u8_to_f32(v_cache[v_base + static_cast<int64_t>(lane) * 64]), o0 * alpha);
        o1 = fmaf(bv, e4m3_u8_to_f32(v_cache[v_base + static_cast<int64_t>(lane + 32) * 64]), o1 * alpha);
        o2 = fmaf(bv, e4m3_u8_to_f32(v_cache[v_base + static_cast<int64_t>(lane + 64) * 64]), o2 * alpha);
        o3 = fmaf(bv, e4m3_u8_to_f32(v_cache[v_base + static_cast<int64_t>(lane + 96) * 64]), o3 * alpha);
    }

    // Cross-warp online softmax merge in shared memory
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][128];

    if (lane == 0) {
        s_m[warp_id] = m_w;
        s_l[warp_id] = l_w;
    }
    s_o[warp_id][lane] = o0;
    s_o[warp_id][lane + 32] = o1;
    s_o[warp_id][lane + 64] = o2;
    s_o[warp_id][lane + 96] = o3;
    __syncthreads();

    // Thread `tid` (0..127) merges dimension `tid` across the 4 warps and writes output!
    float m_tot = s_m[0];
    #pragma unroll
    for (int w = 1; w < 4; ++w) {
        if (s_l[w] > 0.0f) m_tot = fmaxf(m_tot, s_m[w]);
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (s_l[w] > 0.0f) {
            const float scale_w = expf(s_m[w] - m_tot);
            l_tot += s_l[w] * scale_w;
            o_tot = fmaf(s_o[w][tid], scale_w, o_tot);
        }
    }
    const int64_t out_idx = (static_cast<int64_t>(qt) * num_q_heads + qh) * 128 + tid;
    out[out_idx] = __float2bfloat16_rn(o_tot / l_tot);
}

extern "C" __global__ void hybrid_attn_global_fp8_paged_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ r,
    const __nv_bfloat16* __restrict__ rel_proj_t,
    const float* __restrict__ sinks,
    const uint8_t* __restrict__ k_pages,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_pages,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ q_pos_ids,
    __nv_bfloat16* __restrict__ out,
    int num_q_tokens,
    int num_q_heads,
    int num_kv_heads,
    int rel_extent
) {
    hybrid_attn_fp8_impl<true>(
        q, r, rel_proj_t, sinks,
        k_pages, k_scales, v_pages, v_scales,
        page_table, q_pos_ids, out,
        num_q_tokens, num_q_heads, num_kv_heads,
        0, 0, rel_extent
    );
}

extern "C" __global__ void hybrid_attn_swa_fp8_ring_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ r,
    const __nv_bfloat16* __restrict__ rel_proj_t,
    const float* __restrict__ sinks,
    const uint8_t* __restrict__ k_ring,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_ring,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ q_pos_ids,
    __nv_bfloat16* __restrict__ out,
    int num_q_tokens,
    int num_q_heads,
    int num_kv_heads,
    int window_size,
    int ring_cap,
    int rel_extent
) {
    hybrid_attn_fp8_impl<false>(
        q, r, rel_proj_t, sinks,
        k_ring, k_scales, v_ring, v_scales,
        nullptr, q_pos_ids, out,
        num_q_tokens, num_q_heads, num_kv_heads,
        window_size, ring_cap, rel_extent
    );
}
