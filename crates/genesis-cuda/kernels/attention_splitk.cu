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

__device__ __forceinline__ float reduce16_bcast(float val) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, off);
    }
    return __shfl_sync(0xffffffffu, val, 0);
}

// Native SM120a 1-cycle E4M3x2 -> FP16x2 -> float2 unpack (4 bytes = 4 floats in 2 instructions!)
__device__ __forceinline__ void unpack4_e4m3_f32(uint32_t packed4, float& v0, float& v1, float& v2, float& v3) {
    uint32_t h0, h1;
    asm("{ cvt.rn.f16x2.e4m3x2 %0, %2;\n"
        "  cvt.rn.f16x2.e4m3x2 %1, %3; }\n"
        : "=r"(h0), "=r"(h1)
        : "h"(static_cast<uint16_t>(packed4 & 0xFFFFu)),
          "h"(static_cast<uint16_t>(packed4 >> 16)));
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    v0 = f0.x; v1 = f0.y; v2 = f1.x; v3 = f1.y;
}

static constexpr float V_COL_SCALE = 1.0f / 32.0f;
static constexpr float V_COL_INV_SCALE = 32.0f;

__device__ __forceinline__ void load_v4_colv_f32(
    const uint8_t* __restrict__ v_cache,
    int page_id,
    int kh,
    int d0,
    int slot,
    float& vv0, float& vv1, float& vv2, float& vv3
) {
    const int64_t base = ((static_cast<int64_t>(page_id) * 8 + kh) * 128 + d0) * 64 + slot;
    const uint32_t b0 = v_cache[base];
    const uint32_t b1 = v_cache[base + 64];
    const uint32_t b2 = v_cache[base + 128];
    const uint32_t b3 = v_cache[base + 192];
    const uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    unpack4_e4m3_f32(packed, vv0, vv1, vv2, vv3);
}

} // namespace

// ============================================================================
// Graph-Capturable Device-Driven KV Append (Unified 64-tok Paged + colv V!)
// ============================================================================
extern "C" __global__ void kv_append_global_fp8_ctrl_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    uint8_t* __restrict__ k_pages,
    float* __restrict__ k_scales,
    uint8_t* __restrict__ v_pages,
    float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table,
    const StepControlBlock* __restrict__ ctrl,
    int num_tokens,
    int num_kv_heads
) {
    (void)v_scales;
    pdl_wait();
    const int kh = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (kh >= num_kv_heads || t >= num_tokens || d >= 128) return;

    const int abs_pos = ctrl->seq_len + t;
    const int page_id = page_table[abs_pos >> 6];
    const int slot = abs_pos & 63;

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
    pdl_launch_dependents();
}

extern "C" __global__ void kv_append_swa_fp8_ctrl_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    uint8_t* __restrict__ k_ring,
    float* __restrict__ k_scales,
    uint8_t* __restrict__ v_ring,
    float* __restrict__ v_scales,
    const StepControlBlock* __restrict__ ctrl,
    int num_tokens,
    int num_kv_heads,
    int ring_cap
) {
    (void)v_scales;
    pdl_wait();
    const int kh = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (kh >= num_kv_heads || t >= num_tokens || d >= 128) return;

    const int rpos = (ctrl->seq_len + t) & (ring_cap - 1);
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
    pdl_launch_dependents();
}

// ============================================================================
// High-Throughput 64-Slot Page-Tiled Coalesced colv GQA-3 Split-K FlashDecoding!
// Key SM120a optimizations:
//  1. 1 CTA per KV head (8) x 3 Q-head groups x 8 warps (768 threads, named bar.sync 256)
//     shares 100% coalesced 128B K loads & 64B uint32_t colv V loads across all 3 Q-heads!
//  2. Far-page fast path (`q_pos - (k0 + 63) >= rel_extent`): skips ALL rel_proj_t loads
//     for 97%+ of 32K-192K global pages!
//  3. Eliminates ALL uncoalesced 1-byte stride-64 V accesses (up to 32x less V BW!).
//
// Stage 1: Grid (num_kv_heads=8, num_splits, W), Block (768, 1, 1)
// Stage 2: Grid (num_q_heads=24, W, 1),          Block (128, 1, 1) -> only if num_splits > 1!
// ============================================================================
template <bool IS_PAGED>
__device__ __forceinline__ void flash_decode_splitk_gqa3_stage1_impl(
    const __nv_bfloat16* __restrict__ q,          // [W, 24, 128]
    const __nv_bfloat16* __restrict__ r,          // [W, 24, 16]
    const __nv_bfloat16* __restrict__ rel_proj_t, // [1024, 16]
    const float* __restrict__ sinks,              // [W, 24]
    const uint8_t* __restrict__ k_cache,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_cache,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ q_pos_ids,        // [W]
    float* __restrict__ part_m,                   // [W, 24, num_splits]
    float* __restrict__ part_l,                   // [W, 24, num_splits]
    float* __restrict__ part_o,                   // [W, 24, num_splits, 128]
    const __nv_bfloat16* __restrict__ gate_attn,  // optional: used when num_splits == 1
    __nv_bfloat16* __restrict__ direct_out,       // optional: used when num_splits == 1
    int W,
    int num_q_heads,
    int num_kv_heads,
    int num_splits,
    int window_size,
    int ring_cap,
    int rel_extent
) {
    pdl_wait();
    (void)v_scales;
    const int kh = static_cast<int>(blockIdx.x);   // 0..7
    const int sp = static_cast<int>(blockIdx.y);   // 0..num_splits-1
    const int qt = static_cast<int>(blockIdx.z);   // 0..W-1
    const int tid = static_cast<int>(threadIdx.x); // 0..767
    const int warp_id = tid >> 5;                  // 0..23
    const int qg = warp_id >> 3;                   // 0..2
    const int w8 = warp_id & 7;                    // 0..7
    const int lane = tid & 31;                     // 0..31
    const int qh = kh * 3 + qg;
    if (kh >= num_kv_heads || sp >= num_splits || qt >= W || qh >= num_q_heads) return;

    const int q_pos = q_pos_ids[qt];
    const int k_start_all = (window_size > 0 && q_pos >= window_size) ? (q_pos - window_size + 1) : 0;
    const int k_end_all = q_pos + 1;
    const int p_first_all = k_start_all >> 6;
    const int p_last_all = (k_end_all - 1) >> 6;
    const int total_pages = p_last_all - p_first_all + 1;

    const int p_chunk = (total_pages + num_splits - 1) / num_splits;
    const int p_lo = p_first_all + sp * p_chunk;
    const int p_hi = min(p_last_all + 1, p_lo + p_chunk);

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
    const float q_scale = 0.08838834764831845f; // 1 / sqrt(128)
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

    const uint32_t* k_u32_base = reinterpret_cast<const uint32_t*>(k_cache);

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

    const int hw = lane >> 4;   // 0..1
    const int l16 = lane & 15;  // 0..15

    for (int p_idx = p_lo; p_idx < p_hi; ++p_idx) {
        const int k0 = p_idx << 6;
        const int slot_lo = (k_start_all > k0) ? (k_start_all - k0) : 0;
        const int slot_hi = (k_end_all < k0 + 64) ? (k_end_all - k0) : 64;
        int page_id;
        if constexpr (IS_PAGED) {
            page_id = page_table[p_idx];
        } else {
            page_id = (k0 & (ring_cap - 1)) >> 6;
        }
        const int64_t pk_base = (static_cast<int64_t>(page_id) * num_kv_heads + kh) * 64;

        // Phase A: 3 Q-head groups x 8 warps compute 64 QK+Rel scores (100% coalesced 128B K loads!)
        const bool full_page = (slot_lo == 0 && slot_hi == 64);
        const bool is_far_page = IS_PAGED && full_page && ((q_pos - (k0 + 63)) >= rel_extent);
        if (is_far_page) {
            #pragma unroll
            for (int iter = 0; iter < 8; ++iter) {
                const int s = iter * 8 + w8;
                const int64_t sc_off = pk_base + s;
                const float ks = k_scales[sc_off];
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
            }
        } else {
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
        }
        asm volatile("bar.sync %0, 256;\n" :: "r"(qg + 1) : "memory");

        // Phase B: Warp 0 of each Q-head group updates online softmax over 64 slots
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

        // Phase C: 100% coalesced 64B uint32_t (4x FP8) colv V loads shared in L1 across all 3 Q-heads!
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
        const float o_tot = s_out128[qg][d];
        if (num_splits == 1 && direct_out != nullptr) {
            float y = o_tot / s_l_out[qg];
            const int64_t out_idx = (static_cast<int64_t>(qt) * num_q_heads + qh) * 128 + d;
            if (gate_attn != nullptr) {
                const float gv = __bfloat162float(gate_attn[out_idx]);
                y *= 1.0f / (1.0f + __expf(-gv));
            }
            direct_out[out_idx] = __float2bfloat16_rn(y);
        } else {
            const int64_t meta_idx = (static_cast<int64_t>(qt) * num_q_heads + qh) * num_splits + sp;
            if (w8 == 0 && lane == 0) {
                part_m[meta_idx] = s_m_out[qg];
                part_l[meta_idx] = s_l_out[qg];
            }
            part_o[meta_idx * 128 + d] = o_tot;
        }
    }
    pdl_launch_dependents();
}

extern "C" __global__ void flash_decode_splitk_global_fp8_kernel(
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
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    const __nv_bfloat16* __restrict__ gate_attn,
    __nv_bfloat16* __restrict__ direct_out,
    int W, int num_q_heads, int num_kv_heads, int num_splits, int rel_extent
) {
    flash_decode_splitk_gqa3_stage1_impl<true>(
        q, r, rel_proj_t, sinks,
        k_pages, k_scales, v_pages, v_scales,
        page_table, q_pos_ids, part_m, part_l, part_o, gate_attn, direct_out,
        W, num_q_heads, num_kv_heads, num_splits, 0, 0, rel_extent
    );
}

extern "C" __global__ void flash_decode_splitk_swa_fp8_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ r,
    const __nv_bfloat16* __restrict__ rel_proj_t,
    const float* __restrict__ sinks,
    const uint8_t* __restrict__ k_ring,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_ring,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ q_pos_ids,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    const __nv_bfloat16* __restrict__ gate_attn,
    __nv_bfloat16* __restrict__ direct_out,
    int W, int num_q_heads, int num_kv_heads, int num_splits,
    int window_size, int ring_cap, int rel_extent
) {
    flash_decode_splitk_gqa3_stage1_impl<false>(
        q, r, rel_proj_t, sinks,
        k_ring, k_scales, v_ring, v_scales,
        nullptr, q_pos_ids, part_m, part_l, part_o, gate_attn, direct_out,
        W, num_q_heads, num_kv_heads, num_splits, window_size, ring_cap, rel_extent
    );
}

// Stage 2: Merge num_splits partials -> BF16 (or pre-scaled FP16 if out_h16_scale != 0) attn_out [W, 24, 128] with fused gate_attn!
// Only launched when num_splits > 1.
// Grid:  (num_q_heads=24, W, 1)
// Block: (128, 1, 1)
extern "C" __global__ void flash_decode_splitk_reduce_kernel(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    const __nv_bfloat16* __restrict__ gate_attn,
    __nv_bfloat16* __restrict__ out,
    int W,
    int num_q_heads,
    int num_splits,
    float out_h16_scale
) {
    pdl_wait();
    const int qh = static_cast<int>(blockIdx.x);
    const int qt = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (qh >= num_q_heads || qt >= W || d >= 128) return;

    const int64_t base = (static_cast<int64_t>(qt) * num_q_heads + qh) * num_splits;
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
    float y = o_tot / l_tot;
    const int64_t out_idx = (static_cast<int64_t>(qt) * num_q_heads + qh) * 128 + d;
    if (gate_attn != nullptr) {
        const float g = __bfloat162float(gate_attn[out_idx]);
        y *= 1.0f / (1.0f + __expf(-g));
    }
    if (out_h16_scale > 0.0f) {
        const float y_bf = __bfloat162float(__float2bfloat16_rn(y));
        reinterpret_cast<__half*>(out)[out_idx] = __float2half_rn(y_bf * out_h16_scale);
    } else {
        out[out_idx] = __float2bfloat16_rn(y);
    }
    pdl_launch_dependents();
}

// ============================================================================
// Ultra-Fast Single-Pass 1-Q-Head-Per-CTA Short-Context Attention (num_splits == 1!)
// Grid:  (num_q_heads=24, W, 1), Block: (512, 1, 1) -> 24 CTAs x 16 warps = 384 warps!
// At ctx=128: each warp processes ONLY 8 L2-cached tokens! ZERO Stage-2 launch!
// ============================================================================
template <bool IS_PAGED, int NWARPS>
__device__ __forceinline__ void flash_decode_short_q1_impl(
    const __nv_bfloat16* __restrict__ q,          // [W, 24, 128]
    const __nv_bfloat16* __restrict__ r,          // [W, 24, 16]
    const __nv_bfloat16* __restrict__ rel_proj_t, // [1024, 16]
    const float* __restrict__ sinks,              // [W, 24]
    const uint8_t* __restrict__ k_cache,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_cache,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ q_pos_ids,        // [W]
    const __nv_bfloat16* __restrict__ gate_attn,  // [W, 24, 128]
    __nv_bfloat16* __restrict__ out,              // [W, 24, 128]
    int W, int num_q_heads, int num_kv_heads, int window_size, int ring_cap, int rel_extent,
    float out_h16_scale
) {
    pdl_wait();
    const int qh = static_cast<int>(blockIdx.x);
    const int qt = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (qh >= num_q_heads || qt >= W) return;

    const int kh = qh / 3;
    const int q_pos = q_pos_ids[qt];
    const int k_start = (window_size > 0 && q_pos >= window_size) ? (q_pos - window_size + 1) : 0;
    const int k_end = q_pos + 1;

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

    float m_w = (warp_id == 0) ? sinks[static_cast<int64_t>(qt) * num_q_heads + qh] : -1e30f;
    float l_w = (warp_id == 0) ? 1.0f : 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    (void)v_scales;
    const uint32_t* k_u32_base = reinterpret_cast<const uint32_t*>(k_cache);

    if constexpr (NWARPS == 8) {
        // 64-token Page-Tiled Coalesced colv FlashDecode!
        // Phase A: 8 warps compute 64 QK+Rel scores (100% coalesced 128B K loads).
        // Phase B: Warp 0 updates online softmax across the 64-slot page -> s_p[64].
        // Phase C: 8 warps x 16 d-rows load 64 contiguous V slots via 100% coalesced 64B uint16_t e4m3x2 loads!
        __shared__ float s_score[64];
        __shared__ float s_p[64];
        __shared__ float s_alpha;
        __shared__ float s_inv_l;

        float m_blk = sinks[static_cast<int64_t>(qt) * num_q_heads + qh];
        float l_blk = 1.0f;
        float o_row[16];
        #pragma unroll
        for (int r = 0; r < 16; ++r) o_row[r] = 0.0f;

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
                page_id = (k0 & (ring_cap - 1)) >> 6;
            }
            const int64_t pk_base = (static_cast<int64_t>(page_id) * num_kv_heads + kh) * 64;

            // Phase A: 8 warps x 8 slots = 64 scores
            #pragma unroll
            for (int iter = 0; iter < 8; ++iter) {
                const int s = iter * 8 + warp_id;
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
                    if (lane == 0) s_score[s] = score;
                } else {
                    if (lane == 0) s_score[s] = -1e30f;
                }
            }
            __syncthreads();

            // Phase B: Warp 0 online softmax over 64 slots
            if (warp_id == 0) {
                const int s0 = lane * 2;
                const int s1 = s0 + 1;
                const float sc0 = s_score[s0];
                const float sc1 = s_score[s1];
                const float m_tile = warp_reduce_max(fmaxf(sc0, sc1));
                const float m_new = fmaxf(m_blk, m_tile);
                const float alpha = __expf(m_blk - m_new);
                const float p0 = (sc0 > -1e29f) ? __expf(sc0 - m_new) : 0.0f;
                const float p1 = (sc1 > -1e29f) ? __expf(sc1 - m_new) : 0.0f;
                const float l_tile = warp_reduce_sum(p0 + p1);
                l_blk = l_blk * alpha + l_tile;
                m_blk = m_new;
                s_p[s0] = p0 * V_COL_SCALE;
                s_p[s1] = p1 * V_COL_SCALE;
                if (lane == 0) s_alpha = alpha;
            }
            __syncthreads();

            // Phase C: 100% coalesced 64B uint16_t e4m3x2 V loads across all 128 d-rows!
            const float p0 = s_p[lane * 2];
            const float p1 = s_p[lane * 2 + 1];
            const float alpha = s_alpha;
            const uint16_t* v_u16 = reinterpret_cast<const uint16_t*>(
                v_cache + ((static_cast<int64_t>(page_id) * num_kv_heads + kh) * 128 + warp_id * 16) * 64
            );
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                const uint16_t v2 = v_u16[r * 32 + lane];
                uint32_t h2;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(v2));
                const float2 vf = __half22float2(*reinterpret_cast<const __half2*>(&h2));
                o_row[r] = fmaf(p0, vf.x, fmaf(p1, vf.y, o_row[r] * alpha));
            }
            if (p_idx < p_last) __syncthreads();
        }

        if (warp_id == 0 && lane == 0) s_inv_l = 1.0f / l_blk;
        __syncthreads();
        const float inv_l = s_inv_l;

        // Reduce 16 rows owned by this warp and write coalesced? Wait: 16 threads write 16 contiguous d!
        __shared__ float s_out128[128];
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const float s = warp_reduce_sum(o_row[r]);
            if (lane == 0) s_out128[warp_id * 16 + r] = s;
        }
        __syncthreads();
        if (tid < 128) {
            float y = s_out128[tid] * inv_l;
            const int64_t out_idx = (static_cast<int64_t>(qt) * num_q_heads + qh) * 128 + tid;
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
        return;
    }

    for (int k_pos = k_start + warp_id; k_pos < k_end; k_pos += NWARPS) {
        int page_id, slot;
        if constexpr (IS_PAGED) {
            page_id = page_table[k_pos >> 6];
            slot = k_pos & 63;
        } else {
            const int rpos = k_pos & (ring_cap - 1);
            page_id = rpos >> 6;
            slot = rpos & 63;
        }
        const int64_t sc_off = (static_cast<int64_t>(page_id) * num_kv_heads + kh) * 64 + slot;
        const int64_t vec_u32_off = sc_off * 32;
        const float ks = k_scales[sc_off];
        const uint32_t kp = k_u32_base[vec_u32_off + lane];

        float kv0, kv1, kv2, kv3, vv0, vv1, vv2, vv3;
        unpack4_e4m3_f32(kp, kv0, kv1, kv2, kv3);
        load_v4_colv_f32(v_cache, page_id, kh, d0, slot, vv0, vv1, vv2, vv3);

        const int dist = q_pos - k_pos;
        const int rel_idx = (dist < rel_extent) ? dist : (rel_extent - 1);
        const float rel_b = (lane < 16) ? __bfloat162float(rel_proj_t[static_cast<int64_t>(rel_idx) * 16 + lane]) : 0.0f;

        // Combine Q*K*ks + R*rel_b into ONE single warp_reduce_sum (5 shuffles instead of 9!)
        const float qk_lane = fmaf(q0, kv0, fmaf(q1, kv1, fmaf(q2, kv2, q3 * kv3))) * ks;
        const float r_lane = (lane < 16) ? (rv * rel_b) : 0.0f;
        const float score = warp_reduce_sum(qk_lane + r_lane);

        const float m_new = fmaxf(m_w, score);
        const float alpha = __expf(m_w - m_new);
        const float p = __expf(score - m_new);
        const float pv = p * V_COL_SCALE;
        l_w = l_w * alpha + p;
        o0 = fmaf(pv, vv0, o0 * alpha);
        o1 = fmaf(pv, vv1, o1 * alpha);
        o2 = fmaf(pv, vv2, o2 * alpha);
        o3 = fmaf(pv, vv3, o3 * alpha);
        m_w = m_new;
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
        if (lane == 0) s_inv_l = 1.0f / l_tot;
    }
    __syncthreads();

    if (tid < 128) {
        float o_tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            o_tot = fmaf(s_o[w][tid], s_sw[w], o_tot);
        }
        float y = o_tot * s_inv_l;
        const int64_t out_idx = (static_cast<int64_t>(qt) * num_q_heads + qh) * 128 + tid;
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

extern "C" __global__ void flash_decode_short_global_fp8_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ r,
    const __nv_bfloat16* __restrict__ rel_proj_t, const float* __restrict__ sinks,
    const uint8_t* __restrict__ k_pages, const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_pages, const float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table, const int32_t* __restrict__ q_pos_ids,
    const __nv_bfloat16* __restrict__ gate_attn, __nv_bfloat16* __restrict__ out,
    int W, int num_q_heads, int num_kv_heads, int rel_extent, float out_h16_scale
) {
    flash_decode_short_q1_impl<true, 32>(
        q, r, rel_proj_t, sinks, k_pages, k_scales, v_pages, v_scales,
        page_table, q_pos_ids, gate_attn, out, W, num_q_heads, num_kv_heads, 0, 0, rel_extent, out_h16_scale
    );
}

// ============================================================================
// Register-Shared GQA-3 Page-Tiled colv Short-Context Attention (W > 1, num_splits == 1)
// Grid:  (num_kv_heads=8, W, 1) -> 64/96/128 CTAs (1 SINGLE WAVE on 170 SMs, ZERO Cluster-PDL drain!)
// Block: (256, 1, 1) -> 8 warps! Each warp loads & unpacks K, Rel, and V ONCE and computes ALL 3 Q-heads
//        in registers (3x fewer K/V/Rel loads, 3x fewer FP8 unpacks, 3x fewer warps, parallel 3-warp softmax!)
// ============================================================================
template <bool IS_PAGED>
__device__ __forceinline__ void flash_decode_short_gqa3_wbatch_impl(
    const __nv_bfloat16* __restrict__ q,          // [W, 24, 128]
    const __nv_bfloat16* __restrict__ r,          // [W, 24, 16]
    const __nv_bfloat16* __restrict__ rel_proj_t, // [1024, 16]
    const float* __restrict__ sinks,              // [W, 24]
    const uint8_t* __restrict__ k_cache,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_cache,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ q_pos_ids,        // [W]
    const __nv_bfloat16* __restrict__ gate_attn,  // [W, 24, 128]
    __nv_bfloat16* __restrict__ out,              // [W, 24, 128]
    int W, int num_q_heads, int num_kv_heads, int window_size, int ring_cap, int rel_extent,
    float out_h16_scale
) {
    (void)v_scales;
    const int kh = static_cast<int>(blockIdx.x);   // 0..7
    const int qt = static_cast<int>(blockIdx.y);   // 0..W-1
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp_id = tid >> 5;                  // 0..7
    const int lane = tid & 31;                     // 0..31
    if (kh >= num_kv_heads || qt >= W) return;

    pdl_wait();

    const int q_pos = q_pos_ids[qt];
    const int k_start = (window_size > 0 && q_pos >= window_size) ? (q_pos - window_size + 1) : 0;
    const int k_end = q_pos + 1;

    const int d0 = lane * 4;
    const float q_scale = 0.08838834764831845f;
    float q0[3], q1[3], q2[3], q3[3], rv[3];
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        const int qh = kh * 3 + g;
        const __nv_bfloat162* q2p = reinterpret_cast<const __nv_bfloat162*>(
            q + (static_cast<int64_t>(qt) * num_q_heads + qh) * 128 + d0
        );
        const float2 fa = __bfloat1622float2(q2p[0]);
        const float2 fb = __bfloat1622float2(q2p[1]);
        q0[g] = fa.x * q_scale; q1[g] = fa.y * q_scale;
        q2[g] = fb.x * q_scale; q3[g] = fb.y * q_scale;
        const __nv_bfloat16* rp = r + (static_cast<int64_t>(qt) * num_q_heads + qh) * 16;
        rv[g] = (lane < 16) ? __bfloat162float(rp[lane]) : 0.0f;
    }

    const uint32_t* k_u32_base = reinterpret_cast<const uint32_t*>(k_cache);

    __shared__ float s_score[3][64];
    __shared__ float s_p[3][64];
    __shared__ float s_alpha[3];
    __shared__ float s_inv_l[3];
    __shared__ float s_out128[3][128];

    // Warps 0, 1, 2 maintain online softmax (m_blk, l_blk) for Q-heads g=0, 1, 2 in parallel!
    float m_blk = (warp_id < 3) ? sinks[static_cast<int64_t>(qt) * num_q_heads + kh * 3 + warp_id] : -1e30f;
    float l_blk = (warp_id < 3) ? 1.0f : 0.0f;

    float o_row[3][8];
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        #pragma unroll
        for (int ri = 0; ri < 8; ++ri) o_row[g][ri] = 0.0f;
    }

    const int hw = lane >> 4;   // 0 or 1
    const int l16 = lane & 15;  // 0..15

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
            page_id = (k0 & (ring_cap - 1)) >> 6;
        }
        const int64_t pk_base = (static_cast<int64_t>(page_id) * num_kv_heads + kh) * 64;

        // Phase A: Load & unpack K and Rel ONCE per slot, score ALL 3 Q-heads in registers!
        const bool full_page = (slot_lo == 0 && slot_hi == 64);
        if (full_page) {
            #pragma unroll
            for (int iter = 0; iter < 8; ++iter) {
                const int s = iter * 8 + warp_id;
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
                #pragma unroll
                for (int g = 0; g < 3; ++g) {
                    const float qk_lane = fmaf(q0[g], kv0, fmaf(q1[g], kv1, fmaf(q2[g], kv2, q3[g] * kv3))) * ks;
                    const float r_lane = (lane < 16) ? (rv[g] * rel_b) : 0.0f;
                    const float score = warp_reduce_sum(qk_lane + r_lane);
                    if (lane == 0) s_score[g][s] = score;
                }
            }
        } else {
            #pragma unroll
            for (int iter = 0; iter < 8; ++iter) {
                const int s = iter * 8 + warp_id;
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
                    #pragma unroll
                    for (int g = 0; g < 3; ++g) {
                        const float qk_lane = fmaf(q0[g], kv0, fmaf(q1[g], kv1, fmaf(q2[g], kv2, q3[g] * kv3))) * ks;
                        const float r_lane = (lane < 16) ? (rv[g] * rel_b) : 0.0f;
                        const float score = warp_reduce_sum(qk_lane + r_lane);
                        if (lane == 0) s_score[g][s] = score;
                    }
                } else {
                    if (lane == 0) {
                        s_score[0][s] = -1e30f;
                        s_score[1][s] = -1e30f;
                        s_score[2][s] = -1e30f;
                    }
                }
            }
        }
        __syncthreads();

        // Phase B: Warps 0, 1, 2 update online softmax for ALL 3 Q-heads in parallel!
        if (warp_id < 3) {
            const int g = warp_id;
            const int s0 = lane * 2;
            const int s1 = s0 + 1;
            const float sc0 = s_score[g][s0];
            const float sc1 = s_score[g][s1];
            const float m_tile = warp_reduce_max(fmaxf(sc0, sc1));
            const float m_new = fmaxf(m_blk, m_tile);
            const float alpha = __expf(m_blk - m_new);
            const float p0 = (sc0 > -1e29f) ? __expf(sc0 - m_new) : 0.0f;
            const float p1 = (sc1 > -1e29f) ? __expf(sc1 - m_new) : 0.0f;
            const float l_tile = warp_reduce_sum(p0 + p1);
            l_blk = l_blk * alpha + l_tile;
            m_blk = m_new;
            s_p[g][s0] = p0 * V_COL_SCALE;
            s_p[g][s1] = p1 * V_COL_SCALE;
            if (lane == 0) s_alpha[g] = alpha;
        }
        __syncthreads();

        // Phase C: Load & unpack coalesced 64B uint32_t colv V ONCE, accumulate ALL 3 Q-heads!
        float p0[3], p1[3], p2[3], p3[3], alpha[3];
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            p0[g] = s_p[g][l16 * 4 + 0];
            p1[g] = s_p[g][l16 * 4 + 1];
            p2[g] = s_p[g][l16 * 4 + 2];
            p3[g] = s_p[g][l16 * 4 + 3];
            alpha[g] = s_alpha[g];
        }
        const uint32_t* v_u32 = reinterpret_cast<const uint32_t*>(
            v_cache + ((static_cast<int64_t>(page_id) * num_kv_heads + kh) * 128 + warp_id * 16) * 64
        );
        #pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
            const uint32_t v4 = v_u32[(ri * 2 + hw) * 16 + l16];
            float vf0, vf1, vf2, vf3;
            unpack4_e4m3_f32(v4, vf0, vf1, vf2, vf3);
            #pragma unroll
            for (int g = 0; g < 3; ++g) {
                o_row[g][ri] = fmaf(p0[g], vf0, fmaf(p1[g], vf1, fmaf(p2[g], vf2, fmaf(p3[g], vf3, o_row[g][ri] * alpha[g]))));
            }
        }
        if (p_idx < p_last) __syncthreads();
    }

    if (warp_id < 3 && lane == 0) s_inv_l[warp_id] = 1.0f / l_blk;
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        #pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
            float s = o_row[g][ri];
            s += __shfl_xor_sync(0xffffffffu, s, 8);
            s += __shfl_xor_sync(0xffffffffu, s, 4);
            s += __shfl_xor_sync(0xffffffffu, s, 2);
            s += __shfl_xor_sync(0xffffffffu, s, 1);
            if (l16 == 0) s_out128[g][warp_id * 16 + ri * 2 + hw] = s;
        }
    }
    __syncthreads();

    // Write all 3 Q-heads (3 x 128 = 384 outputs across 256 threads)
    for (int idx = tid; idx < 384; idx += 256) {
        const int g = idx >> 7;
        const int d = idx & 127;
        const int qh = kh * 3 + g;
        float y = s_out128[g][d] * s_inv_l[g];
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

extern "C" __global__ void flash_decode_short_global_fp8_wbatch_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ r,
    const __nv_bfloat16* __restrict__ rel_proj_t, const float* __restrict__ sinks,
    const uint8_t* __restrict__ k_pages, const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_pages, const float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table, const int32_t* __restrict__ q_pos_ids,
    const __nv_bfloat16* __restrict__ gate_attn, __nv_bfloat16* __restrict__ out,
    int W, int num_q_heads, int num_kv_heads, int rel_extent, float out_h16_scale
) {
    flash_decode_short_gqa3_wbatch_impl<true>(
        q, r, rel_proj_t, sinks, k_pages, k_scales, v_pages, v_scales,
        page_table, q_pos_ids, gate_attn, out, W, num_q_heads, num_kv_heads, 0, 0, rel_extent, out_h16_scale
    );
}

extern "C" __global__ void flash_decode_short_swa_fp8_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ r,
    const __nv_bfloat16* __restrict__ rel_proj_t, const float* __restrict__ sinks,
    const uint8_t* __restrict__ k_ring, const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_ring, const float* __restrict__ v_scales,
    const int32_t* __restrict__ q_pos_ids,
    const __nv_bfloat16* __restrict__ gate_attn, __nv_bfloat16* __restrict__ out,
    int W, int num_q_heads, int num_kv_heads, int window_size, int ring_cap, int rel_extent, float out_h16_scale
) {
    flash_decode_short_q1_impl<false, 32>(
        q, r, rel_proj_t, sinks, k_ring, k_scales, v_ring, v_scales,
        nullptr, q_pos_ids, gate_attn, out, W, num_q_heads, num_kv_heads, window_size, ring_cap, rel_extent, out_h16_scale
    );
}

extern "C" __global__ void flash_decode_short_swa_fp8_wbatch_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ r,
    const __nv_bfloat16* __restrict__ rel_proj_t, const float* __restrict__ sinks,
    const uint8_t* __restrict__ k_ring, const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_ring, const float* __restrict__ v_scales,
    const int32_t* __restrict__ q_pos_ids,
    const __nv_bfloat16* __restrict__ gate_attn, __nv_bfloat16* __restrict__ out,
    int W, int num_q_heads, int num_kv_heads, int window_size, int ring_cap, int rel_extent, float out_h16_scale
) {
    flash_decode_short_gqa3_wbatch_impl<false>(
        q, r, rel_proj_t, sinks, k_ring, k_scales, v_ring, v_scales,
        nullptr, q_pos_ids, gate_attn, out, W, num_q_heads, num_kv_heads, window_size, ring_cap, rel_extent, out_h16_scale
    );
}

// ============================================================================
// MEGA-FUSED W==1 Non-Cluster Page-Tiled Coalesced colv Short Attention + Q/R Clip + K/V sconv4 + KV Append!
// Grid: (24, 1, 1) (ZERO Cluster-PDL drain!), Block: (256, 1, 1) (8 warps, ~2.1 KiB SMEM vs 17.6 KiB!)
// Replaces uncoalesced 1-byte stride-64 load_v4_colv_f32 with 100% coalesced 64B uint32_t colv V loads!
// 100% race-free: historical [k_start, q_pos) read from KV cache; k_pos==q_pos folded directly from SMEM!
// ============================================================================
template <bool IS_PAGED>
__device__ __forceinline__ void flash_decode_short_fused_qkvr_q1_impl(
    const __nv_bfloat16* __restrict__ q_raw,      // [24, 128]
    const __nv_bfloat16* __restrict__ q_clip_sc,  // [24, 128]
    const __nv_bfloat16* __restrict__ r_raw,      // [24, 16]
    const __nv_bfloat16* __restrict__ r_clip_sc,  // [24, 16]
    const __nv_bfloat16* __restrict__ k_raw,      // [8, 128]
    const __nv_bfloat16* __restrict__ k_hist,     // [3, 1024] READ-ONLY (shifted in wo!)
    const __nv_bfloat16* __restrict__ k_sw,       // static [1024, 4] or dyn [4, 1024]
    const float* __restrict__ k_dyn_w,            // [32] if IS_PAGED
    const __nv_bfloat16* __restrict__ v_raw,      // [8, 128]
    const __nv_bfloat16* __restrict__ v_hist,     // [3, 1024] READ-ONLY (shifted in wo!)
    const __nv_bfloat16* __restrict__ v_sw,
    const float* __restrict__ v_dyn_w,
    const __nv_bfloat16* __restrict__ rel_proj_t, // [1024, 16]
    const float* __restrict__ sinks,              // [24]
    uint8_t* __restrict__ k_cache,
    float* __restrict__ k_scales,
    uint8_t* __restrict__ v_cache,
    float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ q_pos_ids,        // [1]
    const int32_t* __restrict__ ancestors,        // [3]
    const __nv_bfloat16* __restrict__ gate_attn,  // [24, 128]
    __nv_bfloat16* __restrict__ out,              // [24, 128]
    int window_size, int ring_cap, int rel_extent,
    float qk_thresh, float rel_thresh, float log_alpha, float log_n_floor, float eps,
    float out_h16_scale
) {
    (void)v_scales;
    const int qh = static_cast<int>(blockIdx.x);   // 0..23
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp_id = tid >> 5;                  // 0..7
    const int lane = tid & 31;
    const int kh = qh / 3;
    const bool is_kv_writer = (qh == kh * 3);
    const int d0 = lane * 4;

    __shared__ float s_q[128];
    __shared__ float s_r[16];
    __shared__ uint32_t s_k_new[32];
    __shared__ uint32_t s_v_new[32];
    __shared__ float s_ks_new;
    __shared__ float s_score[64];
    __shared__ float s_p[64];
    __shared__ float s_alpha;
    __shared__ float s_alpha_self;
    __shared__ float s_p_self;
    __shared__ float s_inv_l;
    __shared__ float s_out128[128];

    pdl_wait();

    const int q_pos = q_pos_ids[0];
    const int k_start = (window_size > 0 && q_pos >= window_size) ? (q_pos - window_size + 1) : 0;
    const float tau = IS_PAGED
        ? (1.0f + log_alpha * logf(fmaxf(static_cast<float>(q_pos + 1) / log_n_floor, 1.0f)))
        : 1.0f;

    // 4-warp parallel prologue: Warp 0=Q, Warp 1=R, Warp 2=K+KV-write, Warp 3=V+KV-write!
    if (warp_id == 0) {
        const int64_t q_off = static_cast<int64_t>(qh) * 128 + d0;
        float qv[4];
        float sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            qv[j] = __bfloat162float(q_raw[q_off + j]) * __bfloat162float(q_clip_sc[q_off + j]);
            sq = fmaf(qv[j], qv[j], sq);
        }
        const float q_norm = sqrtf(warp_reduce_sum(sq));
        const float q_fac = fminf(1.0f, qk_thresh / (q_norm + 1e-6f));
        const float q_scale = 0.08838834764831845f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float qy = qv[j] * q_fac;
            if constexpr (IS_PAGED) {
                qy = __bfloat162float(__float2bfloat16_rn(qy)) * tau;
            }
            qy = __bfloat162float(__float2bfloat16_rn(qy));
            s_q[d0 + j] = qy * q_scale;
        }
    } else if (warp_id == 1) {
        const int64_t r_off = static_cast<int64_t>(qh) * 16 + lane;
        const float rv_in = (lane < 16)
            ? (__bfloat162float(r_raw[r_off]) * __bfloat162float(r_clip_sc[r_off]))
            : 0.0f;
        const float r_norm = sqrtf(warp_reduce_sum(rv_in * rv_in));
        if (lane < 16) {
            float ry = rv_in * fminf(1.0f, rel_thresh / (r_norm + 1e-6f));
            if constexpr (IS_PAGED) {
                ry = __bfloat162float(__float2bfloat16_rn(ry)) * tau;
            }
            s_r[lane] = __bfloat162float(__float2bfloat16_rn(ry));
        }
    } else if (warp_id == 2) {
        const int32_t a1 = ancestors[0], a2 = ancestors[1], a3 = ancestors[2];
        float kv[4];
        float sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = kh * 128 + d0 + j;
            const float x0 = __bfloat162float(k_raw[c]);
            const float x1 = (a1 <= -2) ? __bfloat162float(k_hist[static_cast<int64_t>(-(a1 + 2)) * 1024 + c]) : 0.0f;
            const float x2 = (a2 <= -2) ? __bfloat162float(k_hist[static_cast<int64_t>(-(a2 + 2)) * 1024 + c]) : 0.0f;
            const float x3 = (a3 <= -2) ? __bfloat162float(k_hist[static_cast<int64_t>(-(a3 + 2)) * 1024 + c]) : 0.0f;
            float v;
            if constexpr (IS_PAGED) {
                const float* dw = k_dyn_w + kh * 4;
                const float w0 = __bfloat162float(k_sw[0 * 1024 + c]) + dw[0];
                const float w1 = __bfloat162float(k_sw[1 * 1024 + c]) + dw[1];
                const float w2 = __bfloat162float(k_sw[2 * 1024 + c]) + dw[2];
                const float w3 = __bfloat162float(k_sw[3 * 1024 + c]) + dw[3];
                v = (fmaf(w0, x0, x0) + fmaf(w1, x1, fmaf(w2, x2, w3 * x3))) * (1.0f / 3.0f);
            } else {
                const __nv_bfloat16* wc = k_sw + static_cast<int64_t>(c) * 4;
                v = (fmaf(__bfloat162float(wc[3]), x0, x0)
                    + fmaf(__bfloat162float(wc[2]), x1,
                      fmaf(__bfloat162float(wc[1]), x2, __bfloat162float(wc[0]) * x3))) * 0.4472135955f;
            }
            v = __bfloat162float(__float2bfloat16_rn(v));
            kv[j] = v;
            sq = fmaf(v, v, sq);
        }
        const float k_norm = sqrtf(warp_reduce_sum(sq));
        const float k_fac = fminf(1.0f, qk_thresh / (k_norm + 1e-6f));
        float lmax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            kv[j] = __bfloat162float(__float2bfloat16_rn(kv[j] * k_fac));
            lmax = fmaxf(lmax, fabsf(kv[j]));
        }
        const float gmax = warp_reduce_max(lmax);
        const float sc = (gmax > 0.0f) ? (gmax * (1.0f / 448.0f)) : 1.0f;
        const float out_sc = (gmax > 0.0f) ? sc : 0.0f;
        const float inv_sc = 1.0f / sc;
        uint32_t packed = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const __nv_fp8_e4m3 q8 = __nv_fp8_e4m3(kv[j] * inv_sc);
            packed |= static_cast<uint32_t>(*reinterpret_cast<const uint8_t*>(&q8)) << (j * 8);
        }
        s_k_new[lane] = packed;
        if (lane == 0) s_ks_new = out_sc;
        if (is_kv_writer) {
            int page_id, slot;
            if constexpr (IS_PAGED) {
                page_id = page_table[q_pos >> 6];
                slot = q_pos & 63;
            } else {
                const int rpos = q_pos & (ring_cap - 1);
                page_id = rpos >> 6;
                slot = rpos & 63;
            }
            const int64_t sc_off = (static_cast<int64_t>(page_id) * 8 + kh) * 64 + slot;
            if (lane == 0) k_scales[sc_off] = out_sc;
            reinterpret_cast<uint32_t*>(k_cache)[sc_off * 32 + lane] = packed;
        }
    } else if (warp_id == 3) {
        const int32_t a1 = ancestors[0], a2 = ancestors[1], a3 = ancestors[2];
        float vv[4];
        float sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = kh * 128 + d0 + j;
            const float x0 = __bfloat162float(v_raw[c]);
            const float x1 = (a1 <= -2) ? __bfloat162float(v_hist[static_cast<int64_t>(-(a1 + 2)) * 1024 + c]) : 0.0f;
            const float x2 = (a2 <= -2) ? __bfloat162float(v_hist[static_cast<int64_t>(-(a2 + 2)) * 1024 + c]) : 0.0f;
            const float x3 = (a3 <= -2) ? __bfloat162float(v_hist[static_cast<int64_t>(-(a3 + 2)) * 1024 + c]) : 0.0f;
            float v;
            if constexpr (IS_PAGED) {
                const float* dw = v_dyn_w + kh * 4;
                const float w0 = __bfloat162float(v_sw[0 * 1024 + c]) + dw[0];
                const float w1 = __bfloat162float(v_sw[1 * 1024 + c]) + dw[1];
                const float w2 = __bfloat162float(v_sw[2 * 1024 + c]) + dw[2];
                const float w3 = __bfloat162float(v_sw[3 * 1024 + c]) + dw[3];
                v = (fmaf(w0, x0, x0) + fmaf(w1, x1, fmaf(w2, x2, w3 * x3))) * (1.0f / 3.0f);
            } else {
                const __nv_bfloat16* wc = v_sw + static_cast<int64_t>(c) * 4;
                v = (fmaf(__bfloat162float(wc[3]), x0, x0)
                    + fmaf(__bfloat162float(wc[2]), x1,
                      fmaf(__bfloat162float(wc[1]), x2, __bfloat162float(wc[0]) * x3))) * 0.4472135955f;
            }
            v = __bfloat162float(__float2bfloat16_rn(v));
            vv[j] = v;
            sq = fmaf(v, v, sq);
        }
        const float irms = rsqrtf(warp_reduce_sum(sq) * (1.0f / 128.0f) + eps);
        uint32_t packed = 0;
        uint8_t vq_b[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            vv[j] = __bfloat162float(__float2bfloat16_rn(vv[j] * irms));
            const __nv_fp8_e4m3 q8 = __nv_fp8_e4m3(vv[j] * V_COL_INV_SCALE);
            vq_b[j] = *reinterpret_cast<const uint8_t*>(&q8);
            packed |= static_cast<uint32_t>(vq_b[j]) << (j * 8);
        }
        s_v_new[lane] = packed;
        if (is_kv_writer) {
            int page_id, slot;
            if constexpr (IS_PAGED) {
                page_id = page_table[q_pos >> 6];
                slot = q_pos & 63;
            } else {
                const int rpos = q_pos & (ring_cap - 1);
                page_id = rpos >> 6;
                slot = rpos & 63;
            }
            const int64_t v_base = ((static_cast<int64_t>(page_id) * 8 + kh) * 128 + d0) * 64 + slot;
            v_cache[v_base + 0] = vq_b[0];
            v_cache[v_base + 64] = vq_b[1];
            v_cache[v_base + 128] = vq_b[2];
            v_cache[v_base + 192] = vq_b[3];
        }
    }
    __syncthreads();

    const float q0 = s_q[d0 + 0], q1 = s_q[d0 + 1], q2 = s_q[d0 + 2], q3 = s_q[d0 + 3];
    const float rv = (lane < 16) ? s_r[lane] : 0.0f;

    float m_blk = sinks[qh];
    float l_blk = 1.0f;
    float o_row[4];
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) o_row[ri] = 0.0f;

    const int hw = lane >> 4;   // 0 or 1
    const int l16 = lane & 15;  // 0..15
    const uint32_t* k_u32_base = reinterpret_cast<const uint32_t*>(k_cache);

    // Historical range [k_start, q_pos): 512-thread (16-warp = 4 warps/SMSP!) 64-slot page-tiled colv!
    if (q_pos > k_start) {
        const int p_first = k_start >> 6;
        const int p_last = (q_pos - 1) >> 6;
        for (int p_idx = p_first; p_idx <= p_last; ++p_idx) {
            const int k0 = p_idx << 6;
            const int slot_lo = (k_start > k0) ? (k_start - k0) : 0;
            const int slot_hi = (q_pos < k0 + 64) ? (q_pos - k0) : 64;
            int page_id;
            if constexpr (IS_PAGED) {
                page_id = page_table[p_idx];
            } else {
                page_id = (k0 & (ring_cap - 1)) >> 6;
            }
            const int64_t pk_base = (static_cast<int64_t>(page_id) * 8 + kh) * 64;

            const bool full_page = (slot_lo == 0 && slot_hi == 64);
            if (full_page) {
                #pragma unroll
                for (int iter = 0; iter < 4; ++iter) {
                    const int s = iter * 16 + warp_id;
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
                    if (lane == 0) s_score[s] = score;
                }
            } else {
                #pragma unroll
                for (int iter = 0; iter < 4; ++iter) {
                    const int s = iter * 16 + warp_id;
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
                        if (lane == 0) s_score[s] = score;
                    } else {
                        if (lane == 0) s_score[s] = -1e30f;
                    }
                }
            }
            __syncthreads();

            if (warp_id == 0) {
                const int s0 = lane * 2;
                const int s1 = s0 + 1;
                const float sc0 = s_score[s0];
                const float sc1 = s_score[s1];
                const float m_tile = warp_reduce_max(fmaxf(sc0, sc1));
                const float m_new = fmaxf(m_blk, m_tile);
                const float alpha = __expf(m_blk - m_new);
                const float p0 = (sc0 > -1e29f) ? __expf(sc0 - m_new) : 0.0f;
                const float p1 = (sc1 > -1e29f) ? __expf(sc1 - m_new) : 0.0f;
                const float l_tile = warp_reduce_sum(p0 + p1);
                l_blk = l_blk * alpha + l_tile;
                m_blk = m_new;
                s_p[s0] = p0 * V_COL_SCALE;
                s_p[s1] = p1 * V_COL_SCALE;
                if (lane == 0) s_alpha = alpha;
            }
            __syncthreads();

            const float p0 = s_p[l16 * 4 + 0];
            const float p1 = s_p[l16 * 4 + 1];
            const float p2 = s_p[l16 * 4 + 2];
            const float p3 = s_p[l16 * 4 + 3];
            const float alpha = s_alpha;
            if (l16 * 4 < slot_hi && (l16 * 4 + 3) >= slot_lo) {
                const uint32_t* v_u32 = reinterpret_cast<const uint32_t*>(
                    v_cache + ((static_cast<int64_t>(page_id) * 8 + kh) * 128 + warp_id * 8) * 64
                );
                #pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    const uint32_t v4 = v_u32[(ri * 2 + hw) * 16 + l16];
                    float vf0, vf1, vf2, vf3;
                    unpack4_e4m3_f32(v4, vf0, vf1, vf2, vf3);
                    o_row[ri] = fmaf(p0, vf0, fmaf(p1, vf1, fmaf(p2, vf2, fmaf(p3, vf3, o_row[ri] * alpha))));
                }
            } else {
                #pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    o_row[ri] *= alpha;
                }
            }
            if (p_idx < p_last) __syncthreads();
        }
        // Reduce 16-lane subwarps into s_out128[128]
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            float s = o_row[ri];
            s += __shfl_xor_sync(0xffffffffu, s, 8);
            s += __shfl_xor_sync(0xffffffffu, s, 4);
            s += __shfl_xor_sync(0xffffffffu, s, 2);
            s += __shfl_xor_sync(0xffffffffu, s, 1);
            if (l16 == 0) s_out128[warp_id * 8 + ri * 2 + hw] = s;
        }
    } else if (tid < 128) {
        s_out128[tid] = 0.0f;
    }
    // Fold self-token (k_pos == q_pos) in parallel on Warp 0!
    if (warp_id == 0) {
        float kv0, kv1, kv2, kv3;
        unpack4_e4m3_f32(s_k_new[lane], kv0, kv1, kv2, kv3);
        const float rel_b = (lane < 16) ? __bfloat162float(rel_proj_t[lane]) : 0.0f;
        const float qk_lane = fmaf(q0, kv0, fmaf(q1, kv1, fmaf(q2, kv2, q3 * kv3))) * s_ks_new;
        const float r_lane = (lane < 16) ? (rv * rel_b) : 0.0f;
        const float score = warp_reduce_sum(qk_lane + r_lane);
        if (lane == 0) {
            const float m_new = fmaxf(m_blk, score);
            const float alpha = __expf(m_blk - m_new);
            const float p = __expf(score - m_new);
            l_blk = l_blk * alpha + p;
            s_alpha_self = alpha;
            s_p_self = p * V_COL_SCALE;
            s_inv_l = 1.0f / l_blk;
        }
    }
    __syncthreads();

    if (tid < 128) {
        const uint32_t vp = s_v_new[tid >> 2];
        const uint8_t vb = static_cast<uint8_t>((vp >> ((tid & 3) * 8)) & 0xFFu);
        uint32_t h2;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(static_cast<uint16_t>(vb)));
        const float vf = __low2float(*reinterpret_cast<const __half2*>(&h2));
        float y = fmaf(s_p_self, vf, s_out128[tid] * s_alpha_self) * s_inv_l;
        const int64_t out_idx = static_cast<int64_t>(qh) * 128 + tid;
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

extern "C" __global__ void flash_decode_short_fused_qkvr_global_fp8_kernel(
    const __nv_bfloat16* __restrict__ q_raw, const __nv_bfloat16* __restrict__ q_clip_sc,
    const __nv_bfloat16* __restrict__ r_raw, const __nv_bfloat16* __restrict__ r_clip_sc,
    const __nv_bfloat16* __restrict__ k_raw, const __nv_bfloat16* __restrict__ k_hist,
    const __nv_bfloat16* __restrict__ k_sw, const float* __restrict__ k_dyn_w,
    const __nv_bfloat16* __restrict__ v_raw, const __nv_bfloat16* __restrict__ v_hist,
    const __nv_bfloat16* __restrict__ v_sw, const float* __restrict__ v_dyn_w,
    const __nv_bfloat16* __restrict__ rel_proj_t, const float* __restrict__ sinks,
    uint8_t* __restrict__ k_pages, float* __restrict__ k_scales,
    uint8_t* __restrict__ v_pages, float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table, const int32_t* __restrict__ q_pos_ids,
    const int32_t* __restrict__ ancestors,
    const __nv_bfloat16* __restrict__ gate_attn, __nv_bfloat16* __restrict__ out,
    int rel_extent, float qk_thresh, float rel_thresh, float log_alpha, float log_n_floor, float eps,
    float out_h16_scale
) {
    flash_decode_short_fused_qkvr_q1_impl<true>(
        q_raw, q_clip_sc, r_raw, r_clip_sc, k_raw, k_hist, k_sw, k_dyn_w,
        v_raw, v_hist, v_sw, v_dyn_w, rel_proj_t, sinks,
        k_pages, k_scales, v_pages, v_scales, page_table, q_pos_ids, ancestors,
        gate_attn, out, 0, 0, rel_extent, qk_thresh, rel_thresh, log_alpha, log_n_floor, eps, out_h16_scale
    );
}

extern "C" __global__ void flash_decode_short_fused_qkvr_swa_fp8_kernel(
    const __nv_bfloat16* __restrict__ q_raw, const __nv_bfloat16* __restrict__ q_clip_sc,
    const __nv_bfloat16* __restrict__ r_raw, const __nv_bfloat16* __restrict__ r_clip_sc,
    const __nv_bfloat16* __restrict__ k_raw, const __nv_bfloat16* __restrict__ k_hist,
    const __nv_bfloat16* __restrict__ k_sw,
    const __nv_bfloat16* __restrict__ v_raw, const __nv_bfloat16* __restrict__ v_hist,
    const __nv_bfloat16* __restrict__ v_sw,
    const __nv_bfloat16* __restrict__ rel_proj_t, const float* __restrict__ sinks,
    uint8_t* __restrict__ k_ring, float* __restrict__ k_scales,
    uint8_t* __restrict__ v_ring, float* __restrict__ v_scales,
    const int32_t* __restrict__ q_pos_ids, const int32_t* __restrict__ ancestors,
    const __nv_bfloat16* __restrict__ gate_attn, __nv_bfloat16* __restrict__ out,
    int window_size, int ring_cap, int rel_extent,
    float qk_thresh, float rel_thresh, float eps, float out_h16_scale
) {
    flash_decode_short_fused_qkvr_q1_impl<false>(
        q_raw, q_clip_sc, r_raw, r_clip_sc, k_raw, k_hist, k_sw, nullptr,
        v_raw, v_hist, v_sw, nullptr, rel_proj_t, sinks,
        k_ring, k_scales, v_ring, v_scales, nullptr, q_pos_ids, ancestors,
        gate_attn, out, window_size, ring_cap, rel_extent, qk_thresh, rel_thresh, 0.0f, 1.0f, eps, out_h16_scale
    );
}

// ============================================================================
// GQA-3 Page-Tiled colv Tree-Masked FlashDecoding (W <= 16, CUDA-Graphable via ctrl->seq_len!)
//   - Reads `base_pos = ctrl->seq_len` from device memory -> 100% static CUDA Graph capture!
//   - Uses the EXACT SAME 64-slot page-tiled `v_u32` reduction order as `flash_decode_short_gqa3_wbatch_impl`
//     -> 0.00000000 BIT-EXACT parity between linear & 2-branch tree verification!
//   Grid: (num_kv_heads=8, W, 1), Block: (768, 1, 1) -> 1 SINGLE WAVE on 170 SMs!
// ============================================================================
template <bool IS_PAGED>
__device__ __forceinline__ void flash_decode_tree_gqa3_impl(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ r,
    const __nv_bfloat16* __restrict__ rel_proj_t,
    const float* __restrict__ sinks,
    const uint8_t* __restrict__ k_cache,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_cache,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ q_pos_ids,
    const uint32_t* __restrict__ tree_mask,
    const StepControlBlock* __restrict__ ctrl,
    const __nv_bfloat16* __restrict__ gate_attn,
    __nv_bfloat16* __restrict__ out,
    int W, int num_q_heads, int num_kv_heads, int window_size, int ring_cap, int rel_extent,
    float out_h16_scale
) {
    pdl_wait();
    const int kh = static_cast<int>(blockIdx.x);   // 0..7
    const int qt = static_cast<int>(blockIdx.y);   // 0..W-1
    const int tid = static_cast<int>(threadIdx.x); // 0..767
    const int warp_id = tid >> 5;                  // 0..23
    const int qg = warp_id >> 3;                   // 0..2
    const int w8 = warp_id & 7;                    // 0..7
    const int lane = tid & 31;                     // 0..31
    const int qh = kh * 3 + qg;
    if (kh >= num_kv_heads || qt >= W || qh >= num_q_heads) return;

    const int base_pos = ctrl->seq_len;
    const int q_pos = q_pos_ids[qt];
    const int k_start = (window_size > 0 && q_pos >= window_size) ? (q_pos - window_size + 1) : 0;
    const uint32_t tmask = tree_mask[qt];
    const int max_ts = (tmask != 0u) ? (31 - __clz(tmask)) : -1;
    const int k_phys_end = max(min(base_pos, q_pos + 1), base_pos + max_ts + 1);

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
    const int p_last = (k_phys_end - 1) >> 6;
    for (int p_idx = p_first; p_idx <= p_last; ++p_idx) {
        const int k0 = p_idx << 6;
        int page_id;
        if constexpr (IS_PAGED) {
            page_id = page_table[p_idx];
        } else {
            page_id = (k0 & (ring_cap - 1)) >> 6;
        }
        const int64_t pk_base = (static_cast<int64_t>(page_id) * num_kv_heads + kh) * 64;

        // Phase A: 64 scores (unified prefix + tree slots, bit-exact with linear wbatch!)
        #pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            const int s = iter * 8 + w8;
            const int k_phys = k0 + s;
            bool valid = false;
            int dist = 0;
            if (k_phys < base_pos) {
                if (k_phys >= k_start && k_phys <= q_pos) {
                    valid = true;
                    dist = q_pos - k_phys;
                }
            } else if (k_phys < base_pos + W) {
                const int ts = k_phys - base_pos;
                if (((tmask >> ts) & 1u) != 0u) {
                    const int d_log = q_pos - q_pos_ids[ts];
                    if (d_log >= 0 && (window_size == 0 || d_log < window_size)) {
                        valid = true;
                        dist = d_log;
                    }
                }
            }
            if (valid) {
                const int64_t sc_off = pk_base + s;
                const float ks = k_scales[sc_off];
                const uint32_t kp = k_u32_base[sc_off * 32 + lane];
                float kv0, kv1, kv2, kv3;
                unpack4_e4m3_f32(kp, kv0, kv1, kv2, kv3);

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
        // Phase B: Warp 0 of each Q-head group online softmax
        asm volatile("bar.sync %0, 256;\n" :: "r"(qg + 1) : "memory");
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
        asm volatile("bar.sync %0, 256;\n" :: "r"(qg + 1) : "memory");

        // Phase C: Coalesced 64B uint32_t V loads (identical order to flash_decode_short_gqa3_wbatch_impl!)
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
    asm volatile("bar.sync %0, 256;\n" :: "r"(qg + 1) : "memory");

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

extern "C" __global__ void flash_decode_tree_global_fp8_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ r,
    const __nv_bfloat16* __restrict__ rel_proj_t, const float* __restrict__ sinks,
    const uint8_t* __restrict__ k_pages, const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_pages,
    const int32_t* __restrict__ page_table, const int32_t* __restrict__ q_pos_ids,
    const uint32_t* __restrict__ tree_mask, const StepControlBlock* __restrict__ ctrl,
    const __nv_bfloat16* __restrict__ gate_attn, __nv_bfloat16* __restrict__ out,
    int W, int num_q_heads, int num_kv_heads, int rel_extent, float out_h16_scale
) {
    flash_decode_tree_gqa3_impl<true>(
        q, r, rel_proj_t, sinks, k_pages, k_scales, v_pages,
        page_table, q_pos_ids, tree_mask, ctrl, gate_attn, out,
        W, num_q_heads, num_kv_heads, 0, 0, rel_extent, out_h16_scale
    );
}

extern "C" __global__ void flash_decode_tree_swa_fp8_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ r,
    const __nv_bfloat16* __restrict__ rel_proj_t, const float* __restrict__ sinks,
    const uint8_t* __restrict__ k_ring, const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_ring,
    const int32_t* __restrict__ q_pos_ids,
    const uint32_t* __restrict__ tree_mask, const StepControlBlock* __restrict__ ctrl,
    const __nv_bfloat16* __restrict__ gate_attn, __nv_bfloat16* __restrict__ out,
    int W, int num_q_heads, int num_kv_heads, int window_size, int ring_cap, int rel_extent, float out_h16_scale
) {
    flash_decode_tree_gqa3_impl<false>(
        q, r, rel_proj_t, sinks, k_ring, k_scales, v_ring,
        nullptr, q_pos_ids, tree_mask, ctrl, gate_attn, out,
        W, num_q_heads, num_kv_heads, window_size, ring_cap, rel_extent, out_h16_scale
    );
}

// ============================================================================
// Race-Free KV Tree Compaction (when Branch B wins: <= 7 slots moved in-order!)
// Grid: (8, 1, 1), Block: (128, 1, 1) -> 1 CTA per KV head, sequential over moves
// ============================================================================
extern "C" __global__ void kv_compact_tree_kernel(
    uint8_t* __restrict__ k_cache,
    float* __restrict__ k_scales,
    uint8_t* __restrict__ v_cache,
    const int32_t* __restrict__ page_table, // nullptr for SWA ring
    const int32_t* __restrict__ src_slots,  // [num_moves]
    const int32_t* __restrict__ dst_slots,  // [num_moves], strictly increasing dst < src
    int base_pos,
    int num_moves,
    int ring_cap
) {
    const int kh = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    if (kh >= 8 || d >= 128) return;

    for (int i = 0; i < num_moves; ++i) {
        const int src_p = base_pos + src_slots[i];
        const int dst_p = base_pos + dst_slots[i];
        int spg, ssl, dpg, dsl;
        if (page_table != nullptr) {
            spg = page_table[src_p >> 6]; ssl = src_p & 63;
            dpg = page_table[dst_p >> 6]; dsl = dst_p & 63;
        } else {
            const int sr = src_p & (ring_cap - 1);
            const int dr = dst_p & (ring_cap - 1);
            spg = sr >> 6; ssl = sr & 63;
            dpg = dr >> 6; dsl = dr & 63;
        }
        const int64_t s_sc = (static_cast<int64_t>(spg) * 8 + kh) * 64 + ssl;
        const int64_t d_sc = (static_cast<int64_t>(dpg) * 8 + kh) * 64 + dsl;
        const uint8_t kv = k_cache[s_sc * 128 + d];
        const uint8_t vv = v_cache[((static_cast<int64_t>(spg) * 8 + kh) * 128 + d) * 64 + ssl];
        __syncthreads();
        k_cache[d_sc * 128 + d] = kv;
        v_cache[((static_cast<int64_t>(dpg) * 8 + kh) * 128 + d) * 64 + dsl] = vv;
        if (d == 0) k_scales[d_sc] = k_scales[s_sc];
        __syncthreads();
    }
}

// ============================================================================
// 6. Phase 6B-1: SM120a Tensor-Core (m16n8k16) Query-Packed W-Batch Attention!
//    - Packs ALL 3 GQA Q-heads x up to 8 tokens = 24 queries in ONE 256-thread CTA!
//    - K & V pages loaded ONCE per CTA directly into registers (0 s_K, 0 s_V SMEM!)
//    - 8x LESS KV HBM/L2 traffic + 16x faster Tensor-Core Q*K^T & P*V!
//    Grid:  (num_kv_heads=8, num_splits, (W + 7) / 8)
//    Block: (256, 1, 1)  |  SMEM: ~23 KiB
// ============================================================================
__device__ __forceinline__ void qpack_mma_m16n8k16_f16(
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

template <bool IS_PAGED, bool IS_TREE = false>
__device__ __forceinline__ void flash_decode_qpack_gqa3_stage1_impl(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ r,
    const __nv_bfloat16* __restrict__ rel_proj_t,
    const float* __restrict__ sinks,
    const uint8_t* __restrict__ k_cache,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_cache,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ q_pos_ids,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    const __nv_bfloat16* __restrict__ gate_attn,
    __nv_bfloat16* __restrict__ direct_out,
    int W,
    int num_q_heads,
    int num_kv_heads,
    int num_splits,
    int window_size,
    int ring_cap,
    int rel_extent,
    float out_h16_scale,
    const uint32_t* __restrict__ tree_mask = nullptr,
    const StepControlBlock* __restrict__ ctrl = nullptr
) {
    pdl_wait();
    (void)v_scales;
    constexpr float P_H16_SCALE = 64.0f;
    constexpr float O_FIN_SCALE = V_COL_SCALE / P_H16_SCALE; // 1 / 2048

    const int kh = static_cast<int>(blockIdx.x);   // 0..7
    const int sp = static_cast<int>(blockIdx.y);   // 0..num_splits-1
    const int w_tile = static_cast<int>(blockIdx.z) * 8;
    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int warp_id = tid >> 5;                  // 0..7
    const int lane = tid & 31;                     // 0..31
    const int gid = lane >> 2;                     // 0..7
    const int tid4 = lane & 3;                     // 0..3
    if (kh >= num_kv_heads || sp >= num_splits || w_tile >= W) return;

    const int w_hi = min(W, w_tile + 8);
    const int w_cnt = w_hi - w_tile; // 1..8

    __shared__ int s_p_lo;
    __shared__ int s_p_hi;
    __shared__ int s_qmin;
    __shared__ int s_base_pos;
    __shared__ int s_qpos[8];
    __shared__ int s_kstart[8];
    __shared__ int s_all_qpos[16];
    __shared__ uint32_t s_tmask[8];
    __shared__ float s_rdot_far[24];
    __shared__ float s_ks[64];
    __shared__ alignas(16) __half s_Q[32][136];   // 8,704 B
    __shared__ alignas(16) float  s_R[24][16];    // 1,536 B
    __shared__ alignas(16) float  s_score[24][64];// 6,144 B
    __shared__ alignas(16) __half s_P[32][72];    // 4,608 B
    __shared__ float s_alpha[32];
    __shared__ float s_m_fin[24];
    __shared__ float s_l_fin[24];

    if (tid == 0) {
        int base_pos = 0;
        int max_ts_all = -1;
        if constexpr (IS_TREE) {
            base_pos = ctrl->seq_len;
            s_base_pos = base_pos;
            const int w_clamped = min(W, 16);
            for (int wi = 0; wi < w_clamped; ++wi) {
                s_all_qpos[wi] = q_pos_ids[wi];
            }
        } else {
            s_base_pos = 0;
        }
        int qmin = q_pos_ids[w_tile];
        int qmax = qmin;
        for (int wi = 0; wi < w_cnt; ++wi) {
            const int qp = q_pos_ids[w_tile + wi];
            s_qpos[wi] = qp;
            s_kstart[wi] = (window_size > 0 && qp >= window_size) ? (qp - window_size + 1) : 0;
            if (qp < qmin) qmin = qp;
            if (qp > qmax) qmax = qp;
            if constexpr (IS_TREE) {
                const uint32_t tm = tree_mask[w_tile + wi];
                s_tmask[wi] = tm;
                if (tm != 0u) {
                    const int ts = 31 - __clz(tm);
                    if (ts > max_ts_all) max_ts_all = ts;
                }
            }
        }
        for (int wi = w_cnt; wi < 8; ++wi) {
            s_qpos[wi] = -1;
            s_kstart[wi] = 0;
            if constexpr (IS_TREE) {
                s_tmask[wi] = 0u;
            }
        }
        const int k_start_min = (window_size > 0 && qmin >= window_size) ? (qmin - window_size + 1) : 0;
        const int k_end_max = IS_TREE
            ? max(min(base_pos, qmax + 1), base_pos + max_ts_all + 1)
            : (qmax + 1);
        const int p_first_all = k_start_min >> 6;
        const int p_last_all = (k_end_max - 1) >> 6;
        const int total_pages = p_last_all - p_first_all + 1;
        const int p_chunk = (total_pages + num_splits - 1) / num_splits;
        const int plo = p_first_all + sp * p_chunk;
        const int phi = min(p_last_all + 1, plo + p_chunk);
        s_p_lo = plo;
        s_p_hi = phi;
        s_qmin = qmin;
    }
    __syncthreads();
    const int p_lo = s_p_lo;
    const int p_hi = s_p_hi;
    const int qmin_all = s_qmin;
    const int base_pos = s_base_pos;

    if (p_lo >= p_hi && sp > 0) {
        if (tid < 24) {
            const int qg = tid >> 3;
            const int w8 = tid & 7;
            const int qt = w_tile + w8;
            const int qh = kh * 3 + qg;
            if (qt < W && qh < num_q_heads) {
                const int64_t meta_idx = (static_cast<int64_t>(qt) * num_q_heads + qh) * num_splits + sp;
                part_m[meta_idx] = -1e30f;
                part_l[meta_idx] = 0.0f;
            }
        }
        pdl_launch_dependents();
        return;
    }

    // Cooperative preload s_Q[0..31][0..127] (pre-scaled by 1/sqrt(128)) and s_R[0..23][0..15] + zero s_P[24..31]
    const float q_scale = 0.08838834764831845f;
    for (int m = warp_id; m < 32; m += 8) {
        const int qg = m >> 3;
        const int w8 = m & 7;
        const int qt = w_tile + w8;
        const int qh = kh * 3 + qg;
        const bool ok = (m < 24) && (qt < W) && (qh < num_q_heads);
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

    // Per-warp softmax state for its 3 assigned queries: m = warp_id + qg * 8 (qg = 0,1,2)
    float m_blk[3];
    float l_blk[3];
    #pragma unroll
    for (int qg = 0; qg < 3; ++qg) {
        const int qt = w_tile + warp_id;
        const int qh = kh * 3 + qg;
        if (sp == 0 && qt < W && qh < num_q_heads) {
            m_blk[qg] = sinks[static_cast<int64_t>(qt) * num_q_heads + qh];
            l_blk[qg] = 1.0f;
        } else {
            m_blk[qg] = -1e30f;
            l_blk[qg] = 0.0f;
        }
    }

    // Per-warp FP32 output accumulators: warp_id owns 16 output dims (nt=0..1, 8 dims each) across mt=0..1 (24 queries)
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

    const int ring_pages = ring_cap >> 6;
    int ring_page = 0;
    if constexpr (!IS_PAGED) {
        ring_page = p_lo % ring_pages;
    }
    for (int p_idx = p_lo; p_idx < p_hi; ++p_idx) {
        const int k0 = p_idx << 6;
        int page_id;
        if constexpr (IS_PAGED) {
            page_id = page_table[p_idx];
        } else {
            page_id = ring_page;
            if (++ring_page == ring_pages) ring_page = 0;
        }
        const int64_t pk_base = (static_cast<int64_t>(page_id) * num_kv_heads + kh) * 64;
        const int64_t pv_base = (static_cast<int64_t>(page_id) * num_kv_heads + kh) * 128;

        if (tid < 64) {
            s_ks[tid] = __ldg(&k_scales[pk_base + tid]);
        }

        // Phase A: Tensor Core Q * K^T (warp_id owns 8 keys n_base..+7, zero s_K SMEM!)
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
                    qpack_mma_m16n8k16_f16(
                        sc_d[mt][0], sc_d[mt][1], sc_d[mt][2], sc_d[mt][3],
                        a0[s], a1[s], a2[s], a3[s], bk0[s], bk1[s]
                    );
                }
            }
        }
        __syncthreads(); // ensures s_ks[0..63] visible & previous page's Phase C finished reading s_P

        const int n0 = n_base + tid4 * 2;
        const int n1 = n0 + 1;
        const float ks0 = s_ks[n0];
        const float ks1 = s_ks[n1];
        const bool has_tree_slots = IS_TREE && ((k0 + 63) >= base_pos);
        const bool all_far = IS_PAGED && !has_tree_slots && ((qmin_all - (k0 + 63)) >= rel_extent);

        auto store_sc = [&](int m, int n_loc, float dot, float ks) {
            if (m >= 24) return;
            const int w8 = m & 7;
            const int kp = k0 + n_loc;
            const int qp = s_qpos[w8];
            if constexpr (IS_TREE) {
                if (has_tree_slots && kp >= base_pos) {
                    bool valid = false;
                    int dist = 0;
                    if (w8 < w_cnt && kp < base_pos + W) {
                        const int ts = kp - base_pos;
                        if (((s_tmask[w8] >> ts) & 1u) != 0u) {
                            const int d_log = qp - s_all_qpos[ts];
                            if (d_log >= 0 && (window_size == 0 || d_log < window_size)) {
                                valid = true;
                                dist = d_log;
                            }
                        }
                    }
                    s_score[m][n_loc] = valid ? fmaf(dot, ks, eval_rel_near(m, dist)) : -1e30f;
                    return;
                }
            }
            if (w8 < w_cnt && kp >= s_kstart[w8] && kp <= qp) {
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

        // Phase B: Online softmax (each warp handles 3 queries m = qg*8 + warp_id)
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

        // Phase C: Tensor Core P * V (warp_id owns 16 output dims d_base..+15, zero s_V SMEM!)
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
                    qpack_mma_m16n8k16_f16(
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

    // Epilogue: store direct_out (num_splits == 1) or part_m/part_l/part_o (num_splits > 1)
    if (num_splits > 1 && tid < 24) {
        const int qg = tid >> 3;
        const int w8 = tid & 7;
        const int qt = w_tile + w8;
        const int qh = kh * 3 + qg;
        if (qt < W && qh < num_q_heads) {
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
        const int qt = w_tile + w8;
        const int qh = kh * 3 + qg;
        if (qt >= W || qh >= num_q_heads) return;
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

extern "C" __global__ __launch_bounds__(256) void flash_decode_qpack_global_fp8_kernel(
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
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    const __nv_bfloat16* __restrict__ gate_attn,
    __nv_bfloat16* __restrict__ direct_out,
    int W, int num_q_heads, int num_kv_heads, int num_splits, int rel_extent, float out_h16_scale
) {
    flash_decode_qpack_gqa3_stage1_impl<true>(
        q, r, rel_proj_t, sinks, k_pages, k_scales, v_pages, v_scales,
        page_table, q_pos_ids, part_m, part_l, part_o, gate_attn, direct_out,
        W, num_q_heads, num_kv_heads, num_splits, 0, 0, rel_extent, out_h16_scale
    );
}

extern "C" __global__ __launch_bounds__(256) void flash_decode_qpack_swa_fp8_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ r,
    const __nv_bfloat16* __restrict__ rel_proj_t,
    const float* __restrict__ sinks,
    const uint8_t* __restrict__ k_ring,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_ring,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ q_pos_ids,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    const __nv_bfloat16* __restrict__ gate_attn,
    __nv_bfloat16* __restrict__ direct_out,
    int W, int num_q_heads, int num_kv_heads, int num_splits,
    int window_size, int ring_cap, int rel_extent, float out_h16_scale
) {
    flash_decode_qpack_gqa3_stage1_impl<false, false>(
        q, r, rel_proj_t, sinks, k_ring, k_scales, v_ring, v_scales,
        nullptr, q_pos_ids, part_m, part_l, part_o, gate_attn, direct_out,
        W, num_q_heads, num_kv_heads, num_splits, window_size, ring_cap, rel_extent, out_h16_scale
    );
}

extern "C" __global__ __launch_bounds__(256) void flash_decode_qpack_tree_global_fp8_kernel(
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
    const uint32_t* __restrict__ tree_mask,
    const StepControlBlock* __restrict__ ctrl,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    const __nv_bfloat16* __restrict__ gate_attn,
    __nv_bfloat16* __restrict__ direct_out,
    int W, int num_q_heads, int num_kv_heads, int num_splits, int rel_extent, float out_h16_scale
) {
    flash_decode_qpack_gqa3_stage1_impl<true, true>(
        q, r, rel_proj_t, sinks, k_pages, k_scales, v_pages, v_scales,
        page_table, q_pos_ids, part_m, part_l, part_o, gate_attn, direct_out,
        W, num_q_heads, num_kv_heads, num_splits, 0, 0, rel_extent, out_h16_scale,
        tree_mask, ctrl
    );
}

extern "C" __global__ __launch_bounds__(256) void flash_decode_qpack_tree_swa_fp8_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ r,
    const __nv_bfloat16* __restrict__ rel_proj_t,
    const float* __restrict__ sinks,
    const uint8_t* __restrict__ k_ring,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_ring,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ q_pos_ids,
    const uint32_t* __restrict__ tree_mask,
    const StepControlBlock* __restrict__ ctrl,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    const __nv_bfloat16* __restrict__ gate_attn,
    __nv_bfloat16* __restrict__ direct_out,
    int W, int num_q_heads, int num_kv_heads, int num_splits,
    int window_size, int ring_cap, int rel_extent, float out_h16_scale
) {
    flash_decode_qpack_gqa3_stage1_impl<false, true>(
        q, r, rel_proj_t, sinks, k_ring, k_scales, v_ring, v_scales,
        nullptr, q_pos_ids, part_m, part_l, part_o, gate_attn, direct_out,
        W, num_q_heads, num_kv_heads, num_splits, window_size, ring_cap, rel_extent, out_h16_scale,
        tree_mask, ctrl
    );
}
