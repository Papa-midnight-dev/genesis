#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

// Resolve ancestor index `idx` into either current batch `x`, history buffer `hist` (3 slots), or 0.0f.
// Encoding:
//   idx >= 0  -> x[idx * C + c]
//   idx == -1 -> 0.0f (before start of sequence)
//   idx <= -2 -> hist[(-(idx + 2)) * C + c]  (where -2 -> hist[0] = most recent past, -3 -> hist[1], -4 -> hist[2])
__device__ __forceinline__ float load_ancestor_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ hist,
    int32_t idx,
    int c,
    int channels
) {
    if (idx >= 0) {
        return __bfloat162float(x[static_cast<int64_t>(idx) * channels + c]);
    }
    if (idx <= -2 && hist != nullptr) {
        const int hslot = -(idx + 2);
        return __bfloat162float(hist[static_cast<int64_t>(hslot) * channels + c]);
    }
    return 0.0f;
}

} // namespace

// Ancestor-indexed static causal depthwise short-conv (kernel_size = 4).
// Exact Inkling 2 Mini math:
//   conv[u, c] = w[c, 3]*x[u, c] + w[c, 2]*x[anc1, c] + w[c, 1]*x[anc2, c] + w[c, 0]*x[anc3, c]
//   out[u, c]  = (conv[u, c] + x[u, c]) / sqrt(5.0)
//
// weight:    [channels, 4] (matches safetensors [C, 1, 4] layout, BF16)
// ancestors: [num_tokens, 3] (int32: lag1, lag2, lag3)
// Grid:  (ceil(channels / 256), num_tokens, 1)
// Block: (256, 1, 1)
extern "C" __global__ void sconv4_static_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ hist,
    const __nv_bfloat16* __restrict__ weight,
    const int32_t* __restrict__ ancestors,
    __nv_bfloat16* __restrict__ out,
    int num_tokens,
    int channels
) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int u = static_cast<int>(blockIdx.y);
    if (c >= channels || u >= num_tokens) {
        return;
    }

    const int32_t a1 = ancestors[static_cast<int64_t>(u) * 3 + 0];
    const int32_t a2 = ancestors[static_cast<int64_t>(u) * 3 + 1];
    const int32_t a3 = ancestors[static_cast<int64_t>(u) * 3 + 2];

    const float x0 = __bfloat162float(x[static_cast<int64_t>(u) * channels + c]);
    const float x1 = load_ancestor_bf16(x, hist, a1, c, channels);
    const float x2 = load_ancestor_bf16(x, hist, a2, c, channels);
    const float x3 = load_ancestor_bf16(x, hist, a3, c, channels);

    const __nv_bfloat16* wc = weight + static_cast<int64_t>(c) * 4;
    const float w3 = __bfloat162float(wc[0]); // lag 3
    const float w2 = __bfloat162float(wc[1]); // lag 2
    const float w1 = __bfloat162float(wc[2]); // lag 1
    const float w0 = __bfloat162float(wc[3]); // lag 0 (current token)

    float acc = fmaf(w0, x0, x0); // residual + lag 0
    acc = fmaf(w1, x1, acc);
    acc = fmaf(w2, x2, acc);
    acc = fmaf(w3, x3, acc);

    // 1 / sqrt(5) = 0.44721359549995793f
    const float inv_sqrt5 = 0.4472135955f;
    out[static_cast<int64_t>(u) * channels + c] = __float2bfloat16_rn(acc * inv_sqrt5);
}

// Vectorized 128-bit (uint4 = 8 BF16/thread) static sconv4 when channels % 8 == 0 (1024, 2304).
// Grid:  (ceil((channels / 8) / 128), num_tokens, 1)
// Block: (128, 1, 1)
extern "C" __global__ void sconv4_static_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ hist,
    const __nv_bfloat16* __restrict__ weight,
    const int32_t* __restrict__ ancestors,
    __nv_bfloat16* __restrict__ out,
    int num_tokens,
    int channels
) {
    const int c8 = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int c = c8 << 3;
    const int u = static_cast<int>(blockIdx.y);
    if (c >= channels || u >= num_tokens) {
        return;
    }

    const int32_t a1 = ancestors[static_cast<int64_t>(u) * 3 + 0];
    const int32_t a2 = ancestors[static_cast<int64_t>(u) * 3 + 1];
    const int32_t a3 = ancestors[static_cast<int64_t>(u) * 3 + 2];

    auto load8 = [&](int32_t idx) -> uint4 {
        if (idx >= 0) {
            return *reinterpret_cast<const uint4*>(x + static_cast<int64_t>(idx) * channels + c);
        }
        if (idx <= -2 && hist != nullptr) {
            const int hslot = -(idx + 2);
            return *reinterpret_cast<const uint4*>(hist + static_cast<int64_t>(hslot) * channels + c);
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };

    const uint4 u0 = *reinterpret_cast<const uint4*>(x + static_cast<int64_t>(u) * channels + c);
    const uint4 u1 = load8(a1);
    const uint4 u2 = load8(a2);
    const uint4 u3 = load8(a3);

    const __nv_bfloat16* x0 = reinterpret_cast<const __nv_bfloat16*>(&u0);
    const __nv_bfloat16* x1 = reinterpret_cast<const __nv_bfloat16*>(&u1);
    const __nv_bfloat16* x2 = reinterpret_cast<const __nv_bfloat16*>(&u2);
    const __nv_bfloat16* x3 = reinterpret_cast<const __nv_bfloat16*>(&u3);

    constexpr float inv_sqrt5 = 0.4472135955f;
    uint4 out_u;
    __nv_bfloat16* out_b = reinterpret_cast<__nv_bfloat16*>(&out_u);

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint2 wu = *reinterpret_cast<const uint2*>(weight + static_cast<int64_t>(c + j) * 4);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wu);
        const float2 w32 = __bfloat1622float2(wb[0]); // (lag3, lag2)
        const float2 w10 = __bfloat1622float2(wb[1]); // (lag1, lag0)
        const float vx0 = __bfloat162float(x0[j]);
        float acc = fmaf(w10.y, vx0, vx0);
        acc = fmaf(w10.x, __bfloat162float(x1[j]), acc);
        acc = fmaf(w32.y, __bfloat162float(x2[j]), acc);
        acc = fmaf(w32.x, __bfloat162float(x3[j]), acc);
        out_b[j] = __float2bfloat16_rn(acc * inv_sqrt5);
    }
    *reinterpret_cast<uint4*>(out + static_cast<int64_t>(u) * channels + c) = out_u;
}

// Fused static sconv4 (uint4 vec8) + FP32 residual add (or BF16->FP32 convert when resid_f32 == nullptr)!
// Eliminates intermediate sc_out_attn / sc_out_moe write+read (7.25 GB/8K chunk) + 96 kernel launches!
// Grid:  (ceil((channels / 8) / 128), num_tokens, 1), Block: (128, 1, 1)
extern "C" __global__ void sconv4_static_resid_f32_vec8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ hist,
    const __nv_bfloat16* __restrict__ weight,
    const int32_t* __restrict__ ancestors,
    const float* __restrict__ resid_f32, // nullable (nullptr => boundary replace, no add)
    float* __restrict__ out_f32,
    int num_tokens,
    int channels
) {
    const int c8 = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int c = c8 << 3;
    const int u = static_cast<int>(blockIdx.y);
    if (c >= channels || u >= num_tokens) return;

    const int32_t a1 = ancestors[static_cast<int64_t>(u) * 3 + 0];
    const int32_t a2 = ancestors[static_cast<int64_t>(u) * 3 + 1];
    const int32_t a3 = ancestors[static_cast<int64_t>(u) * 3 + 2];

    auto load8 = [&](int32_t idx) -> uint4 {
        if (idx >= 0) {
            return *reinterpret_cast<const uint4*>(x + static_cast<int64_t>(idx) * channels + c);
        }
        if (idx <= -2 && hist != nullptr) {
            const int hslot = -(idx + 2);
            return *reinterpret_cast<const uint4*>(hist + static_cast<int64_t>(hslot) * channels + c);
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };

    const uint4 u0 = *reinterpret_cast<const uint4*>(x + static_cast<int64_t>(u) * channels + c);
    const uint4 u1 = load8(a1);
    const uint4 u2 = load8(a2);
    const uint4 u3 = load8(a3);

    const __nv_bfloat16* x0 = reinterpret_cast<const __nv_bfloat16*>(&u0);
    const __nv_bfloat16* x1 = reinterpret_cast<const __nv_bfloat16*>(&u1);
    const __nv_bfloat16* x2 = reinterpret_cast<const __nv_bfloat16*>(&u2);
    const __nv_bfloat16* x3 = reinterpret_cast<const __nv_bfloat16*>(&u3);

    constexpr float inv_sqrt5 = 0.4472135955f;
    float conv_v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint2 wu = *reinterpret_cast<const uint2*>(weight + static_cast<int64_t>(c + j) * 4);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wu);
        const float2 w32 = __bfloat1622float2(wb[0]);
        const float2 w10 = __bfloat1622float2(wb[1]);
        const float vx0 = __bfloat162float(x0[j]);
        float acc = fmaf(w10.y, vx0, vx0);
        acc = fmaf(w10.x, __bfloat162float(x1[j]), acc);
        acc = fmaf(w32.y, __bfloat162float(x2[j]), acc);
        acc = fmaf(w32.x, __bfloat162float(x3[j]), acc);
        // Round through BF16 to stay 100% bit-identical to unfused sconv4_bf16 + add_f32_bf16
        conv_v[j] = __bfloat162float(__float2bfloat16_rn(acc * inv_sqrt5));
    }

    const int64_t off = static_cast<int64_t>(u) * channels + c;
    if (resid_f32 != nullptr) {
        const float4 r0 = *reinterpret_cast<const float4*>(resid_f32 + off);
        const float4 r1 = *reinterpret_cast<const float4*>(resid_f32 + off + 4);
        *reinterpret_cast<float4*>(out_f32 + off) = make_float4(r0.x + conv_v[0], r0.y + conv_v[1], r0.z + conv_v[2], r0.w + conv_v[3]);
        *reinterpret_cast<float4*>(out_f32 + off + 4) = make_float4(r1.x + conv_v[4], r1.y + conv_v[5], r1.z + conv_v[6], r1.w + conv_v[7]);
    } else {
        *reinterpret_cast<float4*>(out_f32 + off) = make_float4(conv_v[0], conv_v[1], conv_v[2], conv_v[3]);
        *reinterpret_cast<float4*>(out_f32 + off + 4) = make_float4(conv_v[4], conv_v[5], conv_v[6], conv_v[7]);
    }
}

// Ancestor-indexed dynamic causal depthwise short-conv (kernel_size = 4) for global K/V layers (L5,11,17,23).
// Exact Inkling 2 Mini math:
//   w_lag = static_w[lag, c] + dyn_w[u, head, lag]   (lag=0 is current token, lag=1..3 past tokens)
//   out[u, c] = (sum_{lag=0..3} w_lag * x[anc_lag, c] + x[u, c]) / 3.0
//
// static_w:  [4, channels] (BF16, matches safetensors [4, 1024])
// dyn_w:     [num_tokens, num_heads * 4] (FP32, precomputed as dynamic_input @ weight_proj^T)
// ancestors: [num_tokens, 3] (int32: lag1, lag2, lag3)
// Grid:  (ceil(channels / 256), num_tokens, 1)
// Block: (256, 1, 1)
extern "C" __global__ void sconv4_dynamic_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ hist,
    const __nv_bfloat16* __restrict__ static_w,
    const float* __restrict__ dyn_w,
    const int32_t* __restrict__ ancestors,
    __nv_bfloat16* __restrict__ out,
    int num_tokens,
    int channels,
    int num_heads,
    int head_dim
) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int u = static_cast<int>(blockIdx.y);
    if (c >= channels || u >= num_tokens) {
        return;
    }

    const int head = c / head_dim;
    const float* dw = dyn_w + (static_cast<int64_t>(u) * num_heads + head) * 4;

    const int32_t a1 = ancestors[static_cast<int64_t>(u) * 3 + 0];
    const int32_t a2 = ancestors[static_cast<int64_t>(u) * 3 + 1];
    const int32_t a3 = ancestors[static_cast<int64_t>(u) * 3 + 2];

    const float x0 = __bfloat162float(x[static_cast<int64_t>(u) * channels + c]);
    const float x1 = load_ancestor_bf16(x, hist, a1, c, channels);
    const float x2 = load_ancestor_bf16(x, hist, a2, c, channels);
    const float x3 = load_ancestor_bf16(x, hist, a3, c, channels);

    const float w0 = __bfloat162float(static_w[static_cast<int64_t>(0) * channels + c]) + dw[0];
    const float w1 = __bfloat162float(static_w[static_cast<int64_t>(1) * channels + c]) + dw[1];
    const float w2 = __bfloat162float(static_w[static_cast<int64_t>(2) * channels + c]) + dw[2];
    const float w3 = __bfloat162float(static_w[static_cast<int64_t>(3) * channels + c]) + dw[3];

    float acc = fmaf(w0, x0, x0); // residual + lag 0
    acc = fmaf(w1, x1, acc);
    acc = fmaf(w2, x2, acc);
    acc = fmaf(w3, x3, acc);

    // 1 / sqrt(2 * 4 + 1) = 1 / 3
    out[static_cast<int64_t>(u) * channels + c] = __float2bfloat16_rn(acc * (1.0f / 3.0f));
}

// Functional history commit: writes the 3 newest history slots [slot0=newest, slot1, slot2]
// from `new_slots[3]` using the same ancestor index encoding into `hist_out[3, channels]`.
// Grid:  (ceil(channels / 256), 1, 1)
// Block: (256, 1, 1)
extern "C" __global__ void sconv4_commit_history_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ hist_in,
    __nv_bfloat16* __restrict__ hist_out,
    int32_t slot0_idx,
    int32_t slot1_idx,
    int32_t slot2_idx,
    int channels
) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (c >= channels) {
        return;
    }
    const float v0 = load_ancestor_bf16(x, hist_in, slot0_idx, c, channels);
    const float v1 = load_ancestor_bf16(x, hist_in, slot1_idx, c, channels);
    const float v2 = load_ancestor_bf16(x, hist_in, slot2_idx, c, channels);
    hist_out[static_cast<int64_t>(0) * channels + c] = __float2bfloat16_rn(v0);
    hist_out[static_cast<int64_t>(1) * channels + c] = __float2bfloat16_rn(v1);
    hist_out[static_cast<int64_t>(2) * channels + c] = __float2bfloat16_rn(v2);
}

// Wave 8C-3a: Direct In-Place Conv-History Commit (ZERO `hist_tmp` + ZERO D2D memcpy!).
// Each thread exclusively owns column `c`, loads all 3 raw 16-bit BF16 slots into registers
// before writing back to `hist[0..3, c]`, so aliasing `hist_in == hist_out` is 100% hazard-free!
extern "C" __global__ void sconv4_commit_history_inplace_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* hist,
    int32_t slot0_idx,
    int32_t slot1_idx,
    int32_t slot2_idx,
    int channels
) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (c >= channels) return;
    auto load_raw = [&](int32_t idx) -> __nv_bfloat16 {
        if (idx >= 0) {
            return x[static_cast<int64_t>(idx) * channels + c];
        } else if (idx <= -2 && idx >= -4) {
            const int h_row = -(idx + 2);
            return hist[static_cast<int64_t>(h_row) * channels + c];
        } else {
            return __float2bfloat16_rn(0.0f);
        }
    };
    const __nv_bfloat16 b0 = load_raw(slot0_idx);
    const __nv_bfloat16 b1 = load_raw(slot1_idx);
    const __nv_bfloat16 b2 = load_raw(slot2_idx);
    hist[static_cast<int64_t>(0) * channels + c] = b0;
    hist[static_cast<int64_t>(1) * channels + c] = b1;
    hist[static_cast<int64_t>(2) * channels + c] = b2;
}

// ============================================================================
// Phase 3D Transactional sconv4 Tape Commit (O(1) ~8 us across ALL 192 streams!)
//   visit_tape stride per visit = 16 * 6656 BF16:
//     stream 0 (attn): offset 0,        D = 2304
//     stream 1 (k):    offset 16*2304,  D = 1024
//     stream 2 (v):    offset 16*3328,  D = 1024
//     stream 3 (mlp):  offset 16*4352,  D = 2304
//   Grid: (192, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void sconv_tape_commit_all_kernel(
    uint64_t* __restrict__ hist_ptrs,             // [192] device ptrs to [3, D] committed hist
    const __nv_bfloat16* __restrict__ sconv_tape, // [48 * 16 * 6656]
    const int32_t* __restrict__ accepted_slots,   // [num_accepted]
    int num_accepted,
    int prev_seq_len
) {
    const int stream_idx = static_cast<int>(blockIdx.x); // 0..191
    if (stream_idx >= 192 || num_accepted <= 0) return;

    const int visit = stream_idx >> 2;
    const int kind = stream_idx & 3;
    const int D = (kind == 0 || kind == 3) ? 2304 : 1024;
    const int64_t kind_off = (kind == 0) ? 0
                           : (kind == 1) ? (16 * 2304)
                           : (kind == 2) ? (16 * 3328)
                                         : (16 * 4352);
    const __nv_bfloat16* tape = sconv_tape + static_cast<int64_t>(visit) * (16 * 6656) + kind_off;
    __nv_bfloat16* hist = reinterpret_cast<__nv_bfloat16*>(hist_ptrs[stream_idx]);

    const int hv = min(3, prev_seq_len);
    const int s0 = accepted_slots[num_accepted - 1];
    const int s1 = (num_accepted >= 2) ? accepted_slots[num_accepted - 2] : -1;
    const int s2 = (num_accepted >= 3) ? accepted_slots[num_accepted - 3] : -1;

    for (int c = static_cast<int>(threadIdx.x); c < D; c += static_cast<int>(blockDim.x)) {
        const __nv_bfloat16 old0 = (hv > 0) ? hist[0 * D + c] : __float2bfloat16(0.0f);
        const __nv_bfloat16 old1 = (hv > 1) ? hist[1 * D + c] : __float2bfloat16(0.0f);

        const __nv_bfloat16 n0 = tape[static_cast<int64_t>(s0) * D + c];
        const __nv_bfloat16 n1 = (s1 >= 0) ? tape[static_cast<int64_t>(s1) * D + c] : old0;
        const __nv_bfloat16 n2 = (s2 >= 0) ? tape[static_cast<int64_t>(s2) * D + c]
                                           : ((num_accepted == 2) ? old0 : old1);

        hist[0 * D + c] = n0;
        hist[1 * D + c] = n1;
        hist[2 * D + c] = n2;
    }
}

// Save 3-token sconv4 snapshots every 64 tokens for Ultra-Wide Copy-Spec (W = 64..2048).
// ckpt_dst layout: [num_ckpts, 3, channels] where checkpoint c holds tokens (64*(c+1)-1, -2, -3).
// Grid: (ceil(channels/256), num_ckpts, 1), Block: (256, 1, 1)
extern "C" __global__ void sconv4_save_ckpt64_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ ckpt_dst,
    int num_ckpts,
    int channels
) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int ck = static_cast<int>(blockIdx.y);
    if (c >= channels || ck >= num_ckpts) return;

    const int t0 = (ck + 1) * 64 - 1;
    const int64_t dst_base = static_cast<int64_t>(ck) * 3 * channels;
    ckpt_dst[dst_base + 0 * channels + c] = x[static_cast<int64_t>(t0) * channels + c];
    ckpt_dst[dst_base + 1 * channels + c] = x[static_cast<int64_t>(t0 - 1) * channels + c];
    ckpt_dst[dst_base + 2 * channels + c] = x[static_cast<int64_t>(t0 - 2) * channels + c];
}

// Restore 3-token committed histories from checkpoint `ckpt_idx` across ALL 192 streams in ~8 us!
// ckpt_slab layout: [48 visits] x (attn[max_ckpts,3,2304] | k[max_ckpts,3,1024] | v[max_ckpts,3,1024] | mlp[max_ckpts,3,2304])
// Grid: (192, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void sconv_ckpt_restore_all_kernel(
    uint64_t* __restrict__ hist_ptrs,
    const __nv_bfloat16* __restrict__ ckpt_slab,
    int ckpt_idx,
    int max_ckpts
) {
    const int stream_idx = static_cast<int>(blockIdx.x);
    if (stream_idx >= 192 || ckpt_idx < 0 || ckpt_idx >= max_ckpts) return;

    const int visit = stream_idx >> 2;
    const int kind = stream_idx & 3;
    const int D = (kind == 0 || kind == 3) ? 2304 : 1024;
    const int64_t kind_off = (kind == 0) ? 0
                           : (kind == 1) ? (static_cast<int64_t>(max_ckpts) * 3 * 2304)
                           : (kind == 2) ? (static_cast<int64_t>(max_ckpts) * 3 * 3328)
                                         : (static_cast<int64_t>(max_ckpts) * 3 * 4352);
    const __nv_bfloat16* src = ckpt_slab
        + static_cast<int64_t>(visit) * (static_cast<int64_t>(max_ckpts) * 3 * 6656)
        + kind_off
        + static_cast<int64_t>(ckpt_idx) * 3 * D;
    __nv_bfloat16* hist = reinterpret_cast<__nv_bfloat16*>(hist_ptrs[stream_idx]);

    for (int c = static_cast<int>(threadIdx.x); c < 3 * D; c += static_cast<int>(blockDim.x)) {
        hist[c] = src[c];
    }
}

// Save current 3-token committed histories across ALL 192 streams into checkpoint `ckpt_idx` (~8 us!)
// Grid: (192, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void sconv_ckpt_save_all_kernel(
    const uint64_t* __restrict__ hist_ptrs,
    __nv_bfloat16* __restrict__ ckpt_slab,
    int ckpt_idx,
    int max_ckpts
) {
    const int stream_idx = static_cast<int>(blockIdx.x);
    if (stream_idx >= 192 || ckpt_idx < 0 || ckpt_idx >= max_ckpts) return;

    const int visit = stream_idx >> 2;
    const int kind = stream_idx & 3;
    const int D = (kind == 0 || kind == 3) ? 2304 : 1024;
    const int64_t kind_off = (kind == 0) ? 0
                           : (kind == 1) ? (static_cast<int64_t>(max_ckpts) * 3 * 2304)
                           : (kind == 2) ? (static_cast<int64_t>(max_ckpts) * 3 * 3328)
                                         : (static_cast<int64_t>(max_ckpts) * 3 * 4352);
    __nv_bfloat16* dst = ckpt_slab
        + static_cast<int64_t>(visit) * (static_cast<int64_t>(max_ckpts) * 3 * 6656)
        + kind_off
        + static_cast<int64_t>(ckpt_idx) * 3 * D;
    const __nv_bfloat16* hist = reinterpret_cast<const __nv_bfloat16*>(hist_ptrs[stream_idx]);

    for (int c = static_cast<int>(threadIdx.x); c < 3 * D; c += static_cast<int>(blockDim.x)) {
        dst[c] = hist[c];
    }
}

// Copy FP32 target hidden state `h [T, 2304]` into DFlash 2 tap buffer `tap_dst [T, 4, 2304]` BF16
// Grid: (ceil(2304 / 256), T, 1), Block: (256, 1, 1)
extern "C" __global__ void copy_f32_to_dflash_tap_bf16_kernel(
    const float* __restrict__ h_f32,
    __nv_bfloat16* __restrict__ tap_dst,
    int tap_slot,
    int T,
    int hidden_size
) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (c >= hidden_size || t >= T) return;
    tap_dst[(static_cast<int64_t>(t) * 4 + tap_slot) * hidden_size + c] =
        __float2bfloat16_rn(h_f32[static_cast<int64_t>(t) * hidden_size + c]);
}

// Copy BF16 `h_bf16 [T, 2304]` into DFlash 2 tap buffer `tap_dst [T, 4, 2304]` BF16 (100% graph-capturable!)
// Grid: (ceil(2304 / 256), T, 1), Block: (256, 1, 1)
extern "C" __global__ void copy_bf16_to_dflash_tap_bf16_kernel(
    const __nv_bfloat16* __restrict__ h_bf16,
    __nv_bfloat16* __restrict__ tap_dst,
    int tap_slot,
    int T,
    int hidden_size
) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (c >= hidden_size || t >= T) return;
    tap_dst[(static_cast<int64_t>(t) * 4 + tap_slot) * hidden_size + c] =
        h_bf16[static_cast<int64_t>(t) * hidden_size + c];
}
