#include <cuda_bf16.h>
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

} // namespace

// Clean-sheet Blackwell SM120a BF16 RMSNorm kernel.
// Grid:  (num_rows, 1, 1)
// Block: (256, 1, 1) -- 8 warps per row
extern "C" __global__ void rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int hidden_size,
    float eps
) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int nthreads = static_cast<int>(blockDim.x);

    const __nv_bfloat16* row_x = x + static_cast<int64_t>(row) * hidden_size;
    __nv_bfloat16* row_out = out + static_cast<int64_t>(row) * hidden_size;

    float local_sum_sq = 0.0f;

    if ((hidden_size & 1) == 0) {
        const int vec_len = hidden_size >> 1;
        const __nv_bfloat162* vx = reinterpret_cast<const __nv_bfloat162*>(row_x);
        for (int i = tid; i < vec_len; i += nthreads) {
            const float2 f = __bfloat1622float2(vx[i]);
            local_sum_sq = fmaf(f.x, f.x, local_sum_sq);
            local_sum_sq = fmaf(f.y, f.y, local_sum_sq);
        }
    } else {
        for (int i = tid; i < hidden_size; i += nthreads) {
            const float v = __bfloat162float(row_x[i]);
            local_sum_sq = fmaf(v, v, local_sum_sq);
        }
    }

    // Intra-warp reduction
    local_sum_sq = warp_reduce_sum(local_sum_sq);

    __shared__ float warp_sums[32];
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = (nthreads + 31) >> 5;

    if (lane == 0) {
        warp_sums[warp_id] = local_sum_sq;
    }
    __syncthreads();

    float block_sum_sq = 0.0f;
    if (warp_id == 0) {
        block_sum_sq = (lane < num_warps) ? warp_sums[lane] : 0.0f;
        block_sum_sq = warp_reduce_sum(block_sum_sq);
        if (lane == 0) {
            warp_sums[0] = rsqrtf(block_sum_sq / static_cast<float>(hidden_size) + eps);
        }
    }
    __syncthreads();

    const float inv_rms = warp_sums[0];

    if ((hidden_size & 1) == 0) {
        const int vec_len = hidden_size >> 1;
        const __nv_bfloat162* vx = reinterpret_cast<const __nv_bfloat162*>(row_x);
        const __nv_bfloat162* vw = reinterpret_cast<const __nv_bfloat162*>(weight);
        __nv_bfloat162* vo = reinterpret_cast<__nv_bfloat162*>(row_out);
        for (int i = tid; i < vec_len; i += nthreads) {
            const float2 xf = __bfloat1622float2(vx[i]);
            const float2 wf = __bfloat1622float2(vw[i]);
            const float2 yf = make_float2(xf.x * inv_rms * wf.x, xf.y * inv_rms * wf.y);
            vo[i] = __float22bfloat162_rn(yf);
        }
    } else {
        for (int i = tid; i < hidden_size; i += nthreads) {
            const float xf = __bfloat162float(row_x[i]);
            const float wf = __bfloat162float(weight[i]);
            row_out[i] = __float2bfloat16_rn(xf * inv_rms * wf);
        }
    }
}
