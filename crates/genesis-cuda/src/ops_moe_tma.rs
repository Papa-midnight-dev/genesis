use crate::context::{CudaContext, CudaFunction, CudaModule, CudaStream};
use crate::cubins;
use crate::ffi::{
    CUtensorMap, CudaResult, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_SWIZZLE_64B,
};
use std::ffi::c_void;

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct TileDesc {
    pub expert: u16,
    pub m_tile: u16,
    pub n_tile: u16,
    pub pad: u16,
}

// Empirical RTX 5090 (450 W) Silicon Shootout Winner (beat 2-CTA/SM 128x128x64 by 1.80x-1.96x):
//   - NVFP4 w13: 1 CTA/SM, 128x128x128, 5 stages (90.1 KiB <= 99 KiB), SWIZZLE_64B, 0 spills (~972 TFLOP/s)
//   - NVFP4 w2:  1 CTA/SM, 128x256x128, 3 stages (81.0 KiB <= 99 KiB), SWIZZLE_64B, 0 spills (~1,034 TFLOP/s)
//   - MXFP8 w13/w2: 1 CTA/SM, 128x128x64, 5 stages (82.6 KiB <= 99 KiB), SWIZZLE_64B, 0 spills (~712 TFLOP/s)
pub const NVFP4_W13_SMEM_BYTES: u32 = 92_288; // 5 * (8192 + 8192 + 1024 + 1024) + 128
pub const NVFP4_W2_SMEM_BYTES: u32 = 83_072; // 3 * (8192 + 16384 + 1024 + 2048) + 128
pub const MXFP8_TMA_SMEM_BYTES: u32 = 84_608; // 5 * (8192 + 8192 + 256 + 256) + 128
pub const NVFP4_W13_BM16_SMEM_BYTES: u32 = 41_600; // 4 * (1024 + 8192 + 128 + 1024) + 128
pub const NVFP4_W2_BM16_SMEM_BYTES: u32 = 58_880; // 3 * (1024 + 16384 + 128 + 2048) + 128
pub const NVFP4_W13_BM32_SMEM_BYTES: u32 = 46_208; // 4 * (2048 + 8192 + 256 + 1024) + 128
pub const NVFP4_W2_BM32_SMEM_BYTES: u32 = 62_336; // 3 * (2048 + 16384 + 256 + 2048) + 128
pub const MXFP8_BM16_SMEM_BYTES: u32 = 38_144; // 4 * (1024 + 8192 + 32 + 256) + 128
pub const MXFP8_BM32_SMEM_BYTES: u32 = 42_368; // 4 * (2048 + 8192 + 64 + 256) + 128

pub struct MoePrefillTmaKernels {
    _module: CudaModule,
    probe_fn: CudaFunction,
    quant_nvfp4_fast_fn: CudaFunction,
    quant_scatter_nvfp4_fn: CudaFunction,
    quant_scatter_mxfp8_fn: CudaFunction,
    count_fn: CudaFunction,
    build_lpt_fn: CudaFunction,
    assign_slots_fn: CudaFunction,
    permute_nvfp4_fn: CudaFunction,
    permute_mxfp8_fn: CudaFunction,
    scatter_bf16_fn: CudaFunction,
    scatter_bf16_stripe_fn: CudaFunction,
    nvfp4_w13_fn: CudaFunction,
    nvfp4_w2_fn: CudaFunction,
    nvfp4_w2_stripe1_fn: CudaFunction,
    nvfp4_w2_stripe2_fn: CudaFunction,
    nvfp4_w13_bm16_fn: CudaFunction,
    nvfp4_w2_bm16_fn: CudaFunction,
    nvfp4_w13_bm32_fn: CudaFunction,
    nvfp4_w2_bm32_fn: CudaFunction,
    mxfp8_w13_fn: CudaFunction,
    mxfp8_w2_fn: CudaFunction,
    mxfp8_w13_bm16_fn: CudaFunction,
    mxfp8_w2_bm16_fn: CudaFunction,
    mxfp8_w13_bm32_fn: CudaFunction,
    mxfp8_w2_bm32_fn: CudaFunction,
    sm_count: u32,
}

impl MoePrefillTmaKernels {
    pub fn load(ctx: &CudaContext) -> CudaResult<Self> {
        let info = ctx.device_info()?;
        let module = ctx.load_module(cubins::MOE_PREFILL_TMA_CUBIN)?;

        let nvfp4_w13_fn = module.function("moe_tma_nvfp4_w13_swiglu_kernel")?;
        let nvfp4_w2_fn = module.function("moe_tma_nvfp4_w2_kernel")?;
        let nvfp4_w2_stripe1_fn = module.function("moe_tma_nvfp4_w2_stripe1_kernel")?;
        let nvfp4_w2_stripe2_fn = module.function("moe_tma_nvfp4_w2_stripe2_kernel")?;
        let nvfp4_w13_bm16_fn = module.function("moe_tma_nvfp4_w13_swiglu_bm16_kernel")?;
        let nvfp4_w2_bm16_fn = module.function("moe_tma_nvfp4_w2_bm16_kernel")?;
        let nvfp4_w13_bm32_fn = module.function("moe_tma_nvfp4_w13_swiglu_bm32_kernel")?;
        let nvfp4_w2_bm32_fn = module.function("moe_tma_nvfp4_w2_bm32_kernel")?;
        let mxfp8_w13_fn = module.function("moe_tma_mxfp8_w13_swiglu_kernel")?;
        let mxfp8_w2_fn = module.function("moe_tma_mxfp8_w2_kernel")?;
        let mxfp8_w13_bm16_fn = module.function("moe_tma_mxfp8_w13_swiglu_bm16_kernel")?;
        let mxfp8_w2_bm16_fn = module.function("moe_tma_mxfp8_w2_bm16_kernel")?;
        let mxfp8_w13_bm32_fn = module.function("moe_tma_mxfp8_w13_swiglu_bm32_kernel")?;
        let mxfp8_w2_bm32_fn = module.function("moe_tma_mxfp8_w2_bm32_kernel")?;

        nvfp4_w13_fn.set_max_dynamic_shared_memory_bytes(NVFP4_W13_SMEM_BYTES as i32)?;
        nvfp4_w2_fn.set_max_dynamic_shared_memory_bytes(NVFP4_W2_SMEM_BYTES as i32)?;
        nvfp4_w2_stripe1_fn.set_max_dynamic_shared_memory_bytes(NVFP4_W2_SMEM_BYTES as i32)?;
        nvfp4_w2_stripe2_fn.set_max_dynamic_shared_memory_bytes(NVFP4_W2_SMEM_BYTES as i32)?;
        nvfp4_w13_bm16_fn.set_max_dynamic_shared_memory_bytes(NVFP4_W13_BM16_SMEM_BYTES as i32)?;
        nvfp4_w2_bm16_fn.set_max_dynamic_shared_memory_bytes(NVFP4_W2_BM16_SMEM_BYTES as i32)?;
        nvfp4_w13_bm32_fn.set_max_dynamic_shared_memory_bytes(NVFP4_W13_BM32_SMEM_BYTES as i32)?;
        nvfp4_w2_bm32_fn.set_max_dynamic_shared_memory_bytes(NVFP4_W2_BM32_SMEM_BYTES as i32)?;
        mxfp8_w13_fn.set_max_dynamic_shared_memory_bytes(MXFP8_TMA_SMEM_BYTES as i32)?;
        mxfp8_w2_fn.set_max_dynamic_shared_memory_bytes(MXFP8_TMA_SMEM_BYTES as i32)?;
        mxfp8_w13_bm16_fn.set_max_dynamic_shared_memory_bytes(MXFP8_BM16_SMEM_BYTES as i32)?;
        mxfp8_w2_bm16_fn.set_max_dynamic_shared_memory_bytes(MXFP8_BM16_SMEM_BYTES as i32)?;
        mxfp8_w13_bm32_fn.set_max_dynamic_shared_memory_bytes(MXFP8_BM32_SMEM_BYTES as i32)?;
        mxfp8_w2_bm32_fn.set_max_dynamic_shared_memory_bytes(MXFP8_BM32_SMEM_BYTES as i32)?;

        Ok(Self {
            probe_fn: module.function("tma_swizzle_probe_kernel")?,
            quant_nvfp4_fast_fn: module.function("moe_prefill_quantize_bf16_to_nvfp4_fast_kernel")?,
            quant_scatter_nvfp4_fn: module.function("moe_prefill_quantize_scatter_nvfp4_kernel")?,
            quant_scatter_mxfp8_fn: module.function("moe_prefill_quantize_scatter_mxfp8_kernel")?,
            count_fn: module.function("moe_prefill_count_experts_kernel")?,
            build_lpt_fn: module.function("moe_prefill_build_lpt_plan_kernel")?,
            assign_slots_fn: module.function("moe_prefill_assign_slots_kernel")?,
            permute_nvfp4_fn: module.function("moe_prefill_permute_nvfp4_kernel")?,
            permute_mxfp8_fn: module.function("moe_prefill_permute_mxfp8_kernel")?,
            scatter_bf16_fn: module.function("moe_prefill_scatter_bf16_kernel")?,
            scatter_bf16_stripe_fn: module.function("moe_prefill_scatter_bf16_stripe_kernel")?,
            nvfp4_w13_fn,
            nvfp4_w2_fn,
            nvfp4_w2_stripe1_fn,
            nvfp4_w2_stripe2_fn,
            nvfp4_w13_bm16_fn,
            nvfp4_w2_bm16_fn,
            nvfp4_w13_bm32_fn,
            nvfp4_w2_bm32_fn,
            mxfp8_w13_fn,
            mxfp8_w2_fn,
            mxfp8_w13_bm16_fn,
            mxfp8_w2_bm16_fn,
            mxfp8_w13_bm32_fn,
            mxfp8_w2_bm32_fn,
            sm_count: info.sm_count as u32,
            _module: module,
        })
    }

    pub fn sm_count(&self) -> u32 {
        self.sm_count
    }

    #[allow(clippy::too_many_arguments)]
    pub fn quantize_bf16_to_nvfp4_fast(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        q_out_ptr: u64,
        s_out_ptr: u64,
        gs_out_ptr: u64,
        m: usize,
        k: usize,
    ) -> CudaResult<()> {
        let mut x = x_ptr;
        let mut q = q_out_ptr;
        let mut s = s_out_ptr;
        let mut g = gs_out_ptr;
        let mut mi = m as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 6] = [
            &mut x as *mut _ as *mut c_void,
            &mut q as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut g as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        let threads = ((k / 16).div_ceil(32) * 32).max(32) as u32;
        unsafe {
            self.quant_nvfp4_fast_fn
                .launch((m as u32, 1, 1), (threads, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn quantize_scatter_nvfp4(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        tok_to_sorted_ptr: u64,
        perm_q_ptr: u64,
        perm_s_ptr: u64,
        perm_gs_ptr: u64,
        m: usize,
        k: usize,
    ) -> CudaResult<()> {
        let mut x = x_ptr;
        let mut t2s = tok_to_sorted_ptr;
        let mut q = perm_q_ptr;
        let mut s = perm_s_ptr;
        let mut g = perm_gs_ptr;
        let mut mi = m as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 7] = [
            &mut x as *mut _ as *mut c_void,
            &mut t2s as *mut _ as *mut c_void,
            &mut q as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut g as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        let threads = ((k / 16).div_ceil(32) * 32).max(32) as u32;
        unsafe {
            self.quant_scatter_nvfp4_fn
                .launch((m as u32, 1, 1), (threads, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn quantize_scatter_mxfp8(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        tok_to_sorted_ptr: u64,
        perm_q_ptr: u64,
        perm_s_ptr: u64,
        m: usize,
        k: usize,
    ) -> CudaResult<()> {
        let mut x = x_ptr;
        let mut t2s = tok_to_sorted_ptr;
        let mut q = perm_q_ptr;
        let mut s = perm_s_ptr;
        let mut mi = m as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 6] = [
            &mut x as *mut _ as *mut c_void,
            &mut t2s as *mut _ as *mut c_void,
            &mut q as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        let threads = (((k / 32) * 4).div_ceil(32) * 32).max(32) as u32;
        unsafe {
            self.quant_scatter_mxfp8_fn
                .launch((m as u32, 1, 1), (threads, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn tma_swizzle_probe(
        &self,
        stream: &CudaStream,
        mut tmap_32b: CUtensorMap,
        mut tmap_64b: CUtensorMap,
        out_32b_ptr: u64,
        out_64b_ptr: u64,
    ) -> CudaResult<()> {
        let mut o32 = out_32b_ptr;
        let mut o64 = out_64b_ptr;
        let mut params: [*mut c_void; 4] = [
            &mut tmap_32b as *mut _ as *mut c_void,
            &mut tmap_64b as *mut _ as *mut c_void,
            &mut o32 as *mut _ as *mut c_void,
            &mut o64 as *mut _ as *mut c_void,
        ];
        unsafe { self.probe_fn.launch((1, 1, 1), (32, 1, 1), 0, stream, &mut params) }
    }

    pub fn encode_a_tmap_nvfp4(
        ctx: &CudaContext,
        a_q_ptr: u64,
        m_cap: usize,
        k_bytes: usize,
    ) -> CudaResult<CUtensorMap> {
        Self::encode_a_tmap_nvfp4_bm(ctx, a_q_ptr, m_cap, k_bytes, 128)
    }

    pub fn encode_a_tmap_nvfp4_bm(
        ctx: &CudaContext,
        a_q_ptr: u64,
        m_cap: usize,
        k_bytes: usize,
        bm: u32,
    ) -> CudaResult<CUtensorMap> {
        ctx.encode_tma_2d_u8(
            a_q_ptr,
            k_bytes as u64,
            m_cap as u64,
            k_bytes as u64,
            64,
            bm,
            CU_TENSOR_MAP_SWIZZLE_64B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        )
    }

    pub fn encode_b_tmap_nvfp4(
        ctx: &CudaContext,
        b_q_ptr: u64,
        num_experts: usize,
        n: usize,
        k_bytes: usize,
        is_w13: bool,
    ) -> CudaResult<CUtensorMap> {
        let box_n = if is_w13 { 128u32 } else { 256u32 };
        ctx.encode_tma_3d_u8(
            b_q_ptr,
            k_bytes as u64,
            n as u64,
            num_experts as u64,
            k_bytes as u64,
            (n * k_bytes) as u64,
            64,
            box_n,
            1,
            CU_TENSOR_MAP_SWIZZLE_64B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        )
    }

    pub fn encode_a_tmap_mxfp8(
        ctx: &CudaContext,
        a_q_ptr: u64,
        m_cap: usize,
        k: usize,
    ) -> CudaResult<CUtensorMap> {
        Self::encode_a_tmap_mxfp8_bm(ctx, a_q_ptr, m_cap, k, 128)
    }

    pub fn encode_a_tmap_mxfp8_bm(
        ctx: &CudaContext,
        a_q_ptr: u64,
        m_cap: usize,
        k: usize,
        bm: u32,
    ) -> CudaResult<CUtensorMap> {
        ctx.encode_tma_2d_u8(
            a_q_ptr,
            k as u64,
            m_cap as u64,
            k as u64,
            64,
            bm,
            CU_TENSOR_MAP_SWIZZLE_64B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        )
    }

    pub fn encode_b_tmap_mxfp8(
        ctx: &CudaContext,
        b_q_ptr: u64,
        num_experts: usize,
        n: usize,
        k: usize,
    ) -> CudaResult<CUtensorMap> {
        ctx.encode_tma_3d_u8(
            b_q_ptr,
            k as u64,
            n as u64,
            num_experts as u64,
            k as u64,
            (n * k) as u64,
            64,
            128,
            1,
            CU_TENSOR_MAP_SWIZZLE_64B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn count_and_build_lpt_plan(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        topk_idx_ptr: u64,
        expert_counts_ptr: u64,
        expert_offsets_ptr: u64,
        expert_cursors_ptr: u64,
        expert_ends_ptr: u64,
        w13_tiles_ptr: u64,
        w2_tiles_ptr: u64,
        tile_meta_ptr: u64,
        sorted_tok_ids_ptr: u64,
        tok_to_sorted_ptr: u64,
        num_tokens: usize,
        e_begin: usize,
        num_e: usize,
        bm: usize,
        n_tiles_w13: usize,
        n_tiles_w2: usize,
    ) -> CudaResult<()> {
        let total_entries = num_tokens * 8;
        ctx.memset_zero_async(stream, expert_counts_ptr, num_e * 4)?;

        {
            let mut ti = topk_idx_ptr;
            let mut ec = expert_counts_ptr;
            let mut te = total_entries as i32;
            let mut eb = e_begin as i32;
            let mut ne = num_e as i32;
            let mut params: [*mut c_void; 5] = [
                &mut ti as *mut _ as *mut c_void,
                &mut ec as *mut _ as *mut c_void,
                &mut te as *mut _ as *mut c_void,
                &mut eb as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
            ];
            let gx = total_entries.div_ceil(1024).clamp(1, self.sm_count as usize) as u32;
            unsafe {
                self.count_fn
                    .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut params)?;
            }
        }

        {
            let mut ec = expert_counts_ptr;
            let mut eo = expert_offsets_ptr;
            let mut ecu = expert_cursors_ptr;
            let mut ee = expert_ends_ptr;
            let mut wt13 = w13_tiles_ptr;
            let mut wt2 = w2_tiles_ptr;
            let mut tm = tile_meta_ptr;
            let mut ne = num_e as i32;
            let mut bmi = bm as i32;
            let mut nt13 = n_tiles_w13 as i32;
            let mut nt2 = n_tiles_w2 as i32;
            let mut params: [*mut c_void; 11] = [
                &mut ec as *mut _ as *mut c_void,
                &mut eo as *mut _ as *mut c_void,
                &mut ecu as *mut _ as *mut c_void,
                &mut ee as *mut _ as *mut c_void,
                &mut wt13 as *mut _ as *mut c_void,
                &mut wt2 as *mut _ as *mut c_void,
                &mut tm as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
                &mut bmi as *mut _ as *mut c_void,
                &mut nt13 as *mut _ as *mut c_void,
                &mut nt2 as *mut _ as *mut c_void,
            ];
            unsafe {
                self.build_lpt_fn
                    .launch((1, 1, 1), (128, 1, 1), 0, stream, &mut params)?;
            }
        }

        {
            let mut ti = topk_idx_ptr;
            let mut ecu = expert_cursors_ptr;
            let mut st = sorted_tok_ids_ptr;
            let mut ts = tok_to_sorted_ptr;
            let mut te = total_entries as i32;
            let mut eb = e_begin as i32;
            let mut ne = num_e as i32;
            let mut params: [*mut c_void; 7] = [
                &mut ti as *mut _ as *mut c_void,
                &mut ecu as *mut _ as *mut c_void,
                &mut st as *mut _ as *mut c_void,
                &mut ts as *mut _ as *mut c_void,
                &mut te as *mut _ as *mut c_void,
                &mut eb as *mut _ as *mut c_void,
                &mut ne as *mut _ as *mut c_void,
            ];
            let gx = total_entries.div_ceil(1024).clamp(1, self.sm_count as usize) as u32;
            unsafe {
                self.assign_slots_fn
                    .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut params)?;
            }
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn permute_nvfp4(
        &self,
        stream: &CudaStream,
        x_q_ptr: u64,
        x_s_ptr: u64,
        x_gs_ptr: u64,
        tok_to_sorted_ptr: u64,
        perm_q_ptr: u64,
        perm_s_ptr: u64,
        perm_gs_ptr: u64,
        num_tokens: usize,
        k_bytes: usize,
        k_blocks: usize,
    ) -> CudaResult<()> {
        let total_entries = num_tokens * 8;
        let mut xq = x_q_ptr;
        let mut xs = x_s_ptr;
        let mut xgs = x_gs_ptr;
        let mut ts = tok_to_sorted_ptr;
        let mut pq = perm_q_ptr;
        let mut ps = perm_s_ptr;
        let mut pgs = perm_gs_ptr;
        let mut te = total_entries as i32;
        let mut kb = k_bytes as i32;
        let mut kbl = k_blocks as i32;
        let mut params: [*mut c_void; 10] = [
            &mut xq as *mut _ as *mut c_void,
            &mut xs as *mut _ as *mut c_void,
            &mut xgs as *mut _ as *mut c_void,
            &mut ts as *mut _ as *mut c_void,
            &mut pq as *mut _ as *mut c_void,
            &mut ps as *mut _ as *mut c_void,
            &mut pgs as *mut _ as *mut c_void,
            &mut te as *mut _ as *mut c_void,
            &mut kb as *mut _ as *mut c_void,
            &mut kbl as *mut _ as *mut c_void,
        ];
        let gx = total_entries.div_ceil(8) as u32;
        unsafe {
            self.permute_nvfp4_fn
                .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn permute_mxfp8(
        &self,
        stream: &CudaStream,
        x_q_ptr: u64,
        x_s_ptr: u64,
        tok_to_sorted_ptr: u64,
        perm_q_ptr: u64,
        perm_s_ptr: u64,
        num_tokens: usize,
        k_bytes: usize,
        k_blocks: usize,
    ) -> CudaResult<()> {
        let total_entries = num_tokens * 8;
        let mut xq = x_q_ptr;
        let mut xs = x_s_ptr;
        let mut ts = tok_to_sorted_ptr;
        let mut pq = perm_q_ptr;
        let mut ps = perm_s_ptr;
        let mut te = total_entries as i32;
        let mut kb = k_bytes as i32;
        let mut kbl = k_blocks as i32;
        let mut params: [*mut c_void; 8] = [
            &mut xq as *mut _ as *mut c_void,
            &mut xs as *mut _ as *mut c_void,
            &mut ts as *mut _ as *mut c_void,
            &mut pq as *mut _ as *mut c_void,
            &mut ps as *mut _ as *mut c_void,
            &mut te as *mut _ as *mut c_void,
            &mut kb as *mut _ as *mut c_void,
            &mut kbl as *mut _ as *mut c_void,
        ];
        let gx = total_entries.div_ceil(8) as u32;
        unsafe {
            self.permute_mxfp8_fn
                .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn scatter_bf16(
        &self,
        stream: &CudaStream,
        sorted_w2_ptr: u64,
        tok_to_sorted_ptr: u64,
        topk_w_ptr: u64,
        out_bf16_ptr: u64,
        accum_f32_ptr: u64,
        num_tokens: usize,
        hidden_size: usize,
        mode: i32,
    ) -> CudaResult<()> {
        let mut sw2 = sorted_w2_ptr;
        let mut ts = tok_to_sorted_ptr;
        let mut tw = topk_w_ptr;
        let mut ob = out_bf16_ptr;
        let mut af = accum_f32_ptr;
        let mut nt = num_tokens as i32;
        let mut hs = hidden_size as i32;
        let mut m = mode;
        let mut params: [*mut c_void; 8] = [
            &mut sw2 as *mut _ as *mut c_void,
            &mut ts as *mut _ as *mut c_void,
            &mut tw as *mut _ as *mut c_void,
            &mut ob as *mut _ as *mut c_void,
            &mut af as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
        ];
        debug_assert_eq!(hidden_size & 7, 0);
        let gx = (hidden_size / 8).div_ceil(288) as u32;
        unsafe {
            self.scatter_bf16_fn
                .launch((gx, num_tokens as u32, 1), (288, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn scatter_bf16_stripe(
        &self,
        stream: &CudaStream,
        sorted_w2_stripe_ptr: u64,
        tok_to_sorted_ptr: u64,
        topk_w_ptr: u64,
        out_bf16_ptr: u64,
        num_tokens: usize,
        hidden_size: usize,
        col_off: usize,
        stripe_n: usize,
    ) -> CudaResult<()> {
        let mut sw2 = sorted_w2_stripe_ptr;
        let mut ts = tok_to_sorted_ptr;
        let mut tw = topk_w_ptr;
        let mut ob = out_bf16_ptr;
        let mut nt = num_tokens as i32;
        let mut hs = hidden_size as i32;
        let mut co = col_off as i32;
        let mut sn = stripe_n as i32;
        let mut params: [*mut c_void; 8] = [
            &mut sw2 as *mut _ as *mut c_void,
            &mut ts as *mut _ as *mut c_void,
            &mut tw as *mut _ as *mut c_void,
            &mut ob as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
            &mut co as *mut _ as *mut c_void,
            &mut sn as *mut _ as *mut c_void,
        ];
        let gx = num_tokens.div_ceil(4) as u32;
        unsafe {
            self.scatter_bf16_stripe_fn
                .launch((gx, 1, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_nvfp4_w13_swiglu(
        &self,
        stream: &CudaStream,
        mut tmap_a: CUtensorMap,
        mut tmap_b: CUtensorMap,
        a_s_ptr: u64,
        a_gs_ptr: u64,
        b_bases_ptr: u64,
        b_offs_ptr: u64,
        b_gs_ptr: u64,
        expert_offsets_ptr: u64,
        expert_ends_ptr: u64,
        tile_queue_ptr: u64,
        tile_meta_ptr: u64,
        mid_q_ptr: u64,
        mid_s_ptr: u64,
        e_begin: usize,
        n: usize,
        k: usize,
    ) -> CudaResult<()> {
        let mut as_p = a_s_ptr;
        let mut ags_p = a_gs_ptr;
        let mut bb_p = b_bases_ptr;
        let mut bo_p = b_offs_ptr;
        let mut bgs_p = b_gs_ptr;
        let mut eo_p = expert_offsets_ptr;
        let mut ee_p = expert_ends_ptr;
        let mut tq_p = tile_queue_ptr;
        let mut tm_p = tile_meta_ptr;
        let mut mq_p = mid_q_ptr;
        let mut ms_p = mid_s_ptr;
        let mut eb = e_begin as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 16] = [
            &mut tmap_a as *mut _ as *mut c_void,
            &mut tmap_b as *mut _ as *mut c_void,
            &mut as_p as *mut _ as *mut c_void,
            &mut ags_p as *mut _ as *mut c_void,
            &mut bb_p as *mut _ as *mut c_void,
            &mut bo_p as *mut _ as *mut c_void,
            &mut bgs_p as *mut _ as *mut c_void,
            &mut eo_p as *mut _ as *mut c_void,
            &mut ee_p as *mut _ as *mut c_void,
            &mut tq_p as *mut _ as *mut c_void,
            &mut tm_p as *mut _ as *mut c_void,
            &mut mq_p as *mut _ as *mut c_void,
            &mut ms_p as *mut _ as *mut c_void,
            &mut eb as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        // Primary kernel w13 MUST use normal launch (strictly waits for permute_nvfp4!)
        // and emits griddepcontrol.launch_dependents at end of epilogue for w2!
        unsafe {
            self.nvfp4_w13_fn.launch(
                (self.sm_count, 1, 1),
                (288, 1, 1),
                NVFP4_W13_SMEM_BYTES,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_nvfp4_w2(
        &self,
        stream: &CudaStream,
        mut tmap_a: CUtensorMap,
        mut tmap_b: CUtensorMap,
        a_s_ptr: u64,
        b_bases_ptr: u64,
        b_offs_ptr: u64,
        b_gs_ptr: u64,
        expert_offsets_ptr: u64,
        expert_ends_ptr: u64,
        tile_queue_ptr: u64,
        tile_meta_ptr: u64,
        out_bf16_ptr: u64,
        e_begin: usize,
        n: usize,
        k: usize,
    ) -> CudaResult<()> {
        let mut as_p = a_s_ptr;
        let mut bb_p = b_bases_ptr;
        let mut bo_p = b_offs_ptr;
        let mut bgs_p = b_gs_ptr;
        let mut eo_p = expert_offsets_ptr;
        let mut ee_p = expert_ends_ptr;
        let mut tq_p = tile_queue_ptr;
        let mut tm_p = tile_meta_ptr;
        let mut ob_p = out_bf16_ptr;
        let mut eb = e_begin as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 14] = [
            &mut tmap_a as *mut _ as *mut c_void,
            &mut tmap_b as *mut _ as *mut c_void,
            &mut as_p as *mut _ as *mut c_void,
            &mut bb_p as *mut _ as *mut c_void,
            &mut bo_p as *mut _ as *mut c_void,
            &mut bgs_p as *mut _ as *mut c_void,
            &mut eo_p as *mut _ as *mut c_void,
            &mut ee_p as *mut _ as *mut c_void,
            &mut tq_p as *mut _ as *mut c_void,
            &mut tm_p as *mut _ as *mut c_void,
            &mut ob_p as *mut _ as *mut c_void,
            &mut eb as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        unsafe {
            self.nvfp4_w2_fn.launch(
                (self.sm_count, 1, 1),
                (288, 1, 1),
                NVFP4_W2_SMEM_BYTES,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_nvfp4_w2_stripe(
        &self,
        stream: &CudaStream,
        mut tmap_a: CUtensorMap,
        mut tmap_b: CUtensorMap,
        a_s_ptr: u64,
        b_bases_ptr: u64,
        b_offs_ptr: u64,
        b_gs_ptr: u64,
        expert_offsets_ptr: u64,
        expert_ends_ptr: u64,
        tile_queue_ptr: u64,
        tile_meta_ptr: u64,
        out_bf16_stripe_ptr: u64,
        e_begin: usize,
        n: usize,
        k: usize,
        stripe_nt_off: usize,
        stripe_nt_cnt: usize,
    ) -> CudaResult<()> {
        let mut as_p = a_s_ptr;
        let mut bb_p = b_bases_ptr;
        let mut bo_p = b_offs_ptr;
        let mut bgs_p = b_gs_ptr;
        let mut eo_p = expert_offsets_ptr;
        let mut ee_p = expert_ends_ptr;
        let mut tq_p = tile_queue_ptr;
        let mut tm_p = tile_meta_ptr;
        let mut ob_p = out_bf16_stripe_ptr;
        let mut eb = e_begin as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut s_off = stripe_nt_off as i32;
        let mut params: [*mut c_void; 15] = [
            &mut tmap_a as *mut _ as *mut c_void,
            &mut tmap_b as *mut _ as *mut c_void,
            &mut as_p as *mut _ as *mut c_void,
            &mut bb_p as *mut _ as *mut c_void,
            &mut bo_p as *mut _ as *mut c_void,
            &mut bgs_p as *mut _ as *mut c_void,
            &mut eo_p as *mut _ as *mut c_void,
            &mut ee_p as *mut _ as *mut c_void,
            &mut tq_p as *mut _ as *mut c_void,
            &mut tm_p as *mut _ as *mut c_void,
            &mut ob_p as *mut _ as *mut c_void,
            &mut eb as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
            &mut s_off as *mut _ as *mut c_void,
        ];
        let f = if stripe_nt_cnt == 2 {
            &self.nvfp4_w2_stripe2_fn
        } else {
            &self.nvfp4_w2_stripe1_fn
        };
        unsafe {
            f.launch(
                (self.sm_count, 1, 1),
                (288, 1, 1),
                NVFP4_W2_SMEM_BYTES,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_mxfp8_w13_swiglu(
        &self,
        stream: &CudaStream,
        mut tmap_a: CUtensorMap,
        mut tmap_b: CUtensorMap,
        a_s_ptr: u64,
        b_s_ptr: u64,
        expert_offsets_ptr: u64,
        expert_ends_ptr: u64,
        tile_queue_ptr: u64,
        tile_meta_ptr: u64,
        mid_q_ptr: u64,
        mid_s_ptr: u64,
        e_begin: usize,
        n: usize,
        k: usize,
    ) -> CudaResult<()> {
        let mut as_p = a_s_ptr;
        let mut bs_p = b_s_ptr;
        let mut eo_p = expert_offsets_ptr;
        let mut ee_p = expert_ends_ptr;
        let mut tq_p = tile_queue_ptr;
        let mut tm_p = tile_meta_ptr;
        let mut mq_p = mid_q_ptr;
        let mut ms_p = mid_s_ptr;
        let mut eb = e_begin as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 13] = [
            &mut tmap_a as *mut _ as *mut c_void,
            &mut tmap_b as *mut _ as *mut c_void,
            &mut as_p as *mut _ as *mut c_void,
            &mut bs_p as *mut _ as *mut c_void,
            &mut eo_p as *mut _ as *mut c_void,
            &mut ee_p as *mut _ as *mut c_void,
            &mut tq_p as *mut _ as *mut c_void,
            &mut tm_p as *mut _ as *mut c_void,
            &mut mq_p as *mut _ as *mut c_void,
            &mut ms_p as *mut _ as *mut c_void,
            &mut eb as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        // Primary kernel w13 MUST use normal launch (strictly waits for permute_mxfp8!)
        unsafe {
            self.mxfp8_w13_fn.launch(
                (self.sm_count, 1, 1),
                (288, 1, 1),
                MXFP8_TMA_SMEM_BYTES,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_mxfp8_w2(
        &self,
        stream: &CudaStream,
        mut tmap_a: CUtensorMap,
        mut tmap_b: CUtensorMap,
        a_s_ptr: u64,
        b_s_ptr: u64,
        expert_offsets_ptr: u64,
        expert_ends_ptr: u64,
        tile_queue_ptr: u64,
        tile_meta_ptr: u64,
        out_bf16_ptr: u64,
        e_begin: usize,
        n: usize,
        k: usize,
    ) -> CudaResult<()> {
        let mut as_p = a_s_ptr;
        let mut bs_p = b_s_ptr;
        let mut eo_p = expert_offsets_ptr;
        let mut ee_p = expert_ends_ptr;
        let mut tq_p = tile_queue_ptr;
        let mut tm_p = tile_meta_ptr;
        let mut ob_p = out_bf16_ptr;
        let mut eb = e_begin as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 12] = [
            &mut tmap_a as *mut _ as *mut c_void,
            &mut tmap_b as *mut _ as *mut c_void,
            &mut as_p as *mut _ as *mut c_void,
            &mut bs_p as *mut _ as *mut c_void,
            &mut eo_p as *mut _ as *mut c_void,
            &mut ee_p as *mut _ as *mut c_void,
            &mut tq_p as *mut _ as *mut c_void,
            &mut tm_p as *mut _ as *mut c_void,
            &mut ob_p as *mut _ as *mut c_void,
            &mut eb as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        unsafe {
            self.mxfp8_w2_fn.launch(
                (self.sm_count, 1, 1),
                (288, 1, 1),
                MXFP8_TMA_SMEM_BYTES,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_nvfp4_w13_swiglu_bm(
        &self,
        stream: &CudaStream,
        mut tmap_a: CUtensorMap,
        mut tmap_b: CUtensorMap,
        a_s_ptr: u64,
        a_gs_ptr: u64,
        b_bases_ptr: u64,
        b_offs_ptr: u64,
        b_gs_ptr: u64,
        expert_offsets_ptr: u64,
        expert_ends_ptr: u64,
        tile_queue_ptr: u64,
        tile_meta_ptr: u64,
        mid_q_ptr: u64,
        mid_s_ptr: u64,
        e_begin: usize,
        n: usize,
        k: usize,
        bm: usize,
    ) -> CudaResult<()> {
        if bm == 128 {
            return self.launch_nvfp4_w13_swiglu(
                stream, tmap_a, tmap_b, a_s_ptr, a_gs_ptr, b_bases_ptr, b_offs_ptr, b_gs_ptr,
                expert_offsets_ptr, expert_ends_ptr, tile_queue_ptr, tile_meta_ptr, mid_q_ptr, mid_s_ptr,
                e_begin, n, k,
            );
        }
        let mut as_p = a_s_ptr; let mut ags_p = a_gs_ptr;
        let mut bb_p = b_bases_ptr; let mut bo_p = b_offs_ptr; let mut bgs_p = b_gs_ptr;
        let mut eo_p = expert_offsets_ptr; let mut ee_p = expert_ends_ptr;
        let mut tq_p = tile_queue_ptr; let mut tm_p = tile_meta_ptr;
        let mut mq_p = mid_q_ptr; let mut ms_p = mid_s_ptr;
        let mut eb = e_begin as i32; let mut ni = n as i32; let mut ki = k as i32;
        let mut params: [*mut c_void; 16] = [
            &mut tmap_a as *mut _ as *mut c_void, &mut tmap_b as *mut _ as *mut c_void,
            &mut as_p as *mut _ as *mut c_void, &mut ags_p as *mut _ as *mut c_void,
            &mut bb_p as *mut _ as *mut c_void, &mut bo_p as *mut _ as *mut c_void,
            &mut bgs_p as *mut _ as *mut c_void, &mut eo_p as *mut _ as *mut c_void,
            &mut ee_p as *mut _ as *mut c_void, &mut tq_p as *mut _ as *mut c_void,
            &mut tm_p as *mut _ as *mut c_void, &mut mq_p as *mut _ as *mut c_void,
            &mut ms_p as *mut _ as *mut c_void, &mut eb as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void, &mut ki as *mut _ as *mut c_void,
        ];
        let (f, smem) = if bm == 16 {
            (&self.nvfp4_w13_bm16_fn, NVFP4_W13_BM16_SMEM_BYTES)
        } else {
            (&self.nvfp4_w13_bm32_fn, NVFP4_W13_BM32_SMEM_BYTES)
        };
        unsafe { f.launch((self.sm_count * 2, 1, 1), (160, 1, 1), smem, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_nvfp4_w2_bm(
        &self,
        stream: &CudaStream,
        mut tmap_a: CUtensorMap,
        mut tmap_b: CUtensorMap,
        a_s_ptr: u64,
        b_bases_ptr: u64,
        b_offs_ptr: u64,
        b_gs_ptr: u64,
        expert_offsets_ptr: u64,
        expert_ends_ptr: u64,
        tile_queue_ptr: u64,
        tile_meta_ptr: u64,
        out_bf16_ptr: u64,
        e_begin: usize,
        n: usize,
        k: usize,
        bm: usize,
    ) -> CudaResult<()> {
        if bm == 128 {
            return self.launch_nvfp4_w2(
                stream, tmap_a, tmap_b, a_s_ptr, b_bases_ptr, b_offs_ptr, b_gs_ptr,
                expert_offsets_ptr, expert_ends_ptr, tile_queue_ptr, tile_meta_ptr, out_bf16_ptr,
                e_begin, n, k,
            );
        }
        let mut as_p = a_s_ptr;
        let mut bb_p = b_bases_ptr; let mut bo_p = b_offs_ptr; let mut bgs_p = b_gs_ptr;
        let mut eo_p = expert_offsets_ptr; let mut ee_p = expert_ends_ptr;
        let mut tq_p = tile_queue_ptr; let mut tm_p = tile_meta_ptr;
        let mut ob_p = out_bf16_ptr;
        let mut eb = e_begin as i32; let mut ni = n as i32; let mut ki = k as i32;
        let mut params: [*mut c_void; 14] = [
            &mut tmap_a as *mut _ as *mut c_void, &mut tmap_b as *mut _ as *mut c_void,
            &mut as_p as *mut _ as *mut c_void, &mut bb_p as *mut _ as *mut c_void,
            &mut bo_p as *mut _ as *mut c_void, &mut bgs_p as *mut _ as *mut c_void,
            &mut eo_p as *mut _ as *mut c_void, &mut ee_p as *mut _ as *mut c_void,
            &mut tq_p as *mut _ as *mut c_void, &mut tm_p as *mut _ as *mut c_void,
            &mut ob_p as *mut _ as *mut c_void, &mut eb as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void, &mut ki as *mut _ as *mut c_void,
        ];
        let (f, smem) = if bm == 16 {
            (&self.nvfp4_w2_bm16_fn, NVFP4_W2_BM16_SMEM_BYTES)
        } else {
            (&self.nvfp4_w2_bm32_fn, NVFP4_W2_BM32_SMEM_BYTES)
        };
        unsafe { f.launch((self.sm_count, 1, 1), (160, 1, 1), smem, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_mxfp8_w13_swiglu_bm(
        &self,
        stream: &CudaStream,
        mut tmap_a: CUtensorMap,
        mut tmap_b: CUtensorMap,
        a_s_ptr: u64,
        b_s_ptr: u64,
        expert_offsets_ptr: u64,
        expert_ends_ptr: u64,
        tile_queue_ptr: u64,
        tile_meta_ptr: u64,
        mid_q_ptr: u64,
        mid_s_ptr: u64,
        e_begin: usize,
        n: usize,
        k: usize,
        bm: usize,
    ) -> CudaResult<()> {
        if bm == 128 {
            return self.launch_mxfp8_w13_swiglu(
                stream, tmap_a, tmap_b, a_s_ptr, b_s_ptr,
                expert_offsets_ptr, expert_ends_ptr, tile_queue_ptr, tile_meta_ptr, mid_q_ptr, mid_s_ptr,
                e_begin, n, k,
            );
        }
        let mut as_p = a_s_ptr; let mut bs_p = b_s_ptr;
        let mut eo_p = expert_offsets_ptr; let mut ee_p = expert_ends_ptr;
        let mut tq_p = tile_queue_ptr; let mut tm_p = tile_meta_ptr;
        let mut mq_p = mid_q_ptr; let mut ms_p = mid_s_ptr;
        let mut eb = e_begin as i32; let mut ni = n as i32; let mut ki = k as i32;
        let mut params: [*mut c_void; 13] = [
            &mut tmap_a as *mut _ as *mut c_void, &mut tmap_b as *mut _ as *mut c_void,
            &mut as_p as *mut _ as *mut c_void, &mut bs_p as *mut _ as *mut c_void,
            &mut eo_p as *mut _ as *mut c_void, &mut ee_p as *mut _ as *mut c_void,
            &mut tq_p as *mut _ as *mut c_void, &mut tm_p as *mut _ as *mut c_void,
            &mut mq_p as *mut _ as *mut c_void, &mut ms_p as *mut _ as *mut c_void,
            &mut eb as *mut _ as *mut c_void, &mut ni as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        let (f, smem) = if bm == 16 {
            (&self.mxfp8_w13_bm16_fn, MXFP8_BM16_SMEM_BYTES)
        } else {
            (&self.mxfp8_w13_bm32_fn, MXFP8_BM32_SMEM_BYTES)
        };
        unsafe { f.launch((self.sm_count * 2, 1, 1), (96, 1, 1), smem, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_mxfp8_w2_bm(
        &self,
        stream: &CudaStream,
        mut tmap_a: CUtensorMap,
        mut tmap_b: CUtensorMap,
        a_s_ptr: u64,
        b_s_ptr: u64,
        expert_offsets_ptr: u64,
        expert_ends_ptr: u64,
        tile_queue_ptr: u64,
        tile_meta_ptr: u64,
        out_bf16_ptr: u64,
        e_begin: usize,
        n: usize,
        k: usize,
        bm: usize,
    ) -> CudaResult<()> {
        if bm == 128 {
            return self.launch_mxfp8_w2(
                stream, tmap_a, tmap_b, a_s_ptr, b_s_ptr,
                expert_offsets_ptr, expert_ends_ptr, tile_queue_ptr, tile_meta_ptr, out_bf16_ptr,
                e_begin, n, k,
            );
        }
        let mut as_p = a_s_ptr; let mut bs_p = b_s_ptr;
        let mut eo_p = expert_offsets_ptr; let mut ee_p = expert_ends_ptr;
        let mut tq_p = tile_queue_ptr; let mut tm_p = tile_meta_ptr;
        let mut ob_p = out_bf16_ptr;
        let mut eb = e_begin as i32; let mut ni = n as i32; let mut ki = k as i32;
        let mut params: [*mut c_void; 12] = [
            &mut tmap_a as *mut _ as *mut c_void, &mut tmap_b as *mut _ as *mut c_void,
            &mut as_p as *mut _ as *mut c_void, &mut bs_p as *mut _ as *mut c_void,
            &mut eo_p as *mut _ as *mut c_void, &mut ee_p as *mut _ as *mut c_void,
            &mut tq_p as *mut _ as *mut c_void, &mut tm_p as *mut _ as *mut c_void,
            &mut ob_p as *mut _ as *mut c_void, &mut eb as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void, &mut ki as *mut _ as *mut c_void,
        ];
        let (f, smem) = if bm == 16 {
            (&self.mxfp8_w2_bm16_fn, MXFP8_BM16_SMEM_BYTES)
        } else {
            (&self.mxfp8_w2_bm32_fn, MXFP8_BM32_SMEM_BYTES)
        };
        unsafe { f.launch((self.sm_count * 2, 1, 1), (96, 1, 1), smem, stream, &mut params) }
    }
}
