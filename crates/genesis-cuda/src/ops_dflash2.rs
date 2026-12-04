use crate::context::{CudaContext, CudaFunction, CudaModule, CudaStream};
use crate::cubins;
use crate::ffi::CudaResult;
use std::ffi::c_void;

/// Device-side sampling parameters for CUDA-Graphed GPU Nucleus + Gumbel-Max CRN sampling.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SampleControlBlock {
    pub seed: u64,
    pub temperature: f32,
    pub top_p: f32,
}

/// Per-stream DFlash 2 GPU KV slot descriptor for zero-copy batched C=2..4 drafting.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DFlash2MsSlotDesc {
    pub k_buf: u64,
    pub v_buf: u64,
    pub base_pos: i32,
    pub start_pos: i32,
    pub num_tokens: i32,
    pub _pad: i32,
}

/// Per-token scatter target for zero-copy batched C=2..4 DFlash 2 KV tap updates.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DFlash2MsTapWriteDesc {
    pub k_buf: u64,
    pub v_buf: u64,
    pub pos: i32,
    pub _pad: i32,
}

/// Blackwell SM120a CUDA kernel wrappers for the clean-sheet DFlash 2 Drafter.
pub struct DFlash2Kernels {
    _module: CudaModule,
    embed_block_fn: CudaFunction,
    rmsnorm_bf16_fn: CudaFunction,
    rowfp8_gemm_w8_fn: CudaFunction,
    rowfp8_gemm_w16_fn: CudaFunction,
    rowfp8_gemm_h16_w8_fn: CudaFunction,
    rowfp8_gemm_h16_w16_fn: CudaFunction,
    rowfp8_gemm_conv1_resid_w8_fn: CudaFunction,
    rowfp8_gemm_conv1_resid_w16_fn: CudaFunction,
    rowfp8_gemm_conv1_resid_h16_w8_fn: CudaFunction,
    rowfp8_gemm_conv1_resid_h16_w16_fn: CudaFunction,
    swiglu_rowfp8_w8_fn: CudaFunction,
    swiglu_rowfp8_w16_fn: CudaFunction,
    swiglu_rowfp8_h16_w8_fn: CudaFunction,
    swiglu_rowfp8_h16_w16_fn: CudaFunction,
    nvfp4_gemm_w8_fn: CudaFunction,
    nvfp4_gemm_w16_fn: CudaFunction,
    nvfp4_gemm_h16_w8_fn: CudaFunction,
    nvfp4_gemm_h16_w16_fn: CudaFunction,
    nvfp4_gemm_h16_w64_fn: CudaFunction,
    nvfp4_gemm_conv1_resid_w8_fn: CudaFunction,
    nvfp4_gemm_conv1_resid_w16_fn: CudaFunction,
    nvfp4_gemm_conv1_resid_h16_w8_fn: CudaFunction,
    nvfp4_gemm_conv1_resid_h16_w16_fn: CudaFunction,
    nvfp4_gemm_conv1_resid_h16_w64_fn: CudaFunction,
    swiglu_nvfp4_w8_fn: CudaFunction,
    swiglu_nvfp4_w16_fn: CudaFunction,
    swiglu_nvfp4_h16_w8_fn: CudaFunction,
    swiglu_nvfp4_h16_w16_fn: CudaFunction,
    swiglu_nvfp4_h16_w64_fn: CudaFunction,
    bf16_gemm_fn: CudaFunction,
    bf16_gemm_tc_fn: CudaFunction,
    grouped_dyn_conv_fn: CudaFunction,
    ctx_kv_write_fn: CudaFunction,
    ctx_kv_write_ms_fn: CudaFunction,
    draft_qkv_rope_fn: CudaFunction,
    attn_noncausal_fn: CudaFunction,
    attn_noncausal_qpack_s1_fn: CudaFunction,
    attn_noncausal_qpack_fork_s1_fn: CudaFunction,
    attn_noncausal_qpack_red_fn: CudaFunction,
    attn_noncausal_ms_fn: CudaFunction,
    attn_noncausal_qpack_ms_fn: CudaFunction,
    extract_draft_norm_ms_fn: CudaFunction,
    topk16_s1_fn: CudaFunction,
    topk16_s2_fn: CudaFunction,
    candidate_selector_fn: CudaFunction,
    batch_argmax_s1_fn: CudaFunction,
    batch_argmax_s2_fn: CudaFunction,
    batch_gumbel_topp_sample_fn: CudaFunction,
    batch_leviathan_topp_verify_fn: CudaFunction,
    sample_s1a_max_fn: CudaFunction,
    sample_s1b_cand_fn: CudaFunction,
    batch_gumbel_s2_fn: CudaFunction,
    batch_leviathan_s2_fn: CudaFunction,
    batch_gumbel_tiled_fn: CudaFunction,
    batch_leviathan_tiled_fn: CudaFunction,
    batch_block_verify_s1_fn: CudaFunction,
    batch_block_verify_s2_fn: CudaFunction,
    batch_tree_block_verify_s1_fn: CudaFunction,
    batch_tree_block_verify_s2_fn: CudaFunction,
    lm_head_strip64_fn: CudaFunction,
}

impl DFlash2Kernels {
    pub fn load(ctx: &CudaContext) -> CudaResult<Self> {
        let module = ctx.load_module(cubins::DFLASH2_CUBIN)?;
        Ok(Self {
            embed_block_fn: module.function("dflash_embed_block_kernel")?,
            rmsnorm_bf16_fn: module.function("dflash_rmsnorm_bf16_kernel")?,
            rowfp8_gemm_w8_fn: module.function("dflash_rowfp8_gemm_w8_kernel")?,
            rowfp8_gemm_w16_fn: module.function("dflash_rowfp8_gemm_w16_kernel")?,
            rowfp8_gemm_h16_w8_fn: module.function("dflash_rowfp8_gemm_h16_w8_kernel")?,
            rowfp8_gemm_h16_w16_fn: module.function("dflash_rowfp8_gemm_h16_w16_kernel")?,
            rowfp8_gemm_conv1_resid_w8_fn: module.function("dflash_rowfp8_gemm_conv1_resid_w8_kernel")?,
            rowfp8_gemm_conv1_resid_w16_fn: module.function("dflash_rowfp8_gemm_conv1_resid_w16_kernel")?,
            rowfp8_gemm_conv1_resid_h16_w8_fn: module.function("dflash_rowfp8_gemm_conv1_resid_h16_w8_kernel")?,
            rowfp8_gemm_conv1_resid_h16_w16_fn: module.function("dflash_rowfp8_gemm_conv1_resid_h16_w16_kernel")?,
            swiglu_rowfp8_w8_fn: module.function("dflash_swiglu_rowfp8_w8_kernel")?,
            swiglu_rowfp8_w16_fn: module.function("dflash_swiglu_rowfp8_w16_kernel")?,
            swiglu_rowfp8_h16_w8_fn: module.function("dflash_swiglu_rowfp8_h16_w8_kernel")?,
            swiglu_rowfp8_h16_w16_fn: module.function("dflash_swiglu_rowfp8_h16_w16_kernel")?,
            nvfp4_gemm_w8_fn: module.function("dflash_nvfp4_gemm_w8_kernel")?,
            nvfp4_gemm_w16_fn: module.function("dflash_nvfp4_gemm_w16_kernel")?,
            nvfp4_gemm_h16_w8_fn: module.function("dflash_nvfp4_gemm_h16_w8_kernel")?,
            nvfp4_gemm_h16_w16_fn: module.function("dflash_nvfp4_gemm_h16_w16_kernel")?,
            nvfp4_gemm_h16_w64_fn: module.function("dflash_nvfp4_gemm_h16_w64_kernel")?,
            nvfp4_gemm_conv1_resid_w8_fn: module.function("dflash_nvfp4_gemm_conv1_resid_w8_kernel")?,
            nvfp4_gemm_conv1_resid_w16_fn: module.function("dflash_nvfp4_gemm_conv1_resid_w16_kernel")?,
            nvfp4_gemm_conv1_resid_h16_w8_fn: module.function("dflash_nvfp4_gemm_conv1_resid_h16_w8_kernel")?,
            nvfp4_gemm_conv1_resid_h16_w16_fn: module.function("dflash_nvfp4_gemm_conv1_resid_h16_w16_kernel")?,
            nvfp4_gemm_conv1_resid_h16_w64_fn: module.function("dflash_nvfp4_gemm_conv1_resid_h16_w64_kernel")?,
            swiglu_nvfp4_w8_fn: module.function("dflash_swiglu_nvfp4_w8_kernel")?,
            swiglu_nvfp4_w16_fn: module.function("dflash_swiglu_nvfp4_w16_kernel")?,
            swiglu_nvfp4_h16_w8_fn: module.function("dflash_swiglu_nvfp4_h16_w8_kernel")?,
            swiglu_nvfp4_h16_w16_fn: module.function("dflash_swiglu_nvfp4_h16_w16_kernel")?,
            swiglu_nvfp4_h16_w64_fn: module.function("dflash_swiglu_nvfp4_h16_w64_kernel")?,
            bf16_gemm_fn: module.function("dflash_bf16_gemm_kernel")?,
            bf16_gemm_tc_fn: module.function("dflash_bf16_gemm_tc_kernel")?,
            grouped_dyn_conv_fn: module.function("dflash_grouped_dyn_conv_kernel")?,
            ctx_kv_write_fn: module.function("dflash_ctx_kv_write_kernel")?,
            ctx_kv_write_ms_fn: module.function("dflash_ctx_kv_write_ms_kernel")?,
            draft_qkv_rope_fn: module.function("dflash_draft_qkv_rope_kernel")?,
            attn_noncausal_fn: module.function("dflash_attn_noncausal_kernel")?,
            attn_noncausal_qpack_s1_fn: module.function("dflash_attn_qpack_stage1_kernel")?,
            attn_noncausal_qpack_fork_s1_fn: module.function("dflash_attn_qpack_fork_stage1_kernel")?,
            attn_noncausal_qpack_red_fn: module.function("dflash_attn_qpack_reduce_kernel")?,
            attn_noncausal_ms_fn: module.function("dflash_attn_noncausal_ms_kernel")?,
            attn_noncausal_qpack_ms_fn: module.function("dflash_attn_qpack_ms_kernel")?,
            extract_draft_norm_ms_fn: module.function("dflash_extract_draft_norm_ms_kernel")?,
            topk16_s1_fn: module.function("dflash_topk16_stage1_kernel")?,
            topk16_s2_fn: module.function("dflash_topk16_stage2_kernel")?,
            candidate_selector_fn: module.function("dflash_candidate_selector_kernel")?,
            batch_argmax_s1_fn: module.function("batch_argmax_stage1_kernel")?,
            batch_argmax_s2_fn: module.function("batch_argmax_stage2_kernel")?,
            batch_gumbel_topp_sample_fn: module.function("batch_gumbel_topp_sample_kernel")?,
            batch_leviathan_topp_verify_fn: module.function("batch_leviathan_topp_verify_kernel")?,
            sample_s1a_max_fn: module.function("sample_topp_stage1a_max_kernel")?,
            sample_s1b_cand_fn: module.function("sample_topp_stage1b_cand_kernel")?,
            batch_gumbel_s2_fn: module.function("batch_gumbel_topp_stage2_kernel")?,
            batch_leviathan_s2_fn: module.function("batch_leviathan_topp_stage2_kernel")?,
            batch_gumbel_tiled_fn: module.function("batch_gumbel_topp_tiled_kernel")?,
            batch_leviathan_tiled_fn: module.function("batch_leviathan_topp_tiled_kernel")?,
            batch_block_verify_s1_fn: module.function("batch_block_verify_stage1_tiled_kernel")?,
            batch_block_verify_s2_fn: module.function("batch_block_verify_stage2_tiled_kernel")?,
            batch_tree_block_verify_s1_fn: module.function("batch_tree_block_verify_stage1_tiled_kernel")?,
            batch_tree_block_verify_s2_fn: module.function("batch_tree_block_verify_stage2_tiled_kernel")?,
            lm_head_strip64_fn: module.function("lm_head_rowfp8_strip64_bf16_kernel")?,
            _module: module,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn embed_block(
        &self,
        stream: &CudaStream,
        embed_table: u64,
        embed_norm_w: u64,
        block_tokens: u64,
        out: u64,
        b: usize,
        h: usize,
        eps: f32,
    ) -> CudaResult<()> {
        let mut et = embed_table;
        let mut en = embed_norm_w;
        let mut bt = block_tokens;
        let mut o = out;
        let mut bi = b as i32;
        let mut hi = h as i32;
        let mut ep = eps;
        let mut params: [*mut c_void; 7] = [
            &mut et as *mut _ as *mut c_void,
            &mut en as *mut _ as *mut c_void,
            &mut bt as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut bi as *mut _ as *mut c_void,
            &mut hi as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
        ];
        unsafe { self.embed_block_fn.launch_pdl((b as u32, 1, 1), (256, 1, 1), 0, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bf16(
        &self,
        stream: &CudaStream,
        x: u64,
        weight: u64,
        out_bf16: u64,
        out_h16: u64,
        t: usize,
        h: usize,
        eps: f32,
    ) -> CudaResult<()> {
        self.rmsnorm_bf16_scaled(stream, x, weight, out_bf16, out_h16, t, h, eps, 1.0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bf16_scaled(
        &self,
        stream: &CudaStream,
        x: u64,
        weight: u64,
        out_bf16: u64,
        out_h16: u64,
        t: usize,
        h: usize,
        eps: f32,
        h16_scale: f32,
    ) -> CudaResult<()> {
        let mut xp = x;
        let mut wp = weight;
        let mut ob = out_bf16;
        let mut oh = out_h16;
        let mut ti = t as i32;
        let mut hi = h as i32;
        let mut ep = eps;
        let mut hs = h16_scale;
        let mut params: [*mut c_void; 8] = [
            &mut xp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut ob as *mut _ as *mut c_void,
            &mut oh as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut hi as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
        ];
        unsafe { self.rmsnorm_bf16_fn.launch_pdl((t as u32, 1, 1), (256, 1, 1), 0, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rowfp8_gemm(
        &self,
        stream: &CudaStream,
        x_bf16: u64,
        w_e4m3: u64,
        row_scales: u64,
        out_bf16: u64,
        t: usize,
        n: usize,
        k: usize,
    ) -> CudaResult<()> {
        self.rowfp8_gemm_typed(stream, x_bf16, w_e4m3, row_scales, out_bf16, t, n, k, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rowfp8_gemm_typed(
        &self,
        stream: &CudaStream,
        x_in: u64,
        w_e4m3: u64,
        row_scales: u64,
        out_bf16: u64,
        t: usize,
        n: usize,
        k: usize,
        x_is_h16: bool,
    ) -> CudaResult<()> {
        let mut xp = x_in;
        let mut wp = w_e4m3;
        let mut rs = row_scales;
        let mut op = out_bf16;
        let mut ti = t as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 7] = [
            &mut xp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut rs as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        let (func, max_b) = match (x_is_h16, t <= 8) {
            (false, true) => (&self.rowfp8_gemm_w8_fn, 8usize),
            (false, false) => (&self.rowfp8_gemm_w16_fn, 16usize),
            (true, true) => (&self.rowfp8_gemm_h16_w8_fn, 8usize),
            (true, false) => (&self.rowfp8_gemm_h16_w16_fn, 16usize),
        };
        unsafe {
            func.launch_pdl(
                (n.div_ceil(16) as u32, t.div_ceil(max_b) as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rowfp8_gemm_conv1_resid(
        &self,
        stream: &CudaStream,
        x_in: u64,
        w_e4m3: u64,
        row_scales: u64,
        dyn_delta: u64,
        base_kernel: u64,
        resid: u64,
        out_bf16: u64,
        t: usize,
        n: usize,
        k: usize,
        group_size: usize,
        conv_flags: usize,
        x_is_h16: bool,
    ) -> CudaResult<()> {
        if group_size == 0 || n % group_size != 0 {
            return Err(crate::ffi::CudaError::InvalidArgument(format!(
                "rowfp8_gemm_conv1_resid requires group_size > 0 and n % group_size == 0 (got n={n}, group_size={group_size})"
            )));
        }
        let mut xp = x_in;
        let mut wp = w_e4m3;
        let mut rs = row_scales;
        let mut dd = dyn_delta;
        let mut bk = base_kernel;
        let mut rp = resid;
        let mut op = out_bf16;
        let mut ti = t as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut gs = group_size as i32;
        let mut cf = conv_flags as i32;
        let mut params: [*mut c_void; 12] = [
            &mut xp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut rs as *mut _ as *mut c_void,
            &mut dd as *mut _ as *mut c_void,
            &mut bk as *mut _ as *mut c_void,
            &mut rp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
            &mut gs as *mut _ as *mut c_void,
            &mut cf as *mut _ as *mut c_void,
        ];
        let (func, max_b) = match (x_is_h16, t <= 8) {
            (false, true) => (&self.rowfp8_gemm_conv1_resid_w8_fn, 8usize),
            (false, false) => (&self.rowfp8_gemm_conv1_resid_w16_fn, 16usize),
            (true, true) => (&self.rowfp8_gemm_conv1_resid_h16_w8_fn, 8usize),
            (true, false) => (&self.rowfp8_gemm_conv1_resid_h16_w16_fn, 16usize),
        };
        unsafe {
            func.launch_pdl(
                (n.div_ceil(16) as u32, t.div_ceil(max_b) as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_rowfp8(
        &self,
        stream: &CudaStream,
        x_bf16: u64,
        wg_e4m3: u64,
        wg_scales: u64,
        wu_e4m3: u64,
        wu_scales: u64,
        out_bf16: u64,
        t: usize,
        inter: usize,
        k: usize,
    ) -> CudaResult<()> {
        self.swiglu_rowfp8_typed(stream, x_bf16, wg_e4m3, wg_scales, wu_e4m3, wu_scales, out_bf16, t, inter, k, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_rowfp8_typed(
        &self,
        stream: &CudaStream,
        x_in: u64,
        wg_e4m3: u64,
        wg_scales: u64,
        wu_e4m3: u64,
        wu_scales: u64,
        out_ptr: u64,
        t: usize,
        inter: usize,
        k: usize,
        io_is_h16: bool,
    ) -> CudaResult<()> {
        let mut xp = x_in;
        let mut wg = wg_e4m3;
        let mut wgs = wg_scales;
        let mut wu = wu_e4m3;
        let mut wus = wu_scales;
        let mut op = out_ptr;
        let mut ti = t as i32;
        let mut ii = inter as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 9] = [
            &mut xp as *mut _ as *mut c_void,
            &mut wg as *mut _ as *mut c_void,
            &mut wgs as *mut _ as *mut c_void,
            &mut wu as *mut _ as *mut c_void,
            &mut wus as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut ii as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        let (func, max_b) = match (io_is_h16, t <= 8) {
            (false, true) => (&self.swiglu_rowfp8_w8_fn, 8usize),
            (false, false) => (&self.swiglu_rowfp8_w16_fn, 16usize),
            (true, true) => (&self.swiglu_rowfp8_h16_w8_fn, 8usize),
            (true, false) => (&self.swiglu_rowfp8_h16_w16_fn, 16usize),
        };
        unsafe {
            func.launch_pdl(
                (inter.div_ceil(16) as u32, t.div_ceil(max_b) as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_gemm(
        &self,
        stream: &CudaStream,
        x_bf16: u64,
        w_packed: u64,
        w_bases: u64,
        w_offs_u32: u64,
        global_scale: f32,
        out_bf16: u64,
        t: usize,
        n: usize,
        k: usize,
    ) -> CudaResult<()> {
        self.nvfp4_gemm_typed(stream, x_bf16, w_packed, w_bases, w_offs_u32, global_scale, out_bf16, t, n, k, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_gemm_typed(
        &self,
        stream: &CudaStream,
        x_in: u64,
        w_packed: u64,
        w_bases: u64,
        w_offs_u32: u64,
        global_scale: f32,
        out_bf16: u64,
        t: usize,
        n: usize,
        k: usize,
        x_is_h16: bool,
    ) -> CudaResult<()> {
        let mut xp = x_in;
        let mut wp = w_packed;
        let mut wb = w_bases;
        let mut wo = w_offs_u32;
        let mut gs = global_scale;
        let mut op = out_bf16;
        let mut ti = t as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 9] = [
            &mut xp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut wb as *mut _ as *mut c_void,
            &mut wo as *mut _ as *mut c_void,
            &mut gs as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        if x_is_h16 && t >= 96 && n >= 1024 && (k % 128 == 0) {
            return unsafe {
                self.nvfp4_gemm_h16_w64_fn.launch_pdl(
                    (n.div_ceil(128) as u32, t.div_ceil(64) as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut params,
                )
            };
        }
        let (func, max_b) = match (x_is_h16, t <= 8) {
            (false, true) => (&self.nvfp4_gemm_w8_fn, 8usize),
            (false, false) => (&self.nvfp4_gemm_w16_fn, 16usize),
            (true, true) => (&self.nvfp4_gemm_h16_w8_fn, 8usize),
            (true, false) => (&self.nvfp4_gemm_h16_w16_fn, 16usize),
        };
        unsafe {
            func.launch_pdl(
                (n.div_ceil(16) as u32, t.div_ceil(max_b) as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_gemm_conv1_resid(
        &self,
        stream: &CudaStream,
        x_in: u64,
        w_packed: u64,
        w_bases: u64,
        w_offs_u32: u64,
        global_scale: f32,
        dyn_delta: u64,
        base_kernel: u64,
        resid: u64,
        out_bf16: u64,
        t: usize,
        n: usize,
        k: usize,
        group_size: usize,
        conv_flags: usize,
        x_is_h16: bool,
    ) -> CudaResult<()> {
        if group_size == 0 || n % group_size != 0 {
            return Err(crate::ffi::CudaError::InvalidArgument(format!(
                "nvfp4_gemm_conv1_resid requires group_size > 0 and n % group_size == 0 (got n={n}, group_size={group_size})"
            )));
        }
        let mut xp = x_in;
        let mut wp = w_packed;
        let mut wb = w_bases;
        let mut wo = w_offs_u32;
        let mut gs = global_scale;
        let mut dd = dyn_delta;
        let mut bk = base_kernel;
        let mut rp = resid;
        let mut op = out_bf16;
        let mut ti = t as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut gsz = group_size as i32;
        let mut cf = conv_flags as i32;
        let mut params: [*mut c_void; 14] = [
            &mut xp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut wb as *mut _ as *mut c_void,
            &mut wo as *mut _ as *mut c_void,
            &mut gs as *mut _ as *mut c_void,
            &mut dd as *mut _ as *mut c_void,
            &mut bk as *mut _ as *mut c_void,
            &mut rp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
            &mut gsz as *mut _ as *mut c_void,
            &mut cf as *mut _ as *mut c_void,
        ];
        let block_b = conv_flags >> 3;
        let conv_mode = (conv_flags >> 1) & 3;
        if x_is_h16 && t >= 96 && n >= 1024 && (k % 128 == 0) && (conv_mode == 2 || (block_b > 0 && 64 % block_b == 0)) {
            return unsafe {
                self.nvfp4_gemm_conv1_resid_h16_w64_fn.launch_pdl(
                    (n.div_ceil(128) as u32, t.div_ceil(64) as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut params,
                )
            };
        }
        let (func, max_b) = match (x_is_h16, t <= 8) {
            (false, true) => (&self.nvfp4_gemm_conv1_resid_w8_fn, 8usize),
            (false, false) => (&self.nvfp4_gemm_conv1_resid_w16_fn, 16usize),
            (true, true) => (&self.nvfp4_gemm_conv1_resid_h16_w8_fn, 8usize),
            (true, false) => (&self.nvfp4_gemm_conv1_resid_h16_w16_fn, 16usize),
        };
        unsafe {
            func.launch_pdl(
                (n.div_ceil(16) as u32, t.div_ceil(max_b) as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_nvfp4(
        &self,
        stream: &CudaStream,
        x_bf16: u64,
        wg_packed: u64,
        wg_bases: u64,
        wg_offs_u32: u64,
        wg_gs: f32,
        wu_packed: u64,
        wu_bases: u64,
        wu_offs_u32: u64,
        wu_gs: f32,
        out_bf16: u64,
        t: usize,
        inter: usize,
        k: usize,
    ) -> CudaResult<()> {
        self.swiglu_nvfp4_typed(stream, x_bf16, wg_packed, wg_bases, wg_offs_u32, wg_gs, wu_packed, wu_bases, wu_offs_u32, wu_gs, out_bf16, t, inter, k, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_nvfp4_typed(
        &self,
        stream: &CudaStream,
        x_in: u64,
        wg_packed: u64,
        wg_bases: u64,
        wg_offs_u32: u64,
        wg_gs: f32,
        wu_packed: u64,
        wu_bases: u64,
        wu_offs_u32: u64,
        wu_gs: f32,
        out_ptr: u64,
        t: usize,
        inter: usize,
        k: usize,
        io_is_h16: bool,
    ) -> CudaResult<()> {
        let mut xp = x_in;
        let mut wgp = wg_packed;
        let mut wgb = wg_bases;
        let mut wgo = wg_offs_u32;
        let mut wgs = wg_gs;
        let mut wup = wu_packed;
        let mut wub = wu_bases;
        let mut wuo = wu_offs_u32;
        let mut wus = wu_gs;
        let mut op = out_ptr;
        let mut ti = t as i32;
        let mut ii = inter as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 13] = [
            &mut xp as *mut _ as *mut c_void,
            &mut wgp as *mut _ as *mut c_void,
            &mut wgb as *mut _ as *mut c_void,
            &mut wgo as *mut _ as *mut c_void,
            &mut wgs as *mut _ as *mut c_void,
            &mut wup as *mut _ as *mut c_void,
            &mut wub as *mut _ as *mut c_void,
            &mut wuo as *mut _ as *mut c_void,
            &mut wus as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut ii as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        if io_is_h16 && t >= 96 && inter >= 1024 && (k % 128 == 0) {
            return unsafe {
                self.swiglu_nvfp4_h16_w64_fn.launch_pdl(
                    (inter.div_ceil(128) as u32, t.div_ceil(64) as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut params,
                )
            };
        }
        let (func, max_b) = match (io_is_h16, t <= 8) {
            (false, true) => (&self.swiglu_nvfp4_w8_fn, 8usize),
            (false, false) => (&self.swiglu_nvfp4_w16_fn, 16usize),
            (true, true) => (&self.swiglu_nvfp4_h16_w8_fn, 8usize),
            (true, false) => (&self.swiglu_nvfp4_h16_w16_fn, 16usize),
        };
        unsafe {
            func.launch_pdl(
                (inter.div_ceil(16) as u32, t.div_ceil(max_b) as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bf16_gemm(
        &self,
        stream: &CudaStream,
        x_bf16: u64,
        w_bf16: u64,
        out_f32: u64,
        out_bf16: u64,
        t: usize,
        n: usize,
        k: usize,
    ) -> CudaResult<()> {
        if t >= 16 && (k % 16 == 0) {
            return self.bf16_gemm_tc(stream, x_bf16, w_bf16, out_f32, out_bf16, t, n, k);
        }
        self.bf16_gemm_scalar(stream, x_bf16, w_bf16, out_f32, out_bf16, t, n, k)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bf16_gemm_tc(
        &self,
        stream: &CudaStream,
        x_bf16: u64,
        w_bf16: u64,
        out_f32: u64,
        out_bf16: u64,
        t: usize,
        n: usize,
        k: usize,
    ) -> CudaResult<()> {
        if k % 16 != 0 {
            return Err(crate::ffi::CudaError::InvalidArgument(format!(
                "bf16_gemm_tc requires k % 16 == 0 (got k={k})"
            )));
        }
        let mut xp = x_bf16;
        let mut wp = w_bf16;
        let mut of = out_f32;
        let mut ob = out_bf16;
        let mut ti = t as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 7] = [
            &mut xp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut of as *mut _ as *mut c_void,
            &mut ob as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        unsafe {
            self.bf16_gemm_tc_fn.launch_pdl(
                (n.div_ceil(32) as u32, t.div_ceil(16) as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bf16_gemm_scalar(
        &self,
        stream: &CudaStream,
        x_bf16: u64,
        w_bf16: u64,
        out_f32: u64,
        out_bf16: u64,
        t: usize,
        n: usize,
        k: usize,
    ) -> CudaResult<()> {
        let mut xp = x_bf16;
        let mut wp = w_bf16;
        let mut of = out_f32;
        let mut ob = out_bf16;
        let mut ti = t as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 7] = [
            &mut xp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut of as *mut _ as *mut c_void,
            &mut ob as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        unsafe {
            self.bf16_gemm_fn.launch_pdl(
                (n.div_ceil(4) as u32, t as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn grouped_dyn_conv(
        &self,
        stream: &CudaStream,
        x: u64,
        dyn_delta: u64,
        base_kernel: u64,
        resid: u64,
        out: u64,
        b: usize,
        h: usize,
        group_size: usize,
        phase_idx: usize,
    ) -> CudaResult<()> {
        let mut xp = x;
        let mut dd = dyn_delta;
        let mut bk = base_kernel;
        let mut rp = resid;
        let mut op = out;
        let mut bi = b as i32;
        let mut hi = h as i32;
        let mut gs = group_size as i32;
        let mut pi = phase_idx as i32;
        let mut params: [*mut c_void; 9] = [
            &mut xp as *mut _ as *mut c_void,
            &mut dd as *mut _ as *mut c_void,
            &mut bk as *mut _ as *mut c_void,
            &mut rp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut bi as *mut _ as *mut c_void,
            &mut hi as *mut _ as *mut c_void,
            &mut gs as *mut _ as *mut c_void,
            &mut pi as *mut _ as *mut c_void,
        ];
        unsafe {
            self.grouped_dyn_conv_fn.launch_pdl(
                (h.div_ceil(256) as u32, b as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ctx_kv_write(
        &self,
        stream: &CudaStream,
        kv_in: u64,
        k_norm: u64,
        k_ring: u64,
        v_ring: u64,
        meta_pos_ptr: u64,
        start_pos: usize,
        t: usize,
        ring_cap: usize,
        rope_theta: f32,
        eps: f32,
    ) -> CudaResult<()> {
        let mut kvi = kv_in;
        let mut kn = k_norm;
        let mut kr = k_ring;
        let mut vr = v_ring;
        let mut mp = meta_pos_ptr;
        let mut sp = start_pos as i32;
        let mut ti = t as i32;
        let mut rc = ring_cap as i32;
        let mut rt = rope_theta;
        let mut ep = eps;
        let mut params: [*mut c_void; 10] = [
            &mut kvi as *mut _ as *mut c_void,
            &mut kn as *mut _ as *mut c_void,
            &mut kr as *mut _ as *mut c_void,
            &mut vr as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut rc as *mut _ as *mut c_void,
            &mut rt as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx_kv_write_fn.launch_pdl((8, t as u32, 1), (64, 1, 1), 0, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ctx_kv_write_ms(
        &self,
        stream: &CudaStream,
        kv_in: u64,
        k_norm: u64,
        descs_ptr: u64,
        total_t: usize,
        layer_idx: usize,
        window_size: usize,
        rope_theta: f32,
        eps: f32,
    ) -> CudaResult<()> {
        let mut kvi = kv_in;
        let mut kn = k_norm;
        let mut dp = descs_ptr;
        let mut ti = total_t as i32;
        let mut li = layer_idx as i32;
        let mut ws = window_size as i32;
        let mut rt = rope_theta;
        let mut ep = eps;
        let mut params: [*mut c_void; 8] = [
            &mut kvi as *mut _ as *mut c_void,
            &mut kn as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut li as *mut _ as *mut c_void,
            &mut ws as *mut _ as *mut c_void,
            &mut rt as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
        ];
        unsafe { self.ctx_kv_write_ms_fn.launch_pdl((8, total_t as u32, 1), (64, 1, 1), 0, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_qkv_rope(
        &self,
        stream: &CudaStream,
        qkv_in: u64,
        q_norm: u64,
        k_norm: u64,
        q_out: u64,
        k_draft: u64,
        v_draft: u64,
        meta_pos_ptr: u64,
        b: usize,
        rope_theta: f32,
        eps: f32,
    ) -> CudaResult<()> {
        self.draft_qkv_rope_ms(stream, qkv_in, q_norm, k_norm, q_out, k_draft, v_draft, meta_pos_ptr, b, b, rope_theta, eps)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_qkv_rope_ms(
        &self,
        stream: &CudaStream,
        qkv_in: u64,
        q_norm: u64,
        k_norm: u64,
        q_out: u64,
        k_draft: u64,
        v_draft: u64,
        meta_pos_ptr: u64,
        total_b: usize,
        block_b: usize,
        rope_theta: f32,
        eps: f32,
    ) -> CudaResult<()> {
        let mut qk = qkv_in;
        let mut qn = q_norm;
        let mut kn = k_norm;
        let mut qo = q_out;
        let mut kd = k_draft;
        let mut vd = v_draft;
        let mut mp = meta_pos_ptr;
        let mut bi = total_b as i32;
        let mut bbi = block_b as i32;
        let mut rt = rope_theta;
        let mut ep = eps;
        let mut params: [*mut c_void; 11] = [
            &mut qk as *mut _ as *mut c_void,
            &mut qn as *mut _ as *mut c_void,
            &mut kn as *mut _ as *mut c_void,
            &mut qo as *mut _ as *mut c_void,
            &mut kd as *mut _ as *mut c_void,
            &mut vd as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut bi as *mut _ as *mut c_void,
            &mut bbi as *mut _ as *mut c_void,
            &mut rt as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
        ];
        unsafe { self.draft_qkv_rope_fn.launch_pdl((40, total_b as u32, 1), (64, 1, 1), 0, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_noncausal_ms(
        &self,
        stream: &CudaStream,
        q: u64,
        k_draft: u64,
        v_draft: u64,
        out: u64,
        slots_ptr: u64,
        total_b: usize,
        block_b: usize,
        layer_idx: usize,
        window_size: usize,
    ) -> CudaResult<()> {
        static DISABLE_QPACK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let disable = *DISABLE_QPACK.get_or_init(|| {
            std::env::var("GENESIS_DISABLE_DF_MS_QPACK").as_deref() == Ok("1")
        });
        if !disable && block_b >= 4 && total_b >= block_b && (total_b % block_b == 0) {
            return self.attn_noncausal_qpack_ms(
                stream, q, k_draft, v_draft, out, slots_ptr, total_b, block_b, layer_idx, window_size,
            );
        }
        self.attn_noncausal_ms_scalar(
            stream, q, k_draft, v_draft, out, slots_ptr, total_b, block_b, layer_idx, window_size,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_noncausal_ms_scalar(
        &self,
        stream: &CudaStream,
        q: u64,
        k_draft: u64,
        v_draft: u64,
        out: u64,
        slots_ptr: u64,
        total_b: usize,
        block_b: usize,
        layer_idx: usize,
        window_size: usize,
    ) -> CudaResult<()> {
        let mut qp = q;
        let mut kd = k_draft;
        let mut vd = v_draft;
        let mut op = out;
        let mut sp = slots_ptr;
        let mut tb = total_b as i32;
        let mut bb = block_b as i32;
        let mut li = layer_idx as i32;
        let mut ws = window_size as i32;
        let mut params: [*mut c_void; 9] = [
            &mut qp as *mut _ as *mut c_void,
            &mut kd as *mut _ as *mut c_void,
            &mut vd as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut tb as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut li as *mut _ as *mut c_void,
            &mut ws as *mut _ as *mut c_void,
        ];
        unsafe { self.attn_noncausal_ms_fn.launch_pdl((8, total_b as u32, 1), (256, 1, 1), 0, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_noncausal_ms_h16(
        &self,
        stream: &CudaStream,
        q: u64,
        k_draft: u64,
        v_draft: u64,
        out_h16: u64,
        slots_ptr: u64,
        total_b: usize,
        block_b: usize,
        layer_idx: usize,
        window_size: usize,
    ) -> CudaResult<()> {
        static DISABLE_QPACK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let disable = *DISABLE_QPACK.get_or_init(|| {
            std::env::var("GENESIS_DISABLE_DF_MS_QPACK").as_deref() == Ok("1")
        });
        if !disable && block_b >= 4 && total_b >= block_b && (total_b % block_b == 0) {
            return self.attn_noncausal_qpack_ms_h16(
                stream, q, k_draft, v_draft, out_h16, slots_ptr, total_b, block_b, layer_idx, window_size,
            );
        }
        self.attn_noncausal_ms_h16_scalar(
            stream, q, k_draft, v_draft, out_h16, slots_ptr, total_b, block_b, layer_idx, window_size,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_noncausal_ms_h16_scalar(
        &self,
        stream: &CudaStream,
        q: u64,
        k_draft: u64,
        v_draft: u64,
        out_h16: u64,
        slots_ptr: u64,
        total_b: usize,
        block_b: usize,
        layer_idx: usize,
        window_size: usize,
    ) -> CudaResult<()> {
        let mut qp = q;
        let mut kd = k_draft;
        let mut vd = v_draft;
        let mut op = out_h16;
        let mut sp = slots_ptr;
        let mut tb = total_b as i32;
        let mut bb = block_b as i32;
        let mut li = layer_idx as i32;
        let mut ws = -(window_size as i32);
        let mut params: [*mut c_void; 9] = [
            &mut qp as *mut _ as *mut c_void,
            &mut kd as *mut _ as *mut c_void,
            &mut vd as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut tb as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut li as *mut _ as *mut c_void,
            &mut ws as *mut _ as *mut c_void,
        ];
        unsafe { self.attn_noncausal_ms_fn.launch_pdl((8, total_b as u32, 1), (256, 1, 1), 0, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_noncausal_qpack_ms(
        &self,
        stream: &CudaStream,
        q: u64,
        k_draft: u64,
        v_draft: u64,
        out: u64,
        slots_ptr: u64,
        total_b: usize,
        block_b: usize,
        layer_idx: usize,
        window_size: usize,
    ) -> CudaResult<()> {
        let c = total_b / block_b;
        let mut qp = q;
        let mut kd = k_draft;
        let mut vd = v_draft;
        let mut op = out;
        let mut sp = slots_ptr;
        let mut tb = total_b as i32;
        let mut bb = block_b as i32;
        let mut li = layer_idx as i32;
        let mut ws = window_size as i32;
        let mut params: [*mut c_void; 9] = [
            &mut qp as *mut _ as *mut c_void,
            &mut kd as *mut _ as *mut c_void,
            &mut vd as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut tb as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut li as *mut _ as *mut c_void,
            &mut ws as *mut _ as *mut c_void,
        ];
        unsafe {
            self.attn_noncausal_qpack_ms_fn.launch_pdl(
                (8, c as u32, block_b.div_ceil(8) as u32),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_noncausal_qpack_ms_h16(
        &self,
        stream: &CudaStream,
        q: u64,
        k_draft: u64,
        v_draft: u64,
        out_h16: u64,
        slots_ptr: u64,
        total_b: usize,
        block_b: usize,
        layer_idx: usize,
        window_size: usize,
    ) -> CudaResult<()> {
        let c = total_b / block_b;
        let mut qp = q;
        let mut kd = k_draft;
        let mut vd = v_draft;
        let mut op = out_h16;
        let mut sp = slots_ptr;
        let mut tb = total_b as i32;
        let mut bb = block_b as i32;
        let mut li = layer_idx as i32;
        let mut ws = -(window_size as i32);
        let mut params: [*mut c_void; 9] = [
            &mut qp as *mut _ as *mut c_void,
            &mut kd as *mut _ as *mut c_void,
            &mut vd as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut tb as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut li as *mut _ as *mut c_void,
            &mut ws as *mut _ as *mut c_void,
        ];
        unsafe {
            self.attn_noncausal_qpack_ms_fn.launch_pdl(
                (8, c as u32, block_b.div_ceil(8) as u32),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn extract_draft_norm_ms(
        &self,
        stream: &CudaStream,
        h_all: u64,
        weight: u64,
        out_bf16: u64,
        out_h16: u64,
        c: usize,
        block_b: usize,
        h: usize,
        eps: f32,
        h16_scale: f32,
    ) -> CudaResult<()> {
        let mut ha = h_all;
        let mut wp = weight;
        let mut ob = out_bf16;
        let mut oh = out_h16;
        let mut ci = c as i32;
        let mut bb = block_b as i32;
        let mut hi = h as i32;
        let mut ep = eps;
        let mut hs = h16_scale;
        let mut params: [*mut c_void; 9] = [
            &mut ha as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut ob as *mut _ as *mut c_void,
            &mut oh as *mut _ as *mut c_void,
            &mut ci as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut hi as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
        ];
        let rows = (c * (block_b - 1)) as u32;
        unsafe { self.extract_draft_norm_ms_fn.launch_pdl((rows, 1, 1), (256, 1, 1), 0, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_noncausal(
        &self,
        stream: &CudaStream,
        q: u64,
        k_ring: u64,
        v_ring: u64,
        k_draft: u64,
        v_draft: u64,
        out: u64,
        meta_pos_ptr: u64,
        b: usize,
        window_size: usize,
        ring_cap: usize,
    ) -> CudaResult<()> {
        let mut qp = q;
        let mut kr = k_ring;
        let mut vr = v_ring;
        let mut kd = k_draft;
        let mut vd = v_draft;
        let mut op = out;
        let mut mp = meta_pos_ptr;
        let mut bi = b as i32;
        let mut ws = window_size as i32;
        let mut rc = ring_cap as i32;
        let mut params: [*mut c_void; 10] = [
            &mut qp as *mut _ as *mut c_void,
            &mut kr as *mut _ as *mut c_void,
            &mut vr as *mut _ as *mut c_void,
            &mut kd as *mut _ as *mut c_void,
            &mut vd as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut bi as *mut _ as *mut c_void,
            &mut ws as *mut _ as *mut c_void,
            &mut rc as *mut _ as *mut c_void,
        ];
        unsafe { self.attn_noncausal_fn.launch_pdl((32, b as u32, 1), (256, 1, 1), 0, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_noncausal_h16(
        &self,
        stream: &CudaStream,
        q: u64,
        k_ring: u64,
        v_ring: u64,
        k_draft: u64,
        v_draft: u64,
        out_h16: u64,
        meta_pos_ptr: u64,
        b: usize,
        window_size: usize,
        ring_cap: usize,
    ) -> CudaResult<()> {
        let mut qp = q;
        let mut kr = k_ring;
        let mut vr = v_ring;
        let mut kd = k_draft;
        let mut vd = v_draft;
        let mut op = out_h16;
        let mut mp = meta_pos_ptr;
        let mut bi = b as i32;
        let mut ws = window_size as i32;
        let mut rc = -(ring_cap as i32);
        let mut params: [*mut c_void; 10] = [
            &mut qp as *mut _ as *mut c_void,
            &mut kr as *mut _ as *mut c_void,
            &mut vr as *mut _ as *mut c_void,
            &mut kd as *mut _ as *mut c_void,
            &mut vd as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut bi as *mut _ as *mut c_void,
            &mut ws as *mut _ as *mut c_void,
            &mut rc as *mut _ as *mut c_void,
        ];
        unsafe { self.attn_noncausal_fn.launch_pdl((32, b as u32, 1), (256, 1, 1), 0, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_noncausal_qpack(
        &self,
        stream: &CudaStream,
        q: u64,
        k_ring: u64,
        v_ring: u64,
        k_draft: u64,
        v_draft: u64,
        meta_pos_ptr: u64,
        part_m: u64,
        part_l: u64,
        part_o: u64,
        out: u64,
        b: usize,
        window_size: usize,
        ring_cap: usize,
        num_splits: usize,
        out_is_h16: bool,
    ) -> CudaResult<()> {
        let mut qp = q;
        let mut kr = k_ring;
        let mut vr = v_ring;
        let mut kd = k_draft;
        let mut vd = v_draft;
        let mut mp = meta_pos_ptr;
        let mut pm = part_m;
        let mut pl = part_l;
        let mut po = part_o;
        let mut bi = b as i32;
        let mut ws = window_size as i32;
        let mut rc = ring_cap as i32;
        let mut ns = num_splits as i32;
        let mut p1: [*mut c_void; 13] = [
            &mut qp as *mut _ as *mut c_void,
            &mut kr as *mut _ as *mut c_void,
            &mut vr as *mut _ as *mut c_void,
            &mut kd as *mut _ as *mut c_void,
            &mut vd as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut pl as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
            &mut bi as *mut _ as *mut c_void,
            &mut ws as *mut _ as *mut c_void,
            &mut rc as *mut _ as *mut c_void,
            &mut ns as *mut _ as *mut c_void,
        ];
        unsafe {
            self.attn_noncausal_qpack_s1_fn.launch_pdl(
                (8, num_splits as u32, b.div_ceil(8) as u32),
                (256, 1, 1),
                0,
                stream,
                &mut p1,
            )?;
        }
        let mut pm2 = part_m;
        let mut pl2 = part_l;
        let mut po2 = part_o;
        let mut op = out;
        let mut bi2 = b as i32;
        let mut ns2 = num_splits as i32;
        let mut h16 = if out_is_h16 { 1i32 } else { 0i32 };
        let mut p2: [*mut c_void; 7] = [
            &mut pm2 as *mut _ as *mut c_void,
            &mut pl2 as *mut _ as *mut c_void,
            &mut po2 as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut bi2 as *mut _ as *mut c_void,
            &mut ns2 as *mut _ as *mut c_void,
            &mut h16 as *mut _ as *mut c_void,
        ];
        unsafe {
            self.attn_noncausal_qpack_red_fn.launch_pdl(
                (32, b as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut p2,
            )
        }
    }

    /// Wave 8D-A: Shared-Ring Batched Hop-2 Conditioned-Fork TC Q-Pack Attention!
    /// Launches `C` independent branches of `block_b <= 8` tokens sharing the same resident `k_ring`/`v_ring`.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_noncausal_qpack_fork(
        &self,
        stream: &CudaStream,
        q: u64,
        k_ring: u64,
        v_ring: u64,
        k_draft: u64,
        v_draft: u64,
        meta_pos_ptr: u64,
        part_m: u64,
        part_l: u64,
        part_o: u64,
        out: u64,
        c: usize,
        block_b: usize,
        window_size: usize,
        ring_cap: usize,
        num_splits: usize,
        out_is_h16: bool,
    ) -> CudaResult<()> {
        debug_assert!((1..=8).contains(&block_b));
        let total_b = c * block_b;
        let mut qp = q;
        let mut kr = k_ring;
        let mut vr = v_ring;
        let mut kd = k_draft;
        let mut vd = v_draft;
        let mut mp = meta_pos_ptr;
        let mut pm = part_m;
        let mut pl = part_l;
        let mut po = part_o;
        let mut bi = total_b as i32;
        let mut bb = block_b as i32;
        let mut ws = window_size as i32;
        let mut rc = ring_cap as i32;
        let mut ns = num_splits as i32;
        let mut p1: [*mut c_void; 14] = [
            &mut qp as *mut _ as *mut c_void,
            &mut kr as *mut _ as *mut c_void,
            &mut vr as *mut _ as *mut c_void,
            &mut kd as *mut _ as *mut c_void,
            &mut vd as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut pl as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
            &mut bi as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut ws as *mut _ as *mut c_void,
            &mut rc as *mut _ as *mut c_void,
            &mut ns as *mut _ as *mut c_void,
        ];
        unsafe {
            self.attn_noncausal_qpack_fork_s1_fn.launch_pdl(
                (8, num_splits as u32, c as u32),
                (256, 1, 1),
                0,
                stream,
                &mut p1,
            )?;
        }
        let mut pm2 = part_m;
        let mut pl2 = part_l;
        let mut po2 = part_o;
        let mut op = out;
        let mut bi2 = total_b as i32;
        let mut ns2 = num_splits as i32;
        let mut h16 = if out_is_h16 { 1i32 } else { 0i32 };
        let mut p2: [*mut c_void; 7] = [
            &mut pm2 as *mut _ as *mut c_void,
            &mut pl2 as *mut _ as *mut c_void,
            &mut po2 as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut bi2 as *mut _ as *mut c_void,
            &mut ns2 as *mut _ as *mut c_void,
            &mut h16 as *mut _ as *mut c_void,
        ];
        unsafe {
            self.attn_noncausal_qpack_red_fn.launch_pdl(
                (32, total_b as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut p2,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    pub fn topk16(
        &self,
        stream: &CudaStream,
        logits: u64,
        part_vals: u64,
        part_ids: u64,
        out_vals: u64,
        out_ids: u64,
        num_rows: usize,
        vocab: usize,
    ) -> CudaResult<()> {
        self.topk16_remap(
            stream, logits, part_vals, part_ids, out_vals, out_ids, 0, num_rows, vocab,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn topk16_remap(
        &self,
        stream: &CudaStream,
        logits: u64,
        part_vals: u64,
        part_ids: u64,
        out_vals: u64,
        out_ids: u64,
        id_remap: u64,
        num_rows: usize,
        vocab: usize,
    ) -> CudaResult<()> {
        let mut lg = logits;
        let mut pv = part_vals;
        let mut pi = part_ids;
        let mut nr = num_rows as i32;
        let mut vo = vocab as i32;
        let mut p1: [*mut c_void; 5] = [
            &mut lg as *mut _ as *mut c_void,
            &mut pv as *mut _ as *mut c_void,
            &mut pi as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut vo as *mut _ as *mut c_void,
        ];
        unsafe { self.topk16_s1_fn.launch_pdl((32, num_rows as u32, 1), (256, 1, 1), 0, stream, &mut p1)?; }

        let mut ov = out_vals;
        let mut oi = out_ids;
        let mut rm = id_remap;
        let mut p2: [*mut c_void; 6] = [
            &mut pv as *mut _ as *mut c_void,
            &mut pi as *mut _ as *mut c_void,
            &mut ov as *mut _ as *mut c_void,
            &mut oi as *mut _ as *mut c_void,
            &mut rm as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
        ];
        unsafe { self.topk16_s2_fn.launch_pdl((num_rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut p2) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn candidate_selector(
        &self,
        stream: &CudaStream,
        block_tokens_ptr: u64,
        topk_raw_logits: u64,
        topk_ids: u64,
        h_proj: u64,
        pred_cb: u64,
        succ_cb: u64,
        out_sel_logits: u64,
        out_draft_tokens: u64,
        b: usize,
        softcap: f32,
        use_selector: bool,
    ) -> CudaResult<()> {
        self.candidate_selector_ms(
            stream, block_tokens_ptr, topk_raw_logits, topk_ids, h_proj, pred_cb, succ_cb,
            out_sel_logits, out_draft_tokens, 1, b, softcap, use_selector,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn candidate_selector_ms(
        &self,
        stream: &CudaStream,
        block_tokens_ptr: u64,
        topk_raw_logits: u64,
        topk_ids: u64,
        h_proj: u64,
        pred_cb: u64,
        succ_cb: u64,
        out_sel_logits: u64,
        out_draft_tokens: u64,
        c: usize,
        b: usize,
        softcap: f32,
        use_selector: bool,
    ) -> CudaResult<()> {
        let mut bt = block_tokens_ptr;
        let mut tr = topk_raw_logits;
        let mut ti = topk_ids;
        let mut hp = h_proj;
        let mut pc = pred_cb;
        let mut sc = succ_cb;
        let mut os = out_sel_logits;
        let mut od = out_draft_tokens;
        let mut bi = b as i32;
        let mut cap = softcap;
        let mut us = if use_selector { 1i32 } else { 0i32 };
        let mut params: [*mut c_void; 11] = [
            &mut bt as *mut _ as *mut c_void,
            &mut tr as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut pc as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut os as *mut _ as *mut c_void,
            &mut od as *mut _ as *mut c_void,
            &mut bi as *mut _ as *mut c_void,
            &mut cap as *mut _ as *mut c_void,
            &mut us as *mut _ as *mut c_void,
        ];
        unsafe { self.candidate_selector_fn.launch_pdl((c as u32, 1, 1), (512, 1, 1), 0, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn batch_gumbel_topp_sample(
        &self,
        stream: &CudaStream,
        logits: u64,
        pos_ids: u64,
        scfg: u64,
        out_ids: u64,
        w: usize,
        vocab: usize,
    ) -> CudaResult<()> {
        self.batch_gumbel_topp_sample_ms(stream, logits, pos_ids, scfg, 0, out_ids, w, vocab)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn batch_gumbel_topp_sample_ms(
        &self,
        stream: &CudaStream,
        logits: u64,
        pos_ids: u64,
        scfg: u64,
        stream_ids: u64,
        out_ids: u64,
        w: usize,
        vocab: usize,
    ) -> CudaResult<()> {
        let mut lg = logits;
        let mut pi = pos_ids;
        let mut sc = scfg;
        let mut si = stream_ids;
        let mut oi = out_ids;
        let mut wi = w as i32;
        let mut vo = vocab as i32;
        let mut params: [*mut c_void; 7] = [
            &mut lg as *mut _ as *mut c_void,
            &mut pi as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
            &mut oi as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void,
            &mut vo as *mut _ as *mut c_void,
        ];
        unsafe {
            self.batch_gumbel_topp_sample_fn
                .launch_pdl((w as u32, 1, 1), (1024, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn batch_leviathan_topp_verify(
        &self,
        stream: &CudaStream,
        logits: u64,
        pos_ids: u64,
        scfg: u64,
        descs: u64,
        out_packed: u64,
        w: usize,
        vocab: usize,
    ) -> CudaResult<()> {
        self.batch_leviathan_topp_verify_ms(stream, logits, pos_ids, scfg, 0, descs, out_packed, w, vocab)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn batch_leviathan_topp_verify_ms(
        &self,
        stream: &CudaStream,
        logits: u64,
        pos_ids: u64,
        scfg: u64,
        stream_ids: u64,
        descs: u64,
        out_packed: u64,
        w: usize,
        vocab: usize,
    ) -> CudaResult<()> {
        let mut lg = logits;
        let mut pi = pos_ids;
        let mut sc = scfg;
        let mut si = stream_ids;
        let mut ds = descs;
        let mut op = out_packed;
        let mut wi = w as i32;
        let mut vo = vocab as i32;
        let mut params: [*mut c_void; 8] = [
            &mut lg as *mut _ as *mut c_void,
            &mut pi as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
            &mut ds as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void,
            &mut vo as *mut _ as *mut c_void,
        ];
        unsafe {
            self.batch_leviathan_topp_verify_fn
                .launch_pdl((w as u32, 1, 1), (1024, 1, 1), 0, stream, &mut params)
        }
    }

    /// 2-stage 32-CTA-per-row float4 vectorized Stage 1A + Stage 1B + Stage 2 Gumbel-Max CRN!
    #[allow(clippy::too_many_arguments)]
    pub fn batch_gumbel_topp_fast_ms(
        &self,
        stream: &CudaStream,
        logits: u64,
        part_max: u64,
        part_arg: u64,
        part_z: u64,
        part_cm: u64,
        row_cnt: u64,
        cand_l: u64,
        cand_id: u64,
        pos_ids: u64,
        scfg: u64,
        stream_ids: u64,
        out_ids: u64,
        w: usize,
        vocab: usize,
    ) -> CudaResult<()> {
        let mut lg = logits;
        let mut pm = part_max;
        let mut pa = part_arg;
        let mut pz = part_z;
        let mut pc = part_cm;
        let mut rc = row_cnt;
        let mut cl = cand_l;
        let mut ci = cand_id;
        let mut pi = pos_ids;
        let mut sc = scfg;
        let mut si = stream_ids;
        let mut oi = out_ids;
        let mut wi = w as i32;
        let mut vo = vocab as i32;

        let mut p1a: [*mut c_void; 6] = [
            &mut lg as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut pa as *mut _ as *mut c_void,
            &mut rc as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void,
            &mut vo as *mut _ as *mut c_void,
        ];
        unsafe {
            self.sample_s1a_max_fn
                .launch_pdl((32, w as u32, 1), (256, 1, 1), 0, stream, &mut p1a)?;
        }

        let mut p1b: [*mut c_void; 11] = [
            &mut lg as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
            &mut pz as *mut _ as *mut c_void,
            &mut pc as *mut _ as *mut c_void,
            &mut rc as *mut _ as *mut c_void,
            &mut cl as *mut _ as *mut c_void,
            &mut ci as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void,
            &mut vo as *mut _ as *mut c_void,
        ];
        unsafe {
            self.sample_s1b_cand_fn
                .launch_pdl((32, w as u32, 1), (256, 1, 1), 0, stream, &mut p1b)?;
        }

        let mut p2: [*mut c_void; 14] = [
            &mut lg as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut pa as *mut _ as *mut c_void,
            &mut pz as *mut _ as *mut c_void,
            &mut pc as *mut _ as *mut c_void,
            &mut rc as *mut _ as *mut c_void,
            &mut cl as *mut _ as *mut c_void,
            &mut ci as *mut _ as *mut c_void,
            &mut pi as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
            &mut oi as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void,
            &mut vo as *mut _ as *mut c_void,
        ];
        unsafe {
            self.batch_gumbel_s2_fn
                .launch_pdl((w as u32, 1, 1), (1024, 1, 1), 0, stream, &mut p2)
        }
    }

    /// 2-stage 32-CTA-per-row float4 vectorized Stage 1A + Stage 1B + Stage 2 Leviathan Verifier!
    #[allow(clippy::too_many_arguments)]
    pub fn batch_leviathan_topp_fast_ms(
        &self,
        stream: &CudaStream,
        logits: u64,
        part_max: u64,
        part_arg: u64,
        part_z: u64,
        part_cm: u64,
        row_cnt: u64,
        cand_l: u64,
        cand_id: u64,
        pos_ids: u64,
        scfg: u64,
        stream_ids: u64,
        descs: u64,
        out_packed: u64,
        w: usize,
        vocab: usize,
    ) -> CudaResult<()> {
        let mut lg = logits;
        let mut pm = part_max;
        let mut pa = part_arg;
        let mut pz = part_z;
        let mut pc = part_cm;
        let mut rc = row_cnt;
        let mut cl = cand_l;
        let mut ci = cand_id;
        let mut pi = pos_ids;
        let mut sc = scfg;
        let mut si = stream_ids;
        let mut ds = descs;
        let mut op = out_packed;
        let mut wi = w as i32;
        let mut vo = vocab as i32;

        let mut p1a: [*mut c_void; 6] = [
            &mut lg as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut pa as *mut _ as *mut c_void,
            &mut rc as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void,
            &mut vo as *mut _ as *mut c_void,
        ];
        unsafe {
            self.sample_s1a_max_fn
                .launch_pdl((32, w as u32, 1), (256, 1, 1), 0, stream, &mut p1a)?;
        }

        let mut p1b: [*mut c_void; 11] = [
            &mut lg as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
            &mut pz as *mut _ as *mut c_void,
            &mut pc as *mut _ as *mut c_void,
            &mut rc as *mut _ as *mut c_void,
            &mut cl as *mut _ as *mut c_void,
            &mut ci as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void,
            &mut vo as *mut _ as *mut c_void,
        ];
        unsafe {
            self.sample_s1b_cand_fn
                .launch_pdl((32, w as u32, 1), (256, 1, 1), 0, stream, &mut p1b)?;
        }

        let mut p2: [*mut c_void; 15] = [
            &mut lg as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut pa as *mut _ as *mut c_void,
            &mut pz as *mut _ as *mut c_void,
            &mut pc as *mut _ as *mut c_void,
            &mut rc as *mut _ as *mut c_void,
            &mut cl as *mut _ as *mut c_void,
            &mut ci as *mut _ as *mut c_void,
            &mut pi as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
            &mut ds as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void,
            &mut vo as *mut _ as *mut c_void,
        ];
        unsafe {
            self.batch_leviathan_s2_fn
                .launch_pdl((w as u32, 1, 1), (1024, 1, 1), 0, stream, &mut p2)
        }
    }

    /// Single-stage tiled Gumbel-Max CRN sampler consuming `(tile_max, tile_arg, tile_z)` emitted
    /// directly by `lm_head_{rowfp8,nvfp4}_sample_w*` (eliminates Stage 1A + Stage 1B!).
    #[allow(clippy::too_many_arguments)]
    pub fn batch_gumbel_topp_tiled_ms(
        &self,
        stream: &CudaStream,
        logits: u64,
        tile_max: u64,
        tile_arg: u64,
        tile_z: u64,
        pos_ids: u64,
        scfg: u64,
        stream_ids: u64,
        out_ids: u64,
        w: usize,
        vocab: usize,
    ) -> CudaResult<()> {
        let mut lg = logits;
        let mut tm = tile_max;
        let mut ta = tile_arg;
        let mut tz = tile_z;
        let mut pi = pos_ids;
        let mut sc = scfg;
        let mut si = stream_ids;
        let mut oi = out_ids;
        let mut wi = w as i32;
        let mut vo = vocab as i32;
        let mut params: [*mut c_void; 10] = [
            &mut lg as *mut _ as *mut c_void,
            &mut tm as *mut _ as *mut c_void,
            &mut ta as *mut _ as *mut c_void,
            &mut tz as *mut _ as *mut c_void,
            &mut pi as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
            &mut oi as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void,
            &mut vo as *mut _ as *mut c_void,
        ];
        unsafe {
            self.batch_gumbel_tiled_fn
                .launch_pdl((w as u32, 1, 1), (1024, 1, 1), 0, stream, &mut params)
        }
    }

    /// Single-stage tiled exact Leviathan verifier consuming `(tile_max, tile_arg, tile_z)` emitted
    /// directly by `lm_head_{rowfp8,nvfp4}_sample_w*` (eliminates Stage 1A + Stage 1B!).
    #[allow(clippy::too_many_arguments)]
    pub fn batch_leviathan_topp_tiled_ms(
        &self,
        stream: &CudaStream,
        logits: u64,
        tile_max: u64,
        tile_arg: u64,
        tile_z: u64,
        pos_ids: u64,
        scfg: u64,
        stream_ids: u64,
        descs: u64,
        out_packed: u64,
        w: usize,
        vocab: usize,
    ) -> CudaResult<()> {
        let mut lg = logits;
        let mut tm = tile_max;
        let mut ta = tile_arg;
        let mut tz = tile_z;
        let mut pi = pos_ids;
        let mut sc = scfg;
        let mut si = stream_ids;
        let mut ds = descs;
        let mut op = out_packed;
        let mut wi = w as i32;
        let mut vo = vocab as i32;
        let mut params: [*mut c_void; 11] = [
            &mut lg as *mut _ as *mut c_void,
            &mut tm as *mut _ as *mut c_void,
            &mut ta as *mut _ as *mut c_void,
            &mut tz as *mut _ as *mut c_void,
            &mut pi as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
            &mut ds as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void,
            &mut vo as *mut _ as *mut c_void,
        ];
        unsafe {
            self.batch_leviathan_tiled_fn
                .launch_pdl((w as u32, 1, 1), (1024, 1, 1), 0, stream, &mut params)
        }
    }

    /// Exact Lossless Block Verification (Sun et al., NeurIPS 2024 / arXiv:2403.10444):
    /// Stage 1 computes `(p_draft, p_supp[0..15])` across rows `0..W-2`;
    /// Stage 2 runs exact O(W*16) `rho_d` forward+backward BlockVerify and samples ONLY the
    /// single winning row `acc_len`, writing `out_pair[0] = acc_len`, `out_pair[1] = next_tok`.
    #[allow(clippy::too_many_arguments)]
    pub fn batch_block_verify_topp_tiled(
        &self,
        stream: &CudaStream,
        logits: u64,
        tile_max: u64,
        tile_arg: u64,
        tile_z: u64,
        pos_ids: u64,
        scfg: u64,
        descs: u64,
        row_info: u64,
        out_pair: u64,
        w: usize,
        vocab: usize,
    ) -> CudaResult<()> {
        if !(2..=16).contains(&w) {
            return Err(crate::ffi::CudaError::InvalidArgument(format!(
                "batch_block_verify_topp_tiled requires w in 2..=16, got {w}"
            )));
        }
        let mut lg = logits;
        let mut tm = tile_max;
        let mut ta = tile_arg;
        let mut tz = tile_z;
        let mut sc = scfg;
        let mut ds = descs;
        let mut ri = row_info;
        let mut wi = w as i32;
        let mut vo = vocab as i32;
        let mut p1: [*mut c_void; 9] = [
            &mut lg as *mut _ as *mut c_void,
            &mut tm as *mut _ as *mut c_void,
            &mut ta as *mut _ as *mut c_void,
            &mut tz as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut ds as *mut _ as *mut c_void,
            &mut ri as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void,
            &mut vo as *mut _ as *mut c_void,
        ];
        unsafe {
            self.batch_block_verify_s1_fn.launch_pdl(
                ((w - 1) as u32, 1, 1),
                (1024, 1, 1),
                0,
                stream,
                &mut p1,
            )?;
        }
        let mut pi = pos_ids;
        let mut op = out_pair;
        let mut p2: [*mut c_void; 11] = [
            &mut lg as *mut _ as *mut c_void,
            &mut tm as *mut _ as *mut c_void,
            &mut ta as *mut _ as *mut c_void,
            &mut tz as *mut _ as *mut c_void,
            &mut pi as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut ds as *mut _ as *mut c_void,
            &mut ri as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void,
            &mut vo as *mut _ as *mut c_void,
        ];
        unsafe {
            self.batch_block_verify_s2_fn.launch_pdl(
                (1, 1, 1),
                (1024, 1, 1),
                0,
                stream,
                &mut p2,
            )
        }
    }

    /// Phase 10 (P10-1): Exact Lossless Recursive TreeBlockVerify (`0.0000` TVD)
    /// (`arXiv:2505.12398` + `arXiv:2403.10444` + Reverse-Slack Simplex OT)!
    /// Stage 1 computes `(p_child[0..3], p_supp[0..16])` across all non-leaf rows `0..W-1`;
    /// Stage 2 runs exact iterative TreeBlockVerify in thread 0 and samples ONLY the single winning
    /// row `win_row`, writing `out_buf[0] = n_acc (1..=W)`, `out_buf[1] = next_tok`,
    /// `out_buf[2..2+n_acc] = accepted_slots`.
    #[allow(clippy::too_many_arguments)]
    pub fn batch_tree_block_verify_topp_tiled(
        &self,
        stream: &CudaStream,
        logits: u64,
        tile_max: u64,
        tile_arg: u64,
        tile_z: u64,
        pos_ids: u64,
        scfg: u64,
        descs: u64,
        topo: u64,
        row_info: u64,
        out_buf: u64,
        w: usize,
        vocab: usize,
    ) -> CudaResult<()> {
        if !(2..=16).contains(&w) {
            return Err(crate::ffi::CudaError::InvalidArgument(format!(
                "batch_tree_block_verify_topp_tiled requires w in 2..=16, got {w}"
            )));
        }
        let mut lg = logits;
        let mut tm = tile_max;
        let mut ta = tile_arg;
        let mut tz = tile_z;
        let mut sc = scfg;
        let mut ds = descs;
        let mut ri = row_info;
        let mut wi = w as i32;
        let mut vo = vocab as i32;
        let mut p1: [*mut c_void; 9] = [
            &mut lg as *mut _ as *mut c_void,
            &mut tm as *mut _ as *mut c_void,
            &mut ta as *mut _ as *mut c_void,
            &mut tz as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut ds as *mut _ as *mut c_void,
            &mut ri as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void,
            &mut vo as *mut _ as *mut c_void,
        ];
        unsafe {
            self.batch_tree_block_verify_s1_fn.launch_pdl(
                (w as u32, 1, 1),
                (1024, 1, 1),
                0,
                stream,
                &mut p1,
            )?;
        }
        let mut pi = pos_ids;
        let mut tp = topo;
        let mut ob = out_buf;
        let mut p2: [*mut c_void; 12] = [
            &mut lg as *mut _ as *mut c_void,
            &mut tm as *mut _ as *mut c_void,
            &mut ta as *mut _ as *mut c_void,
            &mut tz as *mut _ as *mut c_void,
            &mut pi as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut ds as *mut _ as *mut c_void,
            &mut tp as *mut _ as *mut c_void,
            &mut ri as *mut _ as *mut c_void,
            &mut ob as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void,
            &mut vo as *mut _ as *mut c_void,
        ];
        unsafe {
            self.batch_tree_block_verify_s2_fn.launch_pdl(
                (1, 1, 1),
                (1024, 1, 1),
                0,
                stream,
                &mut p2,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn batch_argmax(
        &self,
        stream: &CudaStream,
        logits: u64,
        part_vals: u64,
        part_ids: u64,
        out_ids: u64,
        w: usize,
        vocab: usize,
    ) -> CudaResult<()> {
        let mut lg = logits;
        let mut pv = part_vals;
        let mut pi = part_ids;
        let mut wi = w as i32;
        let mut vo = vocab as i32;
        let mut p1: [*mut c_void; 5] = [
            &mut lg as *mut _ as *mut c_void,
            &mut pv as *mut _ as *mut c_void,
            &mut pi as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void,
            &mut vo as *mut _ as *mut c_void,
        ];
        unsafe { self.batch_argmax_s1_fn.launch_pdl((32, w as u32, 1), (256, 1, 1), 0, stream, &mut p1)?; }

        let mut oi = out_ids;
        let mut p2: [*mut c_void; 4] = [
            &mut pv as *mut _ as *mut c_void,
            &mut pi as *mut _ as *mut c_void,
            &mut oi as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void,
        ];
        unsafe { self.batch_argmax_s2_fn.launch_pdl((w as u32, 1, 1), (32, 1, 1), 0, stream, &mut p2) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_rowfp8_strip64_bf16(
        &self,
        stream: &CudaStream,
        x_bf16: u64,
        w_e4m3: u64,
        row_scales: u64,
        softcap: f32,
        out_f32: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> CudaResult<()> {
        assert!((1..=64).contains(&m));
        let mut x = x_bf16;
        let mut w = w_e4m3;
        let mut rs = row_scales;
        let mut cap = softcap;
        let mut o = out_f32;
        let mut mi = m as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 8] = [
            &mut x as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut rs as *mut _ as *mut c_void,
            &mut cap as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        unsafe {
            self.lm_head_strip64_fn.launch(
                (n.div_ceil(128) as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }
}
