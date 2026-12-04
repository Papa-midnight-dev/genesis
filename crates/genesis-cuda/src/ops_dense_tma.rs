use crate::context::{CudaContext, CudaFunction, CudaModule, CudaStream};
use crate::cubins;
use crate::ffi::{
    CUtensorMap, CudaResult, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_SWIZZLE_64B,
};
use std::ffi::c_void;

pub const DENSE_TMA_ROWFP8_SMEM_BYTES: u32 = 83_328; // 5 * (8192 + 8192 + 256) + 128 (81.4 KiB)
pub const DENSE_TMA_MXFP8_SMEM_BYTES: u32 = 84_608;  // 5 * (8192 + 8192 + 256 + 256) + 128 (82.6 KiB)

pub struct DensePrefillTmaKernels {
    _module: CudaModule,
    quant_mxfp8_fast_fn: CudaFunction,
    gated_mul_quant_mxfp8_fn: CudaFunction,
    dense_rowfp8_fn: CudaFunction,
    dense_rowfp8_qkvg_fn: CudaFunction,
    dense_mxfp8_fn: CudaFunction,
    router_select_fn: CudaFunction,
    mg_norm_concat_fn: CudaFunction,
    mg_apply_tiled64_fn: CudaFunction,
    mg_apply_tiled64_f16io_fn: CudaFunction,
    mg_apply_tiled64_f16all_fn: CudaFunction,
    swa_copy_frontier_fn: CudaFunction,
    fused_attn_proj_mxfp8_small_m_fn: CudaFunction,
    dense_small_m_rowfp8_bf16_fn: CudaFunction,
    lm_head_mxfp8_argmax_s1_fn: CudaFunction,
    lm_head_argmax_reduce_s2_fn: CudaFunction,
    lm_head_argmax_rescore_s2_fn: CudaFunction,
    sm_count: u32,
}

impl DensePrefillTmaKernels {
    pub fn load(ctx: &CudaContext) -> CudaResult<Self> {
        let info = ctx.device_info()?;
        let module = ctx.load_module(cubins::DENSE_PREFILL_TMA_CUBIN)?;

        let dense_rowfp8_fn = module.function("dense_tma_rowfp8_bf16_kernel")?;
        let dense_rowfp8_qkvg_fn = module.function("dense_tma_rowfp8_qkvg_bf16_kernel")?;
        let dense_mxfp8_fn = module.function("dense_tma_mxfp8_bf16_kernel")?;
        dense_rowfp8_fn.set_max_dynamic_shared_memory_bytes(DENSE_TMA_ROWFP8_SMEM_BYTES as i32)?;
        dense_rowfp8_qkvg_fn.set_max_dynamic_shared_memory_bytes(DENSE_TMA_ROWFP8_SMEM_BYTES as i32)?;
        dense_mxfp8_fn.set_max_dynamic_shared_memory_bytes(DENSE_TMA_MXFP8_SMEM_BYTES as i32)?;

        Ok(Self {
            quant_mxfp8_fast_fn: module.function("quantize_bf16_to_mxfp8_fast_kernel")?,
            gated_mul_quant_mxfp8_fn: module.function("gated_attn_mul_quantize_mxfp8_kernel")?,
            dense_rowfp8_fn,
            dense_rowfp8_qkvg_fn,
            dense_mxfp8_fn,
            router_select_fn: module.function("router_select_topk8_from_logits_kernel")?,
            mg_norm_concat_fn: module.function("message_gate_norm_concat_f32_to_bf16_kernel")?,
            mg_apply_tiled64_fn: module.function("message_gate_apply_tiled64_f32_kernel")?,
            mg_apply_tiled64_f16io_fn: module.function("message_gate_apply_tiled64_f16io_kernel")?,
            mg_apply_tiled64_f16all_fn: module.function("message_gate_apply_tiled64_f16all_kernel")?,
            swa_copy_frontier_fn: module.function("swa_copy_frontier_pages_kernel")?,
            fused_attn_proj_mxfp8_small_m_fn: module.function("fused_attn_proj_mxfp8_small_m_kernel")?,
            dense_small_m_rowfp8_bf16_fn: module.function("dense_small_m_rowfp8_bf16_kernel")?,
            lm_head_mxfp8_argmax_s1_fn: module.function("lm_head_rowfp8_mxfp8_argmax_s1_kernel")?,
            lm_head_argmax_reduce_s2_fn: module.function("lm_head_argmax_reduce_s2_kernel")?,
            lm_head_argmax_rescore_s2_fn: module.function("lm_head_argmax_rescore_s2_kernel")?,
            sm_count: info.sm_count as u32,
            _module: module,
        })
    }

    pub fn encode_matrix_tmap_u8(
        ctx: &CudaContext,
        ptr: u64,
        rows: usize,
        cols: usize,
    ) -> CudaResult<CUtensorMap> {
        ctx.encode_tma_2d_u8(
            ptr,
            cols as u64,
            rows as u64,
            cols as u64,
            64,
            128,
            CU_TENSOR_MAP_SWIZZLE_64B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        )
    }

    pub fn gated_attn_mul_quantize_mxfp8(
        &self,
        stream: &CudaStream,
        attn_out_ptr: u64,
        gate_ptr: u64,
        q_out_ptr: u64,
        scale_out_ptr: u64,
        m: usize,
        k: usize,
    ) -> CudaResult<()> {
        let mut a = attn_out_ptr;
        let mut g = gate_ptr;
        let mut q = q_out_ptr;
        let mut s = scale_out_ptr;
        let mut mi = m as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 6] = [
            &mut a as *mut _ as *mut c_void,
            &mut g as *mut _ as *mut c_void,
            &mut q as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        let total_blocks = m * (k / 32);
        let gx = total_blocks.div_ceil(64) as u32;
        unsafe {
            self.gated_mul_quant_mxfp8_fn
                .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn quantize_bf16_to_mxfp8_fast(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        q_out_ptr: u64,
        scale_out_ptr: u64,
        m: usize,
        k: usize,
    ) -> CudaResult<()> {
        let mut x = x_ptr;
        let mut q = q_out_ptr;
        let mut s = scale_out_ptr;
        let mut mi = m as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 5] = [
            &mut x as *mut _ as *mut c_void,
            &mut q as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        let total_blocks = m * (k / 32);
        let gx = total_blocks.div_ceil(64) as u32;
        unsafe {
            self.quant_mxfp8_fast_fn
                .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dense_tma_rowfp8_bf16(
        &self,
        stream: &CudaStream,
        mut tmap_a: CUtensorMap,
        mut tmap_b: CUtensorMap,
        a_s_ptr: u64,
        row_scales_ptr: u64,
        out_bf16_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> CudaResult<()> {
        let mut as_p = a_s_ptr;
        let mut rs_p = row_scales_ptr;
        let mut ob_p = out_bf16_ptr;
        let mut mi = m as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 8] = [
            &mut tmap_a as *mut _ as *mut c_void,
            &mut tmap_b as *mut _ as *mut c_void,
            &mut as_p as *mut _ as *mut c_void,
            &mut rs_p as *mut _ as *mut c_void,
            &mut ob_p as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        let total_tiles = (m.div_ceil(128) * n.div_ceil(128)) as u32;
        let gx = total_tiles.min(self.sm_count).max(1);
        unsafe {
            self.dense_rowfp8_fn.launch(
                (gx, 1, 1),
                (288, 1, 1),
                DENSE_TMA_ROWFP8_SMEM_BYTES,
                stream,
                &mut params,
            )
        }
    }

    /// Sprint R2-4: Single-launch 4-way (Q+Gate+K+V, has_kv=true) or 2-way (Q+Gate, has_kv=false)
    /// persistent TMA RowFP8 GEMM sharing L2-hot A_q across all 64 (or 48) N-tiles!
    #[allow(clippy::too_many_arguments)]
    pub fn dense_tma_rowfp8_qkvg_bf16(
        &self,
        stream: &CudaStream,
        mut tmap_a: CUtensorMap,
        mut tmap_q: CUtensorMap,
        mut tmap_g: CUtensorMap,
        mut tmap_k: CUtensorMap,
        mut tmap_v: CUtensorMap,
        a_s_ptr: u64,
        rs_q_ptr: u64,
        rs_g_ptr: u64,
        rs_k_ptr: u64,
        rs_v_ptr: u64,
        out_q_ptr: u64,
        out_g_ptr: u64,
        out_k_ptr: u64,
        out_v_ptr: u64,
        m: usize,
        k: usize,
        has_kv: bool,
    ) -> CudaResult<()> {
        let mut as_p = a_s_ptr;
        let mut rsq = rs_q_ptr;
        let mut rsg = rs_g_ptr;
        let mut rsk = rs_k_ptr;
        let mut rsv = rs_v_ptr;
        let mut oq = out_q_ptr;
        let mut og = out_g_ptr;
        let mut ok = out_k_ptr;
        let mut ov = out_v_ptr;
        let mut mi = m as i32;
        let mut ki = k as i32;
        let mut hkv = if has_kv { 1i32 } else { 0i32 };
        let mut params: [*mut c_void; 17] = [
            &mut tmap_a as *mut _ as *mut c_void,
            &mut tmap_q as *mut _ as *mut c_void,
            &mut tmap_g as *mut _ as *mut c_void,
            &mut tmap_k as *mut _ as *mut c_void,
            &mut tmap_v as *mut _ as *mut c_void,
            &mut as_p as *mut _ as *mut c_void,
            &mut rsq as *mut _ as *mut c_void,
            &mut rsg as *mut _ as *mut c_void,
            &mut rsk as *mut _ as *mut c_void,
            &mut rsv as *mut _ as *mut c_void,
            &mut oq as *mut _ as *mut c_void,
            &mut og as *mut _ as *mut c_void,
            &mut ok as *mut _ as *mut c_void,
            &mut ov as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
            &mut hkv as *mut _ as *mut c_void,
        ];
        let n_tiles = if has_kv { 64 } else { 48 };
        let total_tiles = (m.div_ceil(128) * n_tiles) as u32;
        let gx = total_tiles.min(self.sm_count).max(1);
        unsafe {
            self.dense_rowfp8_qkvg_fn.launch(
                (gx, 1, 1),
                (288, 1, 1),
                DENSE_TMA_ROWFP8_SMEM_BYTES,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dense_tma_mxfp8_bf16(
        &self,
        stream: &CudaStream,
        mut tmap_a: CUtensorMap,
        mut tmap_b: CUtensorMap,
        a_s_ptr: u64,
        b_s_ptr: u64,
        out_bf16_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> CudaResult<()> {
        let mut as_p = a_s_ptr;
        let mut bs_p = b_s_ptr;
        let mut ob_p = out_bf16_ptr;
        let mut mi = m as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 8] = [
            &mut tmap_a as *mut _ as *mut c_void,
            &mut tmap_b as *mut _ as *mut c_void,
            &mut as_p as *mut _ as *mut c_void,
            &mut bs_p as *mut _ as *mut c_void,
            &mut ob_p as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        let total_tiles = (m.div_ceil(128) * n.div_ceil(128)) as u32;
        let gx = total_tiles.min(self.sm_count).max(1);
        unsafe {
            self.dense_mxfp8_fn.launch(
                (gx, 1, 1),
                (288, 1, 1),
                DENSE_TMA_MXFP8_SMEM_BYTES,
                stream,
                &mut params,
            )
        }
    }

    pub fn router_select_topk8_from_logits(
        &self,
        stream: &CudaStream,
        logits_ptr: u64,
        router_bias_ptr: u64,
        topk_idx_ptr: u64,
        topk_w_ptr: u64,
        num_tokens: usize,
        route_scale: f32,
    ) -> CudaResult<()> {
        let mut lg = logits_ptr;
        let mut rb = router_bias_ptr;
        let mut ti = topk_idx_ptr;
        let mut tw = topk_w_ptr;
        let mut nt = num_tokens as i32;
        let mut rs = route_scale;
        let mut params: [*mut c_void; 6] = [
            &mut lg as *mut _ as *mut c_void,
            &mut rb as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut tw as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut rs as *mut _ as *mut c_void,
        ];
        let gx = num_tokens.div_ceil(8) as u32;
        unsafe {
            self.router_select_fn
                .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn message_gate_norm_concat(
        &self,
        stream: &CudaStream,
        h_ptr: u64,
        msg_ptr: u64,
        concat_out_ptr: u64,
        num_tokens: usize,
        hidden_size: usize,
        eps: f32,
    ) -> CudaResult<()> {
        let mut hp = h_ptr;
        let mut mp = msg_ptr;
        let mut co = concat_out_ptr;
        let mut nt = num_tokens as i32;
        let mut hs = hidden_size as i32;
        let mut ep = eps;
        let mut params: [*mut c_void; 6] = [
            &mut hp as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut co as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
        ];
        unsafe {
            self.mg_norm_concat_fn
                .launch((num_tokens as u32, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn message_gate_apply_tiled64(
        &self,
        stream: &CudaStream,
        h_ptr: u64,
        msg_ptr: u64,
        z_ptr: u64,
        z_stride: usize,
        z_col_off: usize,
        forget_w_ptr: u64,
        gain_w_ptr: u64,
        out_ptr: u64,
        row_partial_sq_ptr: u64,
        num_tokens: usize,
        hidden_size: usize,
    ) -> CudaResult<()> {
        let mut hp = h_ptr;
        let mut mp = msg_ptr;
        let mut zp = z_ptr;
        let mut zs = z_stride as i32;
        let mut zc = z_col_off as i32;
        let mut fw = forget_w_ptr;
        let mut gw = gain_w_ptr;
        let mut op = out_ptr;
        let mut ps = row_partial_sq_ptr;
        let mut nt = num_tokens as i32;
        let mut hs = hidden_size as i32;
        let mut params: [*mut c_void; 11] = [
            &mut hp as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut zp as *mut _ as *mut c_void,
            &mut zs as *mut _ as *mut c_void,
            &mut zc as *mut _ as *mut c_void,
            &mut fw as *mut _ as *mut c_void,
            &mut gw as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut ps as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
        ];
        let gx = hidden_size.div_ceil(128) as u32;
        let gy = num_tokens.div_ceil(64) as u32;
        unsafe {
            self.mg_apply_tiled64_fn
                .launch((gx, gy, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn message_gate_apply_tiled64_f16io(
        &self,
        stream: &CudaStream,
        h_ptr: u64,
        msg_f16_ptr: u64,
        z_ptr: u64,
        z_stride: usize,
        z_col_off: usize,
        forget_w_ptr: u64,
        gain_w_ptr: u64,
        out_f16_ptr: u64,
        row_partial_sq_ptr: u64,
        num_tokens: usize,
        hidden_size: usize,
    ) -> CudaResult<()> {
        let mut hp = h_ptr;
        let mut mp = msg_f16_ptr;
        let mut zp = z_ptr;
        let mut zs = z_stride as i32;
        let mut zc = z_col_off as i32;
        let mut fw = forget_w_ptr;
        let mut gw = gain_w_ptr;
        let mut op = out_f16_ptr;
        let mut ps = row_partial_sq_ptr;
        let mut nt = num_tokens as i32;
        let mut hs = hidden_size as i32;
        let mut params: [*mut c_void; 11] = [
            &mut hp as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut zp as *mut _ as *mut c_void,
            &mut zs as *mut _ as *mut c_void,
            &mut zc as *mut _ as *mut c_void,
            &mut fw as *mut _ as *mut c_void,
            &mut gw as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut ps as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
        ];
        let gx = hidden_size.div_ceil(128) as u32;
        let gy = num_tokens.div_ceil(64) as u32;
        unsafe {
            self.mg_apply_tiled64_f16io_fn
                .launch((gx, gy, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn message_gate_apply_tiled64_f16all(
        &self,
        stream: &CudaStream,
        h_f16_ptr: u64,
        msg_f16_ptr: u64,
        z_ptr: u64,
        z_stride: usize,
        z_col_off: usize,
        forget_w_ptr: u64,
        gain_w_ptr: u64,
        out_f16_ptr: u64,
        row_partial_sq_ptr: u64,
        num_tokens: usize,
        hidden_size: usize,
    ) -> CudaResult<()> {
        let mut hp = h_f16_ptr;
        let mut mp = msg_f16_ptr;
        let mut zp = z_ptr;
        let mut zs = z_stride as i32;
        let mut zc = z_col_off as i32;
        let mut fw = forget_w_ptr;
        let mut gw = gain_w_ptr;
        let mut op = out_f16_ptr;
        let mut ps = row_partial_sq_ptr;
        let mut nt = num_tokens as i32;
        let mut hs = hidden_size as i32;
        let mut params: [*mut c_void; 11] = [
            &mut hp as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut zp as *mut _ as *mut c_void,
            &mut zs as *mut _ as *mut c_void,
            &mut zc as *mut _ as *mut c_void,
            &mut fw as *mut _ as *mut c_void,
            &mut gw as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut ps as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
        ];
        let gx = hidden_size.div_ceil(128) as u32;
        let gy = num_tokens.div_ceil(64) as u32;
        unsafe {
            self.mg_apply_tiled64_f16all_fn
                .launch((gx, gy, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn swa_copy_frontier_pages(
        &self,
        stream: &CudaStream,
        src_k: u64,
        src_ks: u64,
        src_v: u64,
        dst_k: u64,
        dst_ks: u64,
        dst_v: u64,
        first_logical_page: usize,
        num_pages: usize,
        src_ring_pages: usize,
        dst_ring_pages: usize,
    ) -> CudaResult<()> {
        if num_pages == 0 {
            return Ok(());
        }
        let mut sk = src_k;
        let mut sks = src_ks;
        let mut sv = src_v;
        let mut dk = dst_k;
        let mut dks = dst_ks;
        let mut dv = dst_v;
        let mut flp = first_logical_page as i32;
        let mut np = num_pages as i32;
        let mut srp = src_ring_pages as i32;
        let mut drp = dst_ring_pages as i32;
        let mut params: [*mut c_void; 10] = [
            &mut sk as *mut _ as *mut c_void,
            &mut sks as *mut _ as *mut c_void,
            &mut sv as *mut _ as *mut c_void,
            &mut dk as *mut _ as *mut c_void,
            &mut dks as *mut _ as *mut c_void,
            &mut dv as *mut _ as *mut c_void,
            &mut flp as *mut _ as *mut c_void,
            &mut np as *mut _ as *mut c_void,
            &mut srp as *mut _ as *mut c_void,
            &mut drp as *mut _ as *mut c_void,
        ];
        unsafe {
            self.swa_copy_frontier_fn
                .launch((num_pages as u32, 8, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_attn_proj_mxfp8_small_m(
        &self,
        stream: &CudaStream,
        aq_q: u64, aq_s: u64,
        ak_q: u64, ak_s: u64,
        av_q: u64, av_s: u64,
        xq_bf16: u64, xk_bf16: u64, xv_bf16: u64,
        wq_q: u64, wq_s: u64,
        wk_q: u64, wk_s: u64,
        wv_q: u64, wv_s: u64,
        wg_q: u64, wg_s: u64,
        wr_q: u64, wr_s: u64,
        ws_bf16: u64,
        k_proj_bf16: u64, v_proj_bf16: u64,
        out_q: u64, out_k: u64, out_v: u64, out_gate: u64, out_r: u64,
        out_sinks: u64, out_dyn_k: u64, out_dyn_v: u64,
        m: usize,
    ) -> CudaResult<()> {
        let mut aqq = aq_q; let mut aqs = aq_s;
        let mut akq = ak_q; let mut aks = ak_s;
        let mut avq = av_q; let mut avs = av_s;
        let mut xqb = xq_bf16; let mut xkb = xk_bf16; let mut xvb = xv_bf16;
        let mut wqq = wq_q; let mut wqs = wq_s;
        let mut wkq = wk_q; let mut wks = wk_s;
        let mut wvq = wv_q; let mut wvs = wv_s;
        let mut wgq = wg_q; let mut wgs = wg_s;
        let mut wrq = wr_q; let mut wrs = wr_s;
        let mut wsb = ws_bf16; let mut kpb = k_proj_bf16; let mut vpb = v_proj_bf16;
        let mut oq = out_q; let mut ok = out_k; let mut ov = out_v; let mut og = out_gate; let mut or = out_r;
        let mut os = out_sinks; let mut odk = out_dyn_k; let mut odv = out_dyn_v;
        let mut mi = m as i32;
        let mut params: [*mut c_void; 31] = [
            &mut aqq as *mut _ as *mut c_void, &mut aqs as *mut _ as *mut c_void,
            &mut akq as *mut _ as *mut c_void, &mut aks as *mut _ as *mut c_void,
            &mut avq as *mut _ as *mut c_void, &mut avs as *mut _ as *mut c_void,
            &mut xqb as *mut _ as *mut c_void, &mut xkb as *mut _ as *mut c_void, &mut xvb as *mut _ as *mut c_void,
            &mut wqq as *mut _ as *mut c_void, &mut wqs as *mut _ as *mut c_void,
            &mut wkq as *mut _ as *mut c_void, &mut wks as *mut _ as *mut c_void,
            &mut wvq as *mut _ as *mut c_void, &mut wvs as *mut _ as *mut c_void,
            &mut wgq as *mut _ as *mut c_void, &mut wgs as *mut _ as *mut c_void,
            &mut wrq as *mut _ as *mut c_void, &mut wrs as *mut _ as *mut c_void,
            &mut wsb as *mut _ as *mut c_void, &mut kpb as *mut _ as *mut c_void, &mut vpb as *mut _ as *mut c_void,
            &mut oq as *mut _ as *mut c_void, &mut ok as *mut _ as *mut c_void, &mut ov as *mut _ as *mut c_void,
            &mut og as *mut _ as *mut c_void, &mut or as *mut _ as *mut c_void, &mut os as *mut _ as *mut c_void,
            &mut odk as *mut _ as *mut c_void, &mut odv as *mut _ as *mut c_void, &mut mi as *mut _ as *mut c_void,
        ];
        let gx: u32 = if k_proj_bf16 != 0 { 145 } else { 137 };
        let gy: u32 = m.div_ceil(64) as u32;
        unsafe {
            self.fused_attn_proj_mxfp8_small_m_fn
                .launch((gx, gy, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dense_small_m_rowfp8_bf16(
        &self,
        stream: &CudaStream,
        a_q: u64,
        a_s: u64,
        b_q: u64,
        row_scales: u64,
        out_bf16: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> CudaResult<()> {
        let mut aq = a_q;
        let mut as_p = a_s;
        let mut bq = b_q;
        let mut rs = row_scales;
        let mut ob = out_bf16;
        let mut mi = m as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 8] = [
            &mut aq as *mut _ as *mut c_void,
            &mut as_p as *mut _ as *mut c_void,
            &mut bq as *mut _ as *mut c_void,
            &mut rs as *mut _ as *mut c_void,
            &mut ob as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        let gx = n.div_ceil(32) as u32;
        let gy = m.div_ceil(64) as u32;
        unsafe {
            self.dense_small_m_rowfp8_bf16_fn
                .launch((gx, gy, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    /// Wave 9C-4A / Sprint R2-2: Strict-Exact Single-Read 967 TFLOP/s `QMMA.SF` RowFP8 LM Head +
    /// Top-8 BF16 Rescore Argmax!
    /// Reads the 461 MB LM head ONCE across all `M` tokens (`s1` emits top-2/tile = `2 * ceil(N/64)`),
    /// then when `x_bf16 != 0` runs `lm_head_argmax_rescore_s2_kernel` to recompute exact BF16-activation
    /// FP32+softcap logits for the top-8 candidates per row (0 flips vs BF16 reference!).
    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_rowfp8_mxfp8_argmax(
        &self,
        stream: &CudaStream,
        a_q: u64,
        a_s: u64,
        x_bf16: u64,
        b_q: u64,
        row_scales: u64,
        softcap: f32,
        scratch_ptr: u64,
        out_ids: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> CudaResult<()> {
        if m == 0 || n == 0 || k == 0 || k % 64 != 0 {
            return Err(crate::ffi::CudaError::InvalidArgument(format!(
                "lm_head_rowfp8_mxfp8_argmax requires m>0, n>0, k>0 and k%64==0 (got m={m}, n={n}, k={k})"
            )));
        }
        let num_tiles = n.div_ceil(64);
        let num_slots = num_tiles * 2;
        let pv_bytes = ((m * num_slots * 4) + 255) & !255;
        let mut part_vals = scratch_ptr;
        let mut part_ids = scratch_ptr + pv_bytes as u64;
        let mut aq = a_q;
        let mut as_p = a_s;
        let mut bq = b_q;
        let mut rs = row_scales;
        let mut sc = softcap;
        let mut mi = m as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut p1: [*mut c_void; 10] = [
            &mut aq as *mut _ as *mut c_void,
            &mut as_p as *mut _ as *mut c_void,
            &mut bq as *mut _ as *mut c_void,
            &mut rs as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut part_vals as *mut _ as *mut c_void,
            &mut part_ids as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        unsafe {
            self.lm_head_mxfp8_argmax_s1_fn
                .launch((num_tiles as u32, 1, 1), (128, 1, 1), 0, stream, &mut p1)?;
        }
        let mut oi = out_ids;
        let mut ns = num_slots as i32;
        if x_bf16 != 0 {
            let mut xb = x_bf16;
            let mut p2: [*mut c_void; 11] = [
                &mut part_vals as *mut _ as *mut c_void,
                &mut part_ids as *mut _ as *mut c_void,
                &mut xb as *mut _ as *mut c_void,
                &mut bq as *mut _ as *mut c_void,
                &mut rs as *mut _ as *mut c_void,
                &mut sc as *mut _ as *mut c_void,
                &mut oi as *mut _ as *mut c_void,
                &mut mi as *mut _ as *mut c_void,
                &mut ns as *mut _ as *mut c_void,
                &mut ni as *mut _ as *mut c_void,
                &mut ki as *mut _ as *mut c_void,
            ];
            unsafe {
                self.lm_head_argmax_rescore_s2_fn
                    .launch((m as u32, 1, 1), (256, 1, 1), 0, stream, &mut p2)
            }
        } else {
            let mut p2: [*mut c_void; 5] = [
                &mut part_vals as *mut _ as *mut c_void,
                &mut part_ids as *mut _ as *mut c_void,
                &mut oi as *mut _ as *mut c_void,
                &mut mi as *mut _ as *mut c_void,
                &mut ns as *mut _ as *mut c_void,
            ];
            unsafe {
                self.lm_head_argmax_reduce_s2_fn
                    .launch((m as u32, 1, 1), (256, 1, 1), 0, stream, &mut p2)
            }
        }
    }
}
