use crate::context::{CudaContext, CudaFunction, CudaModule, CudaStream};
use crate::cubins;
use crate::ffi::CudaResult;
use std::ffi::c_void;

/// Per-stream GPU pointer & sequence metadata uploaded ONCE per multi-stream verify step.
/// Layout MUST match `struct MsStreamDesc` in `kernels/multi_stream.cu` bit-for-bit!
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MsStreamDesc {
    pub page_table: u64,
    pub conv_base: u64,
    pub tape_base: u64,
    pub tap_base: u64,
    pub swa_k_base: u64,
    pub swa_v_base: u64,
    pub swa_ks_base: u64,
    pub seq_len: i32,
    pub tok_off: i32,
    pub tok_len: i32,
    pub _pad: i32,
}

/// Per-token routing metadata uploaded ONCE per multi-stream verify step (`<= 32` tokens).
/// Layout MUST match `struct MsTokenMeta` in `kernels/multi_stream.cu` bit-for-bit!
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MsTokenMeta {
    pub stream_idx: i32,
    pub local_idx: i32,
    pub abs_pos: i32,
    pub _pad: i32,
}

/// Clean-sheet single-launch SM120a multi-stream continuous-batching kernels (`C = 2..32`, `T <= 128`).
pub struct MultiStreamKernels {
    _module: CudaModule,
    qkvr_sconv_kv_fn: CudaFunction,
    short_global_fn: CudaFunction,
    short_swa_fn: CudaFunction,
    splitk_global_fn: CudaFunction,
    qpack_global_fn: CudaFunction,
    qpack_swa_fn: CudaFunction,
    post_attn_sconv_fn: CudaFunction,
    moe_scatter_sconv_fn: CudaFunction,
    post_mlp_sconv_fn: CudaFunction,
    copy_final_tap_fn: CudaFunction,
}

impl MultiStreamKernels {
    pub fn load(ctx: &CudaContext) -> CudaResult<Self> {
        let module = ctx.load_module(cubins::MULTI_STREAM_CUBIN)?;
        Ok(Self {
            qkvr_sconv_kv_fn: module.function("ms_qkvr_sconv_clip_kv_append_kernel")?,
            short_global_fn: module.function("ms_flash_decode_short_global_fp8_kernel")?,
            short_swa_fn: module.function("ms_flash_decode_short_swa_fp8_kernel")?,
            splitk_global_fn: module.function("ms_flash_decode_splitk_global_fp8_kernel")?,
            qpack_global_fn: module.function("ms_flash_decode_qpack_global_fp8_kernel")?,
            qpack_swa_fn: module.function("ms_flash_decode_qpack_swa_fp8_kernel")?,
            post_attn_sconv_fn: module.function("ms_post_attn_sconv4_resid_tape_kernel")?,
            moe_scatter_sconv_fn: module.function("ms_moe_scatter_sconv4_resid_tap_kernel")?,
            post_mlp_sconv_fn: module.function("ms_post_mlp_sconv4_resid_tap_kernel")?,
            copy_final_tap_fn: module.function("ms_copy_final_dflash_tap_kernel")?,
            _module: module,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qkvr_sconv_clip_kv_append(
        &self,
        stream: &CudaStream,
        q: u64,
        q_scale: u64,
        r: u64,
        r_scale: u64,
        k_raw: u64,
        k_sw: u64,
        k_dyn_w: u64,
        v_raw: u64,
        v_sw: u64,
        v_dyn_w: u64,
        ancestors: u64,
        g_k_pages: u64,
        g_k_scales: u64,
        g_v_pages: u64,
        streams: u64,
        tok_meta: u64,
        t: usize,
        visit_idx: usize,
        is_global: bool,
        swa_idx: usize,
        swa_ring_pages: usize,
        qk_thresh: f32,
        rel_thresh: f32,
        log_alpha: f32,
        log_n_floor: f32,
        eps: f32,
    ) -> CudaResult<()> {
        let mut qp = q;
        let mut qsp = q_scale;
        let mut rp = r;
        let mut rsp = r_scale;
        let mut kr = k_raw;
        let mut ksw = k_sw;
        let mut kdw = k_dyn_w;
        let mut vr = v_raw;
        let mut vsw = v_sw;
        let mut vdw = v_dyn_w;
        let mut anc = ancestors;
        let mut gkp = g_k_pages;
        let mut gks = g_k_scales;
        let mut gvp = g_v_pages;
        let mut st = streams;
        let mut tm = tok_meta;
        let mut ti = t as i32;
        let mut vi = visit_idx as i32;
        let mut ig = i32::from(is_global);
        let mut si = swa_idx as i32;
        let mut srp = swa_ring_pages as i32;
        let mut qkt = qk_thresh;
        let mut rlt = rel_thresh;
        let mut la = log_alpha;
        let mut lnf = log_n_floor;
        let mut ep = eps;
        let mut params: [*mut c_void; 26] = [
            &mut qp as *mut _ as *mut c_void,
            &mut qsp as *mut _ as *mut c_void,
            &mut rp as *mut _ as *mut c_void,
            &mut rsp as *mut _ as *mut c_void,
            &mut kr as *mut _ as *mut c_void,
            &mut ksw as *mut _ as *mut c_void,
            &mut kdw as *mut _ as *mut c_void,
            &mut vr as *mut _ as *mut c_void,
            &mut vsw as *mut _ as *mut c_void,
            &mut vdw as *mut _ as *mut c_void,
            &mut anc as *mut _ as *mut c_void,
            &mut gkp as *mut _ as *mut c_void,
            &mut gks as *mut _ as *mut c_void,
            &mut gvp as *mut _ as *mut c_void,
            &mut st as *mut _ as *mut c_void,
            &mut tm as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut vi as *mut _ as *mut c_void,
            &mut ig as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
            &mut srp as *mut _ as *mut c_void,
            &mut qkt as *mut _ as *mut c_void,
            &mut rlt as *mut _ as *mut c_void,
            &mut la as *mut _ as *mut c_void,
            &mut lnf as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
        ];
        unsafe {
            self.qkvr_sconv_kv_fn
                .launch_pdl((40, t as u32, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_decode_short_global(
        &self,
        stream: &CudaStream,
        q: u64,
        r: u64,
        rel_proj_t: u64,
        sinks: u64,
        g_k_pages: u64,
        g_k_scales: u64,
        g_v_pages: u64,
        streams: u64,
        tok_meta: u64,
        gate_attn: u64,
        out: u64,
        t: usize,
        rel_extent: usize,
        out_h16_scale: f32,
    ) -> CudaResult<()> {
        let mut qp = q;
        let mut rp = r;
        let mut rpt = rel_proj_t;
        let mut sp = sinks;
        let mut gkp = g_k_pages;
        let mut gks = g_k_scales;
        let mut gvp = g_v_pages;
        let mut st = streams;
        let mut tm = tok_meta;
        let mut ga = gate_attn;
        let mut op = out;
        let mut ti = t as i32;
        let mut re = rel_extent as i32;
        let mut ohs = out_h16_scale;
        let mut params: [*mut c_void; 14] = [
            &mut qp as *mut _ as *mut c_void,
            &mut rp as *mut _ as *mut c_void,
            &mut rpt as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut gkp as *mut _ as *mut c_void,
            &mut gks as *mut _ as *mut c_void,
            &mut gvp as *mut _ as *mut c_void,
            &mut st as *mut _ as *mut c_void,
            &mut tm as *mut _ as *mut c_void,
            &mut ga as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut re as *mut _ as *mut c_void,
            &mut ohs as *mut _ as *mut c_void,
        ];
        unsafe {
            self.short_global_fn
                .launch_pdl((8, t as u32, 1), (768, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_decode_short_swa(
        &self,
        stream: &CudaStream,
        q: u64,
        r: u64,
        rel_proj_t: u64,
        sinks: u64,
        streams: u64,
        tok_meta: u64,
        gate_attn: u64,
        out: u64,
        t: usize,
        swa_idx: usize,
        window_size: usize,
        swa_ring_pages: usize,
        rel_extent: usize,
        out_h16_scale: f32,
    ) -> CudaResult<()> {
        let mut qp = q;
        let mut rp = r;
        let mut rpt = rel_proj_t;
        let mut sp = sinks;
        let mut st = streams;
        let mut tm = tok_meta;
        let mut ga = gate_attn;
        let mut op = out;
        let mut ti = t as i32;
        let mut si = swa_idx as i32;
        let mut ws = window_size as i32;
        let mut srp = swa_ring_pages as i32;
        let mut re = rel_extent as i32;
        let mut ohs = out_h16_scale;
        let mut params: [*mut c_void; 14] = [
            &mut qp as *mut _ as *mut c_void,
            &mut rp as *mut _ as *mut c_void,
            &mut rpt as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut st as *mut _ as *mut c_void,
            &mut tm as *mut _ as *mut c_void,
            &mut ga as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
            &mut ws as *mut _ as *mut c_void,
            &mut srp as *mut _ as *mut c_void,
            &mut re as *mut _ as *mut c_void,
            &mut ohs as *mut _ as *mut c_void,
        ];
        unsafe {
            self.short_swa_fn
                .launch_pdl((8, t as u32, 1), (768, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_decode_splitk_global(
        &self,
        stream: &CudaStream,
        q: u64,
        r: u64,
        rel_proj_t: u64,
        sinks: u64,
        g_k_pages: u64,
        g_k_scales: u64,
        g_v_pages: u64,
        streams: u64,
        tok_meta: u64,
        part_m: u64,
        part_l: u64,
        part_o: u64,
        t: usize,
        num_splits: usize,
        rel_extent: usize,
    ) -> CudaResult<()> {
        let mut qp = q;
        let mut rp = r;
        let mut rpt = rel_proj_t;
        let mut sp = sinks;
        let mut gkp = g_k_pages;
        let mut gks = g_k_scales;
        let mut gvp = g_v_pages;
        let mut st = streams;
        let mut tm = tok_meta;
        let mut pm = part_m;
        let mut pl = part_l;
        let mut po = part_o;
        let mut ti = t as i32;
        let mut ns = num_splits as i32;
        let mut re = rel_extent as i32;
        let mut params: [*mut c_void; 15] = [
            &mut qp as *mut _ as *mut c_void,
            &mut rp as *mut _ as *mut c_void,
            &mut rpt as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut gkp as *mut _ as *mut c_void,
            &mut gks as *mut _ as *mut c_void,
            &mut gvp as *mut _ as *mut c_void,
            &mut st as *mut _ as *mut c_void,
            &mut tm as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut pl as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut ns as *mut _ as *mut c_void,
            &mut re as *mut _ as *mut c_void,
        ];
        unsafe {
            self.splitk_global_fn
                .launch_pdl((8, num_splits as u32, t as u32), (768, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn post_attn_sconv4_resid_tape(
        &self,
        stream: &CudaStream,
        wo_out: u64,
        attn_sconv: u64,
        ancestors: u64,
        resid_in: u64,
        block_state_dst: u64,
        resid_out: u64,
        streams: u64,
        tok_meta: u64,
        t: usize,
        c_cap: usize,
        visit_idx: usize,
        hidden_size: usize,
    ) -> CudaResult<()> {
        if t == 0 || t > 512 {
            return Err(crate::ffi::CudaError::InvalidArgument(format!(
                "post_attn_sconv4_resid_tape requires 1 <= t <= 512, got {t}"
            )));
        }
        let mut wo = wo_out;
        let mut asc = attn_sconv;
        let mut anc = ancestors;
        let mut ri = resid_in;
        let mut bsd = block_state_dst;
        let mut ro = resid_out;
        let mut st = streams;
        let mut tm = tok_meta;
        let mut ti = t as i32;
        let mut vi = visit_idx as i32;
        let mut hs = hidden_size as i32;
        let mut params: [*mut c_void; 11] = [
            &mut wo as *mut _ as *mut c_void,
            &mut asc as *mut _ as *mut c_void,
            &mut anc as *mut _ as *mut c_void,
            &mut ri as *mut _ as *mut c_void,
            &mut bsd as *mut _ as *mut c_void,
            &mut ro as *mut _ as *mut c_void,
            &mut st as *mut _ as *mut c_void,
            &mut tm as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut vi as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
        ];
        unsafe {
            self.post_attn_sconv_fn.launch_pdl(
                (hidden_size.div_ceil(64) as u32, (c_cap.clamp(1, 64) + 1) as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_scatter_sconv4_resid_tap(
        &self,
        stream: &CudaStream,
        sorted_w2_out: u64,
        tok_to_sorted: u64,
        topk_weights: u64,
        mlp_sconv: u64,
        ancestors: u64,
        resid_in: u64,
        h_out: u64,
        streams: u64,
        tok_meta: u64,
        t: usize,
        visit_idx: usize,
        dflash_tap_slot: i32,
        hidden_size: usize,
    ) -> CudaResult<()> {
        if t == 0 || t > 32 {
            return Err(crate::ffi::CudaError::InvalidArgument(format!(
                "moe_scatter_sconv4_resid_tap requires 1 <= t <= 32, got {t}"
            )));
        }
        let mut sw = sorted_w2_out;
        let mut t2s = tok_to_sorted;
        let mut tw = topk_weights;
        let mut msc = mlp_sconv;
        let mut anc = ancestors;
        let mut ri = resid_in;
        let mut ho = h_out;
        let mut st = streams;
        let mut tm = tok_meta;
        let mut ti = t as i32;
        let mut vi = visit_idx as i32;
        let mut dts = dflash_tap_slot;
        let mut hs = hidden_size as i32;
        let mut params: [*mut c_void; 13] = [
            &mut sw as *mut _ as *mut c_void,
            &mut t2s as *mut _ as *mut c_void,
            &mut tw as *mut _ as *mut c_void,
            &mut msc as *mut _ as *mut c_void,
            &mut anc as *mut _ as *mut c_void,
            &mut ri as *mut _ as *mut c_void,
            &mut ho as *mut _ as *mut c_void,
            &mut st as *mut _ as *mut c_void,
            &mut tm as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut vi as *mut _ as *mut c_void,
            &mut dts as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
        ];
        unsafe {
            self.moe_scatter_sconv_fn
                .launch_pdl((hidden_size.div_ceil(16) as u32, 1, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn post_mlp_sconv4_resid_tap(
        &self,
        stream: &CudaStream,
        moe_out: u64,
        mlp_sconv: u64,
        ancestors: u64,
        resid_in: u64,
        h_out: u64,
        streams: u64,
        tok_meta: u64,
        t: usize,
        c_cap: usize,
        visit_idx: usize,
        dflash_tap_slot: i32,
        hidden_size: usize,
    ) -> CudaResult<()> {
        if t == 0 || t > 512 {
            return Err(crate::ffi::CudaError::InvalidArgument(format!(
                "post_mlp_sconv4_resid_tap requires 1 <= t <= 512, got {t}"
            )));
        }
        let mut mo = moe_out;
        let mut msc = mlp_sconv;
        let mut anc = ancestors;
        let mut ri = resid_in;
        let mut ho = h_out;
        let mut st = streams;
        let mut tm = tok_meta;
        let mut ti = t as i32;
        let mut vi = visit_idx as i32;
        let mut dts = dflash_tap_slot;
        let mut hs = hidden_size as i32;
        let mut params: [*mut c_void; 11] = [
            &mut mo as *mut _ as *mut c_void,
            &mut msc as *mut _ as *mut c_void,
            &mut anc as *mut _ as *mut c_void,
            &mut ri as *mut _ as *mut c_void,
            &mut ho as *mut _ as *mut c_void,
            &mut st as *mut _ as *mut c_void,
            &mut tm as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut vi as *mut _ as *mut c_void,
            &mut dts as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
        ];
        unsafe {
            self.post_mlp_sconv_fn.launch_pdl(
                (hidden_size.div_ceil(64) as u32, (c_cap.clamp(1, 64) + 1) as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_decode_qpack_global(
        &self,
        stream: &CudaStream,
        q: u64,
        r: u64,
        rel_proj_t: u64,
        sinks: u64,
        g_k_pages: u64,
        g_k_scales: u64,
        g_v_pages: u64,
        streams: u64,
        part_m: u64,
        part_l: u64,
        part_o: u64,
        gate_attn: u64,
        direct_out: u64,
        t: usize,
        c_cap: usize,
        sub_tiles: usize,
        num_splits: usize,
        rel_extent: usize,
        out_h16_scale: f32,
    ) -> CudaResult<()> {
        let mut qp = q; let mut rp = r; let mut rpt = rel_proj_t; let mut sp = sinks;
        let mut gkp = g_k_pages; let mut gks = g_k_scales; let mut gvp = g_v_pages;
        let mut st = streams; let mut pm = part_m; let mut pl = part_l; let mut po = part_o;
        let mut ga = gate_attn; let mut dout = direct_out;
        let mut ti = t as i32; let mut subt = sub_tiles as i32; let mut ns = num_splits as i32;
        let mut re = rel_extent as i32; let mut ohs = out_h16_scale;
        let mut params: [*mut c_void; 18] = [
            &mut qp as *mut _ as *mut c_void, &mut rp as *mut _ as *mut c_void,
            &mut rpt as *mut _ as *mut c_void, &mut sp as *mut _ as *mut c_void,
            &mut gkp as *mut _ as *mut c_void, &mut gks as *mut _ as *mut c_void,
            &mut gvp as *mut _ as *mut c_void, &mut st as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void, &mut pl as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void, &mut ga as *mut _ as *mut c_void,
            &mut dout as *mut _ as *mut c_void, &mut ti as *mut _ as *mut c_void,
            &mut subt as *mut _ as *mut c_void, &mut ns as *mut _ as *mut c_void,
            &mut re as *mut _ as *mut c_void, &mut ohs as *mut _ as *mut c_void,
        ];
        let gz = (c_cap.clamp(1, 64) * sub_tiles + 1) as u32;
        unsafe {
            self.qpack_global_fn
                .launch_pdl((8, num_splits as u32, gz), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_decode_qpack_swa(
        &self,
        stream: &CudaStream,
        q: u64,
        r: u64,
        rel_proj_t: u64,
        sinks: u64,
        streams: u64,
        part_m: u64,
        part_l: u64,
        part_o: u64,
        gate_attn: u64,
        direct_out: u64,
        t: usize,
        c_cap: usize,
        sub_tiles: usize,
        num_splits: usize,
        swa_idx: usize,
        window_size: usize,
        swa_ring_pages: usize,
        rel_extent: usize,
        out_h16_scale: f32,
    ) -> CudaResult<()> {
        let mut qp = q; let mut rp = r; let mut rpt = rel_proj_t; let mut sp = sinks;
        let mut st = streams; let mut pm = part_m; let mut pl = part_l; let mut po = part_o;
        let mut ga = gate_attn; let mut dout = direct_out;
        let mut ti = t as i32; let mut subt = sub_tiles as i32; let mut ns = num_splits as i32;
        let mut si = swa_idx as i32; let mut ws = window_size as i32;
        let mut srp = swa_ring_pages as i32; let mut re = rel_extent as i32; let mut ohs = out_h16_scale;
        let mut params: [*mut c_void; 18] = [
            &mut qp as *mut _ as *mut c_void, &mut rp as *mut _ as *mut c_void,
            &mut rpt as *mut _ as *mut c_void, &mut sp as *mut _ as *mut c_void,
            &mut st as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
            &mut pl as *mut _ as *mut c_void, &mut po as *mut _ as *mut c_void,
            &mut ga as *mut _ as *mut c_void, &mut dout as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void, &mut subt as *mut _ as *mut c_void,
            &mut ns as *mut _ as *mut c_void, &mut si as *mut _ as *mut c_void,
            &mut ws as *mut _ as *mut c_void, &mut srp as *mut _ as *mut c_void,
            &mut re as *mut _ as *mut c_void, &mut ohs as *mut _ as *mut c_void,
        ];
        let gz = (c_cap.clamp(1, 64) * sub_tiles + 1) as u32;
        unsafe {
            self.qpack_swa_fn
                .launch_pdl((8, num_splits as u32, gz), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn copy_final_dflash_tap(
        &self,
        stream: &CudaStream,
        xq_bf16: u64,
        streams: u64,
        tok_meta: u64,
        t: usize,
        hidden_size: usize,
    ) -> CudaResult<()> {
        let mut xq = xq_bf16;
        let mut st = streams;
        let mut tm = tok_meta;
        let mut ti = t as i32;
        let mut hs = hidden_size as i32;
        let mut params: [*mut c_void; 5] = [
            &mut xq as *mut _ as *mut c_void,
            &mut st as *mut _ as *mut c_void,
            &mut tm as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
        ];
        unsafe {
            self.copy_final_tap_fn
                .launch_pdl((hidden_size.div_ceil(256) as u32, t as u32, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }
}
