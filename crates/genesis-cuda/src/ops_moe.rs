use crate::context::{CudaContext, CudaFunction, CudaModule, CudaStream};
use crate::cubins;
use crate::ffi::CudaResult;
use std::ffi::c_void;

pub struct MoeKernels {
    _module: CudaModule,
    router_fn: CudaFunction,
    dec_nvfp4_w13_fn: CudaFunction,
    dec_nvfp4_w2_fn: CudaFunction,
    dec_mxfp8_w13_fn: CudaFunction,
    dec_mxfp8_w2_fn: CudaFunction,
    quant_nvfp4_fn: CudaFunction,
    grp_nvfp4_mma_fn: CudaFunction,
    grp_mxfp8_mma_fn: CudaFunction,
    gather_fn: CudaFunction,
    swiglu_fn: CudaFunction,
    scatter_fn: CudaFunction,
}

impl MoeKernels {
    pub fn load(ctx: &CudaContext) -> CudaResult<Self> {
        let module = ctx.load_module(cubins::MOE_CUBIN)?;
        Ok(Self {
            router_fn: module.function("moe_router_topk8_kernel")?,
            dec_nvfp4_w13_fn: module.function("moe_decode_nvfp4_4bit_w13_swiglu_kernel")?,
            dec_nvfp4_w2_fn: module.function("moe_decode_nvfp4_4bit_w2_accum_kernel")?,
            dec_mxfp8_w13_fn: module.function("moe_decode_mxfp8_w13_swiglu_kernel")?,
            dec_mxfp8_w2_fn: module.function("moe_decode_mxfp8_w2_accum_kernel")?,
            quant_nvfp4_fn: module.function("quantize_bf16_to_nvfp4_kernel")?,
            grp_nvfp4_mma_fn: module.function("moe_grouped_nvfp4_4bit_mma_kernel")?,
            grp_mxfp8_mma_fn: module.function("moe_grouped_mxfp8_mma_kernel")?,
            gather_fn: module.function("moe_gather_bf16_kernel")?,
            swiglu_fn: module.function("moe_swiglu_interleaved_f32_to_bf16_kernel")?,
            scatter_fn: module.function("moe_scatter_accum_f32_to_bf16_kernel")?,
            _module: module,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn router_topk8(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        gate_w_ptr: u64,
        gate_bias_ptr: u64,
        topk_indices_ptr: u64,
        topk_weights_ptr: u64,
        num_tokens: usize,
        hidden_size: usize,
        route_scale: f32,
    ) -> CudaResult<()> {
        let mut x = x_ptr;
        let mut gw = gate_w_ptr;
        let mut gb = gate_bias_ptr;
        let mut ti = topk_indices_ptr;
        let mut tw = topk_weights_ptr;
        let mut nt = num_tokens as i32;
        let mut hs = hidden_size as i32;
        let mut rs = route_scale;
        let mut params: [*mut c_void; 8] = [
            &mut x as *mut _ as *mut c_void,
            &mut gw as *mut _ as *mut c_void,
            &mut gb as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut tw as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
            &mut rs as *mut _ as *mut c_void,
        ];
        unsafe {
            self.router_fn
                .launch((num_tokens as u32, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn decode_nvfp4_4bit_w13_swiglu(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        topk_indices_ptr: u64,
        w13_packed_ptr: u64,
        w13_bases_ptr: u64,
        w13_offs_ptr: u64,
        w13_gs_ptr: u64,
        mid_out_ptr: u64,
        num_tokens: usize,
        hidden_size: usize,
        inter_size: usize,
    ) -> CudaResult<()> {
        let mut x = x_ptr;
        let mut ti = topk_indices_ptr;
        let mut wp = w13_packed_ptr;
        let mut wb = w13_bases_ptr;
        let mut wo = w13_offs_ptr;
        let mut wg = w13_gs_ptr;
        let mut mo = mid_out_ptr;
        let mut nt = num_tokens as i32;
        let mut hs = hidden_size as i32;
        let mut isz = inter_size as i32;
        let mut params: [*mut c_void; 10] = [
            &mut x as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut wb as *mut _ as *mut c_void,
            &mut wo as *mut _ as *mut c_void,
            &mut wg as *mut _ as *mut c_void,
            &mut mo as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
            &mut isz as *mut _ as *mut c_void,
        ];
        let gx = inter_size.div_ceil(4) as u32;
        unsafe {
            self.dec_nvfp4_w13_fn
                .launch((gx, 8, num_tokens as u32), (128, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn decode_nvfp4_4bit_w2_accum(
        &self,
        stream: &CudaStream,
        mid_ptr: u64,
        topk_indices_ptr: u64,
        topk_weights_ptr: u64,
        w2_packed_ptr: u64,
        w2_bases_ptr: u64,
        w2_offs_ptr: u64,
        w2_gs_ptr: u64,
        out_ptr: u64,
        num_tokens: usize,
        hidden_size: usize,
        inter_size: usize,
    ) -> CudaResult<()> {
        let mut m = mid_ptr;
        let mut ti = topk_indices_ptr;
        let mut tw = topk_weights_ptr;
        let mut wp = w2_packed_ptr;
        let mut wb = w2_bases_ptr;
        let mut wo = w2_offs_ptr;
        let mut wg = w2_gs_ptr;
        let mut o = out_ptr;
        let mut nt = num_tokens as i32;
        let mut hs = hidden_size as i32;
        let mut isz = inter_size as i32;
        let mut params: [*mut c_void; 11] = [
            &mut m as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut tw as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut wb as *mut _ as *mut c_void,
            &mut wo as *mut _ as *mut c_void,
            &mut wg as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
            &mut isz as *mut _ as *mut c_void,
        ];
        let gx = hidden_size.div_ceil(4) as u32;
        unsafe {
            self.dec_nvfp4_w2_fn
                .launch((gx, num_tokens as u32, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn decode_mxfp8_w13_swiglu(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        topk_indices_ptr: u64,
        w13_e4m3_ptr: u64,
        w13_ue8m0_ptr: u64,
        mid_out_ptr: u64,
        num_tokens: usize,
        hidden_size: usize,
        inter_size: usize,
    ) -> CudaResult<()> {
        let mut x = x_ptr;
        let mut ti = topk_indices_ptr;
        let mut w = w13_e4m3_ptr;
        let mut s = w13_ue8m0_ptr;
        let mut mo = mid_out_ptr;
        let mut nt = num_tokens as i32;
        let mut hs = hidden_size as i32;
        let mut isz = inter_size as i32;
        let mut params: [*mut c_void; 8] = [
            &mut x as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut mo as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
            &mut isz as *mut _ as *mut c_void,
        ];
        let gx = inter_size.div_ceil(4) as u32;
        unsafe {
            self.dec_mxfp8_w13_fn
                .launch((gx, 8, num_tokens as u32), (128, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn decode_mxfp8_w2_accum(
        &self,
        stream: &CudaStream,
        mid_ptr: u64,
        topk_indices_ptr: u64,
        topk_weights_ptr: u64,
        w2_e4m3_ptr: u64,
        w2_ue8m0_ptr: u64,
        out_ptr: u64,
        num_tokens: usize,
        hidden_size: usize,
        inter_size: usize,
    ) -> CudaResult<()> {
        let mut m = mid_ptr;
        let mut ti = topk_indices_ptr;
        let mut tw = topk_weights_ptr;
        let mut w = w2_e4m3_ptr;
        let mut s = w2_ue8m0_ptr;
        let mut o = out_ptr;
        let mut nt = num_tokens as i32;
        let mut hs = hidden_size as i32;
        let mut isz = inter_size as i32;
        let mut params: [*mut c_void; 9] = [
            &mut m as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut tw as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
            &mut isz as *mut _ as *mut c_void,
        ];
        let gx = hidden_size.div_ceil(4) as u32;
        unsafe {
            self.dec_mxfp8_w2_fn
                .launch((gx, num_tokens as u32, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn quantize_bf16_to_nvfp4(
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
        unsafe {
            self.quant_nvfp4_fn
                .launch((m as u32, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn grouped_nvfp4_4bit_mma(
        &self,
        stream: &CudaStream,
        a_q_ptr: u64,
        a_s_ptr: u64,
        a_gs_ptr: u64,
        b_q_ptr: u64,
        b_bases_ptr: u64,
        b_offs_ptr: u64,
        b_gs_ptr: u64,
        expert_offsets_ptr: u64,
        c_out_ptr: u64,
        num_experts: usize,
        n: usize,
        k: usize,
    ) -> CudaResult<()> {
        let mut aq = a_q_ptr;
        let mut a_s = a_s_ptr;
        let mut ags = a_gs_ptr;
        let mut bq = b_q_ptr;
        let mut bb = b_bases_ptr;
        let mut bo = b_offs_ptr;
        let mut bgs = b_gs_ptr;
        let mut eo = expert_offsets_ptr;
        let mut c = c_out_ptr;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 11] = [
            &mut aq as *mut _ as *mut c_void,
            &mut a_s as *mut _ as *mut c_void,
            &mut ags as *mut _ as *mut c_void,
            &mut bq as *mut _ as *mut c_void,
            &mut bb as *mut _ as *mut c_void,
            &mut bo as *mut _ as *mut c_void,
            &mut bgs as *mut _ as *mut c_void,
            &mut eo as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        let gx = n.div_ceil(64) as u32;
        unsafe {
            self.grp_nvfp4_mma_fn.launch(
                (gx, num_experts as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn grouped_mxfp8_mma(
        &self,
        stream: &CudaStream,
        a_q_ptr: u64,
        a_s_ptr: u64,
        b_q_ptr: u64,
        b_s_ptr: u64,
        expert_offsets_ptr: u64,
        c_out_ptr: u64,
        num_experts: usize,
        n: usize,
        k: usize,
    ) -> CudaResult<()> {
        let mut aq = a_q_ptr;
        let mut a_s = a_s_ptr;
        let mut bq = b_q_ptr;
        let mut b_s = b_s_ptr;
        let mut eo = expert_offsets_ptr;
        let mut c = c_out_ptr;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 8] = [
            &mut aq as *mut _ as *mut c_void,
            &mut a_s as *mut _ as *mut c_void,
            &mut bq as *mut _ as *mut c_void,
            &mut b_s as *mut _ as *mut c_void,
            &mut eo as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        let gx = n.div_ceil(64) as u32;
        unsafe {
            self.grp_mxfp8_mma_fn.launch(
                (gx, num_experts as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn gather_bf16(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        sorted_tok_ids_ptr: u64,
        gathered_ptr: u64,
        m_total: usize,
        hidden_size: usize,
    ) -> CudaResult<()> {
        let mut x = x_ptr;
        let mut st = sorted_tok_ids_ptr;
        let mut g = gathered_ptr;
        let mut mt = m_total as i32;
        let mut hs = hidden_size as i32;
        let mut params: [*mut c_void; 5] = [
            &mut x as *mut _ as *mut c_void,
            &mut st as *mut _ as *mut c_void,
            &mut g as *mut _ as *mut c_void,
            &mut mt as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
        ];
        let gx = hidden_size.div_ceil(256) as u32;
        unsafe {
            self.gather_fn
                .launch((gx, m_total as u32, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn swiglu_interleaved_f32_to_bf16(
        &self,
        stream: &CudaStream,
        w13_f32_ptr: u64,
        mid_bf16_ptr: u64,
        m_total: usize,
        inter_size: usize,
    ) -> CudaResult<()> {
        let mut w = w13_f32_ptr;
        let mut mo = mid_bf16_ptr;
        let mut mt = m_total as i32;
        let mut isz = inter_size as i32;
        let mut params: [*mut c_void; 4] = [
            &mut w as *mut _ as *mut c_void,
            &mut mo as *mut _ as *mut c_void,
            &mut mt as *mut _ as *mut c_void,
            &mut isz as *mut _ as *mut c_void,
        ];
        let gx = inter_size.div_ceil(256) as u32;
        unsafe {
            self.swiglu_fn
                .launch((gx, m_total as u32, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn scatter_accum_f32_to_bf16(
        &self,
        stream: &CudaStream,
        sorted_w2_ptr: u64,
        tok_to_sorted_ptr: u64,
        topk_weights_ptr: u64,
        out_bf16_ptr: u64,
        num_tokens: usize,
        hidden_size: usize,
    ) -> CudaResult<()> {
        let mut sw = sorted_w2_ptr;
        let mut ts = tok_to_sorted_ptr;
        let mut tw = topk_weights_ptr;
        let mut o = out_bf16_ptr;
        let mut nt = num_tokens as i32;
        let mut hs = hidden_size as i32;
        let mut params: [*mut c_void; 6] = [
            &mut sw as *mut _ as *mut c_void,
            &mut ts as *mut _ as *mut c_void,
            &mut tw as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
        ];
        let gx = hidden_size.div_ceil(256) as u32;
        unsafe {
            self.scatter_fn
                .launch((gx, num_tokens as u32, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }
}

/// Build expert-major grouped routing tables on host (`O(T * 8)` counting sort, < 15 us for T=2048).
pub struct ExpertGroupPlan {
    pub expert_offsets: Vec<i32>,  // [num_experts + 1]
    pub sorted_tok_ids: Vec<i32>,  // [T * 8]
    pub tok_to_sorted: Vec<i32>,   // [T * 8]
}

pub fn build_expert_group_plan(topk_indices: &[i32], num_tokens: usize, num_experts: usize) -> ExpertGroupPlan {
    let mut counts = vec![0i32; num_experts];
    for &e in &topk_indices[..num_tokens * 8] {
        counts[e as usize] += 1;
    }
    let mut offsets = vec![0i32; num_experts + 1];
    for e in 0..num_experts {
        offsets[e + 1] = offsets[e] + counts[e];
    }
    let mut cursor = offsets[..num_experts].to_vec();
    let mut sorted_tok_ids = vec![0i32; num_tokens * 8];
    let mut tok_to_sorted = vec![0i32; num_tokens * 8];
    for t in 0..num_tokens {
        for slot in 0..8 {
            let e = topk_indices[t * 8 + slot] as usize;
            let dst = cursor[e] as usize;
            cursor[e] += 1;
            sorted_tok_ids[dst] = t as i32;
            tok_to_sorted[t * 8 + slot] = dst as i32;
        }
    }
    ExpertGroupPlan {
        expert_offsets: offsets,
        sorted_tok_ids,
        tok_to_sorted,
    }
}
