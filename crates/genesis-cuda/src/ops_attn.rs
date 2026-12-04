use crate::context::{CudaContext, CudaFunction, CudaModule, CudaStream};
use crate::cubins;
use crate::ffi::CudaResult;
use half::bf16;
use std::ffi::c_void;

pub struct AttentionKernels {
    _module: CudaModule,
    append_global_fn: CudaFunction,
    append_swa_fn: CudaFunction,
    attn_global_fn: CudaFunction,
    attn_swa_fn: CudaFunction,
}

impl AttentionKernels {
    pub fn load(ctx: &CudaContext) -> CudaResult<Self> {
        let module = ctx.load_module(cubins::ATTENTION_CUBIN)?;
        Ok(Self {
            append_global_fn: module.function("kv_append_global_fp8_paged_kernel")?,
            append_swa_fn: module.function("kv_append_swa_ring_fp8_kernel")?,
            attn_global_fn: module.function("hybrid_attn_global_fp8_paged_kernel")?,
            attn_swa_fn: module.function("hybrid_attn_swa_fp8_ring_kernel")?,
            _module: module,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn append_global_fp8_paged(
        &self,
        stream: &CudaStream,
        k_in_ptr: u64,
        v_in_ptr: u64,
        k_pages_ptr: u64,
        k_scales_ptr: u64,
        v_pages_ptr: u64,
        v_scales_ptr: u64,
        page_table_ptr: u64,
        start_pos: usize,
        num_tokens: usize,
        num_kv_heads: usize,
    ) -> CudaResult<()> {
        let mut ki = k_in_ptr;
        let mut vi = v_in_ptr;
        let mut kp = k_pages_ptr;
        let mut ks = k_scales_ptr;
        let mut vp = v_pages_ptr;
        let mut vs = v_scales_ptr;
        let mut pt = page_table_ptr;
        let mut sp = start_pos as i32;
        let mut nt = num_tokens as i32;
        let mut nkv = num_kv_heads as i32;
        let mut params: [*mut c_void; 10] = [
            &mut ki as *mut _ as *mut c_void,
            &mut vi as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut ks as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut vs as *mut _ as *mut c_void,
            &mut pt as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
        ];
        unsafe {
            self.append_global_fn.launch(
                (num_kv_heads as u32, num_tokens as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn append_swa_ring_fp8(
        &self,
        stream: &CudaStream,
        k_in_ptr: u64,
        v_in_ptr: u64,
        k_ring_ptr: u64,
        k_scales_ptr: u64,
        v_ring_ptr: u64,
        v_scales_ptr: u64,
        start_pos: usize,
        num_tokens: usize,
        num_kv_heads: usize,
        ring_cap: usize,
    ) -> CudaResult<()> {
        let mut ki = k_in_ptr;
        let mut vi = v_in_ptr;
        let mut kr = k_ring_ptr;
        let mut ks = k_scales_ptr;
        let mut vr = v_ring_ptr;
        let mut vs = v_scales_ptr;
        let mut sp = start_pos as i32;
        let mut nt = num_tokens as i32;
        let mut nkv = num_kv_heads as i32;
        let mut rc = ring_cap as i32;
        let mut params: [*mut c_void; 10] = [
            &mut ki as *mut _ as *mut c_void,
            &mut vi as *mut _ as *mut c_void,
            &mut kr as *mut _ as *mut c_void,
            &mut ks as *mut _ as *mut c_void,
            &mut vr as *mut _ as *mut c_void,
            &mut vs as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut nkv as *mut _ as *mut c_void,
            &mut rc as *mut _ as *mut c_void,
        ];
        unsafe {
            self.append_swa_fn.launch(
                (num_kv_heads as u32, num_tokens as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_global_fp8_paged(
        &self,
        stream: &CudaStream,
        q_ptr: u64,
        r_ptr: u64,
        rel_proj_t_ptr: u64,
        sinks_ptr: u64,
        k_pages_ptr: u64,
        k_scales_ptr: u64,
        v_pages_ptr: u64,
        v_scales_ptr: u64,
        page_table_ptr: u64,
        q_pos_ids_ptr: u64,
        out_ptr: u64,
        num_q_tokens: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        rel_extent: usize,
    ) -> CudaResult<()> {
        let mut q = q_ptr;
        let mut r = r_ptr;
        let mut rp = rel_proj_t_ptr;
        let mut sk = sinks_ptr;
        let mut kp = k_pages_ptr;
        let mut ks = k_scales_ptr;
        let mut vp = v_pages_ptr;
        let mut vs = v_scales_ptr;
        let mut pt = page_table_ptr;
        let mut qp = q_pos_ids_ptr;
        let mut o = out_ptr;
        let mut nt = num_q_tokens as i32;
        let mut nqh = num_q_heads as i32;
        let mut nkvh = num_kv_heads as i32;
        let mut re = rel_extent as i32;
        let mut params: [*mut c_void; 15] = [
            &mut q as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut rp as *mut _ as *mut c_void,
            &mut sk as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut ks as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut vs as *mut _ as *mut c_void,
            &mut pt as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut nqh as *mut _ as *mut c_void,
            &mut nkvh as *mut _ as *mut c_void,
            &mut re as *mut _ as *mut c_void,
        ];
        unsafe {
            self.attn_global_fn.launch(
                (num_q_heads as u32, num_q_tokens as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_swa_fp8_ring(
        &self,
        stream: &CudaStream,
        q_ptr: u64,
        r_ptr: u64,
        rel_proj_t_ptr: u64,
        sinks_ptr: u64,
        k_ring_ptr: u64,
        k_scales_ptr: u64,
        v_ring_ptr: u64,
        v_scales_ptr: u64,
        q_pos_ids_ptr: u64,
        out_ptr: u64,
        num_q_tokens: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        window_size: usize,
        ring_cap: usize,
        rel_extent: usize,
    ) -> CudaResult<()> {
        let mut q = q_ptr;
        let mut r = r_ptr;
        let mut rp = rel_proj_t_ptr;
        let mut sk = sinks_ptr;
        let mut kr = k_ring_ptr;
        let mut ks = k_scales_ptr;
        let mut vr = v_ring_ptr;
        let mut vs = v_scales_ptr;
        let mut qp = q_pos_ids_ptr;
        let mut o = out_ptr;
        let mut nt = num_q_tokens as i32;
        let mut nqh = num_q_heads as i32;
        let mut nkvh = num_kv_heads as i32;
        let mut ws = window_size as i32;
        let mut rc = ring_cap as i32;
        let mut re = rel_extent as i32;
        let mut params: [*mut c_void; 16] = [
            &mut q as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut rp as *mut _ as *mut c_void,
            &mut sk as *mut _ as *mut c_void,
            &mut kr as *mut _ as *mut c_void,
            &mut ks as *mut _ as *mut c_void,
            &mut vr as *mut _ as *mut c_void,
            &mut vs as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut nqh as *mut _ as *mut c_void,
            &mut nkvh as *mut _ as *mut c_void,
            &mut ws as *mut _ as *mut c_void,
            &mut rc as *mut _ as *mut c_void,
            &mut re as *mut _ as *mut c_void,
        ];
        unsafe {
            self.attn_swa_fn.launch(
                (num_q_heads as u32, num_q_tokens as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }
}

/// CPU FP64 reference for causal/SWA attention with d_rel=16 relative bias & learned sinks.
#[allow(clippy::too_many_arguments)]
pub fn hybrid_attn_cpu_ref(
    q: &[u16],          // [T, nqh, 128]
    k: &[u16],          // [T_kv, nkvh, 128]
    v: &[u16],          // [T_kv, nkvh, 128]
    r: &[u16],          // [T, nqh, 16]
    rel_proj_t: &[u16], // [1024, 16]
    sinks: &[f32],      // [T, nqh]
    q_pos_ids: &[i32],
    num_q_heads: usize,
    num_kv_heads: usize,
    window_size: usize, // 0 = global
    rel_extent: usize,
) -> Vec<u16> {
    let t = q_pos_ids.len();
    let gqa = num_q_heads / num_kv_heads;
    let scale = 1.0f64 / 128.0f64.sqrt();
    let mut out = vec![0u16; t * num_q_heads * 128];

    for qt in 0..t {
        let qpos = q_pos_ids[qt] as usize;
        let k_start = if window_size > 0 && qpos >= window_size {
            qpos - window_size + 1
        } else {
            0
        };
        let k_end = qpos + 1;
        for qh in 0..num_q_heads {
            let kh = qh / gqa;
            let qv = &q[(qt * num_q_heads + qh) * 128..(qt * num_q_heads + qh + 1) * 128];
            let rv = &r[(qt * num_q_heads + qh) * 16..(qt * num_q_heads + qh + 1) * 16];
            let sink = sinks[qt * num_q_heads + qh] as f64;

            let mut scores = Vec::with_capacity(k_end - k_start);
            let mut max_s = sink;
            for kp in k_start..k_end {
                let kv = &k[(kp * num_kv_heads + kh) * 128..(kp * num_kv_heads + kh + 1) * 128];
                let mut s: f64 = (0..128)
                    .map(|d| bf16::from_bits(qv[d]).to_f32() as f64 * bf16::from_bits(kv[d]).to_f32() as f64)
                    .sum::<f64>()
                    * scale;
                let dist = qpos - kp;
                if dist < rel_extent {
                    let rb: f64 = (0..16)
                        .map(|m| {
                            bf16::from_bits(rv[m]).to_f32() as f64
                                * bf16::from_bits(rel_proj_t[dist * 16 + m]).to_f32() as f64
                        })
                        .sum();
                    s += rb;
                }
                if s > max_s {
                    max_s = s;
                }
                scores.push(s);
            }

            let mut denom = (sink - max_s).exp();
            let mut exps = Vec::with_capacity(scores.len());
            for &s in &scores {
                let e = (s - max_s).exp();
                denom += e;
                exps.push(e);
            }

            let mut acc = [0.0f64; 128];
            for (idx, kp) in (k_start..k_end).enumerate() {
                let w = exps[idx] / denom;
                let vv = &v[(kp * num_kv_heads + kh) * 128..(kp * num_kv_heads + kh + 1) * 128];
                for d in 0..128 {
                    acc[d] += w * bf16::from_bits(vv[d]).to_f32() as f64;
                }
            }
            for d in 0..128 {
                out[(qt * num_q_heads + qh) * 128 + d] = bf16::from_f32(acc[d] as f32).to_bits();
            }
        }
    }
    out
}
