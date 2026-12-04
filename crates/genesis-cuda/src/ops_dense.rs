use crate::context::{CudaContext, CudaFunction, CudaModule, CudaStream};
use crate::cubins;
use crate::ffi::CudaResult;
use half::bf16;
use std::ffi::c_void;

pub struct DenseGemmKernels {
    _module: CudaModule,
    gemv_bf16_fn: CudaFunction,
    gemv_f32_fn: CudaFunction,
    gemm_bf16_fn: CudaFunction,
    gemm_f32_fn: CudaFunction,
    gemm_f32_accum_strided_fn: CudaFunction,
    quant_mxfp8_fn: CudaFunction,
    gemm_mxfp8_f32_fn: CudaFunction,
}

impl DenseGemmKernels {
    pub fn load(ctx: &CudaContext) -> CudaResult<Self> {
        let module = ctx.load_module(cubins::DENSE_GEMM_CUBIN)?;
        Ok(Self {
            gemv_bf16_fn: module.function("gemv_bf16_to_bf16_kernel")?,
            gemv_f32_fn: module.function("gemv_bf16_to_f32_kernel")?,
            gemm_bf16_fn: module.function("gemm_bf16_to_bf16_kernel")?,
            gemm_f32_fn: module.function("gemm_bf16_to_f32_kernel")?,
            gemm_f32_accum_strided_fn: module.function("gemm_bf16_to_f32_accum_strided_kernel")?,
            quant_mxfp8_fn: module.function("quantize_bf16_to_mxfp8_kernel")?,
            gemm_mxfp8_f32_fn: module.function("gemm_mxfp8_to_f32_kernel")?,
            _module: module,
        })
    }

    /// Y[M, N] (BF16) = X[M, K] (BF16) @ W[N, K]^T (BF16). Automatically picks GEMV for M <= 8, Tensor Core GEMM for M > 8.
    pub fn matmul_bf16(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        w_ptr: u64,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> CudaResult<()> {
        let mut x = x_ptr;
        let mut w = w_ptr;
        let mut o = out_ptr;
        let mut mi = m as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 6] = [
            &mut x as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        if m <= 8 {
            let gx = n.div_ceil(4) as u32;
            unsafe {
                self.gemv_bf16_fn
                    .launch((gx, m as u32, 1), (128, 1, 1), 0, stream, &mut params)
            }
        } else {
            let gx = n.div_ceil(64) as u32;
            let gy = m.div_ceil(64) as u32;
            unsafe {
                self.gemm_bf16_fn
                    .launch((gx, gy, 1), (256, 1, 1), 0, stream, &mut params)
            }
        }
    }

    /// Y[M, N] (FP32) = X[M, K] (BF16) @ W[N, K]^T (BF16).
    pub fn matmul_bf16_to_f32(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        w_ptr: u64,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> CudaResult<()> {
        let mut x = x_ptr;
        let mut w = w_ptr;
        let mut o = out_ptr;
        let mut mi = m as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 6] = [
            &mut x as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        if m <= 8 {
            let gx = n.div_ceil(4) as u32;
            unsafe {
                self.gemv_f32_fn
                    .launch((gx, m as u32, 1), (128, 1, 1), 0, stream, &mut params)
            }
        } else {
            let gx = n.div_ceil(64) as u32;
            let gy = m.div_ceil(64) as u32;
            unsafe {
                self.gemm_f32_fn
                    .launch((gx, gy, 1), (256, 1, 1), 0, stream, &mut params)
            }
        }
    }

    /// Y[M, col_off..col_off+N] (FP32, stride ld_c) += X[M, K] (BF16) @ W[N, K]^T (BF16).
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_bf16_to_f32_accum_strided(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        w_ptr: u64,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
        ld_c: usize,
        col_off: usize,
    ) -> CudaResult<()> {
        let mut x = x_ptr;
        let mut w = w_ptr;
        let mut o = out_ptr;
        let mut mi = m as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut ldc = ld_c as i32;
        let mut coff = col_off as i32;
        let mut params: [*mut c_void; 8] = [
            &mut x as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
            &mut ldc as *mut _ as *mut c_void,
            &mut coff as *mut _ as *mut c_void,
        ];
        let gx = n.div_ceil(64) as u32;
        let gy = m.div_ceil(64) as u32;
        unsafe {
            self.gemm_f32_accum_strided_fn
                .launch((gx, gy, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    /// Quantize BF16 [M, K] (K % 32 == 0) into F8_E4M3 [M, K] + UE8M0 [M, K/32].
    pub fn quantize_bf16_to_mxfp8(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        q_out_ptr: u64,
        s_out_ptr: u64,
        m: usize,
        k: usize,
    ) -> CudaResult<()> {
        let mut x = x_ptr;
        let mut q = q_out_ptr;
        let mut s = s_out_ptr;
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
        let warps_per_cta = 8;
        let gx = total_blocks.div_ceil(warps_per_cta) as u32;
        unsafe {
            self.quant_mxfp8_fn
                .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    /// SM120a full-rate MXFP8 Tensor Core GEMM: C[M, N] (FP32) = (A_q * A_s) @ (B_q * B_s)^T.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_mxfp8_to_f32(
        &self,
        stream: &CudaStream,
        a_q_ptr: u64,
        a_s_ptr: u64,
        b_q_ptr: u64,
        b_s_ptr: u64,
        c_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> CudaResult<()> {
        let mut aq = a_q_ptr;
        let mut a_s = a_s_ptr;
        let mut bq = b_q_ptr;
        let mut b_s = b_s_ptr;
        let mut c = c_ptr;
        let mut mi = m as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 8] = [
            &mut aq as *mut _ as *mut c_void,
            &mut a_s as *mut _ as *mut c_void,
            &mut bq as *mut _ as *mut c_void,
            &mut b_s as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        let gx = n.div_ceil(64) as u32;
        let gy = m.div_ceil(64) as u32;
        unsafe {
            self.gemm_mxfp8_f32_fn
                .launch((gx, gy, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }
}

pub struct ElementwiseKernels {
    _module: CudaModule,
    embed_norm_fn: CudaFunction,
    add_f32_bf16_fn: CudaFunction,
    bf16_to_f32_fn: CudaFunction,
    softcap_fn: CudaFunction,
    gated_attn_mul_fn: CudaFunction,
    scaled_l2_clip_fn: CudaFunction,
    scaled_l2_clip_fast_fn: CudaFunction,
    l2_clip_fn: CudaFunction,
    v_rmsnorm_fn: CudaFunction,
}

impl ElementwiseKernels {
    pub fn load(ctx: &CudaContext) -> CudaResult<Self> {
        let module = ctx.load_module(cubins::ELEMENTWISE_CUBIN)?;
        Ok(Self {
            embed_norm_fn: module.function("embed_norm_lookup_f32_kernel")?,
            add_f32_bf16_fn: module.function("add_f32_bf16_kernel")?,
            bf16_to_f32_fn: module.function("bf16_to_f32_kernel")?,
            softcap_fn: module.function("softcap_f32_inplace_kernel")?,
            gated_attn_mul_fn: module.function("gated_attn_mul_bf16_kernel")?,
            scaled_l2_clip_fn: module.function("scaled_l2_clip_logscale_bf16_kernel")?,
            scaled_l2_clip_fast_fn: module.function("scaled_l2_clip_logscale_fast_bf16_kernel")?,
            l2_clip_fn: module.function("l2_clip_bf16_kernel")?,
            v_rmsnorm_fn: module.function("rmsnorm_no_gamma_head_bf16_kernel")?,
            _module: module,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn embed_norm_lookup(
        &self,
        stream: &CudaStream,
        tok_ids_ptr: u64,
        embed_ptr: u64,
        norm_w_ptr: u64,
        out_f32_ptr: u64,
        num_tokens: usize,
        hidden_size: usize,
        eps: f32,
    ) -> CudaResult<()> {
        let mut t = tok_ids_ptr;
        let mut e = embed_ptr;
        let mut w = norm_w_ptr;
        let mut o = out_f32_ptr;
        let mut nt = num_tokens as i32;
        let mut hs = hidden_size as i32;
        let mut ep = eps;
        let mut params: [*mut c_void; 7] = [
            &mut t as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
        ];
        unsafe {
            self.embed_norm_fn
                .launch((num_tokens as u32, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn add_f32_bf16(
        &self,
        stream: &CudaStream,
        a_f32_ptr: u64,
        b_bf16_ptr: u64,
        out_f32_ptr: u64,
        n: usize,
    ) -> CudaResult<()> {
        let mut a = a_f32_ptr;
        let mut b = b_bf16_ptr;
        let mut o = out_f32_ptr;
        let mut ni = n as i64;
        let mut params: [*mut c_void; 4] = [
            &mut a as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
        ];
        let gx = n.div_ceil(256) as u32;
        unsafe {
            self.add_f32_bf16_fn
                .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn bf16_to_f32(
        &self,
        stream: &CudaStream,
        src_ptr: u64,
        dst_ptr: u64,
        n: usize,
    ) -> CudaResult<()> {
        let mut s = src_ptr;
        let mut d = dst_ptr;
        let mut ni = n as i64;
        let mut params: [*mut c_void; 3] = [
            &mut s as *mut _ as *mut c_void,
            &mut d as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
        ];
        let gx = n.div_ceil(256) as u32;
        unsafe {
            self.bf16_to_f32_fn
                .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn softcap_f32_inplace(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        n: usize,
        cap: f32,
    ) -> CudaResult<()> {
        let mut x = x_ptr;
        let mut ni = n as i64;
        let mut c = cap;
        let mut params: [*mut c_void; 3] = [
            &mut x as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
        ];
        let gx = n.div_ceil(256) as u32;
        unsafe {
            self.softcap_fn
                .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn gated_attn_mul_bf16(
        &self,
        stream: &CudaStream,
        attn_ptr: u64,
        gate_ptr: u64,
        out_ptr: u64,
        n: usize,
    ) -> CudaResult<()> {
        let mut a = attn_ptr;
        let mut g = gate_ptr;
        let mut o = out_ptr;
        let mut ni = n as i64;
        let mut params: [*mut c_void; 4] = [
            &mut a as *mut _ as *mut c_void,
            &mut g as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
        ];
        let gx = n.div_ceil(256) as u32;
        unsafe {
            self.gated_attn_mul_fn
                .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn scaled_l2_clip_logscale(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        scale_ptr: u64,
        pos_ids_ptr: u64,
        num_tokens: usize,
        num_heads: usize,
        head_dim: usize,
        threshold: f32,
        apply_log_scale: bool,
        log_alpha: f32,
        log_n_floor: f32,
    ) -> CudaResult<()> {
        let mut x = x_ptr;
        let mut s = scale_ptr;
        let mut p = pos_ids_ptr;
        let mut nt = num_tokens as i32;
        let mut nh = num_heads as i32;
        let mut hd = head_dim as i32;
        let mut th = threshold;
        let mut als = i32::from(apply_log_scale);
        let mut la = log_alpha;
        let mut lf = log_n_floor;
        let mut params: [*mut c_void; 10] = [
            &mut x as *mut _ as *mut c_void,
            &mut s as *mut _ as *mut c_void,
            &mut p as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut th as *mut _ as *mut c_void,
            &mut als as *mut _ as *mut c_void,
            &mut la as *mut _ as *mut c_void,
            &mut lf as *mut _ as *mut c_void,
        ];
        if head_dim == 128 || head_dim == 16 {
            let total_heads = num_tokens * num_heads;
            let heads_per_cta = if head_dim == 128 { 8 } else { 16 };
            let gx = total_heads.div_ceil(heads_per_cta) as u32;
            unsafe {
                self.scaled_l2_clip_fast_fn
                    .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut params)
            }
        } else {
            unsafe {
                self.scaled_l2_clip_fn.launch(
                    (num_heads as u32, num_tokens as u32, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut params,
                )
            }
        }
    }

    pub fn l2_clip_bf16(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        num_tokens: usize,
        num_heads: usize,
        head_dim: usize,
        threshold: f32,
    ) -> CudaResult<()> {
        let mut x = x_ptr;
        let mut nt = num_tokens as i32;
        let mut nh = num_heads as i32;
        let mut hd = head_dim as i32;
        let mut th = threshold;
        let mut params: [*mut c_void; 5] = [
            &mut x as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut th as *mut _ as *mut c_void,
        ];
        unsafe {
            self.l2_clip_fn.launch(
                (num_heads as u32, num_tokens as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    pub fn v_rmsnorm_no_gamma(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        num_tokens: usize,
        num_heads: usize,
        head_dim: usize,
        eps: f32,
    ) -> CudaResult<()> {
        let mut x = x_ptr;
        let mut nt = num_tokens as i32;
        let mut nh = num_heads as i32;
        let mut hd = head_dim as i32;
        let mut e = eps;
        let mut params: [*mut c_void; 5] = [
            &mut x as *mut _ as *mut c_void,
            &mut nt as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
        ];
        unsafe {
            self.v_rmsnorm_fn.launch(
                (num_heads as u32, num_tokens as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }
}

/// CPU FP64 reference matmul `Y[M, N] = X[M, K] @ W[N, K]^T`.
pub fn matmul_bf16_cpu_ref(x: &[u16], w: &[u16], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0f64;
            for i in 0..k {
                let xv = bf16::from_bits(x[r * k + i]).to_f32() as f64;
                let wv = bf16::from_bits(w[c * k + i]).to_f32() as f64;
                acc += xv * wv;
            }
            out[r * n + c] = acc as f32;
        }
    }
    out
}
