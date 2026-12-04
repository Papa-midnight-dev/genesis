use crate::context::{CudaContext, CudaFunction, CudaModule, CudaStream, DeviceBuffer};
use crate::cubins;
use crate::ffi::{CudaError, CudaResult};
use half::bf16;
use std::ffi::c_void;
use std::fmt;
use std::time::Instant;

pub struct RmsNormKernel {
    _module: CudaModule,
    func: CudaFunction,
}

impl RmsNormKernel {
    pub fn load(ctx: &CudaContext) -> CudaResult<Self> {
        let module = ctx.load_module(cubins::RMSNORM_BF16_CUBIN)?;
        let func = module.function("rmsnorm_bf16_kernel")?;
        Ok(Self {
            _module: module,
            func,
        })
    }

    pub fn launch(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<u16>,
        weight: &DeviceBuffer<u16>,
        out: &mut DeviceBuffer<u16>,
        rows: usize,
        hidden_size: usize,
        eps: f32,
    ) -> CudaResult<()> {
        let expected_elems = rows
            .checked_mul(hidden_size)
            .ok_or_else(|| CudaError::InvalidArgument("rows * hidden_size overflow".into()))?;
        if x.len() != expected_elems || out.len() != expected_elems {
            return Err(CudaError::InvalidArgument(format!(
                "tensor size mismatch: expected {expected_elems}, x={}, out={}",
                x.len(),
                out.len()
            )));
        }
        if weight.len() != hidden_size {
            return Err(CudaError::InvalidArgument(format!(
                "weight length mismatch: expected {hidden_size}, got {}",
                weight.len()
            )));
        }

        let mut x_ptr = x.device_ptr();
        let mut w_ptr = weight.device_ptr();
        let mut o_ptr = out.device_ptr();
        let mut hidden_i32 = hidden_size as i32;
        let mut eps_val = eps;

        let mut params: [*mut c_void; 5] = [
            &mut x_ptr as *mut _ as *mut c_void,
            &mut w_ptr as *mut _ as *mut c_void,
            &mut o_ptr as *mut _ as *mut c_void,
            &mut hidden_i32 as *mut _ as *mut c_void,
            &mut eps_val as *mut _ as *mut c_void,
        ];

        // SAFETY: Arguments exactly match `rmsnorm_bf16_kernel` signature and all buffers are valid.
        unsafe {
            self.func
                .launch((rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }
}

/// Pure FP32 reference implementation of BF16 RMSNorm (matching Inkling 2 Mini `rms_norm_eps = 1e-6`).
pub fn rmsnorm_bf16_cpu_ref(
    x: &[u16],
    weight: &[u16],
    rows: usize,
    hidden_size: usize,
    eps: f32,
) -> Vec<u16> {
    let mut out = vec![0u16; rows * hidden_size];
    for r in 0..rows {
        let row_in = &x[r * hidden_size..(r + 1) * hidden_size];
        let row_out = &mut out[r * hidden_size..(r + 1) * hidden_size];
        let mut sum_sq = 0.0f64;
        for &bits in row_in {
            let v = bf16::from_bits(bits).to_f32() as f64;
            sum_sq += v * v;
        }
        let inv_rms = (1.0f64 / (sum_sq / hidden_size as f64 + eps as f64).sqrt()) as f32;
        for c in 0..hidden_size {
            let xf = bf16::from_bits(row_in[c]).to_f32();
            let wf = bf16::from_bits(weight[c]).to_f32();
            row_out[c] = bf16::from_f32(xf * inv_rms * wf).to_bits();
        }
    }
    out
}

#[derive(Debug, Clone)]
pub struct RmsNormVerificationReport {
    pub rows: usize,
    pub hidden_size: usize,
    pub eps: f32,
    pub max_abs_err: f32,
    pub rmse: f64,
    pub exact_bit_matches: usize,
    pub total_elems: usize,
    pub median_us: f64,
    pub effective_gb_s: f64,
}

impl RmsNormVerificationReport {
    pub fn passed(&self) -> bool {
        // BF16 has 7-bit mantissa (~0.78% ULP); against FP64 reference, max_abs_err <= 2e-2 for unit-scale values.
        self.max_abs_err <= 2.0e-2
    }
}

impl fmt::Display for RmsNormVerificationReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let exact_pct = 100.0 * self.exact_bit_matches as f64 / self.total_elems as f64;
        write!(
            f,
            "RMSNorm BF16 [{}x{}, eps={:e}]: max_abs_err={:.3e}, rmse={:.3e}, exact_bf16={:.2}%, median={:.2} us ({:.1} GB/s) -> {}",
            self.rows,
            self.hidden_size,
            self.eps,
            self.max_abs_err,
            self.rmse,
            exact_pct,
            self.median_us,
            self.effective_gb_s,
            if self.passed() { "PASS" } else { "FAIL" }
        )
    }
}

/// Deterministic xorshift64 generator for repeatable kernel verification inputs.
fn gen_bf16_vec(len: usize, seed: u64, scale: f32, offset: f32) -> Vec<u16> {
    let mut state = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let u = ((state >> 40) as f32) / ((1u32 << 24) as f32); // [0, 1)
        let val = (u * 2.0 - 1.0) * scale + offset;
        out.push(bf16::from_f32(val).to_bits());
    }
    out
}

pub fn verify_rmsnorm_bf16(
    ctx: &CudaContext,
    rows: usize,
    hidden_size: usize,
    eps: f32,
) -> CudaResult<RmsNormVerificationReport> {
    let total_elems = rows * hidden_size;
    let host_x = gen_bf16_vec(total_elems, 0x9E37_79B9_7F4A_7C15, 2.5, 0.0);
    let host_w = gen_bf16_vec(hidden_size, 0xD1B5_4A32_D192_ED03, 0.5, 1.0);
    let cpu_ref = rmsnorm_bf16_cpu_ref(&host_x, &host_w, rows, hidden_size, eps);

    let d_x = ctx.alloc_from_slice(&host_x)?;
    let d_w = ctx.alloc_from_slice(&host_w)?;
    let mut d_out = ctx.alloc::<u16>(total_elems)?;

    let stream = ctx.create_stream()?;
    let kernel = RmsNormKernel::load(ctx)?;

    // Warmup + correctness pass
    kernel.launch(&stream, &d_x, &d_w, &mut d_out, rows, hidden_size, eps)?;
    stream.synchronize()?;
    let gpu_out = d_out.to_vec()?;

    let mut max_abs_err = 0.0f32;
    let mut sq_err_sum = 0.0f64;
    let mut exact_bit_matches = 0usize;
    for (&g_bits, &r_bits) in gpu_out.iter().zip(cpu_ref.iter()) {
        if g_bits == r_bits {
            exact_bit_matches += 1;
        }
        let diff = (bf16::from_bits(g_bits).to_f32() - bf16::from_bits(r_bits).to_f32()).abs();
        if diff > max_abs_err {
            max_abs_err = diff;
        }
        sq_err_sum += (diff as f64) * (diff as f64);
    }
    let rmse = (sq_err_sum / total_elems as f64).sqrt();

    // Quick timing (20 warmup + 50 timed launches, median)
    for _ in 0..20 {
        kernel.launch(&stream, &d_x, &d_w, &mut d_out, rows, hidden_size, eps)?;
    }
    stream.synchronize()?;

    let mut samples_us = Vec::with_capacity(50);
    for _ in 0..50 {
        let t0 = Instant::now();
        kernel.launch(&stream, &d_x, &d_w, &mut d_out, rows, hidden_size, eps)?;
        stream.synchronize()?;
        samples_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    samples_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median_us = samples_us[samples_us.len() / 2];

    // Bytes moved: read x + write out + read weight
    let bytes_moved = (2 * total_elems + hidden_size) * 2;
    let effective_gb_s = (bytes_moved as f64) / (median_us * 1e-6) / 1e9;

    Ok(RmsNormVerificationReport {
        rows,
        hidden_size,
        eps,
        max_abs_err,
        rmse,
        exact_bit_matches,
        total_elems,
        median_us,
        effective_gb_s,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_sm120a_cubin_is_valid_elf() {
        let bytes = cubins::RMSNORM_BF16_CUBIN;
        assert!(bytes.len() > 256, "cubin unexpectedly tiny: {}", bytes.len());
        assert_eq!(&bytes[0..4], b"\x7fELF", "cubin does not have ELF header");
    }

    #[test]
    fn cpu_ref_rmsnorm_unit_vector() {
        let x: Vec<u16> = vec![bf16::from_f32(2.0).to_bits(); 16];
        let w: Vec<u16> = vec![bf16::from_f32(1.5).to_bits(); 16];
        let out = rmsnorm_bf16_cpu_ref(&x, &w, 1, 16, 1e-6);
        for bits in out {
            let v = bf16::from_bits(bits).to_f32();
            assert!((v - 1.5).abs() < 1e-2, "expected ~1.5, got {v}");
        }
    }

    /// Run on an SM120a GPU via:
    /// `cargo test -p genesis-cuda -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn gpu_sm120a_rmsnorm_bf16_verify() {
        let ctx = CudaContext::new(0).expect("failed to initialize CUDA device 0");
        let info = ctx.device_info().expect("failed to query device info");
        println!("{info}");
        assert_eq!((info.sm_major, info.sm_minor), (12, 0), "expected SM120 Blackwell GPU");

        for &(rows, hidden) in &[(1usize, 2304usize), (64, 2304), (4096, 2304), (17, 2305)] {
            let rep = verify_rmsnorm_bf16(&ctx, rows, hidden, 1e-6).expect("rmsnorm verify failed");
            println!("{rep}");
            assert!(rep.passed(), "RMSNorm numerical verification failed: {rep}");
        }
    }
}
