//! Phase 5B-3 GPU Tests: 27-Layer Qwen 4 Vision Golden Parity (`cos >= 0.995`) & `4x compute-sanitizer` Harness.

use genesis_cuda::{
    CudaContext, Qwen4VisionEncoder, Qwen4VisionImageInput, Qwen4VisionKernels, QWEN4_VIS_OUT_DIM,
};
use half::bf16;
use std::path::Path;

fn model_dir() -> String {
    std::env::var("GENESIS_QWEN4_MODEL_DIR")
        .unwrap_or_else(|_| "./models/Qwen4-35B-A3B-NVFP4".to_string())
}
const GOLDEN_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../benchmarks/golden_qwen4");

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (xf, yf) = (x as f64, y as f64);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

#[test]
#[ignore = "requires RTX 5090 sm_120a GPU, local Qwen4 checkpoint, and vision golden"]
fn test_qwen4_vision_27l_golden_parity() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.create_stream().unwrap();
    let vis = Qwen4VisionEncoder::load(&ctx, model_dir()).unwrap();
    let gdir = Path::new(GOLDEN_DIR);

    let rgb = std::fs::read(gdir.join("vision_256x256_rgb.u8.bin"))
        .expect("run scripts/qwen4_vision_golden.py first");
    let golden_raw = std::fs::read(gdir.join("vision_256x256_merged.f32.bin")).unwrap();
    let golden: Vec<f32> = golden_raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let pixels_hwc_f32: Vec<f32> = rgb
        .iter()
        .map(|&b| (b as f32) * (2.0 / 255.0) - 1.0)
        .collect();
    let img = Qwen4VisionImageInput {
        width: 256,
        height: 256,
        pixels_hwc_f32,
    };
    assert_eq!(img.num_merged_tokens(), 64);

    let t0 = std::time::Instant::now();
    let gpu_bf16 = vis.encode_image(&ctx, &stream, &img).unwrap();
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    assert_eq!(gpu_bf16.len(), 64 * QWEN4_VIS_OUT_DIM);

    let gpu_f32: Vec<f32> = gpu_bf16
        .iter()
        .map(|&bits| bf16::from_bits(bits).to_f32())
        .collect();
    let cos = cosine_sim(&golden, &gpu_f32);
    let max_err = golden
        .iter()
        .zip(gpu_f32.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!(
        "[Qwen4 Vision 27L Golden Parity 256x256 -> 64x2048] cos={cos:.6} max_err={max_err:.5} latency={ms:.2} ms vram={:.3} GiB",
        vis.weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    assert!(
        cos >= 0.995,
        "Qwen4 Vision 27L golden cosine {cos:.6} < 0.995!"
    );
}

#[test]
#[ignore = "requires RTX 5090 sm_120a GPU"]
fn ci_racecheck_qwen4_phase5b_vision_kernels() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.create_stream().unwrap();
    let kernels = Qwen4VisionKernels::load(&ctx).unwrap();

    let gh = 4i32;
    let gw = 4i32;
    let n_patches = gh * gw; // 16
    let n_merged = n_patches / 4; // 4
    let dim = 1152i32;
    let inter = 4304i32;

    let d_patches = ctx.alloc_zeroed::<u16>((n_patches as usize) * 1536).unwrap();
    let d_pw = ctx.alloc_zeroed::<u16>((dim as usize) * 1536).unwrap();
    let d_pb = ctx.alloc_zeroed::<u16>(dim as usize).unwrap();
    let d_pos = ctx.alloc_zeroed::<u16>(2304 * (dim as usize)).unwrap();
    let d_hidden = ctx.alloc_zeroed::<u16>((n_patches * dim) as usize).unwrap();
    let d_norm = ctx.alloc_zeroed::<u16>((n_patches * dim) as usize).unwrap();
    let d_w1 = ctx.alloc_zeroed::<u16>(dim as usize).unwrap();
    let d_b1 = ctx.alloc_zeroed::<u16>(dim as usize).unwrap();
    let d_qkv_w = ctx.alloc_zeroed::<u16>((dim * 3 * dim) as usize).unwrap();
    let d_qkv_b = ctx.alloc_zeroed::<u16>((dim * 3) as usize).unwrap();
    let d_qkv = ctx.alloc_zeroed::<u16>((n_patches * dim * 3) as usize).unwrap();
    let d_q = ctx.alloc_zeroed::<u16>((n_patches * dim) as usize).unwrap();
    let d_k = ctx.alloc_zeroed::<u16>((n_patches * dim) as usize).unwrap();
    let d_v = ctx.alloc_zeroed::<u16>((n_patches * dim) as usize).unwrap();
    let d_attn = ctx.alloc_zeroed::<u16>((n_patches * dim) as usize).unwrap();
    let d_fc1_w = ctx.alloc_zeroed::<u16>((inter * dim) as usize).unwrap();
    let d_fc1_b = ctx.alloc_zeroed::<u16>(inter as usize).unwrap();
    let d_mlp = ctx.alloc_zeroed::<u16>((n_patches * inter) as usize).unwrap();
    let d_fc2_w = ctx.alloc_zeroed::<u16>((dim * inter) as usize).unwrap();
    let d_m1_w = ctx.alloc_zeroed::<u16>(4608 * 4608).unwrap();
    let d_m1_b = ctx.alloc_zeroed::<u16>(4608).unwrap();
    let d_m1 = ctx.alloc_zeroed::<u16>((n_merged as usize) * 4608).unwrap();

    unsafe {
        kernels
            .gemm_bias_act_bf16(
                &stream,
                d_patches.device_ptr(),
                d_pw.device_ptr(),
                d_pb.device_ptr(),
                0,
                d_hidden.device_ptr(),
                n_patches,
                dim,
                1536,
                0,
            )
            .unwrap();
        kernels
            .add_pos_embed(
                &stream,
                d_hidden.device_ptr(),
                d_pos.device_ptr(),
                n_patches,
                gh,
                gw,
                dim,
                48,
            )
            .unwrap();
        kernels
            .layernorm_bf16(
                &stream,
                d_hidden.device_ptr(),
                d_w1.device_ptr(),
                d_b1.device_ptr(),
                d_norm.device_ptr(),
                n_patches,
                dim,
                1e-6,
            )
            .unwrap();
        kernels
            .gemm_bias_act_bf16(
                &stream,
                d_norm.device_ptr(),
                d_qkv_w.device_ptr(),
                d_qkv_b.device_ptr(),
                0,
                d_qkv.device_ptr(),
                n_patches,
                dim * 3,
                dim,
                0,
            )
            .unwrap();
        kernels
            .rope2d_qkv_split(
                &stream,
                d_qkv.device_ptr(),
                d_q.device_ptr(),
                d_k.device_ptr(),
                d_v.device_ptr(),
                n_patches,
                gw,
            )
            .unwrap();
        kernels
            .bidir_attn_bf16(
                &stream,
                d_q.device_ptr(),
                d_k.device_ptr(),
                d_v.device_ptr(),
                d_attn.device_ptr(),
                n_patches,
            )
            .unwrap();
        // Exercise act_mode=1 (gelu_pytorch_tanh), K=4304 tail (K%32==16!), residual, and act_mode=2 (gelu_exact)!
        kernels
            .gemm_bias_act_bf16(
                &stream,
                d_norm.device_ptr(),
                d_fc1_w.device_ptr(),
                d_fc1_b.device_ptr(),
                0,
                d_mlp.device_ptr(),
                n_patches,
                inter,
                dim,
                1,
            )
            .unwrap();
        kernels
            .gemm_bias_act_bf16(
                &stream,
                d_mlp.device_ptr(),
                d_fc2_w.device_ptr(),
                d_pb.device_ptr(),
                d_hidden.device_ptr(),
                d_hidden.device_ptr(),
                n_patches,
                dim,
                inter,
                0,
            )
            .unwrap();
        kernels
            .gemm_bias_act_bf16(
                &stream,
                d_norm.device_ptr(),
                d_m1_w.device_ptr(),
                d_m1_b.device_ptr(),
                0,
                d_m1.device_ptr(),
                n_merged,
                4608,
                4608,
                2,
            )
            .unwrap();
    }
    stream.synchronize().unwrap();
    println!("[Phase 5B Vision Racecheck Harness] ALL 5 Qwen4 Vision kernels executed cleanly!");
}
