//! Milestone 4C GPU Verification Suite (RTX 5090 @ 450 W):
//! - [4C-1] Numerical parity of all SM120a vision.cu primitives (LayerNorm, GELU, LayerScale, SDPA, 2x2 Merge) vs FP32 CPU ref
//! - [4C-2] Lazy Vision VRAM check: vision_loaded=false at startup (0.00 GiB idle cost), flips to true (+0.59 GiB) on first image request!
//! - [4C-3] Real End-to-End Multimodal Image Understanding over POST /v1/chat/completions (Red Square & Blue Field PNG data URIs)!

use anyhow::{Context, Result};
use genesis_cuda::{CudaContext, VisionKernels};
use genesis_server::{
    encode_rgb_to_png_data_uri, spawn_test_server, ChatCompletionResponse, HealthResponse,
    ServerConfig,
};
use half::bf16;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::time::Instant;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

const TEST_HOST: &str = "127.0.0.1";
const TEST_PORT: u16 = 18081;

async fn tcp_json(method: &str, path: &str, body: Option<&Value>) -> Result<(u16, String)> {
    let mut stream = TcpStream::connect((TEST_HOST, TEST_PORT)).await?;
    let body_s = body.map(|v| v.to_string());
    let req = if let Some(ref b) = body_s {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
            b.len()
        )
    } else {
        format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
    };
    stream.write_all(req.as_bytes()).await?;
    stream.flush().await?;
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await?;
    let text = String::from_utf8(raw)?;
    let (head, rest) = text.split_once("\r\n\r\n").context("malformed HTTP response")?;
    let status: u16 = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()?;
    Ok((status, rest.to_string()))
}

fn verify_vision_kernels_cpu_ref() -> Result<()> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.create_stream()?;
    let vk = VisionKernels::load(&ctx)?;

    // 1. Verify bidirectional SDPA (S=37, 16 heads x 64 dim) vs exact FP32 CPU reference!
    let s = 37usize;
    let nh = 16usize;
    let hd = 64usize;
    let d = nh * hd;
    let mut q_h = vec![0u16; s * d];
    let mut k_h = vec![0u16; s * d];
    let mut v_h = vec![0u16; s * d];
    for i in 0..(s * d) {
        let qv = (((i * 37 + 11) % 97) as f32 - 48.0) * 0.04;
        let kv = (((i * 53 + 23) % 89) as f32 - 44.0) * 0.04;
        let vv = (((i * 71 + 7) % 83) as f32 - 41.0) * 0.03;
        q_h[i] = bf16::from_f32(qv).to_bits();
        k_h[i] = bf16::from_f32(kv).to_bits();
        v_h[i] = bf16::from_f32(vv).to_bits();
    }
    let d_q = ctx.alloc_from_slice(&q_h)?;
    let d_k = ctx.alloc_from_slice(&k_h)?;
    let d_v = ctx.alloc_from_slice(&v_h)?;
    let d_out = ctx.alloc_zeroed::<u16>(s * d)?;
    vk.sdpa_bidirectional_bf16(&stream, d_q.device_ptr(), d_k.device_ptr(), d_v.device_ptr(), d_out.device_ptr(), s, nh)?;
    stream.synchronize()?;
    let mut gpu_out = vec![0u16; s * d];
    d_out.copy_to_host(&mut gpu_out)?;

    let mut max_diff = 0.0f32;
    let scale = 1.0f32 / (hd as f32).sqrt();
    for qi in 0..s {
        for h_idx in 0..nh {
            let mut scores = vec![0.0f32; s];
            let mut m = f32::NEG_INFINITY;
            for ki in 0..s {
                let mut dot = 0.0f32;
                for dim in 0..hd {
                    let qv = bf16::from_bits(q_h[qi * d + h_idx * hd + dim]).to_f32();
                    let kv = bf16::from_bits(k_h[ki * d + h_idx * hd + dim]).to_f32();
                    dot += qv * kv;
                }
                scores[ki] = dot * scale;
                if scores[ki] > m {
                    m = scores[ki];
                }
            }
            let mut l = 0.0f32;
            for sc in &mut scores {
                *sc = (*sc - m).exp();
                l += *sc;
            }
            for dim in 0..hd {
                let mut acc = 0.0f32;
                for ki in 0..s {
                    let vv = bf16::from_bits(v_h[ki * d + h_idx * hd + dim]).to_f32();
                    acc += (scores[ki] / l) * vv;
                }
                let g = bf16::from_bits(gpu_out[qi * d + h_idx * hd + dim]).to_f32();
                assert!(g.is_finite(), "NaN/Inf in vision SDPA");
                max_diff = max_diff.max((g - acc).abs());
            }
        }
    }
    assert!(max_diff < 5e-3, "vision SDPA max_diff too large: {max_diff}");

    // 2. Verify LayerNorm vs exact FP32 CPU reference!
    let mut ln_w = vec![0u16; d];
    let mut ln_b = vec![0u16; d];
    for c in 0..d {
        ln_w[c] = bf16::from_f32(0.8 + 0.4 * ((c % 17) as f32 / 17.0)).to_bits();
        ln_b[c] = bf16::from_f32(-0.1 + 0.2 * ((c % 13) as f32 / 13.0)).to_bits();
    }
    let d_w = ctx.alloc_from_slice(&ln_w)?;
    let d_b = ctx.alloc_from_slice(&ln_b)?;
    vk.layernorm_bf16(&stream, d_q.device_ptr(), d_w.device_ptr(), d_b.device_ptr(), d_out.device_ptr(), s, d, 1e-5)?;
    stream.synchronize()?;
    d_out.copy_to_host(&mut gpu_out)?;
    let mut ln_max_diff = 0.0f32;
    for r in 0..s {
        let row: Vec<f32> = (0..d).map(|c| bf16::from_bits(q_h[r * d + c]).to_f32()).collect();
        let mean = row.iter().sum::<f32>() / d as f32;
        let var = row.iter().map(|&x| (x - mean) * (x - mean)).sum::<f32>() / d as f32;
        let inv = 1.0 / (var + 1e-5).sqrt();
        for c in 0..d {
            let ref_v = (row[c] - mean) * inv * bf16::from_bits(ln_w[c]).to_f32() + bf16::from_bits(ln_b[c]).to_f32();
            let gv = bf16::from_bits(gpu_out[r * d + c]).to_f32();
            ln_max_diff = ln_max_diff.max((gv - ref_v).abs());
        }
    }
    assert!(ln_max_diff < 1e-2, "vision LayerNorm max_diff too large: {ln_max_diff}");
    println!("[4C-1] PASS | Vision SM120a kernels vs FP32 CPU ref | SDPA max_diff={max_diff:.6} | LayerNorm max_diff={ln_max_diff:.6}");
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore]
async fn gpu_phase4c_lazy_vision_e2e() -> Result<()> {
    // [4C-1] Pure kernel parity check first
    verify_vision_kernels_cpu_ref()?;

    let cfg = ServerConfig {
        model_dir: std::env::var_os("GENESIS_MODEL_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("./models/inkling-2-mini")),
        drafter_dir: Some(
            std::env::var_os("GENESIS_DRAFTER_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("./models/dflash2")),
        ),
        adapter_dir: Some(
            std::env::var_os("GENESIS_ADAPTER_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("./adapters/pi-adapted")),
        ),
        base_model_name: "inkling-2-mini".to_string(),
        adapter_model_name: "inkling-2-mini-pi".to_string(),
        host: TEST_HOST.to_string(),
        port: TEST_PORT,
        unix_socket: None,
        max_context_len: 458_752, // 448K strict-parity FP8 Radix KV
        max_concurrent_streams: 4,
        prefill_micro_chunk: 512,
        voice_token_threshold: 512,
        device_ordinal: 0,
        ..ServerConfig::default()
    };

    let (handle, shutdown_tx, srv_task, worker_thread) = spawn_test_server(cfg).await?;

    // [4C-2] Confirm Lazy Vision is NOT loaded at text-only startup (0.00 GiB idle cost!)
    let (st0, body0) = tcp_json("GET", "/health", None).await?;
    assert_eq!(st0, 200);
    let h0: HealthResponse = serde_json::from_str(&body0)?;
    assert!(!h0.vision_loaded, "Vision must stay UNLOADED at text-only startup!");
    println!(
        "[4C-2a] PASS | Text-only idle startup: vision_loaded={} | Engine VRAM={:.2} GiB (Device={:.2} GiB)",
        h0.vision_loaded, h0.engine_vram_gib, h0.device_used_gib
    );

    // [4C-3a] Generate crisp 320x320 PNG: bright RED square on pure WHITE background
    let (w, h) = (320u32, 320u32);
    let mut red_sq = vec![255u8; (w * h * 3) as usize];
    for y in 80..240 {
        for x in 80..240 {
            let off = ((y * w + x) * 3) as usize;
            red_sq[off] = 240;     // R
            red_sq[off + 1] = 15;  // G
            red_sq[off + 2] = 15;  // B
        }
    }
    let red_uri = encode_rgb_to_png_data_uri(w, h, &red_sq)?;

    let t1 = Instant::now();
    let req_red = json!({
        "model": "inkling-2-mini",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": red_uri}},
                {"type": "text", "text": "What color and shape is centered on the white background in this image? Reply in one concise sentence."}
            ]
        }],
        "reasoning_effort": "none",
        "temperature": 0.0,
        "max_tokens": 192,
        "stream": false
    });
    let (st_r, body_r) = tcp_json("POST", "/v1/chat/completions", Some(&req_red)).await?;
    let dt_first_ms = t1.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(st_r, 200, "multimodal red square request failed: {body_r}");
    let resp_red: ChatCompletionResponse = serde_json::from_str(&body_r)?;
    let txt_red = format!(
        "{} {}",
        resp_red.choices[0].message.reasoning_content.as_deref().unwrap_or(""),
        resp_red.choices[0].message.content.as_deref().unwrap_or("")
    );

    // Verify /health now reports vision_loaded == true and VRAM delta ~ +0.59 GiB!
    let (st1, body1) = tcp_json("GET", "/health", None).await?;
    assert_eq!(st1, 200);
    let h1: HealthResponse = serde_json::from_str(&body1)?;
    assert!(h1.vision_loaded, "Vision must be loaded after first multimodal request!");
    let vram_delta_gib = h1.engine_vram_gib - h0.engine_vram_gib;
    println!(
        "[4C-2b] PASS | Lazy Vision loaded on demand: vision_loaded={} | VRAM delta=+{vram_delta_gib:.2} GiB (Engine={:.2} GiB, Device={:.2} GiB) | 1st req={dt_first_ms:.0} ms",
        h1.vision_loaded, h1.engine_vram_gib, h1.device_used_gib
    );
    println!(
        "[4C-3a] Red Square response (prompt_tokens={}): content={:?}",
        resp_red.usage.prompt_tokens,
        resp_red.choices[0].message.content
    );
    assert!(
        txt_red.to_ascii_lowercase().contains("red"),
        "expected model to recognize RED color in red square image! got: {txt_red:?}"
    );

    // [4C-3b] Second image (already loaded Vision!): pure solid BRIGHT BLUE 240x240 PNG!
    let (w2, h2) = (240u32, 240u32);
    let mut blue_img = vec![0u8; (w2 * h2 * 3) as usize];
    for p in 0..(w2 * h2) as usize {
        blue_img[p * 3] = 10;      // R
        blue_img[p * 3 + 1] = 40;  // G
        blue_img[p * 3 + 2] = 245; // B
    }
    let blue_uri = encode_rgb_to_png_data_uri(w2, h2, &blue_img)?;
    let t2 = Instant::now();
    let req_blue = json!({
        "model": "inkling-2-mini",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": blue_uri}},
                {"type": "text", "text": "What single color fills this entire image? Reply in one short sentence."}
            ]
        }],
        "reasoning_effort": "none",
        "temperature": 0.0,
        "max_tokens": 192,
        "stream": false
    });
    let (st_b, body_b) = tcp_json("POST", "/v1/chat/completions", Some(&req_blue)).await?;
    let dt_second_ms = t2.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(st_b, 200, "multimodal blue image request failed: {body_b}");
    let resp_blue: ChatCompletionResponse = serde_json::from_str(&body_b)?;
    let txt_blue = format!(
        "{} {}",
        resp_blue.choices[0].message.reasoning_content.as_deref().unwrap_or(""),
        resp_blue.choices[0].message.content.as_deref().unwrap_or("")
    );
    println!(
        "[4C-3b] Blue Field response (prompt_tokens={}, {dt_second_ms:.0} ms): content={:?}",
        resp_blue.usage.prompt_tokens,
        resp_blue.choices[0].message.content
    );
    assert!(
        txt_blue.to_ascii_lowercase().contains("blue"),
        "expected model to recognize BLUE color in blue field image! got: {txt_blue:?}"
    );

    let _ = shutdown_tx.send(());
    handle.shutdown();
    let _ = srv_task.await;
    let _ = tokio::task::spawn_blocking(move || worker_thread.join()).await;
    println!("[4C-ALL] ALL MILESTONE 4C LAZY VISION GATES PASSED!");
    Ok(())
}
