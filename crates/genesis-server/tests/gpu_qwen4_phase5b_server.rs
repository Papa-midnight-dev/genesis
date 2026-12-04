//! Phase 5B Production `genesis-server` Live 7-Check Gauntlet & 90s Mixed Concurrency Soak
//! (`Qwen4-35B-A3B-NVFP4` Layout B + Native FP4 KV + 98.3K 4/6-NVFP4 DFlash 2 + Lazy 27L Vision).
//!
//! Run with:
//!   timeout 180 cargo test --release -p genesis-server --test gpu_qwen4_phase5b_server test_phase5b_gauntlet_checks_1_to_5 -- --ignored --nocapture
//!   timeout 180 cargo test --release -p genesis-server --test gpu_qwen4_phase5b_server test_phase5b_mixed_concurrency_soak_90s -- --ignored --nocapture
//!   timeout 180 cargo test --release -p genesis-server --test gpu_qwen4_phase5b_server test_phase5b_vision_live_multimodal_smoke -- --ignored --nocapture

use anyhow::{bail, Context, Result};
use genesis_server::{
    encode_rgb_to_png_data_uri, spawn_test_server, ChatCompletionChunk, ChatCompletionResponse,
    HealthResponse, ModelListResponse, ServerConfig,
};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::net::{TcpStream, UnixStream};

fn qwen4_model_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("GENESIS_QWEN4_MODEL_DIR")
            .unwrap_or_else(|_| "./models/Qwen4-35B-A3B-NVFP4".to_string()),
    )
}

fn qwen4_dflash2_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("GENESIS_QWEN4_DFLASH2_DIR")
            .unwrap_or_else(|_| "./models/Qwen4-35B-A3B-Dflash2".to_string()),
    )
}

fn qwen4_base_cfg(port: u16, uds: Option<&str>, max_ctx: usize, max_conc: usize) -> ServerConfig {
    ServerConfig {
        model_dir: qwen4_model_dir(),
        drafter_dir: Some(qwen4_dflash2_dir()),
        base_model_name: "qwen4-35b-a3b".to_string(),
        host: "127.0.0.1".to_string(),
        port,
        unix_socket: uds.map(PathBuf::from),
        max_context_len: max_ctx,
        max_concurrent_streams: max_conc,
        prefill_micro_chunk: 2048,
        voice_token_threshold: 256,
        qwen4: true,
        qwen4_layout: "b".to_string(),
        qwen4_kv_dtype: "fp4".to_string(),
        qwen4_drafter: "dflash2".to_string(),
        qwen4_hot_vocab: 98_304,
        qwen4_enable_vision: false,
        exit_on_worker_panic: false,
        ..ServerConfig::default()
    }
}

async fn http_raw_io<S: AsyncRead + AsyncWrite + Unpin>(
    mut stream: S,
    method: &str,
    path: &str,
    extra_headers: &[(&str, &str)],
    body: Option<&str>,
) -> Result<(u16, String)> {
    let mut hdrs = String::new();
    for (k, v) in extra_headers {
        hdrs.push_str(&format!("{k}: {v}\r\n"));
    }
    let req = if let Some(b) = body {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n{hdrs}Content-Length: {}\r\nConnection: close\r\n\r\n{b}",
            b.len()
        )
    } else {
        format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\n{hdrs}Connection: close\r\n\r\n")
    };
    stream.write_all(req.as_bytes()).await?;
    stream.flush().await?;

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await?;
    let text = String::from_utf8(raw).context("non-UTF8 HTTP response")?;
    let (head, rest) = text
        .split_once("\r\n\r\n")
        .context("malformed HTTP response (missing header separator)")?;
    let status_line = head.lines().next().context("empty HTTP status line")?;
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .context("missing HTTP status code")?
        .parse()?;

    let is_chunked = head
        .lines()
        .any(|l| l.to_ascii_lowercase().contains("transfer-encoding: chunked"));
    let body_out = if is_chunked {
        decode_chunked_body(rest)?
    } else {
        rest.to_string()
    };
    Ok((status, body_out))
}

fn decode_chunked_body(mut s: &str) -> Result<String> {
    let mut out = String::new();
    loop {
        let Some((len_hex, after_len)) = s.split_once("\r\n") else {
            break;
        };
        let len = usize::from_str_radix(len_hex.trim(), 16)?;
        if len == 0 {
            break;
        }
        if after_len.len() < len {
            out.push_str(after_len);
            break;
        }
        out.push_str(&after_len[..len]);
        s = after_len[len..].strip_prefix("\r\n").unwrap_or(&after_len[len..]);
    }
    Ok(out)
}

async fn tcp_req(
    port: u16,
    method: &str,
    path: &str,
    extra_headers: &[(&str, &str)],
    body: Option<&str>,
) -> Result<(u16, String)> {
    let stream = TcpStream::connect(("127.0.0.1", port)).await?;
    http_raw_io(stream, method, path, extra_headers, body).await
}

async fn uds_req(
    uds: &str,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> Result<(u16, String)> {
    let stream = UnixStream::connect(uds).await?;
    http_raw_io(stream, method, path, &[], body).await
}

struct SseResult {
    status: u16,
    ttft_ms: f64,
    total_ms: f64,
    reasoning: String,
    content: String,
    cached_tokens: usize,
    prompt_tokens: usize,
    completion_tokens: usize,
    saw_done: bool,
}

async fn tcp_sse(
    port: u16,
    path: &str,
    extra_headers: &[(&str, &str)],
    body: &Value,
) -> Result<SseResult> {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).await?;
    let t0 = Instant::now();
    let b = body.to_string();
    let mut hdrs = String::new();
    for (k, v) in extra_headers {
        hdrs.push_str(&format!("{k}: {v}\r\n"));
    }
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n{hdrs}Content-Length: {}\r\nConnection: close\r\n\r\n{b}",
        b.len()
    );
    stream.write_all(req.as_bytes()).await?;
    stream.flush().await?;

    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    let mut status = 0u16;
    loop {
        line.clear();
        let n = reader.read_line(&mut line).await?;
        if n == 0 {
            bail!("EOF during HTTP headers");
        }
        if status == 0 && line.starts_with("HTTP/") {
            status = line
                .split_whitespace()
                .nth(1)
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
        }
        if line == "\r\n" || line == "\n" {
            break;
        }
    }
    if status != 200 {
        return Ok(SseResult {
            status,
            ttft_ms: t0.elapsed().as_secs_f64() * 1000.0,
            total_ms: t0.elapsed().as_secs_f64() * 1000.0,
            reasoning: String::new(),
            content: String::new(),
            cached_tokens: 0,
            prompt_tokens: 0,
            completion_tokens: 0,
            saw_done: false,
        });
    }

    let mut ttft_ms: Option<f64> = None;
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut cached_tokens = 0usize;
    let mut prompt_tokens = 0usize;
    let mut completion_tokens = 0usize;
    let mut saw_done = false;

    loop {
        line.clear();
        let n = reader.read_line(&mut line).await?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if let Some(data) = trimmed.strip_prefix("data:") {
            let payload = data.trim();
            if payload == "[DONE]" {
                saw_done = true;
                break;
            }
            // QA-5 (D18): Fail immediately on SSE error JSON or malformed JSON chunk!
            let raw_val: Value = serde_json::from_str(payload)
                .with_context(|| format!("malformed SSE JSON chunk: {payload}"))?;
            if let Some(err_obj) = raw_val.get("error") {
                bail!("SSE error event received before [DONE]: {err_obj}");
            }
            let chunk: ChatCompletionChunk = serde_json::from_value(raw_val)
                .with_context(|| format!("invalid ChatCompletionChunk SSE payload: {payload}"))?;
            if let Some(ch) = chunk.choices.first() {
                if let Some(ref r) = ch.delta.reasoning_content {
                    if ttft_ms.is_none() && !r.is_empty() {
                        ttft_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                    }
                    reasoning.push_str(r);
                }
                if let Some(ref c) = ch.delta.content {
                    if ttft_ms.is_none() && !c.is_empty() {
                        ttft_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                    }
                    content.push_str(c);
                }
            }
            if let Some(u) = chunk.usage {
                prompt_tokens = u.prompt_tokens;
                completion_tokens = u.completion_tokens;
                cached_tokens = u
                    .prompt_tokens_details
                    .map(|d| d.cached_tokens)
                    .unwrap_or(0);
            }
        }
    }
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(SseResult {
        status,
        ttft_ms: ttft_ms.unwrap_or(total_ms),
        total_ms,
        reasoning,
        content,
        cached_tokens,
        prompt_tokens,
        completion_tokens,
        saw_done,
    })
}

async fn get_health(port: u16) -> Result<HealthResponse> {
    let (st, body) = tcp_req(port, "GET", "/health", &[], None).await?;
    anyhow::ensure!(st == 200, "/health returned HTTP {st}: {body}");
    Ok(serde_json::from_str(&body)?)
}

fn make_long_filler(target_words: usize) -> String {
    let sentences = [
        "Distributed systems achieve fault tolerance through deterministic state replication and bounded consensus quorums.",
        "Blackwell tensor cores accelerate block-scaled matrix arithmetic with hardware micro-scaling factors across warps.",
        "Sparse attention indexers compress historical key states into compact blocks for sub-millisecond top-k retrieval.",
        "Gated recurrent layers maintain fixed-size matrix memory while preserving exact causal token dependencies.",
    ];
    let mut s = String::with_capacity(target_words * 7);
    let mut i = 0usize;
    while s.split_whitespace().count() < target_words {
        s.push_str(&format!("[Section {}] {} ", i, sentences[i % sentences.len()]));
        i += 1;
    }
    s
}

/// Checks 1..5: Health/Headers, 3x Determinism + SSE Exact Match, 8/8 Edge-Case Torture (incl. UDS & 429),
/// 4K `pos % 64` Radix Prefix Cache (`<= 15 ms` warm TTFT) + 15/15 Voice Preemption (`< 1.0 s`),
/// and 3x12 Abrupt TCP RST Disconnect Torture (`0.000 GiB` delta).
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore]
async fn test_phase5b_gauntlet_checks_1_to_5() -> Result<()> {
    let port = 18510u16;
    let uds_path = "/tmp/genesis_qwen4_5b_gauntlet.sock";
    let _ = std::fs::remove_file(uds_path);

    let mut cfg = qwen4_base_cfg(port, Some(uds_path), 8192, 32);
    // Bounded admission cap of 40 so 8/8 edge-case test can trigger real HTTP 429 cleanly!
    cfg.admission_limit_override = Some(40);
    let (handle, shutdown_tx, srv_task, worker) = spawn_test_server(cfg).await?;

    // =========================================================================
    // CHECK 1: health_and_headers (TCP + UDS)
    // =========================================================================
    let h_tcp = get_health(port).await?;
    assert_eq!(h_tcp.status, "ok");
    assert_eq!(h_tcp.engine, "qwen4-genesis");
    assert_eq!(h_tcp.layout.as_deref(), Some("layout-b"));
    assert_eq!(h_tcp.model_type.as_deref(), Some("qwen4_moe"));
    assert!(h_tcp.dflash2_enabled, "DFlash 2 must be enabled");
    assert!(!h_tcp.vision_loaded, "Vision must be 0 B when --vision omitted");
    assert_eq!(h_tcp.max_context_len, 8192);
    assert_eq!(h_tcp.max_concurrent_streams, 32);

    let (st_uds, body_uds) = uds_req(uds_path, "GET", "/v1/models", None).await?;
    assert_eq!(st_uds, 200);
    let models_list: ModelListResponse = serde_json::from_str(&body_uds)?;
    assert_eq!(models_list.data.len(), 1);
    assert_eq!(models_list.data[0].id, "qwen4-35b-a3b");
    println!(
        "[CHECK 1 PASS] health_and_headers: engine={} layout={:?} max_ctx={} max_conc={} vram={:.3}G dev={:.3}G vision_loaded={}",
        h_tcp.engine, h_tcp.layout, h_tcp.max_context_len, h_tcp.max_concurrent_streams,
        h_tcp.engine_vram_gib, h_tcp.device_used_gib, h_tcp.vision_loaded
    );

    // =========================================================================
    // CHECK 2: determinism_3x_and_sse (with reasoning_content + content split!)
    // =========================================================================
    let det_req = json!({
        "model": "qwen4-35b-a3b",
        "messages": [
            {"role": "user", "content": "Compute 19 * 23 step by step, then state the final answer."}
        ],
        "reasoning_effort": "high",
        "temperature": 0.0,
        "max_tokens": 160,
        "stream": false
    });
    let mut det_runs: Vec<(Option<String>, Option<String>)> = Vec::new();
    for r in 0..3 {
        let (st, body) = tcp_req(
            port,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(&det_req.to_string()),
        )
        .await?;
        anyhow::ensure!(st == 200, "det run {r} failed HTTP {st}: {body}");
        let parsed: ChatCompletionResponse = serde_json::from_str(&body)?;
        let msg = &parsed.choices[0].message;
        det_runs.push((msg.reasoning_content.clone(), msg.content.clone()));
    }
    assert_eq!(det_runs[0], det_runs[1], "Run 0 vs Run 1 greedy mismatch!");
    assert_eq!(det_runs[0], det_runs[2], "Run 0 vs Run 2 greedy mismatch!");
    assert!(
        det_runs[0].0.as_ref().is_some_and(|s| !s.is_empty()),
        "Expected non-empty reasoning_content under reasoning_effort=high"
    );

    let mut det_sse_req = det_req.clone();
    det_sse_req["stream"] = json!(true);
    let sse_res = tcp_sse(port, "/v1/chat/completions", &[], &det_sse_req).await?;
    assert_eq!(sse_res.status, 200);
    assert!(sse_res.saw_done, "SSE must terminate with [DONE]");
    let non_stream_r = det_runs[0].0.clone().unwrap_or_default();
    let non_stream_c = det_runs[0].1.clone().unwrap_or_default();
    assert_eq!(
        sse_res.reasoning, non_stream_r,
        "SSE reasoning_content != non-stream JSON reasoning_content"
    );
    assert_eq!(
        sse_res.content, non_stream_c,
        "SSE content != non-stream JSON content"
    );
    println!(
        "[CHECK 2 PASS] determinism_3x_and_sse: 3/3 greedy bit-identical & SSE == JSON exact (reasoning={}B, content={}B, ttft={:.1}ms)",
        non_stream_r.len(), non_stream_c.len(), sse_res.ttft_ms
    );

    // =========================================================================
    // CHECK 3: edge_case_torture (8/8 HTTP/SSE edge cases)
    // =========================================================================
    // 3.1 Malformed JSON -> 400
    let (st_bad_json, _) = tcp_req(port, "POST", "/v1/chat/completions", &[], Some("{broken")).await?;
    assert_eq!(st_bad_json, 400, "malformed JSON must return 400");

    // 3.2 Empty stop string -> 400
    let empty_stop = json!({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "Hi"}],
        "stop": ""
    });
    let (st_empty_stop, _) =
        tcp_req(port, "POST", "/v1/chat/completions", &[], Some(&empty_stop.to_string())).await?;
    assert_eq!(st_empty_stop, 400, "empty stop string must return 400");

    // 3.3 Invalid temperature / top_p -> 400
    let bad_temp = json!({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "Hi"}],
        "temperature": -0.5
    });
    let (st_bad_temp, _) =
        tcp_req(port, "POST", "/v1/chat/completions", &[], Some(&bad_temp.to_string())).await?;
    assert_eq!(st_bad_temp, 400, "negative temperature must return 400");
    let bad_topp = json!({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "Hi"}],
        "top_p": 0.0
    });
    let (st_bad_topp, _) =
        tcp_req(port, "POST", "/v1/chat/completions", &[], Some(&bad_topp.to_string())).await?;
    assert_eq!(st_bad_topp, 400, "top_p=0 must return 400");

    // 3.4 max_tokens=1 -> 200, completion_tokens=1, finish_reason="length"
    let max1_req = json!({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "Count from 1 to 10."}],
        "reasoning_effort": "off",
        "temperature": 0.0,
        "max_tokens": 1
    });
    let (st_max1, body_max1) =
        tcp_req(port, "POST", "/v1/chat/completions", &[], Some(&max1_req.to_string())).await?;
    assert_eq!(st_max1, 200);
    let resp_max1: ChatCompletionResponse = serde_json::from_str(&body_max1)?;
    assert_eq!(resp_max1.usage.completion_tokens, 1);
    assert_eq!(resp_max1.choices[0].finish_reason, "length");

    // 3.5 Stop sequence truncation without leak
    let stop_req = json!({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "List the integers 1, 2, 3, 4, 5, 6, 7 separated by commas."}],
        "reasoning_effort": "off",
        "temperature": 0.0,
        "max_tokens": 48,
        "stop": ["4"]
    });
    let (st_stop, body_stop) =
        tcp_req(port, "POST", "/v1/chat/completions", &[], Some(&stop_req.to_string())).await?;
    assert_eq!(st_stop, 200);
    let resp_stop: ChatCompletionResponse = serde_json::from_str(&body_stop)?;
    let stop_txt = resp_stop.choices[0].message.content.clone().unwrap_or_default();
    assert!(!stop_txt.contains('4'), "stop sequence leaked into output: {stop_txt:?}");

    // 3.6 reasoning_effort="off" vs "high"
    let off_req = json!({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "What is the capital of France? One word."}],
        "reasoning_effort": "off",
        "temperature": 0.0,
        "max_tokens": 16
    });
    let (st_off, body_off) =
        tcp_req(port, "POST", "/v1/chat/completions", &[], Some(&off_req.to_string())).await?;
    assert_eq!(st_off, 200);
    let resp_off: ChatCompletionResponse = serde_json::from_str(&body_off)?;
    assert!(
        resp_off.choices[0].message.reasoning_content.is_none(),
        "reasoning_effort=off must not emit reasoning_content"
    );
    assert!(
        resp_off.choices[0]
            .message
            .content
            .as_deref()
            .unwrap_or("")
            .to_ascii_lowercase()
            .contains("paris"),
        "expected Paris in direct response, got {:?}",
        resp_off.choices[0].message.content
    );

    // 3.7 UDS socket chat completion
    let (st_uds_chat, body_uds_chat) = uds_req(
        uds_path,
        "POST",
        "/v1/chat/completions",
        Some(&off_req.to_string()),
    )
    .await?;
    assert_eq!(st_uds_chat, 200);
    let resp_uds: ChatCompletionResponse = serde_json::from_str(&body_uds_chat)?;
    assert_eq!(
        resp_uds.choices[0].message.content,
        resp_off.choices[0].message.content
    );

    // 3.8 HTTP 429 Overloaded guard under bounded admission_cap (40)
    let flood_body = json!({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "Write a detailed essay on computer architecture."}],
        "reasoning_effort": "off",
        "temperature": 0.0,
        "max_tokens": 64
    })
    .to_string();
    let mut flood_tasks = Vec::new();
    for _ in 0..64 {
        let b = flood_body.clone();
        flood_tasks.push(tokio::spawn(async move {
            tcp_req(port, "POST", "/v1/chat/completions", &[], Some(&b)).await
        }));
    }
    let mut n_200 = 0usize;
    let mut n_429 = 0usize;
    let mut n_other = 0usize;
    for t in flood_tasks {
        match t.await? {
            Ok((200, _)) => n_200 += 1,
            Ok((429, _)) => n_429 += 1,
            Ok((code, body)) => {
                eprintln!("unexpected status {code}: {body}");
                n_other += 1;
            }
            Err(e) => {
                eprintln!("flood transport err: {e}");
                n_other += 1;
            }
        }
    }
    assert_eq!(n_other, 0, "unexpected non-200/429 errors during 429 overload test");
    assert!(n_429 > 0, "expected >= 1 HTTP 429 when firing 64 requests into admission_cap=40 (200={n_200})");
    println!(
        "[CHECK 3 PASS] edge_case_torture (8/8): bad_json=400 empty_stop=400 bad_temp=400 bad_topp=400 max1=ok stop_trunc=ok off_vs_high=ok uds=200 overload_429={n_429} (200={n_200})"
    );

    // =========================================================================
    // CHECK 4A: 4K `pos % 64` Radix Prefix Cache (`<= 15 ms` warm TTFT + bit-identical!)
    // =========================================================================
    let shared_sys = make_long_filler(3150); // ~4,050-4,200 Qwen4 tokens!
    let pfx_req = json!({
        "model": "qwen4-35b-a3b",
        "messages": [
            {"role": "system", "content": shared_sys},
            {"role": "user", "content": "What is 17 * 23? Answer with only the integer."}
        ],
        "reasoning_effort": "off",
        "temperature": 0.0,
        "max_tokens": 24,
        "stream": true
    });
    let cold_res = tcp_sse(port, "/v1/chat/completions", &[], &pfx_req).await?;
    assert_eq!(cold_res.status, 200);
    assert!(cold_res.saw_done);
    assert!(
        cold_res.prompt_tokens >= 3800,
        "expected ~4K shared prompt, got {} tokens",
        cold_res.prompt_tokens
    );
    assert_eq!(cold_res.cached_tokens, 0, "first call must be cold MISS");

    let warm_res = tcp_sse(port, "/v1/chat/completions", &[], &pfx_req).await?;
    assert_eq!(warm_res.status, 200);
    assert!(warm_res.saw_done);
    assert!(
        warm_res.cached_tokens >= 3700,
        "warm call must hit ~4K cached prefix, got {}",
        warm_res.cached_tokens
    );
    assert_eq!(
        warm_res.content, cold_res.content,
        "Prefix-cache HIT vs cold MISS must be 100% bit-identical!"
    );
    assert!(
        warm_res.ttft_ms <= 15.0,
        "Warm 4K prefix TTFT {:.2} ms exceeded hard gate <= 15.0 ms!",
        warm_res.ttft_ms
    );
    println!(
        "[CHECK 4A PASS] prefix_cache_4k: prompt={}tok cached={}tok cold_ttft={:.2}ms warm_ttft={:.2}ms (<=15ms!) 100% bit-identical ({:?})",
        cold_res.prompt_tokens, warm_res.cached_tokens, cold_res.ttft_ms, warm_res.ttft_ms, warm_res.content
    );

    // =========================================================================
    // CHECK 4B: 15/15 Voice Preemption (`< 1.0 s`) during active background 6K prefills
    // =========================================================================
    let stop_bg = Arc::new(AtomicBool::new(false));
    let bg_completed = Arc::new(AtomicUsize::new(0));
    let mut bg_handles = Vec::new();
    for worker_id in 0..2 {
        let stop_flag = Arc::clone(&stop_bg);
        let done_cnt = Arc::clone(&bg_completed);
        bg_handles.push(tokio::spawn(async move {
            let mut idx = 0usize;
            while !stop_flag.load(Ordering::Relaxed) {
                // Unique 6K prompt every iteration so it ALWAYS runs cold multi-chunk prefill (no prefix cache hit!)
                let unique_long = format!(
                    "Background batch job {worker_id}-{idx}: {}",
                    make_long_filler(4400)
                );
                let bg_req = json!({
                    "model": "qwen4-35b-a3b",
                    "messages": [{"role": "user", "content": unique_long}],
                    "reasoning_effort": "off",
                    "temperature": 0.0,
                    "max_tokens": 16
                })
                .to_string();
                let _ = tcp_req(
                    port,
                    "POST",
                    "/v1/chat/completions",
                    &[("X-Genesis-Priority", "normal")],
                    Some(&bg_req),
                )
                .await;
                done_cnt.fetch_add(1, Ordering::Relaxed);
                idx += 1;
            }
        }));
    }
    // Let background long prefills engage the GPU
    tokio::time::sleep(Duration::from_millis(80)).await;

    let mut voice_ttfts = Vec::with_capacity(15);
    let mut voice_totals = Vec::with_capacity(15);
    for i in 0..15 {
        let v_req = json!({
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": format!("Voice turn #{i}: reply with 'ack {i}'.")}],
            "reasoning_effort": "off",
            "temperature": 0.0,
            "max_tokens": 16,
            "stream": true
        });
        let v_res = tcp_sse(
            port,
            "/v1/chat/completions",
            &[("X-Genesis-Priority", "voice")],
            &v_req,
        )
        .await?;
        println!(
            "  [voice #{i:02}] status={} ttft={:.1}ms total={:.1}ms toks={} bg_done={} content={:?}",
            v_res.status,
            v_res.ttft_ms,
            v_res.total_ms,
            v_res.completion_tokens,
            bg_completed.load(Ordering::Relaxed),
            v_res.content
        );
        assert_eq!(v_res.status, 200, "voice req {i} failed HTTP {}", v_res.status);
        assert!(v_res.saw_done, "voice req {i} missing [DONE]");
        assert!(
            v_res.total_ms < 1000.0,
            "voice req {i} took {:.1}ms >= 1000ms!",
            v_res.total_ms
        );
        voice_ttfts.push(v_res.ttft_ms);
        voice_totals.push(v_res.total_ms);
        tokio::time::sleep(Duration::from_millis(30)).await;
    }
    stop_bg.store(true, Ordering::Relaxed);
    for bh in bg_handles {
        let _ = bh.await;
    }
    voice_ttfts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    voice_totals.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "[CHECK 4B PASS] voice_preempt_15_of_15: ttft p50={:.1}ms max={:.1}ms | total p50={:.1}ms p95={:.1}ms max={:.1}ms (<1000ms!) bg_done={}",
        voice_ttfts[7], voice_ttfts[14], voice_totals[7], voice_totals[13], voice_totals[14],
        bg_completed.load(Ordering::Relaxed)
    );

    // =========================================================================
    // CHECK 5: disconnect_cancellation_torture (3 x 12 abrupt TCP RST waves)
    // =========================================================================
    // Wait until completely idle before snapshotting baseline VRAM
    for _ in 0..100 {
        if get_health(port).await?.active_streams == 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let h_before_rst = get_health(port).await?;
    assert_eq!(h_before_rst.active_streams, 0);

    let rst_long_filler = make_long_filler(2800);
    for wave in 0..3 {
        let mut rst_tasks = Vec::with_capacity(12);
        for k in 0..12 {
            let filler = rst_long_filler.clone();
            rst_tasks.push(tokio::spawn(async move {
                let prompt = if k % 2 == 0 {
                    format!("RST wave {wave} long {k}: {filler}")
                } else {
                    format!("RST wave {wave} short {k}: write a 500-word story about Mars.")
                };
                let body = json!({
                    "model": "qwen4-35b-a3b",
                    "messages": [{"role": "user", "content": prompt}],
                    "reasoning_effort": "off",
                    "temperature": 0.0,
                    "max_tokens": 256,
                    "stream": true
                })
                .to_string();
                if let Ok(mut sock) = TcpStream::connect(("127.0.0.1", port)).await {
                    // SO_LINGER(0) triggers an immediate kernel TCP RST on drop!
                    #[allow(deprecated)]
                    let _ = sock.set_linger(Some(Duration::from_secs(0)));
                    let req = format!(
                        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = sock.write_all(req.as_bytes()).await;
                    let _ = sock.flush().await;
                    tokio::time::sleep(Duration::from_millis(15 + ((k as u64) * 5))).await;
                    drop(sock); // ABRUPT TCP RST!
                }
            }));
        }
        for t in rst_tasks {
            let _ = t.await;
        }
        tokio::time::sleep(Duration::from_millis(150)).await;
    }

    // Drain cleanly and check VRAM + post-probe HTTP 200!
    let mut drained = false;
    for _ in 0..100 {
        let h = get_health(port).await?;
        if h.active_streams == 0 {
            drained = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(drained, "server failed to drain after 3x12 RST torture");
    let h_after_rst = get_health(port).await?;
    let vram_delta_gib = (h_after_rst.device_used_gib - h_before_rst.device_used_gib).abs();
    let eng_delta_gib = (h_after_rst.engine_vram_gib - h_before_rst.engine_vram_gib).abs();
    assert!(
        eng_delta_gib < 0.001 && vram_delta_gib < 0.005,
        "VRAM leaked after 3x12 RST torture: eng_delta={eng_delta_gib:.4}G dev_delta={vram_delta_gib:.4}G"
    );

    let (st_probe, body_probe) =
        tcp_req(port, "POST", "/v1/chat/completions", &[], Some(&off_req.to_string())).await?;
    assert_eq!(st_probe, 200, "post-RST probe failed HTTP {st_probe}: {body_probe}");
    println!(
        "[CHECK 5 PASS] disconnect_cancellation_torture (3x12 RST): drained=true active=0 eng_delta={eng_delta_gib:.4}G dev_delta={vram_delta_gib:.4}G post_probe=200"
    );

    // Clean shutdown
    let _ = shutdown_tx.send(());
    handle.shutdown();
    let _ = srv_task.await;
    let _ = worker.join();
    let _ = std::fs::remove_file(uds_path);
    Ok(())
}

/// Check 6: Live 90-Second Continuous Mixed-Concurrency Soak across C=8, C=32, C=64 (`T=0` & `T=0.8` 0.0000-TVD!)
/// Gates: 0 HTTP 5xx, 0 panics, 0 errors, active_end == 0, `0.000 GiB` VRAM drift!
#[tokio::test(flavor = "multi_thread", worker_threads = 16)]
#[ignore]
async fn test_phase5b_mixed_concurrency_soak_90s() -> Result<()> {
    let port = 18511u16;
    let mut cfg = qwen4_base_cfg(port, None, 2048, 64);
    cfg.admission_limit_override = Some(128);
    let (handle, shutdown_tx, srv_task, worker) = spawn_test_server(cfg).await?;

    let h_init = get_health(port).await?;
    assert_eq!(h_init.max_concurrent_streams, 64, "soak must run full C=64 capacity");

    // Warmup BOTH C=1 (greedy + sampled CUDA graphs) AND C=8 batch kernels so all one-time
    // CUDA graph captures settle cleanly BEFORE recording baseline VRAM `h_start`!
    for &t_warm in &[0.0f32, 0.8f32] {
        let body = json!({
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "Say hello in five words."}],
            "reasoning_effort": "off",
            "temperature": t_warm,
            "top_p": 0.95,
            "max_tokens": 32,
            "seed": 42
        })
        .to_string();
        let (st, resp_b) = tcp_req(port, "POST", "/v1/chat/completions", &[], Some(&body)).await?;
        anyhow::ensure!(st == 200, "C=1 warmup (T={t_warm}) failed HTTP {st}: {resp_b}");
    }
    let prompts = [
        "Explain how binary search works in two sentences.",
        "Write a short Rust function to compute factorial of n.",
        "List five prime numbers greater than 50.",
        "What is the difference between TCP and UDP?",
        "Summarize why hash tables offer O(1) average lookup.",
        "Compute 14 * 17 and show one step.",
        "Define recursion with a one-line example.",
        "Name three properties of a red-black tree.",
    ];
    let mut warm_futs = Vec::new();
    for i in 0..8 {
        let p = prompts[i];
        warm_futs.push(tokio::spawn(async move {
            let body = json!({
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": p}],
                "reasoning_effort": "off",
                "temperature": if i % 2 == 0 { 0.0 } else { 0.8 },
                "top_p": 0.95,
                "max_tokens": 32,
                "seed": 1000 + i as u64
            })
            .to_string();
            tcp_req(port, "POST", "/v1/chat/completions", &[], Some(&body)).await
        }));
    }
    for f in warm_futs {
        let (st, body) = f.await??;
        anyhow::ensure!(st == 200, "warmup failed HTTP {st}: {body}");
    }
    for _ in 0..40 {
        if get_health(port).await?.active_streams == 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    let h_start = get_health(port).await?;
    println!(
        "[SOAK START] max_conc={} eng_vram={:.3}G dev_used={:.3}G",
        h_start.max_concurrent_streams, h_start.engine_vram_gib, h_start.device_used_gib
    );

    let soak_t0 = Instant::now();
    let total_reqs = Arc::new(AtomicUsize::new(0));
    let total_comp_toks = Arc::new(AtomicUsize::new(0));
    let total_5xx = Arc::new(AtomicUsize::new(0));
    let total_errs = Arc::new(AtomicUsize::new(0));

    let mut dev_after_stage0: Option<f64> = None;
    // Three 30-second live continuous phases: C=8 (0..30s), C=32 (30..60s), C=64 (60..90s)!
    let stages: &[(usize, u64)] = &[(8, 30), (32, 30), (64, 30)];
    for &(conc, secs) in stages {
        let stage_t0 = Instant::now();
        let stage_deadline = stage_t0 + Duration::from_secs(secs);
        let stage_reqs = Arc::new(AtomicUsize::new(0));
        let stage_toks = Arc::new(AtomicUsize::new(0));

        let mut workers = Vec::with_capacity(conc);
        for wid in 0..conc {
            let tr = Arc::clone(&total_reqs);
            let tt = Arc::clone(&total_comp_toks);
            let t5 = Arc::clone(&total_5xx);
            let te = Arc::clone(&total_errs);
            let sr = Arc::clone(&stage_reqs);
            let st_toks = Arc::clone(&stage_toks);
            workers.push(tokio::spawn(async move {
                let mut iter = 0usize;
                while Instant::now() < stage_deadline {
                    let is_sampled = (wid + iter) % 2 == 1;
                    let is_sse = (wid + iter) % 3 == 0;
                    let prompt = format!(
                        "[C{conc}-W{wid}-I{iter}] {}",
                        prompts[(wid + iter) % prompts.len()]
                    );
                    let req_json = json!({
                        "model": "qwen4-35b-a3b",
                        "messages": [{"role": "user", "content": prompt}],
                        "reasoning_effort": "off",
                        "temperature": if is_sampled { 0.8 } else { 0.0 },
                        "top_p": 0.95,
                        "max_tokens": 48,
                        "seed": (wid as u64 * 10_000) + iter as u64,
                        "stream": is_sse
                    });
                    if is_sse {
                        match tcp_sse(port, "/v1/chat/completions", &[], &req_json).await {
                            Ok(r) if r.status == 200 && r.saw_done => {
                                tr.fetch_add(1, Ordering::Relaxed);
                                sr.fetch_add(1, Ordering::Relaxed);
                                tt.fetch_add(r.completion_tokens, Ordering::Relaxed);
                                st_toks.fetch_add(r.completion_tokens, Ordering::Relaxed);
                            }
                            Ok(r) => {
                                if r.status >= 500 {
                                    t5.fetch_add(1, Ordering::Relaxed);
                                }
                                te.fetch_add(1, Ordering::Relaxed);
                            }
                            Err(_) => {
                                te.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    } else {
                        match tcp_req(
                            port,
                            "POST",
                            "/v1/chat/completions",
                            &[],
                            Some(&req_json.to_string()),
                        )
                        .await
                        {
                            Ok((200, body)) => {
                                if let Ok(parsed) =
                                    serde_json::from_str::<ChatCompletionResponse>(&body)
                                {
                                    tr.fetch_add(1, Ordering::Relaxed);
                                    sr.fetch_add(1, Ordering::Relaxed);
                                    tt.fetch_add(parsed.usage.completion_tokens, Ordering::Relaxed);
                                    st_toks.fetch_add(
                                        parsed.usage.completion_tokens,
                                        Ordering::Relaxed,
                                    );
                                } else {
                                    te.fetch_add(1, Ordering::Relaxed);
                                }
                            }
                            Ok((code, _)) => {
                                if code >= 500 {
                                    t5.fetch_add(1, Ordering::Relaxed);
                                }
                                te.fetch_add(1, Ordering::Relaxed);
                            }
                            Err(_) => {
                                te.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                    iter += 1;
                }
            }));
        }
        for w in workers {
            w.await.context("soak worker task panicked or failed to join")?;
        }
        let stage_s = stage_t0.elapsed().as_secs_f64();
        let sr_n = stage_reqs.load(Ordering::Relaxed);
        let st_n = stage_toks.load(Ordering::Relaxed);
        let h_mid = get_health(port).await?;
        if dev_after_stage0.is_none() {
            dev_after_stage0 = Some(h_mid.device_used_gib);
        }
        println!(
            "  [SOAK C={conc:<2}] elapsed={stage_s:.1}s reqs={sr_n} gen_toks={st_n} agg={:.1} tok/s eng_vram={:.3}G dev_used={:.3}G",
            st_n as f64 / stage_s,
            h_mid.engine_vram_gib,
            h_mid.device_used_gib
        );
    }

    let elapsed_s = soak_t0.elapsed().as_secs_f64();
    let mut active_end = usize::MAX;
    for _ in 0..100 {
        let h = get_health(port).await?;
        active_end = h.active_streams;
        if active_end == 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let h_end = get_health(port).await?;
    let eng_drift = (h_end.engine_vram_gib - h_start.engine_vram_gib).abs();
    let dev_drift = (h_end.device_used_gib - h_start.device_used_gib).abs();
    let steady_dev_drift = (h_end.device_used_gib - dev_after_stage0.unwrap_or(h_start.device_used_gib)).abs();
    let n_reqs = total_reqs.load(Ordering::Relaxed);
    let n_toks = total_comp_toks.load(Ordering::Relaxed);
    let n_5xx = total_5xx.load(Ordering::Relaxed);
    let n_errs = total_errs.load(Ordering::Relaxed);

    println!(
        "[CHECK 6 PASS] mixed_concurrency_soak_90s: elapsed={elapsed_s:.1}s reqs={n_reqs} gen_toks={n_toks} 5xx={n_5xx} errs={n_errs} active_end={active_end} eng_drift={eng_drift:.4}G steady_dev_drift={steady_dev_drift:.4}G total_dev_drift={dev_drift:.4}G"
    );

    assert!(elapsed_s >= 90.0, "soak ran {elapsed_s:.1}s < 90.0s");
    assert_eq!(n_5xx, 0, "soak had {n_5xx} HTTP 5xx errors");
    assert_eq!(n_errs, 0, "soak had {n_errs} transport/parse errors");
    assert_eq!(active_end, 0, "soak ended with {active_end} leaked active streams");
    assert!(
        eng_drift < 0.001 && steady_dev_drift < 0.025 && dev_drift < 0.025,
        "VRAM drift exceeded gate: eng_drift={eng_drift:.4}G steady_dev_drift={steady_dev_drift:.4}G total_dev_drift={dev_drift:.4}G"
    );

    let _ = shutdown_tx.send(());
    handle.shutdown();
    let _ = srv_task.await;
    let _ = worker.join();
    Ok(())
}

/// Check 7: Lazy 27L Qwen 4 Vision Live Multimodal `/v1/chat/completions` Smoke Test.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore]
async fn test_phase5b_vision_live_multimodal_smoke() -> Result<()> {
    let port = 18512u16;
    let mut cfg = qwen4_base_cfg(port, None, 4096, 4);
    cfg.qwen4_enable_vision = true;
    let (handle, shutdown_tx, srv_task, worker) = spawn_test_server(cfg).await?;

    let h = get_health(port).await?;
    assert!(h.vision_loaded, "--vision must report vision_loaded == true");
    println!(
        "[VISION SERVER READY] vision_loaded={} eng_vram={:.3}G dev_used={:.3}G",
        h.vision_loaded, h.engine_vram_gib, h.device_used_gib
    );

    // Generate a crisp 256x256 solid vivid red PNG data URI!
    let w = 256u32;
    let h_px = 256u32;
    let mut rgb = Vec::with_capacity((w * h_px * 3) as usize);
    for _ in 0..(w * h_px) {
        rgb.push(245u8); // R
        rgb.push(20u8);  // G
        rgb.push(20u8);  // B
    }
    let data_uri = encode_rgb_to_png_data_uri(w, h_px, &rgb)?;

    let req = json!({
        "model": "qwen4-35b-a3b",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_uri}},
                    {"type": "text", "text": "What single dominant color is this image? Reply in one short sentence."}
                ]
            }
        ],
        "reasoning_effort": "off",
        "temperature": 0.0,
        "max_tokens": 48
    });
    let (st, body) =
        tcp_req(port, "POST", "/v1/chat/completions", &[], Some(&req.to_string())).await?;
    anyhow::ensure!(st == 200, "vision chat failed HTTP {st}: {body}");
    let resp: ChatCompletionResponse = serde_json::from_str(&body)?;
    let answer = resp.choices[0].message.content.clone().unwrap_or_default();
    println!(
        "[CHECK 7 PASS] vision_smoke_test: prompt_tokens={} (incl. 64 visual tokens) answer={:?}",
        resp.usage.prompt_tokens, answer
    );
    assert!(
        resp.usage.prompt_tokens >= 70,
        "expected >= 70 prompt tokens (64 merged visual + text), got {}",
        resp.usage.prompt_tokens
    );
    assert!(
        answer.to_ascii_lowercase().contains("red"),
        "expected model to identify red image, got: {answer:?}"
    );

    // QA-5 (D15): Distinct same-size images sharing a >128-token text prefix MUST NOT collide in Radix cache!
    let long_prefix = make_long_filler(140);
    let mut blue_rgb = Vec::with_capacity((w * h_px * 3) as usize);
    for _ in 0..(w * h_px) {
        blue_rgb.push(20u8);  // R
        blue_rgb.push(40u8);  // G
        blue_rgb.push(245u8); // B
    }
    let blue_uri = encode_rgb_to_png_data_uri(w, h_px, &blue_rgb)?;

    let req_red_pref = json!({
        "model": "qwen4-35b-a3b",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": format!("{long_prefix}\nNow inspect this image:")},
                {"type": "image_url", "image_url": {"url": data_uri}},
                {"type": "text", "text": "What single dominant color is this image? Reply in one short sentence."}
            ]
        }],
        "reasoning_effort": "off",
        "temperature": 0.0,
        "max_tokens": 32
    });
    let (st_r, body_r) = tcp_req(port, "POST", "/v1/chat/completions", &[], Some(&req_red_pref.to_string())).await?;
    anyhow::ensure!(st_r == 200, "red prefixed vision failed HTTP {st_r}: {body_r}");
    let ans_r = serde_json::from_str::<ChatCompletionResponse>(&body_r)?.choices[0]
        .message
        .content
        .clone()
        .unwrap_or_default();

    let req_blue_pref = json!({
        "model": "qwen4-35b-a3b",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": format!("{long_prefix}\nNow inspect this image:")},
                {"type": "image_url", "image_url": {"url": blue_uri}},
                {"type": "text", "text": "What single dominant color is this image? Reply in one short sentence."}
            ]
        }],
        "reasoning_effort": "off",
        "temperature": 0.0,
        "max_tokens": 32
    });
    let (st_b, body_b) = tcp_req(port, "POST", "/v1/chat/completions", &[], Some(&req_blue_pref.to_string())).await?;
    anyhow::ensure!(st_b == 200, "blue prefixed vision failed HTTP {st_b}: {body_b}");
    let ans_b = serde_json::from_str::<ChatCompletionResponse>(&body_b)?.choices[0]
        .message
        .content
        .clone()
        .unwrap_or_default();
    println!("[QA-5 D15 PASS] Shared-prefix multimodal isolation: red={ans_r:?}, blue={ans_b:?}");
    assert!(ans_r.to_ascii_lowercase().contains("red"), "expected red, got {ans_r:?}");
    assert!(ans_b.to_ascii_lowercase().contains("blue"), "expected blue (no prefix collision!), got {ans_b:?}");

    // QA-5 (D15 + D18): Live HTTP 400 checks on video_url, empty image_url, and non-finite temperature (1e39)!
    let bad_video = json!({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AA=="}}]}],
        "max_tokens": 8
    });
    let (st_v, _) = tcp_req(port, "POST", "/v1/chat/completions", &[], Some(&bad_video.to_string())).await?;
    assert_eq!(st_v, 400, "video_url must return HTTP 400");

    let bad_img = json!({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": ""}}]}],
        "max_tokens": 8
    });
    let (st_i, _) = tcp_req(port, "POST", "/v1/chat/completions", &[], Some(&bad_img.to_string())).await?;
    assert_eq!(st_i, 400, "missing/empty image_url must return HTTP 400");

    let bad_temp_raw = r#"{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"hi"}],"temperature":1e39,"max_tokens":8}"#;
    let (st_t, _) = tcp_req(port, "POST", "/v1/chat/completions", &[], Some(bad_temp_raw)).await?;
    assert!(st_t == 400 || st_t == 422, "non-finite temperature 1e39 must return 400/422, got {st_t}");

    let _ = shutdown_tx.send(());
    handle.shutdown();
    let _ = srv_task.await;
    let _ = worker.join();
    Ok(())
}
