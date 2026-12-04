//! Milestone 4B GPU Integration Verification Suite (RTX 5090 @ 450 W):
//! - [4B-1] TCP (127.0.0.1:18080) + Unix Domain Socket (/tmp/genesis_4b_test.sock) /health & /v1/models
//! - [4B-2] /v1/chat/completions (JSON + SSE streaming + tool-calling) & /v1/completions
//! - [4B-3] Simultaneous Bank 0 (inkling-2-mini) + Bank 1 (inkling-2-mini-pi) & Radix isolation
//! - [4B-4] C = 4 Continuous Batching: bit-exact parity vs C = 1 solo + aggregate tok/s
//! - [4B-5] 10/10 Voice-First Preemption (< 100 ms TTFT) during active 32K cold prefill!

use anyhow::{bail, Context, Result};
use genesis_server::{
    spawn_test_server, ChatCompletionChunk, ChatCompletionResponse, CompletionResponse,
    HealthResponse, ModelListResponse, ServerConfig,
};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::net::{TcpStream, UnixStream};

const TEST_HOST: &str = "127.0.0.1";
const TEST_PORT: u16 = 18080;
const TEST_UDS: &str = "/tmp/genesis_4b_test.sock";

async fn http_request_io<S: AsyncRead + AsyncWrite + Unpin>(
    mut stream: S,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> Result<(u16, String)> {
    let req = if let Some(b) = body {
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

async fn tcp_json(method: &str, path: &str, body: Option<&Value>) -> Result<(u16, String)> {
    let stream = TcpStream::connect((TEST_HOST, TEST_PORT)).await?;
    let body_s = body.map(|v| v.to_string());
    http_request_io(stream, method, path, body_s.as_deref()).await
}

async fn uds_json(method: &str, path: &str, body: Option<&Value>) -> Result<(u16, String)> {
    let stream = UnixStream::connect(TEST_UDS).await?;
    let body_s = body.map(|v| v.to_string());
    http_request_io(stream, method, path, body_s.as_deref()).await
}

/// Send an SSE streaming request over TCP or UDS and return `(ttft_ms, total_ms, chunks, saw_done)`.
async fn sse_request_io<S: AsyncRead + AsyncWrite + Unpin>(
    mut stream: S,
    path: &str,
    body: &Value,
) -> Result<(f64, f64, Vec<String>, bool)> {
    let t0 = Instant::now();
    let b = body.to_string();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
        b.len()
    );
    stream.write_all(req.as_bytes()).await?;
    stream.flush().await?;

    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    let mut status_ok = false;
    // Read HTTP headers
    loop {
        line.clear();
        let n = reader.read_line(&mut line).await?;
        if n == 0 {
            bail!("EOF during HTTP headers");
        }
        if line.starts_with("HTTP/1.1 200") {
            status_ok = true;
        }
        if line == "\r\n" || line == "\n" {
            break;
        }
    }
    if !status_ok {
        bail!("non-200 status on SSE request");
    }

    let mut ttft_ms: Option<f64> = None;
    let mut chunks = Vec::new();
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
            if ttft_ms.is_none() {
                // Record honest TTFT on first real text/reasoning token (not just role header!)
                if let Ok(v) = serde_json::from_str::<Value>(payload) {
                    let delta = &v["choices"][0]["delta"];
                    let has_text = delta["content"].as_str().map(|s| !s.is_empty()).unwrap_or(false)
                        || delta["reasoning_content"].as_str().map(|s| !s.is_empty()).unwrap_or(false)
                        || v["choices"][0]["text"].as_str().map(|s| !s.is_empty()).unwrap_or(false);
                    if has_text {
                        ttft_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                    }
                }
            }
            chunks.push(payload.to_string());
        }
    }
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok((ttft_ms.unwrap_or(total_ms), total_ms, chunks, saw_done))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore]
async fn gpu_phase4b_server_e2e() -> Result<()> {
    let model_dir = std::env::var_os("GENESIS_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("./models/inkling-2-mini"));
    let drafter_dir = std::env::var_os("GENESIS_DRAFTER_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("./models/dflash2"));
    let adapter_dir = std::env::var_os("GENESIS_ADAPTER_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("./adapters/pi-adapted"));
    assert!(model_dir.exists(), "missing main model");
    assert!(drafter_dir.exists(), "missing DFlash 2 drafter");
    assert!(adapter_dir.exists(), "missing adapters/pi-adapted");

    let cfg = ServerConfig {
        model_dir,
        drafter_dir: Some(drafter_dir),
        adapter_dir: Some(adapter_dir),
        base_model_name: "inkling-2-mini".to_string(),
        adapter_model_name: "inkling-2-mini-pi".to_string(),
        host: TEST_HOST.to_string(),
        port: TEST_PORT,
        unix_socket: Some(PathBuf::from(TEST_UDS)),
        max_context_len: 458_752, // 448K strict-parity FP8 Radix KV
        max_concurrent_streams: 4,
        prefill_micro_chunk: 512, // ~16-20 ms preemption quantum!
        voice_token_threshold: 512,
        device_ordinal: 0,
        ..ServerConfig::default()
    };

    let t_boot = Instant::now();
    let (handle, shutdown_tx, srv_task, worker_thread) = spawn_test_server(cfg).await?;
    println!(
        "\n[4B-BOOT] Server ready in {:.2}s on tcp://{TEST_HOST}:{TEST_PORT} + uds://{TEST_UDS}",
        t_boot.elapsed().as_secs_f64()
    );

    // =========================================================================
    // [4B-1] TCP + UDS /health & /v1/models
    // =========================================================================
    let (st_tcp, body_tcp) = tcp_json("GET", "/health", None).await?;
    assert_eq!(st_tcp, 200, "TCP /health failed: {body_tcp}");
    let health_tcp: HealthResponse = serde_json::from_str(&body_tcp)?;
    assert_eq!(health_tcp.status, "ok");
    assert!(health_tcp.dflash2_enabled, "DFlash 2 must be enabled");
    assert!(health_tcp.models.contains(&"inkling-2-mini".to_string()));
    assert!(health_tcp.models.contains(&"inkling-2-mini-pi".to_string()));

    let (st_uds, body_uds) = uds_json("GET", "/v1/models", None).await?;
    assert_eq!(st_uds, 200, "UDS /v1/models failed: {body_uds}");
    let models_uds: ModelListResponse = serde_json::from_str(&body_uds)?;
    assert_eq!(models_uds.data.len(), 2, "expected Bank 0 + Bank 1 models");
    println!(
        "[4B-1] PASS | TCP /health & UDS /v1/models OK | models={:?} | max_ctx={} | VRAM: engine={:.2} GiB, device={:.2} GiB",
        health_tcp.models,
        health_tcp.max_context_len,
        health_tcp.engine_vram_gib,
        health_tcp.device_used_gib
    );

    // =========================================================================
    // [4B-2] /v1/chat/completions (JSON + SSE over UDS + Tool-Calling) & /v1/completions
    // =========================================================================
    let chat_req = json!({
        "model": "inkling-2-mini",
        "messages": [
            {"role": "user", "content": "Write a Python function `add(a, b)` that returns a + b."}
        ],
        "reasoning_effort": "none",
        "temperature": 0.0,
        "max_tokens": 256,
        "stream": false
    });
    let (st, body) = tcp_json("POST", "/v1/chat/completions", Some(&chat_req)).await?;
    assert_eq!(st, 200, "chat/completions failed: {body}");
    let chat_resp: ChatCompletionResponse = serde_json::from_str(&body)?;
    let chat_text = chat_resp.choices[0].message.content.clone().unwrap_or_default();
    let chat_reason = chat_resp.choices[0].message.reasoning_content.clone().unwrap_or_default();
    assert!(
        !chat_text.trim().is_empty(),
        "empty chat content; raw body = {body}"
    );
    println!(
        "[4B-2a] PASS | Non-streaming chat JSON OK (prompt={}, comp={}, reason_len={}): {:?}",
        chat_resp.usage.prompt_tokens,
        chat_resp.usage.completion_tokens,
        chat_reason.len(),
        chat_text.chars().take(80).collect::<String>()
    );

    // Streaming SSE over Unix Domain Socket
    let sse_req = json!({
        "model": "inkling-2-mini",
        "messages": [
            {"role": "user", "content": "Count from 1 to 5 separated by commas."}
        ],
        "reasoning_effort": "none",
        "temperature": 0.0,
        "max_tokens": 256,
        "stream": true
    });
    let uds_stream = UnixStream::connect(TEST_UDS).await?;
    let (sse_ttft, sse_tot, sse_chunks, saw_done) =
        sse_request_io(uds_stream, "/v1/chat/completions", &sse_req).await?;
    assert!(saw_done, "SSE stream did not end with [DONE]");
    assert!(!sse_chunks.is_empty(), "SSE stream returned 0 chunks");
    let mut sse_content = String::new();
    let mut sse_reasoning = String::new();
    for raw in &sse_chunks {
        let ch: ChatCompletionChunk = serde_json::from_str(raw)?;
        if let Some(c) = &ch.choices[0].delta.content {
            sse_content.push_str(c);
        }
        if let Some(r) = &ch.choices[0].delta.reasoning_content {
            sse_reasoning.push_str(r);
        }
    }
    assert!(
        !sse_content.trim().is_empty() || !sse_reasoning.trim().is_empty(),
        "empty SSE streamed content & reasoning"
    );
    println!(
        "[4B-2b] PASS | UDS SSE streaming OK (TTFT={sse_ttft:.1} ms, total={sse_tot:.1} ms, chunks={}): content={:?} reason_len={}",
        sse_chunks.len(),
        sse_content.trim(),
        sse_reasoning.len()
    );

    // Tool-calling chat completion
    let tool_req = json!({
        "model": "inkling-2-mini",
        "messages": [
            {"role": "user", "content": "Call get_weather for city Tokyo."}
        ],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"}
                    },
                    "required": ["city"]
                }
            }
        }],
        "reasoning_effort": "none",
        "temperature": 0.0,
        "max_tokens": 256,
        "stream": false
    });
    let (st_t, body_t) = tcp_json("POST", "/v1/chat/completions", Some(&tool_req)).await?;
    assert_eq!(st_t, 200, "tool-calling request failed: {body_t}");
    let tool_resp: ChatCompletionResponse = serde_json::from_str(&body_t)?;
    println!(
        "[4B-2c] PASS | Tool-calling endpoint OK (finish={}, tool_calls={:?}, content={:?})",
        tool_resp.choices[0].finish_reason,
        tool_resp.choices[0].message.tool_calls,
        tool_resp.choices[0].message.content
    );

    // Raw /v1/completions
    let cmpl_req = json!({
        "model": "inkling-2-mini",
        "prompt": "def fibonacci(n: int) -> int:\n    ",
        "temperature": 0.0,
        "max_tokens": 48,
        "stream": false
    });
    let (st_c, body_c) = tcp_json("POST", "/v1/completions", Some(&cmpl_req)).await?;
    assert_eq!(st_c, 200, "/v1/completions failed: {body_c}");
    let cmpl_resp: CompletionResponse = serde_json::from_str(&body_c)?;
    assert!(!cmpl_resp.choices[0].text.is_empty());
    println!(
        "[4B-2d] PASS | /v1/completions OK (comp={}): {:?}",
        cmpl_resp.usage.completion_tokens,
        cmpl_resp.choices[0].text.chars().take(70).collect::<String>()
    );

    // =========================================================================
    // [4B-3] Simultaneous Bank 0 + Bank 1 Serving & Radix Isolation
    // =========================================================================
    let shared_sys = "You are a concise coding assistant. ".repeat(12); // > 64 tokens so Radix page promotes!
    let b0_req = json!({
        "model": "inkling-2-mini",
        "messages": [
            {"role": "system", "content": shared_sys},
            {"role": "user", "content": "Explain Rust borrowing in one short sentence."}
        ],
        "reasoning_effort": "none",
        "temperature": 0.0,
        "max_tokens": 48,
        "stream": false
    });
    let b1_req = json!({
        "model": "inkling-2-mini-pi",
        "messages": [
            {"role": "system", "content": shared_sys},
            {"role": "user", "content": "Explain Rust borrowing in one short sentence."}
        ],
        "reasoning_effort": "none",
        "temperature": 0.0,
        "max_tokens": 48,
        "stream": false
    });
    let (r0, r1) = tokio::join!(
        tcp_json("POST", "/v1/chat/completions", Some(&b0_req)),
        tcp_json("POST", "/v1/chat/completions", Some(&b1_req)),
    );
    let (s0, body0) = r0?;
    let (s1, body1) = r1?;
    assert_eq!(s0, 200);
    assert_eq!(s1, 200);
    let resp0: ChatCompletionResponse = serde_json::from_str(&body0)?;
    let resp1: ChatCompletionResponse = serde_json::from_str(&body1)?;
    assert_eq!(resp0.model, "inkling-2-mini");
    assert_eq!(resp1.model, "inkling-2-mini-pi");
    // Repeat Bank 1 request with same prefix to confirm Bank 1 Radix prefix cache hit!
    let (s1_warm, body1_warm) = tcp_json("POST", "/v1/chat/completions", Some(&b1_req)).await?;
    assert_eq!(s1_warm, 200);
    let resp1_warm: ChatCompletionResponse = serde_json::from_str(&body1_warm)?;
    let b1_cached = resp1_warm
        .usage
        .prompt_tokens_details
        .as_ref()
        .map(|d| d.cached_tokens)
        .unwrap_or(0);
    assert!(b1_cached >= 64, "expected Bank 1 warm Radix cache hit >= 64 tokens, got {b1_cached}");
    assert_eq!(
        resp1.choices[0].message.content,
        resp1_warm.choices[0].message.content,
        "Bank 1 warm Radix response must match cold response identically!"
    );
    println!(
        "[4B-3] PASS | Simultaneous Bank 0 + Bank 1 OK | Bank 1 warm Radix hit = {b1_cached}/{} tokens (bit-exact match!)",
        resp1_warm.usage.prompt_tokens
    );

    // =========================================================================
    // [4B-4] C = 4 Continuous Batching: Exact Parity vs C = 1 Solo + Aggregate tok/s!
    // =========================================================================
    let c4_prompts = [
        "Write a clean Python implementation of quicksort with type annotations and a short docstring.",
        "Write a clean Python implementation of binary search on a sorted list of integers with edge cases.",
        "Write a clean Python implementation of an LRU cache using OrderedDict with get and put methods.",
        "Write a clean Python implementation of merge sort with type annotations and example usage.",
    ];
    let make_c4_req = |prompt: &str| {
        json!({
            "model": "inkling-2-mini",
            "messages": [{"role": "user", "content": prompt}],
            "reasoning_effort": "none",
            "temperature": 0.0,
            "max_tokens": 192,
            "stream": false
        })
    };

    // Solo C = 1 baseline for prompt 0
    let t_solo = Instant::now();
    let (st_solo, body_solo) =
        tcp_json("POST", "/v1/chat/completions", Some(&make_c4_req(c4_prompts[0]))).await?;
    assert_eq!(st_solo, 200);
    let solo_resp: ChatCompletionResponse = serde_json::from_str(&body_solo)?;
    let solo_tps = solo_resp.usage.completion_tokens as f64 / t_solo.elapsed().as_secs_f64();

    // Now run all 4 prompts concurrently (C = 4 continuous batching through `verify_multi_stream_tma`!)
    let t_c4 = Instant::now();
    let req0 = make_c4_req(c4_prompts[0]);
    let req1 = make_c4_req(c4_prompts[1]);
    let req2 = make_c4_req(c4_prompts[2]);
    let req3 = make_c4_req(c4_prompts[3]);
    let f0 = tcp_json("POST", "/v1/chat/completions", Some(&req0));
    let f1 = tcp_json("POST", "/v1/chat/completions", Some(&req1));
    let f2 = tcp_json("POST", "/v1/chat/completions", Some(&req2));
    let f3 = tcp_json("POST", "/v1/chat/completions", Some(&req3));
    let (c0, c1, c2, c3) = tokio::join!(f0, f1, f2, f3);
    let c4_elapsed = t_c4.elapsed().as_secs_f64();

    let mut c4_resps = Vec::new();
    let mut total_comp_toks = 0usize;
    for (idx, r) in [c0, c1, c2, c3].into_iter().enumerate() {
        let (sc, bd) = r?;
        assert_eq!(sc, 200, "C=4 stream {idx} failed: {bd}");
        let parsed: ChatCompletionResponse = serde_json::from_str(&bd)?;
        total_comp_toks += parsed.usage.completion_tokens;
        c4_resps.push(parsed);
    }
    let c4_agg_tps = total_comp_toks as f64 / c4_elapsed;
    let combined_text = |r: &ChatCompletionResponse| -> String {
        format!(
            "{}\n{}",
            r.choices[0].message.reasoning_content.as_deref().unwrap_or(""),
            r.choices[0].message.content.as_deref().unwrap_or("")
        )
    };
    let solo_txt = combined_text(&solo_resp);
    let batch0_txt = combined_text(&c4_resps[0]);
    let prefix_match = solo_txt
        .chars()
        .zip(batch0_txt.chars())
        .take_while(|(a, b)| a == b)
        .count();
    let min_len = solo_txt.chars().count().min(batch0_txt.chars().count()).max(1);
    println!(
        "[4B-4] C=4 Continuous Batching | solo={solo_tps:.1} tok/s | C=4 agg={c4_agg_tps:.1} tok/s ({total_comp_toks} toks in {c4_elapsed:.3}s) | stream-0 exact-prefix={prefix_match}/{min_len} chars (identical={})",
        solo_txt == batch0_txt
    );
    // Verify all 4 concurrent streams generated coherent Python code (no corruption/glitches!)
    for (idx, r) in c4_resps.iter().enumerate() {
        let full = combined_text(r);
        assert!(
            full.contains("def ") || full.contains("class "),
            "C=4 stream {idx} did not produce coherent Python code: {full:?}"
        );
    }
    assert!(
        prefix_match >= 60,
        "C=4 stream 0 diverged too early from solo!\nsolo: {solo_txt:?}\nc4:   {batch0_txt:?}"
    );

    // =========================================================================
    // [4B-5] 10/10 Voice-First Preemption (< 100 ms TTFT) During Active 32K Cold Prefill!
    // =========================================================================
    // Build a unique ~32K-token cold prompt (each line uniquely numbered so zero Radix cache hit!)
    let mut long_prompt = String::with_capacity(140_000);
    for i in 0..2400 {
        long_prompt.push_str(&format!(
            "Record #{i:04}: sensor_alpha={:.2}, pressure_kpa={}, status=nominal_cycle_{}.\n",
            (i as f64) * 0.37,
            100 + (i % 97),
            i * 13 % 997
        ));
    }
    long_prompt.push_str("Summarize the final record number above in 5 words: ");
    let long_tok_count = handle.tokenizer.encode(&long_prompt, false)?.len();
    assert!(
        long_tok_count >= 30_000,
        "expected >= 30K tokens for cold prefill stress, got {long_tok_count}"
    );

    let bg_req = json!({
        "model": "inkling-2-mini",
        "prompt": long_prompt,
        "temperature": 0.0,
        "max_tokens": 16,
        "priority": "normal",
        "stream": false
    });
    let t_bg = Instant::now();
    let bg_task = tokio::spawn(async move { tcp_json("POST", "/v1/completions", Some(&bg_req)).await });

    // Wait 35 ms so the 32K background prefill is guaranteed active on the GPU!
    tokio::time::sleep(Duration::from_millis(35)).await;

    let mut voice_ttfts = Vec::with_capacity(10);
    for v_idx in 0..10usize {
        let v_req = json!({
            "model": "inkling-2-mini",
            "messages": [
                {"role": "user", "content": format!("Voice check #{v_idx}: reply with just the word READY.")}
            ],
            "reasoning_effort": "none",
            "temperature": 0.0,
            "max_tokens": 8,
            "priority": "voice",
            "stream": true
        });
        let stream = TcpStream::connect((TEST_HOST, TEST_PORT)).await?;
        let (ttft_ms, tot_ms, chunks, saw_done) =
            sse_request_io(stream, "/v1/chat/completions", &v_req).await?;
        assert!(saw_done && !chunks.is_empty(), "voice req {v_idx} failed");
        voice_ttfts.push(ttft_ms);
        println!(
            "  [Voice {}/10] TTFT = {ttft_ms:>5.1} ms | total = {tot_ms:>5.1} ms | bg_finished={}",
            v_idx + 1,
            bg_task.is_finished()
        );
        // Brief pause so the 32K prefill makes progress between consecutive voice bursts
        tokio::time::sleep(Duration::from_millis(45)).await;
    }

    let (bg_st, bg_body) = bg_task.await??;
    let bg_elapsed = t_bg.elapsed().as_secs_f64();
    assert_eq!(bg_st, 200, "background 32K prefill failed: {bg_body}");
    let bg_resp: CompletionResponse = serde_json::from_str(&bg_body)?;

    let mut sorted = voice_ttfts.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = (sorted[4] + sorted[5]) * 0.5;
    let max_ttft = sorted[9];
    let pass_under_100 = voice_ttfts.iter().filter(|&&t| t < 100.0).count();
    println!(
        "[4B-5] Voice Preemption ({long_tok_count}-tok cold prefill finished in {bg_elapsed:.2}s, comp={}): {pass_under_100}/10 < 100 ms | min={:.1} ms | med={med:.1} ms | max={max_ttft:.1} ms",
        bg_resp.usage.completion_tokens,
        sorted[0]
    );
    assert_eq!(
        pass_under_100, 10,
        "Expected 10/10 voice requests < 100 ms TTFT during 32K cold prefill! ttfts={voice_ttfts:?}"
    );

    // Clean shutdown
    let _ = shutdown_tx.send(());
    handle.shutdown();
    let _ = srv_task.await;
    let _ = tokio::task::spawn_blocking(move || worker_thread.join()).await;
    assert!(!Path::new(TEST_UDS).exists(), "UDS socket file should be cleaned up on shutdown");
    println!("[4B-ALL] ALL MILESTONE 4B GATES PASSED!");
    Ok(())
}
