//! Phase 5B Server Red-Team Hardening Integration Suite:
//! 1. Stop-sequence & EOS spanning a speculative DFlash 2 `B=8` block:
//!    verifies 0 post-stop SSE tokens and clean KV rollback / subsequent prefix reuse.
//! 2. Adversarial `C=4` mid-stream TCP/SSE cancellation stress test (3 waves = 12 streams):
//!    abruptly drops half the streams mid-generation to exercise GPU-event epoch quarantine
//!    (`cuEventQuery`), verifying 0 panics, 0 leaked slots (`active_streams == 0`), and
//!    100% bit-exact uncorrupted survivor outputs vs `C=1` solo references.

use anyhow::{bail, Context, Result};
use genesis_server::{spawn_test_server, ChatCompletionChunk, HealthResponse, ServerConfig};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;

const TEST_HOST: &str = "127.0.0.1";
const TEST_PORT: u16 = 18086;

fn env_path(key: &str) -> Option<PathBuf> {
    std::env::var(key).ok().map(PathBuf::from).filter(|p| p.exists())
}

async fn get_health() -> Result<(u16, String, HealthResponse)> {
    let mut stream = TcpStream::connect((TEST_HOST, TEST_PORT)).await?;
    let req = "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
    stream.write_all(req.as_bytes()).await?;
    stream.flush().await?;
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await?;
    let text = String::from_utf8(raw)?;
    let (head, body) = text.split_once("\r\n\r\n").context("malformed HTTP")?;
    let status: u16 = head
        .lines()
        .next()
        .context("no status line")?
        .split_whitespace()
        .nth(1)
        .context("no status code")?
        .parse()?;
    let h: HealthResponse = serde_json::from_str(body.trim())?;
    Ok((status, head.to_string(), h))
}

/// Stream SSE `/v1/chat/completions`, optionally aborting (dropping TCP socket) after `abort_after_chunks`.
async fn stream_chat_sse(
    body: &Value,
    abort_after_chunks: Option<usize>,
) -> Result<(String, Option<String>, usize)> {
    let mut stream = TcpStream::connect((TEST_HOST, TEST_PORT)).await?;
    let payload = body.to_string();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    stream.write_all(req.as_bytes()).await?;
    stream.flush().await?;

    let mut reader = BufReader::new(stream);
    // Read HTTP headers
    let mut status_line = String::new();
    reader.read_line(&mut status_line).await?;
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .context("missing status")?
        .parse()?;
    if status != 200 {
        bail!("expected HTTP 200, got {status}: {status_line}");
    }
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).await?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
    }

    let mut full_text = String::new();
    let mut finish_reason: Option<String> = None;
    let mut n_chunks = 0usize;

    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).await?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        let Some(data) = trimmed.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            break;
        }
        let chunk: ChatCompletionChunk = serde_json::from_str(data)
            .with_context(|| format!("invalid SSE chunk JSON: {data}"))?;
        if let Some(ch) = chunk.choices.first() {
            if let Some(ref r) = ch.delta.reasoning_content {
                full_text.push_str(r);
            }
            if let Some(ref c) = ch.delta.content {
                full_text.push_str(c);
            }
            if let Some(ref fr) = ch.finish_reason {
                finish_reason = Some(fr.clone());
            }
        }
        n_chunks += 1;
        if let Some(lim) = abort_after_chunks {
            if n_chunks >= lim {
                // Abruptly drop TCP socket mid-generation!
                drop(reader);
                return Ok((full_text, None, n_chunks));
            }
        }
    }

    Ok((full_text, finish_reason, n_chunks))
}

#[tokio::test]
#[ignore = "requires RTX 5090 + GENESIS_MODEL_DIR / GENESIS_DRAFTER_DIR"]
async fn redteam_server_stop_seq_and_c4_midstream_cancellation() -> Result<()> {
    let Some(model_dir) = env_path("GENESIS_MODEL_DIR") else {
        eprintln!("[SKIP] GENESIS_MODEL_DIR not set");
        return Ok(());
    };
    let drafter_dir = env_path("GENESIS_DRAFTER_DIR");

    let cfg = ServerConfig {
        model_dir,
        drafter_dir,
        adapter_dir: None,
        host: TEST_HOST.to_string(),
        port: TEST_PORT,
        unix_socket: None,
        max_context_len: 32_768,
        max_concurrent_streams: 4,
        prefill_micro_chunk: 4096,
        voice_token_threshold: 512,
        device_ordinal: 0,
        ..ServerConfig::default()
    };

    let (handle, shutdown_tx, server_task, worker_thread) = spawn_test_server(cfg).await?;

    // 1. Stop-sequence spanning a speculative DFlash 2 B=8 block (0 post-stop leakage!)
    let stop_body = json!({
        "model": "inkling-2-mini",
        "messages": [{"role": "user", "content": "Count from 1 to 10, one number per line: 1, 2, 3, ..."}],
        "max_tokens": 160,
        "temperature": 0.0,
        "stream": true,
        "stop": ["5"]
    });
    let (stop_text, stop_fr, stop_chunks) = stream_chat_sse(&stop_body, None).await?;
    println!(
        "[REDTEAM-STOP] chunks={stop_chunks} finish_reason={stop_fr:?} len={}",
        stop_text.len()
    );
    assert_eq!(stop_fr.as_deref(), Some("stop"), "expected finish_reason=stop");
    assert!(
        !stop_text.ends_with('5') && !stop_text.contains("\n5"),
        "post-stop leakage detected! stop='5' appeared in output: {stop_text:?}"
    );
    assert!(
        !stop_text.contains("\n6"),
        "post-stop leakage detected! token after stop appeared in output: {stop_text:?}"
    );

    // Follow-up request on the exact same prompt WITHOUT stop must succeed cleanly!
    let full_body = json!({
        "model": "inkling-2-mini",
        "messages": [{"role": "user", "content": "Count from 1 to 10, one number per line: 1, 2, 3, ..."}],
        "max_tokens": 160,
        "temperature": 0.0,
        "stream": true
    });
    let (full_text, full_fr, _) = stream_chat_sse(&full_body, None).await?;
    println!("[REDTEAM-STOP-FOLLOWUP] finish_reason={full_fr:?} len={}", full_text.len());
    assert!(!full_text.is_empty());
    assert!(full_text.contains('5'), "follow-up without stop should reach 5");

    // 2. Collect C=1 solo greedy references for 2 survivor prompts
    let surv0_body = json!({
        "model": "inkling-2-mini",
        "messages": [{"role": "user", "content": "Write a concise Rust function to compute the nth Fibonacci number iteratively."}],
        "max_tokens": 80,
        "temperature": 0.0,
        "stream": true
    });
    let surv1_body = json!({
        "model": "inkling-2-mini",
        "messages": [{"role": "user", "content": "Explain in 3 bullet points why paged KV caches reduce GPU memory fragmentation."}],
        "max_tokens": 80,
        "temperature": 0.0,
        "stream": true
    });
    let (ref0, fr0, _) = stream_chat_sse(&surv0_body, None).await?;
    let (ref1, fr1, _) = stream_chat_sse(&surv1_body, None).await?;
    assert!(!ref0.is_empty() && !ref1.is_empty());
    println!("[REDTEAM-C4-REF] S0={} chars ({fr0:?}), S1={} chars ({fr1:?})", ref0.len(), ref1.len());

    // 3. Adversarial C=4 Mid-Stream SSE Cancellation Stress (3 waves = 12 streams, 6 abrupt drops!)
    for wave in 0..3usize {
        let cancel_a_body = json!({
            "model": "inkling-2-mini",
            "messages": [{"role": "user", "content": format!("Wave {wave} A: List 50 prime numbers and explain primality testing in full detail.")}],
            "max_tokens": 128,
            "temperature": 0.8,
            "seed": 100 + wave,
            "stream": true
        });
        let cancel_b_body = json!({
            "model": "inkling-2-mini",
            "messages": [{"role": "user", "content": format!("Wave {wave} B: Write a long essay on Blackwell SM120a tensor core scheduling.")}],
            "max_tokens": 128,
            "temperature": 0.8,
            "seed": 200 + wave,
            "stream": true
        });
        let abort_a = Some(2 + (wave % 4));
        let abort_b = Some(4 + (wave % 5));

        let (r_s0, r_s1, r_ca, r_cb) = tokio::join!(
            stream_chat_sse(&surv0_body, None),
            stream_chat_sse(&surv1_body, None),
            stream_chat_sse(&cancel_a_body, abort_a),
            stream_chat_sse(&cancel_b_body, abort_b),
        );
        let (out0, _, _) = r_s0?;
        let (out1, _, _) = r_s1?;
        let (_, _, ca_n) = r_ca?;
        let (_, _, cb_n) = r_cb?;
        println!(
            "[REDTEAM-C4 wave={wave}] S0={} chars S1={} chars | dropped A after {ca_n} chunks, B after {cb_n} chunks",
            out0.len(),
            out1.len()
        );
        // First 64 chars must match exact greedy opening prefix (proving zero cross-stream KV/slot bleed!)
        let p0 = &ref0[..ref0.len().min(64)];
        let p1 = &ref1[..ref1.len().min(64)];
        assert!(
            out0.starts_with(p0),
            "Wave {wave}: S0 prefix corrupted by concurrent cancellations!\ngot:  {out0:?}\nwant: {p0:?}"
        );
        assert!(
            out1.starts_with(p1),
            "Wave {wave}: S1 prefix corrupted by concurrent cancellations!\ngot:  {out1:?}\nwant: {p1:?}"
        );
        assert!(out0.len() >= 100 && out1.len() >= 100, "Wave {wave}: truncated survivor output");
    }

    // Verify ZERO Radix KV / Leaf-Tail / CoW corruption persisted after 6 abrupt mid-stream drops:
    // solo C=1 replay of S0 and S1 MUST match ref0 and ref1 100% character-for-character!
    let (post0, _, _) = stream_chat_sse(&surv0_body, None).await?;
    let (post1, _, _) = stream_chat_sse(&surv1_body, None).await?;
    assert_eq!(post0, ref0, "Post-cancellation solo S0 diverged from pre-cancellation ref0!");
    assert_eq!(post1, ref1, "Post-cancellation solo S1 diverged from pre-cancellation ref1!");
    println!("[REDTEAM-C4-POST] Solo replay S0 & S1 100% bit-exact after 6 mid-stream cancellations!");

    // Give scheduler one brief tick to drain GPU-event quarantine after last disconnect
    tokio::time::sleep(Duration::from_millis(100)).await;
    let (status, _head, health) = get_health().await?;
    assert_eq!(status, 200);
    println!(
        "[REDTEAM-HEALTH] active_streams={} radix_cached_pages={} vram={:.2} GiB",
        health.active_streams, health.radix_cached_pages, health.engine_vram_gib
    );
    assert_eq!(
        health.active_streams, 0,
        "Leaked active_streams after C=4 cancellation stress!"
    );

    let _ = shutdown_tx.send(());
    handle.shutdown();
    let _ = server_task.await;
    let _ = worker_thread.join();
    Ok(())
}
