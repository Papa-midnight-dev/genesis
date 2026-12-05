# Phase 5B — Production `genesis-server` (`Qwen 4` OpenAI SSE + UDS/TCP + Radix Prefix Cache + Voice Preemption + Lazy 27L Qwen 4 Vision + `Qwen4-27B` Ready + 90 s Soak Gauntlet)

**Owner**: Creative Director -> `qwen4-builder` (`Gemini 4 Neon High`)
**Base Commit**: `2fc67c8` (Phase 5A complete: `436/436` zero-spill kernels, `12/12` `compute-sanitizer` clean, `C=32 = 3,629 / 3,166 tok/s`, `C=64 = 4,912 / 4,456 tok/s` `64/64` bit-exact in `26.31 GiB`, `4K-1M` cold prefill `30.9K / 28.5K / 27.1K / 21.8K tok/s`, `1M DFlash2 = 442.9 tok/s`, `Thinking 5-domain = 606.1 / 602.4 tok/s`, `Struct = 825.3 tok/s`, `R8 = 1,406.9 tok/s`)
**Hardware**: Single consumer RTX 5090 (32 GiB GDDR7, `sm_120a`, 170 SMs, `1,792 GB/s`).
**Quality & Safety Invariant**: Zero spills across 100% of `.cu`, `0` Rust warnings (`RUSTFLAGS="-D warnings"`), `4x compute-sanitizer` clean on all new Vision/Server GPU kernels, `0.000 GiB` soak VRAM drift, `0` panics/5xx, `0` stray GPU processes, `0` PII!

---

## 1. Four Surgical Engineering Bundles

### Bundle 5B-1 — `Qwen4` Production Serving Engine & OpenAI HTTP/SSE/UDS `genesis-server`
- Inspect existing `crates/genesis-server/` (Axum HTTP/SSE, TCP + UDS listener, admission semaphore, metrics, `/health`, `/v1/models`, `/v1/completions`, `/v1/chat/completions`) and add a clean, first-class **`--qwen4`** (auto-detected from checkpoint `config.json` `model_type == "qwen4_moe"` or `"qwen4"`!) serving backend (`qwen4_scheduler.rs` / `qwen4_server.rs`)!
- **Dual-Speed Unified Scheduler (Zero Latency Penalty at `C=1`, Nuclear Throughput at `C=2..64`)**:
  - Maintain BOTH the low-latency graphed PDL `C=1` path (`Qwen4Engine` + `Qwen4DFlash2Drafter` + `R8` Copy-Spec — `5.70 ms` `W=8`, `606-825 tok/s`, `443 tok/s` @ `1M`) AND our saturated-union `Qwen4BatchEngine` (`C=2..64`, `3,629` @ `C=32`, `4,912 tok/s` @ `C=64`, `0.0000` TVD) sharing **100% of the same GPU weights** (`0 B` duplicate weight VRAM!).
  - When `active_streams == 1`, execute on the ultra-fast `C=1` graphed path; when `active_streams >= 2` (up to `--max-concurrent 64`), seamlessly dispatch through `Qwen4BatchEngine`!
  - Support CLI flags cleanly on `genesis-server` / `genesis serve`:
    - `--model`, `--dflash2`, `--drafter {dflash2,copy-spec,mtp,none}`, `--hot-vocab 98304`, `--layout {b,b-strict,a}`, `--kv-dtype {fp4,fp8,bf16}`, `--max-seq-len`, `--max-concurrent` (default `64` at `ctx<=4K`, auto-bounded to fit `<= 30.0 GiB` VRAM!), `--host`, `--port`, `--uds <path>`, `--vision` (lazy opt-in, `0 B` VRAM when omitted!).
- **Exact `Qwen4Tokenizer` + Reasoning/Tool Wire Protocol**:
  - Wire `Qwen4Tokenizer` + `Qwen4ChatEncoder` (`reasoning_effort` in `{"xhigh","high","low","off"}`, `preserve_thinking`, `developer` role, tool-call formatting) and `parse_qwen4_assistant_response_ids` cleanly into `/v1/chat/completions` (`reasoning_content` + `content` + `tool_calls` in BOTH non-streaming JSON and streaming SSE delta chunks!).
  - **Strict Production Hardening (Phase 8E + Intel Sweep Safety Checklist)**:
    - Bounded `admission_sem` returning `HTTP 429 Overloaded` cleanly under overload.
    - Strict input validation (`temperature >= 0.0`, `0.0 < top_p <= 1.0`, reject empty stop strings, clamp `max_tokens` against `max_seq_len`, reject malformed JSON with `HTTP 400`).
    - Clamp `DFlash 2` query positions strictly `< max_seq_len` (immune to `vllm#71874` KV slot corruption near `max_seq_len`!).
    - Cleanly drop/reset any pending host PLE prefetch buffer on forward abort or abrupt client socket RST (immune to `sglang#54948` stale PLE prefetch crash!).
    - Guaranteed SSE error frame + `data: [DONE]\n\n` on unexpected cancellation/EOF; UTF-8 `U+FFFD` flush on stream end; zero hot-path blocking syncs across unrelated requests.

### Bundle 5B-2 — Radix Prefix Caching (`pos % 64`-Aligned Host-DDR5 GDN/PLE/DFlash2 Snapshots) & Voice Preemption
- **Radix Prefix Cache (`qwen4_radix_cache.rs`)**:
  - Bounded LRU Radix prefix tree aligned to `64`-token chunks (`pos % 64 == 0`, matching both `QSA` `4`-token compression blocks AND `GDN` `chunk=64` WY boundaries!).
  - Each cached prefix checkpoint holds:
    - GPU QSA `fp4_e4m3_block16` KV + `k_bar` block range (zero-copy slot reuse / DtoD copy into active stream slot), PLUS
    - Host-DDR5 pinned snapshot of `30L` FP32 GDN `S` (`60 MiB`) + GDN `conv_ring` + `QSA` `tail_raw_k` + `PLE` 9-frame `conv_ring` + `PleSequenceState` + **`DFlash 2` SWA-2048 KV ring** (`10 MiB` — preventing `lxe/q4x`'s prefix-cache DFlash2 ring desync bug!).
  - Bounded host cache budget (default e.g. `2 GiB` / up to `~25` full checkpoints, LRU eviction, zero leaks!).
  - **Verification Gate**:
    - Exact bit-identical greedy output on prefix-cache HIT vs cold MISS (`100%` match!).
    - **Warm TTFT `<= 15 ms`** on a `4K` shared system prompt hit!
- **Voice Preemption Priority Lane**:
  - Support priority tagging via HTTP header `X-Genesis-Priority: voice` (or JSON `"priority": "voice"`).
  - Preempt long chunked prefills cleanly at every `2048`-token chunk boundary to service high-priority short voice requests immediately (saving the preempted prefill's chunk cursor and resuming cleanly after the voice turn completes — zero dropped requests, zero corrupted GDN/QSA/PLE state!).
  - **Verification Gate**: **`15/15` voice preemption requests `< 1.0 s`** (target median `< 350 ms`) under active background long-prefill / `C=8..16` load!

### Bundle 5B-3 — Lazy 27-Layer Qwen 4 Vision Encoder (`--vision`, `0 B` Default VRAM) & `Qwen4-27B` Dense Readiness
- **27-Layer Qwen 4 Vision Encoder (`qwen4_vision.cu` + `qwen4_vision.rs`)**:
  - Inspect exact `model.visual.*` tensors in `RadixArk/Qwen4-35B-A3B-NVFP4` (`851.77 MiB`, 27-layer ViT + patch embed + 2D RoPE + spatial merger -> `2048`-dim embeddings).
  - Implement clean zero-spill `sm_120a` vision forward pass (reusing existing `vision.cu` building blocks where exact, adding clean Qwen4-specific 2D RoPE / patch-conv / spatial-merger kernels with `0` spills and `4x compute-sanitizer` clean).
  - Wire OpenAI multimodal `content: [{"type":"image_url", ...}, {"type":"text", ...}]` (`data:image/...;base64,...` PNG/JPEG decode in Rust `image` crate) into `/v1/chat/completions` when `--vision` is enabled, replacing vision placeholder token embeddings with merged visual embeddings (`num_merged_tokens` exact accounting!).
  - **Lazy Guarantee**: When `--vision` is NOT passed, `0 B` of vision weights are loaded into VRAM!
  - **Verification Gate**: PyTorch BF16 golden parity on a real synthetic test image (`cos >= 0.995` on merged visual embeddings) + live multimodal `/v1/chat/completions` smoke test returning coherent image description + `0` spills + `4x compute-sanitizer` clean!
- **`Qwen4-27B` Dense Readiness Check**:
  - Verify `Qwen4Config::qwen4_27b_dense()` (`40L` 3:1 GDN/QSA, no PLE, dense SwiGLU `12288`, `805` tensors) integrates cleanly with `genesis inspect` and `genesis-server` config dispatch (pure-CPU unit test).

### Bundle 5B-4 — Live 90-Second Mixed Concurrency Stress-Soak Gauntlet (`gpu_qwen4_phase5b_server`)
- Run a comprehensive live end-to-end HTTP + UDS server soak & torture gauntlet (written cleanly as a Rust integration test / CLI subcommand `genesis bench --qwen4 --server-soak` so there are zero unlogged Python HTTP scripts, OR if any Python client script is used it MUST call `scripts/llm_usage_log.py`!):
  1. **`health_and_headers`**: `/health` + `/v1/models` returns `200`, `max_ctx`, `max_streams`, `model`, `layout`.
  2. **`determinism_3x_and_sse`**: `3x` non-stream greedy identical + SSE streamed tokens == non-stream tokens 100% bit-identical, including `reasoning_content` + `content` split!
  3. **`edge_case_torture`**: `8/8` HTTP/SSE edge cases (invalid JSON `400`, empty stop string `400`, invalid `temp`/`top_p` `400`, `max_tokens=1`, `stop` sequences, `reasoning_effort="off"` vs `"high"`, UDS socket request, `HTTP 429` overload guard).
  4. **`prefix_cache_and_voice_preempt`**: Cold vs Warm `4K` prefix-cache hit (`warm TTFT <= 15 ms`, bit-identical output!) + **`15/15` voice preemption `< 1.0 s`** under active background long-prompt prefill!
  5. **`disconnect_cancellation_torture`**: `3 x 12` abrupt client TCP socket RST waves mid-prefill and mid-decode → `drained=true`, `active_streams=0`, `post_probe_http=200`, **`vram_delta = 0.000 GiB`**, `0` stale PLE prefetch errors!
  6. **`mixed_concurrency_soak_90s`**: Live **`90 s`** continuous mixed-concurrency soak across `C=8, 32, 64` (`T=0` and `T=0.8` `0.0000`-TVD!) → **`0` 5xx, `0` panics, `0` WARN/ERROR in server logs, `active_end=0`, `vram_drift = 0.000 GiB`!**
  7. **`vision_smoke_test`**: Separate `--vision` server smoke test verifying `0 B` overhead when off and coherent real-image multimodal response when on!

---

## 2. Hard Exit Gates (ALL Mandatory Before Commit)

1. **All 7 Live Server Gauntlet Checks PASS (`genesis-server`, `Layout B + Native FP4 KV + 98.3K 4/6-NVFP4 DFlash 2`)**:
   - `3x` determinism + SSE exact match, `8/8` edge cases, warm prefix TTFT **`<= 15 ms`** (bit-identical), **`15/15` voice preemption `< 1.0 s`**, `3x12` abrupt RST disconnect torture (`0.000 GiB` delta, `active=0`), **`90 s` live mixed soak `C=8/32/64`** (`0` 5xx/panics/WARN/ERROR, **`0.000 GiB` VRAM drift**), and `--vision` golden (`cos >= 0.995`) + live multimodal smoke test PASS!
2. **Zero Regressions on Core Engine**: Verify `test_phase4_block_verify_tvd_and_64_seeds` and `test_phase5a_cross_stream_isolation_c32_c64` remain 100% PASS.
3. **100% Zero Spills**: `nvcc -cubin -arch=sm_120a -O3 -std=c++20 --use_fast_math -Xptxas=-v` across **ALL `.cu` files** (including new `qwen4_vision.cu`) = **`0` bytes stack frame, `0` spill stores, `0` spill loads**.
4. **Zero Rust Warnings & Pure-CPU Tests**: `RUSTFLAGS="-D warnings" cargo build --release --workspace --all-targets` + `CUDA_VISIBLE_DEVICES="" RUSTFLAGS="-D warnings" cargo test --workspace` 100% PASS (`0` warnings).
5. **4x `compute-sanitizer`** (`timeout 180`, `--error-exitcode 1`): `synccheck`, `memcheck`, `initcheck`, `racecheck` = **`0` errors, `0` hazards** across ALL new Phase-5B (`qwen4_vision.cu` + any new server/cache GPU) kernels!
6. **Zero Stray GPU Processes** (`nvidia-smi` clean), `STATUS.md` updated with full Phase-5B soak/prefix/voice/vision results, and clean `Papa-midnight-dev` commit (`0` PII).
