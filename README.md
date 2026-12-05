# GENESIS — Qwen 4 Edition

**GENESIS** (`github.com/Papa-midnight-dev/genesis`) is a clean-sheet Rust + NVIDIA Blackwell (`sm_120a`) CUDA inference engine purpose-built to run **`Qwen4-35B-A3B`** (`RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2`) at hardware roofline on a single consumer **NVIDIA GeForce RTX 5090 (32 GiB GDDR7, `sm_120a`, 170 SMs, `1,792 GB/s`, `600 W`)**.

Built from line zero with zero external NVIDIA runtime libraries beyond the CUDA Driver API (`libcuda.so`), GENESIS v2 cold-loads in **`3.3–3.7 s`**, fits the full 40-layer hybrid Gated DeltaNet + Qwen Sparse Attention (QSA) MoE model, its 5-layer DFlash 2 drafter, and a **100% VRAM-resident `1,048,576`-token (`1M`) native context cache** inside a single 32 GiB consumer GPU (`26.786 GiB` target + `0.446 GiB` DFlash 2) with **zero precision loss** (`Layout B` MXFP8, `0.0000`-TVD `BlockVerify`, `12/12` `1M` Needle-in-a-Haystack), while scaling seamlessly from single-stream ultra-low-latency PDL CUDA graphs (`C = 1`) to graphed saturated-union continuous batching (`C = 64`).

---

## Verified GENESIS v2 Performance (RTX 5090, 32 GiB GDDR7, 600.00 W)

All numbers below were measured on the locked post-QA GENESIS v2 release build (`NVIDIA GeForce RTX 5090, 600.00 W, Driver 615.78.08`, `Layout B` MXFP8, native `fp4_e4m3_block16` QSA KV, `4/6`-NVFP4 `32,768` L2-resident hot-vocab DFlash 2 + protected 512-slot rolling OOV supplement + `--drafter auto`). Full unedited logs are saved in [`benchmarks/bench_600w_qwen4_v2_final.txt`](benchmarks/bench_600w_qwen4_v2_final.txt).

### Startup & Single-Stream (`C = 1`) Speculative / Long-Context Decode

| Workload (`C = 1`, 256 tokens/domain) | Throughput / Latency | Mean `AL` | Notes |
|---|---:|---:|---|
| **Cold Model Load (`Qwen4-35B-A3B-NVFP4` + `19 GiB` PLE)** | **`3.33–3.68 s`** | — | Zero-copy mmap PLE/embed + parallel `MADV_POPULATE_READ` + GPU MXFP8 quant + async pinned MoE DMA (`8.5–9.3x` faster than v1, `-20 GiB` host RAM) |
| **Plain `W = 1` Graphed PDL Decode** (5-domain mean) | **`379.3 tok/s`** | `1.00` | `2.63 ms/tok` (`451` graph nodes @ 4K ctx: `359.6 tok/s`) |
| **Target `W = 8` Graphed PDL Verify** (`ctx = 4,096`) | **`5.37 ms`** (`T = 0`) / **`5.53 ms`** (`T > 0`) | — | `610` / `611` graph nodes (down from `6.81 ms` / `640` nodes in v1) |
| **Auto (`--drafter auto`) Thinking Greedy (`T = 0`)** | **`600.9 tok/s`** | `3.53` | Struct **`780.0`**, Math `634.7`, Code `559.1`, Reasoning `534.3`, Prose `496.5` (`draft = 0.54–0.63 ms`) |
| **Auto (`--drafter auto`) Thinking Sampled (`T = 0.8, p = 0.95`)** | **`617.2 tok/s`** | `3.75` | Fixed pre-draw `W = 8` (`0.0000`-TVD): Struct **`841.2`**, Math **`638.1`**, Reasoning `597.4`, Code `522.6`, Prose `486.6` |
| **Direct / Non-Thinking Greedy (`T = 0`)** | **`527.6 tok/s`** | `3.03` | Math **`744.2`**, Code `521.7`, Dialogue `422.5`, TechSynth `422.0` |
| **Direct / Non-Thinking Sampled (`T = 0.6, p = 0.95`)** | **`484.7 tok/s`** | `2.94` | Math `604.2`, Code `554.6`, TechSynth `404.3`, Dialogue `375.7` |
| **SGLang Cookbook `8K -> 1K`** (`8,192 -> 1,024`, Direct `T = 0`) | **`499.9 tok/s`** | `3.02` | `TTFT = 296.7 ms`, `TPOT = 2.00 ms/tok`, **`E2E = 437.0 tok/s`** |
| **Native `1M` Context (`1,048,000` tok) Plain `W = 1`** | **`270.3 tok/s`** | `1.00` | `3.700 ms/tok`, `QSA = 1.39 ms`, `100%` VRAM resident |
| **Native `1M` Context (`1,048,000` tok) Live DFlash 2** | **`521.6 tok/s`** | `4.13` | `verify = 6.96 ms`, `draft = 0.69 ms`, `27.23 GiB / 32 GiB` VRAM |
| **R8 Ultra-Wide Copy-Spec Whole-File Edit (`T = 0` / `T = 0.8`)** | **`1,452.9` / `1,410.9 tok/s`** | `12.75` | Zero-drift exact whole-file edit verification (`0.0000`-TVD) |

### Cold Prefill Throughput (`4K` to Native `1M`, `chunk_size = 4096`, `26.786 GiB / 32 GiB` VRAM)

| Prompt Length | Wall Time | Throughput | Top Stage Breakdown |
|---:|---:|---:|---|
| **`4,096` (`4K`)** | `129.28 ms` | **`31,683.3 tok/s`** | MoE `33.8`, GDN `28.1`, Dense `22.5`, HC `19.6`, QSA-FA `17.0`, Idx `2.9`, PLE `1.6` ms |
| **`32,768` (`32K`)** | `1.118 s` | **`29,318.2 tok/s`** | MoE `264.2`, QSA-FA `238.9`, GDN `225.3`, Dense `181.4`, HC `156.6`, Idx `33.7` ms |
| **`131,072` (`128K`)** | `4.669 s` | **`28,075.0 tok/s`** | QSA-FA `1.07s`, MoE `1.06s`, GDN `0.90s`, Dense `0.73s`, HC `0.63s`, Idx `0.23s` |
| **`1,000,000` (`1M` NIAH Case 11)** | **`44.48 s`** | **`22,482.3 tok/s`** | Live Needle-in-a-Haystack `50%` depth — **`PASS` (`12/12` across `512 -> 1,048,000`)** |
| **`1,048,576` (`1Mi`)** | **`47.806 s`** | **`21,933.8 tok/s`** | K-tiled deterministic Idx `11.89s` (`-30.5%` vs v1), QSA-FA `8.86s`, MoE `8.41s`, GDN `7.23s`, Dense `5.81s`, HC `5.05s` |

### High-Batch Graphed Saturated-Union Concurrency (`C = 8..64`, `ctx = 2048`, `steps = 48`)

| Concurrency `C` | Plain `W = 1` (`T = 0`) | DFlash 2 Greedy (`T = 0`) | DFlash 2 Sampled (`T = 0.8`, `0.0000`-TVD) | VRAM | Cross-Stream Isolation |
|---:|---:|---:|---:|---:|---|
| **`8`** | `510.6 tok/s` (`63.8/str`) | `1,101.6 tok/s` (`W = 6`, `137.7/str`) | `1,101.2 tok/s` (`W = 6`, `137.6/str`) | `20.74 GiB` | — |
| **`16`** | `963.2 tok/s` (`60.2/str`) | `2,023.1 tok/s` (`W = 6`, `126.4/str`) | `1,858.5 tok/s` (`W = 6`, `116.2/str`) | `21.59 GiB` | — |
| **`32`** | `1,764.8 tok/s` (`55.2/str`) | **`3,294.3 tok/s`** (`W = 6`, `102.9/str`) | **`2,986.7 tok/s`** (`W = 8`, `93.3/str`) | `23.27 GiB` | **`32/32` 100% BIT-EXACT vs `C = 1`** |
| **`64`** | **`2,993.6 tok/s`** (`46.8/str`) | **`4,875.0 tok/s`** (`W = 4`, `76.2/str`) | **`4,212.8 tok/s`** (`W = 4`, `65.8/str`) | **`26.18 GiB`** | **`64/64` 100% BIT-EXACT vs `C = 1`** |

### Production `genesis-server` Live Gauntlet & 90-Second Mixed Soak

| Gauntlet Check | Verified Post-QA Result |
|---|---|
| **Determinism & SSE Wire Parity** | `3/3` greedy bit-exact; SSE `reasoning_content` / `content` / `tool_calls` 100% identical to non-stream JSON (`TTFT = 18.8 ms`) |
| **`pos % 64` Radix Prefix Cache (`5,060`-tok prompt)** | Warm TTFT **`12.58 ms`** (`5,056` tokens cached in Host DDR5), `100%` bit-identical |
| **Voice Preemption (`X-Genesis-Priority: voice`, 6K bg prefills)** | **`15/15` PASS**: `TTFT p50 = 83.1 ms` (`max = 105.6 ms`), `total p50 = 103.9 ms` (`max = 126.8 ms`) |
| **Disconnect Torture (`3 x 12` abrupt TCP `SO_LINGER(0)` RST)** | `drained = true`, `active = 0`, **`0.0000 GiB` engine & device VRAM delta** |
| **90s Live Mixed Concurrency Soak (`C = 8 / 32 / 64`, `T = 0` + `T = 0.8`)** | **`2,208` reqs**, **`105,619` toks** (`C = 8: 781.4`, `C = 32: 1,256.1`, `C = 64: 1,425.6 tok/s` live HTTP/SSE), **`0` 5xx, `0` errs, `0.0000 GiB` engine drift** |
| **Opt-In Lazy 27-Layer Vision (`--vision`)** | **`0 B` VRAM when omitted**; `cos = 0.998284` vs PyTorch BF16 golden (`9.49 ms`, `0.832 GiB`), shared-prefix isolation & `HTTP 400` media/bomb guards verified |

---

## Architecture Highlights

- **Blackwell `sm_120a` Native Kernels (`26` `.cu` modules, `441/441` kernels with `0` register spills)**:
  - **Layout B Weight Hierarchy (`19.143 GiB` GPU VRAM)**: Load-time packs large dense projections (`>= 256 x 2048`) and `lm_head` into **`MXFP8`** (`QMMA.SF`, `838–967 TFLOPS`), preserves ModelOpt `0.48.0` **`NVFP4`** (`group_size = 16`) routed experts (`17.30 GiB`) with Decode-Once `HMMA` Union MoE + Virtual-Expert `#256` shared expert + 3D TMA `OMMA.SF` prefill, and keeps small sensitive parameters (`conv1d`, `in_proj_a/b`, `A_log`, `dt_bias`, routers, `ple.*`, norms) in BF16/FP32. Opt-in **`Layout B-Strict`** (`+0.947 GiB` BF16 `lm_head` top-8 rescore) and **`Layout A`** (BF16 dense) are also supported.
  - **Zero-Copy Host-DDR5 Embeddings & PLE (`3.3–3.7 s` Cold Load)**: `embed_tokens` (`0.947 GiB` BF16) and `ple_embedding.ngram_embedding` (`19.074 GiB` FP8 across 128 shards) map directly over safetensors shards (`MADV_RANDOM` + concurrent Rayon `MADV_POPULATE_READ` joined before decode) while dense MXFP8 quantization runs on GPU and MoE NVFP4 weights stream over overlapped pinned DMA (`0 GiB` GPU VRAM, `-20 GiB` host RAM vs v1).
  - **Native `1M` Context (`fp4_e4m3_block16` QSA KV + K-Tiled Indexer + Zero-Snapshot GDN)**: 10 QSA layers use native `fp4_e4m3_block16` KV + 4-token compressed `MXFP8` indexer keys (`5.95 GiB` at `1,048,576` tokens), exact compile-time FP64 `1M` RoPE-64, K-tiled streaming top-512 (`<= 48 MiB` working set) with deterministic ascending tie-break, and transactional verify tail-key commit; 30 Gated DeltaNet layers use chunk-64 WY prefill and fused conv1d + coalesced `LDG.256/STG.256` zero-snapshot Replay-at-Next-Step verify.
  - **Homogeneous Non-Cluster PDL CUDA Graphs (`610–611` verify nodes + `C = 64` Batch Graphs)**: Fused Hyper-Connection layer boundaries (`hc_down_inj_hmma_w8` Split-K=8 with range validation & device `acq_rel` reduction), 2-group K-pipelined `W <= 8` Union NVFP4 MoE (`w13`/`w2`), domain-separated SplitMix64 RNG, 2-pass exact BF16-ordinal `BlockVerify` (`TVD = 2.214e-16`, `64/64` bit-exact seeds), and cached `C = 64` forward/draft/commit CUDA graphs with overlapped metadata staging.
  - **`4/6`-NVFP4 `32K` L2-Resident DFlash 2 + `--drafter auto`**: `0.446 GiB` 5-layer causal SWA-2048 DFlash 2 drafter with `32,768` NVFP4 hot-vocab LM head (`0.54–0.69 ms/draft`), protected control-token prefix + 512-slot rolling OOV supplement, fused bit-exact conv+residual+RMSNorm, and `--drafter auto` adaptive Copy-Spec + DFlash 2 switching in both CLI and `genesis-server`.
  - **Unified Dual-Speed `genesis-server`**: Zero duplicate weight VRAM between `C = 1` graphed PDL decode and `C = 2..64` saturated-union `Qwen4BatchEngine`, `pos % 64` Host-DDR5 Radix prefix trie (`2 GiB` default), `X-Genesis-Priority: voice` preemption with exclusive stash slot, lazy 27-layer Qwen 4 Vision (`--vision`), and hardened Axum HTTP/SSE + `0600` Unix Domain Socket transport.

---

## Verification & Quality Gates

| Gate | Verified Result |
|---|---|
| **Register Spills (`nvcc -arch=sm_120a -Xptxas=-v`)** | **`441 / 441` kernels (`26 / 26` `.cu` files)**: `0` stack frame, `0` spill stores, `0` spill loads |
| **`compute-sanitizer` (`synccheck`, `memcheck`, `initcheck`, `racecheck`)** | **`29 / 29` runs clean** (`0` errors, `0` hazards), including full 40-layer `memcheck` on misaligned `max_seq_len = 4100` |
| **Pure-CPU Workspace Tests (`CUDA_VISIBLE_DEVICES="" cargo test`)** | **`63 / 63` PASS** (`0` CUDA init, `0` compiler warnings under `RUSTFLAGS="-D warnings"`) |
| **Exact `BlockVerify` TVD & Seed Determinism** | **`TVD = 2.214e-16`** (`< 1e-12`), **`64 / 64`** bit-exact seeds (`top_p = 0.95` & `top_p = 1.0`) |
| **Live Needle-in-a-Haystack Recall (`512` to `1,048,000` tokens)** | **`12 / 12` (`100%`)** exact recall up to native `1M` context |
| **Full 40-Layer BF16 Golden Parity (`Layout B`)** | `T = 1`: `100%` Top-1 (`KL = 0.0008..0.0047`); `T = 4096` sparse QSA: `100%` Top-1 |

---

## Requirements

- Linux `x86_64` with NVIDIA Blackwell GPU (`sm_120a`, e.g., GeForce RTX 5090 32 GiB)
- `>= 32 GiB` host system RAM (pinned DDR5 hosts `embed_tokens` + `19.07 GiB` FP8 PLE n-gram table + `2 GiB` Radix prefix cache)
- CUDA Toolkit `12.8+` (`nvcc` with `sm_120a` support)
- Rust `1.88+` (edition 2021)

---

## Building

```bash
export CUDA_HOME=/opt/cuda
export PATH="$HOME/.cargo/bin:$CUDA_HOME/bin:$PATH"

# Build release workspace (compiles all 26 sm_120a .cu modules into embedded cubins)
RUSTFLAGS="-D warnings" cargo build --release --workspace --all-targets

# Run pure-CPU workspace unit tests (zero GPU required)
CUDA_VISIBLE_DEVICES="" cargo test --workspace
```

---

## Checkpoints & Environment Variables

Download `RadixArk/Qwen4-35B-A3B-NVFP4` and `RadixArk/Qwen4-35B-A3B-Dflash2`, then point GENESIS at them via environment variables (defaults fall back to `./models/Qwen4-35B-A3B-NVFP4` and `./models/Qwen4-35B-A3B-Dflash2`):

```bash
export GENESIS_QWEN4_MODEL_DIR=/path/to/Qwen4-35B-A3B-NVFP4
export GENESIS_QWEN4_DFLASH2_DIR=/path/to/Qwen4-35B-A3B-Dflash2
```

---

## CLI & Server Usage

### 1. Inspect a Checkpoint (100% Tensor Coverage & VRAM Audit)

```bash
./target/release/genesis inspect "$GENESIS_QWEN4_MODEL_DIR" \
  --dflash2 "$GENESIS_QWEN4_DFLASH2_DIR"
```

### 2. Launch the Production OpenAI-Compatible Server (`genesis serve`)

```bash
# Default high-throughput dual-speed server (auto-bounds C=1..64 within <= 30 GiB VRAM)
./target/release/genesis serve \
  --qwen4 \
  --model "$GENESIS_QWEN4_MODEL_DIR" \
  --dflash2 "$GENESIS_QWEN4_DFLASH2_DIR" \
  --layout b \
  --kv-dtype fp4 \
  --drafter auto \
  --host 127.0.0.1 --port 18080 \
  --unix-socket /tmp/genesis.sock \
  --max-context 8192 \
  --max-concurrent 32

# Native 1M context server (auto-bounds to C=1 in 27.3 GiB VRAM)
./target/release/genesis serve \
  --qwen4 \
  --model "$GENESIS_QWEN4_MODEL_DIR" \
  --dflash2 "$GENESIS_QWEN4_DFLASH2_DIR" \
  --max-context 1048576

# Opt-in lazy 27-layer Qwen 4 Vision (+0.83 GiB VRAM; 0 B when --vision is omitted)
./target/release/genesis serve \
  --qwen4 --vision \
  --model "$GENESIS_QWEN4_MODEL_DIR" \
  --dflash2 "$GENESIS_QWEN4_DFLASH2_DIR" \
  --max-context 8192 \
  --max-concurrent 4
```

Endpoints:
- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions` (JSON + SSE streaming, `<think>` -> `reasoning_content`, `<tool_call>` -> `tool_calls`, stop sequences, `X-Genesis-Priority: voice`, base64/URL images when `--vision` is enabled)
- `POST /v1/completions`

### 3. Reproducible Benchmark Suite (`genesis bench --qwen4`)

```bash
# Single-stream Auto (DFlash 2 + Copy-Spec, Thinking, Direct, 8K->1K, & Native 1M Context)
./target/release/genesis bench --qwen4 --spec --drafter auto --steps 256 --spec-1m

# R8 Ultra-Wide Copy-Spec whole-file edit
./target/release/genesis bench --qwen4 --spec --drafter copy-spec --steps 256

# Cold prefill sweep (4K, 32K, 128K, 1M)
./target/release/genesis bench --qwen4 --prefill --chunk-size 4096

# Live 12/12 Needle-in-a-Haystack recall (512 up to 1,048,000 tokens)
./target/release/genesis bench --qwen4 --needle-1m --chunk-size 4096

# High-batch C=8..64 Saturated-Union DFlash 2 + cross-stream isolation
./target/release/genesis bench --qwen4 --conc --conc-levels 8,16,32,64 --ctx-len 2048 --steps 48
```

---

## Honest Scope & Precision Notes

1. **Distribution-Exact `BlockVerify` Reference**: GENESIS's `0.0000`-TVD speculative verification (`TVD = 2.214e-16` against exact enumeration; fixed pre-draw width for all `T > 0` sampling) is mathematically exact **relative to the configured target distribution** (`Layout B`: `MXFP8` dense projections + `MXFP8` `lm_head` + ModelOpt `NVFP4` routed experts + native `fp4_e4m3_block16` QSA KV). For tighter `lm_head` or dense fidelity, use `--layout b-strict` (BF16 `lm_head` top-8 rescore) or `--layout a` (BF16 dense).
2. **`Qwen4-27B` Dense Status**: `model_type: "qwen4"` (`Qwen4-27B` Dense) is schema-, inspection-, and VRAM-auto-bound-ready in `genesis-core` and `genesis-server`, and is **explicitly rejected at execution time** until official dense weights and dense-MLP execution kernels ship.
3. **Host-Pinned Memory**: Because `embed_tokens` and `ple_embedding.ngram_embedding` (`~20.0 GiB` combined) are pinned in host DDR5 RAM (`0 GiB` GPU VRAM), systems with `< 32 GiB` host RAM should verify OS `RLIMIT_MEMLOCK` limits before launch.

---

## Workspace Layout

- [`crates/genesis-core`](crates/genesis-core): Qwen 4 checkpoint/safetensors loader & 100% tensor coverage audit, ModelOpt NVFP4 & MXFP8 quantizers, pinned Host-DDR5 PLE table & n-gram hashing, `Qwen4Tokenizer` + `<think>`/`<tool_call>` wire parser, `pos % 64` Radix prefix cache, domain-separated SplitMix64 RNG & exact `BlockVerify` math, Copy-Spec predictor.
- [`crates/genesis-cuda`](crates/genesis-cuda): Raw CUDA Driver API FFI, Blackwell `sm_120a` build pipeline & 26 zero-spill CUDA kernel modules (`441` kernels), `Qwen4Engine` (`C = 1` PDL graphs + `1M` prefill), `Qwen4BatchEngine` (`C = 1..64`), `Qwen4DFlash2Drafter` (`4/6`-NVFP4 + MXFP8 batched), lazy 27-layer `Qwen4VisionEncoder`.
- [`crates/genesis-server`](crates/genesis-server): Production Axum HTTP/SSE + `0600` UDS server, OpenAI wire protocol, dual-speed unified `Qwen4Scheduler` (`C = 1 <-> C = 2..64`, voice preemption, Radix prefix cache, lazy vision).
- [`crates/genesis-cli`](crates/genesis-cli): `genesis` CLI (`inspect`, `verify`, `bench`, `serve`).
- [`docs`](docs) & [`benchmarks/bench_600w_qwen4_v2_final.txt`](benchmarks/bench_600w_qwen4_v2_final.txt): Architecture specs, phase design docs, and locked 600.00 W GENESIS v2 verification log.

---

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
