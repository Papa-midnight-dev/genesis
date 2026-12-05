# GENESIS — Qwen 4 Edition

**GENESIS** (`github.com/Papa-midnight-dev/genesis`) is a clean-sheet Rust + NVIDIA Blackwell (`sm_120a`) CUDA inference engine purpose-built to run **`Qwen4-35B-A3B`** (`RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2`) at hardware roofline on a single consumer **NVIDIA GeForce RTX 5090 (32 GiB GDDR7, `sm_120a`, 170 SMs, `1,792 GB/s`, `600 W`)**.

Built from line zero with zero external NVIDIA runtime libraries beyond the CUDA Driver API (`libcuda.so`), GENESIS cold-loads in **`3.1–3.6 s`**, fits the full 40-layer hybrid Gated DeltaNet + Qwen Sparse Attention (QSA) MoE model, its 5-layer DFlash 2 drafter, and a **100% VRAM-resident `1,048,576`-token (`1M`) native context cache** inside a single 32 GiB consumer GPU (`26.10–26.79 GiB` target + `0.508 GiB` DFlash 2) with **zero precision loss** (`Layout B` MXFP8, `0.0000`-TVD `BlockVerify`, `12/12` `1M` Needle-in-a-Haystack), while scaling seamlessly from single-stream ultra-low-latency PDL CUDA graphs (`C = 1`, `540` verify nodes, up to **`1,373 tok/s` live Three.js peak** / **`1,417 tok/s` R8 edit**) to graphed saturated-union continuous batching (**`5,042.6 tok/s` @ `C = 64`**).

![GENESIS Live Three.js OMP Showcase & Real-Time Throughput Waveform](docs/genesis_omp_peak.png)

![GENESIS Single RTX 5090 Multi-Engine Benchmark Matrix](docs/genesis_x_benchmark_table_16x9.png)

---

## Verified GENESIS Performance (RTX 5090, 32 GiB GDDR7)

We report **both** the unconfounded **Stock `600.00 W`** baseline ([`benchmarks/bench_600w_qwen4_v2_final.txt`](benchmarks/bench_600w_qwen4_v2_final.txt)) and the **Tuned `550 W` NVML Undervolt/OC** profile (`+230 MHz` V/F undervolt `3,050–3,180 MHz`, `+3,000 MHz` GDDR7 = `31.0 Gbps`, `34–42 °C`; [`benchmarks/bench_550w_uv_oc_qwen4_v2_final.txt`](benchmarks/bench_550w_uv_oc_qwen4_v2_final.txt)) on `Layout B` MXFP8, native `fp4_e4m3_block16` QSA KV, hybrid `4/6`-NVFP4 5-layer DFlash 2 + exact target-identical MXFP8 `QMMA.SF` `49,152` hot-vocab draft LM head + L2-pinned SWA KV rings + 8-gram `--drafter auto`.

### Stock `600 W` vs Tuned `550 W` UV/OC Summary (Same Exact Binary, Zero Precision Loss)

| Metric (`RTX 5090 32 GiB`, `Layout B`, `0.0000`-TVD) | Stock `600 W` (`P1`) | **Tuned `550 W` UV/OC (`-50 W`)** | Delta |
|---|---:|---:|---|
| **Cold Model Load (`Qwen4-35B-A3B-NVFP4` + `19 GiB` PLE)** | `3.20–3.64 s` | **`3.13–3.20 s`** | **`-12%` faster** |
| **Plain `W = 1` Graphed PDL Decode (5-domain mean)** | `355.0–362.0 tok/s` | **`372.7 tok/s`** | **`+5.0%`** |
| **Auto (`--drafter auto`) Thinking Greedy (`T = 0`, 5-domain mean)** | `650.9 tok/s` (`AL 3.86`) | **`683.2 tok/s`** (`AL 3.86`) | **`+32.3 tok/s`** (Struct **`909.6`**, Math **`787.9`**) |
| **Auto Thinking Sampled (`T = 0.8`, `0.0000`-TVD)** | `582.7 tok/s` (`AL 3.66`) | **`614.8 tok/s`** (`AL 3.66`) | **`+32.1 tok/s`** (Struct **`873.2`**) |
| **Direct / Non-Thinking Greedy (`T = 0`, 4-domain mean)** | `525.2 tok/s` (`AL 3.00`) | **`556.4 tok/s`** (`AL 3.00`) | **`+31.2 tok/s`** (Math **`786.4`**, Code **`557.6`**) |
| **Direct / Non-Thinking Sampled (`T = 0.6`, `0.0000`-TVD)** | `501.7 tok/s` (`AL 3.13`) | **`534.6 tok/s`** (`AL 3.13`) | **`+32.9 tok/s`** (Math **`875.0`**) |
| **Live Three.js Single-File HTML (`C = 1`, Thinking OFF, HTTP/SSE)** | — | **`850.2 avg / 1,373 pk tok/s`** | `9,529` toks (`804` lines, complete `</html>`) in `11.21 s`, `TTFT = 19.1 ms` |
| **Native `1M` Context (`1,048,000` tok) Live DFlash 2** | `560.7 tok/s` (`AL 4.40`) | **`592.5 tok/s`** (`AL 4.40`) | **`+31.8 tok/s`** (`verify 6.80 ms`, `draft 0.54 ms`, `26.61 GiB`) |
| **`R8` Ultra-Wide Copy-Spec Whole-File Edit (`T = 0` / `T = 0.8`)** | `1,381.9 / 1,351.2 tok/s` | **`1,417.3 / 1,370.6 tok/s`** | `AL = 12.75` (`0.0000`-TVD) |
| **Cold Prefill (`4K` / `1M` `1,048,576` tok)** | `30,065 / 20,855 tok/s` | **`31,407 / 21,934 tok/s`** | **`130.4 ms` @ `4K`**, **`47.81 s` @ `1M`** |
| **`1M` Needle-in-a-Haystack (`512 -> 1,048,000`)** | `12 / 12 PASS` | **`12 / 12 PASS`** | `100%` exact recall |
| **High-Batch `C = 64` DFlash 2 (`W = 4`, `T = 0` / `T = 0.8`, `26.26 GiB`)** | `4,662.1 / 3,986.2 tok/s` | **`5,042.6 / 4,313.3 tok/s`** | **`+380.5 tok/s` (`+8.2%`)**, `64/64` **100% BIT-EXACT** |

### Startup & Single-Stream (`C = 1`) Stock `600 W` Breakdown

| Workload (`C = 1`, 256 tokens/domain) | Throughput / Latency | Mean `AL` | Notes |
|---|---:|---:|---|
| **Cold Model Load (`Qwen4-35B-A3B-NVFP4` + `19 GiB` PLE)** | **`3.20–3.64 s`** | — | Zero-copy mmap PLE/embed + parallel `MADV_POPULATE_READ` + GPU MXFP8 quant + async pinned MoE DMA (`8.5–9.7x` faster than v1, `-20 GiB` host RAM) |
| **Plain `W = 1` Graphed PDL Decode** (5-domain mean) | **`355.0–362.0 tok/s`** | `1.00` | `2.76–2.82 ms/tok` (`451` graph nodes @ 4K ctx: `342.7 tok/s` under desktop P1; up to `379.3 tok/s` at clean P0) |
| **Target `W = 8` Graphed PDL Verify** (`ctx = 4,096`) | **`5.73–5.86 ms`** (`T = 0`) / **`5.80 ms`** (`T > 0`) | — | **`540` / `541` graph nodes** (down from `610` in Wave 2 and `640` in v1; `1,456–1,649 GB/s` cold GDDR7) |
| **Auto (`--drafter auto`) Thinking Greedy (`T = 0`)** | **`650.9 tok/s`** | **`3.86`** | Struct **`868.8`**, Math **`754.0`**, Reasoning `599.8`, Code `552.5`, Prose `479.2` (`draft = 0.49–0.53 ms`, `commit = 0.03–0.04 ms`) |
| **Auto (`--drafter auto`) Thinking Sampled (`T = 0.8, p = 0.95`)** | **`582.7 tok/s`** | `3.66` | Unconditional fixed pre-draw `W = 8` (`0.0000`-TVD, exact 24-bit dyadic sampler): Struct **`832.4`**, Math **`629.9`**, Reasoning `565.0` |
| **Direct / Non-Thinking Greedy (`T = 0`)** | **`525.2 tok/s`** | `3.00` | Math **`747.3`**, Code `529.4`, Dialogue `443.0`, TechSynth `381.1` (`commit = 0.01 ms`) |
| **Direct / Non-Thinking Sampled (`T = 0.6, p = 0.95`)** | **`501.7 tok/s`** | **`3.13`** | Math **`811.9`**, Code `428.9`, Dialogue `423.2`, TechSynth `342.8` (`0.0000`-TVD) |
| **SGLang Cookbook `8K -> 1K`** (`8,192 -> 1,024`, Direct `T = 0`) | **`456.6 tok/s`** | `2.63` | `TTFT = 314.2 ms`, `TPOT = 2.19 ms/tok`, `E2E = 400.8 tok/s` (`529.2 tok/s` / `AL = 3.31` with `--drafter dflash2`) |
| **Native `1M` Context (`1,048,000` tok) Plain `W = 1`** | **`258.9 tok/s`** | `1.00` | `3.863 ms/tok`, `QSA = 1.38 ms`, `100%` VRAM resident |
| **Native `1M` Context (`1,048,000` tok) Live DFlash 2** | **`560.7 tok/s`** | **`4.40`** | `verify = 7.19 ms`, **`draft = 0.53 ms`**, **`26.61 GiB / 32 GiB`** VRAM (`chunk = 2048`) |
| **R8 Ultra-Wide Copy-Spec Whole-File Edit (`T = 0` / `T = 0.8`)** | **`1,381.9` / `1,351.2 tok/s`** | `12.75` | Zero-drift exact whole-file edit verification (`0.0000`-TVD) |

### Cold Prefill Throughput (`4K` to Native `1M`, `chunk_size = 4096`, `26.786 GiB / 32 GiB` VRAM)

| Prompt Length | Wall Time | Throughput | Top Stage Breakdown |
|---:|---:|---:|---|
| **`4,096` (`4K`)** | `136.24 ms` | **`30,065.4 tok/s`** | MoE `35.5`, GDN `29.7`, Dense `23.7`, HC `19.6`, QSA-FA `19.1`, Idx `2.9`, PLE `2.1` ms (`31,683 tok/s` at clean P0) |
| **`32,768` (`32K`)** | `1.173 s` | **`27,933.4 tok/s`** | MoE `277.3`, QSA-FA `250.4`, GDN `239.2`, Dense `191.4`, HC `163.0`, Idx `34.8` ms |
| **`131,072` (`128K`)** | `4.907 s` | **`26,708.7 tok/s`** | MoE `1.12s`, QSA-FA `1.12s`, GDN `0.95s`, Dense `0.76s`, HC `0.66s`, Idx `0.24s` |
| **`1,000,000` (`1M` NIAH Case 11)** | **`47.34 s`** | **`21,123.7 tok/s`** | Live Needle-in-a-Haystack `50%` depth — **`PASS` (`12/12` across `512 -> 1,048,000`)** |
| **`1,048,576` (`1Mi`)** | **`50.278 s`** | **`20,855.4 tok/s`** | K-tiled deterministic Idx `12.67s`, QSA-FA `9.25s`, MoE `8.80s`, GDN `7.64s`, Dense `6.18s`, HC `5.24s` |

### High-Batch Graphed Saturated-Union Concurrency (`C = 8..64`, `ctx = 2048`, `steps = 48`)

| Concurrency `C` | Plain `W = 1` (`T = 0`) | DFlash 2 Greedy (`T = 0`) | DFlash 2 Sampled (`T = 0.8`, `0.0000`-TVD) | VRAM | Cross-Stream Isolation |
|---:|---:|---:|---:|---:|---|
| **`8`** | `491.4 tok/s` (`61.4/str`) | `1,063.1 tok/s` (`W = 6`, `132.9/str`) | `1,054.6 tok/s` (`W = 6`, `131.8/str`) | `20.81 GiB` | — |
| **`16`** | `922.5 tok/s` (`57.7/str`) | `1,940.3 tok/s` (`W = 6`, `121.3/str`) | `1,769.9 tok/s` (`W = 6`, `110.6/str`) | `21.65 GiB` | — |
| **`32`** | `1,680.3 tok/s` (`52.5/str`) | **`3,143.4 tok/s`** (`W = 6`, `98.2/str`) | **`2,831.6 tok/s`** (`W = 8`, `88.5/str`) | `23.34 GiB` | **`32/32` 100% BIT-EXACT vs `C = 1`** |
| **`64`** | **`2,840.1 tok/s`** (`44.4/str`) | **`4,662.1 tok/s`** (`W = 4`, `72.8/str`) | **`3,986.2 tok/s`** (`W = 4`, `62.3/str`) | **`26.26 GiB`** | **`64/64` 100% BIT-EXACT vs `C = 1`** |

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
  - **Homogeneous Non-Cluster PDL CUDA Graphs (`540–541` verify nodes + `C = 64` Batch Graphs)**: 1-launch 41-CTA `qwen4_commit_all_rings_kernel` (`0.01–0.04 ms` commit), fused `gdn_conv1d_verify_replay_rmsnorm_mxfp8_b8_kernel` (`-30` nodes), 1-launch fused `qwen4_router_gemm_topk8_union_w_kernel` (`-40` nodes), 256-CTA stream-split `hc_up_mix_mxfp8_w_quant_256cta_kernel`, 2-stage `LDG.256` pipelined `W <= 8` Union NVFP4 MoE (`1,456–1,582 GB/s` cold GDDR7), Blackwell cross-CTA `__threadfence()` + `ld.global.cg` coherence across all last-CTA reductions, domain-separated SplitMix64 RNG, 2-pass exact BF16-ordinal `BlockVerify` (`TVD = 2.214e-16`, `64/64` bit-exact seeds), and cached `C = 64` forward/draft/commit CUDA graphs with overlapped metadata staging.
  - **Hybrid `4/6`-NVFP4 + Exact `48K` MXFP8 `QMMA.SF` DFlash 2 + `--drafter auto`**: `0.508 GiB` 5-layer causal SWA-2048 DFlash 2 drafter combining Four-Over-Six NVFP4 transformer layers (unquantized FP16 activations) with an exact target-identical MXFP8 `QMMA.SF` `49,152` hot-vocab draft LM head (`+0.35 AL` vs NVFP4 head), BF16 Tensor Core `m16n8k16` SWA-2048 attention (`2.2x` faster), 7-CTA parallel `CandidateSelector` (`7.1x` faster) with exact 24-bit dyadic integer-mass categorical sampling, RAII-guarded RTX 5090 Persisting L2 Cache pinning (`10 MiB` SWA KV rings), protected control-token prefix + 512-slot rolling OOV supplement, and strict 8-gram `--drafter auto` Copy-Spec (`W <= 16`, `0.0000`-TVD) switching in both CLI and `genesis-server`.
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
- [`docs`](docs) & [`benchmarks/bench_600w_qwen4_v2_final.txt`](benchmarks/bench_600w_qwen4_v2_final.txt): Architecture specs, phase design docs, and locked 600.00 W GENESIS verification log.

---

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
