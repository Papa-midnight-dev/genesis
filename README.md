<p align="center">
  <img src="assets/genesis-qwen4-hero-16x9.png" alt="GENESIS — Qwen 4 Edition on RTX 5090" width="100%" />
</p>

# GENESIS — Qwen 4 Edition

**A clean-sheet Rust + NVIDIA Blackwell (`sm_120a`) CUDA inference engine and OpenAI-compatible server for [`Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) on a single consumer 32 GiB RTX 5090.**

Built from line zero against the raw CUDA Driver API (`libcuda.so`) — **zero PyTorch, zero cuBLAS, zero TensorRT, zero FlashInfer, and zero register spills across all 441 CUDA kernels** (`26` `.cu` modules, `29/29` `compute-sanitizer` runs clean).

- **`495.1 tok/s` at Native `1,048,000`-token (`1M`) Context** — `100%` VRAM-resident in `27.30 GiB / 32 GiB` (`12/12` Needle-in-a-Haystack recall, zero KV offloading, `54.0 s` full `1M` prefill)
- **`4,879.4 tok/s` @ `C = 64` Batching** (`3,962.9 tok/s` sampled `T = 0.8`, `0.0000` TVD, `64/64` bit-exact) — **`2.31×` faster** than competing engines on a 96 GiB RTX PRO 6000 and **`4.42×` faster** than HyperStrata
- **`31,020 tok/s` Cold Prefill (`4K`)** / **`26,916 tok/s` (`128K`)** / **`19,423 tok/s` (`1M`)** — `1.8×–2.6×` faster than SGLang, vLLM, HyperStrata, and Basalt
- **`371.7 tok/s` Plain `W = 1` Decode** (`+37%` over every public 5090 engine) · **`600.4 / 579.6 tok/s` DFlash 2** (`874.3` JSON, `761.2` Math) · **`1,375.9 tok/s` R8 Lossless Copy-Spec**
- **Production Dual-Speed OpenAI Server** — `C = 1 ↔ C = 64` unified weights, `12.58 ms` warm `4K` Radix prefix cache, `15/15` voice preemption (`103.9 ms` p50), lazy 27-layer Qwen 4 Vision (`0 B` VRAM off / `0.83 GiB` on, `cos = 0.9983`), `91.4 s` soak (`2,208` reqs, `0` errors, `0.0000 GiB` engine drift)

---

## How It Fits `1M` Context & Hits `4,879 tok/s` on One Consumer 32 GiB Card

1. **Zero-VRAM Host-DDR5 Embeddings & PLE (`19.07 GiB` Saved):** Qwen 4's `embed_tokens` (`0.95 GiB`) and 128-shard FP8 Per-Layer Embedding n-gram table (`19.07 GiB`) live in pinned host DDR5 (`cudaHostAllocMapped`) and prefetch asynchronously behind Layer 0 — costing `0 B` of GPU VRAM with negligible latency.
2. **Native `fp4_e4m3_block16` QSA KV + Zero-Snapshot GDN (`5.95 GiB` @ `1M`):** All 10 Qwen Sparse Attention layers store KV natively in 16-element FP4 blocks with 4-token compressed `MXFP8` indexer keys (`5.95 GiB` total for a full `1,048,576`-token context), while the 30 Gated DeltaNet layers run zero-snapshot Replay-at-Next-Step decode/verify (`0` speculative rollback buffers).
3. **Decode-Once `HMMA` Union NVFP4 MoE + `QMMA.SF` MXFP8 Dense (`Layout B`):** Routed experts stay in ModelOpt `NVFP4` (`17.30 GiB`) and run a decode-once union kernel (`35.1 µs/layer`, `2.40×` speedup) fused with Virtual Expert `#256`; dense projections, Hyper-Connections, and the 248K `lm_head` run in near-lossless `MXFP8` (`KL = 0.00001` vs PyTorch BF16, `838–967 TFLOPS`).
4. **Homogeneous PDL CUDA Graphs (`C = 1`) + Saturated-Union Batching (`C = 2..64`):** Single-stream requests execute inside `640`-node non-cluster Programmatic Dependent Launch (`griddepcontrol`) CUDA graphs (`2.69 ms/tok`), while concurrent requests seamlessly share the same loaded weights inside a saturated-union MoE + batched DFlash 2 engine (`2.56 ms` draft across all `64` streams).
5. **Mathematically Exact Speculative Verification (`TVD = 2.214e-16`):** A `0.517 GiB` Four-Over-Six NVFP4 `DFlash 2` drafter (`98,304` NVFP4 hot-vocab, `0.77–0.93 ms/draft`), `R8` ultra-wide whole-file copy-spec, and single-launch mixed-temperature GPU `BlockVerify` guarantee `0.0000`-TVD sampling and `64/64` cross-stream bit-exactness.

---

## World Comparator (Single-GPU `Qwen4-35B-A3B`)

<p align="center">
  <img src="assets/genesis-qwen4-comparator-16x9.png" alt="GENESIS vs World — Single-GPU Qwen4-35B-A3B Comparator" width="100%" />
</p>

> **Methodology Note:** Competitor numbers are taken verbatim from each project's published benchmarks on GitHub / Hugging Face as of `2026-12-05`. Prompt suites, quantization recipes, and GPU power limits vary across engines; every caveat is explicitly disclosed below.

| Metric (1× RTX 5090 32 GiB unless noted) | **GENESIS (`Layout B`)** | **HyperStrata** | **Basalt** | **SGLang** | **vLLM** | **llama.cpp** | **Seppia (4090)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Dense / LM Precision** | **MXFP8 (`KL=0.00001`)** | `Q4_K`/`Q6_K` | `Q4`/`Q8` | `BF16` | `FP8`/`NVFP4` | `UD-Q6_K` | `UD-IQ4_XS` |
| **Max Native Resident Context** | **`1,048,576` (`26.8 GiB`)** | `1,047,575` (`30.0 GiB`) | `524K–1M` (5090M) | OOM `>262–410K` | OOM `>488K` | — | `1M` (`23.0 GiB`) |
| **Decode @ Native `1M` Context** | **`495.1 tok/s`** (`27.3 GiB`) | `337.5 tok/s` (`30.0 GiB`) | `106.0 tok/s` (`989K`) | OOM | OOM | `68.9` (`200K`) | `100.9 tok/s` |
| **High-Batch `C = 64` (`T = 0` / `T = 0.8`)** | **`4,879` / `3,963 tok/s`** | `1,103 tok/s` | `2,115` *(PRO 6000 96G)* | — | — | — | — |
| **High-Batch `C = 32` (`T = 0` / `T = 0.8`)** | **`3,287` / `2,807 tok/s`** | `1,084 tok/s` | — | `1,526` (`B=12`) | `651` (`C=4`) | — | — |
| **Cold Prefill (`4K–16K` / `1M`)** | **`31,020` / `19,423 tok/s`** | `16,968` (`8K`) | `15,243–18,102` | `11.7K–18.2K` | `17,900` | `2,123` (`200K`) | `7,702` |
| **Plain `W = 1` Decode (`C = 1`)** | **`371.7 tok/s`** | `271.1 tok/s` | — | `~270 tok/s` | `254–262 tok/s` | `199 tok/s` | — |
| **`C = 1` Sampled `0-TVD` Mean (`DFlash 2`)** | **`579.6 tok/s`** (`T=0.8`) | `534.7 tok/s` (`T=0.6`) | — | — | — | — | — |
| **`C = 1` `T = 0` Mean (`DFlash 2`)** | **`600.4`** (think) / `513.2` (dir) | `693.1` (`Q4_K` dense) | `783.8` (`Q4` dense) | `373–512` | `254–262` (MTP) | `428` (code) | `704–820` |
| **`R8` Whole-File Edit (`0-TVD`)** | **`1,376` (`T=0`) / `1,349` (`T=0.8`)** | — | — | — | — | — | — |
| **Zero-Spill Kernels + Sanitizer** | **`441/441` + `29/29` clean** | `STACK=0` (GDN/HC) | — | — | — | — | — |

---

## 5-Minute Quickstart

### Requirements
- **GPU:** Linux `x86_64` with NVIDIA Blackwell GPU (`sm_120a`, e.g., GeForce RTX 5090 32 GiB)
- **Host RAM:** `>= 32 GiB` DDR5 (`~20.0 GiB` pinned host RAM holds `embed_tokens` + `19.07 GiB` FP8 PLE table + `2 GiB` Radix cache)
- **Toolchain:** CUDA Toolkit `12.8+` (`nvcc` with `sm_120a`), Rust `1.88+`

### 1. Clone & Build (Compiles All 26 `sm_120a` CUDA Modules Into Embedded Cubins)

```bash
git clone https://github.com/Papa-midnight-dev/genesis.git
cd genesis

export CUDA_HOME=/opt/cuda
export PATH="$HOME/.cargo/bin:$CUDA_HOME/bin:$PATH"

RUSTFLAGS="-D warnings" cargo build --release --workspace --all-targets

# Optional: run all 63 pure-CPU workspace tests (zero GPU required)
CUDA_VISIBLE_DEVICES="" cargo test --workspace
```

### 2. Download Model & DFlash 2 Drafter Weights From Hugging Face

```bash
# Using Hugging Face CLI (pip install -U huggingface_hub)
hf download RadixArk/Qwen4-35B-A3B-NVFP4   --local-dir ./models/Qwen4-35B-A3B-NVFP4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ./models/Qwen4-35B-A3B-Dflash2

export GENESIS_QWEN4_MODEL_DIR="$PWD/models/Qwen4-35B-A3B-NVFP4"
export GENESIS_QWEN4_DFLASH2_DIR="$PWD/models/Qwen4-35B-A3B-Dflash2"
```

### 3. Start the OpenAI-Compatible Server

```bash
# High-throughput dual-speed server (C=1 PDL graphs <-> C=2..32 continuous batching, <= 30 GiB VRAM)
./target/release/genesis serve \
  --qwen4 \
  --model "$GENESIS_QWEN4_MODEL_DIR" \
  --dflash2 "$GENESIS_QWEN4_DFLASH2_DIR" \
  --layout b \
  --kv-dtype fp4 \
  --drafter dflash2 \
  --host 127.0.0.1 --port 18080 \
  --unix-socket /tmp/genesis.sock \
  --max-context 8192 \
  --max-concurrent 32
```

### 4. Send Your First Request (`curl` or Python `openai` SDK)

```bash
curl -s http://127.0.0.1:18080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Explain Blackwell sm_120a FP4 tensor cores in 3 sentences."}],
    "temperature": 0.6,
    "max_tokens": 256,
    "stream": true
  }'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:18080/v1", api_key="local")
resp = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "Write a fast Rust ring buffer."}],
    temperature=0.6,
    max_tokens=512,
)
print(resp.choices[0].message.content)
```

### Native `1M` Context & Opt-In 27-Layer Vision Server Modes

```bash
# Native 1,048,576-token context server (auto-bounds to C=1 in 27.3 GiB VRAM, zero KV offload)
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
- `POST /v1/chat/completions` (JSON + SSE streaming, `<think>` → `reasoning_content`, `<tool_call>` → `tool_calls`, `stop` sequences, `X-Genesis-Priority: voice` preemption, base64/URL images with `--vision`)
- `POST /v1/completions`

---

## Verified Post-QA Performance (RTX 5090, 32 GiB GDDR7, Locked `600.00 W`)

All numbers below were measured on the final post-QA release build (`NVIDIA GeForce RTX 5090, 600.00 W, Driver 615.78.08`, `Layout B`, native `fp4_e4m3_block16` QSA KV, `4/6`-NVFP4 `98,304` hot-vocab DFlash 2). Full unedited benchmark logs are saved in [`benchmarks/bench_600w_qwen4_final.txt`](benchmarks/bench_600w_qwen4_final.txt).

### Single-Stream (`C = 1`) Speculative & Long-Context Decode

| Workload (`C = 1`, 256 tokens/domain) | Throughput | Mean `AL` | Notes |
|---|---:|---:|---|
| **Plain `W = 1` Graphed PDL Decode** (5-domain mean) | **`371.7 tok/s`** | `1.00` | `2.69 ms/tok`, `640` graph nodes |
| **DFlash 2 Thinking Greedy (`T = 0`)** (5-domain mean) | **`600.4 tok/s`** | `3.99` | Math **`761.2`** (`BIT-EXACT`), Struct **`735.5`**, Reasoning `543.8`, Code `512.3`, Prose `449.2` |
| **DFlash 2 Thinking Sampled (`T = 0.8, p = 0.95`)** | **`579.6 tok/s`** | `4.18` | Fixed pre-draw `W = 8` (`0.0000` TVD): Struct **`874.3`**, Math **`728.1`**, Reasoning `469.4`, Prose `431.0`, Code `395.0` |
| **DFlash 2 Direct / Non-Thinking Greedy (`T = 0`)** | **`513.2 tok/s`** | `3.35` | Math `678.7`, Code `589.3`, TechSynth `413.8`, Dialogue `371.1` |
| **DFlash 2 Direct Sampled (`T = 0.6, p = 0.95`)** | **`505.4 tok/s`** | `3.68` | Math `696.5`, Code `649.8`, Dialogue `341.6`, TechSynth `333.8` |
| **SGLang Cookbook `8K -> 1K`** (`8,192 -> 1,024`, Direct `T = 0`) | **`473.4 tok/s`** | `3.16` | `TTFT = 308.1 ms`, `TPOT = 2.11 ms/tok`, **`E2E = 414.7 tok/s`** |
| **Native `1M` Context (`1,048,000` tok) Plain `W = 1`** | **`271.4 tok/s`** | `1.00` | `3.684 ms/tok`, `QSA = 1.37 ms`, `100%` VRAM resident |
| **Native `1M` Context (`1,048,000` tok) Live DFlash 2** | **`495.1 tok/s`** | `5.27` | `verify = 9.53 ms`, `draft = 0.93 ms`, `27.30 GiB / 32 GiB` VRAM |
| **R8 Ultra-Wide Copy-Spec Whole-File Edit (`T = 0` / `T = 0.8`)** | **`1,375.9` / `1,348.7 tok/s`** | `12.75` | Zero-drift exact whole-file edit verification |

### Cold Prefill Throughput (`4K` to Native `1M`, `chunk_size = 4096`, `26.786 GiB / 32 GiB` VRAM)

| Prompt Length | Wall Time | Throughput | Top Stage Breakdown |
|---:|---:|---:|---|
| **`4,096` (`4K`)** | `132.04 ms` | **`31,020.2 tok/s`** | MoE `34.3`, GDN `28.7`, Dense `22.4`, HC `19.8`, QSA-FA `19.0`, Idx `3.3`, PLE `1.6` ms |
| **`32,768` (`32K`)** | `1.154 s` | **`28,389.5 tok/s`** | MoE `272.6`, QSA-FA `262.6`, GDN `226.7`, Dense `182.4`, HC `157.9`, Idx `36.1` ms |
| **`131,072` (`128K`)** | `4.870 s` | **`26,915.9 tok/s`** | QSA-FA `1.18s`, MoE `1.08s`, GDN `0.90s`, Dense `0.73s`, HC `0.63s`, Idx `0.28s` |
| **`1,048,576` (`1M`)** | `53.988 s` | **`19,422.5 tok/s`** | Deterministic tie-break Idx `17.10s`, QSA-FA `9.73s`, MoE `8.67s`, GDN `7.22s`, Dense `5.86s`, HC `5.09s` |

### High-Batch Saturated-Union Concurrency (`C = 8..64`, `ctx = 2048`, `steps = 48`)

| Concurrency `C` | Plain `W = 1` (`T = 0`) | DFlash 2 Greedy (`T = 0`) | DFlash 2 Sampled (`T = 0.8`, `0.0000`-TVD) | VRAM | Cross-Stream Isolation |
|---:|---:|---:|---:|---:|---|
| **`8`** | `507.3 tok/s` (`63.4/str`) | `1,093.5 tok/s` (`W = 6`, `136.7/str`) | `1,073.7 tok/s` (`W = 6`, `134.2/str`) | `20.82 GiB` | — |
| **`16`** | `955.5 tok/s` (`59.7/str`) | `2,028.4 tok/s` (`W = 6`, `126.8/str`) | `1,808.8 tok/s` (`W = 6`, `113.1/str`) | `21.67 GiB` | — |
| **`32`** | `1,754.1 tok/s` (`54.8/str`) | **`3,286.7 tok/s`** (`W = 6`, `102.7/str`) | **`2,806.5 tok/s`** (`W = 8`, `87.7/str`) | `23.38 GiB` | **`32/32` 100% BIT-EXACT vs `C = 1`** |
| **`64`** | **`2,947.7 tok/s`** (`46.1/str`) | **`4,879.4 tok/s`** (`W = 4`, `76.2/str`) | **`3,962.9 tok/s`** (`W = 6`, `61.9/str`) | **`26.31 GiB`** | **`64/64` 100% BIT-EXACT vs `C = 1`** |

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

## Reproducible Benchmark & Inspection CLI

```bash
# 100% checkpoint tensor coverage & VRAM layout audit
./target/release/genesis inspect "$GENESIS_QWEN4_MODEL_DIR" \
  --dflash2 "$GENESIS_QWEN4_DFLASH2_DIR"

# Single-stream DFlash 2 (Thinking, Direct, 8K->1K, & Native 1M Context)
./target/release/genesis bench --qwen4 --spec --drafter dflash2 --steps 256 --spec-1m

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

## Verification & Quality Gates

| Gate | Verified Result |
|---|---|
| **Register Spills (`nvcc -arch=sm_120a -Xptxas=-v`)** | **`441 / 441` kernels (`26 / 26` `.cu` files)**: `0` stack frame, `0` spill stores, `0` spill loads |
| **`compute-sanitizer` (`synccheck`, `memcheck`, `initcheck`, `racecheck`)** | **`29 / 29` runs clean** (`0` errors, `0` hazards), including full 40-layer `memcheck` on misaligned `max_seq_len = 4100` |
| **Pure-CPU Workspace Tests (`CUDA_VISIBLE_DEVICES="" cargo test`)** | **`63 / 63` PASS** (`0` CUDA init, `0` compiler warnings under `RUSTFLAGS="-D warnings"`) |
| **Exact `BlockVerify` TVD & Seed Determinism** | **`TVD = 2.214e-16`** (`< 1e-12`), **`64 / 64`** bit-exact seeds (`top_p = 0.95` & `top_p = 1.0`) |
| **Live Needle-in-a-Haystack Recall (`512` to `1,048,000` tokens)** | **`12 / 12` (`100%`)** exact recall up to native `1M` context |
| **Full 40-Layer BF16 Golden Parity (`Layout B`)** | `T = 1`: `100%` Top-1 (`KL = 0.0008..0.0047`); `T = 4096` sparse QSA: `100%` Top-1 |
| **Pre-Release 6-Model Adversarial QA Audit** | **`18 / 18` P0/P1 findings remediated & regression-tested** (see [`docs/PHASE6A-QA-REMEDIATION.md`](docs/PHASE6A-QA-REMEDIATION.md)) |

---

## Honest Scope & Precision Notes

1. **Distribution-Exact `BlockVerify` Reference:** GENESIS's `0.0000`-TVD speculative verification (`TVD = 2.214e-16` against exact enumeration; fixed pre-draw width for all `T > 0` sampling) is mathematically exact **relative to the configured target distribution** (`Layout B`: `MXFP8` dense projections + `MXFP8` `lm_head` + ModelOpt `NVFP4` routed experts + native `fp4_e4m3_block16` QSA KV). For tighter `lm_head` or dense fidelity, use `--layout b-strict` (`+0.95 GiB` BF16 `lm_head` top-8 rescore) or `--layout a` (BF16 dense).
2. **`C = 1 T = 0` Short-Context Tradeoff:** Some RTX 5090 engines post higher short-context `C = 1 T = 0` peaks (`693–784 tok/s`) by quantizing dense projections and `lm_head` down to `Q4_K`. GENESIS intentionally keeps the entire dense/HC/`lm_head` trunk in near-lossless `MXFP8` (`KL = 0.00001` vs BF16) while dominating plain `W = 1`, `1M` context, `4K–1M` prefill, sampled `0-TVD` DFlash 2, `R8` copy-spec, and `C = 32/64` batching.
3. **`Qwen4-27B` Dense Status:** `model_type: "qwen4"` (`Qwen4-27B` Dense) is schema-, inspection-, and VRAM-auto-bound-ready in `genesis-core` and `genesis-server`, and is **explicitly rejected at execution time** until official dense weights and dense-MLP execution kernels ship.
4. **Host-Pinned Memory:** Because `embed_tokens` and `ple_embedding.ngram_embedding` (`~20.0 GiB` combined) are pinned in host DDR5 RAM (`0 GiB` GPU VRAM), systems with `< 32 GiB` host RAM should verify OS `RLIMIT_MEMLOCK` limits before launch.

---

## Workspace Layout

- [`crates/genesis-core`](crates/genesis-core): Qwen 4 safetensors loader & 100% tensor audit, ModelOpt NVFP4 & MXFP8 quantizers, pinned Host-DDR5 PLE table & n-gram hashing, `Qwen4Tokenizer` + `<think>`/`<tool_call>` wire parser, `pos % 64` Radix prefix cache, domain-separated SplitMix64 RNG & exact `BlockVerify` math, Copy-Spec predictor.
- [`crates/genesis-cuda`](crates/genesis-cuda): Raw CUDA Driver API FFI, Blackwell `sm_120a` build pipeline & 26 zero-spill CUDA kernel modules (`441` kernels), `Qwen4Engine` (`C = 1` PDL graphs + `1M` prefill), `Qwen4BatchEngine` (`C = 1..64`), `Qwen4DFlash2Drafter` (`4/6`-NVFP4 + MXFP8 batched), lazy 27-layer `Qwen4VisionEncoder`.
- [`crates/genesis-server`](crates/genesis-server): Production Axum HTTP/SSE + `0600` UDS server, OpenAI wire protocol, dual-speed unified `Qwen4Scheduler` (`C = 1 <-> C = 2..64`, voice preemption, Radix prefix cache, lazy vision).
- [`crates/genesis-cli`](crates/genesis-cli): `genesis` CLI (`inspect`, `verify`, `bench`, `serve`).
- [`docs`](docs) & [`benchmarks/bench_600w_qwen4_final.txt`](benchmarks/bench_600w_qwen4_final.txt): Architecture & phase design specifications, QA remediation record, and locked `600.00 W` post-QA verification log.

---

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
