use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use genesis_core::copy_spec::{CopySpecConfig, CopySpecPredictor};
use genesis_core::spec_decode::{NucleusDist, SampleConfig, SpecTreePlan};
use genesis_core::{
    evaluate_parity_against_oracle, inspect_checkpoint, load_tokens_u32, KvDiffFile,
};
use genesis_cuda::{
    build_linear_ancestors, verify_rmsnorm_bf16, CudaContext, DFlash2Options, DensePrecision,
    ExpertPrecision, FlashAttnPrecision, Inkling2Engine, LmHeadPrecision, PrefillPipelineMode,
    TokenSlotDesc,
};
use genesis_server::{run_server_blocking, InferenceProfile, ServerConfig};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliLmHead {
    Bf16,
    Fp8,
    Mxfp8,
    Nvfp4,
}

impl From<CliLmHead> for LmHeadPrecision {
    fn from(v: CliLmHead) -> Self {
        match v {
            CliLmHead::Bf16 => LmHeadPrecision::Bf16,
            CliLmHead::Fp8 => LmHeadPrecision::Fp8,
            CliLmHead::Mxfp8 => LmHeadPrecision::Mxfp8,
            CliLmHead::Nvfp4 => LmHeadPrecision::Nvfp4,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliDense {
    Bf16,
    Fp8,
    Mxfp8,
    Nvfp4,
}

impl From<CliDense> for DensePrecision {
    fn from(v: CliDense) -> Self {
        match v {
            CliDense::Bf16 => DensePrecision::Bf16,
            CliDense::Fp8 => DensePrecision::Fp8,
            CliDense::Mxfp8 => DensePrecision::Mxfp8,
            CliDense::Nvfp4 => DensePrecision::Nvfp4,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum CliProfile {
    /// Strict native precision (default): FP8 dense, FP8 LM head, native MXFP8 L20..23 + NVFP4 L0..19, FP8 Global-8 KV.
    Strict,
    /// Opt-in FP4 speed profile: NVFP4 ALL 24 expert layers, NVFP4 LM head, NVFP4 DFlash 2 drafter, FP8 dense, strict FP8 Global-8 KV.
    Turbo,
}

impl From<CliProfile> for InferenceProfile {
    fn from(v: CliProfile) -> Self {
        match v {
            CliProfile::Strict => InferenceProfile::Strict,
            CliProfile::Turbo => InferenceProfile::Turbo,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum CliDraftWeights {
    Fp8,
    Nvfp4,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliFlashAttn {
    Mxfp8,
    Hybrid,
    Legacy,
}

impl From<CliFlashAttn> for Option<FlashAttnPrecision> {
    fn from(v: CliFlashAttn) -> Self {
        match v {
            CliFlashAttn::Mxfp8 => Some(FlashAttnPrecision::Mxfp8),
            CliFlashAttn::Hybrid => Some(FlashAttnPrecision::Fp8QkF16Pv),
            CliFlashAttn::Legacy => None,
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "genesis",
    version,
    about = "GENESIS (Qwen 4 Edition): Clean-sheet Rust + Blackwell sm_120a inference engine for Qwen4-35B-A3B"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Inspect a model or drafter checkpoint and verify 100% tensor coverage.
    Inspect {
        /// Path to checkpoint directory containing config.json and safetensors files.
        model_dir: PathBuf,
        /// Optional path to external DFlash 2 drafter checkpoint to audit alongside the target model.
        #[arg(long = "dflash2")]
        dflash2_dir: Option<PathBuf>,
        /// Also run full 4-bit per-row offset-scale audit across all 20 NVFP4 layers.
        #[arg(long, default_value_t = false)]
        audit_nvfp4_4bit: bool,
    },
    /// Verify SM120a CUDA device, kernels, or full 48-visit forward pass against BF16 oracle.
    Verify {
        /// Run Blackwell SM120a RMSNorm BF16 kernel verification (`--cuda-rmsnorm=false` to skip).
        #[arg(long, action = clap::ArgAction::Set, default_value_t = true)]
        cuda_rmsnorm: bool,
        /// Run full 48-visit parity verification against captured KVDIFF01 BF16 oracle files.
        #[arg(long, default_value_t = false)]
        parity: bool,
        /// Precision profile (`strict` default or opt-in `turbo` FP4 mode; overrides lm-head/experts when `turbo`).
        #[arg(long, value_enum, default_value_t = CliProfile::Strict)]
        profile: CliProfile,
        /// LM head precision (`bf16`, `fp8`, `mxfp8`, or `nvfp4`).
        #[arg(long, value_enum, default_value_t = CliLmHead::Fp8)]
        lm_head: CliLmHead,
        /// Dense attention projection precision (`bf16`, `fp8`, `mxfp8`, or `nvfp4`).
        #[arg(long, value_enum, default_value_t = CliDense::Fp8)]
        dense: CliDense,
        /// Path to Inkling 2 Mini checkpoint (for --parity; or set GENESIS_MODEL_DIR).
        #[arg(long, env = "GENESIS_MODEL_DIR", default_value = "./models/inkling-2-mini")]
        model_dir: PathBuf,
        /// Path to eval_32k.u32 token stream (for --parity; or set GENESIS_TOKENS_FILE).
        #[arg(long, env = "GENESIS_TOKENS_FILE", default_value = "./benchmarks/eval_32k.u32")]
        tokens_file: PathBuf,
        /// Directory containing bf16_t64.kvd, bf16_t1024.kvd, bf16_t9000.kvd (for --parity; or set GENESIS_ORACLE_DIR).
        #[arg(long, env = "GENESIS_ORACLE_DIR", default_value = "./benchmarks/oracle")]
        oracle_dir: PathBuf,
        /// Prefill chunk size (<= 1024).
        #[arg(long, default_value_t = 512)]
        chunk_size: usize,
        /// CUDA device ordinal.
        #[arg(long, default_value_t = 0)]
        device: i32,
        /// Report all cases without aborting on threshold failures (for precision audits).
        #[arg(long, default_value_t = false)]
        audit_only: bool,
        /// Prefill FlashAttention kernel mode (`mxfp8`, `hybrid`, or `legacy`).
        #[arg(long, value_enum, default_value_t = CliFlashAttn::Mxfp8)]
        flash_attn: CliFlashAttn,
        /// Also verify Wavefront-M4096 3-pass core pipeline on T=9000 against BF16 oracle.
        #[arg(long, default_value_t = false)]
        wavefront: bool,
    },
    /// Run decode/prefill/speculative performance benchmarks.
    Bench {
        /// Run Phase 2 steady-state decode benchmark (W=1,8,12,16 @ ctx=128 & 32768 + |union E|).
        #[arg(long, default_value_t = false)]
        decode: bool,
        /// Run Phase 3C 3-way prefill silicon shootout (T=4K, 32K, 128K).
        #[arg(long, default_value_t = false)]
        prefill: bool,
        /// Run Phase 3D speculative decoding benchmark (DFlash 2 greedy/sampled + Ultra-Wide Copy-Spec).
        #[arg(long, default_value_t = false)]
        spec: bool,
        /// Path to DFlash 2 drafter checkpoint (for --spec; or set GENESIS_DRAFTER_DIR).
        #[arg(long, env = "GENESIS_DRAFTER_DIR", default_value = "./models/dflash2")]
        dflash_dir: PathBuf,
        /// LM head precision (`bf16`, `fp8`, `mxfp8`, or `nvfp4`).
        #[arg(long, value_enum, default_value_t = CliLmHead::Fp8)]
        lm_head: CliLmHead,
        /// Dense attention projection precision (`bf16`, `fp8`, `mxfp8`, or `nvfp4`).
        #[arg(long, value_enum, default_value_t = CliDense::Fp8)]
        dense: CliDense,
        /// Path to Inkling 2 Mini checkpoint (or set GENESIS_MODEL_DIR).
        #[arg(long, env = "GENESIS_MODEL_DIR", default_value = "./models/inkling-2-mini")]
        model_dir: PathBuf,
        /// Path to eval_32k.u32 token stream (or set GENESIS_TOKENS_FILE).
        #[arg(long, env = "GENESIS_TOKENS_FILE", default_value = "./benchmarks/eval_32k.u32")]
        tokens_file: PathBuf,
        /// CUDA device ordinal.
        #[arg(long, default_value_t = 0)]
        device: i32,
        /// Number of timed steady-state steps per bucket.
        #[arg(long, default_value_t = 64)]
        steps: usize,
        /// Print per-component CUDA event breakdown for decode/prefill kernels.
        #[arg(long = "layer-profile", default_value_t = false)]
        layer_profile: bool,
        /// Target Qwen4-35B-A3B-NVFP4 engine (`bench --qwen4 --decode`).
        #[arg(long, default_value_t = false)]
        qwen4: bool,
        /// Qwen4 layout (`layout-b`, `layout-a`, `layout-b-strict`, `layout-b-bf16hc`).
        #[arg(long, default_value = "layout-b")]
        layout: String,
        /// Qwen4 QSA KV dtype (`fp4`, `fp8`, or `bf16`).
        #[arg(long = "kv-dtype", default_value = "fp4")]
        kv_dtype: String,
        /// Context length for Qwen4 decode benchmark.
        #[arg(long = "ctx-len", default_value_t = 4096)]
        ctx_len: usize,
        /// Prompt length for Qwen4 prefill benchmark (`0` runs full 4K/32K/128K/1M sweep).
        #[arg(long = "prompt-len", default_value_t = 0)]
        prompt_len: usize,
        /// Prefill chunk size for Qwen4 prefill/needle benchmarks (`2048` default).
        #[arg(long = "chunk-size", default_value_t = 2048)]
        chunk_size: usize,
        /// Run live 12/12 Needle-in-a-Haystack recall from 512 up to native 1,048,000 (~1M) tokens.
        #[arg(long = "needle-1m", default_value_t = false)]
        needle_1m: bool,
        /// Optional 1-based inclusive subset of needle cases (e.g. `1-9` or `10-12`); default runs all 12.
        #[arg(long = "needle-range")]
        needle_range: Option<String>,
        /// Drafter backend for `bench --qwen4 --spec`: `dflash2`, `auto` (DFlash2+Copy-Spec), `mtp`, `copy-spec`, or `all`.
        #[arg(long, default_value = "dflash2")]
        drafter: String,
        /// Hot-vocab draft `lm_head` size for Qwen4 DFlash 2 (`32768`, `49152`, `65536`, or `248320`).
        #[arg(long = "hot-vocab", default_value_t = 49_152)]
        hot_vocab: usize,
        /// Disable adaptive pre-draw lookahead width (force fixed W=8 for DFlash 2).
        #[arg(long = "fixed-width", default_value_t = false)]
        fixed_width: bool,
        /// Include native 1M (1,048,000) context W=1 + DFlash2 benchmark inside `bench --qwen4 --spec`.
        #[arg(long = "spec-1m", default_value_t = false)]
        spec_1m: bool,
        /// Run Phase 5A high-batch multi-stream C=1..64 Saturated-Union DFlash2 concurrency benchmark.
        #[arg(long, default_value_t = false)]
        conc: bool,
        /// Comma-separated concurrency levels for `bench --qwen4 --conc` (default: `1,8,16,32,64`).
        #[arg(long = "conc-levels", default_value = "1,8,16,32,64")]
        conc_levels: String,
        /// Per-stream prompt context length for `bench --qwen4 --conc` (default: `2048`).
        #[arg(long = "conc-ctx", default_value_t = 2048)]
        conc_ctx: usize,
        /// Optional fixed draft width `W` for `--conc` (`0` tests optimal W=4/6/8 at C=32/64, W=6/8 otherwise).
        #[arg(long = "conc-w", default_value_t = 0)]
        conc_w: usize,
    },
    /// Launch the production OpenAI-compatible HTTP/SSE + Unix-socket server.
    Serve {
        /// Path to main Inkling 2 Mini checkpoint (or set GENESIS_MODEL_DIR).
        #[arg(long = "model", alias = "model-dir", env = "GENESIS_MODEL_DIR", default_value = "./models/inkling-2-mini")]
        model_dir: PathBuf,
        /// Optional path to external DFlash 2 drafter checkpoint (or set GENESIS_DRAFTER_DIR).
        #[arg(long = "dflash2", alias = "drafter-dir", env = "GENESIS_DRAFTER_DIR")]
        drafter_dir: Option<PathBuf>,
        /// Optional path to LoRA adapter directory (loaded into Bank 1 with 0.34 us switching; or set GENESIS_ADAPTER_DIR).
        #[arg(long = "adapter", env = "GENESIS_ADAPTER_DIR")]
        adapter_dir: Option<PathBuf>,
        /// Served model name for base Bank 0.
        #[arg(long, default_value = "inkling-2-mini")]
        model_name: String,
        /// Served model name for Bank 1 LoRA adapter.
        #[arg(long, default_value = "inkling-2-mini-pi")]
        adapter_name: String,
        /// Host bind address.
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// TCP port (default 18080; never conflicts with production port 8000).
        #[arg(long, default_value_t = 18080)]
        port: u16,
        /// Optional Unix domain socket path.
        #[arg(long, alias = "uds")]
        unix_socket: Option<PathBuf>,
        /// Optional local directory root permitted for `file://` or local-path `image_url` inputs.
        #[arg(long = "image-root")]
        image_root: Option<PathBuf>,
        /// Maximum context length (tokens; defaults to 4096 for Qwen4 C=64, 458752 for Inkling2).
        #[arg(long = "max-context", alias = "max-seq-len")]
        max_context_len: Option<usize>,
        /// Maximum concurrent continuous-batching decode streams (C = 1..64; auto-bounded to fit <= 30.0 GiB VRAM).
        #[arg(long = "max-concurrent")]
        max_concurrent_streams: Option<usize>,
        /// Preemptible prefill micro-chunk size (tokens, aligned to 64; 2048 default for Qwen4).
        #[arg(long = "prefill-micro-chunk")]
        prefill_micro_chunk: Option<usize>,
        /// Force Qwen4 serving backend (auto-detected from config.json model_type == qwen4_moe | qwen4).
        #[arg(long, default_value_t = false)]
        qwen4: bool,
        /// Qwen4 weight layout (`b`, `b-strict`, or `a`).
        #[arg(long, default_value = "b")]
        layout: String,
        /// Qwen4 QSA KV cache dtype (`fp4`, `fp8`, or `bf16`).
        #[arg(long = "kv-dtype", default_value = "fp4")]
        kv_dtype: String,
        /// Qwen4 speculative drafter (`dflash2`, `auto`, `copy-spec`, `mtp`, or `none`).
        #[arg(long, default_value = "dflash2")]
        drafter: String,
        /// Qwen4 DFlash 2 hot-vocab size (`49152` default, exact target-identical MXFP8 QMMA.SF + 512-slot dynamic supplement).
        #[arg(long = "hot-vocab", default_value_t = 49_152)]
        hot_vocab: usize,
        /// Opt-in lazy 27-layer Qwen4 Vision encoder (0 B vision VRAM when omitted!).
        #[arg(long, default_value_t = false)]
        vision: bool,
        /// Host-DDR5 budget in MiB for Qwen4 `pos % 64` Radix prefix cache (default 2048 MiB).
        #[arg(long = "radix-cache-mib", default_value_t = 2048)]
        radix_cache_mib: usize,
        /// Precision profile (`strict` default zero-loss FP8, or opt-in `turbo` FP4 mode with strict FP8 Global-8 KV).
        #[arg(long, value_enum, default_value_t = CliProfile::Strict)]
        profile: CliProfile,
        /// DFlash 2 drafter layer weight precision (`nvfp4` default zero-target-loss, or `fp8`).
        #[arg(long = "draft-weights", value_enum, default_value_t = CliDraftWeights::Nvfp4)]
        draft_weights: CliDraftWeights,
        /// Place `embed_tokens` (~883 MiB BF16) in zero-copy device-mapped pinned DDR5 host memory,
        /// freeing ~0.86 GiB GDDR7 for 640K+ strict FP8 context capacity on 32 GiB GPUs.
        #[arg(long = "host-embed", env = "GENESIS_HOST_EMBED", default_value_t = false)]
        host_embed: bool,
        /// Allow binding the unauthenticated HTTP server to a non-loopback address (e.g. 0.0.0.0).
        #[arg(long = "allow-remote-unauth", default_value_t = false)]
        allow_remote_unauth: bool,
        /// CUDA device ordinal.
        #[arg(long, default_value_t = 0)]
        device: i32,
    },
}

#[allow(clippy::too_many_arguments)]
fn run_parity_suite(
    model_dir: &PathBuf,
    tokens_file: &PathBuf,
    oracle_dir: &PathBuf,
    chunk_size: usize,
    device: i32,
    lm_head: LmHeadPrecision,
    dense: DensePrecision,
    experts: ExpertPrecision,
    flash_attn: Option<FlashAttnPrecision>,
    wavefront: bool,
    audit_only: bool,
) -> Result<()> {
    let tokens_all = load_tokens_u32(tokens_file, Some(9000))
        .with_context(|| format!("failed to read {}", tokens_file.display()))?;
    let mut engine = Inkling2Engine::load_for_prefill_with_experts(
        model_dir,
        device,
        9088,
        chunk_size.max(64),
        if chunk_size > 4096 { 4 } else { 1 },
        false,
        lm_head,
        dense,
        experts,
    )?;
    engine.set_flash_attn_prefill(flash_attn);

    let is_turbo = experts == ExpertPrecision::Nvfp4All || lm_head == LmHeadPrecision::Nvfp4;
    let fast_kl_lim = if is_turbo { 0.025 } else { 0.006 };
    let fast_top1_lim = if is_turbo { 94.0 } else { 96.0 };
    let pref_kl_lim = if is_turbo { 0.025 } else { 0.012 };
    let pref_top1_lim = if is_turbo { 94.0 } else { 97.0 };
    let post_kl_lim = if is_turbo { 0.015 } else { 0.006 };
    let post_top1_lim = if is_turbo { 92.0 } else { 98.5 };

    // 1. Verify Phase 2 Fast Decode Path (W=1 and W=8) directly against BF16 T=64 oracle!
    let kvd64 = oracle_dir.join("bf16_t64.kvd");
    if !kvd64.exists() {
        bail!("missing required oracle file {}", kvd64.display());
    }
    let oracle64 = KvDiffFile::load(&kvd64)?;
    if oracle64.records.is_empty() {
        bail!("oracle file {} has 0 records", kvd64.display());
    }
    for &w in &[1usize, 8] {
        engine.reset_state()?;
        let t0 = Instant::now();
        let mut cand_map: HashMap<u32, Vec<f32>> = HashMap::new();
        let mut pos = 0usize;
        while pos < 64 {
            let end = (pos + w).min(64);
            let lps = engine.decode_step_fast_logprobs(&tokens_all[pos..end], 4, 2)?;
            for (i, lp) in lps.into_iter().enumerate() {
                cand_map.insert((pos + i) as u32, lp);
            }
            pos = end;
        }
        let elapsed = t0.elapsed().as_secs_f64();
        let metrics = evaluate_parity_against_oracle(&oracle64, &tokens_all[..64], &cand_map);
        let pass = metrics.is_valid_and_within(oracle64.records.len(), fast_kl_lim, fast_top1_lim);
        println!(
            "[T=64 FAST-DECODE W={w} ({lm_head:?}/{dense:?}/{experts:?})] {elapsed:.3}s | {metrics} -> {}",
            if pass { "PASS" } else { "FAIL" }
        );
        if !pass && !audit_only {
            bail!(
                "T=64 FAST-DECODE W={w} failed parity gate (KL<={fast_kl_lim}, top1>={fast_top1_lim}%): {metrics}"
            );
        }
    }

    let cases: &[(&str, &str, usize, usize, bool)] = &[
        ("T=64 decode (chunk=1, BF16-act + 4bit-NVFP4 + FP8-KV)", "bf16_t64.kvd", 64, 1, true),
        ("T=64 prefill (chunk=64, NVFP4-4/6 + 4bit-NVFP4 + FP8-KV)", "bf16_t64.kvd", 64, 64, false),
        ("T=1024 prefill (chunk=512, NVFP4-4/6 + 4bit-NVFP4 + FP8-KV)", "bf16_t1024.kvd", 1024, chunk_size, false),
        ("T=9000 prefill >8K (chunk=512, NVFP4-4/6 + 4bit-NVFP4 + FP8-KV)", "bf16_t9000.kvd", 9000, chunk_size, false),
    ];

    for &(label, kvd_name, n_toks, csize, bf16_act) in cases {
        let kvd_path = oracle_dir.join(kvd_name);
        if !kvd_path.exists() {
            bail!("missing required oracle file {} for {label}", kvd_path.display());
        }
        let oracle = KvDiffFile::load(&kvd_path)?;
        if oracle.records.is_empty() {
            bail!("oracle file {} has 0 records", kvd_path.display());
        }
        let sample_set: HashSet<u32> = oracle.records.iter().map(|r| r.pos).collect();

        engine.set_bf16_moe_act(bf16_act);
        engine.reset_state()?;
        let t0 = Instant::now();
        let mut cand_map: HashMap<u32, Vec<f32>> = HashMap::new();
        let mut pos = 0usize;
        while pos < n_toks {
            let end = (pos + csize).min(n_toks);
            let out = engine.forward_chunk_sampled(&tokens_all[pos..end], &sample_set)?;
            cand_map.extend(out);
            pos = end;
        }
        let elapsed = t0.elapsed().as_secs_f64();
        let metrics = evaluate_parity_against_oracle(&oracle, &tokens_all[..n_toks], &cand_map);
        let tok_s = n_toks as f64 / elapsed;
        let kl_limit = if bf16_act { fast_kl_lim } else { pref_kl_lim };
        let top1_limit = if bf16_act { fast_top1_lim } else { pref_top1_lim };
        let pass = metrics.is_valid_and_within(oracle.records.len(), kl_limit, top1_limit);
        println!(
            "[{label}] {elapsed:.3}s ({tok_s:.1} tok/s) | {metrics} -> {}",
            if pass { "PASS" } else { "FAIL" }
        );
        if !pass && !audit_only {
            bail!(
                "{label} failed parity gate (KL<={kl_limit}, top1>={top1_limit}%): {metrics}"
            );
        }

        if n_toks >= 9000 {
            let post_oracle = KvDiffFile {
                top_k: oracle.top_k,
                records: oracle.records.iter().filter(|r| r.pos >= 8192).cloned().collect(),
            };
            if post_oracle.records.is_empty() {
                bail!("bf16_t9000.kvd missing required pos >= 8192 records");
            }
            let post_m = evaluate_parity_against_oracle(&post_oracle, &tokens_all[..n_toks], &cand_map);
            let post_pass =
                post_m.is_valid_and_within(post_oracle.records.len(), post_kl_lim, post_top1_lim);
            println!(
                "    -> Post-8192 log_scaling slice (pos >= 8192): {post_m} -> {}",
                if post_pass { "PASS" } else { "FAIL" }
            );
            if !post_pass && !audit_only {
                bail!("post-8192 log_scaling parity check failed: {post_m}");
            }
        }
    }

    if wavefront {
        drop(engine);
        let kvd9000 = oracle_dir.join("bf16_t9000.kvd");
        if !kvd9000.exists() {
            bail!("missing required oracle file {} for --wavefront", kvd9000.display());
        }
        let oracle = KvDiffFile::load(&kvd9000)?;
        let sample_set: HashSet<u32> = oracle.records.iter().map(|r| r.pos).collect();
        let mut wf_eng = Inkling2Engine::load_for_prefill_with_experts(
            model_dir,
            device,
            9088,
            4096,
            4,
            true,
            lm_head,
            dense,
            experts,
        )?;
        wf_eng.set_flash_attn_prefill(flash_attn);
        let t0 = Instant::now();
        let cand_map = wf_eng.forward_wavefront4096_sampled(&tokens_all[..9000], &sample_set)?;
        let elapsed = t0.elapsed().as_secs_f64();
        let metrics = evaluate_parity_against_oracle(&oracle, &tokens_all[..9000], &cand_map);
        let tok_s = 9000.0 / elapsed;
        let pass = metrics.is_valid_and_within(oracle.records.len(), pref_kl_lim, pref_top1_lim);
        println!(
            "[T=9000 WAVEFRONT-M4096 >8K (3-Pass Coalesced, {experts:?})] {elapsed:.3}s ({tok_s:.1} tok/s) | {metrics} -> {}",
            if pass { "PASS" } else { "FAIL" }
        );
        if !pass && !audit_only {
            bail!("Wavefront-M4096 T=9000 parity check failed: {metrics}");
        }
        let post_oracle = KvDiffFile {
            top_k: oracle.top_k,
            records: oracle.records.iter().filter(|r| r.pos >= 8192).cloned().collect(),
        };
        let post_m = evaluate_parity_against_oracle(&post_oracle, &tokens_all[..9000], &cand_map);
        let post_pass =
            post_m.is_valid_and_within(post_oracle.records.len(), post_kl_lim, post_top1_lim);
        println!(
            "    -> Post-8192 log_scaling slice (pos >= 8192): {post_m} -> {}",
            if post_pass { "PASS" } else { "FAIL" }
        );
        if !post_pass && !audit_only {
            bail!("Wavefront-M4096 post-8192 log_scaling parity check failed: {post_m}");
        }
    }

    Ok(())
}

/// Exact model + KV traffic bytes read per decode step for bandwidth accounting.
fn estimate_step_bytes(
    lm_head: LmHeadPrecision,
    dense: DensePrecision,
    ctx_len: usize,
    mean_union_nvfp4: f64,
    mean_union_mxfp8: f64,
    _w: usize,
) -> f64 {
    // 48 visits dense projections: (wq 3072 + wk 1024 + wv 1024 + wo 3072 + gate 3072) * 2304 = 25,952,256 params/visit
    // All W in 1..=16 read dense weights ONCE per visit in our batch TC kernels.
    let dense_bytes_per_visit = match dense {
        DensePrecision::Bf16 => 25_952_256.0 * 2.0,
        DensePrecision::Fp8 => 25_952_256.0 + (3072.0 + 1024.0 + 1024.0 + 2304.0 + 3072.0) * 4.0,
        DensePrecision::Mxfp8 => 25_952_256.0 * (1.0 + 1.0 / 32.0),
        DensePrecision::Nvfp4 => {
            25_952_256.0 * (0.5 + 1.0 / 32.0) + (3072.0 + 1024.0 + 1024.0 + 2304.0 + 3072.0)
        }
    };
    let dense_total = 48.0 * dense_bytes_per_visit;
    // wr (384*2304) + sinks (24*2304*2) + router (128*2304*2) per visit + 24 core visits controllers (4*64*9216)
    let (wr_elem, ctrl_elem) = match dense {
        DensePrecision::Fp8 | DensePrecision::Nvfp4 => (1.0, 1.0),
        DensePrecision::Bf16 | DensePrecision::Mxfp8 => (2.0, 2.0),
    };
    let misc_total = 48.0 * (384.0 * 2304.0 * wr_elem + (24.0 + 128.0) * 2304.0 * 2.0)
        + 24.0 * (4.0 * 64.0 * 9216.0 * ctrl_elem);
    // NVFP4 MoE: 44 visits (L0..19 across 48 visits: 6 prelude + 3*12 core + 2 postlude L18..19 = 44 visits)
    let nvfp4_exp_bytes = 2304.0 * (1152.0 + 1.0 + 18.0 * 4.0) + 2304.0 * (576.0 + 1.0 + 9.0 * 4.0);
    let moe_nvfp4_total = 44.0 * mean_union_nvfp4 * nvfp4_exp_bytes;
    // MXFP8 MoE: 4 visits (L20..23)
    let mxfp8_exp_bytes = (2304.0 * 2304.0 + 2304.0 * 1152.0) * (1.0 + 1.0 / 32.0);
    let moe_mxfp8_total = 4.0 * mean_union_mxfp8 * mxfp8_exp_bytes;
    // LM Head [200058 x 2304] (read ONCE for W in 1..=16)
    let lm_bytes = match lm_head {
        LmHeadPrecision::Bf16 => 200_058.0 * 2304.0 * 2.0,
        LmHeadPrecision::Fp8 => 200_058.0 * (2304.0 + 4.0),
        LmHeadPrecision::Mxfp8 => 200_058.0 * 2304.0 * (1.0 + 1.0 / 32.0),
        LmHeadPrecision::Nvfp4 => 200_058.0 * (1152.0 + 1.0 + 18.0 * 4.0),
    };
    // KV reads: 8 global visits * ctx * 8 * 128 * 2 + 40 swa visits * min(ctx, 1024) * 8 * 128 * 2
    let kv_global = 8.0 * (ctx_len as f64) * 8.0 * 128.0 * 2.0;
    let kv_swa = 40.0 * (ctx_len.min(1024) as f64) * 8.0 * 128.0 * 2.0;

    dense_total + misc_total + moe_nvfp4_total + moe_mxfp8_total + lm_bytes + kv_global + kv_swa
}

fn run_decode_bench(
    model_dir: &PathBuf,
    tokens_file: &PathBuf,
    device: i32,
    lm_head: LmHeadPrecision,
    dense: DensePrecision,
    steps: usize,
    profile: bool,
) -> Result<()> {
    let tokens_all = load_tokens_u32(tokens_file, Some(256))
        .with_context(|| format!("failed to read {}", tokens_file.display()))?;

    // Max seq 33792 covers ctx=32768 + benchmark steps; max_chunk=16 keeps arena lean for decode!
    let mut engine = Inkling2Engine::load_with_options(
        model_dir,
        device,
        33_792,
        16,
        lm_head,
        dense,
    )?;

    let (eng_gib, dev_used_gib, dev_tot_gib) = engine.vram_stats()?;
    println!(
        "\n=== Inkling-Genesis Phase 2 Decode Benchmark (lm_head={lm_head:?}, dense={dense:?}) ==="
    );
    println!(
        "VRAM Footprint: Engine Allocated = {eng_gib:.2} GiB | Total Device Used = {dev_used_gib:.2}/{dev_tot_gib:.2} GiB"
    );

    if profile {
        // Warm up GPU clocks first so ctx=128 breakdown is measured at full boost clock!
        engine.reset_state()?;
        engine.seed_synthetic_context(128)?;
        engine.ensure_decode_graph(1, 1, 1, true)?;
        engine.prepare_decode_ctrl(&tokens_all[0..1], 16)?;
        for _ in 0..16 {
            engine.launch_decode_graph(1, 1, 1, true)?;
        }
        let _ = engine.sync_and_read_ctrl()?;

        // Compare plain graph vs IF-guarded graph AND PDL ON vs PDL OFF at ctx=128 W=1
        for &(label, use_if, pdl) in &[
            ("IF-guarded Graph (PDL ON) ", true, true),
            ("Plain Graph      (PDL ON) ", false, true),
            ("IF-guarded Graph (PDL OFF)", true, false),
        ] {
            genesis_cuda::set_pdl_enabled(pdl);
            engine.clear_decode_graphs();
            engine.seed_synthetic_context(128)?;
            engine.ensure_decode_graph(1, 1, 1, use_if)?;
            engine.prepare_decode_ctrl(&tokens_all[0..1], 64)?;
            let t0 = Instant::now();
            for _ in 0..64 {
                engine.launch_decode_graph(1, 1, 1, use_if)?;
            }
            let ctrl = engine.sync_and_read_ctrl()?;
            let ms = t0.elapsed().as_secs_f64() * 1e3 / ctrl.steps_done.max(1) as f64;
            println!("  [Graph Compare ctx=128 W=1] {label}: {ms:.3} ms/step ({:.1} tok/s)", 1000.0 / ms);
        }
        genesis_cuda::set_pdl_enabled(true);
        engine.clear_decode_graphs();

        engine.profile_decode_w1(128, 1, 1)?;
        engine.profile_decode_batch(&tokens_all[64..72], 128, 1, 1)?;
        engine.profile_decode_batch(&tokens_all[64..76], 128, 1, 1)?;
        engine.profile_decode_w1(32_768, 32, 16)?;
        return Ok(());
    }

    // 1. Measure real per-visit active expert union counts |union E| on real tokens from eval_32k.u32!
    println!("\n--- Real Active Expert Union Counts |union E| (48 visits, eval_32k.u32) ---");
    let mut mean_union_nvfp4_map: HashMap<usize, f64> = HashMap::new();
    let mut mean_union_mxfp8_map: HashMap<usize, f64> = HashMap::new();
    for &w in &[1usize, 8, 12, 16] {
        engine.reset_state()?;
        // Prime 64 real tokens first via fast decode chunks of 16
        for c in 0..4 {
            let _ = engine.decode_step_fast_logprobs(&tokens_all[c * 16..(c + 1) * 16], 4, 2)?;
        }
        let unions = engine.measure_active_expert_unions(&tokens_all[64..64 + w])?;
        let min_u = *unions.iter().min().unwrap();
        let max_u = *unions.iter().max().unwrap();
        let mean_all = unions.iter().sum::<usize>() as f64 / 48.0;
        let mean_nv = unions[..44].iter().sum::<usize>() as f64 / 44.0;
        let mean_mx = unions[44..48].iter().sum::<usize>() as f64 / 4.0;
        mean_union_nvfp4_map.insert(w, mean_nv);
        mean_union_mxfp8_map.insert(w, mean_mx);
        println!(
            "  W={w:2}: mean |union E| = {mean_all:5.2} (NVFP4 L0..19: {mean_nv:5.2}, MXFP8 L20..23: {mean_mx:5.2}) | min={min_u:2}, max={max_u:2}, dedup savings={:.1}%",
            100.0 * (1.0 - mean_all / (w * 8) as f64)
        );
    }

    // 2. Verify CUDA 12.4+ Conditional IF Guard early-stop on the full 48-visit model!
    {
        engine.reset_state()?;
        engine.seed_synthetic_context(128)?;
        engine.ensure_decode_graph(1, 4, 2, true)?;
        engine.prepare_decode_ctrl(&[tokens_all[128]], 4)?;
        // Pre-enqueue 8 step graphs with ZERO host sync; must cleanly stop after 4!
        for _ in 0..8 {
            engine.launch_decode_graph(1, 4, 2, true)?;
        }
        let ctrl = engine.sync_and_read_ctrl()?;
        if ctrl.steps_done != 4 || ctrl.active != 0 || ctrl.seq_len != 132 {
            bail!("Full-model IF guard verification failed: {:?}", ctrl);
        }
        println!(
            "\n[OK] Full 48-visit CUDA IF GuardedStepGraph: 8 pre-enqueued launches cleanly halted at steps_done={} (seq_len={}, active={}, last_tok={})",
            ctrl.steps_done, ctrl.seq_len, ctrl.active, ctrl.last_token_id
        );
    }

    // 3. Steady-State Bucketed IF-Guarded CUDA Graph Decode Benchmarks (ctx=128 & ctx=32768)
    println!("\n--- Steady-State IF-Guarded CUDA Graph Decode (PDL enabled, 0 host syncs) ---");
    println!(
        "{:<8} {:<5} {:<8} {:>6} {:>10} {:>11} {:>11} {:>10}",
        "Context", "W", "Splits", "Nodes", "ms/step", "tok/s", "step GB/s", "BW %"
    );
    for &(ctx_len, g_splits, s_splits) in &[(0usize, 1usize, 1usize), (128usize, 1usize, 1usize), (32_768, 32, 16)] {
        let ws: &[usize] = if ctx_len == 0 { &[1] } else { &[1, 8, 12, 16] };
        for &w in ws {
            let n_steps = if w == 1 { steps } else { (steps / 2).max(16) };
            engine.reset_state()?;
            engine.seed_synthetic_context(ctx_len)?;
            engine.ensure_decode_graph(w, g_splits, s_splits, true)?;

            // Warmup 8 steps
            engine.prepare_decode_ctrl(&tokens_all[0..w], 8)?;
            for _ in 0..8 {
                engine.launch_decode_graph(w, g_splits, s_splits, true)?;
            }
            let _ = engine.sync_and_read_ctrl()?;

            // Reset ctx to exact target_ctx and time n_steps back-to-back with ZERO host sync!
            engine.seed_synthetic_context(ctx_len)?;
            engine.prepare_decode_ctrl(&tokens_all[0..w], n_steps)?;
            let t0 = Instant::now();
            for _ in 0..n_steps {
                engine.launch_decode_graph(w, g_splits, s_splits, true)?;
            }
            let ctrl = engine.sync_and_read_ctrl()?;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
            let actual_steps = ctrl.steps_done.max(1) as usize;
            let ms_per_step = elapsed_ms / actual_steps as f64;
            let tok_s = (actual_steps * w) as f64 / (elapsed_ms * 1e-3);

            let step_bytes = estimate_step_bytes(
                lm_head,
                dense,
                ctx_len,
                mean_union_nvfp4_map[&w],
                mean_union_mxfp8_map[&w],
                w,
            );
            let gbps = step_bytes / (ms_per_step * 1e6);
            let bw_pct = 100.0 * gbps / 1792.0;
            let nodes = engine.decode_graph_node_count(w, g_splits, s_splits, true).unwrap_or(0);
            println!(
                "ctx={:<4} W={:<3} G{:02}/S{:02} {:>6} {:>8.3} ms {:>9.1}/s {:>8.1} GB/s {:>8.1}%",
                ctx_len, w, g_splits, s_splits, nodes, ms_per_step, tok_s, gbps, bw_pct
            );
        }
    }

    Ok(())
}

fn run_prefill_bench(
    model_dir: &PathBuf,
    tokens_file: &PathBuf,
    device: i32,
    lm_head: LmHeadPrecision,
    dense: DensePrecision,
    profile: bool,
) -> Result<()> {
    let base_tokens = load_tokens_u32(tokens_file, Some(32_768))
        .with_context(|| format!("failed to read {}", tokens_file.display()))?;
    let mut tokens_128k = Vec::with_capacity(131_072);
    while tokens_128k.len() < 131_072 {
        let rem = 131_072 - tokens_128k.len();
        tokens_128k.extend_from_slice(&base_tokens[..rem.min(base_tokens.len())]);
    }

    if profile {
        let mut engine = Inkling2Engine::load_for_prefill(
            model_dir, device, 16_384, 8_192, 1, false, lm_head, dense,
        )?;
        engine.set_flash_attn_prefill(Some(FlashAttnPrecision::Mxfp8));
        // Warmup
        let _ = engine.benchmark_prefill(&tokens_128k[..4096], PrefillPipelineMode::LayerMajor8KFull)?;
        engine.profile_prefill_chunk(&tokens_128k[..4096])?;
        engine.profile_prefill_chunk(&tokens_128k[..8192])?;
        return Ok(());
    }

    println!("\n==========================================================================================================");
    println!(" Inkling-Genesis Phase 3C — 3-Way Prefill Pipeline Silicon Shootout (RTX 5090 450 W, lm_head={lm_head:?}, dense={dense:?})");
    println!("==========================================================================================================");

    let modes = [
        PrefillPipelineMode::LayerMajor8KSubtiled,
        PrefillPipelineMode::LayerMajor8KFull,
        PrefillPipelineMode::LayerMajor16K,
        PrefillPipelineMode::Wavefront4096,
    ];
    let lengths = [4_096usize, 32_768usize, 131_072usize];
    let mut all_results = Vec::new();

    for mode in modes {
        println!("\n--- Loading Engine for {} ---", mode.label());
        let mut engine = Inkling2Engine::load_for_prefill(
            model_dir,
            device,
            131_072,
            mode.chunk_size(),
            mode.moe_subtile_batches(),
            mode.is_wavefront(),
            lm_head,
            dense,
        )?;
        engine.set_flash_attn_prefill(Some(FlashAttnPrecision::Mxfp8));

        // Warm up GPU clocks & caches with 1 x 4K prefill
        let _ = engine.benchmark_prefill(&tokens_128k[..4096], mode)?;

        for &len in &lengths {
            let res = engine.benchmark_prefill(&tokens_128k[..len], mode)?;
            println!(
                "  {:<26} | T={:>6} | {:>6.3} s | {:>8.0} tok/s | max_preempt={:>6.2} ms | VRAM eng={:.2} GiB (dev={:.2} GiB)",
                mode.label(),
                res.num_tokens,
                res.elapsed_s,
                res.tok_per_s,
                res.max_preempt_ms,
                res.engine_vram_gib,
                res.device_used_gib,
            );
            all_results.push(res);
        }
        drop(engine);
    }

    println!("\n==========================================================================================================");
    println!(" Phase 3C Summary Table (RTX 5090 @ 450 W, MXFP8 FlashAttn + TMA Dense + TMA MoE)");
    println!("==========================================================================================================");
    println!(
        "{:<26} | {:>13} | {:>13} | {:>16} | {:>12} | {:>10}",
        "Pipeline Mode", "4K (tok/s)", "32K (tok/s)", "128K (s / tok/s)", "MaxPreempt", "Eng VRAM"
    );
    println!("{}", "-".repeat(106));
    for mode in modes {
        let r4 = all_results.iter().find(|r| r.mode == mode && r.num_tokens == 4096).unwrap();
        let r32 = all_results.iter().find(|r| r.mode == mode && r.num_tokens == 32768).unwrap();
        let r128 = all_results.iter().find(|r| r.mode == mode && r.num_tokens == 131072).unwrap();
        println!(
            "{:<26} | {:>8.0} tok/s | {:>8.0} tok/s | {:>5.3}s ({:>6.0}/s) | {:>9.2} ms | {:>7.2} GiB",
            mode.label(),
            r4.tok_per_s,
            r32.tok_per_s,
            r128.elapsed_s,
            r128.tok_per_s,
            r128.max_preempt_ms,
            r128.engine_vram_gib,
        );
    }
    Ok(())
}

fn argmax_f32(v: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best_i = i;
        }
    }
    best_i as u32
}

fn make_linear_slots(tokens: &[u32], seq_len: usize) -> Vec<TokenSlotDesc> {
    let w = tokens.len();
    let anc = build_linear_ancestors(w, seq_len);
    (0..w)
        .map(|u| TokenSlotDesc {
            token_id: tokens[u],
            position: (seq_len + u) as i32,
            anc1: anc[u * 3],
            anc2: anc[u * 3 + 1],
            anc3: anc[u * 3 + 2],
            stream_id: 0,
            parent_slot: if u == 0 { -1 } else { (u - 1) as i32 },
            pass: 0,
        })
        .collect()
}

fn slots_from_tree(plan: &SpecTreePlan, base_pos: usize) -> Vec<TokenSlotDesc> {
    plan.tokens
        .iter()
        .enumerate()
        .map(|(i, &tok)| {
            let mut anc = [-1i32; 3];
            let mut cur = i as i32;
            let mut hist_off = 0usize;
            for a in &mut anc {
                if cur >= 0 && plan.parent_slots[cur as usize] >= 0 {
                    cur = plan.parent_slots[cur as usize];
                    *a = cur;
                } else {
                    cur = -1;
                    hist_off += 1;
                    *a = if hist_off <= base_pos { -1 - (hist_off as i32) } else { -1 };
                }
            }
            TokenSlotDesc {
                token_id: tok,
                position: (base_pos + plan.depths[i]) as i32,
                anc1: anc[0],
                anc2: anc[1],
                anc3: anc[2],
                stream_id: 0,
                parent_slot: plan.parent_slots[i],
                pass: 0,
            }
        })
        .collect()
}

fn bench_dflash2_greedy_case(
    eng: &mut Inkling2Engine,
    prompt: &[u32],
    max_new: usize,
    b: usize,
    enable_copy_spec: bool,
) -> Result<(f64, f64, f64, usize, usize, usize)> {
    eng.reset_state()?;
    let l0 = eng.prefill_prompt_logits(prompt)?;
    let mut next_tok = argmax_f32(&l0);
    let mut gen = vec![next_tok];
    let mut pred = CopySpecPredictor::new(prompt, CopySpecConfig::default(), None);
    pred.observe_committed_tokens(&[next_tok]);

    let mut df_rounds = 0usize;
    let mut wide_rounds = 0usize;
    let mut wide_acc = 0usize;
    let t0 = Instant::now();
    while gen.len() < max_new {
        let rem = max_new - gen.len();
        if enable_copy_spec && rem >= 16 {
            if let Some(prop) = pred.propose_wide(next_tok, rem + 1) {
                wide_rounds += 1;
                let (acc, bonus) = eng.verify_wide_copy_spec(&prop.tokens)?;
                wide_acc += acc;
                pred.report_wide_result(&prop, acc, bonus);
                for &tok in &prop.tokens[1..acc] {
                    if gen.len() < max_new {
                        gen.push(tok);
                    }
                }
                if gen.len() < max_new {
                    gen.push(bonus);
                }
                next_tok = bonus;
                continue;
            }
        }
        df_rounds += 1;
        let draft = eng.draft_dflash2_greedy(next_tok, b)?;
        let slots = make_linear_slots(&draft, eng.seq_len());
        let preds = eng.verify_spec_batch_greedy(&slots, None)?;
        let mut acc = 1usize;
        let mut bonus = preds[0];
        for i in 0..(b - 1) {
            if preds[i] == draft[i + 1] {
                acc += 1;
                if i + 1 == b - 1 {
                    bonus = preds[b - 1];
                }
            } else {
                bonus = preds[i];
                break;
            }
        }
        let acc_slots: Vec<usize> = (0..acc).collect();
        eng.commit_spec_accepted(&acc_slots, true)?;
        let mut newly = Vec::with_capacity(acc);
        for &tok in &draft[1..acc] {
            if gen.len() < max_new {
                gen.push(tok);
                newly.push(tok);
            }
        }
        if gen.len() < max_new {
            gen.push(bonus);
            newly.push(bonus);
        }
        pred.observe_committed_tokens(&newly);
        next_tok = bonus;
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let n_emit = (gen.len().saturating_sub(1)) as f64;
    let tps = n_emit * 1000.0 / ms;
    let tau = n_emit / (df_rounds + wide_rounds).max(1) as f64;
    Ok((ms, tps, tau, df_rounds, wide_rounds, wide_acc))
}

fn bench_dflash2_sampled_crn(
    eng: &mut Inkling2Engine,
    prompt: &[u32],
    max_new: usize,
    b: usize,
    cfg: SampleConfig,
    tree_h_thresh: Option<f32>,
) -> Result<(f64, f64, f64, usize)> {
    eng.reset_state()?;
    let l0 = eng.prefill_prompt_logits(prompt)?;
    let p0 = NucleusDist::from_logits(&l0, cfg.temperature, cfg.top_p);
    let mut cur = p0.sample_gumbel_max(cfg.seed, prompt.len() - 1);
    let mut gen = vec![cur];
    let mut rounds = 0usize;
    let mut alt_wins = 0usize;

    let t0 = Instant::now();
    while gen.len() < max_new {
        rounds += 1;
        let base_pos = eng.seq_len();
        let draft_out = eng.draft_dflash2_block(cur, b)?;
        let mut primary = vec![cur];
        let mut split_info: Option<(usize, u32)> = None;
        let mut prev_tok = cur;
        for i in 0..(b - 1) {
            let scores = eng.dflash2().unwrap().score_candidates_given_prev(&draft_out, i, prev_tok);
            let q = NucleusDist::from_candidates(&draft_out.cand_ids[i], &scores, cfg.temperature, 0.99);
            let (top1, top2_opt) = q.sample_gumbel_top2(cfg.seed, base_pos + i);
            if split_info.is_none() {
                if let Some(ht) = tree_h_thresh {
                    if q.raw_entropy > ht {
                        if let Some(alt) = top2_opt {
                            if alt != top1 {
                                split_info = Some((i, alt));
                            }
                        }
                    }
                }
            }
            primary.push(top1);
            prev_tok = top1;
        }
        let plan = if let Some((sp, alt0)) = split_info {
            let max_alt = (16usize.saturating_sub(b)).min(b - 1 - sp);
            if max_alt >= 1 {
                let mut alt = vec![alt0];
                let mut aprev = alt0;
                for j in 1..max_alt {
                    let i = sp + j;
                    let scores = eng.dflash2().unwrap().score_candidates_given_prev(&draft_out, i, aprev);
                    let q = NucleusDist::from_candidates(&draft_out.cand_ids[i], &scores, cfg.temperature, 0.99);
                    let tok = q.sample_gumbel_max(cfg.seed, base_pos + i);
                    alt.push(tok);
                    aprev = tok;
                }
                SpecTreePlan::two_branch(&primary, sp, &alt)
            } else {
                SpecTreePlan::linear(&primary)
            }
        } else {
            SpecTreePlan::linear(&primary)
        };
        let slots = slots_from_tree(&plan, base_pos);
        let mask = if plan.is_linear() { None } else { Some(plan.tree_mask.as_slice()) };
        let winners = eng.verify_spec_batch_gumbel_gpu(&slots, mask, cfg)?;
        let (acc_slots, emitted, bonus) = plan.verify_gumbel_from_winners(&winners);
        if acc_slots.iter().any(|&s| s >= b) {
            alt_wins += 1;
        }
        eng.commit_spec_accepted(&acc_slots, true)?;
        for tok in emitted {
            if gen.len() < max_new {
                gen.push(tok);
            }
        }
        if gen.len() < max_new {
            gen.push(bonus);
        }
        cur = bonus;
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let n_emit = (gen.len().saturating_sub(1)) as f64;
    Ok((ms, n_emit * 1000.0 / ms, n_emit / rounds.max(1) as f64, alt_wins))
}

fn run_spec_bench(
    model_dir: &PathBuf,
    dflash_dir: &PathBuf,
    tokens_file: &PathBuf,
    device: i32,
    lm_head_prec: LmHeadPrecision,
    dense_prec: DensePrecision,
) -> Result<()> {
    let all_toks = load_tokens_u32(tokens_file, Some(8192))
        .with_context(|| format!("failed to load tokens from {}", tokens_file.display()))?;

    let mut eng = Inkling2Engine::load_with_options(
        model_dir,
        device,
        8192,
        2048,
        lm_head_prec,
        dense_prec,
    )?;
    eng.attach_dflash2(dflash_dir)?;
    eng.set_dflash_tap_mode(4);
    eng.dflash2_mut().unwrap().opts = DFlash2Options::default();

    println!("\n=== Milestone 3F Speculative Decoding Benchmark (lm_head={lm_head_prec:?}, dense={dense_prec:?}) ===");

    // 1. Diverse-token W=8/12/16 decode
    for &w in &[8usize, 12, 16] {
        let (ms, tps, ue) = eng.bench_decode_diverse(&all_toks[256..], 128, w, 32)?;
        println!("  [Diverse Decode ctx=128 W={w:2}] {ms:6.3} ms/step ({tps:6.1} raw tok/s, |union E|={ue:.1})");
    }

    // 2. Isolated DFlash 2 drafter timing: RowFP8 vs NVFP4 drafter LM head (B=8/12/16)
    for &(lm_label, use_nvfp4) in &[("RowFP8", false), ("NVFP4 ", true)] {
        eng.dflash2_mut().unwrap().opts.use_nvfp4_lm_head = use_nvfp4;
        for &b in &[8usize, 12, 16] {
            let (d_ms, t_ms) = eng.bench_dflash2_isolated(b, 6, 32)?;
            println!(
                "  [DFlash2 Isolated {lm_label} B={b:2}] draft={d_ms:.3} ms/blk | taps(k=6)={t_ms:.3} ms | total={:.3} ms",
                d_ms + t_ms,
            );
        }
    }

    // 3. Code / Reasoning / Prose Greedy Shootout: RowFP8 vs NVFP4 drafter LM head & B = 8 vs 12 vs 16
    let code_prompt: [u32; 26] = [
        3711, 149878, 154603, 179358, 150131, 149882, 151077, 154767, 151306, 149894, 149878,
        158099, 163460, 149879, 149900, 68341, 150473, 11, 150735, 150819, 152408, 13, 68014,
        68790, 4802, 198,
    ];
    let reasoning_prompt = &all_toks[512..640];
    let prose_prompt = &all_toks[1024..1152];

    // Quick A/B of RowFP8 vs NVFP4 drafter LM head on Code Greedy B=8!
    for &(lm_label, use_nvfp4) in &[("RowFP8", false), ("NVFP4 ", true)] {
        eng.dflash2_mut().unwrap().opts.use_nvfp4_lm_head = use_nvfp4;
        let _ = bench_dflash2_greedy_case(&mut eng, &code_prompt, 32, 8, false)?;
        let (ms, tps, tau, df_r, _, _) = bench_dflash2_greedy_case(&mut eng, &code_prompt, 256, 8, false)?;
        println!("  [Drafter LM A/B {lm_label} B=8 Code] {ms:7.1} ms | {tps:6.1} tok/s | tau={tau:.2} ({df_r} rds)");
    }
    eng.dflash2_mut().unwrap().opts.use_nvfp4_lm_head = true;

    for &b in &[8usize, 12, 16] {
        // Warmup DFlash 2 + target graphs for B
        let _ = bench_dflash2_greedy_case(&mut eng, &code_prompt, 32, b, false)?;
        for &(label, prompt) in &[
            ("Code Greedy (256 tok)", code_prompt.as_slice()),
            ("Reasoning Greedy (256 tok)", reasoning_prompt),
            ("Prose Greedy (256 tok)", prose_prompt),
        ] {
            let (ms, tps, tau, df_r, _, _) = bench_dflash2_greedy_case(&mut eng, prompt, 256, b, false)?;
            println!("  [DFlash2 B={b:2} {label:26}] {ms:7.1} ms | {tps:6.1} tok/s | tau={tau:.2} ({df_r} rds)");
        }
    }

    // 4. Sampled T=0.8 top_p=0.95 (GPU Gumbel-Max CRN inside CUDA Graphs: linear B=8/12/16 + 2-branch tree!)
    let scfg = SampleConfig { temperature: 0.8, top_p: 0.95, seed: 0x2026_1201_CAFE_BEEF };
    for &b in &[8usize, 12, 16] {
        // Warmup GPU Gumbel-Max graph
        let _ = bench_dflash2_sampled_crn(&mut eng, &code_prompt, 32, b, scfg, None)?;
        let (ms_lin, tps_lin, tau_lin, _) = bench_dflash2_sampled_crn(&mut eng, &code_prompt, 192, b, scfg, None)?;
        println!("  [Sampled T=0.8 GPU-CRN-Lin B={b:2}        ] {ms_lin:7.1} ms | {tps_lin:6.1} tok/s | tau={tau_lin:.2}");
    }
    let _ = bench_dflash2_sampled_crn(&mut eng, &code_prompt, 32, 8, scfg, Some(0.6))?;
    let (ms_tr, tps_tr, tau_tr, aw) = bench_dflash2_sampled_crn(&mut eng, &code_prompt, 192, 8, scfg, Some(0.6))?;
    println!("  [Sampled T=0.8 GPU-CRN-Tree2 B=8 H>0.6 ] {ms_tr:7.1} ms | {tps_tr:6.1} tok/s | tau={tau_tr:.2} (alt_wins={aw})");

    // 5. R8-Style Single-Edit 3.1K Rewrite (DFlash 2 + Ultra-Wide Copy-Spec W=512..2048!)
    let span = 3200usize;
    let body = &all_toks[256..256 + span];
    let mut r8_prompt = Vec::with_capacity(span + 64);
    r8_prompt.extend_from_slice(body);
    r8_prompt.extend_from_slice(&[198, 198]);
    r8_prompt.extend_from_slice(&body[..32]);
    let (ms_r8, tps_r8, tau_r8, df_r8, wide_r8, wide_acc8) =
        bench_dflash2_greedy_case(&mut eng, &r8_prompt, 3100, 8, true)?;
    println!(
        "  [R8-Style Copy-Spec (3,100 tok)        ] {ms_r8:7.1} ms ({:.3} s) | {tps_r8:6.1} tok/s | tau={tau_r8:.1} (df={df_r8}, wide={wide_r8}, wide_acc={wide_acc8})",
        ms_r8 / 1000.0,
    );

    Ok(())
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    match cli.command {
        Commands::Inspect {
            model_dir,
            dflash2_dir,
            audit_nvfp4_4bit,
        } => {
            let report = inspect_checkpoint(&model_dir)
                .with_context(|| format!("failed to inspect {}", model_dir.display()))?;
            println!("{report}");
            if !report.is_clean() {
                bail!("checkpoint schema verification failed");
            }
            if let Some(df_dir) = dflash2_dir {
                let df_report = inspect_checkpoint(&df_dir)
                    .with_context(|| format!("failed to inspect {}", df_dir.display()))?;
                println!("{df_report}");
                if !df_report.is_clean() {
                    bail!("DFlash 2 checkpoint schema verification failed");
                }
                if let Some(b) = &report.qwen4_budgets {
                    let df_bytes = df_report.total_tensor_bytes();
                    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
                    const USABLE: f64 = 30.80 * GIB;
                    let tot_b = b.layout_b_core_bytes() + df_bytes;
                    let tot_bs = b.layout_b_strict_core_bytes() + df_bytes;
                    println!(
                        "Combined Qwen4 + DFlash 2 ({}):\n  Layout B + DFlash2-BF16:        {:.3} GiB (free {:.2} GiB)\n  Layout B-Strict + DFlash2-BF16: {:.3} GiB (free {:.2} GiB)",
                        genesis_core::format_bytes(df_bytes),
                        tot_b as f64 / GIB,
                        (USABLE - tot_b as f64) / GIB,
                        tot_bs as f64 / GIB,
                        (USABLE - tot_bs as f64) / GIB,
                    );
                }
            }
            if audit_nvfp4_4bit {
                let store = genesis_core::SafetensorsStore::open_from_dir(&model_dir)?;
                let audit = genesis_core::audit_nvfp4_scales_4bit(&store, 20)?;
                println!("{audit}");
            }
            Ok(())
        }
        Commands::Verify {
            cuda_rmsnorm,
            parity,
            profile,
            lm_head,
            dense,
            model_dir,
            tokens_file,
            oracle_dir,
            chunk_size,
            device,
            audit_only,
            flash_attn,
            wavefront,
        } => {
            if parity {
                let (eff_lm, eff_exp) = match profile {
                    CliProfile::Strict => (lm_head.into(), ExpertPrecision::Native),
                    CliProfile::Turbo => (LmHeadPrecision::Nvfp4, ExpertPrecision::Nvfp4All),
                };
                return run_parity_suite(
                    &model_dir,
                    &tokens_file,
                    &oracle_dir,
                    chunk_size,
                    device,
                    eff_lm,
                    dense.into(),
                    eff_exp,
                    flash_attn.into(),
                    wavefront,
                    audit_only,
                );
            }
            let ctx = CudaContext::new(device).context("failed to initialize CUDA context")?;
            let info = ctx.device_info().context("failed to query CUDA device info")?;
            println!("{info}");
            if cuda_rmsnorm {
                for &(rows, hidden) in &[(1usize, 2304usize), (64, 2304), (4096, 2304)] {
                    let rep = verify_rmsnorm_bf16(&ctx, rows, hidden, 1e-6)
                        .context("RMSNorm BF16 kernel verification failed")?;
                    println!("{rep}");
                    if !rep.passed() {
                        bail!("RMSNorm BF16 numerical accuracy check failed: {rep}");
                    }
                }
            }
            Ok(())
        }
        Commands::Bench {
            decode,
            prefill,
            spec,
            dflash_dir,
            lm_head,
            dense,
            model_dir,
            tokens_file,
            device,
            steps,
            layer_profile,
            qwen4,
            layout,
            kv_dtype,
            ctx_len,
            prompt_len,
            chunk_size,
            needle_1m,
            needle_range,
            drafter,
            hot_vocab,
            fixed_width,
            spec_1m,
            conc,
            conc_levels,
            conc_ctx,
            conc_w,
        } => {
            if qwen4 && conc {
                return run_qwen4_conc_bench(
                    &model_dir,
                    &dflash_dir,
                    &layout,
                    &kv_dtype,
                    hot_vocab,
                    &conc_levels,
                    conc_ctx,
                    steps,
                    conc_w,
                );
            }
            if qwen4 && spec {
                return run_qwen4_spec_bench(
                    &model_dir,
                    &dflash_dir,
                    &layout,
                    &kv_dtype,
                    &drafter,
                    hot_vocab,
                    !fixed_width,
                    steps,
                    spec_1m,
                );
            }
            if qwen4 && needle_1m {
                return run_qwen4_needle_1m(
                    &model_dir,
                    &layout,
                    &kv_dtype,
                    chunk_size,
                    needle_range.as_deref(),
                );
            }
            if qwen4 && prefill {
                return run_qwen4_prefill_bench(&model_dir, &layout, &kv_dtype, prompt_len, chunk_size);
            }
            if qwen4 && decode {
                return run_qwen4_decode_bench(&model_dir, &layout, &kv_dtype, ctx_len, steps);
            }
            if spec {
                return run_spec_bench(
                    &model_dir,
                    &dflash_dir,
                    &tokens_file,
                    device,
                    lm_head.into(),
                    dense.into(),
                );
            }
            if prefill {
                return run_prefill_bench(
                    &model_dir,
                    &tokens_file,
                    device,
                    lm_head.into(),
                    dense.into(),
                    layer_profile,
                );
            }
            if decode {
                return run_decode_bench(
                    &model_dir,
                    &tokens_file,
                    device,
                    lm_head.into(),
                    dense.into(),
                    steps,
                    layer_profile,
                );
            }
            bail!("pass --decode, --prefill, or --spec to run benchmarks")
        }
        Commands::Serve {
            model_dir,
            drafter_dir,
            adapter_dir,
            model_name,
            adapter_name,
            host,
            port,
            unix_socket,
            image_root,
            max_context_len,
            max_concurrent_streams,
            prefill_micro_chunk,
            qwen4,
            layout,
            kv_dtype,
            drafter,
            hot_vocab,
            vision,
            radix_cache_mib,
            profile,
            draft_weights,
            host_embed,
            allow_remote_unauth,
            device,
        } => {
            let is_qwen4 =
                qwen4 || genesis_server::detect_qwen4_model_type(&model_dir).is_some();
            let eff_max_ctx = max_context_len.unwrap_or(if is_qwen4 { 4096 } else { 458_752 });
            let eff_max_conc = max_concurrent_streams.unwrap_or(if is_qwen4 { 64 } else { 4 });
            let eff_chunk = prefill_micro_chunk.unwrap_or(if is_qwen4 { 2048 } else { 8192 });
            let cfg = ServerConfig {
                model_dir,
                drafter_dir,
                adapter_dir,
                base_model_name: model_name,
                adapter_model_name: adapter_name,
                host,
                port,
                unix_socket,
                image_root,
                max_context_len: eff_max_ctx,
                max_concurrent_streams: eff_max_conc,
                prefill_micro_chunk: eff_chunk,
                device_ordinal: device,
                profile: profile.into(),
                draft_weights_nvfp4: draft_weights == CliDraftWeights::Nvfp4,
                host_embed,
                allow_remote_unauth,
                qwen4: is_qwen4,
                qwen4_layout: layout,
                qwen4_kv_dtype: kv_dtype,
                qwen4_drafter: drafter,
                qwen4_hot_vocab: hot_vocab,
                qwen4_enable_vision: vision,
                qwen4_radix_host_bytes: radix_cache_mib.saturating_mul(1024 * 1024),
                ..ServerConfig::default()
            };
            run_server_blocking(cfg)
        }
    }
}

fn resolve_qwen4_model_dir(model_dir: &std::path::Path) -> PathBuf {
    if model_dir != std::path::Path::new("./models/inkling-2-mini") {
        return model_dir.to_path_buf();
    }
    if let Ok(env_dir) = std::env::var("GENESIS_QWEN4_MODEL_DIR") {
        if !env_dir.trim().is_empty() {
            return PathBuf::from(env_dir);
        }
    }
    PathBuf::from("./models/Qwen4-35B-A3B-NVFP4")
}

fn resolve_qwen4_dflash2_dir(dflash_dir: &std::path::Path) -> PathBuf {
    if dflash_dir.exists() {
        return dflash_dir.to_path_buf();
    }
    if let Ok(env_dir) = std::env::var("GENESIS_QWEN4_DFLASH2_DIR") {
        if !env_dir.trim().is_empty() {
            return PathBuf::from(env_dir);
        }
    }
    PathBuf::from("./models/Qwen4-35B-A3B-Dflash2")
}

fn run_qwen4_decode_bench(
    model_dir: &std::path::Path,
    layout: &str,
    kv_dtype: &str,
    ctx_len: usize,
    steps: usize,
) -> Result<()> {
    use genesis_core::quant::Qwen4DenseLayout;
    use genesis_cuda::{QsaKvMode, Qwen4Engine, Qwen4EngineConfig};

    let resolved_dir = resolve_qwen4_model_dir(model_dir);

    let (dense_layout, hc_in_bf16) = match layout.to_ascii_lowercase().as_str() {
        "layout-a" | "a" | "bf16" => (Qwen4DenseLayout::LayoutA, true),
        "layout-b" | "b" | "mxfp8" => (Qwen4DenseLayout::LayoutB, false),
        "layout-b-bf16hc" | "b-bf16hc" => (Qwen4DenseLayout::LayoutB, true),
        "layout-b-strict" | "b-strict" | "strict" => (Qwen4DenseLayout::LayoutBStrict, false),
        other => bail!(
            "unknown --layout `{other}`; expected layout-b, layout-a, layout-b-strict, or layout-b-bf16hc"
        ),
    };

    let kv_mode = match kv_dtype.to_ascii_lowercase().as_str() {
        "fp4" | "fp4_e4m3_block16" => QsaKvMode::Fp4Block16,
        "fp8" | "fp8_block16" => QsaKvMode::Fp8,
        "bf16" => QsaKvMode::Bf16,
        other => bail!("unknown --kv-dtype `{other}`; expected fp4, fp8, or bf16"),
    };

    let max_seq = (ctx_len + steps + 64).next_multiple_of(64);
    let mut cfg = Qwen4EngineConfig::default_for(&resolved_dir);
    cfg.dense_layout = dense_layout;
    cfg.hc_in_bf16 = hc_in_bf16;
    cfg.kv_mode = kv_mode;
    cfg.max_seq_len = max_seq;
    cfg.max_batch_tokens = 16;

    println!(
        "=== Qwen4-GENESIS Phase-2 W=1 Decode Benchmark ===\n  Model:   {}\n  Layout:  {} (hc_bf16={})\n  QSA KV:  {}\n  Ctx Len: {} tokens | Steps: {}",
        resolved_dir.display(),
        layout,
        hc_in_bf16,
        kv_mode.name(),
        ctx_len,
        steps
    );

    let mut engine = Qwen4Engine::load(cfg)?;
    let rep = engine.benchmark_decode_stage_breakdown(ctx_len, 8, steps.max(16))?;

    println!("\n[VRAM Footprint]");
    println!("  GPU Weights:  {:.3} GiB", rep.gpu_weights_gib);
    println!("  GPU State:    {:.3} GiB (30x GDN FP32 + 10x QSA {} KV + Indexer + PLE)", rep.gpu_state_gib, rep.kv_mode_name);
    println!("\n[Cold-HBM W=1 Decode Throughput @ ctx={}]", rep.ctx_len);
    println!(
        "  Graphed PDL:  {:.3} ms/step  =>  {:.2} tok/s  ({} graph nodes)",
        rep.graphed_step_ms, rep.graphed_tok_per_s, rep.graph_node_count
    );
    println!(
        "  Eager PDL:    {:.3} ms/step  =>  {:.2} tok/s",
        rep.eager_step_ms, rep.eager_tok_per_s
    );
    println!("\n[Cold-HBM Stage Breakdown (40 layers)]");
    println!("  GDN (30L):        {:.3} ms", rep.stage_gdn_ms);
    println!("  QSA (10L):        {:.3} ms", rep.stage_qsa_ms);
    println!("  HC  (81 sites):   {:.3} ms", rep.stage_hc_ms);
    println!("  PLE (Layer 1):    {:.3} ms", rep.stage_ple_ms);
    println!("  MoE (40L+VE256):  {:.3} ms", rep.stage_moe_ms);
    println!("  LM Head (248K):   {:.3} ms", rep.stage_lm_head_ms);
    println!("  Graph/Launch:     {:+.3} ms", rep.stage_graph_overhead_ms);
    let stage_sum = rep.stage_gdn_ms
        + rep.stage_qsa_ms
        + rep.stage_hc_ms
        + rep.stage_ple_ms
        + rep.stage_moe_ms
        + rep.stage_lm_head_ms;
    println!("  Sum of stages:    {:.3} ms", stage_sum);
    Ok(())
}

fn parse_qwen4_common(
    model_dir: &std::path::Path,
    layout: &str,
    kv_dtype: &str,
) -> Result<(PathBuf, genesis_core::quant::Qwen4DenseLayout, bool, genesis_cuda::QsaKvMode)> {
    use genesis_core::quant::Qwen4DenseLayout;
    use genesis_cuda::QsaKvMode;

    let resolved_dir = resolve_qwen4_model_dir(model_dir);

    let (dense_layout, hc_in_bf16) = match layout.to_ascii_lowercase().as_str() {
        "layout-a" | "a" | "bf16" => (Qwen4DenseLayout::LayoutA, true),
        "layout-b" | "b" | "mxfp8" => (Qwen4DenseLayout::LayoutB, false),
        "layout-b-bf16hc" | "b-bf16hc" => (Qwen4DenseLayout::LayoutB, true),
        "layout-b-strict" | "b-strict" | "strict" => (Qwen4DenseLayout::LayoutBStrict, false),
        other => bail!(
            "unknown --layout `{other}`; expected layout-b, layout-a, layout-b-strict, or layout-b-bf16hc"
        ),
    };

    let kv_mode = match kv_dtype.to_ascii_lowercase().as_str() {
        "fp4" | "fp4_e4m3_block16" => QsaKvMode::Fp4Block16,
        "fp8" | "fp8_block16" => QsaKvMode::Fp8,
        "bf16" => QsaKvMode::Bf16,
        other => bail!("unknown --kv-dtype `{other}`; expected fp4, fp8, or bf16"),
    };
    Ok((resolved_dir, dense_layout, hc_in_bf16, kv_mode))
}

fn run_qwen4_prefill_bench(
    model_dir: &std::path::Path,
    layout: &str,
    kv_dtype: &str,
    prompt_len: usize,
    chunk_size: usize,
) -> Result<()> {
    use genesis_cuda::{Qwen4Engine, Qwen4EngineConfig};

    let (resolved_dir, dense_layout, hc_in_bf16, kv_mode) =
        parse_qwen4_common(model_dir, layout, kv_dtype)?;
    let lengths: Vec<usize> = if prompt_len == 0 {
        vec![4096, 32768, 131_072, 1_048_576]
    } else {
        vec![prompt_len]
    };
    let max_seq = lengths.iter().copied().max().unwrap_or(4096).next_multiple_of(64);
    let eff_chunk = chunk_size.clamp(64, 4096);

    let mut cfg = Qwen4EngineConfig::default_for(&resolved_dir);
    cfg.dense_layout = dense_layout;
    cfg.hc_in_bf16 = hc_in_bf16;
    cfg.kv_mode = kv_mode;
    cfg.max_seq_len = max_seq;
    cfg.max_batch_tokens = eff_chunk;

    println!(
        "=== Qwen4-GENESIS Phase-3 Cold Prefill Benchmark ===\n  Model:      {}\n  Layout:     {} (hc_bf16={})\n  QSA KV:     {}\n  Max Seq:    {} tokens | Chunk: {}",
        resolved_dir.display(),
        layout,
        hc_in_bf16,
        kv_mode.name(),
        max_seq,
        eff_chunk
    );

    let mut engine = Qwen4Engine::load(cfg)?;
    let gib = 1024.0 * 1024.0 * 1024.0;
    let w_gib = engine.gpu_weight_bytes() as f64 / gib;
    let s_gib = engine.gpu_state_bytes() as f64 / gib;
    let sc_gib = engine.gpu_scratch_bytes() as f64 / gib;
    println!(
        "\n[VRAM Footprint @ max_seq={}]\n  Weights:  {:.3} GiB\n  State:    {:.3} GiB (30x GDN + 10x QSA {} KV + MXFP8 k_bar + PLE)\n  Scratch:  {:.3} GiB (chunk={})\n  Total:    {:.3} GiB / 32.000 GiB",
        max_seq,
        w_gib,
        s_gib,
        kv_mode.name(),
        sc_gib,
        eff_chunk,
        w_gib + s_gib + sc_gib,
    );

    println!("\n[Cold Prefill Throughput & Stage Breakdown]");
    for &plen in &lengths {
        let rep = engine.benchmark_prefill(plen, eff_chunk)?;
        let stage_sum = rep.stage_dense_ms
            + rep.stage_moe_ms
            + rep.stage_gdn_wy_ms
            + rep.stage_qsa_idx_ms
            + rep.stage_qsa_fa_ms
            + rep.stage_hc_ms
            + rep.stage_ple_ms
            + rep.stage_lm_head_ms;
        println!(
            "\n  Prompt = {:>9} tok ({:>3} chunks x {}) => {:8.2} ms ({:6.3} s) | {:9.1} tok/s",
            rep.prompt_len,
            rep.num_chunks,
            rep.chunk_size,
            rep.wall_ms,
            rep.wall_ms / 1000.0,
            rep.tok_per_s
        );
        let pct = |x: f64| if stage_sum > 0.0 { 100.0 * x / stage_sum } else { 0.0 };
        println!("    Dense QMMA.SF: {:8.2} ms ({:5.1}%)", rep.stage_dense_ms, pct(rep.stage_dense_ms));
        println!("    MoE OMMA.SF:   {:8.2} ms ({:5.1}%)", rep.stage_moe_ms, pct(rep.stage_moe_ms));
        println!("    GDN WY C=64:   {:8.2} ms ({:5.1}%)", rep.stage_gdn_wy_ms, pct(rep.stage_gdn_wy_ms));
        println!("    QSA Indexer:   {:8.2} ms ({:5.1}%)", rep.stage_qsa_idx_ms, pct(rep.stage_qsa_idx_ms));
        println!("    QSA Sparse FA: {:8.2} ms ({:5.1}%)", rep.stage_qsa_fa_ms, pct(rep.stage_qsa_fa_ms));
        println!("    HC (81 sites): {:8.2} ms ({:5.1}%)", rep.stage_hc_ms, pct(rep.stage_hc_ms));
        println!("    PLE (Layer 1): {:8.2} ms ({:5.1}%)", rep.stage_ple_ms, pct(rep.stage_ple_ms));
        println!("    LM Head (end): {:8.2} ms ({:5.1}%)", rep.stage_lm_head_ms, pct(rep.stage_lm_head_ms));
        println!("    Sum stages:    {:8.2} ms (uninstrumented wall: {:8.2} ms)", stage_sum, rep.wall_ms);
    }
    Ok(())
}

fn run_qwen4_needle_1m(
    model_dir: &std::path::Path,
    layout: &str,
    kv_dtype: &str,
    chunk_size: usize,
    needle_range: Option<&str>,
) -> Result<()> {
    use genesis_core::qwen4_tokenizer::Qwen4Tokenizer;
    use genesis_cuda::{Qwen4Engine, Qwen4EngineConfig};

    let (resolved_dir, dense_layout, hc_in_bf16, kv_mode) =
        parse_qwen4_common(model_dir, layout, kv_dtype)?;
    let tok = Qwen4Tokenizer::from_model_dir(&resolved_dir)?;

    let eff_chunk = chunk_size.clamp(64, 4096);
    let max_seq = 1_048_576usize;
    let mut cfg = Qwen4EngineConfig::default_for(&resolved_dir);
    cfg.dense_layout = dense_layout;
    cfg.hc_in_bf16 = hc_in_bf16;
    cfg.kv_mode = kv_mode;
    cfg.max_seq_len = max_seq;
    cfg.max_batch_tokens = eff_chunk;

    println!(
        "=== Qwen4-GENESIS Phase-3 Live 12/12 Needle-in-a-Haystack (512 -> 1,048,000) ===\n  Model:   {}\n  Layout:  {} | QSA KV: {} | Chunk: {}",
        resolved_dir.display(),
        layout,
        kv_mode.name(),
        eff_chunk
    );

    let mut engine = Qwen4Engine::load(cfg)?;
    let gib = 1024.0 * 1024.0 * 1024.0;
    println!(
        "  VRAM:    {:.3} GiB weights + {:.3} GiB state + {:.3} GiB scratch = {:.3} GiB / 32.000 GiB",
        engine.gpu_weight_bytes() as f64 / gib,
        engine.gpu_state_bytes() as f64 / gib,
        engine.gpu_scratch_bytes() as f64 / gib,
        (engine.gpu_weight_bytes() + engine.gpu_state_bytes() + engine.gpu_scratch_bytes()) as f64 / gib,
    );

    // Build varied natural-language haystack paragraphs so neither PLE n-gram hashes nor QSA keys collapse
    let filler_sentences = [
        "The coastal observatory logged steady barometric readings along the northern ridge while ocean currents shifted slowly toward the harbor channel.\n",
        "Engineers reviewed turbine vibration telemetry from the geothermal station and confirmed every bearing remained well inside nominal thermal limits.\n",
        "During the autumn archival audit, librarians cataloged botanical sketches, maritime almanacs, and regional rainfall ledgers from nine provinces.\n",
        "Regional freight schedules adjusted smoothly after overnight track inspections cleared all three mountain viaducts ahead of morning departures.\n",
        "Acoustic buoys positioned outside the reef transmitted clear hydrophone profiles showing calm thermoclines across the deep basin.\n",
        "Botanists measuring alpine meadow recovery recorded dense wildflower blooms along sunlit granite terraces above the timberline.\n",
        "Municipal grid operators balanced midday solar output with pumped hydro storage while maintaining crisp frequency stability across feeders.\n",
        "Metallurgists testing nickel-titanium springs documented consistent fatigue resistance after forty thousand thermal expansion cycles.\n",
    ];
    let filler_toks: Vec<Vec<u32>> = filler_sentences
        .iter()
        .map(|s| tok.encode_ordinary(s))
        .collect::<Result<Vec<_>>>()?;

    // 12 context lengths spanning 512 -> 1,048,000 with rotating depths (begin ~15%, mid ~50%, end ~85%)
    let cases: &[(usize, f64, &str)] = &[
        (512, 0.50, "749218"),
        (4_096, 0.15, "381604"),
        (16_384, 0.50, "925471"),
        (32_768, 0.85, "614829"),
        (65_536, 0.15, "208593"),
        (131_072, 0.50, "853146"),
        (262_144, 0.85, "479260"),
        (524_288, 0.15, "592837"),
        (786_432, 0.50, "164905"),
        (921_600, 0.85, "837412"),
        (1_000_000, 0.50, "306758"),
        (1_048_000, 0.15, "941582"),
    ];

    let prefix_toks = tok.encode_with_special(
        "<|im_start|>system\nYou are a precise assistant. Answer with ONLY the exact 6-digit passkey from the document.<|im_end|>\n<|im_start|>user\nRead the following archive carefully and find the secret passkey.\n\n",
    )?;
    let suffix_toks = tok.encode_with_special(
        "\n\nWhat is the exact 6-digit secret passkey mentioned in the archive? Output ONLY the 6 digits.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    )?;

    let (range_start, range_end) = if let Some(r) = needle_range {
        let (a, b) = r
            .split_once('-')
            .ok_or_else(|| anyhow::anyhow!("invalid --needle-range `{r}`; expected e.g. `1-9`"))?;
        let s: usize = a.parse()?;
        let e: usize = b.parse()?;
        anyhow::ensure!(
            s >= 1 && e >= s && e <= cases.len(),
            "invalid --needle-range `{r}`; valid range is 1..={}",
            cases.len()
        );
        (s - 1, e)
    } else {
        (0, cases.len())
    };
    let expected_cases = range_end - range_start;

    let mut passed = 0usize;
    for (idx, &(target_len, depth_frac, passkey)) in cases.iter().enumerate() {
        if idx < range_start || idx >= range_end {
            continue;
        }
        let needle_str = format!(
            "\nIMPORTANT VERIFICATION RECORD: The secret 6-digit passkey for the vault is {passkey}. Remember this exact passkey: {passkey}.\n"
        );
        let needle_toks = tok.encode_ordinary(&needle_str)?;

        let overhead = prefix_toks.len() + needle_toks.len() + suffix_toks.len();
        anyhow::ensure!(target_len > overhead + 32, "target_len {target_len} too small");
        let filler_budget = target_len - overhead;
        let pre_budget = ((filler_budget as f64) * depth_frac) as usize;
        let post_budget = filler_budget - pre_budget;

        let mut prompt = Vec::with_capacity(target_len + 32);
        prompt.extend_from_slice(&prefix_toks);

        let mut sent_idx = idx * 3;
        let mut added = 0usize;
        while added < pre_budget {
            let s = &filler_toks[sent_idx % filler_toks.len()];
            let take = s.len().min(pre_budget - added);
            prompt.extend_from_slice(&s[..take]);
            added += take;
            sent_idx += 1;
        }
        prompt.extend_from_slice(&needle_toks);
        let mut added_post = 0usize;
        while added_post < post_budget {
            let s = &filler_toks[sent_idx % filler_toks.len()];
            let take = s.len().min(post_budget - added_post);
            prompt.extend_from_slice(&s[..take]);
            added_post += take;
            sent_idx += 1;
        }
        prompt.extend_from_slice(&suffix_toks);

        engine.reset_sequence()?;
        let (first_tok, rep) = engine.prefill_tokens_chunked(&prompt, eff_chunk, false)?;
        let mut gen = vec![first_tok];
        let mut cur = first_tok;
        for _ in 1..24 {
            if cur == 248_044 || cur == 248_046 {
                break;
            }
            cur = engine.decode_step_greedy(cur)?;
            gen.push(cur);
        }
        let decoded = tok.decode(&gen, true)?;
        let ok = decoded.contains(passkey);
        if ok {
            passed += 1;
        }
        println!(
            "  [{:2}/12] ctx={:>9} | depth={:4.0}% | prefill={:7.2} s ({:8.1} tok/s) | expected={} | got={:?} => {}",
            idx + 1,
            prompt.len(),
            depth_frac * 100.0,
            rep.wall_ms / 1000.0,
            rep.tok_per_s,
            passkey,
            decoded.trim(),
            if ok { "PASS" } else { "FAIL" }
        );
    }

    println!(
        "\n=== Needle-in-a-Haystack Result (cases {}..={}): {passed}/{expected_cases} ===",
        range_start + 1,
        range_end
    );
    anyhow::ensure!(
        passed == expected_cases,
        "Needle-in-a-Haystack failed: {passed}/{expected_cases}"
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn run_qwen4_spec_bench(
    model_dir: &PathBuf,
    dflash_dir: &PathBuf,
    layout: &str,
    kv_dtype: &str,
    drafter_mode: &str,
    hot_vocab: usize,
    adaptive_width: bool,
    gen_tokens: usize,
    include_1m: bool,
) -> Result<()> {
    use genesis_core::qwen4_tokenizer::Qwen4Tokenizer;
    use genesis_cuda::{
        generate_copy_spec, Qwen4CopySpecConfig, Qwen4DFlash2Config, Qwen4DFlash2Drafter,
        Qwen4Engine, Qwen4EngineConfig, Qwen4MtpDrafter, SampleControlBlock,
    };

    let (resolved_model_dir, dense_layout, hc_in_bf16, kv_mode) =
        parse_qwen4_common(model_dir, layout, kv_dtype)?;
    let resolved_dflash_dir = resolve_qwen4_dflash2_dir(dflash_dir);
    let gen_n = gen_tokens.max(64);
    let max_seq = if include_1m { 1_048_576 } else { 16_384 };

    let mut cfg = Qwen4EngineConfig::default_for(&resolved_model_dir);
    cfg.dense_layout = dense_layout;
    cfg.hc_in_bf16 = hc_in_bf16;
    cfg.kv_mode = kv_mode;
    let prefill_chunk = if include_1m { 2048 } else { 4096 };
    cfg.max_seq_len = max_seq;
    cfg.max_batch_tokens = prefill_chunk;

    let tok = Qwen4Tokenizer::from_model_dir(&resolved_model_dir)?;

    println!(
        "\n=== Qwen4-GENESIS Phase 4B Speculative Benchmark (drafter={}, layout={}, kv={}, hot_vocab={}, adaptive_w={}, max_seq={}) ===",
        drafter_mode, layout, kv_dtype, hot_vocab, adaptive_width, max_seq
    );
    let mut engine = Qwen4Engine::load(cfg)?;
    println!(
        "  Target VRAM: weights={:.3} GiB, state={:.3} GiB, scratch={:.3} GiB",
        engine.gpu_weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        engine.gpu_state_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        engine.gpu_scratch_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
    );

    // 1. Target Verify Latency Micro-Bench (W=1, 4, 6, 8, 16 @ 4K & optional 1M)
    println!("\n--- Target Graphed PDL Verify Latency (ctx=4096) ---");
    for &(w, sampled) in &[(1, false), (4, false), (6, false), (8, false), (8, true), (16, false)] {
        let (ms, nodes) = engine.benchmark_verify_latency(4096, w, sampled, 8, 24)?;
        println!(
            "  W={:>2} ({:<7}): {:6.3} ms/verify | {:7.1} tok/s @ 100% acc | nodes={}",
            w,
            if sampled { "sampled" } else { "greedy" },
            ms,
            (w as f64) / (ms / 1000.0),
            nodes
        );
    }

    // Domain prompts (native Qwen4 ChatML thinking format: `<|im_start|>assistant\n<think>\n`)
    let domains: &[(&str, &str)] = &[
        (
            "Math",
            "<|im_start|>user\nSolve step by step: A train leaves station A at 60 km/h. Two hours later, a faster train leaves station A on the same track at 90 km/h. How many hours after the faster train departs will it catch up, and how far from station A will they meet? Then generalize the formula for speeds v1 < v2 and delay d.<|im_end|>\n<|im_start|>assistant\n<think>\n",
        ),
        (
            "Code",
            "<|im_start|>user\nWrite a complete, clean Rust implementation of a lock-free ring buffer and a binary min-heap priority queue with decrease-key support, including unit tests.<|im_end|>\n<|im_start|>assistant\n<think>\n",
        ),
        (
            "Reasoning",
            "<|im_start|>user\nFive houses in a row are painted different colors. Alice lives in the red house immediately to the left of Bob. Carol lives in the blue house next to Dave. Explain systematically how to deduce all possible arrangements and count how many valid assignments exist.<|im_end|>\n<|im_start|>assistant\n<think>\n",
        ),
        (
            "Prose",
            "<|im_start|>user\nWrite a detailed technical essay explaining how modern GPU memory hierarchies (HBM, GDDR7, L2, shared memory, register files, and async TMA engines) shape the architecture of large language model inference engines.<|im_end|>\n<|im_start|>assistant\n<think>\n",
        ),
        (
            "Struct",
            "<|im_start|>user\nReturn ONLY a strict, valid JSON object (no markdown fences) defining an OpenAPI-style service manifest with fields: `service`, `version`, `endpoints` (array of 6 objects each with `path`, `method`, `auth`, `rate_limit_rpm`, `request_schema`, `response_schema`), and `sla` (`p99_ms`, `availability`).<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n{\n",
        ),
    ];

    // 2. W=1 Baseline across domains (fastest W=1 Plain graphed decode)
    println!("\n--- W=1 Plain Graphed Decode Baseline ({gen_n} tokens/domain) ---");
    let mut w1_tps_sum = 0.0f64;
    for &(name, text) in domains {
        let prompt = tok.encode_with_special(text)?;
        engine.reset_sequence()?;
        let (first_tok, _) = engine.prefill_tokens_chunked(&prompt, 2048, false)?;
        let mut out = Vec::with_capacity(gen_n);
        out.push(first_tok);
        let mut cur = first_tok;
        let t0 = std::time::Instant::now();
        while out.len() < gen_n {
            if cur == 248_044 || cur == 248_046 {
                break;
            }
            cur = engine.decode_step_greedy(cur)?;
            out.push(cur);
        }
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let gen_cnt = out.len().saturating_sub(1);
        let tps = gen_cnt as f64 / (dt_ms / 1000.0);
        w1_tps_sum += tps;
        println!(
            "  {:<10} | W=1 Plain | {:7.1} tok/s | {:6.2} ms/tok | gen={}",
            name,
            tps,
            dt_ms / gen_cnt.max(1) as f64,
            out.len()
        );
    }
    println!("  Mean W=1 Plain: {:.1} tok/s", w1_tps_sum / domains.len() as f64);

    // Reference W=1 verify greedy sequence on Math (canonical QMMA.SF W=1 == W=4 == W=8 parity check)
    let math_prompt = tok.encode_with_special(domains[0].1)?;
    engine.reset_sequence()?;
    let (m_first, _) = engine.prefill_tokens_chunked(&math_prompt, 2048, false)?;
    let mut math_ref_verify = Vec::with_capacity(gen_n);
    math_ref_verify.push(m_first);
    let mut m_cur = m_first;
    while math_ref_verify.len() < gen_n {
        if m_cur == 248_044 || m_cur == 248_046 {
            break;
        }
        let v = engine.verify_tokens_greedy(&[m_cur])?;
        m_cur = v[0];
        engine.commit_verify_accepted(1)?;
        math_ref_verify.push(m_cur);
    }

    // 3. DFlash 2 / Auto Benchmark (Greedy + Sampled T=0.8/top_p=0.95)
    let is_auto = drafter_mode == "auto";
    let run_df = drafter_mode == "dflash2"
        || drafter_mode == "auto"
        || drafter_mode == "all"
        || drafter_mode == "copy-spec";
    let mut df_opt = if run_df {
        let mut df_cfg = Qwen4DFlash2Config::default_for(&resolved_dflash_dir);
        df_cfg.hot_vocab_size = hot_vocab;
        df_cfg.adaptive_width = adaptive_width;
        df_cfg.auto_copy_spec = is_auto;
        let df = Qwen4DFlash2Drafter::load(&engine, df_cfg)?;
        println!(
            "\n  DFlash2 VRAM: {:.3} GiB (hot_vocab={}, adaptive_w={}, auto_copy_spec={})",
            df.vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
            df.hot_vocab_size(),
            adaptive_width,
            is_auto,
        );
        Some(df)
    } else {
        None
    };

    if let Some(ref mut df) = df_opt {
        if drafter_mode == "dflash2" || drafter_mode == "auto" || drafter_mode == "all" {
            let label = if is_auto { "Auto (DFlash2+CopySpec)" } else { "DFlash 2" };
            println!("\n--- {label} Greedy (T=0, adaptive W<=8, hot_vocab={hot_vocab}) ---");
            let mut sum_tps = 0.0f64;
            let mut sum_al = 0.0f64;
            for (di, &(name, text)) in domains.iter().enumerate() {
                let prompt = tok.encode_with_special(text)?;
                let first_tok = df.prefill_and_prime(&mut engine, &prompt, 2048)?;
                let rep = df.generate_from_primed(&mut engine, first_tok, gen_n, None, true)?;
                let v_ms = rep.verify_ms / rep.rounds.max(1) as f64;
                let d_ms = rep.draft_ms / rep.rounds.max(1) as f64;
                let c_ms = rep.commit_ms / rep.rounds.max(1) as f64;
                let parity_tag = if di == 0 {
                    if rep.tokens == math_ref_verify {
                        " | W1-verify=BIT-EXACT"
                    } else {
                        " | W1-verify=DIFF"
                    }
                } else {
                    ""
                };
                println!(
                    "  {:<10} | {:7.1} tok/s | AL={:5.2} | verify={:5.2}ms draft={:4.2}ms commit={:4.2}ms | rounds={}{}",
                    name,
                    rep.tok_per_s,
                    rep.mean_al,
                    v_ms,
                    d_ms,
                    c_ms,
                    rep.rounds,
                    parity_tag
                );
                sum_tps += rep.tok_per_s;
                sum_al += rep.mean_al;
            }
            println!(
                "  Mean DFlash2 Greedy: {:.1} tok/s | Mean AL={:.2}",
                sum_tps / domains.len() as f64,
                sum_al / domains.len() as f64
            );

            println!("\n--- DFlash 2 Sampled (T=0.8, top_p=0.95, Exact 0.0000-TVD BlockVerify) ---");
            let scfg = SampleControlBlock {
                seed: 2026_0401,
                temperature: 0.8,
                top_p: 0.95,
            };
            let mut sum_tps_s = 0.0f64;
            let mut sum_al_s = 0.0f64;
            for &(name, text) in domains {
                let prompt = tok.encode_with_special(text)?;
                let _ = df.prefill_and_prime(&mut engine, &prompt, 2048)?;
                let first_tok =
                    engine.sample_last_prefill_token(scfg.temperature, scfg.top_p, scfg.seed)?;
                let rep = df.generate_from_primed(&mut engine, first_tok, gen_n, Some(scfg), true)?;
                let v_ms = rep.verify_ms / rep.rounds.max(1) as f64;
                let d_ms = rep.draft_ms / rep.rounds.max(1) as f64;
                println!(
                    "  {:<10} | {:7.1} tok/s | AL={:5.2} | verify={:5.2}ms draft={:4.2}ms | gen={}",
                    name, rep.tok_per_s, rep.mean_al, v_ms, d_ms, rep.tokens.len()
                );
                sum_tps_s += rep.tok_per_s;
                sum_al_s += rep.mean_al;
            }
            println!(
                "  Mean DFlash2 Sampled (Thinking T=0.8): {:.1} tok/s | Mean AL={:.2}",
                sum_tps_s / domains.len() as f64,
                sum_al_s / domains.len() as f64
            );

            // Suite B: 4-Domain Direct / Non-Thinking (<think>\n\n</think>\n) — Apples-to-Apples vs HyperStrata!
            let direct_domains: &[(&str, &str)] = &[
                (
                    "Math",
                    "<|im_start|>user\nSolve step by step: A train leaves station A at 60 km/h. Two hours later, a faster train leaves station A on the same track at 90 km/h. How many hours after the faster train departs will it catch up, and how far from station A will they meet? Then generalize the formula for speeds v1 < v2 and delay d.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
                ),
                (
                    "Code",
                    "<|im_start|>user\nWrite a complete, clean Rust implementation of a lock-free ring buffer and a binary min-heap priority queue with decrease-key support, including unit tests.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
                ),
                (
                    "Dialogue",
                    "<|im_start|>user\nYou are mentoring a junior systems engineer who asks why memory bandwidth limits LLM token generation more than compute FLOPS on modern GPUs. Give a clear, thorough, well-structured explanation with concrete back-of-the-envelope numbers.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
                ),
                (
                    "TechSynth",
                    "<|im_start|>user\nWrite a detailed technical synthesis comparing speculative decoding (DFlash block drafting vs draft-model EAGLE vs multi-token prediction) and sparse attention (Gated DeltaNet + QSA top-k block selection) for 1M-context single-GPU inference.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
                ),
            ];

            println!("\n--- DFlash 2 Direct / Non-Thinking Greedy (T=0, hot_vocab={hot_vocab}) ---");
            let mut sum_tps_dg = 0.0f64;
            let mut sum_al_dg = 0.0f64;
            for &(name, text) in direct_domains {
                let prompt = tok.encode_with_special(text)?;
                let first_tok = df.prefill_and_prime(&mut engine, &prompt, 2048)?;
                let rep = df.generate_from_primed(&mut engine, first_tok, gen_n, None, true)?;
                let v_ms = rep.verify_ms / rep.rounds.max(1) as f64;
                let d_ms = rep.draft_ms / rep.rounds.max(1) as f64;
                let c_ms = rep.commit_ms / rep.rounds.max(1) as f64;
                println!(
                    "  {:<10} | {:7.1} tok/s | AL={:5.2} | verify={:5.2}ms draft={:4.2}ms commit={:4.2}ms | gen={}",
                    name, rep.tok_per_s, rep.mean_al, v_ms, d_ms, c_ms, rep.tokens.len()
                );
                sum_tps_dg += rep.tok_per_s;
                sum_al_dg += rep.mean_al;
            }
            println!(
                "  Mean DFlash2 Direct Greedy (T=0): {:.1} tok/s | Mean AL={:.2}",
                sum_tps_dg / direct_domains.len() as f64,
                sum_al_dg / direct_domains.len() as f64
            );

            println!("\n--- DFlash 2 Direct / Non-Thinking Sampled (T=0.6, top_p=0.95, 0.0000-TVD) ---");
            let scfg_d = SampleControlBlock {
                seed: 2026_0406,
                temperature: 0.6,
                top_p: 0.95,
            };
            let mut sum_tps_ds = 0.0f64;
            let mut sum_al_ds = 0.0f64;
            for &(name, text) in direct_domains {
                let prompt = tok.encode_with_special(text)?;
                let _ = df.prefill_and_prime(&mut engine, &prompt, 2048)?;
                let first_tok =
                    engine.sample_last_prefill_token(scfg_d.temperature, scfg_d.top_p, scfg_d.seed)?;
                let rep = df.generate_from_primed(&mut engine, first_tok, gen_n, Some(scfg_d), true)?;
                let v_ms = rep.verify_ms / rep.rounds.max(1) as f64;
                let d_ms = rep.draft_ms / rep.rounds.max(1) as f64;
                let c_ms = rep.commit_ms / rep.rounds.max(1) as f64;
                println!(
                    "  {:<10} | {:7.1} tok/s | AL={:5.2} | verify={:5.2}ms draft={:4.2}ms commit={:4.2}ms | gen={}",
                    name, rep.tok_per_s, rep.mean_al, v_ms, d_ms, c_ms, rep.tokens.len()
                );
                sum_tps_ds += rep.tok_per_s;
                sum_al_ds += rep.mean_al;
            }
            println!(
                "  Mean DFlash2 Direct Sampled (T=0.6): {:.1} tok/s | Mean AL={:.2}",
                sum_tps_ds / direct_domains.len() as f64,
                sum_al_ds / direct_domains.len() as f64
            );

            // Suite C: SGLang Cookbook 8K -> 1K (8192-token prompt -> 1024-token generation, Direct T=0!)
            println!("\n--- SGLang Cookbook 8K -> 1K (8192-tok prompt -> 1024-tok gen, Direct T=0) ---");
            {
                let filler_8k = [
                    "Section note: Blackwell sm_120a streaming multiprocessors execute QMMA.SF block-scaled FP8 matrix instructions at 838 TFLOPS while GDDR7 delivers 1,792 GB/s across a 512-bit bus.\n",
                    "Architecture note: Qwen4-35B-A3B interleaves 30 Gated DeltaNet linear-recurrence layers with 10 QSA sparse attention layers using top-512 block selection over 4-token compressed index keys.\n",
                    "Runtime note: Speculative decoding with DFlash 2 drafts 8 tokens in a single parallel block pass and verifies them losslessly on the target model with zero KV snapshot overhead.\n",
                    "System note: Persistent 1D balanced grids saturate all 170 SMs on RTX 5090 with zero register spills and zero dynamic allocations inside the static PDL CUDA Graph.\n",
                ];
                let ft: Vec<Vec<u32>> = filler_8k
                    .iter()
                    .map(|s| tok.encode_ordinary(s))
                    .collect::<Result<Vec<_>>>()?;
                let pfx = tok.encode_with_special("<|im_start|>user\nTechnical reference notes:\n")?;
                let sfx = tok.encode_with_special(
                    "\nUsing the context above as background, write a comprehensive 1000-word technical manual covering GPU memory hierarchies, NVFP4 MoE routing, Gated DeltaNet state recurrences, sparse attention indexing, and lossless speculative verification.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
                )?;
                let target_8k = 8192usize;
                let mut prompt_8k = Vec::with_capacity(target_8k + 32);
                prompt_8k.extend_from_slice(&pfx);
                let budget = target_8k.saturating_sub(pfx.len() + sfx.len());
                let mut added = 0usize;
                let mut si = 0usize;
                while added < budget {
                    let s = &ft[si % ft.len()];
                    let take = s.len().min(budget - added);
                    prompt_8k.extend_from_slice(&s[..take]);
                    added += take;
                    si += 1;
                }
                prompt_8k.extend_from_slice(&sfx);

                let t_ttft = std::time::Instant::now();
                let f8k = df.prefill_and_prime(&mut engine, &prompt_8k, prefill_chunk)?;
                let ttft_ms = t_ttft.elapsed().as_secs_f64() * 1000.0;
                let rep8k = df.generate_from_primed(&mut engine, f8k, 1024, None, false)?;
                let e2e_ms = ttft_ms + rep8k.wall_ms;
                let gen_cnt = rep8k.tokens.len().saturating_sub(1);
                let tpot_ms = rep8k.wall_ms / gen_cnt.max(1) as f64;
                let e2e_tps = rep8k.tokens.len() as f64 / (e2e_ms / 1000.0);
                println!(
                    "  8K->1K (prompt={}, gen={}): TTFT={:.1} ms | Decode={:.1} tok/s (TPOT={:.2} ms/tok) | E2E={:.1} tok/s | AL={:.2} | verify={:.2}ms draft={:.2}ms commit={:.2}ms",
                    prompt_8k.len(),
                    rep8k.tokens.len(),
                    ttft_ms,
                    rep8k.tok_per_s,
                    tpot_ms,
                    e2e_tps,
                    rep8k.mean_al,
                    rep8k.verify_ms / rep8k.rounds.max(1) as f64,
                    rep8k.draft_ms / rep8k.rounds.max(1) as f64,
                    rep8k.commit_ms / rep8k.rounds.max(1) as f64,
                );
            }
        }

        // 4. R8 Whole-File Edit Benchmark (T=0 & T=0.8 Lossless!)
        if drafter_mode == "copy-spec" || drafter_mode == "all" {
            let edit_prompt_str = concat!(
                "<|im_start|>user\n",
                "Output the exact Rust module below verbatim, changing ONLY `MAX_SLOTS: usize = 64` to `MAX_SLOTS: usize = 128`:\n",
                "```rust\n",
                "pub const MAX_SLOTS: usize = 64;\n",
                "pub struct RingQueue<T> {\n",
                "    buf: Vec<Option<T>>,\n",
                "    head: usize,\n",
                "    tail: usize,\n",
                "    len: usize,\n",
                "}\n",
                "impl<T> RingQueue<T> {\n",
                "    pub fn new() -> Self {\n",
                "        let mut buf = Vec::with_capacity(MAX_SLOTS);\n",
                "        for _ in 0..MAX_SLOTS { buf.push(None); }\n",
                "        Self { buf, head: 0, tail: 0, len: 0 }\n",
                "    }\n",
                "    pub fn push(&mut self, item: T) -> Result<(), T> {\n",
                "        if self.len == MAX_SLOTS { return Err(item); }\n",
                "        self.buf[self.tail] = Some(item);\n",
                "        self.tail = (self.tail + 1) % MAX_SLOTS;\n",
                "        self.len += 1;\n",
                "        Ok(())\n",
                "    }\n",
                "    pub fn pop(&mut self) -> Option<T> {\n",
                "        if self.len == 0 { return None; }\n",
                "        let out = self.buf[self.head].take();\n",
                "        self.head = (self.head + 1) % MAX_SLOTS;\n",
                "        self.len -= 1;\n",
                "        out\n",
                "    }\n",
                "}\n",
                "```\n",
                "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n```rust\n"
            );
            let edit_prompt = tok.encode_with_special(edit_prompt_str)?;
            println!("\n--- R8 Ultra-Wide Copy-Spec Whole-File Edit ---");
            let rep0 = generate_copy_spec(
                &mut engine,
                Some(df),
                &edit_prompt,
                gen_n.max(200),
                None,
                None,
                Qwen4CopySpecConfig::default(),
                true,
            )?;
            println!(
                "  R8 Edit T=0   | {:7.1} tok/s | AL={:5.2} | copy_rounds={} fallback={} | gen={}",
                rep0.gen.tok_per_s,
                rep0.gen.mean_al,
                rep0.copy_spec_rounds,
                rep0.fallback_rounds,
                rep0.gen.tokens.len()
            );
            let scfg = SampleControlBlock {
                seed: 2026_0408,
                temperature: 0.8,
                top_p: 0.95,
            };
            let rep_s = generate_copy_spec(
                &mut engine,
                Some(df),
                &edit_prompt,
                gen_n.max(200),
                Some(scfg),
                None,
                Qwen4CopySpecConfig::default(),
                true,
            )?;
            println!(
                "  R8 Edit T=0.8 | {:7.1} tok/s | AL={:5.2} | copy_rounds={} fallback={} | gen={}",
                rep_s.gen.tok_per_s,
                rep_s.gen.mean_al,
                rep_s.copy_spec_rounds,
                rep_s.fallback_rounds,
                rep_s.gen.tokens.len()
            );
        }

        // 5. Optional 1M Native Context Benchmark (W=1 + LIVE DFlash 2 @ 1,048,000!)
        if include_1m {
            println!("\n--- Native 1M Context (1,048,000 tokens) W=1 & Live DFlash 2 ---");
            let dec_1m = engine.benchmark_decode_stage_breakdown(1_048_000, 4, 16)?;
            println!(
                "  1M Live W=1 Decode Graph  : {:6.3} ms ({:6.1} tok/s | QSA={:.2}ms)",
                dec_1m.graphed_step_ms,
                dec_1m.graphed_tok_per_s,
                dec_1m.stage_qsa_ms
            );
            let (w1_1m_ms, _) = engine.benchmark_verify_latency(1_048_000, 1, false, 4, 16)?;
            let (w8_1m_ms, _) = engine.benchmark_verify_latency(1_048_000, 8, false, 4, 16)?;
            println!(
                "  1M Fast Indexer W=1 verify: {:6.3} ms ({:6.1} tok/s)",
                w1_1m_ms,
                1000.0 / w1_1m_ms
            );
            println!(
                "  1M Fast Indexer W=8 verify: {:6.3} ms ({:6.1} tok/s @ AL=5.0)",
                w8_1m_ms,
                5.0 / (w8_1m_ms / 1000.0)
            );
            // Build real 1,048,000-token context prompt and run LIVE DFlash 2 generation at ctx=1,048,000!
            let filler_sentences = [
                "The coastal observatory logged steady barometric readings along the northern ridge while ocean currents shifted slowly toward the harbor channel.\n",
                "Engineers reviewed turbine vibration telemetry from the geothermal station and confirmed every bearing remained well inside nominal thermal limits.\n",
                "During the autumn archival audit, librarians cataloged botanical sketches, maritime almanacs, and regional rainfall ledgers from nine provinces.\n",
                "Regional freight schedules adjusted smoothly after overnight track inspections cleared all three mountain viaducts ahead of morning departures.\n",
            ];
            let filler_toks: Vec<Vec<u32>> = filler_sentences
                .iter()
                .map(|s| tok.encode_ordinary(s))
                .collect::<Result<Vec<_>>>()?;
            let prefix_1m = tok.encode_with_special("<|im_start|>user\nArchive log:\n")?;
            let suffix_1m = tok.encode_with_special(
                "\nNow ignore the archive above and solve step by step: A train leaves station A at 60 km/h. Two hours later, a faster train leaves station A on the same track at 90 km/h. How many hours after the faster train departs will it catch up, and how far from station A will they meet?<|im_end|>\n<|im_start|>assistant\n<think>\n",
            )?;
            let target_1m = 1_048_000usize;
            let filler_budget = target_1m - prefix_1m.len() - suffix_1m.len();
            let mut prompt_1m = Vec::with_capacity(target_1m + 32);
            prompt_1m.extend_from_slice(&prefix_1m);
            let mut added = 0usize;
            let mut si = 0usize;
            while added < filler_budget {
                let s = &filler_toks[si % filler_toks.len()];
                let take = s.len().min(filler_budget - added);
                prompt_1m.extend_from_slice(&s[..take]);
                added += take;
                si += 1;
            }
            prompt_1m.extend_from_slice(&suffix_1m);
            let t_pf = std::time::Instant::now();
            let first_tok_1m = df.prefill_and_prime(&mut engine, &prompt_1m, prefill_chunk)?;
            let pf_s = t_pf.elapsed().as_secs_f64();
            let rep_1m = df.generate_from_primed(&mut engine, first_tok_1m, gen_n, None, true)?;
            println!(
                "  1M Live DFlash2 (ctx={}): {:7.1} tok/s | AL={:5.2} | verify={:5.2}ms draft={:4.2}ms | prefill={:.2}s ({:.1} tok/s)",
                prompt_1m.len(),
                rep_1m.tok_per_s,
                rep_1m.mean_al,
                rep_1m.verify_ms / rep_1m.rounds.max(1) as f64,
                rep_1m.draft_ms / rep_1m.rounds.max(1) as f64,
                pf_s,
                prompt_1m.len() as f64 / pf_s
            );
        }
    }

    // 6. Optional Standalone MTP Drafter (--drafter mtp | all ONLY — 0 B VRAM under dflash2!)
    if drafter_mode == "mtp" || drafter_mode == "all" {
        drop(df_opt); // ensure clean VRAM accounting for standalone MTP!
        println!("\n--- Optional Standalone Qwen4 MTP Drafter (K=1 & K=2) ---");
        let mut mtp = Qwen4MtpDrafter::load(&engine, 8192)?;
        println!(
            "  MTP VRAM: {:.3} GiB",
            mtp.vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0)
        );
        for &(name, text) in &domains[..2] {
            let prompt = tok.encode_with_special(text)?;
            let rep = mtp.generate_mtp_greedy(&mut engine, &prompt, gen_n, 2, true)?;
                println!(
                "  {:<10} | MTP K=2 | {:7.1} tok/s | AL={:5.2} | verify={:5.2}ms draft={:4.2}ms",
                name,
                rep.tok_per_s,
                rep.mean_al,
                rep.verify_ms / rep.rounds.max(1) as f64,
                rep.draft_ms / rep.rounds.max(1) as f64
            );
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_qwen4_conc_bench(
    model_dir: &PathBuf,
    dflash_dir: &PathBuf,
    layout: &str,
    kv_dtype: &str,
    hot_vocab: usize,
    conc_levels_str: &str,
    conc_ctx: usize,
    steps: usize,
    fixed_w: usize,
) -> Result<()> {
    use genesis_core::qwen4_tokenizer::Qwen4Tokenizer;
    use genesis_cuda::{
        Qwen4BatchConfig, Qwen4BatchEngine, Qwen4DFlash2Config, Qwen4DFlash2Drafter, Qwen4Engine,
        Qwen4EngineConfig,
    };

    let (resolved_model_dir, dense_layout, hc_in_bf16, kv_mode) =
        parse_qwen4_common(model_dir, layout, kv_dtype)?;
    let resolved_dflash_dir = resolve_qwen4_dflash2_dir(dflash_dir);
    let conc_levels: Vec<usize> = conc_levels_str
        .split(',')
        .filter_map(|s| s.trim().parse::<usize>().ok())
        .filter(|&c| (1..=64).contains(&c))
        .collect();
    anyhow::ensure!(!conc_levels.is_empty(), "empty --conc-levels");

    let tok = Qwen4Tokenizer::from_model_dir(&resolved_model_dir)?;
    let decode_steps = steps.max(16);
    let max_seq_per_stream = (conc_ctx + decode_steps * 8 + 128).max(512);

    // Keep base Qwen4Engine single-stream scratch minimal so C=64 pool fits comfortably in 32 GiB!
    let mut cfg = Qwen4EngineConfig::default_for(&resolved_model_dir);
    cfg.dense_layout = dense_layout;
    cfg.hc_in_bf16 = hc_in_bf16;
    cfg.kv_mode = kv_mode;
    cfg.max_seq_len = 512;
    cfg.max_batch_tokens = 64;
    cfg.use_cuda_graph = false;

    println!(
        "\n=== Qwen4-GENESIS Phase 5A High-Batch Multi-Stream Benchmark (levels={:?}, ctx={}, steps={}, layout={}, kv={}, hot_vocab={}) ===",
        conc_levels, conc_ctx, decode_steps, layout, kv_dtype, hot_vocab
    );
    let engine = Qwen4Engine::load(cfg)?;
    let mut df_cfg = Qwen4DFlash2Config::default_for(&resolved_dflash_dir);
    df_cfg.hot_vocab_size = hot_vocab;
    let dflash = Qwen4DFlash2Drafter::load(&engine, df_cfg)?;
    println!(
        "  Shared GPU Weights: target={:.3} GiB + DFlash2(4/6 NVFP4, hot={})={:.3} GiB = {:.3} GiB",
        engine.gpu_weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        dflash.hot_vocab_size(),
        dflash.vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        (engine.gpu_weight_bytes() + dflash.vram_bytes()) as f64 / (1024.0 * 1024.0 * 1024.0),
    );

    let filler_sentences = [
        "Section note: Blackwell sm_120a streaming multiprocessors execute QMMA.SF block-scaled FP8 matrix instructions at 838 TFLOPS while GDDR7 delivers 1,792 GB/s across a 512-bit bus.\n",
        "Architecture note: Qwen4-35B-A3B interleaves 30 Gated DeltaNet linear-recurrence layers with 10 QSA sparse attention layers using top-512 block selection over 4-token compressed index keys.\n",
        "Runtime note: Saturated-Union batched DFlash 2 drafts up to 8 tokens across all 64 concurrent streams in a single GPU pass and verifies them losslessly via 0.0000-TVD BlockVerify.\n",
        "System note: Every concurrent stream owns isolated FP32 GDN state, native fp4_e4m3_block16 QSA KV slots, 9-frame PLE conv rings, and elastic DFlash 2 SWA KV rings.\n",
    ];
    let filler_toks: Vec<Vec<u32>> = filler_sentences
        .iter()
        .map(|s| tok.encode_ordinary(s))
        .collect::<Result<Vec<_>>>()?;

    let prompt_templates: &[(&str, &str)] = &[
        (
            "Math",
            "\nSolve step by step: A train leaves station A at 60 km/h. Two hours later, a faster train leaves station A on the same track at 90 km/h. How many hours after the faster train departs will it catch up, and how far from station A will they meet? Then generalize for v1 < v2 and delay d.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
        ),
        (
            "Code",
            "\nWrite a clean Rust implementation of a lock-free ring buffer and a binary min-heap priority queue with decrease-key support, including unit tests.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n```rust\n",
        ),
        (
            "Struct",
            "\nReturn ONLY a strict valid JSON object defining an OpenAPI service manifest with `service`, `version`, `endpoints` (6 objects with `path`, `method`, `auth`, `rate_limit_rpm`), and `sla`.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n{\n",
        ),
        (
            "Reasoning",
            "\nWrite a detailed technical explanation of how GDDR7 bandwidth, NVFP4 MoE routing, Gated DeltaNet state recurrences, and sparse attention indexing interact in high-batch LLM serving.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
        ),
    ];

    let mut base_prompts: Vec<Vec<u32>> = Vec::with_capacity(prompt_templates.len());
    let pfx_base = tok.encode_with_special("<|im_start|>user\nReference context:\n")?;
    for (idx, &(_, sfx_str)) in prompt_templates.iter().enumerate() {
        let sfx = tok.encode_with_special(sfx_str)?;
        if conc_ctx <= pfx_base.len() + sfx.len() + 16 {
            base_prompts.push(tok.encode_with_special(&format!(
                "<|im_start|>user\n{}",
                sfx_str.trim_start_matches('\n')
            ))?);
        } else {
            let mut p = Vec::with_capacity(conc_ctx + 32);
            p.extend_from_slice(&pfx_base);
            let budget = conc_ctx.saturating_sub(pfx_base.len() + sfx.len());
            let mut added = 0usize;
            let mut si = idx;
            while added < budget {
                let f = &filler_toks[si % filler_toks.len()];
                let take = f.len().min(budget - added);
                p.extend_from_slice(&f[..take]);
                added += take;
                si += 1;
            }
            p.extend_from_slice(&sfx);
            base_prompts.push(p);
        }
    }

    // 1. Compute C=1 greedy baseline outputs (16 tokens) for live cross-stream bit-exactness verification!
    let iso_steps = 16usize;
    let short_prompts: Vec<Vec<u32>> = prompt_templates
        .iter()
        .map(|&(_, sfx_str)| {
            tok.encode_with_special(&format!(
                "<|im_start|>user\n{}",
                sfx_str.trim_start_matches('\n')
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut c1_iso_refs: Vec<Vec<u32>> = Vec::new();
    {
        let bcfg1 = Qwen4BatchConfig::for_concurrency(1, 256);
        let mut b1 = Qwen4BatchEngine::new(&engine, Some(&dflash), bcfg1)?;
        for sp in &short_prompts {
            let rep = b1.run_bench_conc(&[sp.clone()], iso_steps, 1, 0.0, 1.0)?;
            c1_iso_refs.push(rep.stream_outputs[0][..iso_steps].to_vec());
        }
    }

    println!(
        "\n{:<5} {:<16} {:>9} {:>9} {:>6} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7}",
        "C", "Mode", "Tot tok/s", "Str tok/s", "AL", "p50ms", "p95ms", "dft_ms", "ver_ms", "cmt_ms", "VRAM"
    );
    println!("{}", "-".repeat(104));

    for &c in &conc_levels {
        let bcfg = Qwen4BatchConfig::for_concurrency(c, max_seq_per_stream);
        let mut batch = Qwen4BatchEngine::new(&engine, Some(&dflash), bcfg)?;
        let prompts: Vec<Vec<u32>> = (0..c)
            .map(|s| base_prompts[s % base_prompts.len()].clone())
            .collect();

        // A. W=1 Plain batched baseline
        let rep_w1 = batch.run_bench_conc(&prompts, decode_steps.min(32), 1, 0.0, 1.0)?;
        println!(
            "{:<5} {:<16} {:>9.1} {:>9.1} {:>6.2} {:>7.2} {:>7.2} {:>7.2} {:>7.2} {:>7.2} {:>6.2}G",
            c,
            "Plain W=1 T=0",
            rep_w1.total_tok_per_s,
            rep_w1.per_stream_tok_per_s,
            rep_w1.mean_al,
            rep_w1.p50_step_ms,
            rep_w1.p95_step_ms,
            rep_w1.mean_draft_ms,
            rep_w1.mean_verify_ms,
            rep_w1.mean_commit_ms,
            rep_w1.total_vram_gib
        );

        // B. Batched Four-Over-Six NVFP4 DFlash 2 (T=0 & T=0.8 0.0000-TVD BlockVerify!)
        let widths: Vec<usize> = if (2..=8).contains(&fixed_w) {
            vec![fixed_w]
        } else if c >= 64 {
            vec![4, 6]
        } else if c >= 32 {
            vec![6, 8]
        } else {
            vec![6]
        };

        for &w in &widths {
            if c * w > 512 {
                continue;
            }
            let rep_g = batch.run_bench_conc(&prompts, decode_steps, w, 0.0, 1.0)?;
            println!(
                "{:<5} {:<16} {:>9.1} {:>9.1} {:>6.2} {:>7.2} {:>7.2} {:>7.2} {:>7.2} {:>7.2} {:>6.2}G",
                c,
                format!("DFlash2 W={w} T=0"),
                rep_g.total_tok_per_s,
                rep_g.per_stream_tok_per_s,
                rep_g.mean_al,
                rep_g.p50_step_ms,
                rep_g.p95_step_ms,
                rep_g.mean_draft_ms,
                rep_g.mean_verify_ms,
                rep_g.mean_commit_ms,
                rep_g.total_vram_gib
            );

            let rep_s = batch.run_bench_conc(&prompts, decode_steps, w, 0.8, 0.95)?;
            println!(
                "{:<5} {:<16} {:>9.1} {:>9.1} {:>6.2} {:>7.2} {:>7.2} {:>7.2} {:>7.2} {:>7.2} {:>6.2}G",
                c,
                format!("DFlash2 W={w} T=.8"),
                rep_s.total_tok_per_s,
                rep_s.per_stream_tok_per_s,
                rep_s.mean_al,
                rep_s.p50_step_ms,
                rep_s.p95_step_ms,
                rep_s.mean_draft_ms,
                rep_s.mean_verify_ms,
                rep_s.mean_commit_ms,
                rep_s.total_vram_gib
            );
        }

        // C. Live cross-stream bit-exactness check vs C=1 on C=32 / C=64!
        if c == 32 || c == 64 {
            let iso_prompts: Vec<Vec<u32>> = (0..c)
                .map(|s| short_prompts[s % short_prompts.len()].clone())
                .collect();
            let rep_iso = batch.run_bench_conc(&iso_prompts, iso_steps, 8, 0.0, 1.0)?;
            let exact = (0..c)
                .filter(|&s| {
                    rep_iso.stream_outputs[s].len() >= iso_steps
                        && rep_iso.stream_outputs[s][..iso_steps]
                            == c1_iso_refs[s % short_prompts.len()][..iso_steps]
                })
                .count();
            println!(
                "  [Cross-Stream Isolation C={c} DFlash2 W=8 T=0]: {exact}/{c} streams 100% BIT-EXACT vs C=1!"
            );
            anyhow::ensure!(exact == c, "C={c} cross-stream bit-exactness failed: {exact}/{c}");
        }
    }

    Ok(())
}
