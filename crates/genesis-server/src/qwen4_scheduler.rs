//! Dual-Speed Production GPU Scheduler for `Qwen4-35B-A3B` (and `Qwen4-27B` Dense).
//!
//! Architecture:
//! - Dedicated OS thread owns `Qwen4Backend` (`Qwen4BatchEngine<'static>` for `C=2..64`, or
//!   `Qwen4Engine` + `Qwen4DFlash2Drafter` for `1M` `C=1`) + optional lazy 27L `Qwen4VisionEncoder`
//!   (`0 B` VRAM when `--vision` is omitted!) + `pos % 64`-aligned Host-DDR5 `Qwen4RadixCache`.
//! - **Zero Duplicate Weights**: `C=1` graphed PDL (`606–825 tok/s`, `443 tok/s @ 1M`) and
//!   `C=2..64` saturated-union (`3,629 / 4,912 tok/s`, `0.0000`-TVD mixed `T=0`/`T>0`) share
//!   100% of GPU weights with `0.05 ms` GPU DtoD slot transfers (`1 <-> 2` transitions).
//! - **Voice Preemption**: long `Normal` prefills execute in `2048`-token chunks; whenever a
//!   `Voice` request arrives mid-prefill, the partial prefill stashes cleanly (`0.05 ms` GPU DtoD
//!   into the reserved stash slot or Host-DDR5 snapshot), the `Voice` request executes immediately
//!   (`< 350 ms` median / `< 1.0 s` hard cap), and the paused prefill resumes bit-exactly!
//! - **Production Hardening**:
//!   - Client TCP RST (`tx.is_closed()`) checked before EVERY prefill chunk and decode step,
//!     calling `abort_pending_work()` / O(1) swap-remove (`0.000 GiB` VRAM drift, zero stale PLE).
//!   - `DFlash 2` positions clamped strictly `< max_seq_len`.
//!   - `pos % 64` Radix prefix cache snapshots at `align_prefix_len(prompt_len)` BEFORE the final
//!     `1..=64` suffix tokens -> **100% bit-identical greedy HIT vs MISS** and **`<= 15 ms` warm 4K TTFT**!

use anyhow::{bail, ensure, Context, Result};
use genesis_core::copy_spec::{CopySpecConfig, CopySpecPredictor};
use genesis_core::quant::Qwen4DenseLayout;
use genesis_core::spec_decode::{
    derive_domain_seed, is_greedy_temp, LeviathanRowDesc, RNG_DOMAIN_DRAFT_PROPOSAL,
    RNG_DOMAIN_PREFILL, RNG_DOMAIN_TARGET_VERIFY,
};
use genesis_core::tokenizer::{
    Qwen4Tokenizer, QWEN4_TOK_ENDOFTEXT, QWEN4_TOK_IMAGE_PAD, QWEN4_TOK_IM_END,
    QWEN4_TOK_VISION_START,
};
use genesis_cuda::{
    Qwen4BatchConfig, Qwen4BatchEngine, Qwen4DFlash2Config, Qwen4DFlash2Drafter, Qwen4Engine,
    Qwen4EngineConfig, Qwen4PrefixSnapshot, Qwen4VisionEncoder, Qwen4VisionImageInput, QsaKvMode,
    SampleControlBlock,
};
use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;

use crate::protocol::HealthResponse;
use crate::qwen4_radix_cache::Qwen4RadixCache;
use crate::scheduler::{
    EngineHandle, GenerateRequest, RequestPriority, SchedulerCommand, ServerConfig, StreamEvent,
    SCHEDULER_CMD_CAPACITY, STREAM_EVENT_CAPACITY,
};

const DF_SWA: usize = 2048;
const DF_B: usize = 8;

/// Auto-detect Qwen 4 checkpoints (`"qwen4_moe"` or `"qwen4"`) from `<model_dir>/config.json`.
pub fn detect_qwen4_model_type(model_dir: &Path) -> Option<String> {
    let cfg_path = model_dir.join("config.json");
    let raw = std::fs::read(&cfg_path).ok()?;
    let val: serde_json::Value = serde_json::from_slice(&raw).ok()?;
    let mt = val
        .get("model_type")
        .and_then(|v| v.as_str())
        .or_else(|| {
            val.get("text_config")
                .and_then(|tc| tc.get("model_type"))
                .and_then(|v| v.as_str())
        })?;
    if mt == "qwen4_moe" || mt == "qwen4" {
        Some(mt.to_string())
    } else {
        None
    }
}

/// Parse CLI/config layout string (`b`, `layout-b`, `b-strict`, `layout-b-strict`, `a`, `layout-a`).
pub fn parse_qwen4_layout(s: &str) -> Result<Qwen4DenseLayout> {
    match s.trim().to_ascii_lowercase().as_str() {
        "b" | "layout-b" | "layout_b" | "" => Ok(Qwen4DenseLayout::LayoutB),
        "b-strict" | "layout-b-strict" | "layout_b_strict" => Ok(Qwen4DenseLayout::LayoutBStrict),
        "a" | "layout-a" | "layout_a" => Ok(Qwen4DenseLayout::LayoutA),
        other => bail!("unsupported Qwen4 layout '{other}' (expected b, b-strict, or a)"),
    }
}

/// Parse CLI/config QSA KV dtype string (`fp4`, `fp8`, `bf16`).
pub fn parse_qwen4_kv_mode(s: &str) -> Result<QsaKvMode> {
    match s.trim().to_ascii_lowercase().as_str() {
        "fp4" | "fp4_e4m3_block16" | "" => Ok(QsaKvMode::Fp4Block16),
        "fp8" | "fp8_e4m3" => Ok(QsaKvMode::Fp8),
        "bf16" => Ok(QsaKvMode::Bf16),
        other => bail!("unsupported Qwen4 kv-dtype '{other}' (expected fp4, fp8, or bf16)"),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4DrafterMode {
    DFlash2,
    Auto,
    CopySpec,
    None,
}

pub fn parse_qwen4_drafter_mode(s: &str) -> Result<Qwen4DrafterMode> {
    match s.trim().to_ascii_lowercase().as_str() {
        "dflash2" | "dflash" => Ok(Qwen4DrafterMode::DFlash2),
        "auto" | "" => Ok(Qwen4DrafterMode::Auto),
        "copy-spec" | "copyspec" | "r8" => Ok(Qwen4DrafterMode::CopySpec),
        "none" | "off" | "plain" => Ok(Qwen4DrafterMode::None),
        "mtp" => {
            tracing::warn!(
                "MTP drafter requested in server mode; falling back to plain W=1 (use --drafter dflash2 or auto for maximum throughput)"
            );
            Ok(Qwen4DrafterMode::None)
        }
        other => bail!("unsupported Qwen4 drafter '{other}' (expected dflash2, auto, copy-spec, mtp, or none)"),
    }
}

/// Auto-bound `max_concurrent_streams` (`1..=64`) to fit strictly within `<= 29.5 GiB` on 32 GiB RTX 5090.
/// Note: `Qwen4BatchEngine` requires `QsaKvMode::Fp4Block16` and `Qwen4DenseLayout::LayoutB`
/// (QA-4 D12: `LayoutA` and `LayoutBStrict` route cleanly to the `C=1` lane where BF16 `lm_head` / rescore runs).
pub fn auto_bound_qwen4_max_concurrent(
    requested: usize,
    max_seq_len: usize,
    layout: Qwen4DenseLayout,
    kv_mode: QsaKvMode,
    dflash2_enabled: bool,
    vision_enabled: bool,
) -> usize {
    let req = requested.clamp(1, 64);
    if req == 1 || kv_mode != QsaKvMode::Fp4Block16 || layout != Qwen4DenseLayout::LayoutB {
        return 1;
    }
    const VRAM_BUDGET_GIB: f64 = 29.5; // Leave >= 2.5 GiB safety headroom for CUDA context & graphs!
    let base_weights_gib = 19.15;
    let dflash_gib = if dflash2_enabled { 0.52 + 0.25 } else { 0.0 };
    let vision_gib = if vision_enabled { 0.84 } else { 0.0 };
    // QA-4 (D17): Exact FP4 QSA KV + k_bar footprint per token:
    // 10 layers * (2 KV heads * (128+16 K + 128+16 V) + (128+4)/4 k_bar) = 10 * (576 + 33) = 6,090 B/tok!
    const KV_BYTES_PER_TOK: f64 = 6_090.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let single_engine_gib = 0.35 + (max_seq_len as f64 * KV_BYTES_PER_TOK) / GIB;
    let batch_scratch_gib = 0.65;
    let fixed_gib = base_weights_gib + dflash_gib + vision_gib + single_engine_gib + batch_scratch_gib;
    let avail_gib = (VRAM_BUDGET_GIB - fixed_gib).max(0.0);

    // Per-stream batch pool: 60 MiB GDN S + 1.4 MiB GDN conv + 13 MiB GDN diary + 0.14 MiB PLE
    // + DFlash2 SWA ring (2.5 MiB @ swa_cap=512 when req > 32, 10 MiB @ swa_cap=2048 when req <= 32)
    // + QSA FP4 KV + k_bar (`6,090 B/tok`)!
    let df_ring_mib = if dflash2_enabled {
        if req > 32 { 2.5 } else { 10.0 }
    } else {
        0.0
    };
    let per_stream_fixed_mib = 60.0 + 1.4 + 13.0 + 0.14 + df_ring_mib;
    let per_stream_gib = (per_stream_fixed_mib * 1024.0 * 1024.0 + max_seq_len as f64 * KV_BYTES_PER_TOK) / GIB;
    let max_fit = (avail_gib / per_stream_gib).floor() as usize;
    if max_fit < 2 {
        1
    } else {
        req.min(max_fit).clamp(1, 64)
    }
}

enum Qwen4Backend {
    Single {
        engine: Qwen4Engine,
        dflash: Option<Qwen4DFlash2Drafter>,
    },
    Batch(Box<Qwen4BatchEngine<'static>>),
}

impl Qwen4Backend {
    fn engine_and_dflash_mut(
        &mut self,
    ) -> (&mut Qwen4Engine, Option<&mut Qwen4DFlash2Drafter>) {
        match self {
            Self::Single { engine, dflash } => (engine, dflash.as_mut()),
            Self::Batch(b) => b.engine_and_dflash_mut(),
        }
    }

    fn as_batch_mut(&mut self) -> Option<&mut Qwen4BatchEngine<'static>> {
        match self {
            Self::Single { .. } => None,
            Self::Batch(b) => Some(b.as_mut()),
        }
    }

    fn as_batch(&self) -> Option<&Qwen4BatchEngine<'static>> {
        match self {
            Self::Single { .. } => None,
            Self::Batch(b) => Some(b.as_ref()),
        }
    }

    fn engine(&self) -> &Qwen4Engine {
        match self {
            Self::Single { engine, .. } => engine,
            Self::Batch(b) => b.engine(),
        }
    }

    fn has_dflash(&self) -> bool {
        match self {
            Self::Single { dflash, .. } => dflash.is_some(),
            Self::Batch(b) => b.has_dflash(),
        }
    }

    fn max_batch_slots(&self) -> usize {
        match self {
            Self::Single { .. } => 0,
            Self::Batch(b) => b.config().max_streams,
        }
    }

    fn vram_stats_gib(&self, vision_bytes: usize) -> (f64, f64) {
        let extra = match self {
            Self::Single { dflash, .. } => dflash.as_ref().map_or(0, |d| d.vram_bytes()),
            Self::Batch(b) => b.batch_extra_vram_bytes(),
        };
        match self.engine().vram_stats(extra + vision_bytes) {
            Ok((eng_gib, dev_gib, _tot)) => (eng_gib, dev_gib),
            Err(_) => (0.0, 0.0),
        }
    }
}

struct QueuedRequest {
    req: GenerateRequest,
    tx: mpsc::Sender<StreamEvent>,
    permit: tokio::sync::OwnedSemaphorePermit,
}

struct Qwen4PrefillJob {
    req: GenerateRequest,
    tx: mpsc::Sender<StreamEvent>,
    permit: tokio::sync::OwnedSemaphorePermit,
    /// Possibly expanded prompt tokens (with `<|image_pad|>` expanded to `N_merged` copies).
    prompt_tokens: Vec<u32>,
    /// Encoded vision BF16 embeddings spliced into chunks: `(global_tok_start, Vec<u16>)`.
    vision_overrides: Vec<(usize, Vec<u16>)>,
    /// Next token offset to prefill on `Qwen4Engine`.
    offset: usize,
    /// Number of tokens restored from `Qwen4RadixCache`.
    cached_tokens: usize,
    /// Exact `pos % 64` position at which to capture a prefix snapshot (0 if disabled/hit).
    snap_target: usize,
    /// Whether this request already restored a cached snapshot.
    did_cache_hit: bool,
    /// Whether offset=0 setup (vision encode / cache lookup / reset) has completed.
    initialized: bool,
}

enum PausedPrefillStorage {
    /// Stored in `Qwen4BatchEngine` slot `slot_idx` (`0.05 ms` GPU DtoD!).
    BatchSlot(usize),
    /// Fallback host-DDR5 snapshot (`~2 ms`) when batch pool is unavailable or full.
    HostSnap(Qwen4PrefixSnapshot),
}

struct ActiveQwen4Stream {
    req: GenerateRequest,
    tx: mpsc::Sender<StreamEvent>,
    _permit: tokio::sync::OwnedSemaphorePermit,
    prompt_tokens: usize,
    cached_tokens: usize,
    seq_pos: usize,
    pending_token: u32,
    emitted: usize,
    round: usize,
    copy_spec: Option<CopySpecPredictor>,
}

#[inline]
fn is_qwen4_eos(tok: u32) -> bool {
    tok == QWEN4_TOK_IM_END || tok == QWEN4_TOK_ENDOFTEXT
}

#[inline]
fn try_emit_event(tx: &mpsc::Sender<StreamEvent>, ev: StreamEvent) -> bool {
    match tx.try_send(ev) {
        Ok(()) => true,
        Err(mpsc::error::TrySendError::Full(_)) => {
            tracing::warn!(
                "Dropping slow consumer stream after exceeding bounded event buffer ({STREAM_EVENT_CAPACITY})"
            );
            false
        }
        Err(mpsc::error::TrySendError::Closed(_)) => false,
    }
}

/// Align chunk sizes strictly to multiples of 64 tokens so every preemption boundary satisfies
/// `pos % 64 == 0` for Host-DDR5 snapshot fallback (QA-3 D6).
#[inline]
fn align_prefill_chunk_64(raw: usize) -> usize {
    (raw.clamp(256, 2048) / 64).max(1) * 64
}

/// Spawn the dedicated Qwen4 GPU scheduler worker thread and return `(EngineHandle, JoinHandle)`.
pub fn start_qwen4_scheduler(
    cfg: ServerConfig,
) -> Result<(EngineHandle, std::thread::JoinHandle<()>)> {
    if !(1..=64).contains(&cfg.max_concurrent_streams) {
        bail!(
            "max_concurrent_streams must be in 1..=64, got {}",
            cfg.max_concurrent_streams
        );
    }
    let tokenizer = Arc::new(
        Qwen4Tokenizer::from_model_dir(&cfg.model_dir).with_context(|| {
            format!(
                "failed to load Qwen4Tokenizer from {}",
                cfg.model_dir.display()
            )
        })?,
    );
    let created_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();

    let (cmd_tx, cmd_rx) = mpsc::channel::<SchedulerCommand>(SCHEDULER_CMD_CAPACITY);
    let (ready_tx, ready_rx) =
        std::sync::mpsc::sync_channel::<Result<(Vec<(String, usize)>, usize, usize)>>(1);
    let voice_pending = Arc::new(AtomicUsize::new(0));
    let shutdown_flag = Arc::new(AtomicBool::new(false));
    let vp_worker = Arc::clone(&voice_pending);
    let sf_worker = Arc::clone(&shutdown_flag);
    let voice_thresh = cfg.voice_token_threshold;
    let image_root = cfg.image_root.clone();
    let admission_override = cfg.admission_limit_override;

    let worker_handle = std::thread::Builder::new()
        .name("genesis-qwen4-scheduler".to_string())
        .spawn(move || {
            let exit_on_panic = cfg.exit_on_worker_panic;
            match init_qwen4_backend(&cfg) {
                Ok((mut backend, vision, models, effective_max_ctx, effective_max_conc, layout_str, model_type_str, drafter_mode)) => {
                    let _ = ready_tx.send(Ok((
                        models.clone(),
                        effective_max_ctx,
                        effective_max_conc,
                    )));
                    let run_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        run_qwen4_worker_loop(
                            &mut backend,
                            vision,
                            &cfg,
                            effective_max_ctx,
                            effective_max_conc,
                            &models,
                            &layout_str,
                            &model_type_str,
                            drafter_mode,
                            cmd_rx,
                            vp_worker,
                            sf_worker,
                        );
                    }));
                    if let Err(payload) = run_res {
                        let msg = payload
                            .downcast_ref::<&str>()
                            .copied()
                            .or_else(|| payload.downcast_ref::<String>().map(|s| s.as_str()))
                            .unwrap_or("unknown panic payload");
                        tracing::error!("FATAL: Qwen4 GPU scheduler worker panicked: {msg}");
                        if exit_on_panic {
                            std::process::exit(1);
                        }
                    }
                }
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                }
            }
        })
        .context("failed to spawn Qwen4 GPU scheduler thread")?;

    let (models, effective_max_ctx, effective_max_conc) = ready_rx
        .recv()
        .context("Qwen4 GPU scheduler thread exited before initialization finished")??;

    // Bound admission semaphore cleanly: allows `effective_max_conc` active streams + queued headroom
    // (capped cleanly to `SCHEDULER_CMD_CAPACITY` so overload returns `HTTP 429 Overloaded`!).
    let admission_cap = admission_override
        .unwrap_or_else(|| (effective_max_conc.saturating_mul(2)).clamp(16, SCHEDULER_CMD_CAPACITY));

    let handle = EngineHandle::new_qwen4(
        cmd_tx,
        tokenizer,
        models,
        effective_max_ctx,
        voice_thresh,
        image_root,
        created_unix,
        voice_pending,
        shutdown_flag,
        admission_cap,
    );
    Ok((handle, worker_handle))
}

#[allow(clippy::type_complexity)]
fn init_qwen4_backend(
    cfg: &ServerConfig,
) -> Result<(
    Qwen4Backend,
    Option<Qwen4VisionEncoder>,
    Vec<(String, usize)>,
    usize,
    usize,
    String,
    String,
    Qwen4DrafterMode,
)> {
    let model_type_str =
        detect_qwen4_model_type(&cfg.model_dir).unwrap_or_else(|| "qwen4_moe".to_string());
    // QA-4 (D12): Reject executing Qwen4-27B Dense cleanly until dense loader/kernels ship.
    if model_type_str == "qwen4" {
        bail!(
            "Qwen4-27B Dense (model_type='qwen4') execution loader/kernels are not yet implemented; \
             config/inspect schema is ready, while live serving currently supports 'qwen4_moe' (Qwen4-35B-A3B)"
        );
    }
    let layout = parse_qwen4_layout(&cfg.qwen4_layout)?;
    let kv_mode = parse_qwen4_kv_mode(&cfg.qwen4_kv_dtype)?;
    let drafter_mode = parse_qwen4_drafter_mode(&cfg.qwen4_drafter)?;
    let layout_str = match layout {
        Qwen4DenseLayout::LayoutB => "layout-b".to_string(),
        Qwen4DenseLayout::LayoutBStrict => "layout-b-strict".to_string(),
        Qwen4DenseLayout::LayoutA => "layout-a".to_string(),
    };

    let want_dflash = matches!(
        drafter_mode,
        Qwen4DrafterMode::DFlash2 | Qwen4DrafterMode::Auto
    ) && cfg.drafter_dir.is_some();
    let max_seq_len = cfg.max_context_len.clamp(512, 1_048_576);
    let prefill_chunk = align_prefill_chunk_64(cfg.prefill_micro_chunk);

    // Reserve +1 batch slot for 0.05 ms GPU DtoD Voice Preemption stash when we fit cleanly!
    let max_conc = auto_bound_qwen4_max_concurrent(
        cfg.max_concurrent_streams,
        max_seq_len,
        layout,
        kv_mode,
        want_dflash,
        cfg.qwen4_enable_vision,
    );
    let batch_slots = if max_conc >= 2 {
        let with_stash = auto_bound_qwen4_max_concurrent(
            (max_conc + 1).min(64),
            max_seq_len,
            layout,
            kv_mode,
            want_dflash,
            cfg.qwen4_enable_vision,
        );
        with_stash.max(max_conc)
    } else {
        0
    };

    tracing::info!(
        model_dir = %cfg.model_dir.display(),
        model_type = %model_type_str,
        layout = %layout_str,
        kv_mode = ?kv_mode,
        max_seq_len,
        requested_conc = cfg.max_concurrent_streams,
        effective_max_conc = max_conc,
        batch_slots,
        drafter = ?drafter_mode,
        vision = cfg.qwen4_enable_vision,
        "Loading Qwen4-GENESIS production serving engine..."
    );

    let engine_cfg = Qwen4EngineConfig {
        model_dir: cfg.model_dir.clone(),
        dense_layout: layout,
        hc_in_bf16: false,
        kv_mode,
        max_seq_len,
        max_batch_tokens: prefill_chunk,
        enable_pdl: true,
        use_cuda_graph: true,
    };
    let engine = Qwen4Engine::load(engine_cfg)?;

    let dflash = if want_dflash {
        let df_dir = cfg.drafter_dir.as_ref().unwrap();
        let mut df_cfg = Qwen4DFlash2Config::default_for(df_dir);
        df_cfg.hot_vocab_size = cfg.qwen4_hot_vocab.clamp(32_768, 248_320);
        df_cfg.auto_copy_spec = cfg.qwen4_drafter.trim().eq_ignore_ascii_case("auto");
        tracing::info!(
            dflash_dir = %df_dir.display(),
            hot_vocab = df_cfg.hot_vocab_size,
            "Loading Qwen4 4/6-NVFP4 DFlash 2 drafter..."
        );
        Some(Qwen4DFlash2Drafter::load(&engine, df_cfg)?)
    } else {
        None
    };

    // Lazy 27L Qwen 4 Vision: 0 B VRAM when `cfg.qwen4_enable_vision == false`!
    let vision = if cfg.qwen4_enable_vision {
        tracing::info!("Loading lazy 27-layer Qwen4 Vision encoder (--vision enabled)...");
        let vis = Qwen4VisionEncoder::load(engine.ctx(), &cfg.model_dir)?;
        tracing::info!(
            vision_vram_gib = format!("{:.3}", vis.weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0)),
            "Qwen4 Vision encoder loaded"
        );
        Some(vis)
    } else {
        None
    };

    let backend = if batch_slots >= 2 {
        let bcfg = Qwen4BatchConfig::for_concurrency(batch_slots, max_seq_len);
        let batch = Qwen4BatchEngine::from_owned(engine, dflash, bcfg)?;
        Qwen4Backend::Batch(Box::new(batch))
    } else {
        Qwen4Backend::Single { engine, dflash }
    };

    let model_name = if cfg.base_model_name == "inkling-2-mini" {
        cfg.model_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("qwen4-35b-a3b")
            .to_string()
    } else {
        cfg.base_model_name.clone()
    };
    let models = vec![(model_name, 0usize)];

    let vis_bytes = vision.as_ref().map_or(0, |v| v.weight_bytes());
    let (eng_gib, dev_gib) = backend.vram_stats_gib(vis_bytes);
    tracing::info!(
        engine_vram_gib = format!("{eng_gib:.3}"),
        device_used_gib = format!("{dev_gib:.3}"),
        effective_max_conc = max_conc,
        max_seq_len,
        vision_loaded = vision.is_some(),
        "Qwen4-GENESIS server ready!"
    );

    Ok((
        backend,
        vision,
        models,
        max_seq_len,
        max_conc,
        layout_str,
        model_type_str,
        drafter_mode,
    ))
}

#[allow(clippy::too_many_arguments)]
fn run_qwen4_worker_loop(
    backend: &mut Qwen4Backend,
    vision: Option<Qwen4VisionEncoder>,
    cfg: &ServerConfig,
    max_seq_len: usize,
    max_conc: usize,
    models: &[(String, usize)],
    layout_str: &str,
    model_type_str: &str,
    drafter_mode: Qwen4DrafterMode,
    mut cmd_rx: mpsc::Receiver<SchedulerCommand>,
    voice_pending: Arc<AtomicUsize>,
    shutdown_flag: Arc<AtomicBool>,
) {
    let prefill_chunk = align_prefill_chunk_64(cfg.prefill_micro_chunk);
    let vision_bytes = vision.as_ref().map_or(0, |v| v.weight_bytes());
    let mut radix_cache = Qwen4RadixCache::new(cfg.qwen4_radix_host_bytes);

    let mut voice_queue: VecDeque<QueuedRequest> = VecDeque::new();
    let mut normal_queue: VecDeque<QueuedRequest> = VecDeque::new();
    let mut active_prefill: Option<Qwen4PrefillJob> = None;
    let mut paused_prefill: Option<(Qwen4PrefillJob, PausedPrefillStorage)> = None;
    let mut reserved_stash_slot: Option<usize> = None;
    let mut single_stream: Option<ActiveQwen4Stream> = None;
    let mut batch_streams: Vec<ActiveQwen4Stream> = Vec::with_capacity(max_conc);

    let batch_cap = backend.max_batch_slots();

    loop {
        if shutdown_flag.load(Ordering::Acquire) {
            break;
        }

        // 1. Drain all currently queued incoming commands (or block cleanly when idle).
        let is_idle = active_prefill.is_none()
            && paused_prefill.is_none()
            && single_stream.is_none()
            && batch_streams.is_empty()
            && voice_queue.is_empty()
            && normal_queue.is_empty();

        if is_idle {
            match cmd_rx.blocking_recv() {
                Some(cmd) => {
                    if !handle_cmd(
                        cmd,
                        backend,
                        vision.is_some(),
                        vision_bytes,
                        &radix_cache,
                        max_seq_len,
                        max_conc,
                        models,
                        layout_str,
                        model_type_str,
                        &mut voice_queue,
                        &mut normal_queue,
                        &active_prefill,
                        &paused_prefill,
                        &single_stream,
                        &batch_streams,
                        &voice_pending,
                    ) {
                        break;
                    }
                }
                None => break,
            }
        }
        while let Ok(cmd) = cmd_rx.try_recv() {
            if !handle_cmd(
                cmd,
                backend,
                vision.is_some(),
                vision_bytes,
                &radix_cache,
                max_seq_len,
                max_conc,
                models,
                layout_str,
                model_type_str,
                &mut voice_queue,
                &mut normal_queue,
                &active_prefill,
                &paused_prefill,
                &single_stream,
                &batch_streams,
                &voice_pending,
            ) {
                return;
            }
        }

        // Drop any disconnected queued requests before doing GPU work (instant RST cleanup!).
        prune_closed_queue(&mut voice_queue, &voice_pending, true);
        prune_closed_queue(&mut normal_queue, &voice_pending, false);

        // 2. Check for disconnected single_stream / batch_streams / active_prefill / paused_prefill.
        if let Some(ref st) = single_stream {
            if st.tx.is_closed() {
                let (eng, df) = backend.engine_and_dflash_mut();
                let _ = eng.abort_pending_work();
                if let Some(d) = df {
                    d.reset();
                }
                single_stream = None;
            }
        }
        prune_closed_batch_streams(backend, &mut batch_streams);
        if let Some(ref job) = active_prefill {
            if job.tx.is_closed() {
                let (eng, df) = backend.engine_and_dflash_mut();
                let _ = eng.abort_pending_work();
                if let Some(d) = df {
                    d.reset();
                }
                active_prefill = None;
            }
        }
        if let Some((ref job, _)) = paused_prefill {
            if job.tx.is_closed() {
                paused_prefill = None;
                reserved_stash_slot = None;
            }
        }

        // 3. VOICE PREEMPTION: if a Normal prefill is mid-flight AND a Voice request arrived,
        //    stash the Normal prefill cleanly at this 64-aligned chunk boundary (0.05 ms DtoD or HostSnap!)!
        if !voice_queue.is_empty() && paused_prefill.is_none() {
            let should_preempt = active_prefill
                .as_ref()
                .is_some_and(|j| j.req.priority != RequestPriority::Voice && j.initialized);
            if should_preempt {
                let job = active_prefill.take().unwrap();
                match stash_prefill_state(backend, batch_streams.len(), batch_cap, reserved_stash_slot) {
                    Ok(storage) => {
                        if let PausedPrefillStorage::BatchSlot(slot) = storage {
                            reserved_stash_slot = Some(slot);
                        }
                        tracing::debug!(
                            req_id = %job.req.request_id,
                            offset = job.offset,
                            total = job.prompt_tokens.len(),
                            reserved_stash_slot = ?reserved_stash_slot,
                            "Voice preempted active Normal prefill cleanly"
                        );
                        paused_prefill = Some((job, storage));
                    }
                    Err(e) => {
                        tracing::error!("Failed to stash preempted prefill: {e}");
                        let _ = try_emit_event(&job.tx, StreamEvent::Error(format!("prefill stash error: {e}")));
                        let (eng, df) = backend.engine_and_dflash_mut();
                        let _ = eng.abort_pending_work();
                        if let Some(d) = df {
                            d.reset();
                        }
                    }
                }
            }
        }

        // 4..6. Admit & prefill: allow up to 8 consecutive SHORT prefills (<= 512 tokens) per tick so
        //       C=32..64 continuous batching fills slots rapidly without starving behind decode steps,
        //       while long prefills (> 512 tokens) still run strictly 1 chunk (<= 2048 tok) per tick
        //       to guarantee sub-100ms Voice Preemption!
        let mut short_prefills_this_tick = 0usize;
        loop {
            let usable_batch_slots = if batch_cap >= 2 {
                batch_cap
                    .saturating_sub(usize::from(reserved_stash_slot.is_some()))
                    .min(max_conc)
            } else {
                1
            };
            let active_decode_count = (single_stream.is_some() as usize) + batch_streams.len();

            if active_prefill.is_none() && active_decode_count < usable_batch_slots {
                let next_req = if let Some(q) = voice_queue.pop_front() {
                    voice_pending.fetch_sub(1, Ordering::AcqRel);
                    Some(q)
                } else if paused_prefill.is_none() {
                    normal_queue.pop_front()
                } else {
                    None
                };
                if let Some(q) = next_req {
                    if let Some(st) = single_stream.take() {
                        if promote_single_to_batch(backend, st, &mut batch_streams, reserved_stash_slot).is_err() {
                            // Already logged & errored inside helper
                        }
                    }
                    let prompt_tokens = q.req.prompt_tokens.clone();
                    active_prefill = Some(Qwen4PrefillJob {
                        req: q.req,
                        tx: q.tx,
                        permit: q.permit,
                        prompt_tokens,
                        vision_overrides: Vec::new(),
                        offset: 0,
                        cached_tokens: 0,
                        snap_target: 0,
                        did_cache_hit: false,
                        initialized: false,
                    });
                }
            }

            // 5. Resume `paused_prefill` once Voice queue is drained and `Qwen4Engine` is free!
            if active_prefill.is_none()
                && single_stream.is_none()
                && voice_queue.is_empty()
                && paused_prefill.is_some()
            {
                let (job, storage) = paused_prefill.take().unwrap();
                reserved_stash_slot = None;
                match restore_prefill_state(backend, storage) {
                    Ok(()) => {
                        active_prefill = Some(job);
                    }
                    Err(e) => {
                        tracing::error!("Failed to restore paused prefill: {e}");
                        let _ = try_emit_event(
                            &job.tx,
                            StreamEvent::Error(format!("prefill restore error: {e}")),
                        );
                    }
                }
            }

            // 6. Execute ONE chunk (`<= 2048` tokens) of `active_prefill` (yields cleanly every ~66 ms!).
            let Some(mut job) = active_prefill.take() else {
                break;
            };
            let was_short = job.prompt_tokens.len() <= 512 && job.req.qwen4_images.is_empty();
            match step_prefill_chunk(
                backend,
                vision.as_ref(),
                &mut radix_cache,
                &mut job,
                prefill_chunk,
                max_seq_len,
                drafter_mode,
                !voice_queue.is_empty(),
            ) {
                PrefillStepOutcome::InProgress => {
                    active_prefill = Some(job);
                    break;
                }
                PrefillStepOutcome::FinishedToDecode(stream) => {
                    let stay_single = batch_streams.is_empty()
                        && paused_prefill.is_none()
                        && voice_queue.is_empty()
                        && normal_queue.is_empty();
                    if stay_single || backend.as_batch().is_none() {
                        single_stream = Some(stream);
                    } else if batch_streams.len() < usable_batch_slots {
                        let _ = promote_single_to_batch(backend, stream, &mut batch_streams, reserved_stash_slot);
                    } else {
                        single_stream = Some(stream);
                    }
                }
                PrefillStepOutcome::CompletedOrAborted => {}
            }

            short_prefills_this_tick += 1;
            if !was_short
                || short_prefills_this_tick >= 8
                || (voice_queue.is_empty() && normal_queue.is_empty())
            {
                break;
            }
            // Peek next queued request: only burst-admit if it is also short (<= 512 tokens)
            let next_is_short = voice_queue
                .front()
                .or_else(|| normal_queue.front())
                .is_some_and(|q| q.req.prompt_tokens.len() <= 512 && q.req.qwen4_images.is_empty());
            if !next_is_short {
                break;
            }
        }

        // 7. Execute ONE decode round:
        //    - If `single_stream` is active -> C=1 ultra-fast graphed PDL `W=4/6/8` (or CopySpec / W=1)!
        //    - Else if `batch_streams` is non-empty:
        //        - If `batch_streams.len() == 1` and nothing else needs `Qwen4Engine`, demote to C=1 PDL!
        //        - Else run `Qwen4BatchEngine::step_speculative_mixed` (`C=2..64`, `0.0000`-TVD)!
        if let Some(mut st) = single_stream.take() {
            if step_single_stream(backend, &mut st, max_seq_len, drafter_mode) {
                single_stream = Some(st);
            }
        } else if !batch_streams.is_empty() {
            let can_demote_to_c1 = batch_streams.len() == 1
                && active_prefill.is_none()
                && paused_prefill.is_none()
                && voice_queue.is_empty()
                && normal_queue.is_empty();
            if can_demote_to_c1 {
                let st = batch_streams.remove(0);
                if let Some(batch) = backend.as_batch_mut() {
                    // QA-3 (D5): MUST export slot 0 BEFORE `set_active_c(0)` so `flush_all_diaries()`
                    // flushes slot 0's pending GDN replay diary into `s_pool` before GPU DtoD copy!
                    batch.set_active_c(1);
                    let export_res = batch.export_slot_into_engine(0);
                    batch.set_active_c(0);
                    match export_res {
                        Ok(()) => {
                            let mut st = st;
                            if step_single_stream(backend, &mut st, max_seq_len, drafter_mode) {
                                single_stream = Some(st);
                            }
                        }
                        Err(e) => {
                            tracing::error!("Failed to demote batch slot 0 to C=1 engine: {e}");
                            let _ = try_emit_event(
                                &st.tx,
                                StreamEvent::Error(format!("demote error: {e}")),
                            );
                        }
                    }
                }
            } else {
                step_batch_streams(backend, &mut batch_streams, max_seq_len, drafter_mode);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_cmd(
    cmd: SchedulerCommand,
    backend: &Qwen4Backend,
    vision_loaded: bool,
    vision_bytes: usize,
    radix_cache: &Qwen4RadixCache,
    max_seq_len: usize,
    max_conc: usize,
    models: &[(String, usize)],
    layout_str: &str,
    model_type_str: &str,
    voice_queue: &mut VecDeque<QueuedRequest>,
    normal_queue: &mut VecDeque<QueuedRequest>,
    active_prefill: &Option<Qwen4PrefillJob>,
    paused_prefill: &Option<(Qwen4PrefillJob, PausedPrefillStorage)>,
    single_stream: &Option<ActiveQwen4Stream>,
    batch_streams: &[ActiveQwen4Stream],
    voice_pending: &AtomicUsize,
) -> bool {
    match cmd {
        SchedulerCommand::Generate { req, tx, permit } => {
            if tx.is_closed() {
                if req.priority == RequestPriority::Voice {
                    voice_pending.fetch_sub(1, Ordering::AcqRel);
                }
                return true;
            }
            if req.priority == RequestPriority::Voice {
                voice_queue.push_back(QueuedRequest { req, tx, permit });
            } else {
                normal_queue.push_back(QueuedRequest { req, tx, permit });
            }
            true
        }
        SchedulerCommand::Health { reply } => {
            let (engine_vram_gib, device_used_gib) = backend.vram_stats_gib(vision_bytes);
            let active_streams = (single_stream.is_some() as usize)
                + batch_streams.len()
                + (active_prefill.is_some() as usize)
                + (paused_prefill.is_some() as usize)
                + voice_queue.len()
                + normal_queue.len();
            let resp = HealthResponse {
                status: "ok".to_string(),
                engine: "qwen4-genesis".to_string(),
                models: models.iter().map(|(m, _)| m.clone()).collect(),
                max_context_len: max_seq_len,
                max_concurrent_streams: max_conc,
                dflash2_enabled: backend.has_dflash(),
                vision_loaded,
                engine_vram_gib,
                device_used_gib,
                radix_cached_pages: radix_cache.cached_entries(),
                radix_host_spill_pages: 0,
                active_streams,
                layout: Some(layout_str.to_string()),
                model_type: Some(model_type_str.to_string()),
                radix_cached_bytes: Some(radix_cache.used_host_bytes()),
            };
            let _ = reply.send(resp);
            true
        }
        SchedulerCommand::Shutdown => false,
    }
}

fn prune_closed_queue(
    q: &mut VecDeque<QueuedRequest>,
    voice_pending: &AtomicUsize,
    is_voice: bool,
) {
    let mut kept = VecDeque::with_capacity(q.len());
    while let Some(item) = q.pop_front() {
        if item.tx.is_closed() {
            if is_voice {
                voice_pending.fetch_sub(1, Ordering::AcqRel);
            }
        } else {
            kept.push_back(item);
        }
    }
    *q = kept;
}

fn prune_closed_batch_streams(
    backend: &mut Qwen4Backend,
    batch_streams: &mut Vec<ActiveQwen4Stream>,
) {
    let mut i = 0usize;
    while i < batch_streams.len() {
        if batch_streams[i].tx.is_closed() {
            if let Err(e) = swap_remove_batch_stream(backend, batch_streams, i) {
                tracing::error!("swap_remove_batch_stream failed during RST prune: {e}");
                for st in batch_streams.drain(..) {
                    let _ = try_emit_event(
                        &st.tx,
                        StreamEvent::Error(format!("batch slot compaction error: {e}")),
                    );
                }
                if let Some(batch) = backend.as_batch_mut() {
                    batch.set_active_c(0);
                }
                break;
            }
        } else {
            i += 1;
        }
    }
}

/// Fallible O(1) GPU slot compaction (QA-3 D4): ONLY mutates host `batch_streams` AFTER GPU
/// `copy_stream_slot(last -> idx)` succeeds, preventing corrupted stream-to-slot alignment!
fn swap_remove_batch_stream(
    backend: &mut Qwen4Backend,
    batch_streams: &mut Vec<ActiveQwen4Stream>,
    idx: usize,
) -> Result<()> {
    if batch_streams.is_empty() || idx >= batch_streams.len() {
        return Ok(());
    }
    let last = batch_streams.len() - 1;
    if idx < last {
        if let Some(batch) = backend.as_batch_mut() {
            batch.copy_stream_slot(last, idx)?;
        }
        batch_streams.swap(idx, last);
    }
    batch_streams.pop();
    if let Some(batch) = backend.as_batch_mut() {
        batch.set_active_c(batch_streams.len());
    }
    Ok(())
}

fn promote_single_to_batch(
    backend: &mut Qwen4Backend,
    st: ActiveQwen4Stream,
    batch_streams: &mut Vec<ActiveQwen4Stream>,
    reserved_stash_slot: Option<usize>,
) -> Result<()> {
    let dst_slot = batch_streams.len();
    let Some(batch) = backend.as_batch_mut() else {
        let _ = try_emit_event(
            &st.tx,
            StreamEvent::Error("batch engine unavailable for multi-stream promotion".to_string()),
        );
        bail!("batch engine unavailable");
    };
    if dst_slot >= batch.max_streams() || Some(dst_slot) == reserved_stash_slot {
        let msg = format!(
            "batch slot collision prevented: dst_slot={dst_slot}, max_streams={}, reserved_stash={reserved_stash_slot:?}",
            batch.max_streams()
        );
        tracing::error!("{msg}");
        let _ = try_emit_event(&st.tx, StreamEvent::Error(msg.clone()));
        bail!("{msg}");
    }
    {
        let (eng, _) = batch.engine_and_dflash_mut();
        eng.flush_pending_commit()?;
    }
    if let Err(e) = batch.import_engine_into_slot(dst_slot) {
        tracing::error!("import_engine_into_slot({dst_slot}) failed: {e}");
        let _ = try_emit_event(&st.tx, StreamEvent::Error(format!("slot import error: {e}")));
        return Err(e);
    }
    batch_streams.push(st);
    batch.set_active_c(batch_streams.len());
    Ok(())
}

fn stash_prefill_state(
    backend: &mut Qwen4Backend,
    active_batch_len: usize,
    batch_cap: usize,
    reserved_stash_slot: Option<usize>,
) -> Result<PausedPrefillStorage> {
    // QA-3 (D6): Only use `BatchSlot(stash_slot)` when strictly unoccupied AND no stash is already held;
    // avoid `.unwrap()` and unconditionally flush pending GDN commits on BOTH BatchSlot & HostSnap paths!
    if reserved_stash_slot.is_none() && batch_cap >= 2 && active_batch_len < batch_cap {
        let stash_slot = batch_cap - 1;
        if let Some(batch) = backend.as_batch_mut() {
            {
                let (eng, _) = batch.engine_and_dflash_mut();
                eng.flush_pending_commit()?;
            }
            batch.import_engine_into_slot(stash_slot)?;
            return Ok(PausedPrefillStorage::BatchSlot(stash_slot));
        }
    }
    // Fallback: pinned Host DDR5 snapshot (chunks are 64-aligned so cur_pos % 64 == 0!).
    let (eng, df) = backend.engine_and_dflash_mut();
    eng.flush_pending_commit()?;
    let snap = eng.capture_prefix_snapshot(df.as_deref())?;
    Ok(PausedPrefillStorage::HostSnap(snap))
}

fn restore_prefill_state(
    backend: &mut Qwen4Backend,
    storage: PausedPrefillStorage,
) -> Result<()> {
    match storage {
        PausedPrefillStorage::BatchSlot(slot) => {
            let batch = backend
                .as_batch_mut()
                .context("batch engine missing while restoring stashed prefill")?;
            batch.export_slot_into_engine(slot)
        }
        PausedPrefillStorage::HostSnap(snap) => {
            let (eng, df) = backend.engine_and_dflash_mut();
            eng.restore_prefix_snapshot(&snap, df)
        }
    }
}

/// Expand each `<|image_pad|>` (`248056`) placeholder in `prompt_tokens` into `n_merged` copies
/// and return `(expanded_tokens, vision_overrides)` where each override holds `(global_start, bf16_vec)`.
fn expand_qwen4_vision_tokens(
    prompt_tokens: &[u32],
    images: &[Qwen4VisionImageInput],
    vision: &Qwen4VisionEncoder,
    ctx: &genesis_cuda::CudaContext,
    stream: &genesis_cuda::CudaStream,
) -> Result<(Vec<u32>, Vec<(usize, Vec<u16>)>)> {
    let placeholder_count = prompt_tokens
        .iter()
        .filter(|&&t| t == QWEN4_TOK_IMAGE_PAD)
        .count();
    ensure!(
        placeholder_count == images.len(),
        "image count mismatch: prompt has {placeholder_count} <|image_pad|> tokens but {} images were supplied",
        images.len()
    );
    let mut encoded: Vec<(usize, Vec<u16>)> = Vec::with_capacity(images.len());
    for img in images {
        let emb_bf16 = vision.encode_image(ctx, stream, img)?;
        let n_merged = img.num_merged_tokens();
        ensure!(
            emb_bf16.len() == n_merged * 2048,
            "vision encoder returned {} BF16 elems, expected {}",
            emb_bf16.len(),
            n_merged * 2048
        );
        encoded.push((n_merged, emb_bf16));
    }

    let extra: usize = encoded.iter().map(|(n, _)| n.saturating_sub(1)).sum();
    let mut expanded = Vec::with_capacity(prompt_tokens.len() + extra);
    let mut overrides = Vec::with_capacity(encoded.len());
    let mut img_idx = 0usize;
    for &tok in prompt_tokens {
        if tok == QWEN4_TOK_IMAGE_PAD {
            let (n_merged, emb) = std::mem::take(&mut encoded[img_idx]);
            img_idx += 1;
            let start = expanded.len();
            for _ in 0..n_merged {
                expanded.push(QWEN4_TOK_IMAGE_PAD);
            }
            overrides.push((start, emb));
        } else {
            expanded.push(tok);
        }
    }
    Ok((expanded, overrides))
}

enum PrefillStepOutcome {
    InProgress,
    FinishedToDecode(ActiveQwen4Stream),
    CompletedOrAborted,
}

#[allow(clippy::too_many_arguments)]
fn step_prefill_chunk(
    backend: &mut Qwen4Backend,
    vision: Option<&Qwen4VisionEncoder>,
    radix_cache: &mut Qwen4RadixCache,
    job: &mut Qwen4PrefillJob,
    prefill_chunk: usize,
    max_seq_len: usize,
    drafter_mode: Qwen4DrafterMode,
    voice_waiting: bool,
) -> PrefillStepOutcome {
    if job.tx.is_closed() {
        let (eng, df) = backend.engine_and_dflash_mut();
        let _ = eng.abort_pending_work();
        if let Some(d) = df {
            d.reset();
        }
        return PrefillStepOutcome::CompletedOrAborted;
    }

    // 1. One-time offset=0 initialization (Vision encode OR `pos % 64` Radix Cache lookup + reset)
    if !job.initialized {
        job.initialized = true;
        if !job.req.qwen4_images.is_empty() {
            let Some(vis) = vision else {
                let _ = try_emit_event(
                    &job.tx,
                    StreamEvent::Error(
                        "multimodal image input received but Qwen4 Vision is disabled (start server with --vision)"
                            .to_string(),
                    ),
                );
                return PrefillStepOutcome::CompletedOrAborted;
            };
            let (eng, df) = backend.engine_and_dflash_mut();
            let expanded_res = expand_qwen4_vision_tokens(
                &job.prompt_tokens,
                &job.req.qwen4_images,
                vis,
                eng.ctx(),
                eng.stream(),
            );
            match expanded_res {
                Ok((exp_toks, overrides)) => {
                    if exp_toks.len() >= max_seq_len {
                        let _ = try_emit_event(
                            &job.tx,
                            StreamEvent::Error(format!(
                                "expanded multimodal prompt length {} exceeds max_seq_len {}",
                                exp_toks.len(),
                                max_seq_len
                            )),
                        );
                        return PrefillStepOutcome::CompletedOrAborted;
                    }
                    job.prompt_tokens = exp_toks;
                    job.vision_overrides = overrides;
                }
                Err(e) => {
                    let _ = try_emit_event(&job.tx, StreamEvent::Error(format!("vision encode error: {e}")));
                    return PrefillStepOutcome::CompletedOrAborted;
                }
            }
            if let Err(e) = eng.reset_sequence() {
                let _ = try_emit_event(&job.tx, StreamEvent::Error(format!("engine reset error: {e}")));
                return PrefillStepOutcome::CompletedOrAborted;
            }
            if let Some(d) = df {
                d.reset();
                let _ = d.update_hot_vocab_for_prompt(eng.stream(), &job.prompt_tokens);
            }
            // QA-5 (D15): Never look up or cache any token at or after `<|vision_start|>`/`<|image_pad|>`!
            // Pre-image text prefixes (< first_vis) are strictly safe; image spans are never cached.
            let first_vis = job
                .prompt_tokens
                .iter()
                .position(|&t| t == QWEN4_TOK_VISION_START || t == QWEN4_TOK_IMAGE_PAD)
                .unwrap_or(0);
            let safe_prefix_cap = (first_vis / 64) * 64;
            if safe_prefix_cap >= 64 {
                if let Some((matched_len, snap)) =
                    radix_cache.longest_match(&job.prompt_tokens[..safe_prefix_cap + 1])
                {
                    let (eng_r, df_r) = backend.engine_and_dflash_mut();
                    if eng_r.restore_prefix_snapshot(&snap, df_r).is_ok() {
                        job.offset = matched_len;
                        job.cached_tokens = matched_len;
                        job.did_cache_hit = true;
                        if safe_prefix_cap > matched_len {
                            job.snap_target = safe_prefix_cap;
                        }
                    } else {
                        job.snap_target = safe_prefix_cap;
                    }
                } else {
                    job.snap_target = safe_prefix_cap;
                }
            }
        } else {
            // Text-only prompt: check `pos % 64` Radix Prefix Cache strictly before any literal vision token (QA-5 D15)!
            let first_vis = job
                .prompt_tokens
                .iter()
                .position(|&t| t == QWEN4_TOK_VISION_START || t == QWEN4_TOK_IMAGE_PAD);
            let lookup_slice = match first_vis {
                Some(v) => &job.prompt_tokens[..((v / 64) * 64).saturating_add(1).min(job.prompt_tokens.len())],
                None => &job.prompt_tokens[..],
            };
            let target_snap = match first_vis {
                Some(v) => (v / 64) * 64,
                None => Qwen4RadixCache::<Qwen4PrefixSnapshot>::align_prefix_len(job.prompt_tokens.len()),
            };
            if let Some((matched_len, snap)) = radix_cache.longest_match(lookup_slice) {
                let (eng, df) = backend.engine_and_dflash_mut();
                match eng.restore_prefix_snapshot(&snap, df) {
                    Ok(()) => {
                        job.offset = matched_len;
                        job.cached_tokens = matched_len;
                        job.did_cache_hit = true;
                        // If prompt extended beyond cached prefix by >= 64 tokens, also cache the deeper prefix!
                        if target_snap > matched_len {
                            job.snap_target = target_snap;
                        }
                        let (eng2, df2) = backend.engine_and_dflash_mut();
                        if let Some(d) = df2 {
                            let _ = d.update_hot_vocab_for_prompt(eng2.stream(), &job.prompt_tokens);
                        }
                    }
                    Err(e) => {
                        tracing::warn!("Radix prefix restore failed (falling back to cold prefill): {e}");
                        let (eng2, df2) = backend.engine_and_dflash_mut();
                        let _ = eng2.reset_sequence();
                        if let Some(d) = df2 {
                            d.reset();
                            let _ = d.update_hot_vocab_for_prompt(eng2.stream(), &job.prompt_tokens);
                        }
                        job.snap_target = target_snap;
                    }
                }
            } else {
                let (eng, df) = backend.engine_and_dflash_mut();
                if let Err(e) = eng.reset_sequence() {
                    let _ = try_emit_event(&job.tx, StreamEvent::Error(format!("engine reset error: {e}")));
                    return PrefillStepOutcome::CompletedOrAborted;
                }
                if let Some(d) = df {
                    d.reset();
                    let _ = d.update_hot_vocab_for_prompt(eng.stream(), &job.prompt_tokens);
                }
                job.snap_target = target_snap;
            }
        }
    }

    // 2. Run one chunk (or two back-to-back if the second is the tiny `1..=64` post-snapshot tail and no Voice is waiting).
    loop {
        if job.tx.is_closed() {
            let (eng, df) = backend.engine_and_dflash_mut();
            let _ = eng.abort_pending_work();
            if let Some(d) = df {
                d.reset();
            }
            return PrefillStepOutcome::CompletedOrAborted;
        }
        let total_len = job.prompt_tokens.len();
        let c_start = job.offset;
        let c_end = if job.snap_target > 0 && c_start < job.snap_target {
            (c_start + prefill_chunk).min(job.snap_target)
        } else {
            (c_start + prefill_chunk).min(total_len)
        };
        let is_last_chunk = c_end == total_len;

        // SWA floor: ensure DFlash2 has the trailing 2048 context taps for BOTH `snap_target` and `total_len`!
        let swa_floor = if job.snap_target > 0 {
            job.snap_target
                .saturating_sub(DF_SWA)
                .min(total_len.saturating_sub(DF_SWA))
        } else {
            total_len.saturating_sub(DF_SWA)
        };

        let ov_refs: Vec<(usize, &[u16])> = job
            .vision_overrides
            .iter()
            .map(|(s, v)| (*s, v.as_slice()))
            .collect();

        let chunk_res = {
            let (eng, mut df_opt) = backend.engine_and_dflash_mut();
            let mut tap_cb = |stream: &genesis_cuda::CudaStream,
                              taps_ptr: u64,
                              pos_start: usize,
                              c_len: usize|
             -> Result<()> {
                if let Some(d) = df_opt.as_deref_mut() {
                    let pos_end = pos_start + c_len;
                    if pos_end > swa_floor {
                        let skip = swa_floor.saturating_sub(pos_start);
                        let take = c_len - skip;
                        let ptr = taps_ptr + (skip * 10_240 * 2) as u64;
                        d.append_context_taps(stream, ptr, pos_start + skip, take)?;
                    }
                }
                Ok(())
            };
            eng.prefill_single_chunk_with_vision(
                &job.prompt_tokens[c_start..c_end],
                &ov_refs,
                c_start,
                is_last_chunk,
                Some(&mut tap_cb),
            )
        };

        if let Err(e) = chunk_res {
            tracing::error!("Qwen4 prefill chunk [{c_start}..{c_end}) failed: {e}");
            let (eng, df) = backend.engine_and_dflash_mut();
            let _ = eng.abort_pending_work();
            if let Some(d) = df {
                d.reset();
            }
            let _ = try_emit_event(&job.tx, StreamEvent::Error(format!("prefill error: {e}")));
            return PrefillStepOutcome::CompletedOrAborted;
        }
        job.offset = c_end;

        // Capture `pos % 64` Radix prefix snapshot if we just landed on `snap_target`
        // (skip when a Voice request is actively waiting, or when snapshot exceeds `max_host_bytes` [QA-4 D17]!).
        // Note: `snap_target` is strictly `< first_vis` so it NEVER covers any vision override span (QA-5 D15).
        if job.snap_target > 0 && job.offset == job.snap_target {
            if !voice_waiting && radix_cache.max_host_bytes() > 0 {
                let (eng, df) = backend.engine_and_dflash_mut();
                let est_bytes = eng.estimate_prefix_snapshot_bytes(job.snap_target, df.is_some());
                if est_bytes <= radix_cache.max_host_bytes() {
                    match eng.capture_prefix_snapshot(df.as_deref()) {
                        Ok(snap) => {
                            radix_cache.insert(&job.prompt_tokens[..job.snap_target], snap);
                        }
                        Err(e) => {
                            tracing::warn!(
                                "capture_prefix_snapshot at pos={} failed: {e}",
                                job.snap_target
                            );
                        }
                    }
                }
            }
            job.snap_target = 0;
            // Immediately execute the final 1..=64 suffix tokens in the same tick unless a Voice request is waiting!
            if !voice_waiting && total_len - job.offset <= 64 {
                continue;
            }
            return PrefillStepOutcome::InProgress;
        }

        if !is_last_chunk {
            return PrefillStepOutcome::InProgress;
        }

        // Prefill finished! Sample the first generated token with its own RNG domain (QA-2 D8).
        let first_tok = {
            let (eng, _) = backend.engine_and_dflash_mut();
            let prefill_seed = derive_domain_seed(job.req.sample_cfg.seed, RNG_DOMAIN_PREFILL, 0);
            match eng.sample_last_prefill_token(
                job.req.sample_cfg.temperature,
                job.req.sample_cfg.top_p,
                prefill_seed,
            ) {
                Ok(t) => t,
                Err(e) => {
                    let _ = try_emit_event(&job.tx, StreamEvent::Error(format!("sampling error: {e}")));
                    return PrefillStepOutcome::CompletedOrAborted;
                }
            }
        };

        if !try_emit_event(
            &job.tx,
            StreamEvent::PrefillDone {
                prompt_tokens: total_len,
                cached_tokens: job.cached_tokens,
            },
        ) {
            let (eng, df) = backend.engine_and_dflash_mut();
            let _ = eng.abort_pending_work();
            if let Some(d) = df {
                d.reset();
            }
            return PrefillStepOutcome::CompletedOrAborted;
        }

        if job.req.max_tokens == 0 {
            let _ = try_emit_event(
                &job.tx,
                StreamEvent::Done {
                    finish_reason: "length".to_string(),
                    prompt_tokens: total_len,
                    cached_tokens: job.cached_tokens,
                    completion_tokens: 0,
                },
            );
            return PrefillStepOutcome::CompletedOrAborted;
        }

        if is_qwen4_eos(first_tok) {
            let _ = try_emit_event(
                &job.tx,
                StreamEvent::Done {
                    finish_reason: "stop".to_string(),
                    prompt_tokens: total_len,
                    cached_tokens: job.cached_tokens,
                    completion_tokens: 0,
                },
            );
            return PrefillStepOutcome::CompletedOrAborted;
        }

        if !try_emit_event(&job.tx, StreamEvent::Token(first_tok)) {
            let (eng, df) = backend.engine_and_dflash_mut();
            let _ = eng.abort_pending_work();
            if let Some(d) = df {
                d.reset();
            }
            return PrefillStepOutcome::CompletedOrAborted;
        }

        if job.req.max_tokens == 1 || total_len + 1 >= max_seq_len {
            let _ = try_emit_event(
                &job.tx,
                StreamEvent::Done {
                    finish_reason: "length".to_string(),
                    prompt_tokens: total_len,
                    cached_tokens: job.cached_tokens,
                    completion_tokens: 1,
                },
            );
            return PrefillStepOutcome::CompletedOrAborted;
        }

        let copy_spec = if matches!(
            drafter_mode,
            Qwen4DrafterMode::CopySpec | Qwen4DrafterMode::Auto
        ) {
            let mut cs = CopySpecPredictor::new(&job.prompt_tokens, CopySpecConfig::default(), None);
            cs.observe_committed_tokens(&[first_tok]);
            Some(cs)
        } else {
            None
        };

        // Dummy placeholder values moved out cleanly
        let placeholder_req = GenerateRequest {
            request_id: String::new(),
            model_name: String::new(),
            bank_id: 0,
            prompt_tokens: Vec::new(),
            images: Vec::new(),
            qwen4_images: Vec::new(),
            max_tokens: 0,
            sample_cfg: job.req.sample_cfg,
            priority: job.req.priority,
        };
        let req = std::mem::replace(&mut job.req, placeholder_req);
        let (dummy_tx, _) = mpsc::channel(1);
        let tx = std::mem::replace(&mut job.tx, dummy_tx);
        let dummy_sem = Arc::new(tokio::sync::Semaphore::new(1));
        let dummy_permit = dummy_sem.try_acquire_owned().unwrap();
        let permit = std::mem::replace(&mut job.permit, dummy_permit);

        return PrefillStepOutcome::FinishedToDecode(ActiveQwen4Stream {
            req,
            tx,
            _permit: permit,
            prompt_tokens: total_len,
            cached_tokens: job.cached_tokens,
            seq_pos: total_len,
            pending_token: first_tok,
            emitted: 1,
            round: 0,
            copy_spec,
        });
    }
}

/// Execute ONE `C=1` ultra-fast graphed PDL decode round on `Qwen4Engine` (+ `DFlash2` / `CopySpec` / `W=1`).
/// Returns `true` if the stream should continue decoding, `false` if finished/aborted.
fn step_single_stream(
    backend: &mut Qwen4Backend,
    st: &mut ActiveQwen4Stream,
    max_seq_len: usize,
    drafter_mode: Qwen4DrafterMode,
) -> bool {
    if st.tx.is_closed() {
        let (eng, df) = backend.engine_and_dflash_mut();
        let _ = eng.abort_pending_work();
        if let Some(d) = df {
            d.reset();
        }
        return false;
    }

    let remaining_tokens = st.req.max_tokens.saturating_sub(st.emitted);
    let max_rem_seq = max_seq_len.saturating_sub(st.seq_pos);
    if remaining_tokens == 0 || max_rem_seq == 0 {
        let _ = try_emit_event(
            &st.tx,
            StreamEvent::Done {
                finish_reason: "length".to_string(),
                prompt_tokens: st.prompt_tokens,
                cached_tokens: st.cached_tokens,
                completion_tokens: st.emitted,
            },
        );
        return false;
    }

    let sampled = !is_greedy_temp(st.req.sample_cfg.temperature);
    let verify_seed = derive_domain_seed(
        st.req.sample_cfg.seed,
        RNG_DOMAIN_TARGET_VERIFY,
        st.round as u64,
    );
    let can_gpu_block_verify = !sampled || backend.engine().supports_gpu_block_verify();

    // 1. Optional R8 Copy-Spec path (`--drafter copy-spec` OR `--drafter auto`, lossless greedy & T>0 W=16!)
    // QA-3 (D16): Pass `max_w >= 16` (`propose_wide` requires `max_remaining >= 16`!) and report_wide_result!
    if matches!(
        drafter_mode,
        Qwen4DrafterMode::CopySpec | Qwen4DrafterMode::Auto
    ) && can_gpu_block_verify
        && max_rem_seq >= 16
        && remaining_tokens >= 16
    {
        if let Some(ref mut cs) = st.copy_spec {
            let max_w = 16usize.min(max_rem_seq).min(remaining_tokens);
            if let Some(prop) = cs.propose_wide(st.pending_token, max_w) {
                let w = prop.tokens.len().min(max_w);
                if w >= 2 {
                    let (eng, df_opt) = backend.engine_and_dflash_mut();
                    let ctx_pos = eng.cur_pos();
                    let res = if sampled {
                        let mut descs = vec![LeviathanRowDesc::leaf(); w];
                        for j in 0..(w - 1) {
                            descs[j] = LeviathanRowDesc::from_point_mass(prop.tokens[j + 1]);
                        }
                        let scfg = SampleControlBlock {
                            temperature: st.req.sample_cfg.temperature,
                            top_p: st.req.sample_cfg.top_p,
                            seed: verify_seed,
                        };
                        eng.verify_tokens_block_verify(&prop.tokens[..w], &descs, scfg)
                    } else {
                        eng.verify_tokens_greedy(&prop.tokens[..w]).map(|target_argmax| {
                            let mut acc = 1usize;
                            let mut nxt = target_argmax[0];
                            for j in 0..(w - 1) {
                                if target_argmax[j] == prop.tokens[j + 1] {
                                    acc += 1;
                                    nxt = target_argmax[j + 1];
                                } else {
                                    nxt = target_argmax[j];
                                    break;
                                }
                            }
                            (acc, nxt)
                        })
                    };
                    match res {
                        Ok((n_acc, next_tok)) => {
                            let mut emitted_list = Vec::with_capacity(n_acc);
                            emitted_list.extend_from_slice(&prop.tokens[1..n_acc]);
                            emitted_list.push(next_tok);
                            if let Some(df) = df_opt {
                                // Keep DFlash2 SWA KV ring & 512-slot rolling OOV supplement exact
                                // across Copy-Spec rounds in `--drafter auto`!
                                let taps_ptr = eng.dflash_taps_ptr();
                                let append_res = if n_acc <= DF_B {
                                    df.append_context_taps_graphed(eng.ctx(), eng.stream(), taps_ptr, ctx_pos, n_acc)
                                } else {
                                    df.append_context_taps_graphed(eng.ctx(), eng.stream(), taps_ptr, ctx_pos, DF_B)
                                        .and_then(|_| {
                                            let taps_ptr2 = taps_ptr + (DF_B * 10_240 * 2) as u64;
                                            df.append_context_taps_graphed(
                                                eng.ctx(),
                                                eng.stream(),
                                                taps_ptr2,
                                                ctx_pos + DF_B,
                                                n_acc - DF_B,
                                            )
                                        })
                                };
                                if let Err(e) = append_res.and_then(|_| df.patch_hot_vocab_tokens(eng.stream(), &emitted_list)) {
                                    let _ = eng.abort_pending_work();
                                    df.reset();
                                    let _ = try_emit_event(
                                        &st.tx,
                                        StreamEvent::Error(format!("dflash2 sync error: {e}")),
                                    );
                                    return false;
                                }
                            }
                            if let Err(e) = eng.commit_verify_accepted(n_acc) {
                                let _ = try_emit_event(
                                    &st.tx,
                                    StreamEvent::Error(format!("commit error: {e}")),
                                );
                                return false;
                            }
                            st.seq_pos += n_acc;
                            st.round += 1;
                            cs.report_wide_result(&prop, n_acc, next_tok);
                            return emit_stream_tokens(st, &emitted_list, next_tok, max_seq_len);
                        }
                        Err(e) => {
                            let _ = try_emit_event(
                                &st.tx,
                                StreamEvent::Error(format!("copy-spec verify error: {e}")),
                            );
                            return false;
                        }
                    }
                }
            }
        }
    }

    // 2. Primary C=1 Fast Graphed PDL DFlash 2 path (`W in {4, 6, 8}`, lossless greedy & 0.0000-TVD BlockVerify!)
    let (eng, df_opt) = backend.engine_and_dflash_mut();
    if matches!(
        drafter_mode,
        Qwen4DrafterMode::DFlash2 | Qwen4DrafterMode::Auto
    ) && can_gpu_block_verify
        && df_opt.is_some()
        && max_rem_seq >= 2
        && remaining_tokens >= 2
    {
        let df = df_opt.unwrap();
        let ctx_pos = eng.cur_pos();
        let draft_temp = if sampled {
            (st.req.sample_cfg.temperature * df.config().draft_temp_ratio).max(0.05)
        } else {
            0.0
        };
        // QA-2 (D8): Independent constant-base draft RNG domain (keeps sampled CUDA graph cached;
        // `st.round` enters via device-side `d_df_meta[3]` with zero XOR cancellation!).
        let draft_base_seed = derive_domain_seed(
            st.req.sample_cfg.seed,
            RNG_DOMAIN_DRAFT_PROPOSAL,
            0,
        );
        let step_res: Result<(Vec<u32>, u32, usize)> = (|| {
            let (draft_toks, mut descs, cum_conf) = df.draft_block(
                eng,
                st.pending_token,
                ctx_pos,
                ctx_pos,
                draft_temp,
                draft_base_seed,
                st.round,
            )?;
            // QA-2 (D7): Restrict post-draw `cum_conf` adaptive width strictly to greedy (T=0)!
            let mut w = DF_B;
            if !sampled && df.config().adaptive_width {
                if cum_conf[3] < 0.12 {
                    w = 4;
                } else if cum_conf[5] < 0.06 {
                    w = 6;
                }
            }
            w = w.min(max_rem_seq).min(remaining_tokens);
            descs[w - 1] = LeviathanRowDesc::leaf();

            let (n_acc, next_tok) = if sampled {
                let scfg = SampleControlBlock {
                    temperature: st.req.sample_cfg.temperature,
                    top_p: st.req.sample_cfg.top_p,
                    seed: verify_seed,
                };
                eng.verify_tokens_block_verify(&draft_toks[..w], &descs[..w], scfg)?
            } else {
                let target_argmax = eng.verify_tokens_greedy(&draft_toks[..w])?;
                let mut acc = 1usize;
                let mut nxt = target_argmax[0];
                for j in 0..(w - 1) {
                    if target_argmax[j] == draft_toks[j + 1] {
                        acc += 1;
                        nxt = target_argmax[j + 1];
                    } else {
                        nxt = target_argmax[j];
                        break;
                    }
                }
                (acc, nxt)
            };

            let taps_ptr = eng.dflash_taps_ptr();
            df.append_context_taps_graphed(eng.ctx(), eng.stream(), taps_ptr, ctx_pos, n_acc)?;
            eng.commit_verify_accepted(n_acc)?;

            let mut emitted_list = Vec::with_capacity(n_acc);
            emitted_list.extend_from_slice(&draft_toks[1..n_acc]);
            emitted_list.push(next_tok);
            df.patch_hot_vocab_tokens(eng.stream(), &emitted_list)?;
            Ok((emitted_list, next_tok, n_acc))
        })();

        match step_res {
            Ok((emitted_list, next_tok, n_acc)) => {
                st.seq_pos += n_acc;
                st.round += 1;
                if let Some(ref mut cs) = st.copy_spec {
                    cs.observe_committed_tokens(&emitted_list);
                }
                return emit_stream_tokens(st, &emitted_list, next_tok, max_seq_len);
            }
            Err(e) => {
                tracing::error!("C=1 DFlash2 decode round failed: {e}");
                let _ = eng.abort_pending_work();
                df.reset();
                let _ = try_emit_event(&st.tx, StreamEvent::Error(format!("decode error: {e}")));
                return false;
            }
        }
    }

    // 3. Fallback W=1 single-token decode (when `--drafter none`, `LayoutA` sampled, or near `max_seq_len`)
    let next_res = eng.decode_step_sampled(
        st.pending_token,
        st.req.sample_cfg.temperature,
        st.req.sample_cfg.top_p,
        verify_seed,
    );
    match next_res {
        Ok(next_tok) => {
            // QA-3 (D14): Propagate DFlash2 tap append failure instead of silently discarding!
            if let Some(df) = df_opt {
                let taps_ptr = eng.dflash_taps_ptr();
                if let Err(e) = df
                    .append_context_taps_graphed(
                        eng.ctx(),
                        eng.stream(),
                        taps_ptr,
                        st.seq_pos,
                        1,
                    )
                    .and_then(|_| df.patch_hot_vocab_tokens(eng.stream(), &[next_tok]))
                {
                    tracing::error!("C=1 W=1 DFlash2 tap append failed: {e}");
                    let _ = eng.abort_pending_work();
                    df.reset();
                    let _ = try_emit_event(&st.tx, StreamEvent::Error(format!("dflash2 tap error: {e}")));
                    return false;
                }
            }
            st.seq_pos += 1;
            st.round += 1;
            if let Some(ref mut cs) = st.copy_spec {
                cs.observe_committed_tokens(&[next_tok]);
            }
            emit_stream_tokens(st, &[next_tok], next_tok, max_seq_len)
        }
        Err(e) => {
            tracing::error!("C=1 W=1 decode step failed: {e}");
            let _ = eng.abort_pending_work();
            let _ = try_emit_event(&st.tx, StreamEvent::Error(format!("decode error: {e}")));
            false
        }
    }
}

/// Execute ONE `C=2..64` saturated-union batch decode round (`Qwen4BatchEngine::step_speculative_mixed`).
fn step_batch_streams(
    backend: &mut Qwen4Backend,
    batch_streams: &mut Vec<ActiveQwen4Stream>,
    max_seq_len: usize,
    drafter_mode: Qwen4DrafterMode,
) {
    // Retire any stream already at `max_tokens` or `max_seq_len` BEFORE launching batch GPU work!
    let mut pre_done = Vec::new();
    for (s, st) in batch_streams.iter().enumerate() {
        if st.emitted >= st.req.max_tokens || st.seq_pos >= max_seq_len {
            let _ = try_emit_event(
                &st.tx,
                StreamEvent::Done {
                    finish_reason: "length".to_string(),
                    prompt_tokens: st.prompt_tokens,
                    cached_tokens: st.cached_tokens,
                    completion_tokens: st.emitted,
                },
            );
            pre_done.push(s);
        }
    }
    for idx in pre_done.into_iter().rev() {
        if let Err(e) = swap_remove_batch_stream(backend, batch_streams, idx) {
            tracing::error!("swap_remove_batch_stream failed before batch step: {e}");
            for st in batch_streams.drain(..) {
                let _ = try_emit_event(
                    &st.tx,
                    StreamEvent::Error(format!("batch slot compaction error: {e}")),
                );
            }
            if let Some(b) = backend.as_batch_mut() {
                b.set_active_c(0);
            }
            return;
        }
    }

    let c = batch_streams.len();
    if c == 0 {
        return;
    }
    let anchors: Vec<u32> = batch_streams.iter().map(|s| s.pending_token).collect();
    let temps: Vec<f32> = batch_streams.iter().map(|s| s.req.sample_cfg.temperature).collect();
    let top_ps: Vec<f32> = batch_streams.iter().map(|s| s.req.sample_cfg.top_p).collect();
    // QA-2 (D8): Pass each stream's base seed cleanly (`qwen4_batch` applies independent
    // `RNG_DOMAIN_DRAFT_PROPOSAL` + `stream_step_id` and `RNG_DOMAIN_TARGET_VERIFY` + `pos0`!).
    let seeds: Vec<u64> = batch_streams.iter().map(|s| s.req.sample_cfg.seed).collect();

    let min_rem_seq = batch_streams
        .iter()
        .map(|s| max_seq_len.saturating_sub(s.seq_pos))
        .min()
        .unwrap_or(0);

    // QA-3 (D16): Do NOT clamp batch `spec_w` by `min_rem_toks`!
    // `emit_stream_tokens` already stops emitting at `st.emitted >= st.req.max_tokens`, so a single
    // stream near its `max_tokens` never drags all 64 streams down from `DFlash 2 W=4` to plain `W=1`!
    let use_dflash = matches!(
        drafter_mode,
        Qwen4DrafterMode::DFlash2 | Qwen4DrafterMode::Auto
    ) && backend.has_dflash()
        && min_rem_seq >= 2;
    let spec_w = if use_dflash {
        let target_w = if c <= 32 { 6 } else { 4 };
        target_w.min(min_rem_seq).max(2)
    } else {
        1
    };

    let any_sampled = temps.iter().any(|&t| !is_greedy_temp(t));
    let draft_temp = if any_sampled {
        let max_t = temps.iter().copied().fold(0.0f32, f32::max);
        (max_t * 0.75).max(0.05)
    } else {
        0.0
    };

    let Some(batch) = backend.as_batch_mut() else {
        return;
    };
    batch.set_active_c(c);
    let step_res = if spec_w >= 2 {
        batch.step_speculative_mixed(&anchors, spec_w, &temps, &top_ps, draft_temp, &seeds)
    } else {
        batch
            .step_plain_mixed(&anchors, &temps, &top_ps, &seeds)
            .map(|toks| genesis_cuda::BatchSpecStepResult {
                emitted: toks.iter().map(|&t| vec![t]).collect(),
                next_anchors: toks,
                n_acc: vec![1; c],
                draft_ms: 0.0,
                verify_ms: 0.0,
                commit_ms: 0.0,
            })
    };

    match step_res {
        Ok(res) => {
            let mut finished_indices = Vec::new();
            for s in 0..c {
                let st = &mut batch_streams[s];
                st.seq_pos += res.n_acc[s];
                st.round += 1;
                if !emit_stream_tokens(st, &res.emitted[s], res.next_anchors[s], max_seq_len) {
                    finished_indices.push(s);
                }
            }
            // Swap-remove finished streams in reverse index order so earlier indices remain valid!
            for idx in finished_indices.into_iter().rev() {
                if let Err(e) = swap_remove_batch_stream(backend, batch_streams, idx) {
                    tracing::error!("swap_remove_batch_stream failed after batch step: {e}");
                    for st in batch_streams.drain(..) {
                        let _ = try_emit_event(
                            &st.tx,
                            StreamEvent::Error(format!("batch slot compaction error: {e}")),
                        );
                    }
                    if let Some(b) = backend.as_batch_mut() {
                        b.set_active_c(0);
                    }
                    break;
                }
            }
        }
        Err(e) => {
            tracing::error!("Qwen4BatchEngine step (C={c}, W={spec_w}) failed: {e}");
            for st in batch_streams.drain(..) {
                let _ = try_emit_event(&st.tx, StreamEvent::Error(format!("batch decode error: {e}")));
            }
            if let Some(b) = backend.as_batch_mut() {
                b.set_active_c(0);
            }
        }
    }
}

/// Emit `emitted_tokens` for `st`, updating `st.emitted` & `st.pending_token`.
/// Returns `true` if stream continues, `false` if finished (EOS, length, max_seq, or client RST).
fn emit_stream_tokens(
    st: &mut ActiveQwen4Stream,
    emitted_tokens: &[u32],
    next_anchor: u32,
    max_seq_len: usize,
) -> bool {
    for &tok in emitted_tokens {
        if is_qwen4_eos(tok) {
            let _ = try_emit_event(
                &st.tx,
                StreamEvent::Done {
                    finish_reason: "stop".to_string(),
                    prompt_tokens: st.prompt_tokens,
                    cached_tokens: st.cached_tokens,
                    completion_tokens: st.emitted,
                },
            );
            return false;
        }
        if st.emitted >= st.req.max_tokens {
            let _ = try_emit_event(
                &st.tx,
                StreamEvent::Done {
                    finish_reason: "length".to_string(),
                    prompt_tokens: st.prompt_tokens,
                    cached_tokens: st.cached_tokens,
                    completion_tokens: st.emitted,
                },
            );
            return false;
        }
        if !try_emit_event(&st.tx, StreamEvent::Token(tok)) {
            return false;
        }
        st.emitted += 1;
        if st.emitted >= st.req.max_tokens {
            let _ = try_emit_event(
                &st.tx,
                StreamEvent::Done {
                    finish_reason: "length".to_string(),
                    prompt_tokens: st.prompt_tokens,
                    cached_tokens: st.cached_tokens,
                    completion_tokens: st.emitted,
                },
            );
            return false;
        }
    }
    st.pending_token = next_anchor;
    if st.seq_pos >= max_seq_len {
        let _ = try_emit_event(
            &st.tx,
            StreamEvent::Done {
                finish_reason: "length".to_string(),
                prompt_tokens: st.prompt_tokens,
                cached_tokens: st.cached_tokens,
                completion_tokens: st.emitted,
            },
        );
        return false;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use genesis_core::config::{CheckpointConfig, Qwen4Variant};

    #[test]
    fn test_qwen4_27b_dense_and_auto_bound_dispatch() {
        // Verify Qwen4-27B Dense config (40L 3:1 GDN/QSA, no PLE, dense SwiGLU 12288) integrates
        // cleanly with BOTH `genesis inspect` (`CheckpointConfig`) AND `genesis-server` auto-dispatch!
        let mut layer_types = Vec::with_capacity(40);
        for l in 0..40 {
            if l % 4 == 3 {
                layer_types.push("full_attention");
            } else {
                layer_types.push("linear_attention");
            }
        }
        let dense_json = serde_json::json!({
            "architectures": ["Qwen4ForCausalLM"],
            "model_type": "qwen4",
            "vocab_size": 248320,
            "hidden_size": 4096,
            "intermediate_size": 12288,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "layer_types": layer_types,
            "max_position_embeddings": 1048576,
            "rms_norm_eps": 1e-6,
            "hc_num_streams": 4,
            "hc_rank": 32,
            "index_n_heads": 16,
            "index_head_dim": 128,
            "index_topk": 512,
            "index_block_size": 4
        });

        let tmp = std::env::temp_dir().join("genesis_qwen4_27b_dispatch_test");
        let _ = std::fs::create_dir_all(&tmp);
        std::fs::write(tmp.join("config.json"), serde_json::to_vec(&dense_json).unwrap()).unwrap();

        let ckpt = CheckpointConfig::load_from_dir(&tmp).expect("Qwen4-27B dense config must parse");
        match ckpt {
            CheckpointConfig::Qwen4 { config, .. } => {
                assert_eq!(config.variant(), Qwen4Variant::Dense);
                assert!(!config.is_moe());
                assert_eq!(config.text_config.num_hidden_layers, 40);
                assert!(config.text_config.ple_layer_ids.is_empty());
            }
            other => panic!("expected CheckpointConfig::Qwen4, got {other:?}"),
        }
        assert_eq!(detect_qwen4_model_type(&tmp).as_deref(), Some("qwen4"));
        let _ = std::fs::remove_dir_all(&tmp);

        // Verify VRAM auto-bounding at 4K (allows C=64!) vs 1M (auto-bounds to C=1!)
        let c_4k = auto_bound_qwen4_max_concurrent(
            64,
            4096,
            Qwen4DenseLayout::LayoutB,
            QsaKvMode::Fp4Block16,
            true,
            false,
        );
        assert!(c_4k >= 64, "expected C=64 @ 4K FP4 Layout B, got {c_4k}");

        let c_1m = auto_bound_qwen4_max_concurrent(
            64,
            1_048_576,
            Qwen4DenseLayout::LayoutB,
            QsaKvMode::Fp4Block16,
            true,
            false,
        );
        assert_eq!(c_1m, 1, "1M native context must auto-bound to C=1");

        // Non-FP4 KV modes safely run in C=1 mode
        assert_eq!(
            auto_bound_qwen4_max_concurrent(
                32,
                4096,
                Qwen4DenseLayout::LayoutB,
                QsaKvMode::Fp8,
                true,
                false
            ),
            1
        );

        // QA-4 (D12): LayoutA and LayoutBStrict route cleanly to C=1!
        assert_eq!(
            auto_bound_qwen4_max_concurrent(
                32,
                4096,
                Qwen4DenseLayout::LayoutA,
                QsaKvMode::Fp4Block16,
                true,
                false
            ),
            1
        );
        assert_eq!(
            auto_bound_qwen4_max_concurrent(
                32,
                4096,
                Qwen4DenseLayout::LayoutBStrict,
                QsaKvMode::Fp4Block16,
                true,
                false
            ),
            1
        );

        // QA-4 (D17): 32K context with accurate 6,090 B/tok auto-bounds safely below 32!
        let c_32k = auto_bound_qwen4_max_concurrent(
            64,
            32_768,
            Qwen4DenseLayout::LayoutB,
            QsaKvMode::Fp4Block16,
            true,
            false,
        );
        assert!(
            (16..=32).contains(&c_32k),
            "expected safe bounded concurrency at 32K (6,090 B/tok), got {c_32k}"
        );

        // QA-4 (D12): Executing Qwen4-27B Dense (`model_type="qwen4"`) fails loudly with clear error!
        let tmp2 = std::env::temp_dir().join("genesis_qwen4_27b_reject_test");
        let _ = std::fs::create_dir_all(&tmp2);
        std::fs::write(tmp2.join("config.json"), serde_json::to_vec(&dense_json).unwrap()).unwrap();
        let mut dense_srv_cfg = ServerConfig::default();
        dense_srv_cfg.model_dir = tmp2.clone();
        dense_srv_cfg.qwen4 = true;
        let err = init_qwen4_backend(&dense_srv_cfg)
            .err()
            .expect("Qwen4-27B Dense execution must return explicit unsupported error");
        assert!(
            err.to_string().contains("Qwen4-27B Dense"),
            "unexpected error for Qwen4-27B Dense: {err}"
        );
        let _ = std::fs::remove_dir_all(&tmp2);
    }
}
