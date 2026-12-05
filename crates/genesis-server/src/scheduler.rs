//! Voice-First Preemptive Continuous-Batching GPU Scheduler for Inkling-Genesis.
//!
//! Architecture:
//! - Dedicated OS thread owns `Inkling2Engine` exclusively (zero mutex contention on GPU!).
//! - Two priority queues: `voice_queue` (explicit `"voice"`/`"high"` OR prompt <= 512 tokens)
//!   and `normal_queue`.
//! - Heavy prefills (> `prefill_micro_chunk`) execute incrementally via `radix_prefill_begin` +
//!   `radix_prefill_step`, yielding every `~18-25 ms` micro-chunk so incoming voice requests
//!   preempt immediately (`10/10 < 100 ms` TTFT during 32K/128K cold prefills!).
//! - Active decode streams (`C = 1..max_concurrent`) batch across Bank 0 (`inkling-2-mini`) and
//!   Bank 1 (`inkling-2-mini-pi`, `0.34 us` switch):
//!   - `C = 1`: CUDA-graphed `W = 8` DFlash 2 greedy or GPU Gumbel-Max CRN speculative decode.
//!   - `C >= 2` (same bank): ONE shared dense + TMA Grouped MoE + 64-row LM head forward pass
//!     via `verify_multi_stream_tma` (`C * 8 <= 64` tokens in a single weight read!).

use anyhow::{bail, Context, Result};
use genesis_core::copy_spec::{CopySpecConfig, CopySpecPredictor, OnlineNgramLookup, OnlineSam};
use genesis_core::radix_kv::SeqId;
use genesis_core::spec_decode::{
    leviathan_round_seed, uniform_open01, LeviathanRowDesc, NucleusDist, SampleConfig,
    SpecTreePlan, LEV_SALT_DRAFT1, LEV_SALT_DRAFT2, LEV_SALT_DRAFT_ALT,
};
use genesis_core::tokenizer::{
    ChatSegment, InklingTokenizer, Qwen4EncodeSegment, Qwen4Tokenizer, RenderedChatPrompt,
    TOK_ENDOFTEXT, TOK_END_MESSAGE, TOK_EOS_MODEL_END_SAMPLING,
};
use genesis_cuda::{
    build_linear_ancestors, CudaContext, CudaEvent, DensePrecision, ExpertPrecision,
    Inkling2Engine, LmHeadPrecision, Qwen4VisionImageInput, RadixPrefillJob, TokenSlotDesc,
    VisionImageInput,
};
use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc, oneshot};

use crate::protocol::HealthResponse;

/// Inference precision profile for `genesis serve`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InferenceProfile {
    /// Default zero-quality-loss native precision (FP8 dense, FP8 LM head, native MXFP8 L20..23 + NVFP4 L0..19, FP8 Global-8 KV).
    #[default]
    Strict,
    /// Opt-in FP4 speed profile (NVFP4 ALL 24 expert layers, NVFP4 LM head, NVFP4 DFlash 2 drafter, FP8 dense, strict FP8 Global-8 KV).
    Turbo,
}

/// Server configuration for `genesis serve` and integration tests.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub model_dir: PathBuf,
    pub drafter_dir: Option<PathBuf>,
    pub adapter_dir: Option<PathBuf>,
    pub base_model_name: String,
    pub adapter_model_name: String,
    pub host: String,
    pub port: u16,
    pub unix_socket: Option<PathBuf>,
    pub max_context_len: usize,
    pub max_concurrent_streams: usize,
    pub prefill_micro_chunk: usize,
    pub voice_token_threshold: usize,
    pub device_ordinal: i32,
    pub profile: InferenceProfile,
    /// 4-bit NVFP4 DFlash 2 drafter layer weights (CLI default `true`: 8-warp FP16-act fused NVFP4
    /// drafter + NVFP4 drafter LM head saves ~170 MiB VRAM with zero target quality loss; `--draft-weights fp8` sets `false`).
    pub draft_weights_nvfp4: bool,
    /// Optional zero-copy pinned host DDR5 token embedding (`cuMemHostAlloc(DEVICEMAP)`) freeing `~883 MiB`
    /// of GDDR7 VRAM for `640K+` strict FP8 context capacity on 32 GiB GPUs.
    pub host_embed: bool,
    /// Optional local directory root permitted for `file://` or local-path `image_url` inputs
    /// (`None` by default: ONLY bounded `data:image/(png|jpeg|webp);base64,...` URIs are accepted).
    pub image_root: Option<PathBuf>,
    /// Allow binding the unauthenticated HTTP server to a non-loopback address (default `false`).
    pub allow_remote_unauth: bool,
    /// Exit the process cleanly if the dedicated GPU worker thread panics (prevents zombie 503 servers).
    /// Set `false` in in-process integration tests.
    pub exit_on_worker_panic: bool,
    /// Explicitly enable Qwen4 serving backend (also auto-detected from `config.json` `model_type`).
    pub qwen4: bool,
    /// Qwen4 weight layout (`"b"`, `"b-strict"`, or `"a"`).
    pub qwen4_layout: String,
    /// Qwen4 QSA KV dtype (`"fp4"`, `"fp8"`, or `"bf16"`).
    pub qwen4_kv_dtype: String,
    /// Qwen4 drafter backend (`"dflash2"`, `"copy-spec"`, `"mtp"`, or `"none"`).
    pub qwen4_drafter: String,
    /// Qwen4 DFlash 2 hot-vocab size (`98304` default).
    pub qwen4_hot_vocab: usize,
    /// Opt-in lazy 27-layer Qwen4 Vision encoder (`false` = `0 B` vision VRAM!).
    pub qwen4_enable_vision: bool,
    /// Host DDR5 memory budget for Qwen4 `pos % 64` Radix prefix cache (default `2 GiB`).
    pub qwen4_radix_host_bytes: usize,
    /// Optional admission semaphore capacity override (used by overload `HTTP 429` tests).
    pub admission_limit_override: Option<usize>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            model_dir: std::env::var_os("GENESIS_MODEL_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("./models/inkling-2-mini")),
            drafter_dir: std::env::var_os("GENESIS_DRAFTER_DIR").map(PathBuf::from),
            adapter_dir: std::env::var_os("GENESIS_ADAPTER_DIR").map(PathBuf::from),
            base_model_name: "inkling-2-mini".to_string(),
            adapter_model_name: "inkling-2-mini-pi".to_string(),
            host: "127.0.0.1".to_string(),
            port: 18080,
            unix_socket: None,
            max_context_len: 458_752, // 448K strict-parity FP8 Radix KV (~2.2 GiB headroom for C=4 + Lazy Vision!)
            max_concurrent_streams: 4,
            prefill_micro_chunk: 8192,
            voice_token_threshold: 512,
            device_ordinal: 0,
            profile: InferenceProfile::Strict,
            draft_weights_nvfp4: true,
            host_embed: false,
            image_root: None,
            allow_remote_unauth: false,
            exit_on_worker_panic: true,
            qwen4: false,
            qwen4_layout: "b".to_string(),
            qwen4_kv_dtype: "fp4".to_string(),
            qwen4_drafter: "dflash2".to_string(),
            qwen4_hot_vocab: 49_152,
            qwen4_enable_vision: false,
            qwen4_radix_host_bytes: crate::qwen4_radix_cache::DEFAULT_QWEN4_RADIX_HOST_BYTES,
            admission_limit_override: None,
        }
    }
}

/// Process-lifetime cached runtime tuning flags read ONCE via `OnceLock` (zero `getenv` in hot loops).
struct RuntimeTuning {
    disable_copyspec: bool,
    ms_max_t: usize,
    ms_draft_b: usize,
    ms_p_min: f32,
    ms_cum_min: f32,
    use_leviathan: bool,
    use_block_verify: bool,
    use_ffbs: bool,
    greedy_draft_b: usize,
    p_min_opt: Option<f32>,
    p_branch_opt: Option<f32>,
    alt_p_min: f32,
    multi_split: bool,
    draft_temp_scale_override: Option<f32>,
    draft_temp_scale_deep_override: Option<f32>,
    max_tree_w: usize,
    draft_top_p_override: Option<f32>,
    draft_b: usize,
    greedy_p_min: Option<f32>,
    tree_h_thresh: Option<f32>,
    rev_slack_ot: bool,
    rs_cont_cap: usize,
    hop2_thresh: f32,
    hop2_b: usize,
    hop2_c: usize,
    rs3_thresh: f32,
    online_sam: bool,
    sam_min_len: usize,
    exact_trunc: bool,
    p10_lookahead: bool,
    p10_uncertain_m: Option<f32>,
    p10_tree_mode: u8, // 0=off, 1=rs2, 2=rs3, 3=wo2
    p10_root_tscale: f32,
    p10_rs3_rem: f32,
    dinkelbach: bool,
    dk_c_base_us: f32,
    dk_c_exp_us: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SampleModePolicy {
    BlockVerify,
    Leviathan,
    Gumbel,
}

impl SampleModePolicy {
    fn from_env() -> Self {
        match std::env::var("GENESIS_SAMPLE_MODE") {
            Err(_) => Self::BlockVerify,
            Ok(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                "" | "block" | "block_verify" => Self::BlockVerify,
                "leviathan" | "lev" => Self::Leviathan,
                "gumbel" | "gumbel_top16" => Self::Gumbel,
                other => {
                    tracing::warn!(
                        value = other,
                        "Unknown GENESIS_SAMPLE_MODE; expected block|block_verify|leviathan|gumbel; defaulting to block_verify"
                    );
                    Self::BlockVerify
                }
            },
        }
    }
}

fn runtime_tuning() -> &'static RuntimeTuning {
    static TUNING: std::sync::OnceLock<RuntimeTuning> = std::sync::OnceLock::new();
    TUNING.get_or_init(|| {
        let sample_mode = SampleModePolicy::from_env();
        let conf_trunc = std::env::var("GENESIS_CONF_TRUNC")
            .map(|v| v != "0")
            .unwrap_or(true);
        let p10_lookahead = std::env::var("GENESIS_P10_LOOKAHEAD")
            .map(|v| v != "0")
            .unwrap_or(true);
        let p_min_opt = if !conf_trunc {
            None
        } else {
            match std::env::var("GENESIS_P_MIN") {
                Ok(v) => v.parse::<f32>().ok().filter(|&x| x > 0.0),
                Err(_) => Some(if p10_lookahead { 0.28f32 } else { 0.38f32 }),
            }
        };
        let p10_uncertain_m = match std::env::var("GENESIS_P10_UNCERTAIN_M") {
            Ok(v) => v.parse::<f32>().ok().filter(|&x| x > 0.0 && x < 1.0),
            Err(_) => {
                if p10_lookahead && conf_trunc {
                    Some(0.50f32)
                } else {
                    None
                }
            }
        };
        let p_branch_opt = std::env::var("GENESIS_P_BRANCH")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|&x| x > 0.0);
        RuntimeTuning {
            disable_copyspec: std::env::var("GENESIS_DISABLE_COPYSPEC").as_deref() == Ok("1"),
            ms_max_t: std::env::var("GENESIS_MS_MAX_T")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(512)
                .clamp(32, 512),
            ms_draft_b: std::env::var("GENESIS_MS_DRAFT_B")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(8)
                .clamp(1, 16),
            ms_p_min: std::env::var("GENESIS_MS_P_MIN")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(0.0)
                .clamp(0.0, 0.99),
            ms_cum_min: std::env::var("GENESIS_MS_CUM_MIN")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(0.0)
                .clamp(0.0, 0.99),
            use_leviathan: sample_mode != SampleModePolicy::Gumbel,
            use_block_verify: sample_mode == SampleModePolicy::BlockVerify,
            use_ffbs: std::env::var("GENESIS_FFBS").as_deref() == Ok("1"),
            greedy_draft_b: std::env::var("GENESIS_GREEDY_B")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(12)
                .clamp(4, 16),
            p_min_opt,
            p_branch_opt,
            alt_p_min: std::env::var("GENESIS_ALT_P_MIN")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(0.30)
                .clamp(0.0, 1.0),
            multi_split: std::env::var("GENESIS_MULTI_SPLIT").as_deref() == Ok("1"),
            draft_temp_scale_override: std::env::var("GENESIS_DRAFT_TEMP_SCALE")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|&x| x.is_finite() && x > 0.05 && x <= 2.0),
            draft_temp_scale_deep_override: std::env::var("GENESIS_DRAFT_TEMP_SCALE_DEEP")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|&x| x.is_finite() && x > 0.05 && x <= 2.5),
            max_tree_w: std::env::var("GENESIS_TREE_MAX_W")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(8)
                .clamp(4, 16),
            draft_top_p_override: std::env::var("GENESIS_DRAFT_TOPP")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|&x| x.is_finite() && x > 0.0 && x <= 1.0),
            draft_b: std::env::var("GENESIS_DRAFT_B")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(8)
                .clamp(4, 16),
            greedy_p_min: std::env::var("GENESIS_GREEDY_P_MIN")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|&x| x > 0.0),
            tree_h_thresh: std::env::var("GENESIS_TREE_H_THRESH")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|&x| x > 0.0),
            rev_slack_ot: std::env::var("GENESIS_REV_SLACK_OT").as_deref() == Ok("1"),
            rs_cont_cap: std::env::var("GENESIS_RS_CONT_CAP")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(1)
                .clamp(1, 4),
            hop2_thresh: std::env::var("GENESIS_HOP2_THRESH")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(0.0)
                .clamp(0.0, 1.0),
            hop2_b: std::env::var("GENESIS_HOP2_B")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(5)
                .clamp(3, 8),
            hop2_c: std::env::var("GENESIS_HOP2_C")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(3)
                .clamp(2, 3),
            rs3_thresh: std::env::var("GENESIS_RS3_THRESH")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(0.0)
                .clamp(0.0, 1.0),
            online_sam: std::env::var("GENESIS_ONLINE_SAM").as_deref() == Ok("1"),
            sam_min_len: std::env::var("GENESIS_SAM_MIN_LEN")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(4)
                .clamp(2, 8),
            exact_trunc: std::env::var("GENESIS_EXACT_TRUNC").as_deref() == Ok("1"),
            p10_lookahead,
            p10_uncertain_m,
            p10_tree_mode: match std::env::var("GENESIS_P10_TREE").as_deref() {
                Ok("rs2") => 1,
                Ok("rs3") => 2,
                Ok("wo2") => 3,
                _ => 0,
            },
            p10_root_tscale: std::env::var("GENESIS_P10_ROOT_TSCALE")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(1.0)
                .clamp(0.2, 1.5),
            p10_rs3_rem: std::env::var("GENESIS_P10_RS3_REM")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(0.25)
                .clamp(0.01, 0.99),
            dinkelbach: std::env::var("GENESIS_DINKELBACH").as_deref() == Ok("1"),
            dk_c_base_us: std::env::var("GENESIS_DK_C_BASE_US")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(60.0)
                .clamp(5.0, 500.0),
            dk_c_exp_us: std::env::var("GENESIS_DK_C_EXP_US")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(28.0)
                .clamp(2.0, 200.0),
        }
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubmitError {
    Overloaded,
    Stopped,
}

impl std::fmt::Display for SubmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Overloaded => write!(f, "scheduler queue is full; retry later"),
            Self::Stopped => write!(f, "GPU scheduler worker has stopped"),
        }
    }
}

impl std::error::Error for SubmitError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestPriority {
    Voice,
    Normal,
}

#[derive(Debug, Clone)]
pub struct GenerateRequest {
    pub request_id: String,
    pub model_name: String,
    pub bank_id: usize,
    pub prompt_tokens: Vec<u32>,
    pub images: Vec<VisionImageInput>,
    pub qwen4_images: Vec<Qwen4VisionImageInput>,
    pub max_tokens: usize,
    pub sample_cfg: SampleConfig,
    pub priority: RequestPriority,
}

#[derive(Debug, Clone)]
pub enum StreamEvent {
    PrefillDone {
        prompt_tokens: usize,
        cached_tokens: usize,
    },
    Token(u32),
    Done {
        finish_reason: String,
        prompt_tokens: usize,
        cached_tokens: usize,
        completion_tokens: usize,
    },
    Error(String),
}

pub(crate) const SCHEDULER_CMD_CAPACITY: usize = 256;
// Sized to absorb W=128 copy-spec bursts (>8,000 tok/s, e.g. 3,100-token whole-file edits)
// without spurious drops while still bounding per-stream memory against stalled consumers.
pub(crate) const STREAM_EVENT_CAPACITY: usize = 4096;

pub(crate) enum SchedulerCommand {
    Generate {
        req: GenerateRequest,
        tx: mpsc::Sender<StreamEvent>,
        permit: tokio::sync::OwnedSemaphorePermit,
    },
    Health {
        reply: oneshot::Sender<HealthResponse>,
    },
    Shutdown,
}

/// Unified tokenizer handle supporting both Inkling 2 Mini and Qwen 4 serving backends.
#[derive(Clone)]
pub enum ServerTokenizer {
    Inkling(Arc<InklingTokenizer>),
    Qwen4(Arc<Qwen4Tokenizer>),
}

impl ServerTokenizer {
    pub fn is_qwen4(&self) -> bool {
        matches!(self, Self::Qwen4(_))
    }

    pub fn as_inkling(&self) -> Option<&Arc<InklingTokenizer>> {
        match self {
            Self::Inkling(t) => Some(t),
            Self::Qwen4(_) => None,
        }
    }

    pub fn as_qwen4(&self) -> Option<&Arc<Qwen4Tokenizer>> {
        match self {
            Self::Qwen4(t) => Some(t),
            Self::Inkling(_) => None,
        }
    }

    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        match self {
            Self::Inkling(t) => t.encode(text, add_special_tokens),
            Self::Qwen4(t) => {
                if add_special_tokens {
                    t.encode_with_special(text)
                } else {
                    t.encode_ordinary(text)
                }
            }
        }
    }
}

#[inline]
fn hash_bytes_fnv64_step(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

/// Async handle cloned into every Axum route handler.
#[derive(Clone)]
pub struct EngineHandle {
    cmd_tx: mpsc::Sender<SchedulerCommand>,
    pub tokenizer: ServerTokenizer,
    /// Bounded LRU token cache for raw `/v1/completions` text.
    tok_cache: Arc<Mutex<Vec<(u64, String, Vec<u32>)>>>,
    /// Structured segment-safe LRU token cache for `/v1/chat/completions` (immune to control-token injection!).
    chat_tok_cache: Arc<Mutex<Vec<(u64, Vec<ChatSegment>, Vec<u32>)>>>,
    /// Per-segment bounded LRU token cache for Qwen4 chat segments (`(allow_special, hash, text) -> ids`).
    qwen4_seg_cache: Arc<Mutex<Vec<(bool, u64, String, Vec<u32>)>>>,
    pub models: Arc<Vec<(String, usize)>>,
    pub max_context_len: usize,
    pub voice_token_threshold: usize,
    pub image_root: Option<PathBuf>,
    pub created_unix: u64,
    voice_pending: Arc<AtomicUsize>,
    shutdown_flag: Arc<AtomicBool>,
    /// Bounded admission permit held across channel + scheduler queues + active execution (`HTTP 429` when full).
    admission_sem: Arc<tokio::sync::Semaphore>,
}

#[inline]
fn hash_chat_segment_step(mut h: u64, seg: &ChatSegment) -> u64 {
    match seg {
        ChatSegment::Special(id) => {
            h ^= 1u64;
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
            for b in id.to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01B3);
            }
        }
        ChatSegment::Plain(s) => {
            h ^= 2u64;
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
            for &b in s.as_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01B3);
            }
        }
    }
    h
}

fn lru_insert_chat(
    cache: &mut Vec<(u64, Vec<ChatSegment>, Vec<u32>)>,
    max_entries: usize,
    h: u64,
    segs: &[ChatSegment],
    ids: &[u32],
) {
    if let Some(pos) = cache.iter().position(|(eh, es, _)| *eh == h && es.as_slice() == segs) {
        let entry = cache.remove(pos);
        cache.push(entry);
        return;
    }
    if cache.len() >= max_entries {
        cache.remove(0);
    }
    cache.push((h, segs.to_vec(), ids.to_vec()));
}

fn lru_insert_text(
    cache: &mut Vec<(u64, String, Vec<u32>)>,
    max_entries: usize,
    h: u64,
    text: &str,
    ids: &[u32],
) {
    if let Some(pos) = cache.iter().position(|(eh, es, _)| *eh == h && es == text) {
        let entry = cache.remove(pos);
        cache.push(entry);
        return;
    }
    if cache.len() >= max_entries {
        cache.remove(0);
    }
    cache.push((h, text.to_string(), ids.to_vec()));
}

/// Select at most `max_keep` indices from `0..total` (preferring the most recent boundaries plus
/// evenly spaced earlier ones) so per-request prefix snapshotting is strictly `O(1)` bounded!
fn select_bounded_boundary_indices(total: usize, max_keep: usize) -> Vec<usize> {
    if total <= max_keep {
        return (0..total).collect();
    }
    if max_keep == 0 {
        return Vec::new();
    }
    let tail_keep = (max_keep / 2).max(1);
    let head_keep = max_keep - tail_keep;
    let tail_start = total - tail_keep;
    let mut out = Vec::with_capacity(max_keep);
    if head_keep > 0 && tail_start > 0 {
        for i in 0..head_keep {
            let idx = (i * tail_start) / head_keep;
            if out.last().copied() != Some(idx) {
                out.push(idx);
            }
        }
    }
    for idx in tail_start..total {
        if out.last().copied() != Some(idx) {
            out.push(idx);
        }
    }
    out
}

/// Multi-turn `<|end_message|>`-boundary prefix cached chat prompt encoder
/// (100% bit-exact, injection-safe, strictly linear-time & bounded-memory).
fn encode_chat_segments_with_cache(
    tokenizer: &InklingTokenizer,
    cache: &Mutex<Vec<(u64, Vec<ChatSegment>, Vec<u32>)>>,
    segments: &[ChatSegment],
    max_context_len: usize,
) -> Result<Vec<u32>> {
    const MAX_CACHE: usize = 32;
    const MAX_SNAPSHOTS_PER_REQ: usize = 8;
    const MAX_CACHED_PROMPT_BYTES: usize = 16 * 1024 * 1024;

    let total_plain_bytes: usize = segments
        .iter()
        .map(|s| match s {
            ChatSegment::Plain(p) => p.len(),
            ChatSegment::Special(_) => 0,
        })
        .sum();
    if total_plain_bytes > MAX_CACHED_PROMPT_BYTES.max(max_context_len.saturating_mul(32)) {
        bail!(
            "prompt text size {} bytes exceeds maximum allowed limit",
            total_plain_bytes
        );
    }

    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    let mut boundaries: Vec<(usize, u64)> = Vec::new();
    for (idx, seg) in segments.iter().enumerate() {
        h = hash_chat_segment_step(h, seg);
        if matches!(seg, ChatSegment::Special(TOK_END_MESSAGE)) {
            boundaries.push((idx + 1, h));
        }
    }
    let full_h = h;

    // 1. Exact full-prompt hit or longest cached `<|end_message|>` turn-boundary prefix hit
    let mut matched_end = 0usize;
    let mut ids: Vec<u32> = Vec::new();
    if let Ok(mut guard) = cache.lock() {
        if let Some(pos) = guard
            .iter()
            .position(|(eh, es, _)| *eh == full_h && es.as_slice() == segments)
        {
            let entry = guard.remove(pos);
            let out = entry.2.clone();
            guard.push(entry);
            return Ok(out);
        }
        for &(b_end, bh) in boundaries.iter().rev() {
            let pfx = &segments[..b_end];
            if let Some(pos) = guard
                .iter()
                .position(|(eh, es, _)| *eh == bh && es.as_slice() == pfx)
            {
                let entry = guard.remove(pos);
                ids = entry.2.clone();
                guard.push(entry);
                matched_end = b_end;
                break;
            }
        }
    }

    // 2. Encode ONLY uncached suffix segments; record ONLY lightweight offsets (zero O(N^2) clones!)
    //    and enforce `max_context_len` BEFORE caching anything.
    let mut new_offsets: Vec<(usize, u64, usize)> = Vec::new();
    let mut running_h: u64 = if matched_end == 0 {
        0xCBF2_9CE4_8422_2325
    } else {
        boundaries
            .iter()
            .find(|&&(b, _)| b == matched_end)
            .map(|&(_, bh)| bh)
            .unwrap_or(0xCBF2_9CE4_8422_2325)
    };
    for (rel_idx, seg) in segments[matched_end..].iter().enumerate() {
        let abs_end = matched_end + rel_idx + 1;
        running_h = hash_chat_segment_step(running_h, seg);
        match seg {
            ChatSegment::Special(tok_id) => {
                ids.push(*tok_id);
                if ids.len() >= max_context_len {
                    bail!(
                        "prompt length {} exceeds max_context_len {}",
                        ids.len(),
                        max_context_len
                    );
                }
                if *tok_id == TOK_END_MESSAGE && ids.len() >= 16 {
                    new_offsets.push((abs_end, running_h, ids.len()));
                }
            }
            ChatSegment::Plain(s) => {
                if !s.is_empty() {
                    let piece = tokenizer.encode_plain(s)?;
                    if ids.len().saturating_add(piece.len()) >= max_context_len {
                        bail!(
                            "prompt length {} exceeds max_context_len {}",
                            ids.len().saturating_add(piece.len()),
                            max_context_len
                        );
                    }
                    ids.extend_from_slice(&piece);
                }
            }
        }
    }

    if total_plain_bytes <= MAX_CACHED_PROMPT_BYTES {
        let selected = select_bounded_boundary_indices(new_offsets.len(), MAX_SNAPSHOTS_PER_REQ);
        if let Ok(mut guard) = cache.lock() {
            for idx in selected {
                let (b_end, bh, id_len) = new_offsets[idx];
                lru_insert_chat(&mut guard, MAX_CACHE, bh, &segments[..b_end], &ids[..id_len]);
            }
            if ids.len() >= 16 {
                lru_insert_chat(&mut guard, MAX_CACHE, full_h, segments, &ids);
            }
        }
    }
    Ok(ids)
}

/// Multi-turn `<|end_message|>`-boundary prefix cached raw text encoder for `/v1/completions`
/// (strictly O(N) incremental FNV hashing, bounded <= 8 boundary snapshots per request, pre-cap check).
fn encode_text_with_cache(
    tokenizer: &InklingTokenizer,
    cache: &Mutex<Vec<(u64, String, Vec<u32>)>>,
    text: &str,
    max_context_len: usize,
) -> Result<Vec<u32>> {
    const MAX_CACHE: usize = 32;
    const MAX_SNAPSHOTS_PER_REQ: usize = 8;
    const MAX_CACHED_PROMPT_BYTES: usize = 16 * 1024 * 1024;
    const TURN_DELIM: &str = "<|end_message|>";

    if text.len() > MAX_CACHED_PROMPT_BYTES.max(max_context_len.saturating_mul(32)) {
        bail!(
            "prompt text size {} bytes exceeds maximum allowed limit",
            text.len()
        );
    }

    // Single linear O(N) pass computing incremental FNV-1a hashes for every `<|end_message|>` boundary!
    let mut boundaries: Vec<(usize, u64)> = Vec::new();
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    let mut prev = 0usize;
    for (pos, _) in text.match_indices(TURN_DELIM) {
        let b_end = pos + TURN_DELIM.len();
        h = hash_bytes_fnv64_step(h, &text.as_bytes()[prev..b_end]);
        prev = b_end;
        if b_end < text.len() {
            boundaries.push((b_end, h));
        }
    }
    if prev < text.len() {
        h = hash_bytes_fnv64_step(h, &text.as_bytes()[prev..]);
    }
    let full_h = h;

    // 1. Exact full-text hit or longest cached `<|end_message|>` turn-boundary prefix hit
    let mut matched_end = 0usize;
    let mut ids: Vec<u32> = Vec::new();
    if let Ok(mut guard) = cache.lock() {
        if let Some(pos) = guard.iter().position(|(eh, es, _)| *eh == full_h && es == text) {
            let entry = guard.remove(pos);
            let out = entry.2.clone();
            guard.push(entry);
            return Ok(out);
        }
        for &(b_end, bh) in boundaries.iter().rev() {
            let pfx = &text[..b_end];
            if let Some(pos) = guard.iter().position(|(eh, es, _)| *eh == bh && es == pfx) {
                let entry = guard.remove(pos);
                ids = entry.2.clone();
                guard.push(entry);
                matched_end = b_end;
                break;
            }
        }
    }

    // 2. Encode each uncached turn segment cleanly between atomic `<|end_message|>` delimiters,
    //    recording only `(b_end, bh, id_len)` offsets (zero O(N^2) clones or re-hashes!).
    let mut cur = matched_end;
    let mut new_offsets: Vec<(usize, u64, usize)> = Vec::new();
    for &(b_end, bh) in &boundaries {
        if b_end <= cur {
            continue;
        }
        let piece_ids = tokenizer.encode(&text[cur..b_end], false)?;
        if ids.len().saturating_add(piece_ids.len()) >= max_context_len {
            bail!(
                "prompt length {} exceeds max_context_len {}",
                ids.len().saturating_add(piece_ids.len()),
                max_context_len
            );
        }
        ids.extend_from_slice(&piece_ids);
        cur = b_end;
        if b_end >= 64 {
            new_offsets.push((b_end, bh, ids.len()));
        }
    }
    if cur < text.len() {
        let tail_ids = tokenizer.encode(&text[cur..], false)?;
        if ids.len().saturating_add(tail_ids.len()) >= max_context_len {
            bail!(
                "prompt length {} exceeds max_context_len {}",
                ids.len().saturating_add(tail_ids.len()),
                max_context_len
            );
        }
        ids.extend_from_slice(&tail_ids);
    }

    if text.len() <= MAX_CACHED_PROMPT_BYTES {
        let selected = select_bounded_boundary_indices(new_offsets.len(), MAX_SNAPSHOTS_PER_REQ);
        if let Ok(mut guard) = cache.lock() {
            for idx in selected {
                let (b_end, bh, id_len) = new_offsets[idx];
                lru_insert_text(&mut guard, MAX_CACHE, bh, &text[..b_end], &ids[..id_len]);
            }
            if text.len() >= 64 {
                lru_insert_text(&mut guard, MAX_CACHE, full_h, text, &ids);
            }
        }
    }
    Ok(ids)
}

impl EngineHandle {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_qwen4(
        cmd_tx: mpsc::Sender<SchedulerCommand>,
        tokenizer: Arc<Qwen4Tokenizer>,
        models: Vec<(String, usize)>,
        max_context_len: usize,
        voice_token_threshold: usize,
        image_root: Option<PathBuf>,
        created_unix: u64,
        voice_pending: Arc<AtomicUsize>,
        shutdown_flag: Arc<AtomicBool>,
        admission_cap: usize,
    ) -> Self {
        Self {
            cmd_tx,
            tokenizer: ServerTokenizer::Qwen4(tokenizer),
            tok_cache: Arc::new(Mutex::new(Vec::new())),
            chat_tok_cache: Arc::new(Mutex::new(Vec::new())),
            qwen4_seg_cache: Arc::new(Mutex::new(Vec::new())),
            models: Arc::new(models),
            max_context_len,
            voice_token_threshold,
            image_root,
            created_unix,
            voice_pending,
            shutdown_flag,
            admission_sem: Arc::new(tokio::sync::Semaphore::new(admission_cap.max(1))),
        }
    }

    pub fn is_qwen4(&self) -> bool {
        self.tokenizer.is_qwen4()
    }

    /// Segment-level bounded LRU cached encoder for Qwen4 chat prompts (accelerates repeated
    /// shared system prompts / multi-turn histories from ~7 ms CPU regex/BPE down to ~0.01 ms!).
    pub fn encode_qwen4_segments_cached(
        &self,
        segments: &[Qwen4EncodeSegment],
    ) -> Result<Vec<u32>> {
        const MAX_SEG_CACHE: usize = 64;
        const MIN_CACHE_BYTES: usize = 128;
        const MAX_CACHE_BYTES: usize = 4 * 1024 * 1024;
        let Some(tok) = self.tokenizer.as_qwen4() else {
            bail!("encode_qwen4_segments_cached called on non-Qwen4 tokenizer");
        };
        let mut ids = Vec::with_capacity(segments.len() * 16);
        for seg in segments {
            if seg.text.is_empty() {
                continue;
            }
            let cacheable = seg.text.len() >= MIN_CACHE_BYTES && seg.text.len() <= MAX_CACHE_BYTES;
            if cacheable {
                let h = hash_bytes_fnv64_step(0xCBF2_9CE4_8422_2325, seg.text.as_bytes());
                let cached = self.qwen4_seg_cache.lock().ok().and_then(|mut g| {
                    g.iter()
                        .position(|(sp, eh, s, _)| *sp == seg.allow_special && *eh == h && s == &seg.text)
                        .map(|pos| {
                            let entry = g.remove(pos);
                            let out = entry.3.clone();
                            g.push(entry);
                            out
                        })
                });
                if let Some(piece) = cached {
                    ids.extend_from_slice(&piece);
                    continue;
                }
                let piece = tok.tokenize_segment(&seg.text, seg.allow_special)?;
                if let Ok(mut g) = self.qwen4_seg_cache.lock() {
                    if g.len() >= MAX_SEG_CACHE {
                        g.remove(0);
                    }
                    g.push((seg.allow_special, h, seg.text.clone(), piece.clone()));
                }
                ids.extend_from_slice(&piece);
            } else {
                let piece = tok.tokenize_segment(&seg.text, seg.allow_special)?;
                ids.extend_from_slice(&piece);
            }
        }
        Ok(ids)
    }

    /// Control-token-injection-safe multi-turn prefix cached encoding for rendered chat prompts.
    pub fn encode_chat_prompt_cached(&self, rendered: &RenderedChatPrompt) -> Result<Vec<u32>> {
        let Some(tok) = self.tokenizer.as_inkling() else {
            bail!("encode_chat_prompt_cached called on non-Inkling tokenizer");
        };
        encode_chat_segments_with_cache(
            tok,
            &self.chat_tok_cache,
            &rendered.segments,
            self.max_context_len,
        )
    }

    /// Exact-match + `<|end_message|>`-turn prefix cached tokenization for raw `/v1/completions` text.
    pub fn encode_cached(&self, text: &str) -> Result<Vec<u32>> {
        match &self.tokenizer {
            ServerTokenizer::Inkling(tok) => {
                encode_text_with_cache(tok, &self.tok_cache, text, self.max_context_len)
            }
            ServerTokenizer::Qwen4(tok) => {
                let ids = tok.encode_ordinary(text)?;
                if ids.len() >= self.max_context_len {
                    bail!(
                        "prompt length {} exceeds max_context_len {}",
                        ids.len(),
                        self.max_context_len
                    );
                }
                Ok(ids)
            }
        }
    }
    pub fn resolve_model(&self, requested: Option<&str>) -> Result<(String, usize)> {
        let name = requested
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.models[0].0);
        for (mname, bank_id) in self.models.iter() {
            if mname == name {
                return Ok((mname.clone(), *bank_id));
            }
        }
        // Friendly fallback for base alias if user passes full checkpoint directory name
        if name.contains("Inkling-2-Mini")
            || name.contains("Qwen4")
            || name.eq_ignore_ascii_case("qwen4")
            || name == "default"
        {
            return Ok(self.models[0].clone());
        }
        let avail: Vec<&str> = self.models.iter().map(|(m, _)| m.as_str()).collect();
        bail!("unknown model '{name}' (available: {})", avail.join(", "))
    }

    pub fn submit(
        &self,
        req: GenerateRequest,
    ) -> std::result::Result<mpsc::Receiver<StreamEvent>, SubmitError> {
        let permit = self
            .admission_sem
            .clone()
            .try_acquire_owned()
            .map_err(|_| SubmitError::Overloaded)?;
        let (tx, rx) = mpsc::channel(STREAM_EVENT_CAPACITY);
        let is_voice = req.priority == RequestPriority::Voice;
        if is_voice {
            self.voice_pending.fetch_add(1, Ordering::Release);
        }
        match self.cmd_tx.try_send(SchedulerCommand::Generate { req, tx, permit }) {
            Ok(()) => Ok(rx),
            Err(mpsc::error::TrySendError::Full(_)) => {
                if is_voice {
                    self.voice_pending.fetch_sub(1, Ordering::AcqRel);
                }
                Err(SubmitError::Overloaded)
            }
            Err(mpsc::error::TrySendError::Closed(_)) => {
                if is_voice {
                    self.voice_pending.fetch_sub(1, Ordering::AcqRel);
                }
                Err(SubmitError::Stopped)
            }
        }
    }

    pub async fn health(&self) -> Result<HealthResponse> {
        let (tx, rx) = oneshot::channel();
        self.cmd_tx
            .send_timeout(
                SchedulerCommand::Health { reply: tx },
                std::time::Duration::from_millis(500),
            )
            .await
            .map_err(|_| anyhow::anyhow!("GPU scheduler worker unavailable or overloaded"))?;
        rx.await.context("GPU scheduler dropped health reply")
    }

    pub fn shutdown(&self) {
        self.shutdown_flag.store(true, Ordering::Release);
        let _ = self.cmd_tx.try_send(SchedulerCommand::Shutdown);
    }
}

struct QueuedRequest {
    req: GenerateRequest,
    tx: mpsc::Sender<StreamEvent>,
    permit: tokio::sync::OwnedSemaphorePermit,
}

struct ActivePrefill {
    req: GenerateRequest,
    tx: mpsc::Sender<StreamEvent>,
    permit: tokio::sync::OwnedSemaphorePermit,
    job: RadixPrefillJob,
}

struct ActiveDecode {
    req: GenerateRequest,
    tx: mpsc::Sender<StreamEvent>,
    _permit: tokio::sync::OwnedSemaphorePermit,
    seq_id: SeqId,
    bank_id: usize,
    seq_len: usize,
    prompt_tokens: usize,
    cached_tokens: usize,
    pending_token: u32,
    emitted: usize,
    is_voice: bool,
    dropped: bool,
    copy_spec: Option<CopySpecPredictor>,
    pld: OnlineNgramLookup,
    sam: Option<OnlineSam>,
    pld_streak: usize,
    shortlist_ok: bool,
    steps: usize,
    draft_ms: f64,
    verify_ms: f64,
    commit_ms: f64,
    sum_w: usize,
    tree_steps: usize,
    alt_wins: usize,
    /// Online EMA throughput rate `lambda* = E[tau] / E[round_us]` (strictly from prior committed rounds!).
    ema_lambda_tok_per_us: f32,
}

#[inline]
fn try_emit_event(tx: &mpsc::Sender<StreamEvent>, ev: StreamEvent) -> bool {
    match tx.try_send(ev) {
        Ok(()) => true,
        Err(mpsc::error::TrySendError::Full(_)) => {
            tracing::warn!("Dropping slow consumer stream after exceeding bounded event buffer ({STREAM_EVENT_CAPACITY})");
            false
        }
        Err(mpsc::error::TrySendError::Closed(_)) => false,
    }
}

#[inline]
fn emit_decode_event(st: &mut ActiveDecode, ev: StreamEvent) -> bool {
    if !try_emit_event(&st.tx, ev) {
        st.dropped = true;
        false
    } else {
        true
    }
}

/// Spawn the dedicated GPU worker thread, load the engine + DFlash 2 + optional LoRA Bank 1 +
/// enable Tiered FP8 Radix KV, and return `(EngineHandle, JoinHandle)`.
pub fn start_scheduler(
    cfg: ServerConfig,
) -> Result<(EngineHandle, std::thread::JoinHandle<()>)> {
    if cfg.qwen4 || crate::qwen4_scheduler::detect_qwen4_model_type(&cfg.model_dir).is_some() {
        return crate::qwen4_scheduler::start_qwen4_scheduler(cfg);
    }
    if !(1..=64).contains(&cfg.max_concurrent_streams) {
        bail!(
            "max_concurrent_streams must be in 1..=64, got {}",
            cfg.max_concurrent_streams
        );
    }
    let tokenizer = Arc::new(
        InklingTokenizer::from_model_dir(&cfg.model_dir)
            .with_context(|| format!("failed to load tokenizer from {}", cfg.model_dir.display()))?,
    );
    let created_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();

    let (cmd_tx, cmd_rx) = mpsc::channel::<SchedulerCommand>(SCHEDULER_CMD_CAPACITY);
    let (ready_tx, ready_rx) =
        std::sync::mpsc::sync_channel::<Result<(Vec<(String, usize)>, usize)>>(1);
    let voice_pending = Arc::new(AtomicUsize::new(0));
    let shutdown_flag = Arc::new(AtomicBool::new(false));
    let vp_worker = Arc::clone(&voice_pending);
    let sf_worker = Arc::clone(&shutdown_flag);
    let voice_thresh = cfg.voice_token_threshold;
    let image_root = cfg.image_root.clone();
    let admission_cap = cfg.admission_limit_override.unwrap_or(SCHEDULER_CMD_CAPACITY);

    let worker_handle = std::thread::Builder::new()
        .name("genesis-gpu-scheduler".to_string())
        .spawn(move || {
            let exit_on_panic = cfg.exit_on_worker_panic;
            let init_res = init_engine(&cfg);
            match init_res {
                Ok((mut engine, models, effective_max_ctx)) => {
                    let _ = ready_tx.send(Ok((models.clone(), effective_max_ctx)));
                    let run_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        run_worker_loop(
                            &mut engine,
                            &cfg,
                            effective_max_ctx,
                            &models,
                            cmd_rx,
                            vp_worker,
                            sf_worker,
                        );
                    }));
                    if let Err(payload) = run_res {
                        let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                            (*s).to_string()
                        } else if let Some(s) = payload.downcast_ref::<String>() {
                            s.clone()
                        } else {
                            "unknown panic payload".to_string()
                        };
                        tracing::error!(panic = %msg, "FATAL: genesis-gpu-scheduler thread panicked");
                        eprintln!("FATAL: genesis-gpu-scheduler thread panicked: {msg}");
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
        .context("failed to spawn genesis-gpu-scheduler thread")?;

    let (models, effective_max_ctx) = ready_rx
        .recv()
        .context("GPU scheduler thread panicked during initialization")??;

    let handle = EngineHandle {
        cmd_tx,
        tokenizer: ServerTokenizer::Inkling(tokenizer),
        tok_cache: Arc::new(Mutex::new(Vec::new())),
        chat_tok_cache: Arc::new(Mutex::new(Vec::new())),
        qwen4_seg_cache: Arc::new(Mutex::new(Vec::new())),
        models: Arc::new(models),
        max_context_len: effective_max_ctx,
        voice_token_threshold: voice_thresh,
        image_root,
        created_unix,
        voice_pending,
        shutdown_flag,
        admission_sem: Arc::new(tokio::sync::Semaphore::new(admission_cap)),
    };
    Ok((handle, worker_handle))
}

fn init_engine(cfg: &ServerConfig) -> Result<(Inkling2Engine, Vec<(String, usize)>, usize)> {
    // SM120 Multi-GPU portability: dynamically probe SM count & actual free VRAM via CUDA Driver API
    let dev_info = CudaContext::new(cfg.device_ordinal)?.device_info()?;
    let total_gib = dev_info.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let free_gib = dev_info.free_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    // Component-aware VRAM reserve (base model + scratch + CUDA driver/cubins + C=4 lazy slots/frontiers/graphs);
    // each 64-tok Global-8 FP8 KV page costs 1,064,960 bytes (~16.64 KiB/tok).
    let mut reserve_bytes: usize = match cfg.profile {
        InferenceProfile::Strict => (20usize << 30) + (200usize << 20), // ~20.20 GiB (leaves >= 1.9 GiB runtime headroom!)
        InferenceProfile::Turbo => (18usize << 30) + (100usize << 20),  // ~18.10 GiB (-2.1 GiB NVFP4)
    };
    if cfg.adapter_dir.is_some() {
        reserve_bytes += 440usize << 20; // Bank 1 pre-merged FP8 LoRA (~432.7 MiB)
    }
    if cfg.drafter_dir.is_some() {
        reserve_bytes += if cfg.draft_weights_nvfp4 {
            750usize << 20
        } else {
            920usize << 20
        }; // DFlash 2 drafter + NVFP4 drafter LM head
    }
    if cfg.host_embed {
        reserve_bytes = reserve_bytes.saturating_sub(880usize << 20); // -883.4 MiB zero-copy host embed
    }
    // Each active concurrent slot above 4 lazily allocates ~143.4 MiB (C<=32, DFlash2 2048-tok) or
    // ~113.4 MiB (C>32 elastic DFlash2 512-tok, 0.0000 target quality loss, full SWA-1024 retained!).
    let elastic_c64 = cfg.max_concurrent_streams > 32;
    if elastic_c64 {
        // Reserve full 116 MiB/slot + 512 MiB CUDA-graph headroom so C=64 Strict+Turbo get ~48K-160K FP8 KV & never OOM!
        reserve_bytes = reserve_bytes.saturating_sub(768usize << 20);
        reserve_bytes += (cfg.max_concurrent_streams - 4) * (116usize << 20) + (512usize << 20);
    } else if cfg.max_concurrent_streams > 4 {
        reserve_bytes += (cfg.max_concurrent_streams - 4) * (150usize << 20) + (384usize << 20);
    }
    let kv_budget = dev_info.free_vram_bytes.saturating_sub(reserve_bytes);
    let dynamic_cap_tokens = (kv_budget / 1_064_960) * 64;
    if dynamic_cap_tokens < 2048 {
        bail!(
            "insufficient free VRAM ({:.2} GiB free, need > {:.2} GiB reserve + >= 2048 KV tokens) for max_concurrent={}",
            free_gib,
            reserve_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            cfg.max_concurrent_streams
        );
    }
    let effective_max_ctx = cfg.max_context_len.min(dynamic_cap_tokens);
    let (lm_head_prec, dense_prec, expert_prec, profile_tag) = match cfg.profile {
        InferenceProfile::Strict => (
            LmHeadPrecision::Fp8,
            DensePrecision::Fp8,
            ExpertPrecision::Native,
            "strict",
        ),
        InferenceProfile::Turbo => (
            LmHeadPrecision::Nvfp4,
            DensePrecision::Fp8,
            ExpertPrecision::Nvfp4All,
            "turbo",
        ),
    };
    let draft_nvfp4 = cfg.draft_weights_nvfp4;
    tracing::info!(
        device = %dev_info.name,
        sm_count = dev_info.sm_count,
        sm_arch = format_args!("sm_{}{}", dev_info.sm_major, dev_info.sm_minor),
        total_vram_gib = format_args!("{total_gib:.2}"),
        free_vram_gib = format_args!("{free_gib:.2}"),
        model = %cfg.model_dir.display(),
        profile = profile_tag,
        max_ctx = effective_max_ctx,
        max_concurrent = cfg.max_concurrent_streams,
        "Loading GENESIS SM120a engine (strict FP8 Radix KV)..."
    );
    // Chunk size matches prefill_micro_chunk (4096..=8192) to avoid clamping 8K Layer-Major prefill.
    let init_chunk = cfg.prefill_micro_chunk.clamp(4096, 8192);
    let mut engine = Inkling2Engine::load_with_all_options(
        &cfg.model_dir,
        cfg.device_ordinal,
        effective_max_ctx,
        init_chunk,
        lm_head_prec,
        dense_prec,
        expert_prec,
        cfg.host_embed,
    )?;

    let mut models = vec![(cfg.base_model_name.clone(), 0usize)];
    if let Some(ref adapter_dir) = cfg.adapter_dir {
        let info = engine.attach_lora_adapter_bank(adapter_dir, &cfg.adapter_model_name)?;
        models.push((cfg.adapter_model_name.clone(), info.bank_id));
        tracing::info!(
            adapter = %adapter_dir.display(),
            model_name = %cfg.adapter_model_name,
            bank_id = info.bank_id,
            vram_mib = format_args!("{:.1}", info.vram_bytes as f64 / (1024.0 * 1024.0)),
            "Loaded pre-merged FP8 LoRA Bank 1 (0.34 us switching)"
        );
    }
    if let Some(ref df_dir) = cfg.drafter_dir {
        let slot_df_win = if elastic_c64 { Some(512usize) } else { None };
        engine.attach_dflash2_with_opts(df_dir, draft_nvfp4, slot_df_win)?;
        tracing::info!(
            drafter = %df_dir.display(),
            weights = if draft_nvfp4 { "nvfp4" } else { "fp8" },
            slot_kv_win = slot_df_win.unwrap_or(2048),
            "Attached DFlash 2 drafter"
        );
    }
    // Host-DDR5 spillover budget: when GPU FP8 Radix KV already covers >= 256K tokens (512K–768K
    // on 32 GiB), avoid synchronous cold-prefill eviction spills to DDR5 by default (overrideable
    // via `GENESIS_HOST_SPILL_PAGES`); on smaller GPU pools keep 1024 host spill pages (~65K ctx).
    let host_spill_pages: usize = std::env::var("GENESIS_HOST_SPILL_PAGES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| if effective_max_ctx >= 262_144 { 0 } else { 1024 });
    engine.enable_radix_kv(host_spill_pages, 64, cfg.max_concurrent_streams + 3);
    if std::env::var("GENESIS_DISABLE_PREWARM").as_deref() != Ok("1") {
        let t_pw = std::time::Instant::now();
        let bank_ids: Vec<usize> = models.iter().map(|(_, bid)| *bid).collect();
        match engine.prewarm_single_stream_graphs(&bank_ids) {
            Ok((n_spec, n_draft)) => {
                tracing::info!(
                    spec_graphs = n_spec,
                    draft_graphs = n_draft,
                    prewarm_ms = format_args!("{:.1}", t_pw.elapsed().as_secs_f64() * 1000.0),
                    "Pre-warmed single-stream CUDA graphs (0 lazy mid-request capture)"
                );
            }
            Err(e) => {
                tracing::warn!(error = %format!("{e:#}"), "Single-stream graph pre-warm skipped");
            }
        }
    }
    let (eng_gib, dev_gib, tot_gib) = engine.vram_stats()?;
    tracing::info!(
        engine_vram_gib = format_args!("{eng_gib:.2}"),
        device_used_gib = format_args!("{dev_gib:.2}"),
        device_total_gib = format_args!("{tot_gib:.2}"),
        effective_max_ctx,
        "Inkling-Genesis engine ready!"
    );
    Ok((engine, models, effective_max_ctx))
}

#[inline]
fn is_eos_token(tok: u32) -> bool {
    tok == TOK_EOS_MODEL_END_SAMPLING || tok == TOK_ENDOFTEXT
}

fn sample_first_token(
    engine: &Inkling2Engine,
    logits: &[f32],
    prompt_len: usize,
    cfg: SampleConfig,
) -> Result<u32> {
    if !cfg.temperature.is_finite() || cfg.temperature <= 1e-6 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return Ok(best_i as u32);
    }
    let pos_id = prompt_len.saturating_sub(1) as i32;
    let out = engine.sample_gumbel_gpu_from_host_logits(logits, &[pos_id], cfg)?;
    Ok(out[0])
}

/// Quarantine a closing sequence behind a GPU stream event so its Radix KV pages and
/// sequence slot are NEVER freed or reused while an in-flight kernel could still read them.
fn quarantine_close(
    engine: &mut Inkling2Engine,
    quarantine: &mut Vec<(SeqId, CudaEvent)>,
    seq_id: SeqId,
) {
    match engine.record_step_done_event() {
        Ok(ev) => quarantine.push((seq_id, ev)),
        Err(ev_err) => match engine.sync_stream() {
            Ok(()) => {
                if let Err(e) = engine.radix_close_sequence(seq_id) {
                    tracing::error!(seq_id, error = %e, "radix_close_sequence failed after fallback sync");
                }
            }
            Err(sync_err) => {
                // E7: Do NOT recycle KV pages or slot if GPU fence failed!
                tracing::error!(
                    seq_id,
                    ev_err = %ev_err,
                    sync_err = %sync_err,
                    "quarantine GPU fence failed; withholding sequence slot recycle to prevent aliasing"
                );
            }
        },
    }
}

/// Reap quarantined sequences whose GPU step-done event has completed (`cuEventQuery`).
/// If `force_all` is true, waits for every pending event via `cuEventSynchronize` first.
fn drain_quarantine(
    engine: &mut Inkling2Engine,
    quarantine: &mut Vec<(SeqId, CudaEvent)>,
    force_all: bool,
) {
    if quarantine.is_empty() {
        return;
    }
    let mut i = 0;
    while i < quarantine.len() {
        let ready = if force_all {
            match quarantine[i].1.synchronize() {
                Ok(()) => true,
                Err(e) => {
                    tracing::error!(
                        seq_id = quarantine[i].0,
                        error = %e,
                        "quarantine cuEventSynchronize failed; attempting stream sync before close"
                    );
                    match engine.sync_stream() {
                        Ok(()) => true,
                        Err(se) => {
                            tracing::error!(
                                seq_id = quarantine[i].0,
                                error = %se,
                                "quarantine stream sync failed; withholding slot recycle"
                            );
                            false
                        }
                    }
                }
            }
        } else {
            match quarantine[i].1.is_complete() {
                Ok(done) => done,
                Err(e) => {
                    tracing::error!(
                        seq_id = quarantine[i].0,
                        error = %e,
                        "quarantine cuEventQuery failed; attempting stream sync before close"
                    );
                    match engine.sync_stream() {
                        Ok(()) => true,
                        Err(se) => {
                            tracing::error!(
                                seq_id = quarantine[i].0,
                                error = %se,
                                "quarantine stream sync failed; withholding slot recycle"
                            );
                            false
                        }
                    }
                }
            }
        };
        if ready {
            let (seq_id, _ev) = quarantine.swap_remove(i);
            if let Err(e) = engine.radix_close_sequence(seq_id) {
                tracing::error!(seq_id, error = %e, "radix_close_sequence failed during quarantine drain");
            }
        } else {
            i += 1;
        }
    }
}

fn finish_and_close(
    engine: &mut Inkling2Engine,
    quarantine: &mut Vec<(SeqId, CudaEvent)>,
    st: &ActiveDecode,
    finish_reason: &str,
) {
    if st.steps > 0 {
        let tau = st.emitted.saturating_sub(1) as f64 / st.steps as f64;
        tracing::info!(
            seq_id = st.seq_id,
            temp = format_args!("{:.2}", st.req.sample_cfg.temperature),
            emitted = st.emitted,
            steps = st.steps,
            tau = format_args!("{tau:.2}"),
            draft_ms = format_args!("{:.2}", st.draft_ms / st.steps as f64),
            verify_ms = format_args!("{:.2}", st.verify_ms / st.steps as f64),
            commit_ms = format_args!("{:.2}", st.commit_ms / st.steps as f64),
            avg_w = format_args!("{:.2}", st.sum_w as f64 / st.steps as f64),
            tree_steps = st.tree_steps,
            alt_wins = st.alt_wins,
            "decode_stats"
        );
    }
    let _ = try_emit_event(
        &st.tx,
        StreamEvent::Done {
            finish_reason: finish_reason.to_string(),
            prompt_tokens: st.prompt_tokens,
            cached_tokens: st.cached_tokens,
            completion_tokens: st.emitted,
        },
    );
    quarantine_close(engine, quarantine, st.seq_id);
}

fn run_worker_loop(
    engine: &mut Inkling2Engine,
    cfg: &ServerConfig,
    effective_max_ctx: usize,
    models: &[(String, usize)],
    mut cmd_rx: mpsc::Receiver<SchedulerCommand>,
    voice_pending: Arc<AtomicUsize>,
    shutdown_flag: Arc<AtomicBool>,
) {
    let mut voice_queue: VecDeque<QueuedRequest> = VecDeque::new();
    let mut normal_queue: VecDeque<QueuedRequest> = VecDeque::new();
    let mut voice_prefill: Option<ActivePrefill> = None;
    let mut active_prefill: Option<ActivePrefill> = None;
    let mut active_decodes: Vec<ActiveDecode> = Vec::new();
    let mut paused_normal_decodes: VecDeque<ActiveDecode> = VecDeque::new();
    let mut quarantine: Vec<(SeqId, CudaEvent)> = Vec::new();
    let mut prefill_decode_turn = 0usize;

    let build_health = |eng: &Inkling2Engine, active_cnt: usize| -> HealthResponse {
        let (eng_gib, dev_gib, _) = eng.vram_stats().unwrap_or((0.0, 0.0, 0.0));
        let (cached_pages, spill_pages) = eng.radix_cache_stats().unwrap_or((0, 0));
        HealthResponse {
            status: "ok".to_string(),
            engine: "genesis".to_string(),
            models: models.iter().map(|(m, _)| m.clone()).collect(),
            max_context_len: effective_max_ctx,
            max_concurrent_streams: cfg.max_concurrent_streams,
            dflash2_enabled: eng.has_dflash2(),
            vision_loaded: eng.is_vision_loaded(),
            engine_vram_gib: eng_gib,
            device_used_gib: dev_gib,
            radix_cached_pages: cached_pages,
            radix_host_spill_pages: spill_pages,
            active_streams: active_cnt,
            layout: None,
            model_type: None,
            radix_cached_bytes: None,
        }
    };

    let classify_and_enqueue = |eng: &Inkling2Engine,
                                req: GenerateRequest,
                                tx: mpsc::Sender<StreamEvent>,
                                permit: tokio::sync::OwnedSemaphorePermit,
                                vq: &mut VecDeque<QueuedRequest>,
                                nq: &mut VecDeque<QueuedRequest>,
                                vp: &AtomicUsize| {
        if tx.is_closed() {
            if req.priority == RequestPriority::Voice {
                vp.fetch_sub(1, Ordering::AcqRel);
            }
            drop(permit);
            return;
        }
        if req.priority == RequestPriority::Voice {
            vq.push_back(QueuedRequest { req, tx, permit });
            return;
        }
        // SRPF Warm-Voice Auto-Promotion: if uncached Radix suffix <= voice_token_threshold
        // (e.g. a 6.5K warm voice system prompt + 15-token user turn -> ~70 uncached tokens!),
        // promote immediately to `voice_queue` so it preempts 45K/128K cold prefills cleanly!
        if req.images.is_empty() {
            let matched = eng.radix_prefix_match_len(&req.prompt_tokens, req.bank_id);
            let uncached = req.prompt_tokens.len().saturating_sub(matched);
            if uncached <= cfg.voice_token_threshold {
                vp.fetch_add(1, Ordering::Release);
                let mut vreq = req;
                vreq.priority = RequestPriority::Voice;
                vq.push_back(QueuedRequest { req: vreq, tx, permit });
                return;
            }
        }
        nq.push_back(QueuedRequest { req, tx, permit });
    };

    loop {
        if shutdown_flag.load(Ordering::Acquire) {
            break;
        }
        // 0. Non-blocking reap of any quarantined sequences whose GPU event has finished!
        drain_quarantine(engine, &mut quarantine, false);

        // 1. Drain pending commands (bounded per tick so sustained arrivals never starve GPU work!)
        let is_idle = voice_queue.is_empty()
            && normal_queue.is_empty()
            && voice_prefill.is_none()
            && active_prefill.is_none()
            && active_decodes.is_empty()
            && paused_normal_decodes.is_empty();
        if is_idle {
            // Reap any remaining quarantined slots before sleeping so health & Radix cache stay exact
            drain_quarantine(engine, &mut quarantine, true);
            match cmd_rx.blocking_recv() {
                Some(SchedulerCommand::Shutdown) | None => break,
                Some(SchedulerCommand::Health { reply }) => {
                    let _ = reply.send(build_health(engine, 0));
                    continue;
                }
                Some(SchedulerCommand::Generate { req, tx, permit }) => {
                    classify_and_enqueue(
                        engine,
                        req,
                        tx,
                        permit,
                        &mut voice_queue,
                        &mut normal_queue,
                        &voice_pending,
                    );
                }
            }
        }

        let mut should_exit = shutdown_flag.load(Ordering::Acquire);
        let mut drained = 0usize;
        while drained < 64 {
            let Ok(cmd) = cmd_rx.try_recv() else {
                break;
            };
            drained += 1;
            match cmd {
                SchedulerCommand::Shutdown => {
                    should_exit = true;
                    break;
                }
                SchedulerCommand::Health { reply } => {
                    let cnt = active_decodes.len()
                        + paused_normal_decodes.len()
                        + usize::from(active_prefill.is_some())
                        + usize::from(voice_prefill.is_some());
                    let _ = reply.send(build_health(engine, cnt));
                }
                SchedulerCommand::Generate { req, tx, permit } => {
                    classify_and_enqueue(
                        engine,
                        req,
                        tx,
                        permit,
                        &mut voice_queue,
                        &mut normal_queue,
                        &voice_pending,
                    );
                }
            }
        }
        if should_exit {
            break;
        }

        // Quarantine disconnected or stalled slow-reader streams behind a GPU step-done event!
        let mut i = 0;
        while i < active_decodes.len() {
            if active_decodes[i].dropped || active_decodes[i].tx.is_closed() {
                let removed = active_decodes.swap_remove(i);
                quarantine_close(engine, &mut quarantine, removed.seq_id);
            } else {
                i += 1;
            }
        }
        let mut pi = 0;
        while pi < paused_normal_decodes.len() {
            if paused_normal_decodes[pi].dropped || paused_normal_decodes[pi].tx.is_closed() {
                let removed = paused_normal_decodes.remove(pi).unwrap();
                quarantine_close(engine, &mut quarantine, removed.seq_id);
            } else {
                pi += 1;
            }
        }
        if let Some(ref vp) = voice_prefill {
            if vp.tx.is_closed() {
                let vp = voice_prefill.take().unwrap();
                quarantine_close(engine, &mut quarantine, vp.job.seq_id);
            }
        }
        if let Some(ref ap) = active_prefill {
            if ap.tx.is_closed() {
                let ap = active_prefill.take().unwrap();
                quarantine_close(engine, &mut quarantine, ap.job.seq_id);
            }
        }
        drain_quarantine(engine, &mut quarantine, false);

        // Resume any paused normal decodes once no voice work is active/queued and slot headroom exists!
        while voice_queue.is_empty()
            && voice_prefill.is_none()
            && !active_decodes.iter().any(|d| d.is_voice)
            && active_decodes.len() < cfg.max_concurrent_streams
        {
            if let Some(resumed) = paused_normal_decodes.pop_front() {
                active_decodes.push(resumed);
            } else {
                break;
            }
        }

        // 2. PRIORITY 1 — VOICE-FIRST PREEMPTION ADMISSION!
        // Immediately admit short/voice requests EVEN IF `active_prefill` is mid-flight OR
        // `active_decodes` is at full occupancy (by parking 1 normal decode into `paused_normal_decodes`!).
        if !voice_queue.is_empty() && voice_prefill.is_none() {
            let mut can_admit_voice = active_decodes.len() < cfg.max_concurrent_streams;
            if !can_admit_voice && paused_normal_decodes.is_empty() {
                if let Some(pos) = active_decodes.iter().rposition(|d| !d.is_voice) {
                    let paused = active_decodes.remove(pos);
                    paused_normal_decodes.push_back(paused);
                    can_admit_voice = true;
                }
            }
            if can_admit_voice {
                if !quarantine.is_empty() {
                    drain_quarantine(engine, &mut quarantine, true);
                }
                // Phase 7B-2C: Batched Multi-Stream Short Cold Prefill!
                // When >= 5 cold short prompts (<= 128 tok, same bank, no images, 0 Radix prefix hit)
                // are queued simultaneously (e.g. C=8..32 bursts), prefill them in lockstep batches
                // via `verify_multi_stream_tma` + `commit_multi_stream_batch` (5x faster burst TTFT,
                // while C=1..4 stays on single-stream `forward_chunk` for bit-exact C=1 parity!).
                let avail_slots = cfg
                    .max_concurrent_streams
                    .saturating_sub(active_decodes.len())
                    .min(32);
                let can_batch_front = avail_slots >= 5
                    && voice_queue.len() >= 5
                    && voice_queue.front().is_some_and(|it| {
                        !it.tx.is_closed()
                            && it.req.images.is_empty()
                            && (1..=128).contains(&it.req.prompt_tokens.len())
                            && engine.radix_prefix_match_len(&it.req.prompt_tokens, it.req.bank_id)
                                == 0
                    });
                if can_batch_front {
                    let bank0 = voice_queue.front().unwrap().req.bank_id;
                    let mut batch_items: Vec<QueuedRequest> = Vec::with_capacity(avail_slots);
                    while batch_items.len() < avail_slots {
                        let matches = voice_queue.front().is_some_and(|it| {
                            !it.tx.is_closed()
                                && it.req.images.is_empty()
                                && it.req.bank_id == bank0
                                && (1..=128).contains(&it.req.prompt_tokens.len())
                                && engine.radix_prefix_match_len(&it.req.prompt_tokens, bank0) == 0
                        });
                        if !matches {
                            break;
                        }
                        batch_items.push(voice_queue.pop_front().unwrap());
                        voice_pending.fetch_sub(1, Ordering::AcqRel);
                    }
                    if batch_items.len() >= 2 {
                        if let Err(e) = admit_and_prefill_batch_short(
                            engine,
                            batch_items,
                            true,
                            &mut active_decodes,
                            &mut quarantine,
                        ) {
                            tracing::error!(error = %e, "batched short prefill failed");
                        }
                        continue;
                    } else {
                        while batch_items.len() > 1 {
                            if let Some(it) = batch_items.pop() {
                                voice_queue.push_front(it);
                                voice_pending.fetch_add(1, Ordering::AcqRel);
                            }
                        }
                        if let Some(single) = batch_items.pop() {
                            if let Err(e) = admit_and_prefill_immediate(
                                engine,
                                single,
                                true,
                                &mut active_decodes,
                                &mut quarantine,
                            ) {
                                tracing::error!(error = %e, "voice request prefill failed");
                            }
                            continue;
                        }
                    }
                }

                let item = voice_queue.pop_front().unwrap();
                voice_pending.fetch_sub(1, Ordering::AcqRel);
                if item.tx.is_closed() {
                    continue;
                }
                let uncached = if item.req.images.is_empty() {
                    let matched =
                        engine.radix_prefix_match_len(&item.req.prompt_tokens, item.req.bank_id);
                    item.req.prompt_tokens.len().saturating_sub(matched)
                } else {
                    0
                };
                if item.req.images.is_empty() && uncached > cfg.prefill_micro_chunk {
                    // Long explicit-voice prompt (> 8192 uncached): run via preemptible micro-chunks
                    // so `tx.is_closed()`, `/health`, and short interactive turns stay responsive!
                    match begin_preemptible_prefill(engine, item) {
                        Ok(vp) => voice_prefill = Some(vp),
                        Err(e) => tracing::error!(error = %e, "voice radix_prefill_begin failed"),
                    }
                } else if let Err(e) = admit_and_prefill_immediate(
                    engine,
                    item,
                    true,
                    &mut active_decodes,
                    &mut quarantine,
                ) {
                    tracing::error!(error = %e, "voice request prefill failed");
                }
                continue;
            }
        }

        // 2b. PRIORITY 1b — STEP LONG PREEMPTIBLE VOICE PREFILL (1 micro-chunk per tick!)
        if let Some(mut vp) = voice_prefill.take() {
            let scfg = vp.req.sample_cfg;
            match engine.radix_prefill_step_fast_token(&mut vp.job, cfg.prefill_micro_chunk, scfg) {
                Ok(None) => {
                    voice_prefill = Some(vp);
                }
                Ok(Some(first_tok)) => {
                    let plen = vp.req.prompt_tokens.len();
                    if let Err(e) = promote_prefill_token_to_decode(
                        engine,
                        vp.req,
                        vp.tx,
                        vp.permit,
                        vp.job.seq_id,
                        vp.job.bank_id,
                        plen,
                        vp.job.matched_tokens,
                        first_tok,
                        true,
                        &mut active_decodes,
                        &mut quarantine,
                    ) {
                        tracing::error!(error = %e, "voice promote_prefill_token_to_decode failed");
                    }
                }
                Err(e) => {
                    let _ = try_emit_event(&vp.tx, StreamEvent::Error(format!("prefill error: {e}")));
                    quarantine_close(engine, &mut quarantine, vp.job.seq_id);
                }
            }
            continue;
        }

        // 3. PRIORITY 2 — VOICE ACTIVE DECODE (low-latency voice streaming takes priority over background 32K prefill!)
        let has_voice_decode = active_decodes.iter().any(|d| d.is_voice);
        if has_voice_decode {
            run_decode_batch_step(engine, &mut active_decodes, &mut quarantine);
            continue;
        }

        // 4. PRIORITY 3 — ADMIT NORMAL REQUEST INTO PREEMPTIBLE PREFILL!
        let normal_in_flight =
            active_decodes.len() + paused_normal_decodes.len() + usize::from(active_prefill.is_some());
        if active_prefill.is_none()
            && !normal_queue.is_empty()
            && normal_in_flight < cfg.max_concurrent_streams
        {
            let item = normal_queue.pop_front().unwrap();
            if item.tx.is_closed() {
                continue;
            }
            if !quarantine.is_empty() {
                drain_quarantine(engine, &mut quarantine, true);
            }
            if !item.req.images.is_empty() || item.req.prompt_tokens.len() <= cfg.prefill_micro_chunk {
                if let Err(e) = admit_and_prefill_immediate(
                    engine,
                    item,
                    false,
                    &mut active_decodes,
                    &mut quarantine,
                ) {
                    tracing::error!(error = %e, "short/multimodal request prefill failed");
                }
            } else {
                match begin_preemptible_prefill(engine, item) {
                    Ok(ap) => active_prefill = Some(ap),
                    Err(e) => tracing::error!(error = %e, "radix_prefill_begin failed"),
                }
            }
            continue;
        }

        // 5. PRIORITY 4/5 — INTERLEAVE PREEMPTIBLE PREFILL MICRO-CHUNK & MULTI-STREAM DECODE!
        // If both an active background prefill AND active normal decodes exist, alternate cleanly
        // (1 prefill micro-chunk -> 2 decode steps) so neither starves, while STILL yielding to voice
        // at EVERY single micro-chunk boundary (~18-25 ms)!
        let do_prefill_step = active_prefill.is_some()
            && (active_decodes.is_empty() || prefill_decode_turn % 3 == 0);
        prefill_decode_turn = prefill_decode_turn.wrapping_add(1);

        if do_prefill_step {
            let mut ap = active_prefill.take().unwrap();
            let scfg = ap.req.sample_cfg;
            match engine.radix_prefill_step_fast_token(&mut ap.job, cfg.prefill_micro_chunk, scfg) {
                Ok(None) => {
                    // Micro-chunk done; park back and return to top of loop so voice can preempt!
                    active_prefill = Some(ap);
                }
                Ok(Some(first_tok)) => {
                    let plen = ap.req.prompt_tokens.len();
                    if let Err(e) = promote_prefill_token_to_decode(
                        engine,
                        ap.req,
                        ap.tx,
                        ap.permit,
                        ap.job.seq_id,
                        ap.job.bank_id,
                        plen,
                        ap.job.matched_tokens,
                        first_tok,
                        false,
                        &mut active_decodes,
                        &mut quarantine,
                    ) {
                        tracing::error!(error = %e, "promote_prefill_token_to_decode failed");
                    }
                }
                Err(e) => {
                    let _ = try_emit_event(&ap.tx, StreamEvent::Error(format!("prefill error: {e}")));
                    quarantine_close(engine, &mut quarantine, ap.job.seq_id);
                }
            }
        } else if !active_decodes.is_empty() {
            run_decode_batch_step(engine, &mut active_decodes, &mut quarantine);
        }
    }

    // Clean shutdown: synchronize and release all active & quarantined Radix slots
    if let Some(vp) = voice_prefill.take() {
        quarantine_close(engine, &mut quarantine, vp.job.seq_id);
    }
    if let Some(ap) = active_prefill.take() {
        quarantine_close(engine, &mut quarantine, ap.job.seq_id);
    }
    for d in paused_normal_decodes.drain(..) {
        quarantine_close(engine, &mut quarantine, d.seq_id);
    }
    for d in active_decodes.drain(..) {
        quarantine_close(engine, &mut quarantine, d.seq_id);
    }
    drain_quarantine(engine, &mut quarantine, true);
}

fn begin_preemptible_prefill(
    engine: &mut Inkling2Engine,
    item: QueuedRequest,
) -> Result<ActivePrefill> {
    if let Err(e) = engine.park_resident_sequence() {
        let _ = try_emit_event(&item.tx, StreamEvent::Error(format!("park resident error: {e}")));
        return Err(e);
    }
    if let Err(e) = engine.set_active_adapter_bank(item.req.bank_id) {
        let _ = try_emit_event(&item.tx, StreamEvent::Error(format!("adapter bank error: {e}")));
        return Err(e);
    }
    match engine.radix_prefill_begin(&item.req.prompt_tokens) {
        Ok(job) => Ok(ActivePrefill {
            req: item.req,
            tx: item.tx,
            permit: item.permit,
            job,
        }),
        Err(e) => {
            let _ = try_emit_event(
                &item.tx,
                StreamEvent::Error(format!("radix_prefill_begin error: {e}")),
            );
            Err(e)
        }
    }
}

fn admit_and_prefill_immediate(
    engine: &mut Inkling2Engine,
    mut item: QueuedRequest,
    is_voice: bool,
    active_decodes: &mut Vec<ActiveDecode>,
    quarantine: &mut Vec<(SeqId, CudaEvent)>,
) -> Result<()> {
    let bank_id = item.req.bank_id;
    if let Err(e) = engine.park_resident_sequence() {
        let _ = try_emit_event(&item.tx, StreamEvent::Error(format!("park resident error: {e}")));
        return Err(e);
    }
    if let Err(e) = engine.set_active_adapter_bank(bank_id) {
        let _ = try_emit_event(&item.tx, StreamEvent::Error(format!("adapter bank error: {e}")));
        return Err(e);
    }
    if !item.req.images.is_empty() {
        let (seq_id, logits, prompt_len_eff, cached_tokens) = match engine
            .radix_open_sequence_multimodal(&item.req.prompt_tokens, &item.req.images, true)
        {
            Ok((sid, l, exp_len, stats)) => (sid, l, exp_len, stats.prefix_hit_tokens),
            Err(e) => {
                let _ = try_emit_event(
                    &item.tx,
                    StreamEvent::Error(format!("multimodal prefill error: {e}")),
                );
                return Err(e);
            }
        };
        item.req.images.clear();
        return promote_prefill_to_decode(
            engine,
            item.req,
            item.tx,
            item.permit,
            seq_id,
            bank_id,
            prompt_len_eff,
            cached_tokens,
            &logits,
            is_voice,
            active_decodes,
            quarantine,
        );
    }

    // Fast single-pass text prefill + GPU first-token sample + deferred post-TTFT checkpointing!
    let mut job = match engine.radix_prefill_begin(&item.req.prompt_tokens) {
        Ok(j) => j,
        Err(e) => {
            let _ = try_emit_event(&item.tx, StreamEvent::Error(format!("prefill error: {e}")));
            return Err(e);
        }
    };
    let scfg = item.req.sample_cfg;
    let first_tok = loop {
        match engine.radix_prefill_step_fast_token(&mut job, 8192, scfg) {
            Ok(Some(tok)) => break tok,
            Ok(None) => continue,
            Err(e) => {
                let _ = try_emit_event(&item.tx, StreamEvent::Error(format!("prefill error: {e}")));
                quarantine_close(engine, quarantine, job.seq_id);
                return Err(e);
            }
        }
    };
    let plen = item.req.prompt_tokens.len();
    promote_prefill_token_to_decode(
        engine,
        item.req,
        item.tx,
        item.permit,
        job.seq_id,
        bank_id,
        plen,
        job.matched_tokens,
        first_tok,
        is_voice,
        active_decodes,
        quarantine,
    )
}

/// Phase 7B-2C: Lockstep Multi-Stream Batched Short Cold Prefill (`2 <= K <= 32`, `plen <= 128`).
/// Reuses `verify_multi_stream_tma(_sampled)` + `commit_multi_stream_batch` to prefill up to 32
/// simultaneous short prompts in ~3–6 batched GPU steps (~80–150 ms total instead of 855 ms!).
fn admit_and_prefill_batch_short(
    engine: &mut Inkling2Engine,
    items: Vec<QueuedRequest>,
    is_voice: bool,
    active_decodes: &mut Vec<ActiveDecode>,
    quarantine: &mut Vec<(SeqId, CudaEvent)>,
) -> Result<()> {
    struct BatchEntry {
        item: Option<QueuedRequest>,
        seq_id: SeqId,
        bank_id: usize,
        pos: usize,
    }
    let has_dflash = engine.has_dflash2();
    let mut entries: Vec<BatchEntry> = Vec::with_capacity(items.len());
    for it in items {
        let bank_id = it.req.bank_id;
        let plen = it.req.prompt_tokens.len();
        match engine.radix_open_empty_slot(bank_id, plen + 1) {
            Ok(seq_id) => entries.push(BatchEntry {
                item: Some(it),
                seq_id,
                bank_id,
                pos: 0,
            }),
            Err(e) => {
                let _ = try_emit_event(&it.tx, StreamEvent::Error(format!("prefill error: {e}")));
            }
        }
    }
    if entries.is_empty() {
        return Ok(());
    }

    loop {
        // Reclaim disconnected clients between batched prefill steps so canceled bursts
        // release Radix slots immediately instead of wasting verifier compute.
        for ent in &mut entries {
            if ent.item.as_ref().is_some_and(|it| it.tx.is_closed()) {
                ent.item.take();
                quarantine_close(engine, quarantine, ent.seq_id);
            }
        }
        let live_idxs: Vec<usize> = entries
            .iter()
            .enumerate()
            .filter_map(|(i, e)| e.item.as_ref().map(|_| i))
            .collect();
        if live_idxs.is_empty() {
            break;
        }
        let step_b = (512 / live_idxs.len()).clamp(1, 16);
        let mut any_finished = false;
        let mut need_sampled = false;
        let mut ranges: Vec<(usize, usize, usize)> = Vec::with_capacity(live_idxs.len());
        for &idx in &live_idxs {
            let e = &entries[idx];
            let req = &e.item.as_ref().unwrap().req;
            let end = (e.pos + step_b).min(req.prompt_tokens.len());
            if end == req.prompt_tokens.len() {
                any_finished = true;
                if req.sample_cfg.temperature > 1e-6 {
                    need_sampled = true;
                }
            }
            ranges.push((idx, e.pos, end));
        }

        let ms_res: Result<Vec<Vec<u32>>> = {
            let ms_items: Vec<(SeqId, &[u32])> = ranges
                .iter()
                .map(|&(idx, s, e)| {
                    (
                        entries[idx].seq_id,
                        &entries[idx].item.as_ref().unwrap().req.prompt_tokens[s..e],
                    )
                })
                .collect();
            let outs = if !any_finished {
                engine
                    .verify_multi_stream_tma_prefill_only(&ms_items)
                    .map(|()| Vec::new())
            } else if need_sampled {
                let scfgs: Vec<SampleConfig> = ranges
                    .iter()
                    .map(|&(idx, _, _)| entries[idx].item.as_ref().unwrap().req.sample_cfg)
                    .collect();
                engine.verify_multi_stream_tma(&ms_items, Some(&scfgs))
            } else {
                engine.verify_multi_stream_tma(&ms_items, None)
            };
            match outs {
                Ok(v) => engine
                    .commit_multi_stream_batch(&ms_items, has_dflash)
                    .map(|()| v),
                Err(e) => Err(e),
            }
        };

        let outs = match ms_res {
            Ok(v) => v,
            Err(e) => {
                for ent in &mut entries {
                    if let Some(it) = ent.item.take() {
                        let _ = try_emit_event(
                            &it.tx,
                            StreamEvent::Error(format!("batched prefill error: {e}")),
                        );
                        quarantine_close(engine, quarantine, ent.seq_id);
                    }
                }
                return Err(e);
            }
        };

        for (k, &(idx, _, end)) in ranges.iter().enumerate() {
            entries[idx].pos = end;
            let done = end == entries[idx].item.as_ref().unwrap().req.prompt_tokens.len();
            if done {
                let it = entries[idx].item.take().unwrap();
                let plen = it.req.prompt_tokens.len();
                let first_tok = *outs[k].last().unwrap();
                let seq_id = entries[idx].seq_id;
                let bank_id = entries[idx].bank_id;
                if let Err(e) = promote_prefill_token_to_decode(
                    engine,
                    it.req,
                    it.tx,
                    it.permit,
                    seq_id,
                    bank_id,
                    plen,
                    0,
                    first_tok,
                    is_voice,
                    active_decodes,
                    quarantine,
                ) {
                    tracing::error!(seq_id, error = %e, "batched prefill promote failed");
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn promote_prefill_to_decode(
    engine: &mut Inkling2Engine,
    req: GenerateRequest,
    tx: mpsc::Sender<StreamEvent>,
    permit: tokio::sync::OwnedSemaphorePermit,
    seq_id: SeqId,
    bank_id: usize,
    prompt_len: usize,
    cached_tokens: usize,
    logits: &[f32],
    is_voice: bool,
    active_decodes: &mut Vec<ActiveDecode>,
    quarantine: &mut Vec<(SeqId, CudaEvent)>,
) -> Result<()> {
    if req.max_tokens == 0 {
        let _ = try_emit_event(
            &tx,
            StreamEvent::PrefillDone {
                prompt_tokens: prompt_len,
                cached_tokens,
            },
        );
        let _ = try_emit_event(
            &tx,
            StreamEvent::Done {
                finish_reason: "length".to_string(),
                prompt_tokens: prompt_len,
                cached_tokens,
                completion_tokens: 0,
            },
        );
        quarantine_close(engine, quarantine, seq_id);
        return Ok(());
    }
    let first_tok = match sample_first_token(engine, logits, prompt_len, req.sample_cfg) {
        Ok(tok) => tok,
        Err(e) => {
            let _ = try_emit_event(&tx, StreamEvent::Error(format!("first-token sampling error: {e}")));
            quarantine_close(engine, quarantine, seq_id);
            return Err(e);
        }
    };
    promote_prefill_token_to_decode(
        engine,
        req,
        tx,
        permit,
        seq_id,
        bank_id,
        prompt_len,
        cached_tokens,
        first_tok,
        is_voice,
        active_decodes,
        quarantine,
    )
}

#[allow(clippy::too_many_arguments)]
fn promote_prefill_token_to_decode(
    engine: &mut Inkling2Engine,
    req: GenerateRequest,
    tx: mpsc::Sender<StreamEvent>,
    permit: tokio::sync::OwnedSemaphorePermit,
    seq_id: SeqId,
    bank_id: usize,
    prompt_len: usize,
    cached_tokens: usize,
    first_tok: u32,
    is_voice: bool,
    active_decodes: &mut Vec<ActiveDecode>,
    quarantine: &mut Vec<(SeqId, CudaEvent)>,
) -> Result<()> {
    let _ = try_emit_event(
        &tx,
        StreamEvent::PrefillDone {
            prompt_tokens: prompt_len,
            cached_tokens,
        },
    );
    if req.max_tokens == 0 {
        let _ = try_emit_event(
            &tx,
            StreamEvent::Done {
                finish_reason: "length".to_string(),
                prompt_tokens: prompt_len,
                cached_tokens,
                completion_tokens: 0,
            },
        );
        if let Err(e) = engine.finalize_pending_prefill_checkpoints() {
            tracing::warn!(seq_id, error = %e, "deferred prefill checkpoint finalization failed (max_tokens=0)");
        }
        quarantine_close(engine, quarantine, seq_id);
        return Ok(());
    }

    if is_eos_token(first_tok) {
        let _ = try_emit_event(
            &tx,
            StreamEvent::Done {
                finish_reason: "stop".to_string(),
                prompt_tokens: prompt_len,
                cached_tokens,
                completion_tokens: 0,
            },
        );
        if let Err(e) = engine.finalize_pending_prefill_checkpoints() {
            tracing::warn!(seq_id, error = %e, "deferred prefill checkpoint finalization failed (eos)");
        }
        quarantine_close(engine, quarantine, seq_id);
        return Ok(());
    }

    // Stream token 0 IMMEDIATELY before flushing deferred DFlash taps & Frontier/Leaf-Tail checkpoints!
    let dropped = !try_emit_event(&tx, StreamEvent::Token(first_tok));
    if let Err(e) = engine.finalize_pending_prefill_checkpoints() {
        tracing::warn!(seq_id, error = %e, "deferred prefill checkpoint finalization failed");
    }
    if req.max_tokens <= 1 || dropped {
        if !dropped {
            let _ = try_emit_event(
                &tx,
                StreamEvent::Done {
                    finish_reason: "length".to_string(),
                    prompt_tokens: prompt_len,
                    cached_tokens,
                    completion_tokens: 1,
                },
            );
        }
        quarantine_close(engine, quarantine, seq_id);
        return Ok(());
    }

    // Arm Ultra-Wide Copy-Spec (W=64..2048 + CET) on greedy AND exact point-mass Leviathan sampled
    // requests with non-trivial source prompt (provably 0.0000 TVD at all temperatures!).
    let disable_copyspec = runtime_tuning().disable_copyspec;
    let is_greedy_req = !req.sample_cfg.temperature.is_finite() || req.sample_cfg.temperature <= 1e-6;
    let copy_spec = if !disable_copyspec
        && (is_greedy_req || use_leviathan_sampling())
        && req.prompt_tokens.len() >= 128
        && req.max_tokens >= 64
    {
        let mut cs_cfg = CopySpecConfig::default();
        if !is_greedy_req {
            // At T > 0, start at W=256 and cap at W=1024 so random coin rejection never wastes 2048-tok sweeps.
            cs_cfg.initial_width = 256;
            cs_cfg.max_width = 1024;
        }
        let mut pred = CopySpecPredictor::new(&req.prompt_tokens, cs_cfg, None);
        pred.observe_committed_tokens(&[first_tok]);
        Some(pred)
    } else {
        None
    };

    let pld = OnlineNgramLookup::new(&req.prompt_tokens);
    let sam = if runtime_tuning().online_sam {
        Some(OnlineSam::new(&req.prompt_tokens))
    } else {
        None
    };
    let shortlist_ok = engine.dflash2_tokens_in_shortlist(&req.prompt_tokens)
        && engine.dflash2_tokens_in_shortlist(&[first_tok]);

    active_decodes.push(ActiveDecode {
        req,
        tx,
        _permit: permit,
        seq_id,
        bank_id,
        seq_len: prompt_len,
        prompt_tokens: prompt_len,
        cached_tokens,
        pending_token: first_tok,
        emitted: 1,
        is_voice,
        dropped: false,
        copy_spec,
        pld,
        sam,
        pld_streak: 0,
        shortlist_ok,
        steps: 0,
        draft_ms: 0.0,
        verify_ms: 0.0,
        commit_ms: 0.0,
        sum_w: 0,
        tree_steps: 0,
        alt_wins: 0,
        ema_lambda_tok_per_us: 0.00043,
    });
    Ok(())
}

/// Run ONE decode step across ALL active decode streams (`C = 1..max_concurrent`)!
fn run_decode_batch_step(
    engine: &mut Inkling2Engine,
    active: &mut Vec<ActiveDecode>,
    quarantine: &mut Vec<(SeqId, CudaEvent)>,
) {
    if active.is_empty() {
        return;
    }

    // Group active stream indices by adapter `bank_id` (Bank 0 vs Bank 1)
    let mut bank_groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (idx, st) in active.iter().enumerate() {
        bank_groups.entry(st.bank_id).or_default().push(idx);
    }

    let mut finished_indices: Vec<(usize, &'static str)> = Vec::new();
    let has_dflash = engine.has_dflash2();

    for (bank_id, indices) in bank_groups {
        // Park any currently resident sequence FIRST using its own immutable bank_id ONLY when switching banks!
        // (Same-bank single-stream steps stay resident in slot 0 with zero park/restore overhead!)
        if engine.active_adapter_bank() != bank_id {
            if let Err(e) = engine.park_resident_sequence() {
                for idx in indices {
                    let _ = try_emit_event(
                        &active[idx].tx,
                        StreamEvent::Error(format!("park resident error: {e}")),
                    );
                    finished_indices.push((idx, "error"));
                }
                continue;
            }
            if let Err(e) = engine.set_active_adapter_bank(bank_id) {
                for idx in indices {
                    let _ = try_emit_event(
                        &active[idx].tx,
                        StreamEvent::Error(format!("bank switch error: {e}")),
                    );
                    finished_indices.push((idx, "error"));
                }
                continue;
            }
        }

        if indices.len() == 1 {
            // Fast single-stream CUDA-graphed `W = 8` DFlash 2 path!
            let idx = indices[0];
            match step_single_stream(engine, &mut active[idx], has_dflash) {
                Ok(Some(reason)) => finished_indices.push((idx, reason)),
                Ok(None) => {}
                Err(e) => {
                    let _ = try_emit_event(
                        &active[idx].tx,
                        StreamEvent::Error(format!("decode error: {e}")),
                    );
                    finished_indices.push((idx, "error"));
                }
            }
        } else {
            // Multi-stream `C = 2..32` CUDA-Graphed Batched Speculative Verification (`T <= 256`):
            // - `C = 2..4` (`B = 8`, `T <= 32`): 1,508 GB/s BF16-act Union MoE + Fused Dense CUDA Graph
            // - `C = 5..32` (`B = 8`, `T <= 256`): 967 TFLOP/s TMA Dense + 1,934 TFLOP/s TMA Grouped MoE CUDA Graph
            //   (saturates 128 experts at ~16 tok/expert with ZERO extra BM=128 MoE tiles vs T=128!)
            let max_streams_per_call = 64usize;
            let max_ctx = engine.max_seq_len();
            let tuning = runtime_tuning();
            let max_t_budget = tuning.ms_max_t;
            let b_cap = tuning.ms_draft_b;
            for chunk in indices.chunks(max_streams_per_call) {
                let mut live_chunk: Vec<usize> = Vec::with_capacity(chunk.len());
                let mut max_avail = 0usize;
                for &idx in chunk {
                    let rem = active[idx].req.max_tokens.saturating_sub(active[idx].emitted);
                    let ctx_left = max_ctx.saturating_sub(active[idx].seq_len);
                    if rem == 0 || ctx_left == 0 {
                        finished_indices.push((idx, "length"));
                        continue;
                    }
                    max_avail = max_avail.max(rem.min(ctx_left));
                    live_chunk.push(idx);
                }
                if live_chunk.is_empty() {
                    continue;
                }
                // Adaptive multi-stream draft width with ragged per-stream D-Cut:
                // a near-finished stream (`rem=1`) NEVER throttles co-batched peers down to `B=1`!
                // With Wave 8B BM=16/32 Grouped TMA MoE + Multi-Stream Q-Pack Attention + W64 DFlash 2,
                // full `B=8` wins across ALL concurrency levels `C=2..32` (both greedy and sampled!).
                let snap_c_cap = |c: usize| -> usize {
                    if c <= 2 { 2 } else if c <= 4 { 4 } else if c <= 8 { 8 } else if c <= 12 { 12 }
                    else if c <= 16 { 16 } else if c <= 24 { 24 } else if c <= 32 { 32 } else if c <= 48 { 48 } else { 64 }
                };
                let pick_b = |c_live: usize| -> usize {
                    if !has_dflash {
                        return 1;
                    }
                    let c_cap = snap_c_cap(c_live);
                    (max_t_budget / c_cap).clamp(1, b_cap).min(max_avail).max(1)
                };
                let b_size = pick_b(live_chunk.len());
                // Per-stream KV capacity reservation BEFORE multi-stream execution so a single
                // stream OOM/limit error NEVER kills healthy co-batched streams!
                let mut ready_chunk: Vec<usize> = Vec::with_capacity(live_chunk.len());
                for idx in live_chunk {
                    let rem_i = active[idx].req.max_tokens.saturating_sub(active[idx].emitted);
                    let ctx_i = max_ctx.saturating_sub(active[idx].seq_len);
                    let b_i = b_size.min(rem_i).min(ctx_i).max(1);
                    match engine.radix_ensure_decode_capacity(active[idx].seq_id, b_i) {
                        Ok(()) => ready_chunk.push(idx),
                        Err(e) => {
                            let _ = try_emit_event(
                                &active[idx].tx,
                                StreamEvent::Error(format!("kv capacity error: {e}")),
                            );
                            finished_indices.push((idx, "error"));
                        }
                    }
                }
                if ready_chunk.is_empty() {
                    continue;
                }
                if ready_chunk.len() == 1 {
                    let idx = ready_chunk[0];
                    match step_single_stream(engine, &mut active[idx], has_dflash) {
                        Ok(Some(reason)) => finished_indices.push((idx, reason)),
                        Ok(None) => {}
                        Err(e) => {
                            let _ = try_emit_event(
                                &active[idx].tx,
                                StreamEvent::Error(format!("decode error: {e}")),
                            );
                            finished_indices.push((idx, "error"));
                        }
                    }
                    continue;
                }
                let b_eff = pick_b(ready_chunk.len());
                let per_stream_b: Vec<usize> = ready_chunk
                    .iter()
                    .map(|&idx| {
                        let rem_i = active[idx].req.max_tokens.saturating_sub(active[idx].emitted);
                        let ctx_i = max_ctx.saturating_sub(active[idx].seq_len);
                        b_eff.min(rem_i).min(ctx_i).max(1)
                    })
                    .collect();
                match step_multi_stream_tma(engine, active, &ready_chunk, b_eff, &per_stream_b) {
                    Ok(done_list) => finished_indices.extend(done_list),
                    Err(e) => {
                        tracing::error!(c = ready_chunk.len(), b_eff, error = %e, "batched decode error");
                        for &idx in &ready_chunk {
                            let _ = try_emit_event(
                                &active[idx].tx,
                                StreamEvent::Error(format!("batched decode error: {e}")),
                            );
                            finished_indices.push((idx, "error"));
                        }
                    }
                }
            }
        }
    }

    // Remove finished streams in descending index order so indices stay valid!
    finished_indices.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    finished_indices.dedup_by_key(|x| x.0);
    for (idx, reason) in finished_indices {
        let st = active.remove(idx);
        if reason != "error" {
            finish_and_close(engine, quarantine, &st, reason);
        } else {
            quarantine_close(engine, quarantine, st.seq_id);
        }
    }
}

/// Apply exact speculative acceptance for a single stream given `draft[0..B]` and `preds[0..B]`.
/// Returns `(accepted_len, finish_reason_opt, next_pending_token)`.
fn apply_spec_acceptance(
    st: &mut ActiveDecode,
    draft: &[u32],
    preds: &[u32],
) -> (usize, Option<&'static str>, u32) {
    let b = draft.len();
    debug_assert_eq!(b, preds.len());
    let mut accepted_len = 1usize; // draft[0] == st.pending_token was already emitted on prior step!
    let mut bonus = preds[0];
    let mut all_matched = true;

    for i in 0..(b - 1) {
        if preds[i] == draft[i + 1] {
            let tok = draft[i + 1];
            if is_eos_token(tok) {
                // Target predicts EOS right after draft[0..=i]: commit draft[0..=i] and stop!
                return (accepted_len, Some("stop"), tok);
            }
            if !emit_decode_event(st, StreamEvent::Token(tok)) {
                return (accepted_len, Some("error"), tok);
            }
            st.emitted += 1;
            accepted_len += 1;
            if st.emitted >= st.req.max_tokens {
                return (accepted_len, Some("length"), tok);
            }
        } else {
            bonus = preds[i];
            all_matched = false;
            break;
        }
    }
    if all_matched {
        bonus = preds[b - 1];
    }

    if is_eos_token(bonus) {
        return (accepted_len, Some("stop"), bonus);
    }
    if !emit_decode_event(st, StreamEvent::Token(bonus)) {
        return (accepted_len, Some("error"), bonus);
    }
    st.emitted += 1;
    if st.emitted >= st.req.max_tokens {
        return (accepted_len, Some("length"), bonus);
    }
    (accepted_len, None, bonus)
}

fn apply_leviathan_linear_acceptance(
    st: &mut ActiveDecode,
    draft: &[u32],
    packed: &[u32],
) -> (usize, Option<&'static str>, u32) {
    let b = draft.len();
    debug_assert_eq!(b, packed.len());
    let mut accepted_len = 1usize;
    let mut bonus = packed[0] & 0x3FFF_FFFF;
    let mut all_matched = true;

    for i in 0..(b - 1) {
        if (packed[i] >> 30) == 1 {
            let tok = draft[i + 1];
            if is_eos_token(tok) {
                return (accepted_len, Some("stop"), tok);
            }
            if !emit_decode_event(st, StreamEvent::Token(tok)) {
                return (accepted_len, Some("error"), tok);
            }
            st.emitted += 1;
            accepted_len += 1;
            if st.emitted >= st.req.max_tokens {
                return (accepted_len, Some("length"), tok);
            }
        } else {
            bonus = packed[i] & 0x3FFF_FFFF;
            all_matched = false;
            break;
        }
    }
    if all_matched {
        bonus = packed[b - 1] & 0x3FFF_FFFF;
    }

    if is_eos_token(bonus) {
        return (accepted_len, Some("stop"), bonus);
    }
    if !emit_decode_event(st, StreamEvent::Token(bonus)) {
        return (accepted_len, Some("error"), bonus);
    }
    st.emitted += 1;
    if st.emitted >= st.req.max_tokens {
        return (accepted_len, Some("length"), bonus);
    }
    (accepted_len, None, bonus)
}

/// Phase 6A-3 empirically verified default: Optimal-Coupling Exact Leviathan (`+6.8%` code_sampled,
/// `+1.5%` prose_sampled, `+6.2%` tau, 100% distribution-exact). Set `GENESIS_SAMPLE_MODE=gumbel`
/// whenever 100% bit-exact `Spec-ON == Spec-OFF` deterministic replay is desired.
#[inline]
fn use_leviathan_sampling() -> bool {
    runtime_tuning().use_leviathan
}

/// Build `TokenSlotDesc` descriptors for a `<= 16`-node speculative tree plan.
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
                    *a = if hist_off <= base_pos {
                        -1 - (hist_off as i32)
                    } else {
                        -1
                    };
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

/// Sample a coupled Gumbel-Max CRN draft plan (linear or entropy-triggered 2-branch tree)
/// from DFlash 2's top-16 candidates using the EXACT same `(seed, pos)` as the target verifier!
fn build_coupled_gumbel_plan(
    engine: &mut Inkling2Engine,
    seq_id: SeqId,
    anchor: u32,
    base_pos: usize,
    b: usize,
    cfg: SampleConfig,
    tree_h_thresh: Option<f32>,
) -> Result<SpecTreePlan> {
    let draft_out = engine.draft_dflash2_slot_block(seq_id, anchor, b)?;
    let df = engine
        .dflash2()
        .ok_or_else(|| anyhow::anyhow!("DFlash 2 drafter not attached"))?;

    let mut primary = Vec::with_capacity(b);
    primary.push(anchor);
    let mut split_info: Option<(usize, u32)> = None;
    let mut prev_tok = anchor;
    let mut cum_p = 1.0f32;
    let tuning = runtime_tuning();
    let p_min_opt = tuning.p_min_opt;
    let p_branch_opt = tuning.p_branch_opt;
    let max_tree_w = tuning.max_tree_w;
    let draft_top_p = tuning.draft_top_p_override.unwrap_or(cfg.top_p.clamp(0.05, 1.0));
    let mut trunc_len = b;
    let mut split_p_parent = 1.0f32;
    let mut split_alt_p0 = 0.0f32;
    for i in 0..(b - 1) {
        let scores = df.score_candidates_given_prev(&draft_out, i, prev_tok);
        let q = NucleusDist::from_candidates(&draft_out.cand_ids[i], &scores, cfg.temperature, draft_top_p);
        let (top1, top2_opt) = q.sample_gumbel_top2(cfg.seed, base_pos + i);
        let p_parent = cum_p;
        let p_top1 = q.prob(top1);
        cum_p *= p_top1;
        if split_info.is_none() && i <= 1 {
            if let Some(alt) = top2_opt {
                if alt != top1 {
                    let alt_joint = p_parent * q.prob(alt);
                    let trigger = if let Some(pb) = p_branch_opt {
                        alt_joint >= pb && base_pos <= 1024
                    } else if let Some(ht) = tree_h_thresh {
                        q.raw_entropy > ht
                    } else {
                        false
                    };
                    if trigger {
                        split_info = Some((i, alt));
                        split_p_parent = p_parent;
                        split_alt_p0 = alt_joint;
                    }
                }
            }
        }
        primary.push(top1);
        prev_tok = top1;
        if let Some(pm) = p_min_opt {
            let exact_trunc = runtime_tuning().exact_trunc;
            if (exact_trunc || matches!(primary.len(), 2 | 3 | 4 | 6)) && cum_p < pm {
                trunc_len = primary.len();
                break;
            }
        }
    }
    primary.truncate(trunc_len);

    if let Some((sp, alt0)) = split_info {
        let max_alt = (max_tree_w.saturating_sub(primary.len())).min(b - 1 - sp);
        if max_alt >= 1 {
            let mut alt = Vec::with_capacity(max_alt);
            alt.push(alt0);
            let mut aprev = alt0;
            let mut alt_cum_p = split_alt_p0;
            let _ = split_p_parent;
            let pm = p_min_opt.unwrap_or(0.0);
            for j in 1..max_alt {
                let i = sp + j;
                let scores = df.score_candidates_given_prev(&draft_out, i, aprev);
                let q = NucleusDist::from_candidates(
                    &draft_out.cand_ids[i],
                    &scores,
                    cfg.temperature,
                    draft_top_p,
                );
                let tok = q.sample_gumbel_max(cfg.seed, base_pos + i);
                alt_cum_p *= q.prob(tok);
                if pm > 0.0 && alt_cum_p < pm {
                    break;
                }
                alt.push(tok);
                aprev = tok;
            }
            return Ok(SpecTreePlan::two_branch(&primary, sp, &alt));
        }
    }
    Ok(SpecTreePlan::linear(&primary))
}

/// Pure Optimal-Coupling Exact Leviathan tree packer (linear OR compact 2-branch SpecInfer tree).
/// Every split decision uses ONLY pre-draw quantities, every drawn continuation token is always
/// pushed before checking `alt_p_min` (never filtered post-draw), and CUDA-graph bucket snapping
/// pads UP with unreachable dummy leaf nodes attached to root (slot 0) so already-drawn nodes are
/// NEVER dropped. Therefore the verified target marginal distribution is 100% mathematically exact!
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn pack_leviathan_tree_from_fn<F>(
    anchor: u32,
    base_pos: usize,
    b: usize,
    cfg: SampleConfig,
    p_min_opt: Option<f32>,
    p_branch_opt: Option<f32>,
    tree_h_thresh: Option<f32>,
    alt_p_min: f32,
    multi_split: bool,
    max_tree_w: usize,
    rev_slack_ot: bool,
    rs_cont_cap: usize,
    mut dist_fn: F,
) -> (SpecTreePlan, Vec<LeviathanRowDesc>)
where
    F: FnMut(usize, u32) -> NucleusDist,
{
    pack_leviathan_tree_from_fn_ex(
        anchor,
        base_pos,
        b,
        cfg,
        p_min_opt,
        p_branch_opt,
        tree_h_thresh,
        alt_p_min,
        multi_split,
        max_tree_w,
        rev_slack_ot,
        rs_cont_cap,
        |i, prev| {
            let q = dist_fn(i, prev);
            (q, None)
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn pack_leviathan_tree_from_fn_ex<F>(
    anchor: u32,
    base_pos: usize,
    b: usize,
    cfg: SampleConfig,
    p_min_opt: Option<f32>,
    p_branch_opt: Option<f32>,
    tree_h_thresh: Option<f32>,
    alt_p_min: f32,
    multi_split: bool,
    max_tree_w: usize,
    rev_slack_ot: bool,
    rs_cont_cap: usize,
    mut dist_fn: F,
) -> (SpecTreePlan, Vec<LeviathanRowDesc>)
where
    F: FnMut(usize, u32) -> (NucleusDist, Option<NucleusDist>),
{
    let tree_w_cap = [16usize, 12, 8, 6, 4]
        .into_iter()
        .find(|&bk| bk <= max_tree_w.min(16))
        .unwrap_or(0);
    let _ = base_pos;
    let tree_enabled = p_branch_opt.is_some() || tree_h_thresh.is_some();

    // Wave 8D Moonshot #1: Pre-Draw Reverse-Slack Simplex Optimal-Transport 2-Branch Tree!
    // At every split-eligible spine node `sp`, child 0 (`d0 = q.argmax_tok`) is chosen STRICTLY
    // DETERMINISTICALLY before any draw, and explorer `r_sp` is drawn from `q \ {d0}` AFTER the
    // full spine is decided so NO sibling branch's random draw or continuation length can ever
    // condition the primary spine or another split's descriptor (100% joint unbiasedness!).
    if rev_slack_ot && tree_enabled && tree_w_cap >= 4 {
        let max_splits = if multi_split { 3usize } else { 1usize };
        let max_split_pos = if multi_split { 5usize } else { 2usize };
        let mut primary: Vec<u32> = Vec::with_capacity(b);
        let mut primary_qs: Vec<NucleusDist> = Vec::with_capacity(b - 1);
        let mut split_points: Vec<usize> = Vec::with_capacity(max_splits);
        primary.push(anchor);
        let mut prev_tok = anchor;
        let mut cum_p = 1.0f32;

        // Reserve room for `split_points.len()` explorer roots so spine + explorers <= tree_w_cap.
        for i in 0..(b - 1) {
            if primary.len() + split_points.len() >= tree_w_cap {
                break;
            }
            let (q, q_trunc_opt) = dist_fn(i, prev_tok);
            let d0 = q.argmax_tok;
            let p_d0 = q.prob(d0);
            let rem_joint = cum_p * (1.0 - p_d0).max(0.0);
            let trigger = i < max_split_pos
                && split_points.len() < max_splits
                && q.items.len() >= 2
                && (primary.len() + 1 + split_points.len() + 1 <= tree_w_cap)
                && if let Some(pb) = p_branch_opt {
                    rem_joint >= pb
                } else if let Some(ht) = tree_h_thresh {
                    q.raw_entropy > ht
                } else {
                    false
                };

            let next_tok = if trigger {
                split_points.push(i);
                d0
            } else {
                q.sample_categorical(uniform_open01(cfg.seed, i, LEV_SALT_DRAFT1))
            };
            let p_trunc = q_trunc_opt.as_ref().map_or_else(
                || q.prob(next_tok),
                |qt| {
                    let pt = qt.prob(next_tok);
                    if pt > 0.0 { pt } else if q.prob(next_tok) > 0.0 { 1e-6 } else { 0.0 }
                },
            );
            cum_p *= p_trunc;
            primary.push(next_tok);
            primary_qs.push(q);
            prev_tok = next_tok;

            if let Some(pm) = p_min_opt {
                let cur_w = primary.len() + split_points.len();
                if matches!(cur_w, 2 | 3 | 4 | 6) && cum_p < pm {
                    break;
                }
            }
        }

        if !split_points.is_empty() {
            let mut nodes_tok: Vec<u32> = primary.clone();
            let mut nodes_parent: Vec<i32> = (0..primary.len())
                .map(|i| if i == 0 { -1 } else { (i - 1) as i32 })
                .collect();
            let mut descs: Vec<LeviathanRowDesc> = vec![LeviathanRowDesc::leaf(); primary.len()];
            for s in 0..(primary.len() - 1) {
                // E2: deterministic split cores MUST default to `from_point_mass(d0)` so fallback is 100% unbiased!
                descs[s] = if split_points.contains(&s) {
                    LeviathanRowDesc::from_point_mass(primary[s + 1])
                } else {
                    LeviathanRowDesc::from_single_child(primary[s + 1], &primary_qs[s])
                };
            }

            // Fixed deterministic per-split budget so earlier explorer continuations NEVER affect
            // later splits' descriptors or capacity!
            let total_alt_room = tree_w_cap.saturating_sub(primary.len());
            let n_sp = split_points.len();
            for (k, &sp) in split_points.iter().enumerate() {
                let q_sp = &primary_qs[sp];
                let d0 = primary[sp + 1];
                let Some((r_tok, _)) = q_sp.sample_categorical_excluding(
                    d0,
                    uniform_open01(cfg.seed, sp, LEV_SALT_DRAFT2),
                ) else {
                    continue;
                };
                // Deterministic slot budget for split `k` (independent of any sibling's random draws)
                let base_share = total_alt_room / n_sp;
                let extra = usize::from(k < (total_alt_room % n_sp));
                let share = (base_share + extra).min(b - 1 - sp);
                if share == 0 {
                    continue;
                }
                descs[sp] = LeviathanRowDesc::from_reverse_slack_two_branch(d0, r_tok, q_sp);
                let mut cur_parent = nodes_tok.len();
                nodes_tok.push(r_tok);
                nodes_parent.push(sp as i32);
                descs.push(LeviathanRowDesc::leaf());

                let mut aprev = r_tok;
                let mut alt_cond_p = 1.0f32;
                let cont_cap = share.min(rs_cont_cap);
                for j in 1..cont_cap {
                    let i = sp + j;
                    let (q, _) = dist_fn(i, aprev);
                    let new_slot = nodes_tok.len();
                    let tok = q.sample_categorical(uniform_open01(cfg.seed, new_slot, LEV_SALT_DRAFT_ALT));
                    descs[cur_parent] = LeviathanRowDesc::from_single_child(tok, &q);
                    nodes_tok.push(tok);
                    nodes_parent.push(cur_parent as i32);
                    descs.push(LeviathanRowDesc::leaf());
                    cur_parent = new_slot;
                    aprev = tok;
                    alt_cond_p *= q.prob(tok);
                    if alt_p_min > 0.0 && alt_cond_p < alt_p_min {
                        break;
                    }
                }
            }

            // P10-1: Exact-width tree `W = nodes_tok.len()` (`2..=tree_w_cap`), ZERO dummy anchor padding!
            let plan = SpecTreePlan::from_nodes(nodes_tok, nodes_parent);
            return (plan, descs);
        }

        let plan = SpecTreePlan::linear(&primary);
        let mut descs = vec![LeviathanRowDesc::leaf(); plan.tokens.len()];
        for s in 0..(primary.len() - 1) {
            descs[s] = LeviathanRowDesc::from_single_child(primary[s + 1], &primary_qs[s]);
        }
        return (plan, descs);
    }

    let mut primary = Vec::with_capacity(b);
    let mut primary_qs: Vec<NucleusDist> = Vec::with_capacity(b - 1);
    let mut primary_p_parent: Vec<f32> = Vec::with_capacity(b - 1);
    primary.push(anchor);
    let mut prev_tok = anchor;
    let mut cum_p = 1.0f32;
    let mut trunc_len = b;

    for i in 0..(b - 1) {
        let (q, q_trunc_opt) = dist_fn(i, prev_tok);
        // Key by `(round_seed = cfg.seed, slot_idx = i, LEV_SALT_DRAFT1)` so every round and node
        // uses a fresh independent uniform — NEVER colliding across rejected rounds at `base_pos`!
        let x1 = q.sample_categorical(uniform_open01(cfg.seed, i, LEV_SALT_DRAFT1));
        let p_parent = cum_p;
        let p_x1_trunc = q_trunc_opt.as_ref().map_or_else(
            || q.prob(x1),
            |qt| {
                let pt = qt.prob(x1);
                if pt > 0.0 { pt } else if q.prob(x1) > 0.0 { 1e-6 } else { 0.0 }
            },
        );
        cum_p *= p_x1_trunc;

        primary.push(x1);
        primary_qs.push(q);
        primary_p_parent.push(p_parent);
        prev_tok = x1;

        if let Some(pm) = p_min_opt {
            let exact_trunc = runtime_tuning().exact_trunc;
            if (exact_trunc || matches!(primary.len(), 2 | 3 | 4 | 6)) && cum_p < pm {
                trunc_len = primary.len();
                break;
            }
        }
    }
    primary.truncate(trunc_len);
    primary_qs.truncate(trunc_len - 1);
    primary_p_parent.truncate(trunc_len - 1);

    // Pre-draw lossless 2-branch (or multi-split binary) tree packing strictly into CUDA-graph buckets!
    if tree_enabled && tree_w_cap > primary.len() {
        let mut nodes_tok: Vec<u32> = primary.clone();
        let mut nodes_parent: Vec<i32> = (0..primary.len())
            .map(|i| if i == 0 { -1 } else { (i - 1) as i32 })
            .collect();
        let mut descs: Vec<LeviathanRowDesc> = vec![LeviathanRowDesc::leaf(); primary.len()];
        for s in 0..(primary.len() - 1) {
            descs[s] = LeviathanRowDesc::from_single_child(primary[s + 1], &primary_qs[s]);
        }

        // Choose candidate split points strictly by pre-draw uncertainty (without inspecting `x2`!).
        let max_splits = if multi_split { 3usize } else { 1usize };
        let mut splits_added = 0usize;
        for sp in 0..(primary.len() - 1).min(if multi_split { 3 } else { 2 }) {
            if splits_added >= max_splits || nodes_tok.len() >= tree_w_cap {
                break;
            }
            let q_sp = &primary_qs[sp];
            if q_sp.items.len() < 2 {
                continue;
            }
            let x1 = primary[sp + 1];
            let rem_joint = primary_p_parent[sp] * (1.0 - q_sp.prob(x1)).max(0.0);
            let trigger = if let Some(pb) = p_branch_opt {
                rem_joint >= pb
            } else if let Some(ht) = tree_h_thresh {
                q_sp.raw_entropy > ht
            } else {
                false
            };
            if !trigger {
                continue;
            }
            let Some((x2, _)) = q_sp.sample_categorical_excluding(
                x1,
                uniform_open01(cfg.seed, sp, LEV_SALT_DRAFT2),
            ) else {
                continue;
            };
            let room = tree_w_cap.saturating_sub(nodes_tok.len());
            let max_alt = room.min(b - 1 - sp);
            if max_alt == 0 {
                break;
            }
            // Attach `x2` as 2nd child of `sp`
            descs[sp] = LeviathanRowDesc::from_two_children(x1, x2, q_sp);
            let mut cur_parent = nodes_tok.len();
            nodes_tok.push(x2);
            nodes_parent.push(sp as i32);
            descs.push(LeviathanRowDesc::leaf());
            splits_added += 1;

            // Extend `x2`'s continuation using conditional continuation probability `alt_cond_p` starting at 1.0!
            // CRITICAL FOR UNBIASEDNESS: ALWAYS push `tok` BEFORE checking `alt_cond_p < alt_p_min`
            // (matching the primary chain), and use disjoint `(round_seed, new_slot, LEV_SALT_DRAFT_ALT)`!
            let mut aprev = x2;
            let mut alt_cond_p = 1.0f32;
            let cont_cap = if multi_split { max_alt.min(3) } else { max_alt };
            for j in 1..cont_cap {
                let i = sp + j;
                let (q, _) = dist_fn(i, aprev);
                let new_slot = nodes_tok.len();
                let tok = q.sample_categorical(uniform_open01(cfg.seed, new_slot, LEV_SALT_DRAFT_ALT));
                descs[cur_parent] = LeviathanRowDesc::from_single_child(tok, &q);
                nodes_tok.push(tok);
                nodes_parent.push(cur_parent as i32);
                descs.push(LeviathanRowDesc::leaf());
                cur_parent = new_slot;
                aprev = tok;
                alt_cond_p *= q.prob(tok);
                if alt_p_min > 0.0 && alt_cond_p < alt_p_min {
                    break;
                }
            }
        }

        if splits_added > 0 {
            // P10-1: Exact-width tree `W = nodes_tok.len()` (`2..=tree_w_cap`), ZERO dummy anchor padding!
            let plan = SpecTreePlan::from_nodes(nodes_tok, nodes_parent);
            return (plan, descs);
        }
    }

    let plan = SpecTreePlan::linear(&primary);
    let mut descs = vec![LeviathanRowDesc::leaf(); plan.tokens.len()];
    for s in 0..(primary.len() - 1) {
        descs[s] = LeviathanRowDesc::from_single_child(primary[s + 1], &primary_qs[s]);
    }
    (plan, descs)
}

/// Wave 8D-C: Dinkelbach Rate-Optimal MoE-Set-Cover Tree Shaper (`0.0000` KL!).
///
/// Uses a `u128` per-token Layer-0 MoE top-12 expert sketch and online EMA rate `lambda_star`
/// (`tok / us`) strictly from prior committed rounds. EVERY admission decision (spine depth and
/// Reverse-Slack explorer splits) uses ONLY pre-draw deterministic expectations (`E[gain] /
/// (c_base + c_exp * E[popc(sketch & !union_mask)]) > lambda_star`) and NEVER peeks at any random
/// draw, guaranteeing 100% mathematically exact target marginals!
/// Emits exact-width trees `W = nodes_tok.len()` (`2..=max_tree_w`, ZERO dummy anchor padding!).
#[allow(clippy::too_many_arguments)]
fn pack_dinkelbach_moe_tree_from_fn<F>(
    anchor: u32,
    b: usize,
    cfg: SampleConfig,
    max_tree_w: usize,
    lambda_star: f32,
    c_base_us: f32,
    c_exp_us: f32,
    sketch: &[u128],
    mut dist_fn: F,
) -> (SpecTreePlan, Vec<LeviathanRowDesc>)
where
    F: FnMut(usize, u32) -> NucleusDist,
{
    let w_cap = max_tree_w.clamp(2, 16);
    let sketch_of = |tok: u32| -> u128 {
        sketch.get(tok as usize).copied().unwrap_or(0u128)
    };
    let mut union_mask = sketch_of(anchor);

    let mut primary: Vec<u32> = Vec::with_capacity(b.min(w_cap));
    let mut primary_qs: Vec<NucleusDist> = Vec::with_capacity(b);
    let mut split_points: Vec<usize> = Vec::with_capacity(3);
    primary.push(anchor);
    let mut prev_tok = anchor;
    let mut cum_p = 1.0f32;

    for i in 0..(b - 1) {
        if primary.len() + split_points.len() >= w_cap {
            break;
        }
        let q = dist_fn(i, prev_tok);
        let d0 = q.argmax_tok;
        let p_d0 = q.prob(d0);

        // Pre-draw Dinkelbach Gate A: spine continuation rate check (for depth >= 1)
        if i >= 1 {
            let e_acc: f32 = q.items.iter().map(|&(_, p)| p * p).sum::<f32>().max(p_d0 * p_d0);
            let gain_tok = cum_p * e_acc;
            let e_new_exp: f32 = q
                .items
                .iter()
                .map(|&(id, p)| p * (sketch_of(id) & !union_mask).count_ones() as f32)
                .sum();
            let cost_us = c_base_us + c_exp_us * e_new_exp;
            if gain_tok / cost_us.max(1.0) <= lambda_star {
                break;
            }
        }

        // Pre-draw Dinkelbach Gate B: Reverse-Slack split admission (bimodal code YES, flat prose NO!)
        let rem = (1.0 - p_d0).max(0.0);
        let admit_split = i < 3
            && split_points.len() < 2
            && q.items.len() >= 2
            && rem > 0.05
            && (primary.len() + 1 + split_points.len() + 1 <= w_cap)
            && {
                let mask_with_d0 = union_mask | sketch_of(d0);
                let mut e_split_gain = 0.0f32;
                let mut e_split_new_exp = 0.0f32;
                for &(id, p) in &q.items {
                    if id != d0 && p > 0.0 {
                        let qt = p / rem;
                        e_split_gain += qt * p;
                        e_split_new_exp += qt * (sketch_of(id) & !mask_with_d0).count_ones() as f32;
                    }
                }
                let gain_tok = cum_p * e_split_gain;
                let cost_us = c_base_us + c_exp_us * e_split_new_exp;
                (gain_tok / cost_us.max(1.0)) > lambda_star
            };

        let next_tok = if admit_split {
            split_points.push(i);
            d0
        } else {
            q.sample_categorical(uniform_open01(cfg.seed, i, LEV_SALT_DRAFT1))
        };
        union_mask |= sketch_of(next_tok);
        cum_p *= q.prob(next_tok);
        primary.push(next_tok);
        primary_qs.push(q);
        prev_tok = next_tok;
    }

    if !split_points.is_empty() {
        let mut nodes_tok: Vec<u32> = primary.clone();
        let mut nodes_parent: Vec<i32> = (0..primary.len())
            .map(|i| if i == 0 { -1 } else { (i - 1) as i32 })
            .collect();
        let mut descs: Vec<LeviathanRowDesc> = vec![LeviathanRowDesc::leaf(); primary.len()];
        for s in 0..(primary.len() - 1) {
            // E2: deterministic split cores MUST default to `from_point_mass(d0)` so fallback is 100% unbiased!
            descs[s] = if split_points.contains(&s) {
                LeviathanRowDesc::from_point_mass(primary[s + 1])
            } else {
                LeviathanRowDesc::from_single_child(primary[s + 1], &primary_qs[s])
            };
        }

        for &sp in &split_points {
            if nodes_tok.len() >= w_cap {
                break;
            }
            let q_sp = &primary_qs[sp];
            let d0 = primary[sp + 1];
            let Some((r_tok, _)) = q_sp.sample_categorical_excluding(
                d0,
                uniform_open01(cfg.seed, sp, LEV_SALT_DRAFT2),
            ) else {
                continue;
            };
            descs[sp] = LeviathanRowDesc::from_reverse_slack_two_branch(d0, r_tok, q_sp);
            nodes_tok.push(r_tok);
            nodes_parent.push(sp as i32);
            descs.push(LeviathanRowDesc::leaf());
        }

        // Exact width `W = nodes_tok.len()` (`2..=w_cap`): ZERO wasted dummy anchor padding!
        let plan = SpecTreePlan::from_nodes(nodes_tok, nodes_parent);
        return (plan, descs);
    }

    let plan = SpecTreePlan::linear(&primary);
    let mut descs = vec![LeviathanRowDesc::leaf(); plan.tokens.len()];
    for s in 0..(primary.len() - 1) {
        descs[s] = LeviathanRowDesc::from_single_child(primary[s + 1], &primary_qs[s]);
    }
    (plan, descs)
}

/// Pure testable Wave 8D-B SAM Reverse-Slack Simplex OT tree builder (E2: 100% lossless!).
#[allow(clippy::too_many_arguments)]
fn pack_sam_reverse_slack_from_fn<F>(
    anchor: u32,
    b: usize,
    prep_w: usize,
    sam_ml: usize,
    sam_cont: &[u32],
    seed: u64,
    p_min_opt: Option<f32>,
    mut get_q: F,
) -> Option<(SpecTreePlan, Vec<LeviathanRowDesc>)>
where
    F: FnMut(usize, u32) -> NucleusDist,
{
    if sam_ml < runtime_tuning().sam_min_len || sam_cont.is_empty() || prep_w < 4 || b < 4 {
        return None;
    }
    let s_sam = sam_cont[0];
    let q0 = get_q(0, anchor);
    if s_sam == q0.argmax_tok {
        return None;
    }
    let (r_exp, _) = q0.sample_categorical_excluding(s_sam, uniform_open01(seed, 0, LEV_SALT_DRAFT2))?;
    let w_cap = prep_w.min(8);
    let mut nodes_tok = Vec::with_capacity(w_cap);
    let mut nodes_parent = Vec::with_capacity(w_cap);
    let mut descs = Vec::with_capacity(w_cap);
    nodes_tok.push(anchor);
    nodes_parent.push(-1i32);
    // Initialize deterministic core `s_sam` as point-mass first, then upgrade after confirming `r_exp`!
    let root_desc = LeviathanRowDesc::from_reverse_slack_two_branch(s_sam, r_exp, &q0);
    if root_desc.num_children != 3 {
        return None;
    }
    descs.push(root_desc);

    let sam_root = nodes_tok.len();
    nodes_tok.push(s_sam);
    nodes_parent.push(0i32);
    descs.push(LeviathanRowDesc::leaf());
    let sam_extra = if sam_ml >= 6 {
        (sam_cont.len() - 1).min(2).min(w_cap.saturating_sub(4))
    } else {
        0
    };
    let mut sp = sam_root;
    for &st_tok in &sam_cont[1..1 + sam_extra] {
        let slot = nodes_tok.len();
        descs[sp] = LeviathanRowDesc::from_point_mass(st_tok);
        nodes_tok.push(st_tok);
        nodes_parent.push(sp as i32);
        descs.push(LeviathanRowDesc::leaf());
        sp = slot;
    }

    let exp_root = nodes_tok.len();
    nodes_tok.push(r_exp);
    nodes_parent.push(0i32);
    descs.push(LeviathanRowDesc::leaf());
    let mut cur_p = exp_root;
    let mut aprev = r_exp;
    let mut cum_p = q0.prob(r_exp);
    for i in 1..(b - 1) {
        if nodes_tok.len() >= w_cap {
            break;
        }
        let q = get_q(i, aprev);
        let new_slot = nodes_tok.len();
        let tok = q.sample_categorical(uniform_open01(seed, new_slot, LEV_SALT_DRAFT_ALT));
        descs[cur_p] = LeviathanRowDesc::from_single_child(tok, &q);
        nodes_tok.push(tok);
        nodes_parent.push(cur_p as i32);
        descs.push(LeviathanRowDesc::leaf());
        cur_p = new_slot;
        aprev = tok;
        cum_p *= q.prob(tok);
        if let Some(pm) = p_min_opt {
            if matches!(nodes_tok.len(), 4 | 6) && cum_p < pm {
                break;
            }
        }
    }
    // P10-1: Exact-width SAM tree `W = nodes_tok.len()`, ZERO dummy anchor padding!
    Some((SpecTreePlan::from_nodes(nodes_tok, nodes_parent), descs))
}

/// Pure testable Wave 8D-A Hop-2 Conditioned-Fork tree packer (E2: guaranteed unbiased!).
/// Always initializes deterministic `d0_sub` with `LeviathanRowDesc::from_point_mass(d0_sub)` FIRST,
/// and upgrades to 2-branch Reverse-Slack ONLY when spare slot capacity (`1 + n_br * max_per_br < tree_w_cap`)
/// is guaranteed AND the complement explorer draw succeeds!
#[allow(clippy::too_many_arguments)]
fn pack_hop2_tree_from_fn<F>(
    anchor: u32,
    branches: &[u32],
    root_desc: LeviathanRowDesc,
    fork_b: usize,
    tree_w_cap: usize,
    seed: u64,
    mut get_branch_q: F,
) -> (SpecTreePlan, Vec<LeviathanRowDesc>)
where
    F: FnMut(usize, usize, u32) -> NucleusDist,
{
    let mut nodes_tok = Vec::with_capacity(tree_w_cap);
    let mut nodes_parent = Vec::with_capacity(tree_w_cap);
    let mut descs = Vec::with_capacity(tree_w_cap);
    nodes_tok.push(anchor);
    nodes_parent.push(-1i32);
    descs.push(root_desc);

    let n_br = branches.len();
    let total_branch_slots = tree_w_cap.saturating_sub(1);
    let base_per_br = (total_branch_slots / n_br).min(fork_b - 1);
    let mut rem_extra = total_branch_slots.saturating_sub(base_per_br * n_br);
    // Asymmetric deterministic per-branch depth allocation (front-loads higher-prob branch 0 = d0,
    // ZERO wasted padding slots for W=8/12/16, 100% pre-draw deterministic -> 0.0000 TVD!).
    let mut br_lens = vec![base_per_br; n_br];
    for s in 0..n_br {
        if rem_extra == 0 {
            break;
        }
        let add = rem_extra.min((fork_b - 1).saturating_sub(br_lens[s]));
        br_lens[s] += add;
        rem_extra -= add;
    }
    let used_slots: usize = 1 + br_lens.iter().sum::<usize>();
    let has_spare_slot = used_slots < tree_w_cap;
    let mut br0_split_cand: Option<(usize, u32, NucleusDist)> = None;

    for s in 0..n_br {
        let br_tok = branches[s];
        let br_root = nodes_tok.len();
        nodes_tok.push(br_tok);
        nodes_parent.push(0i32);
        descs.push(LeviathanRowDesc::leaf());

        let mut cur_parent = br_root;
        let mut cur_prev = br_tok;
        for t in 1..br_lens[s] {
            let q = get_branch_q(s, t, cur_prev);
            let new_slot = nodes_tok.len();
            let is_det_split = s == 0
                && t == 1
                && has_spare_slot
                && tree_w_cap >= 16
                && q.items.len() >= 2
                && (1.0 - q.items[0].1) >= 0.15;
            let (tok, desc_parent) = if is_det_split {
                let d0_sub = q.items[0].0;
                br0_split_cand = Some((cur_parent, d0_sub, q));
                (d0_sub, LeviathanRowDesc::from_point_mass(d0_sub))
            } else {
                let sampled = q.sample_categorical(uniform_open01(seed, new_slot, LEV_SALT_DRAFT_ALT));
                let desc = LeviathanRowDesc::from_single_child(sampled, &q);
                (sampled, desc)
            };
            descs[cur_parent] = desc_parent;
            nodes_tok.push(tok);
            nodes_parent.push(cur_parent as i32);
            descs.push(LeviathanRowDesc::leaf());
            cur_parent = new_slot;
            cur_prev = tok;
        }
    }

    if let Some((sp_slot, d0_sub, q_sub)) = br0_split_cand {
        if nodes_tok.len() < tree_w_cap {
            if let Some((r_sub, _)) = q_sub.sample_categorical_excluding(
                d0_sub,
                uniform_open01(seed, sp_slot, LEV_SALT_DRAFT2),
            ) {
                let rs_desc = LeviathanRowDesc::from_reverse_slack_two_branch(d0_sub, r_sub, &q_sub);
                if rs_desc.num_children == 3 {
                    descs[sp_slot] = rs_desc;
                    let mut cur_parent = nodes_tok.len();
                    nodes_tok.push(r_sub);
                    nodes_parent.push(sp_slot as i32);
                    descs.push(LeviathanRowDesc::leaf());
                    let mut aprev = r_sub;
                    let mut t_sub = 2usize;
                    while nodes_tok.len() < tree_w_cap && t_sub < (fork_b - 1) {
                        let q = get_branch_q(0, t_sub, aprev);
                        let new_slot = nodes_tok.len();
                        let tok = q.sample_categorical(uniform_open01(seed, new_slot, LEV_SALT_DRAFT_ALT));
                        descs[cur_parent] = LeviathanRowDesc::from_single_child(tok, &q);
                        nodes_tok.push(tok);
                        nodes_parent.push(cur_parent as i32);
                        descs.push(LeviathanRowDesc::leaf());
                        cur_parent = new_slot;
                        aprev = tok;
                        t_sub += 1;
                    }
                }
            }
        }
    }

    // P10-1: Exact-width tree `W = nodes_tok.len()`, ZERO dummy anchor padding!
    (SpecTreePlan::from_nodes(nodes_tok, nodes_parent), descs)
}

/// Sample an Optimal-Coupling Exact Leviathan draft plan (linear OR compact 2-branch SpecInfer tree)
/// from DFlash 2's top-16 candidates, returning `(SpecTreePlan, Vec<LeviathanRowDesc>)`.
#[allow(clippy::too_many_arguments)]
fn build_leviathan_plan(
    engine: &mut Inkling2Engine,
    seq_id: SeqId,
    anchor: u32,
    base_pos: usize,
    b: usize,
    prep_w: usize,
    cfg: SampleConfig,
    tree_h_thresh: Option<f32>,
    sam_hint: Option<(usize, &[u32])>,
    ema_lambda_tok_per_us: f32,
    use_block_verify_round: bool,
) -> Result<(SpecTreePlan, Vec<LeviathanRowDesc>)> {
    let draft_out = engine.draft_dflash2_slot_block(seq_id, anchor, b)?;
    let tuning = runtime_tuning();
    if tuning.dinkelbach && engine.moe_set_cover_sketch().is_none() {
        let _ = engine.ensure_moe_set_cover_sketch()?;
    }
    // Calibrated lossless proposal temperature (`arXiv:2611.33111` + BlockVerify `arXiv:2403.10444`):
    // Apply BlockVerify-specific `0.65 * T` cooling at T >= 0.75 on BlockVerify rounds (anchors DFlash 2
    // onto high-probability modes while exact BlockVerify rescues upstream dips, 0.0000 TVD!); keep
    // `1.00 * T` on T < 0.75 (reasoning T=0.7) and non-BlockVerify single-stream Leviathan rounds
    // unless overridden by GENESIS_DRAFT_TEMP_SCALE.
    let temp_scale = tuning.draft_temp_scale_override.unwrap_or(
        if use_block_verify_round && cfg.temperature >= 0.75 {
            0.65
        } else {
            1.00
        },
    );
    let temp_scale_deep = tuning
        .draft_temp_scale_deep_override
        .unwrap_or(temp_scale);
    let draft_temp = (cfg.temperature * temp_scale).max(1e-4);
    let draft_temp_deep = (cfg.temperature * temp_scale_deep).max(1e-4);
    let draft_top_p = tuning.draft_top_p_override.unwrap_or(cfg.top_p.clamp(0.05, 1.0));

    // Wave 8D-B: Deterministic L >= 4 Online SAM injection into Reverse-Slack Simplex OT (0.0000 KL!).
    if let Some((sam_ml, sam_cont)) = sam_hint {
        let df = engine
            .dflash2()
            .ok_or_else(|| anyhow::anyhow!("DFlash 2 drafter not attached"))?;
        if let Some(plan_and_descs) = pack_sam_reverse_slack_from_fn(
            anchor,
            b,
            prep_w,
            sam_ml,
            sam_cont,
            cfg.seed,
            tuning.p_min_opt,
            |i, prev| {
                let sc = df.score_candidates_given_prev(&draft_out, i, prev);
                NucleusDist::from_candidates(&draft_out.cand_ids[i], &sc, draft_temp, draft_top_p)
            },
        ) {
            return Ok(plan_and_descs);
        }
    }

    // P10-1 Lookahead Expected-Gain Linear & Compact Depth-0 Tree Builder (`0.0000` TVD, EXACT W, ZERO padding!):
    // - Lookahead spine stopping (`p10_lookahead`): at step >= 1, checks `cum_p * top1(q_next_tgt) < p_min`
    //   strictly BEFORE drawing step's token (100% pre-draw -> exact 0.0000 TVD!).
    // - Mode 0 + lookahead: pure lookahead linear BlockVerify
    // - Mode 1 (rs2): Depth-0 2-branch Reverse-Slack `[d0 -> spine, r_exp -> cont]`
    // - Mode 2 (rs3): Depth-0 2/3-branch Reverse-Slack `[d0 -> spine, d1 -> cont, r_exp -> cont]`
    // - Mode 3 (wo2): Depth-0 2-branch Without-Replacement `[x1 -> spine, x2 -> cont]` (paired CRN!)
    if (tuning.p10_tree_mode != 0 || tuning.p10_lookahead) && prep_w >= 4 && b >= 4 {
        let df = engine
            .dflash2()
            .ok_or_else(|| anyhow::anyhow!("DFlash 2 drafter not attached"))?;
        let target_temp = cfg.temperature.max(1e-4);
        let target_top_p = cfg.top_p.clamp(0.05, 1.0);
        let root_temp = (cfg.temperature * tuning.p10_root_tscale).max(1e-4);
        let p_branch = tuning.p_branch_opt.unwrap_or(0.40);
        let p_min = tuning.p_min_opt.unwrap_or(0.38);
        let exact_trunc = tuning.exact_trunc;
        let lookahead = tuning.p10_lookahead;
        let w_cap = tuning.max_tree_w.min(prep_w).min(16);

        let scores0 = df.score_candidates_given_prev(&draft_out, 0, anchor);
        let q0_tgt = NucleusDist::from_candidates(&draft_out.cand_ids[0], &scores0, target_temp, target_top_p);
        let q0_root = NucleusDist::from_candidates(&draft_out.cand_ids[0], &scores0, root_temp, draft_top_p);
        let q0_cool = NucleusDist::from_candidates(&draft_out.cand_ids[0], &scores0, draft_temp, draft_top_p);
        let q0_top1 = q0_tgt.items.first().map(|&(_, p)| p).unwrap_or(1.0);
        // Strictly pre-draw regime-aware lookahead threshold (depends ONLY on deterministic q0_tgt.top1
        // and target temperature — ZERO peek at any random draw -> exact 0.0000 TVD!):
        // At T >= 0.75 and high-entropy root (q0_top1 < 0.55), tighten lookahead to `uncertain_m` (0.50)
        // so flat prose drops wasted deep MoE slots; keep `p_min` (0.28) on confident code & T < 0.75 reasoning!
        let eff_p_min = if lookahead {
            if let Some(um) = tuning.p10_uncertain_m {
                if cfg.temperature >= 0.75 && q0_top1 < 0.55 {
                    um
                } else {
                    p_min
                }
            } else {
                p_min
            }
        } else {
            p_min
        };

        if tuning.p10_tree_mode == 0 && lookahead {
            let x1 = q0_cool.sample_categorical(uniform_open01(cfg.seed, 0, LEV_SALT_DRAFT1));
            let mut primary = Vec::with_capacity(b);
            let mut descs = Vec::with_capacity(b);
            primary.push(anchor);
            primary.push(x1);
            descs.push(LeviathanRowDesc::from_single_child(x1, &q0_cool));
            descs.push(LeviathanRowDesc::leaf());
            let mut prev_tok = x1;
            let mut cum_p = q0_tgt.prob(x1).max(1e-6);
            for step in 1..(b - 1) {
                let sc = df.score_candidates_given_prev(&draft_out, step, prev_tok);
                let q_t = NucleusDist::from_candidates(&draft_out.cand_ids[step], &sc, target_temp, target_top_p);
                let top1 = q_t.items.first().map(|&(_, p)| p).unwrap_or(0.0);
                if cum_p * top1 < eff_p_min {
                    break;
                }
                let q = NucleusDist::from_candidates(&draft_out.cand_ids[step], &sc, draft_temp_deep, draft_top_p);
                let tok = q.sample_categorical(uniform_open01(cfg.seed, step, LEV_SALT_DRAFT1));
                let cur_p = primary.len() - 1;
                descs[cur_p] = LeviathanRowDesc::from_single_child(tok, &q);
                primary.push(tok);
                descs.push(LeviathanRowDesc::leaf());
                prev_tok = tok;
                cum_p *= q_t.prob(tok).max(1e-6);
            }
            return Ok((SpecTreePlan::linear(&primary), descs));
        }

        if tuning.p10_tree_mode == 1 || tuning.p10_tree_mode == 2 {
            // Strictly pre-draw trigger on deterministic target-temp `q0_tgt` (0.0000 TVD!)
            let p_d0_tgt = q0_tgt.items.first().map(|&(_, p)| p).unwrap_or(1.0);
            let rem1 = (1.0 - p_d0_tgt).max(0.0);
            if rem1 >= p_branch && q0_root.items.len() >= 2 {
                let d0 = q0_root.items[0].0;
                let want_rs3 = tuning.p10_tree_mode == 2
                    && q0_root.items.len() >= 3
                    && w_cap >= 5
                    && {
                        let p_d1_tgt = q0_tgt.items.get(1).map(|&(_, p)| p).unwrap_or(0.0);
                        (1.0 - p_d0_tgt - p_d1_tgt).max(0.0) >= tuning.p10_rs3_rem
                    };
                let (root_branches, root_desc) = if want_rs3 {
                    let d1 = q0_root.items[1].0;
                    if let Some((r_exp, _)) = q0_root.sample_categorical_excluding2(
                        d0,
                        d1,
                        uniform_open01(cfg.seed, 0, LEV_SALT_DRAFT2),
                    ) {
                        let desc = LeviathanRowDesc::from_reverse_slack_three_branch(d0, d1, r_exp, &q0_root);
                        if desc.num_children == 4 {
                            (vec![d0, d1, r_exp], desc)
                        } else if let Some((r2, _)) = q0_root.sample_categorical_excluding(
                            d0,
                            uniform_open01(cfg.seed, 0, LEV_SALT_DRAFT2),
                        ) {
                            let d2 = LeviathanRowDesc::from_reverse_slack_two_branch(d0, r2, &q0_root);
                            if d2.num_children == 3 { (vec![d0, r2], d2) } else { (Vec::new(), LeviathanRowDesc::leaf()) }
                        } else {
                            (Vec::new(), LeviathanRowDesc::leaf())
                        }
                    } else if let Some((r2, _)) = q0_root.sample_categorical_excluding(
                        d0,
                        uniform_open01(cfg.seed, 0, LEV_SALT_DRAFT2),
                    ) {
                        let d2 = LeviathanRowDesc::from_reverse_slack_two_branch(d0, r2, &q0_root);
                        if d2.num_children == 3 { (vec![d0, r2], d2) } else { (Vec::new(), LeviathanRowDesc::leaf()) }
                    } else {
                        (Vec::new(), LeviathanRowDesc::leaf())
                    }
                } else if let Some((r_exp, _)) = q0_root.sample_categorical_excluding(
                    d0,
                    uniform_open01(cfg.seed, 0, LEV_SALT_DRAFT2),
                ) {
                    let d2 = LeviathanRowDesc::from_reverse_slack_two_branch(d0, r_exp, &q0_root);
                    if d2.num_children == 3 { (vec![d0, r_exp], d2) } else { (Vec::new(), LeviathanRowDesc::leaf()) }
                } else {
                    (Vec::new(), LeviathanRowDesc::leaf())
                };

                if root_branches.len() >= 2 {
                    let n_br = root_branches.len();
                    // Reserve slots for the root children FIRST (`1 + n_br`), then grow `d0`'s spine up to
                    // `w_cap - (n_br - 1)`, then attach confidence-gated continuations on alt branches!
                    let mut nodes_tok = Vec::with_capacity(w_cap);
                    let mut nodes_parent = Vec::with_capacity(w_cap);
                    let mut descs = Vec::with_capacity(w_cap);
                    nodes_tok.push(anchor);
                    nodes_parent.push(-1i32);
                    descs.push(root_desc);
                    let mut br_roots = Vec::with_capacity(n_br);
                    for &btok in &root_branches {
                        let s = nodes_tok.len();
                        nodes_tok.push(btok);
                        nodes_parent.push(0i32);
                        descs.push(LeviathanRowDesc::leaf());
                        br_roots.push(s);
                    }
                    // Grow `d0` spine (`br_roots[0]`) with cooled `draft_temp_deep` and exact truncation
                    let mut cur_p = br_roots[0];
                    let mut prev_tok = root_branches[0];
                    let mut cum_p = p_d0_tgt;
                    let max_spine_add = (b - 2).min(w_cap.saturating_sub(nodes_tok.len()));
                    for step in 1..=max_spine_add {
                        if cum_p < p_min && (exact_trunc || matches!(step + 1, 2 | 3 | 4 | 6)) {
                            break;
                        }
                        let sc = df.score_candidates_given_prev(&draft_out, step, prev_tok);
                        let q = NucleusDist::from_candidates(&draft_out.cand_ids[step], &sc, draft_temp_deep, draft_top_p);
                        let q_t = NucleusDist::from_candidates(&draft_out.cand_ids[step], &sc, target_temp, target_top_p);
                        let new_slot = nodes_tok.len();
                        let tok = q.sample_categorical(uniform_open01(cfg.seed, step, LEV_SALT_DRAFT1));
                        descs[cur_p] = LeviathanRowDesc::from_single_child(tok, &q);
                        nodes_tok.push(tok);
                        nodes_parent.push(cur_p as i32);
                        descs.push(LeviathanRowDesc::leaf());
                        cur_p = new_slot;
                        prev_tok = tok;
                        let pt = q_t.prob(tok);
                        cum_p *= if pt > 0.0 { pt } else { 1e-6 };
                    }
                    // Optional confidence-gated continuations on alt branches (`alt_p_min >= 0.99` => 1-slot leaves!)
                    if tuning.alt_p_min < 0.98 && nodes_tok.len() < w_cap {
                        for br_i in 1..n_br {
                            let mut cp = br_roots[br_i];
                            let mut aprev = root_branches[br_i];
                            let mut alt_cum = q0_tgt.prob(aprev).max(0.05);
                            for step in 1..(b - 1).min(1 + tuning.rs_cont_cap) {
                                if nodes_tok.len() >= w_cap {
                                    break;
                                }
                                let sc = df.score_candidates_given_prev(&draft_out, step, aprev);
                                let q_t = NucleusDist::from_candidates(&draft_out.cand_ids[step], &sc, target_temp, target_top_p);
                                let top1 = q_t.items.first().map(|&(_, p)| p).unwrap_or(0.0);
                                if alt_cum * top1 < tuning.alt_p_min {
                                    break;
                                }
                                let q = NucleusDist::from_candidates(&draft_out.cand_ids[step], &sc, draft_temp_deep, draft_top_p);
                                let new_slot = nodes_tok.len();
                                let tok = q.sample_categorical(uniform_open01(cfg.seed, new_slot, LEV_SALT_DRAFT_ALT));
                                descs[cp] = LeviathanRowDesc::from_single_child(tok, &q);
                                nodes_tok.push(tok);
                                nodes_parent.push(cp as i32);
                                descs.push(LeviathanRowDesc::leaf());
                                cp = new_slot;
                                aprev = tok;
                                alt_cum *= q_t.prob(tok).max(1e-6);
                            }
                        }
                    }
                    return Ok((SpecTreePlan::from_nodes(nodes_tok, nodes_parent), descs));
                }
            }
        } else if tuning.p10_tree_mode == 3 {
            // Mode 3 (wo2): Paired-CRN Depth-0 Without-Replacement 2-Branch Tree (`x1 ~ q0_cool`, `x2 ~ q0_cool(.|!=x1)`)!
            // Primary spine is 100% identical to linear BlockVerify (same draws & salts!), so `tau >= base_bv` ALWAYS!
            let x1 = q0_cool.sample_categorical(uniform_open01(cfg.seed, 0, LEV_SALT_DRAFT1));
            let p_x1_tgt = q0_tgt.prob(x1);
            let rem1 = (1.0 - p_x1_tgt).max(0.0);
            if rem1 >= p_branch && q0_cool.items.len() >= 2 {
                if let Some((x2, _)) = q0_cool.sample_categorical_excluding(
                    x1,
                    uniform_open01(cfg.seed, 0, LEV_SALT_DRAFT2),
                ) {
                    let mut nodes_tok = Vec::with_capacity(w_cap);
                    let mut nodes_parent = Vec::with_capacity(w_cap);
                    let mut descs = Vec::with_capacity(w_cap);
                    nodes_tok.push(anchor);
                    nodes_parent.push(-1i32);
                    descs.push(LeviathanRowDesc::from_two_children(x1, x2, &q0_cool));

                    // Build primary spine `1..L` FIRST (contiguous slots `0, 1, ..., L-1` -> optimal KV locality!)
                    nodes_tok.push(x1);
                    nodes_parent.push(0i32);
                    descs.push(LeviathanRowDesc::leaf());
                    let mut cur_p = 1usize;
                    let mut prev_tok = x1;
                    let mut cum_p = if p_x1_tgt > 0.0 { p_x1_tgt } else { 1e-6 };
                    let max_prim = b.min(w_cap - 1); // leave >= 1 slot for `x2`!
                    for step in 1..(max_prim - 1) {
                        if !lookahead && cum_p < p_min && (exact_trunc || matches!(nodes_tok.len(), 2 | 3 | 4 | 6)) {
                            break;
                        }
                        let sc = df.score_candidates_given_prev(&draft_out, step, prev_tok);
                        let q_t = NucleusDist::from_candidates(&draft_out.cand_ids[step], &sc, target_temp, target_top_p);
                        if lookahead {
                            let top1 = q_t.items.first().map(|&(_, p)| p).unwrap_or(0.0);
                            if cum_p * top1 < eff_p_min {
                                break;
                            }
                        }
                        let q = NucleusDist::from_candidates(&draft_out.cand_ids[step], &sc, draft_temp_deep, draft_top_p);
                        let new_slot = nodes_tok.len();
                        let tok = q.sample_categorical(uniform_open01(cfg.seed, step, LEV_SALT_DRAFT1));
                        descs[cur_p] = LeviathanRowDesc::from_single_child(tok, &q);
                        nodes_tok.push(tok);
                        nodes_parent.push(cur_p as i32);
                        descs.push(LeviathanRowDesc::leaf());
                        cur_p = new_slot;
                        prev_tok = tok;
                        let pt = q_t.prob(tok);
                        cum_p *= if pt > 0.0 { pt } else { 1e-6 };
                    }
                    // Attach `x2` as 2nd child of root (slot 0)
                    let x2_slot = nodes_tok.len();
                    nodes_tok.push(x2);
                    nodes_parent.push(0i32);
                    descs.push(LeviathanRowDesc::leaf());
                    if tuning.alt_p_min < 0.98 && nodes_tok.len() < w_cap {
                        let mut cp = x2_slot;
                        let mut aprev = x2;
                        let mut alt_cum = q0_tgt.prob(x2).max(0.05);
                        for step in 1..(b - 1).min(1 + tuning.rs_cont_cap) {
                            if nodes_tok.len() >= w_cap {
                                break;
                            }
                            let sc = df.score_candidates_given_prev(&draft_out, step, aprev);
                            let q_t = NucleusDist::from_candidates(&draft_out.cand_ids[step], &sc, target_temp, target_top_p);
                            let top1 = q_t.items.first().map(|&(_, p)| p).unwrap_or(0.0);
                            if alt_cum * top1 < tuning.alt_p_min {
                                break;
                            }
                            let q = NucleusDist::from_candidates(&draft_out.cand_ids[step], &sc, draft_temp_deep, draft_top_p);
                            let new_slot = nodes_tok.len();
                            let tok = q.sample_categorical(uniform_open01(cfg.seed, new_slot, LEV_SALT_DRAFT_ALT));
                            descs[cp] = LeviathanRowDesc::from_single_child(tok, &q);
                            nodes_tok.push(tok);
                            nodes_parent.push(cp as i32);
                            descs.push(LeviathanRowDesc::leaf());
                            cp = new_slot;
                            aprev = tok;
                            alt_cum *= q_t.prob(tok).max(1e-6);
                        }
                    }
                    return Ok((SpecTreePlan::from_nodes(nodes_tok, nodes_parent), descs));
                }
            }
            if lookahead {
                // Linear fallback with identical lookahead stopping when depth-0 branch didn't fire!
                let mut primary = Vec::with_capacity(b);
                let mut descs = Vec::with_capacity(b);
                primary.push(anchor);
                primary.push(x1);
                descs.push(LeviathanRowDesc::from_single_child(x1, &q0_cool));
                descs.push(LeviathanRowDesc::leaf());
                let mut prev_tok = x1;
                let mut cum_p = if p_x1_tgt > 0.0 { p_x1_tgt } else { 1e-6 };
                for step in 1..(b - 1) {
                    let sc = df.score_candidates_given_prev(&draft_out, step, prev_tok);
                    let q_t = NucleusDist::from_candidates(&draft_out.cand_ids[step], &sc, target_temp, target_top_p);
                    let top1 = q_t.items.first().map(|&(_, p)| p).unwrap_or(0.0);
                    if cum_p * top1 < eff_p_min {
                        break;
                    }
                    let q = NucleusDist::from_candidates(&draft_out.cand_ids[step], &sc, draft_temp_deep, draft_top_p);
                    let tok = q.sample_categorical(uniform_open01(cfg.seed, step, LEV_SALT_DRAFT1));
                    let cur_p = primary.len() - 1;
                    descs[cur_p] = LeviathanRowDesc::from_single_child(tok, &q);
                    primary.push(tok);
                    descs.push(LeviathanRowDesc::leaf());
                    prev_tok = tok;
                    cum_p *= q_t.prob(tok).max(1e-6);
                }
                return Ok((SpecTreePlan::linear(&primary), descs));
            }
        }
    }

    // Wave 8D-A / P10-1: Conditioned-Fork DFlash 2 OR Zero-Pass 3-Branch Reverse-Slack Selector Tree
    // on depth-0 entropy spikes (`max_q0_tgt < thresh`)!
    // Trigger decision depends STRICTLY on deterministic `q0` BEFORE any random draw at root (0.0000 TVD!).
    // Evaluate `max_q0_tgt` at TARGET temperature `cfg.temperature` (not sharpened `draft_temp`) so
    // `thresh = 0.65` triggers reliably on real high-entropy steps!
    let d0_tree_thresh = tuning.hop2_thresh.max(tuning.rs3_thresh);
    if d0_tree_thresh > 0.0 && prep_w >= 8 && b >= 4 {
        let (q0, max_q0_tgt) = {
            let df = engine
                .dflash2()
                .ok_or_else(|| anyhow::anyhow!("DFlash 2 drafter not attached"))?;
            let scores0 = df.score_candidates_given_prev(&draft_out, 0, anchor);
            let q_tgt = NucleusDist::from_candidates(
                &draft_out.cand_ids[0],
                &scores0,
                cfg.temperature.max(1e-4),
                cfg.top_p.clamp(0.05, 1.0),
            );
            let mq = q_tgt.items.first().map(|&(_, p)| p).unwrap_or(1.0);
            let q_d = NucleusDist::from_candidates(&draft_out.cand_ids[0], &scores0, draft_temp, draft_top_p);
            (q_d, mq)
        };
        if max_q0_tgt < d0_tree_thresh && q0.items.len() >= 2 {
            let d0 = q0.items[0].0;
            let want_c3 = tuning.hop2_c >= 3 || tuning.rs3_thresh > 0.0;
            let (branches, root_desc) = if want_c3 && q0.items.len() >= 3 {
                let d1 = q0.items[1].0;
                if let Some((r_exp, _)) = q0.sample_categorical_excluding2(
                    d0,
                    d1,
                    uniform_open01(cfg.seed, 0, LEV_SALT_DRAFT2),
                ) {
                    let desc = LeviathanRowDesc::from_reverse_slack_three_branch(d0, d1, r_exp, &q0);
                    if desc.num_children == 4 {
                        (vec![d0, d1, r_exp], desc)
                    } else if let Some((r2, _)) = q0.sample_categorical_excluding(
                        d0,
                        uniform_open01(cfg.seed, 0, LEV_SALT_DRAFT2),
                    ) {
                        let d2 = LeviathanRowDesc::from_reverse_slack_two_branch(d0, r2, &q0);
                        if d2.num_children == 3 {
                            (vec![d0, r2], d2)
                        } else {
                            (Vec::new(), LeviathanRowDesc::leaf())
                        }
                    } else {
                        (Vec::new(), LeviathanRowDesc::leaf())
                    }
                } else if let Some((r_exp, _)) = q0.sample_categorical_excluding(
                    d0,
                    uniform_open01(cfg.seed, 0, LEV_SALT_DRAFT2),
                ) {
                    let d2 = LeviathanRowDesc::from_reverse_slack_two_branch(d0, r_exp, &q0);
                    if d2.num_children == 3 {
                        (vec![d0, r_exp], d2)
                    } else {
                        (Vec::new(), LeviathanRowDesc::leaf())
                    }
                } else {
                    (Vec::new(), LeviathanRowDesc::leaf())
                }
            } else if let Some((r_exp, _)) = q0.sample_categorical_excluding(
                d0,
                uniform_open01(cfg.seed, 0, LEV_SALT_DRAFT2),
            ) {
                let d2 = LeviathanRowDesc::from_reverse_slack_two_branch(d0, r_exp, &q0);
                if d2.num_children == 3 {
                    (vec![d0, r_exp], d2)
                } else {
                    (Vec::new(), LeviathanRowDesc::leaf())
                }
            } else {
                (Vec::new(), LeviathanRowDesc::leaf())
            };

            if branches.len() >= 2 {
                let tree_w_cap = tuning.max_tree_w.min(prep_w).min(16);
                if tuning.hop2_thresh > 0.0 && max_q0_tgt < tuning.hop2_thresh {
                    let fork_b = tuning.hop2_b.clamp(3, 8);
                    let fork_outs = engine.draft_dflash2_slot_conditioned_fork(
                        seq_id,
                        anchor,
                        &branches,
                        fork_b,
                    )?;
                    let df = engine
                        .dflash2()
                        .ok_or_else(|| anyhow::anyhow!("DFlash 2 drafter not attached"))?;
                    let (plan, descs) = pack_hop2_tree_from_fn(
                        anchor,
                        &branches,
                        root_desc,
                        fork_b,
                        tree_w_cap,
                        cfg.seed,
                        |s, t, prev| {
                            let sc = df.score_candidates_given_prev(&fork_outs[s], t, prev);
                            NucleusDist::from_candidates(&fork_outs[s].cand_ids[t], &sc, draft_temp_deep, draft_top_p)
                        },
                    );
                    return Ok((plan, descs));
                } else {
                    // Zero-extra-pass 2/3-branch Reverse-Slack selector tree (0.00 ms extra draft!)
                    let df = engine
                        .dflash2()
                        .ok_or_else(|| anyhow::anyhow!("DFlash 2 drafter not attached"))?;
                    let (plan, descs) = pack_hop2_tree_from_fn(
                        anchor,
                        &branches,
                        root_desc,
                        b,
                        tree_w_cap,
                        cfg.seed,
                        |_s, t, prev| {
                            let sc = df.score_candidates_given_prev(&draft_out, t, prev);
                            NucleusDist::from_candidates(&draft_out.cand_ids[t], &sc, draft_temp_deep, draft_top_p)
                        },
                    );
                    return Ok((plan, descs));
                }
            }
        }
    }

    let df = engine
        .dflash2()
        .ok_or_else(|| anyhow::anyhow!("DFlash 2 drafter not attached"))?;

    if tuning.dinkelbach {
        if let Some(sketch) = engine.moe_set_cover_sketch() {
            return Ok(pack_dinkelbach_moe_tree_from_fn(
                anchor,
                b,
                cfg,
                tuning.max_tree_w.min(prep_w),
                ema_lambda_tok_per_us,
                tuning.dk_c_base_us,
                tuning.dk_c_exp_us,
                sketch,
                |i, prev_tok| {
                    let scores = df.score_candidates_given_prev(&draft_out, i, prev_tok);
                    NucleusDist::from_candidates(&draft_out.cand_ids[i], &scores, draft_temp, draft_top_p)
                },
            ));
        }
    }

    let ffbs_beta = if tuning.use_ffbs {
        let n_steps = b.saturating_sub(1).min(draft_out.cand_ids.len());
        let mut step_temps = Vec::with_capacity(n_steps);
        for i in 0..n_steps {
            step_temps.push(if i == 0 { draft_temp } else { draft_temp_deep });
        }
        Some(df.compute_trellis_ffbs_beta(&draft_out, &step_temps))
    } else {
        None
    };
    let use_target_trunc = (temp_scale - 1.0).abs() > 0.05 || (temp_scale_deep - 1.0).abs() > 0.05;
    let target_temp = cfg.temperature.max(1e-4);
    let target_top_p = cfg.top_p.clamp(0.05, 1.0);

    Ok(pack_leviathan_tree_from_fn_ex(
        anchor,
        base_pos,
        b,
        cfg,
        tuning.p_min_opt,
        tuning.p_branch_opt,
        tree_h_thresh,
        tuning.alt_p_min,
        tuning.multi_split,
        tuning.max_tree_w.min(prep_w),
        tuning.rev_slack_ot,
        tuning.rs_cont_cap,
        |i, prev_tok| {
            let step_temp = if i == 0 { draft_temp } else { draft_temp_deep };
            let raw_scores = df.score_candidates_given_prev(&draft_out, i, prev_tok);
            let q = if let Some(ref beta) = ffbs_beta {
                let mut eff = raw_scores;
                for c in 0..16 {
                    eff[c] += beta[i + 1][c] * step_temp;
                }
                NucleusDist::from_candidates(&draft_out.cand_ids[i], &eff, step_temp, draft_top_p)
            } else {
                NucleusDist::from_candidates(&draft_out.cand_ids[i], &raw_scores, step_temp, draft_top_p)
            };
            let q_trunc = if use_target_trunc {
                Some(NucleusDist::from_candidates(
                    &draft_out.cand_ids[i],
                    &raw_scores,
                    target_temp,
                    target_top_p,
                ))
            } else {
                None
            };
            (q, q_trunc)
        },
    ))
}

fn step_single_stream(
    engine: &mut Inkling2Engine,
    st: &mut ActiveDecode,
    has_dflash: bool,
) -> Result<Option<&'static str>> {
    let rem = st.req.max_tokens.saturating_sub(st.emitted);
    let ctx_left = engine.max_seq_len().saturating_sub(st.seq_len);
    if rem == 0 || ctx_left == 0 {
        return Ok(Some("length"));
    }

    if !has_dflash || rem == 1 || ctx_left < 2 {
        engine.radix_prepare_for_decode(st.seq_id, 1)?;
        let tok = st.pending_token;
        let next = engine.decode_step_w1_sampled(tok, st.req.sample_cfg, has_dflash)?;
        engine.radix_record_committed_tokens(st.seq_id, &[tok])?;
        st.pld.observe(&[tok]);
        if let Some(ref mut sam) = st.sam {
            sam.observe(&[tok]);
        }
        st.seq_len += 1;
        if is_eos_token(next) {
            return Ok(Some("stop"));
        }
        if !emit_decode_event(st, StreamEvent::Token(next)) {
            return Ok(Some("error"));
        }
        st.emitted += 1;
        st.pending_token = next;
        if st.emitted >= st.req.max_tokens || st.seq_len >= engine.max_seq_len() {
            return Ok(Some("length"));
        }
        return Ok(None);
    }

    // 0. Ultra-Wide Copy-Spec (W = 64 -> 512 -> 2048 + CET) when armed on verbatim edit/rewrite!
    if let Some(ref mut cs) = st.copy_spec {
        let wide_budget = rem.min(ctx_left);
        if let Some(prop) = cs.propose_wide(st.pending_token, wide_budget) {
            if prop.tokens.len() >= 16 && prop.tokens.len() <= ctx_left {
                let w = prop.tokens.len();
                let is_greedy_wide =
                    !st.req.sample_cfg.temperature.is_finite() || st.req.sample_cfg.temperature <= 1e-6;
                let t_wide0 = std::time::Instant::now();
                engine.radix_prepare_for_decode(st.seq_id, w)?;
                let (accepted, bonus) = if is_greedy_wide {
                    engine.verify_wide_copy_spec(&prop.tokens)?
                } else {
                    let rseed = leviathan_round_seed(st.req.sample_cfg.seed, st.steps as u64);
                    engine.verify_wide_copy_spec_sampled(&prop.tokens, st.req.sample_cfg, rseed)?
                };
                engine.radix_record_committed_tokens(st.seq_id, &prop.tokens[..accepted])?;
                st.pld.observe(&prop.tokens[..accepted]);
                if let Some(ref mut sam) = st.sam {
                    sam.observe(&prop.tokens[..accepted]);
                }
                st.seq_len += accepted;
                st.steps += 1;
                st.verify_ms += t_wide0.elapsed().as_secs_f64() * 1000.0;

                // Emit newly accepted draft tokens `prop.tokens[1..accepted]`
                for &tok in &prop.tokens[1..accepted] {
                    if is_eos_token(tok) {
                        return Ok(Some("stop"));
                    }
                    if !try_emit_event(&st.tx, StreamEvent::Token(tok)) {
                        st.dropped = true;
                        return Ok(Some("error"));
                    }
                    st.emitted += 1;
                    if st.emitted >= st.req.max_tokens {
                        return Ok(Some("length"));
                    }
                }
                if is_eos_token(bonus) {
                    return Ok(Some("stop"));
                }
                if !try_emit_event(&st.tx, StreamEvent::Token(bonus)) {
                    st.dropped = true;
                    return Ok(Some("error"));
                }
                st.emitted += 1;
                st.pending_token = bonus;
                cs.report_wide_result(&prop, accepted, bonus);
                if st.emitted >= st.req.max_tokens || st.seq_len >= engine.max_seq_len() {
                    return Ok(Some("length"));
                }
                return Ok(None);
            }
        }
    }

    // CUDA-graphed `W = 8..16` DFlash 2 greedy OR Coupled GPU BlockVerify / Leviathan / Gumbel-Max!
    let tuning = runtime_tuning();
    let is_greedy = !st.req.sample_cfg.temperature.is_finite() || st.req.sample_cfg.temperature <= 1e-6;
    let b_cfg = if is_greedy { tuning.greedy_draft_b } else { tuning.draft_b };
    let b = b_cfg.min(rem).min(ctx_left).max(2);
    if is_greedy {
        let greedy_p_min = tuning.greedy_p_min;
        let pld_max = 11usize.min(rem.saturating_sub(1)).min(ctx_left.saturating_sub(1));
        let sam_lookup: Option<(usize, Vec<u32>)> = if !tuning.disable_copyspec {
            st.sam
                .as_ref()
                .and_then(|s| s.lookup(st.pending_token, 4, pld_max.max(b - 1)))
                .map(|(ml, sl)| (ml, sl.to_vec()))
        } else {
            None
        };
        let pld_cand: Option<Vec<u32>> = if let Some((ml, ref c)) = sam_lookup {
            if ml >= 4 && c.len() >= 7 {
                Some(c.clone())
            } else if !tuning.disable_copyspec && pld_max >= 7 {
                st.pld.lookup_continuation(st.pending_token, pld_max, 7)
            } else {
                None
            }
        } else if !tuning.disable_copyspec && pld_max >= 7 {
            st.pld.lookup_continuation(st.pending_token, pld_max, 7)
        } else {
            None
        };
        engine.set_dflash2_allow_shortlist(st.shortlist_ok);
        let t0 = std::time::Instant::now();
        let (mut draft, used_pld_bypass): (Vec<u32>, bool) = if st.pld_streak >= 1
            && pld_cand.as_ref().is_some_and(|c| c.len() >= 7)
        {
            // Zero-draft-cost verified online PLD/SAM fast path (skips DFlash 2 completely!)
            // Stay inside the already-warm W=8 graph on streak=1; expand to W=12 only on streak>=2!
            let c = pld_cand.as_ref().unwrap();
            let w_pld = if st.pld_streak >= 2 && c.len() >= 11 && rem >= 12 && ctx_left >= 12 {
                12usize
            } else {
                8usize
            };
            engine.radix_prepare_for_decode(st.seq_id, w_pld)?;
            let mut toks = Vec::with_capacity(w_pld);
            toks.push(st.pending_token);
            toks.extend_from_slice(&c[..(w_pld - 1)]);
            (toks, true)
        } else {
            engine.radix_prepare_for_decode(st.seq_id, b)?;
            let toks: Vec<u32> = if let Some(gpm) = greedy_p_min {
                let out = engine.draft_dflash2_slot_block(st.seq_id, st.pending_token, b)?;
                let df = engine
                    .dflash2()
                    .ok_or_else(|| anyhow::anyhow!("DFlash 2 drafter not attached"))?;
                let mut toks = Vec::with_capacity(b);
                toks.push(st.pending_token);
                let mut prev = st.pending_token;
                let mut cum_p = 1.0f32;
                for i in 0..(b - 1) {
                    let scores = df.score_candidates_given_prev(&out, i, prev);
                    let mut max_s = f32::NEG_INFINITY;
                    let mut best_j = 0usize;
                    for (j, &s) in scores.iter().enumerate() {
                        if s > max_s {
                            max_s = s;
                            best_j = j;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for &s in &scores {
                        sum_e += (s - max_s).exp();
                    }
                    let p_best = 1.0f32 / sum_e.max(1e-9);
                    let tok = out.cand_ids[i][best_j];
                    toks.push(tok);
                    prev = tok;
                    cum_p *= p_best;
                    if toks.len() >= 2 && cum_p < gpm {
                        break;
                    }
                }
                toks
            } else {
                engine.draft_dflash2_slot_greedy(st.seq_id, st.pending_token, b)?
            };
            (toks, false)
        };
        // Wave 8D-B: Greedy SAM divergence splice (ZERO extra Target slots!):
        // - If L >= 6 exact suffix match: override diverging suffix in-place (rescues rare IDs outside shortlist!)
        // - If 4 <= L < 6 and depth-0 diverges: test BOTH DFlash 2 chain AND SAM token in same W-slot tree!
        let mut greedy_tree: Option<SpecTreePlan> = None;
        if !used_pld_bypass {
            if let Some((ml, ref sc)) = sam_lookup {
                let cmp_len = (draft.len() - 1).min(sc.len());
                if ml >= 6 && cmp_len >= 1 {
                    if let Some(div) = (0..cmp_len).find(|&k| draft[1 + k] != sc[k]) {
                        for k in div..cmp_len {
                            draft[1 + k] = sc[k];
                        }
                    }
                } else if ml >= 4 && cmp_len >= 1 && draft[1] != sc[0] && draft.len() >= 4 {
                    // Replace lowest-value tail token `draft[b-1]` with SAM depth-0 sibling -> SAME W!
                    let primary_len = draft.len() - 1;
                    let mut n_tok = Vec::with_capacity(draft.len());
                    let mut n_par = Vec::with_capacity(draft.len());
                    for i in 0..primary_len {
                        n_tok.push(draft[i]);
                        n_par.push(if i == 0 { -1 } else { (i - 1) as i32 });
                    }
                    n_tok.push(sc[0]);
                    n_par.push(0i32);
                    greedy_tree = Some(SpecTreePlan::from_nodes(n_tok, n_par));
                }
            }
        }
        let t1 = std::time::Instant::now();
        let (acc_slots, commit_toks, finish_reason, next_tok, t2) = if let Some(ref gtree) = greedy_tree {
            let slots = slots_from_tree(gtree, st.seq_len);
            let preds = engine.verify_spec_batch_greedy(&slots, Some(&gtree.tree_mask))?;
            let t2 = std::time::Instant::now();
            let mut acc_slots = vec![0usize];
            let mut ctoks = vec![gtree.tokens[0]];
            let mut cur = 0usize;
            let mut finish: Option<&'static str> = None;
            let next_t;
            loop {
                let pred = preds[cur];
                if let Some(&ch) = gtree.children[cur].iter().find(|&&c| gtree.tokens[c] == pred) {
                    let tok = gtree.tokens[ch];
                    if is_eos_token(tok) {
                        finish = Some("stop");
                        next_t = tok;
                        break;
                    }
                    if !emit_decode_event(st, StreamEvent::Token(tok)) {
                        finish = Some("error");
                        next_t = tok;
                        break;
                    }
                    st.emitted += 1;
                    acc_slots.push(ch);
                    ctoks.push(tok);
                    cur = ch;
                    if st.emitted >= st.req.max_tokens {
                        finish = Some("length");
                        next_t = preds[ch];
                        break;
                    }
                } else {
                    if is_eos_token(pred) {
                        finish = Some("stop");
                    } else if !emit_decode_event(st, StreamEvent::Token(pred)) {
                        finish = Some("error");
                    } else {
                        st.emitted += 1;
                        if st.emitted >= st.req.max_tokens {
                            finish = Some("length");
                        }
                    }
                    next_t = pred;
                    break;
                }
            }
            (acc_slots, ctoks, finish, next_t, t2)
        } else {
            let w_eff = draft.len();
            let anc = build_linear_ancestors(w_eff, st.seq_len);
            let slots: Vec<TokenSlotDesc> = draft
                .iter()
                .enumerate()
                .map(|(i, &tok)| TokenSlotDesc {
                    token_id: tok,
                    position: (st.seq_len + i) as i32,
                    anc1: anc[i * 3],
                    anc2: anc[i * 3 + 1],
                    anc3: anc[i * 3 + 2],
                    stream_id: 0,
                    parent_slot: if i == 0 { -1 } else { (i - 1) as i32 },
                    pass: 0,
                })
                .collect();
            let preds = engine.verify_spec_batch_greedy(&slots, None)?;
            let t2 = std::time::Instant::now();
            let (accepted_len, finish_reason, next_tok) = apply_spec_acceptance(st, &draft, &preds);
            let acc_slots: Vec<usize> = (0..accepted_len).collect();
            let ctoks = draft[..accepted_len].to_vec();
            (acc_slots, ctoks, finish_reason, next_tok, t2)
        };
        let accepted_len = acc_slots.len();
        engine.commit_spec_accepted(&acc_slots, true)?;
        engine.radix_record_committed_tokens(st.seq_id, &commit_toks)?;
        st.pld.observe(&commit_toks);
        if let Some(ref mut sam) = st.sam {
            sam.observe(&commit_toks);
        }
        if used_pld_bypass {
            if accepted_len >= 6 {
                st.pld_streak = st.pld_streak.saturating_add(1);
            } else {
                st.pld_streak = 0;
            }
        } else if let Some(ref c) = pld_cand {
            // Promote to zero-draft PLD streak if committed tokens confirmed >= 5 matching PLD tokens!
            let confirmed = commit_toks[1..]
                .iter()
                .zip(c.iter())
                .take_while(|(a, b)| a == b)
                .count();
            if confirmed >= 5 {
                st.pld_streak = 1;
            } else {
                st.pld_streak = 0;
            }
        } else {
            st.pld_streak = 0;
        }
        let t3 = std::time::Instant::now();
        st.steps += 1;
        st.draft_ms += (t1 - t0).as_secs_f64() * 1000.0;
        st.verify_ms += (t2 - t1).as_secs_f64() * 1000.0;
        st.commit_ms += (t3 - t2).as_secs_f64() * 1000.0;
        st.seq_len += accepted_len;
        st.pending_token = next_tok;
        if st.shortlist_ok && !engine.dflash2_tokens_in_shortlist(&[next_tok]) {
            st.shortlist_ok = false;
        }
        if let Some(ref mut cs) = st.copy_spec {
            if accepted_len > 1 {
                cs.observe_committed_tokens(&commit_toks[1..]);
            }
            if finish_reason.is_none() {
                cs.observe_committed_tokens(&[next_tok]);
            }
        }
        return Ok(finish_reason);
    }

    // Sampled (`T > 0`): Exact Leviathan Optimal-Coupling (default, per-round independent RNG!)
    // or Coupled GPU Gumbel-Max CRN — both accelerated by TC Q-Pack Split-K Tree Attention!
    let tree_h_thresh = if ctx_left >= 16 {
        tuning.tree_h_thresh
    } else {
        None
    };
    let use_lev = use_leviathan_sampling();
    let pld_max = 11usize.min(rem.saturating_sub(1)).min(ctx_left.saturating_sub(1));
    let pld_cand = if use_lev && !tuning.disable_copyspec && pld_max >= 7 {
        st.pld.lookup_continuation(st.pending_token, pld_max, 7)
    } else {
        None
    };
    let use_pld_sampled = use_lev && st.pld_streak >= 1 && pld_cand.as_ref().is_some_and(|c| c.len() >= 7);
    let prep_w = if use_pld_sampled {
        if pld_cand.as_ref().unwrap().len() >= 11 && rem >= 12 && ctx_left >= 12 {
            12usize
        } else {
            8usize
        }
    } else if (tree_h_thresh.is_some()
        || tuning.p_branch_opt.is_some()
        || tuning.hop2_thresh > 0.0
        || tuning.rs3_thresh > 0.0
        || tuning.p10_tree_mode != 0
        || tuning.dinkelbach)
        && ctx_left >= 16
    {
        16usize
    } else {
        b
    };
    let round_cfg = if use_lev {
        SampleConfig {
            seed: leviathan_round_seed(st.req.sample_cfg.seed, st.steps as u64),
            ..st.req.sample_cfg
        }
    } else {
        st.req.sample_cfg
    };
    engine.set_dflash2_allow_shortlist(st.shortlist_ok);
    let sam_hint_opt = if use_lev && !use_pld_sampled && !tuning.disable_copyspec {
        let min_l = tuning.sam_min_len;
        st.sam
            .as_ref()
            .and_then(|s| s.lookup(st.pending_token, min_l, 4))
            .map(|(ml, sl)| (ml, sl.to_vec()))
    } else {
        None
    };
    // P10-1: Unified Recursive TreeBlockVerify (`0.0000` TVD) supports BOTH linear chains AND
    // arbitrary branching trees (without-replacement, Reverse-Slack 2/3-branch, Hop-2, SAM graft)!
    // Every round uses the exact same TreeBlockVerify verifier (QA-1 pre-draw invariant always holds!).
    let tree_policy_on = tuning.p_branch_opt.is_some()
        || tree_h_thresh.is_some()
        || tuning.dinkelbach
        || tuning.hop2_thresh > 0.0
        || tuning.rs3_thresh > 0.0
        || tuning.p10_tree_mode != 0;
    let use_block_verify_round = use_lev && tuning.use_block_verify;
    let use_tree_bv_kernel = tree_policy_on || sam_hint_opt.is_some();

    let t0 = std::time::Instant::now();
    engine.radix_prepare_for_decode(st.seq_id, prep_w)?;
    let (plan, lev_descs_opt) = if use_pld_sampled {
        // 100% lossless exact point-mass proposal `q = delta_{s_d}` (0.00 ms draft!)
        // Decision depends strictly on prior rounds' committed streak `st.pld_streak`!
        let c = pld_cand.as_ref().unwrap();
        let mut toks = Vec::with_capacity(prep_w);
        toks.push(st.pending_token);
        toks.extend_from_slice(&c[..(prep_w - 1)]);
        let mut descs = Vec::with_capacity(prep_w);
        for &ch in &toks[1..] {
            descs.push(LeviathanRowDesc::from_point_mass(ch));
        }
        descs.push(LeviathanRowDesc::leaf());
        (SpecTreePlan::linear(&toks), Some(descs))
    } else if use_lev {
        let sam_hint = sam_hint_opt.as_ref().map(|(ml, v)| (*ml, v.as_slice()));
        let (p, d) = build_leviathan_plan(
            engine,
            st.seq_id,
            st.pending_token,
            st.seq_len,
            b,
            prep_w,
            round_cfg,
            tree_h_thresh,
            sam_hint,
            st.ema_lambda_tok_per_us,
            use_block_verify_round,
        )?;
        (p, Some(d))
    } else {
        let p = build_coupled_gumbel_plan(
            engine,
            st.seq_id,
            st.pending_token,
            st.seq_len,
            b,
            st.req.sample_cfg,
            tree_h_thresh,
        )?;
        (p, None)
    };
    let t1 = std::time::Instant::now();
    let slots = slots_from_tree(&plan, st.seq_len);
    let is_linear = plan
        .parent_slots
        .iter()
        .enumerate()
        .all(|(i, &p)| p == (i as i32) - 1);
    let tmask_opt = if is_linear {
        None
    } else {
        Some(plan.tree_mask.as_slice())
    };
    let (acc_slots, emitted, bonus) = if let Some(descs) = lev_descs_opt {
        if use_block_verify_round && slots.len() >= 2 {
            if use_tree_bv_kernel || !is_linear {
                engine.verify_spec_batch_tree_block_verify_gpu(
                    &plan,
                    &slots,
                    &descs,
                    tmask_opt,
                    round_cfg,
                )?
            } else {
                let (acc_len, bonus_tok) =
                    engine.verify_spec_batch_block_verify_gpu(&slots, &descs, round_cfg)?;
                anyhow::ensure!(
                    plan.tokens.len() == slots.len() && acc_len < plan.tokens.len(),
                    "BlockVerify returned invalid acc_len={acc_len} for plan_len={} slots={}",
                    plan.tokens.len(),
                    slots.len()
                );
                let acc_slots: Vec<usize> = (0..=acc_len).collect();
                let emitted: Vec<u32> = plan.tokens[1..=acc_len].to_vec();
                (acc_slots, emitted, bonus_tok)
            }
        } else {
            let packed =
                engine.verify_spec_batch_leviathan_gpu(&slots, &descs, tmask_opt, round_cfg)?;
            plan.verify_leviathan_from_packed(&packed)
        }
    } else {
        let winners = engine.verify_spec_batch_gumbel_gpu(&slots, tmask_opt, st.req.sample_cfg)?;
        plan.verify_gumbel_from_winners(&winners)
    };
    let t2 = std::time::Instant::now();

    let mut commit_slots = vec![0usize];
    let mut commit_toks = vec![plan.tokens[0]];
    let mut finish_reason: Option<&'static str> = None;
    let mut next_tok = bonus;

    for (&slot_idx, &tok) in acc_slots[1..].iter().zip(emitted.iter()) {
        if is_eos_token(tok) {
            finish_reason = Some("stop");
            next_tok = tok;
            break;
        }
        if !emit_decode_event(st, StreamEvent::Token(tok)) {
            finish_reason = Some("error");
            next_tok = tok;
            break;
        }
        st.emitted += 1;
        commit_slots.push(slot_idx);
        commit_toks.push(tok);
        if st.emitted >= st.req.max_tokens {
            finish_reason = Some("length");
            next_tok = tok;
            break;
        }
    }

    if finish_reason.is_none() {
        if is_eos_token(bonus) {
            finish_reason = Some("stop");
        } else if !emit_decode_event(st, StreamEvent::Token(bonus)) {
            finish_reason = Some("error");
        } else {
            st.emitted += 1;
            if st.emitted >= st.req.max_tokens {
                finish_reason = Some("length");
            }
        }
    }

    engine.commit_spec_accepted(&commit_slots, true)?;
    engine.radix_record_committed_tokens(st.seq_id, &commit_toks)?;
    st.pld.observe(&commit_toks);
    if let Some(ref mut sam) = st.sam {
        sam.observe(&commit_toks);
    }
    if use_pld_sampled {
        if commit_toks.len() >= 5 {
            st.pld_streak = st.pld_streak.saturating_add(1);
        } else {
            st.pld_streak = 0;
        }
    } else if let Some(ref c) = pld_cand {
        let confirmed = commit_toks[1..]
            .iter()
            .zip(c.iter())
            .take_while(|(a, b)| a == b)
            .count();
        st.pld_streak = usize::from(confirmed >= 5);
    } else {
        st.pld_streak = 0;
    }
    let t3 = std::time::Instant::now();
    st.steps += 1;
    st.sum_w += slots.len();
    if !is_linear {
        st.tree_steps += 1;
        if commit_slots.iter().enumerate().any(|(i, &s)| i != s) {
            st.alt_wins += 1;
        }
    }
    let step_draft_ms = (t1 - t0).as_secs_f64() * 1000.0;
    let step_verify_ms = (t2 - t1).as_secs_f64() * 1000.0;
    let step_commit_ms = (t3 - t2).as_secs_f64() * 1000.0;
    st.draft_ms += step_draft_ms;
    st.verify_ms += step_verify_ms;
    st.commit_ms += step_commit_ms;
    let round_us = ((step_draft_ms + step_verify_ms + step_commit_ms) * 1000.0).max(500.0) as f32;
    let obs_rate = (commit_slots.len() as f32) / round_us;
    st.ema_lambda_tok_per_us = (0.85 * st.ema_lambda_tok_per_us + 0.15 * obs_rate).clamp(0.00015, 0.0020);
    st.seq_len += commit_slots.len();
    st.pending_token = next_tok;
    if st.shortlist_ok && !engine.dflash2_tokens_in_shortlist(&[next_tok]) {
        st.shortlist_ok = false;
    }
    if let Some(ref mut cs) = st.copy_spec {
        if commit_toks.len() > 1 {
            cs.observe_committed_tokens(&commit_toks[1..]);
        }
        if finish_reason.is_none() {
            cs.observe_committed_tokens(&[next_tok]);
        }
    }
    Ok(finish_reason)
}

fn step_multi_stream_tma(
    engine: &mut Inkling2Engine,
    active: &mut [ActiveDecode],
    chunk: &[usize],
    b_size: usize,
    per_stream_b: &[usize],
) -> Result<Vec<(usize, &'static str)>> {
    let t0 = std::time::Instant::now();
    // Park any resident sequence BEFORE drafting so DFlash 2 per-slot KV loads never overwrite resident state!
    engine.park_resident_sequence()?;

    let mut cfgs: Vec<SampleConfig> = Vec::with_capacity(chunk.len());
    let mut any_sampled = false;
    let use_lev_global = use_leviathan_sampling();
    for &idx in chunk {
        let mut cfg = active[idx].req.sample_cfg;
        if cfg.temperature > 1e-6 {
            any_sampled = true;
            if use_lev_global {
                cfg.seed = leviathan_round_seed(cfg.seed, active[idx].steps as u64);
            }
        }
        cfgs.push(cfg);
    }

    let use_lev = any_sampled && use_lev_global;
    // Use 103K drafter shortlist whenever >=75% of co-batched streams are shortlist-OK:
    // prevents 1 single rare token on 1/64 streams from adding +3.5 ms/step to all 64 streams,
    // while keeping 100% lossless 0.0000 TVD (target always verifies against full 200K vocab!).
    let shortlist_ok_cnt = chunk.iter().filter(|&&idx| active[idx].shortlist_ok).count();
    let all_shortlist_ok = shortlist_ok_cnt * 4 >= chunk.len() * 3;
    engine.set_dflash2_allow_shortlist(all_shortlist_ok);
    let mut all_lev_descs: Vec<LeviathanRowDesc> = Vec::new();
    // Batched `C = 2..32` CUDA-Graphed DFlash 2 draft (1 weight read for ALL C streams, 0 KV copies!)
    let drafts: Vec<Vec<u32>> = if b_size > 1 && chunk.len() <= 64 {
        let df_items: Vec<(SeqId, u32)> = chunk
            .iter()
            .map(|&idx| (active[idx].seq_id, active[idx].pending_token))
            .collect();
        if !any_sampled {
            let mut ds = engine.draft_dflash2_multi_slot_greedy(&df_items, b_size)?;
            for (d, &bi) in ds.iter_mut().zip(per_stream_b.iter()) {
                d.truncate(bi);
            }
            ds
        } else {
            let t_df_gpu0 = std::time::Instant::now();
            let outs = engine.draft_dflash2_multi_slot_block(&df_items, b_size)?;
            let df_gpu_ms = t_df_gpu0.elapsed().as_secs_f64() * 1000.0;
            let t_df_cpu0 = std::time::Instant::now();
            let df = engine
                .dflash2()
                .ok_or_else(|| anyhow::anyhow!("DFlash 2 drafter not attached"))?;
            let mut ds = Vec::with_capacity(chunk.len());
            for ((&idx, &bi), draft_out) in chunk.iter().zip(per_stream_b.iter()).zip(outs.iter()) {
                let st = &active[idx];
                if st.req.sample_cfg.temperature <= 1e-6 {
                    let b_use = bi.min(draft_out.tokens.len());
                    if use_lev {
                        for i in 0..(b_use - 1) {
                            let mut d = LeviathanRowDesc::leaf();
                            d.num_children = 1;
                            d.child_tok[0] = draft_out.tokens[i + 1];
                            all_lev_descs.push(d);
                        }
                        all_lev_descs.push(LeviathanRowDesc::leaf());
                    }
                    ds.push(draft_out.tokens[..b_use].to_vec());
                    continue;
                }
                let cfg = st.req.sample_cfg;
                let tuning = runtime_tuning();
                let draft_top_p = tuning
                    .draft_top_p_override
                    .unwrap_or(cfg.top_p.clamp(0.05, 1.0));
                let temp_scale = tuning
                    .draft_temp_scale_override
                    .unwrap_or(if cfg.temperature >= 0.75 { 0.65 } else { 1.00 });
                let draft_temp = (cfg.temperature * temp_scale).max(1e-4);
                let mut primary = Vec::with_capacity(bi);
                primary.push(st.pending_token);
                let mut prev_tok = st.pending_token;
                let mut cum_p = 1.0f32;
                for i in 0..(bi - 1) {
                    let scores = df.score_candidates_given_prev(draft_out, i, prev_tok);
                    let q = NucleusDist::from_candidates(
                        &draft_out.cand_ids[i],
                        &scores,
                        draft_temp,
                        draft_top_p,
                    );
                    // Pre-draw confidence trimming (0.0000 TVD): depends strictly on `q` before drawing `x1`.
                    let q_max = q.items.first().map(|&(_, p)| p).unwrap_or(0.0);
                    if tuning.ms_p_min > 0.0 && q_max < tuning.ms_p_min {
                        break;
                    }
                    let tok = if use_lev {
                        let rseed = leviathan_round_seed(cfg.seed, st.steps as u64);
                        let x1 = q.sample_categorical(uniform_open01(
                            rseed,
                            i,
                            LEV_SALT_DRAFT1,
                        ));
                        all_lev_descs.push(LeviathanRowDesc::from_single_child(x1, &q));
                        x1
                    } else {
                        q.sample_gumbel_max(cfg.seed, st.seq_len + i)
                    };
                    primary.push(tok);
                    prev_tok = tok;
                    // Post-commit horizon trimming (0.0000 TVD): `tok` is already unconditionally verified
                    // with `q`; we only decide whether to draft the NEXT position `i + 1`.
                    if tuning.ms_cum_min > 0.0 {
                        cum_p *= q.prob(tok);
                        if cum_p < tuning.ms_cum_min {
                            break;
                        }
                    }
                }
                if use_lev {
                    all_lev_descs.push(LeviathanRowDesc::leaf());
                }
                ds.push(primary);
            }
            if std::env::var("GENESIS_PROFILE_MS").as_deref() == Ok("1") && chunk.len() >= 32 {
                static DF_PROF_ONCE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                if DF_PROF_ONCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                    eprintln!(
                        "[GENESIS_PROFILE_DRAFT C={} B={} shortlist={}] gpu={:.2}ms cpu={:.2}ms total={:.2}ms",
                        chunk.len(),
                        b_size,
                        all_shortlist_ok,
                        df_gpu_ms,
                        t_df_cpu0.elapsed().as_secs_f64() * 1000.0,
                        t_df_gpu0.elapsed().as_secs_f64() * 1000.0,
                    );
                }
            }
            ds
        }
    } else {
        let mut ds = Vec::with_capacity(chunk.len());
        for &idx in chunk {
            ds.push(vec![active[idx].pending_token]);
            if use_lev {
                all_lev_descs.push(LeviathanRowDesc::leaf());
            }
        }
        ds
    };
    let t1 = std::time::Instant::now();

    let items: Vec<(SeqId, &[u32])> = chunk
        .iter()
        .zip(drafts.iter())
        .map(|(&idx, d)| (active[idx].seq_id, d.as_slice()))
        .collect();

    let preds_all = if use_lev {
        engine.verify_multi_stream_tma_leviathan(&items, &cfgs, &all_lev_descs)?
    } else {
        engine.verify_multi_stream_tma(
            &items,
            if any_sampled { Some(cfgs.as_slice()) } else { None },
        )?
    };
    let t2 = std::time::Instant::now();

    let mut done_list = Vec::new();
    // Always append DFlash 2 target taps whenever DFlash is attached (even when b_size == 1,
    // e.g. one stream has 1 remaining token while co-batched peers continue speculative decode!).
    let update_df = engine.has_dflash2();
    let mut commit_items: Vec<(SeqId, &[u32])> = Vec::with_capacity(chunk.len());
    let mut committed_lens: Vec<usize> = Vec::with_capacity(chunk.len());
    for ((&idx, draft), preds) in chunk.iter().zip(drafts.iter()).zip(preds_all.iter()) {
        let st = &mut active[idx];
        let (accepted_len, finish_reason, next_tok) = if use_lev {
            apply_leviathan_linear_acceptance(st, draft, preds)
        } else {
            apply_spec_acceptance(st, draft, preds)
        };
        commit_items.push((st.seq_id, &draft[..accepted_len]));
        committed_lens.push(accepted_len);
        st.seq_len += accepted_len;
        st.pending_token = next_tok;
        if st.shortlist_ok
            && (!engine.dflash2_tokens_in_shortlist(&draft[..accepted_len])
                || !engine.dflash2_tokens_in_shortlist(&[next_tok]))
        {
            st.shortlist_ok = false;
        }
        if let Some(reason) = finish_reason {
            done_list.push((idx, reason));
        }
    }
    engine.commit_multi_stream_batch(&commit_items, update_df)?;
    // E7: Feed successfully committed slices into PLD/SAM indexes so single-stream drain sees exact history!
    for ((&idx, draft), &acc_len) in chunk.iter().zip(drafts.iter()).zip(committed_lens.iter()) {
        let st = &mut active[idx];
        st.pld.observe(&draft[..acc_len]);
        if let Some(ref mut sam) = st.sam {
            sam.observe(&draft[..acc_len]);
        }
        st.pld_streak = 0;
    }
    let t3 = std::time::Instant::now();
    for &idx in chunk {
        active[idx].steps += 1;
        active[idx].draft_ms += (t1 - t0).as_secs_f64() * 1000.0;
        active[idx].verify_ms += (t2 - t1).as_secs_f64() * 1000.0;
        active[idx].commit_ms += (t3 - t2).as_secs_f64() * 1000.0;
    }
    Ok(done_list)
}

#[cfg(test)]
mod tests {
    use super::*;
    use genesis_core::tokenizer::{render_inkling2_chat_prompt, ChatMessage};
    use serde_json::Value;

    #[test]
    fn test_multiturn_tokenization_prefix_cache_exact() {
        let Some(model_dir) = std::env::var_os("GENESIS_MODEL_DIR") else {
            return;
        };
        if !std::path::Path::new(&model_dir).exists() {
            return;
        }
        let tok = InklingTokenizer::from_model_dir(&model_dir).unwrap();
        let chat_cache = Mutex::new(Vec::new());
        let text_cache = Mutex::new(Vec::new());

        let sys_body = "You are a systems engineer. ".repeat(30);
        let mut msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: Some(Value::String(sys_body)),
                name: None,
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
            },
            ChatMessage {
                role: "user".into(),
                content: Some(Value::String("Explain CUDA graphs briefly.".into())),
                name: None,
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
            },
        ];

        for turn in 0..3 {
            if turn > 0 {
                msgs.push(ChatMessage {
                    role: "assistant".into(),
                    content: Some(Value::String(format!("Answer for turn {turn}."))),
                    name: None,
                    reasoning_content: None,
                    tool_calls: None,
                    tool_call_id: None,
                });
                msgs.push(ChatMessage {
                    role: "user".into(),
                    content: Some(Value::String(format!("Follow-up question {turn}?"))),
                    name: None,
                    reasoning_content: None,
                    tool_calls: None,
                    tool_call_id: None,
                });
            }
            let rendered =
                render_inkling2_chat_prompt(&msgs, None, Some(&Value::String("none".into())))
                    .unwrap();
            let got_chat = encode_chat_segments_with_cache(
                &tok,
                &chat_cache,
                &rendered.segments,
                4096,
            )
            .unwrap();
            let exp_chat = tok.encode_chat_prompt(&rendered).unwrap();
            assert_eq!(got_chat, exp_chat, "chat prefix cache mismatch on turn {turn}");

            let got_text =
                encode_text_with_cache(&tok, &text_cache, &rendered.text, 4096).unwrap();
            let exp_text = tok.encode(&rendered.text, false).unwrap();
            assert_eq!(got_text, exp_text, "text prefix cache mismatch on turn {turn}");
        }
        assert!(!chat_cache.lock().unwrap().is_empty());
        assert!(!text_cache.lock().unwrap().is_empty());
    }

    #[test]
    fn test_bounded_prefix_boundary_selection() {
        assert_eq!(select_bounded_boundary_indices(0, 8), Vec::<usize>::new());
        assert_eq!(select_bounded_boundary_indices(5, 8), vec![0, 1, 2, 3, 4]);
        let sel = select_bounded_boundary_indices(1000, 8);
        assert_eq!(sel.len(), 8);
        // Must always preserve the most recent 4 boundaries AND stay strictly ascending!
        assert_eq!(&sel[4..], &[996, 997, 998, 999]);
        for w in sel.windows(2) {
            assert!(w[0] < w[1]);
        }
    }

    #[test]
    fn test_leviathan_tree_packer_unbiased_and_bucket_padded() {
        use genesis_core::spec_decode::leviathan_verify_row_cpu;

        // Adversarial counterexample from Phase 7 audit:
        // Target p0 = (0.5, 0.5) at root, p1 = (0.5, 0.5) at depth 1;
        // Draft q0 = (0.6, 0.4), q1 = (0.9, 0.1) with alt_p_min = 0.30 and bucket snapping!
        // Previously, dropping continuation tok when q1(tok) < 0.30 biased depth-1 output to
        // (0.55, 0.45), and downward bucket snapping silently dropped `x2`!
        let p0 = NucleusDist::from_logits(&[0.0, 0.0], 1.0, 1.0);
        let p1 = NucleusDist::from_logits(&[0.0, 0.0], 1.0, 1.0);
        let q0 = NucleusDist::from_candidates(&[0, 1], &[0.6f32.ln(), 0.4f32.ln()], 1.0, 1.0);
        let q1 = NucleusDist::from_candidates(&[0, 1], &[0.9f32.ln(), 0.1f32.ln()], 1.0, 1.0);

        let trials = 40_000usize;
        let mut counts_pos0 = [0usize; 2];
        let mut counts_pos1_given_x2 = [0usize; 2];
        let mut saw_padded_bucket = false;
        let mut saw_x2_accept = 0usize;

        for t in 0..trials {
            let cfg = SampleConfig {
                temperature: 1.0,
                top_p: 1.0,
                seed: 0x9E37_79B9_7F4A_7C15u64.wrapping_add(t as u64 * 17),
            };
            let (plan, descs) = pack_leviathan_tree_from_fn(
                0,
                10,
                4,
                cfg,
                Some(0.38),
                Some(0.10),
                None,
                0.30,
                false,
                8,
                false,
                1,
                |i, _prev| if i == 0 { q0.clone() } else { q1.clone() },
            );
            assert!(
                (2..=8).contains(&plan.tokens.len()),
                "unexpected tree len {}",
                plan.tokens.len()
            );
            assert_eq!(plan.tokens.len(), descs.len());
            if plan.tokens.len() >= 5 {
                saw_padded_bucket = true;
            }
            let mut packed = Vec::with_capacity(plan.tokens.len());
            for s in 0..plan.tokens.len() {
                let p_row = if plan.depths[s] == 0 { &p0 } else { &p1 };
                packed.push(leviathan_verify_row_cpu(p_row, &descs[s], cfg.seed, 10 + plan.depths[s]));
            }
            let (acc_slots, emitted, bonus) = plan.verify_leviathan_from_packed(&packed);
            // First output token (position 0): emitted[0] if accepted else bonus
            let y0 = if !emitted.is_empty() { emitted[0] } else { bonus };
            counts_pos0[y0 as usize] += 1;

            // Check if root took 2nd branch (`choice == 2`): verify position-1 output is unbiased (0.5, 0.5)!
            if (packed[0] >> 30) == 2 {
                saw_x2_accept += 1;
                let y1 = if emitted.len() >= 2 { emitted[1] } else { bonus };
                counts_pos1_given_x2[y1 as usize] += 1;
            }
            // Dummy padding nodes must NEVER appear in accepted_slots!
            for &slot in &acc_slots[1..] {
                let par = plan.parent_slots[slot] as usize;
                assert!(descs[par].num_children >= 1);
            }
        }

        assert!(saw_padded_bucket, "expected bucket padding to exercise 6/8 bucket");
        assert!(saw_x2_accept > 2_000, "expected plenty of x2 branch hits, got {saw_x2_accept}");
        let f0 = counts_pos0[0] as f64 / trials as f64;
        let f1 = counts_pos1_given_x2[0] as f64 / saw_x2_accept as f64;
        assert!(
            (f0 - 0.5).abs() < 0.015,
            "pos0 biased: got {f0:.4} (expected 0.5000)"
        );
        assert!(
            (f1 - 0.5).abs() < 0.020,
            "pos1 on x2 branch biased: got {f1:.4} (expected 0.5000, old buggy packer gave ~0.55)"
        );
    }

    #[test]
    fn test_leviathan_joint_2_and_3_token_cross_round_unbiased() {
        use genesis_core::spec_decode::leviathan_verify_row_cpu;

        // Exact cross-round cap-equality counterexample from Phase 8 audit:
        // B=4, max_tree_w=4, p_min=0.38, p_branch=0.10.
        // Round 0 root: q0=(A:0.6, B:0.4), p0=(A:0.0, B:1.0) -> ALWAYS emits B at pos 0.
        // Subsequent positions: q=p=(U:0.8, V:0.2) (tokens 2 and 3).
        // Old code reusing `(seed, abs_pos)` across rejected rounds gave P(U | B) = 0.896!
        // With independent per-round `leviathan_round_seed`, exact joint laws MUST hold:
        //   P(y0=B, y1=U) = 0.8000,  P(y0=B, y1=U, y2=U) = 0.6400!
        let q0 = NucleusDist::from_candidates(&[0, 1], &[0.6f32.ln(), 0.4f32.ln()], 1.0, 1.0);
        let p0 = NucleusDist::from_candidates(&[1], &[0.0], 1.0, 1.0);
        let q_uv = NucleusDist::from_candidates(&[2, 3], &[0.8f32.ln(), 0.2f32.ln()], 1.0, 1.0);
        let p_uv = NucleusDist::from_logits(&[-1e9, -1e9, 0.8f32.ln(), 0.2f32.ln()], 1.0, 1.0);

        let trials = 40_000usize;
        let mut cnt_bu = 0usize;
        let mut cnt_buu = 0usize;

        for t in 0..trials {
            let req_seed = 0x1234_5678_9ABC_DEF0u64.wrapping_add(t as u64 * 31);
            let mut emitted_all: Vec<u32> = Vec::with_capacity(4);
            let mut anchor = 0u32;
            let mut pos = 10usize;
            let mut round = 0u64;

            while emitted_all.len() < 3 {
                let rseed = leviathan_round_seed(req_seed, round);
                let rcfg = SampleConfig {
                    temperature: 1.0,
                    top_p: 1.0,
                    seed: rseed,
                };
                let cur_pos = pos;
                let (plan, descs) = pack_leviathan_tree_from_fn(
                    anchor,
                    cur_pos,
                    4,
                    rcfg,
                    Some(0.38),
                    Some(0.10),
                    None,
                    0.30,
                    false,
                    4,
                    false,
                    1,
                    |i, _prev| if cur_pos + i == 10 { q0.clone() } else { q_uv.clone() },
                );
                let mut packed = Vec::with_capacity(plan.tokens.len());
                for s in 0..plan.tokens.len() {
                    let abs_p = cur_pos + plan.depths[s];
                    let p_row = if abs_p == 10 { &p0 } else { &p_uv };
                    packed.push(leviathan_verify_row_cpu(p_row, &descs[s], rseed, abs_p));
                }
                let (acc_slots, em, bonus) = plan.verify_leviathan_from_packed(&packed);
                for &tok in &em {
                    emitted_all.push(tok);
                }
                emitted_all.push(bonus);
                anchor = bonus;
                pos += acc_slots.len();
                round += 1;
            }

            assert_eq!(emitted_all[0], 1, "pos0 must always emit B=1");
            if emitted_all[1] == 2 {
                cnt_bu += 1;
                if emitted_all[2] == 2 {
                    cnt_buu += 1;
                }
            }
        }

        let p_bu = cnt_bu as f64 / trials as f64;
        let p_buu = cnt_buu as f64 / trials as f64;
        assert!(
            (p_bu - 0.80).abs() < 0.012,
            "joint 2-token P(B,U) biased: got {p_bu:.4} (expected 0.8000, old buggy RNG gave 0.8960)"
        );
        assert!(
            (p_buu - 0.64).abs() < 0.015,
            "joint 3-token P(B,U,U) biased: got {p_buu:.4} (expected 0.6400)"
        );
    }

    #[test]
    fn test_leviathan_point_mass_pld_and_shortlist_unbiased() {
        use genesis_core::spec_decode::leviathan_verify_row_cpu;

        // Verify exact marginal p = (0.15, 0.35, 0.25, 0.25) under:
        // (1) point-mass q = delta_1 (exact lossless sampled PLD), and
        // (2) truncated-support shortlist q = (0.5, 0.5, 0.0, 0.0) (tokens 2 & 3 outside shortlist)!
        let target_probs = [0.15f64, 0.35, 0.25, 0.25];
        let p = NucleusDist::from_logits(
            &[0.15f32.ln(), 0.35f32.ln(), 0.25f32.ln(), 0.25f32.ln()],
            1.0,
            1.0,
        );
        let q_short = NucleusDist::from_candidates(&[0, 1], &[0.5f32.ln(), 0.5f32.ln()], 1.0, 1.0);
        let desc_pm = LeviathanRowDesc::from_point_mass(1);

        let trials = 40_000usize;
        let mut cnt_pm = [0usize; 4];
        let mut cnt_sh = [0usize; 4];
        for t in 0..trials {
            let rseed = leviathan_round_seed(0xCAFE_BABEu64, t as u64);
            let out_pm = leviathan_verify_row_cpu(&p, &desc_pm, rseed, 7) & 0x3FFF_FFFF;
            cnt_pm[out_pm as usize] += 1;

            let x1 = q_short.sample_categorical(uniform_open01(rseed, 0, LEV_SALT_DRAFT1));
            let desc_sh = LeviathanRowDesc::from_single_child(x1, &q_short);
            let out_sh = leviathan_verify_row_cpu(&p, &desc_sh, rseed, 7) & 0x3FFF_FFFF;
            cnt_sh[out_sh as usize] += 1;
        }
        let tvd_pm: f64 = 0.5
            * (0..4)
                .map(|i| (cnt_pm[i] as f64 / trials as f64 - target_probs[i]).abs())
                .sum::<f64>();
        let tvd_sh: f64 = 0.5
            * (0..4)
                .map(|i| (cnt_sh[i] as f64 / trials as f64 - target_probs[i]).abs())
                .sum::<f64>();
        assert!(tvd_pm < 0.012, "point-mass PLD TVD too high: {tvd_pm:.5}");
        assert!(tvd_sh < 0.012, "truncated shortlist TVD too high: {tvd_sh:.5}");
    }

    #[test]
    fn test_reverse_slack_ot_multi_split_joint_2token_unbiased() {
        use genesis_core::spec_decode::leviathan_verify_row_cpu;

        // Multi-split Reverse-Slack OT tree: verify BOTH pos0 and conditional pos1 given d0 AND given r
        // match exact target joint distribution p0(y0) * p1(y1 | y0) with zero sibling-leakage bias!
        let q0 = NucleusDist::from_candidates(&[0, 1, 2], &[0.55f32.ln(), 0.25f32.ln(), 0.20f32.ln()], 1.0, 1.0);
        let p0 = NucleusDist::from_logits(&[0.45f32.ln(), 0.35f32.ln(), 0.20f32.ln()], 1.0, 1.0);
        // Position 1 depends on prev_tok: if prev==0 -> p1=(0.6, 0.3, 0.1), else -> p1=(0.2, 0.5, 0.3)
        let q1_a = NucleusDist::from_candidates(&[0, 1, 2], &[0.50f32.ln(), 0.30f32.ln(), 0.20f32.ln()], 1.0, 1.0);
        let p1_a = NucleusDist::from_logits(&[0.60f32.ln(), 0.30f32.ln(), 0.10f32.ln()], 1.0, 1.0);
        let q1_b = NucleusDist::from_candidates(&[0, 1, 2], &[0.35f32.ln(), 0.35f32.ln(), 0.30f32.ln()], 1.0, 1.0);
        let p1_b = NucleusDist::from_logits(&[0.20f32.ln(), 0.50f32.ln(), 0.30f32.ln()], 1.0, 1.0);

        let trials = 60_000usize;
        let mut joint_cnt = [[0usize; 3]; 3];
        let mut saw_rs_node = false;
        let mut saw_branch2 = 0usize;

        for t in 0..trials {
            let req_seed = 0x8D02_BEEFu64.wrapping_add(t as u64 * 41);
            let mut emitted_all: Vec<u32> = Vec::with_capacity(3);
            let mut anchor = 0u32;
            let mut pos = 20usize;
            let mut round = 0u64;

            while emitted_all.len() < 2 {
                let rseed = leviathan_round_seed(req_seed, round);
                let rcfg = SampleConfig { temperature: 1.0, top_p: 1.0, seed: rseed };
                let cur_pos = pos;
                let (plan, descs) = pack_leviathan_tree_from_fn(
                    anchor,
                    cur_pos,
                    6,
                    rcfg,
                    Some(0.20),
                    Some(0.10),
                    None,
                    0.25,
                    true,
                    12,
                    true,
                    2,
                    |i, prev| {
                        if cur_pos + i == 20 {
                            q0.clone()
                        } else if prev == 0 {
                            q1_a.clone()
                        } else {
                            q1_b.clone()
                        }
                    },
                );
                if descs.iter().any(|d| d.num_children == 3) {
                    saw_rs_node = true;
                }
                let mut packed = Vec::with_capacity(plan.tokens.len());
                for s in 0..plan.tokens.len() {
                    let abs_p = cur_pos + plan.depths[s];
                    let p_row = if abs_p == 20 {
                        &p0
                    } else {
                        // parent token at depth 1 is plan.tokens[s] (since s is the node predicting next)
                        if plan.tokens[s] == 0 { &p1_a } else { &p1_b }
                    };
                    packed.push(leviathan_verify_row_cpu(p_row, &descs[s], rseed, abs_p));
                }
                if (packed[0] >> 30) == 2 {
                    saw_branch2 += 1;
                }
                let (acc_slots, em, bonus) = plan.verify_leviathan_from_packed(&packed);
                for &tok in &em {
                    emitted_all.push(tok);
                }
                emitted_all.push(bonus);
                anchor = bonus;
                pos += acc_slots.len();
                round += 1;
            }
            joint_cnt[emitted_all[0] as usize][emitted_all[1] as usize] += 1;
        }

        assert!(saw_rs_node, "expected Reverse-Slack OT node (num_children == 3)");
        assert!(saw_branch2 > 10_000, "expected frequent explorer branch-2 hits, got {saw_branch2}");
        let p0_exp = [0.45f64, 0.35, 0.20];
        let p1_exp = [[0.60f64, 0.30, 0.10], [0.20, 0.50, 0.30], [0.20, 0.50, 0.30]];
        let mut tv_joint = 0.0f64;
        for y0 in 0..3 {
            for y1 in 0..3 {
                let emp = joint_cnt[y0][y1] as f64 / trials as f64;
                let exp = p0_exp[y0] * p1_exp[y0][y1];
                tv_joint += 0.5 * (emp - exp).abs();
            }
        }
        assert!(tv_joint < 0.012, "Reverse-Slack OT multi-split joint 2-token TVD={tv_joint:.5} >= 0.012");
    }

    #[test]
    fn test_dinkelbach_moe_shaper_joint_2token_unbiased_and_filters_flat_tail() {
        use genesis_core::spec_decode::leviathan_verify_row_cpu;
        // Disjoint expert masks for 12 tokens (`12` bits each): tokens 0,1 share 8 experts; tokens 2..11 cold.
        let mut sketch = vec![
            0x0FFF_u128,      // tok 0: experts 0..11
            0x00FF_0F00_u128, // tok 1: overlaps 8..11 + 16..23
        ];
        for k in 2..12u32 {
            sketch.push(0x0FFF_u128 << ((k * 10) % 116));
        }
        // 1. Bimodal code dist -> Dinkelbach ADMITS Reverse-Slack split (num_children == 3)
        let q_bimodal = NucleusDist::from_candidates(&[0, 1, 2], &[0.50f32.ln(), 0.35f32.ln(), 0.15f32.ln()], 1.0, 1.0);
        let cfg = SampleConfig { temperature: 1.0, top_p: 1.0, seed: 0x8D0C_0001 };
        let (plan_bi, descs_bi) = pack_dinkelbach_moe_tree_from_fn(
            0, 6, cfg, 8, 0.00043, 60.0, 28.0, &sketch, |_, _| q_bimodal.clone(),
        );
        assert_eq!(descs_bi[0].num_children, 3, "Dinkelbach should admit bimodal code split");
        assert!(plan_bi.tokens.len() <= 8);

        // 2. Realistic 12-token flat-tail prose dist -> Dinkelbach REJECTS split!
        let flat_ids: Vec<u32> = (0..12).collect();
        let flat_logits: Vec<f32> = [0.18f32, 0.09, 0.09, 0.08, 0.08, 0.08, 0.07, 0.07, 0.07, 0.07, 0.06, 0.06]
            .iter()
            .map(|p| p.ln())
            .collect();
        let q_flat = NucleusDist::from_candidates(&flat_ids, &flat_logits, 1.0, 1.0);
        let (_plan_fl, descs_fl) = pack_dinkelbach_moe_tree_from_fn(
            0, 6, cfg, 8, 0.00043, 60.0, 28.0, &sketch, |_, _| q_flat.clone(),
        );
        assert_eq!(descs_fl[0].num_children, 1, "Dinkelbach should reject flat-tail cold-expert split!");

        // 3. 60,000-trial joint 2-token unbiasedness under Dinkelbach shaper!
        let p0 = NucleusDist::from_candidates(&[0, 1, 2], &[0.45f32.ln(), 0.35f32.ln(), 0.20f32.ln()], 1.0, 1.0);
        let p1_a = NucleusDist::from_candidates(&[0, 1, 2], &[0.60f32.ln(), 0.30f32.ln(), 0.10f32.ln()], 1.0, 1.0);
        let p1_b = NucleusDist::from_candidates(&[0, 1, 2], &[0.20f32.ln(), 0.50f32.ln(), 0.30f32.ln()], 1.0, 1.0);
        let q1_a = NucleusDist::from_candidates(&[0, 1, 2], &[0.55f32.ln(), 0.30f32.ln(), 0.15f32.ln()], 1.0, 1.0);
        let q1_b = NucleusDist::from_candidates(&[0, 1, 2], &[0.25f32.ln(), 0.45f32.ln(), 0.30f32.ln()], 1.0, 1.0);
        let mut joint_cnt = [[0usize; 3]; 3];
        let trials = 60_000usize;
        for tr in 0..trials {
            let mut emitted = Vec::with_capacity(4);
            let mut anchor = 0u32;
            let mut pos = 0usize;
            let mut round = 0u64;
            while emitted.len() < 2 {
                let rseed = leviathan_round_seed(0x8D0C_7777u64 ^ (tr as u64), round);
                let rcfg = SampleConfig { temperature: 1.0, top_p: 1.0, seed: rseed };
                let (plan, descs) = pack_dinkelbach_moe_tree_from_fn(
                    anchor, 4, rcfg, 8, 0.00043, 60.0, 28.0, &sketch,
                    |i, prev| {
                        let d = pos + i;
                        if d == 0 { q_bimodal.clone() } else if prev == 0 { q1_a.clone() } else { q1_b.clone() }
                    },
                );
                let mut packed = Vec::with_capacity(plan.tokens.len());
                for s in 0..plan.tokens.len() {
                    let abs_p = pos + plan.depths[s];
                    let p_row = if abs_p == 0 { &p0 } else if plan.tokens[s] == 0 { &p1_a } else { &p1_b };
                    packed.push(leviathan_verify_row_cpu(p_row, &descs[s], rseed, abs_p));
                }
                let (acc_slots, em, bonus) = plan.verify_leviathan_from_packed(&packed);
                for &tok in &em { emitted.push(tok); }
                emitted.push(bonus);
                anchor = bonus;
                pos += acc_slots.len();
                round += 1;
            }
            joint_cnt[emitted[0] as usize][emitted[1] as usize] += 1;
        }
        let p0_exp = [0.45f64, 0.35, 0.20];
        let p1_exp = [[0.60f64, 0.30, 0.10], [0.20, 0.50, 0.30], [0.20, 0.50, 0.30]];
        let mut tv = 0.0f64;
        for y0 in 0..3 {
            for y1 in 0..3 {
                let emp = joint_cnt[y0][y1] as f64 / trials as f64;
                tv += 0.5 * (emp - p0_exp[y0] * p1_exp[y0][y1]).abs();
            }
        }
        assert!(tv < 0.012, "Dinkelbach MoE shaper joint 2-token TVD={tv:.5} >= 0.012");
    }

    #[test]
    fn test_8e_hop2_and_sam_trees_unbiased_all_shapes() {
        use genesis_core::spec_decode::leviathan_verify_row_cpu;

        let q0 = NucleusDist::from_candidates(&[0, 1, 2], &[0.45f32.ln(), 0.35f32.ln(), 0.20f32.ln()], 1.0, 1.0);
        let q1_a = NucleusDist::from_candidates(&[0, 1, 2], &[0.52f32.ln(), 0.30f32.ln(), 0.18f32.ln()], 1.0, 1.0);
        let q1_b = NucleusDist::from_candidates(&[0, 1, 2], &[0.25f32.ln(), 0.48f32.ln(), 0.27f32.ln()], 1.0, 1.0);
        let p0 = NucleusDist::from_candidates(&[0, 1, 2], &[0.40f32.ln(), 0.38f32.ln(), 0.22f32.ln()], 1.0, 1.0);
        let p1_a = NucleusDist::from_candidates(&[0, 1, 2], &[0.55f32.ln(), 0.30f32.ln(), 0.15f32.ln()], 1.0, 1.0);
        let p1_b = NucleusDist::from_candidates(&[0, 1, 2], &[0.20f32.ln(), 0.50f32.ln(), 0.30f32.ln()], 1.0, 1.0);

        // 1. Structural invariant across ALL (fork_b, tree_w_cap, n_br) shapes including
        //    fork_b=6, tree_w_cap=16, n_br=3 (where 1 + 3*5 == 16 -> zero spare slot!).
        //    Every node must have valid children, valid tree size <= tree_w_cap, and whenever
        //    branch-0 depth-1 chooses deterministic d0_sub without a spare slot, it MUST NOT
        //    install a biased `from_single_child` with child_q[0] < 1.0!
        for &fork_b in &[4usize, 5, 6] {
            for &tree_w_cap in &[8usize, 12, 16] {
                for &n_br in &[2usize, 3] {
                    let seed = 0x8E10_0000u64 ^ ((fork_b as u64) << 16) ^ ((tree_w_cap as u64) << 8) ^ (n_br as u64);
                    let (branches, root_desc) = if n_br == 3 {
                        let (r, _) = q0.sample_categorical_excluding2(0, 1, uniform_open01(seed, 0, LEV_SALT_DRAFT2)).unwrap();
                        (vec![0, 1, r], LeviathanRowDesc::from_reverse_slack_three_branch(0, 1, r, &q0))
                    } else {
                        let (r, _) = q0.sample_categorical_excluding(0, uniform_open01(seed, 0, LEV_SALT_DRAFT2)).unwrap();
                        (vec![0, r], LeviathanRowDesc::from_reverse_slack_two_branch(0, r, &q0))
                    };
                    let (plan, descs) = pack_hop2_tree_from_fn(
                        0,
                        &branches,
                        root_desc,
                        fork_b,
                        tree_w_cap,
                        seed,
                        |s, _t, prev| if s == 0 && prev == 0 { q1_a.clone() } else { q1_b.clone() },
                    );
                    assert!(plan.tokens.len() <= tree_w_cap, "tree exceeded cap: {} > {tree_w_cap}", plan.tokens.len());
                    assert_eq!(plan.tokens.len(), descs.len());
                    // Check exact slot child count matches descriptor mode (slot 0 may also host bucket-padding leaves)
                    for (slot, desc) in descs.iter().enumerate() {
                        let req = match desc.num_children {
                            0 => 0usize,
                            1 => 1usize,
                            2 | 3 => 2usize,
                            4 => 3usize,
                            other => panic!("unexpected num_children={other}"),
                        };
                        if slot == 0 {
                            assert!(
                                plan.children[slot].len() >= req,
                                "root slot has {} children < required {req}",
                                plan.children[slot].len()
                            );
                        } else {
                            assert_eq!(plan.children[slot].len(), req);
                        }
                    }
                }
            }
        }

        // 2. 60,000-trial joint 2-token unbiasedness on BOTH:
        //    (a) Hop-2 tree with `fork_b=6, tree_w_cap=16, n_br=3` (no spare slot) AND `fork_b=4, tree_w_cap=16, n_br=3` (spare slot -> br0 Reverse-Slack split!)
        //    (b) SAM Reverse-Slack tree packer (`sam_ml=6`, `sam_cont=[2, 1, 0]` where `s_sam=2 != q0.argmax_tok=0`)!
        let trials = 60_000usize;
        let p0_exp = [0.40f64, 0.38, 0.22];
        let p1_exp = [[0.55f64, 0.30, 0.15], [0.20, 0.50, 0.30], [0.20, 0.50, 0.30]];

        for &(label, fork_b) in &[("hop2_nospare_b6", 6usize), ("hop2_spare_b4", 4usize)] {
            let mut joint_cnt = [[0usize; 3]; 3];
            for tr in 0..trials {
                let mut emitted = Vec::with_capacity(4);
                let mut anchor = 0u32;
                let mut pos = 0usize;
                let mut round = 0u64;
                while emitted.len() < 2 {
                    let rseed = leviathan_round_seed(0x8E20_CAFEu64 ^ (tr as u64) ^ ((fork_b as u64) << 40), round);
                    let q_root = if pos == 0 { &q0 } else if anchor == 0 { &q1_a } else { &q1_b };
                    let d0 = q_root.items[0].0;
                    let d1 = q_root.items[1].0;
                    let (r_exp, _) = q_root
                        .sample_categorical_excluding2(d0, d1, uniform_open01(rseed, 0, LEV_SALT_DRAFT2))
                        .unwrap();
                    let rdesc = LeviathanRowDesc::from_reverse_slack_three_branch(d0, d1, r_exp, q_root);
                    let branches = vec![d0, d1, r_exp];
                    let (plan, descs) = pack_hop2_tree_from_fn(
                        anchor,
                        &branches,
                        rdesc,
                        fork_b,
                        16,
                        rseed,
                        |_s, _t, prev| if prev == 0 { q1_a.clone() } else { q1_b.clone() },
                    );
                    let mut packed = Vec::with_capacity(plan.tokens.len());
                    for s in 0..plan.tokens.len() {
                        let abs_p = pos + plan.depths[s];
                        let p_row = if abs_p == 0 {
                            &p0
                        } else if plan.tokens[s] == 0 {
                            &p1_a
                        } else {
                            &p1_b
                        };
                        packed.push(leviathan_verify_row_cpu(p_row, &descs[s], rseed, abs_p));
                    }
                    let (acc_slots, em, bonus) = plan.verify_leviathan_from_packed(&packed);
                    for &tok in &em { emitted.push(tok); }
                    emitted.push(bonus);
                    anchor = bonus;
                    pos += acc_slots.len();
                    round += 1;
                }
                joint_cnt[emitted[0] as usize][emitted[1] as usize] += 1;
            }
            let mut tv = 0.0f64;
            for y0 in 0..3 {
                for y1 in 0..3 {
                    let emp = joint_cnt[y0][y1] as f64 / trials as f64;
                    tv += 0.5 * (emp - p0_exp[y0] * p1_exp[y0][y1]).abs();
                }
            }
            assert!(tv < 0.012, "{label} joint 2-token TVD={tv:.5} >= 0.012");
        }

        // SAM Reverse-Slack joint 2-token unbiasedness!
        let mut sam_joint = [[0usize; 3]; 3];
        let sam_cont = [2u32, 1u32, 0u32];
        for tr in 0..trials {
            let mut emitted = Vec::with_capacity(4);
            let mut anchor = 0u32;
            let mut pos = 0usize;
            let mut round = 0u64;
            while emitted.len() < 2 {
                let rseed = leviathan_round_seed(0x8E30_BEEFu64 ^ (tr as u64), round);
                let (plan, descs) = if pos == 0 {
                    pack_sam_reverse_slack_from_fn(
                        anchor,
                        8,
                        8,
                        6,
                        &sam_cont,
                        rseed,
                        None,
                        |i, prev| {
                            if i == 0 { q0.clone() } else if prev == 0 { q1_a.clone() } else { q1_b.clone() }
                        },
                    )
                    .expect("SAM packer should activate when s_sam != q0.argmax_tok")
                } else {
                    let q_cur = if anchor == 0 { &q1_a } else { &q1_b };
                    let x1 = q_cur.sample_categorical(uniform_open01(rseed, 0, LEV_SALT_DRAFT1));
                    (
                        SpecTreePlan::from_nodes(vec![anchor, x1], vec![-1, 0]),
                        vec![LeviathanRowDesc::from_single_child(x1, q_cur), LeviathanRowDesc::leaf()],
                    )
                };
                let mut packed = Vec::with_capacity(plan.tokens.len());
                for s in 0..plan.tokens.len() {
                    let abs_p = pos + plan.depths[s];
                    let p_row = if abs_p == 0 {
                        &p0
                    } else if plan.tokens[s] == 0 {
                        &p1_a
                    } else {
                        &p1_b
                    };
                    packed.push(leviathan_verify_row_cpu(p_row, &descs[s], rseed, abs_p));
                }
                let (acc_slots, em, bonus) = plan.verify_leviathan_from_packed(&packed);
                for &tok in &em { emitted.push(tok); }
                emitted.push(bonus);
                anchor = bonus;
                pos += acc_slots.len();
                round += 1;
            }
            sam_joint[emitted[0] as usize][emitted[1] as usize] += 1;
        }
        let mut tv_sam = 0.0f64;
        for y0 in 0..3 {
            for y1 in 0..3 {
                let emp = sam_joint[y0][y1] as f64 / trials as f64;
                tv_sam += 0.5 * (emp - p0_exp[y0] * p1_exp[y0][y1]).abs();
            }
        }
        assert!(tv_sam < 0.012, "SAM Reverse-Slack joint 2-token TVD={tv_sam:.5} >= 0.012");
    }
}
