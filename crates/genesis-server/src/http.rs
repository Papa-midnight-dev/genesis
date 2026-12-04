//! Clean-sheet Axum OpenAI-compatible HTTP + SSE + Unix Domain Socket server.

use anyhow::{bail, Context, Result};
use axum::extract::{DefaultBodyLimit, State};
use axum::http::header::{HeaderValue, SERVER};
use axum::http::{HeaderMap, StatusCode};
use axum::middleware;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use genesis_core::spec_decode::{is_greedy_temp, SampleConfig};
use genesis_core::tokenizer::{
    encode_qwen4_chat_segments_with_media, parse_qwen4_assistant_response_ids,
    qwen4_normalize_thinking_controls, render_inkling2_chat_prompt, ChatMessage,
    InklingResponseParser, InklingTokenizer, OpenAiToolSpec, Qwen4ChatMessage, Qwen4ChatOptions,
    Qwen4ReasoningEffort, Qwen4Tokenizer, QWEN4_NUM_BASE_TOKENS, QWEN4_TOK_ENDOFTEXT,
    QWEN4_TOK_IMAGE_PAD, QWEN4_TOK_IM_END, QWEN4_TOK_THINK_CLOSE, QWEN4_TOK_THINK_OPEN,
    QWEN4_TOK_TOOL_CALL_CLOSE, QWEN4_TOK_TOOL_CALL_OPEN,
};
use serde_json::{json, Value};
use std::convert::Infallible;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::net::{TcpListener, UnixListener};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use crate::protocol::{
    ChatChoice, ChatChunkChoice, ChatChunkDelta, ChatCompletionChunk, ChatCompletionRequest,
    ChatCompletionResponse, ChatResponseMessage, CompletionChoice, CompletionChunk,
    CompletionChunkChoice, CompletionRequest, CompletionResponse, ModelCard, ModelListResponse,
    PromptTokensDetails, ResponseToolCall, ResponseToolFunction, StreamToolCallDelta, UsageStats,
};
use crate::scheduler::{
    EngineHandle, GenerateRequest, RequestPriority, ServerTokenizer, StreamEvent, SubmitError,
};

static REQ_COUNTER: AtomicU64 = AtomicU64::new(1);
static SEED_COUNTER: AtomicU64 = AtomicU64::new(1);
const MAX_HTTP_BODY_BYTES: usize = 32 * 1024 * 1024; // 32 MiB explicit request body limit
const SSE_CHANNEL_CAPACITY: usize = 4096;
const MAX_STOP_SEQUENCES: usize = 16;
const MAX_STOP_TOTAL_BYTES: usize = 4096;

/// Returns `true` if `host` refers strictly to a loopback bind address (`127.0.0.1`, `::1`, `localhost`).
pub fn is_loopback_host(host: &str) -> bool {
    let trimmed = host.trim().trim_start_matches('[').trim_end_matches(']');
    if trimmed.eq_ignore_ascii_case("localhost") {
        return true;
    }
    trimmed
        .parse::<std::net::IpAddr>()
        .map(|ip| ip.is_loopback())
        .unwrap_or(false)
}

fn validate_stop_sequences(stops: Vec<String>) -> std::result::Result<Vec<String>, String> {
    if stops.len() > MAX_STOP_SEQUENCES {
        return Err(format!(
            "too many stop sequences: {} (max {})",
            stops.len(),
            MAX_STOP_SEQUENCES
        ));
    }
    if stops.iter().any(|s| s.is_empty()) {
        return Err("stop sequences must not be empty strings".to_string());
    }
    let total_bytes: usize = stops.iter().map(|s| s.len()).sum();
    if total_bytes > MAX_STOP_TOTAL_BYTES {
        return Err(format!(
            "total stop sequence length {} bytes exceeds max {} bytes",
            total_bytes, MAX_STOP_TOTAL_BYTES
        ));
    }
    Ok(stops)
}

fn submit_error_response(err: SubmitError) -> Response {
    match err {
        SubmitError::Overloaded => api_error(StatusCode::TOO_MANY_REQUESTS, err.to_string()),
        SubmitError::Stopped => api_error(StatusCode::SERVICE_UNAVAILABLE, err.to_string()),
    }
}

fn next_req_id(prefix: &str) -> String {
    let n = REQ_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}-genesis-{n}")
}

/// Derive a fresh high-entropy 64-bit default seed per request when `req.seed` is omitted.
fn next_default_seed() -> u64 {
    let t = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64;
    let c = SEED_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut z = t
        ^ c.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (std::process::id() as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn validate_sampling_params(
    temperature: Option<f32>,
    top_p: Option<f32>,
) -> std::result::Result<(f32, f32), String> {
    let temp = match temperature {
        None => 0.0f32,
        Some(t) if !t.is_finite() || !(0.0..=10.0).contains(&t) => {
            return Err(format!("invalid temperature: {t} (must be finite in [0.0, 10.0])"));
        }
        Some(t) if is_greedy_temp(t) => 0.0f32,
        Some(t) => t,
    };
    let tp = match top_p {
        None => 0.95f32,
        Some(p) if !p.is_finite() || !(0.01..=1.0).contains(&p) => {
            return Err(format!("invalid top_p: {p} (must be finite in [0.01, 1.0])"));
        }
        Some(p) => p,
    };
    Ok((temp, tp))
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn resolve_priority(explicit: Option<&str>, prompt_len: usize, threshold: usize) -> RequestPriority {
    match explicit.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("voice" | "high" | "realtime" | "interactive") => RequestPriority::Voice,
        Some("normal" | "low" | "background" | "batch") => RequestPriority::Normal,
        _ => {
            if prompt_len <= threshold {
                RequestPriority::Voice
            } else {
                RequestPriority::Normal
            }
        }
    }
}

fn api_error(status: StatusCode, msg: impl Into<String>) -> Response {
    let body = json!({
        "error": {
            "message": msg.into(),
            "type": "invalid_request_error",
            "code": status.as_u16()
        }
    });
    (status, Json(body)).into_response()
}

/// Windowed `O(1)` UTF-8-safe BPE token decoder supporting both `InklingTokenizer` and `Qwen4Tokenizer`.
/// Holds back incomplete multi-byte UTF-8 sequences across SSE chunks and flushes `U+FFFD` on EOF.
enum IncrementalDecoder {
    Inkling {
        tokenizer: Arc<InklingTokenizer>,
        buf_ids: Vec<u32>,
        emitted_bytes: usize,
    },
    Qwen4 {
        tokenizer: Arc<Qwen4Tokenizer>,
        pending_bytes: Vec<u8>,
    },
}

impl IncrementalDecoder {
    fn new(tokenizer: ServerTokenizer) -> Self {
        match tokenizer {
            ServerTokenizer::Inkling(t) => Self::Inkling {
                tokenizer: t,
                buf_ids: Vec::with_capacity(16),
                emitted_bytes: 0,
            },
            ServerTokenizer::Qwen4(t) => Self::Qwen4 {
                tokenizer: t,
                pending_bytes: Vec::with_capacity(32),
            },
        }
    }

    fn flush(&mut self) -> String {
        match self {
            Self::Inkling {
                tokenizer,
                buf_ids,
                emitted_bytes,
            } => {
                if buf_ids.is_empty() {
                    return String::new();
                }
                let out = tokenizer
                    .decode_delta(buf_ids)
                    .ok()
                    .and_then(|decoded| {
                        if decoded.len() > *emitted_bytes {
                            Some(decoded[*emitted_bytes..].to_string())
                        } else {
                            None
                        }
                    })
                    .unwrap_or_default();
                buf_ids.clear();
                *emitted_bytes = 0;
                out
            }
            Self::Qwen4 { pending_bytes, .. } => {
                if pending_bytes.is_empty() {
                    return String::new();
                }
                let out = String::from_utf8_lossy(pending_bytes).into_owned();
                pending_bytes.clear();
                out
            }
        }
    }

    fn push(&mut self, token_id: u32) -> String {
        match self {
            Self::Inkling {
                tokenizer,
                buf_ids,
                emitted_bytes,
            } => {
                if token_id >= 199_999 {
                    return self.flush();
                }
                buf_ids.push(token_id);
                let decoded = match tokenizer.decode_delta(buf_ids) {
                    Ok(s) => s,
                    Err(_) => {
                        if buf_ids.len() >= 16 {
                            buf_ids.clear();
                            *emitted_bytes = 0;
                        }
                        return String::new();
                    }
                };
                if decoded.len() <= *emitted_bytes {
                    if buf_ids.len() >= 16 {
                        buf_ids.clear();
                        *emitted_bytes = 0;
                    }
                    return String::new();
                }
                let suffix = &decoded[*emitted_bytes..];
                if suffix.ends_with('\u{FFFD}') && buf_ids.len() < 16 {
                    let trimmed = suffix.trim_end_matches('\u{FFFD}');
                    if trimmed.is_empty() {
                        return String::new();
                    }
                    *emitted_bytes += trimmed.len();
                    return trimmed.to_string();
                }
                let out = suffix.to_string();
                buf_ids.clear();
                *emitted_bytes = 0;
                out
            }
            Self::Qwen4 {
                tokenizer,
                pending_bytes,
            } => {
                if token_id as usize >= QWEN4_NUM_BASE_TOKENS {
                    return self.flush();
                }
                if let Ok(bytes) = tokenizer.decode_single_token_bytes(token_id) {
                    pending_bytes.extend_from_slice(bytes);
                }
                let mut out = String::new();
                loop {
                    match std::str::from_utf8(pending_bytes) {
                        Ok(valid) => {
                            out.push_str(valid);
                            pending_bytes.clear();
                            break;
                        }
                        Err(e) => {
                            let valid_up_to = e.valid_up_to();
                            if valid_up_to > 0 {
                                out.push_str(
                                    std::str::from_utf8(&pending_bytes[..valid_up_to]).unwrap(),
                                );
                                pending_bytes.drain(..valid_up_to);
                            }
                            if let Some(err_len) = e.error_len() {
                                // Genuinely invalid UTF-8 byte sequence: emit U+FFFD and advance.
                                out.push('\u{FFFD}');
                                pending_bytes.drain(..err_len);
                            } else {
                                // Incomplete trailing multi-byte UTF-8 sequence: hold for next token!
                                break;
                            }
                        }
                    }
                }
                out
            }
        }
    }
}

#[derive(Debug, Default)]
struct Qwen4StreamDelta {
    reasoning_content: String,
    content: String,
    tool_calls: Vec<(String, String, String)>, // (id, name, arguments_json)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Qwen4ParseMode {
    Reasoning,
    Content,
    ToolCall,
}

/// Control-token-delimited streaming parser for Qwen 4 assistant turns (`<think>`/`</think>` ->
/// `reasoning_content`, `<tool_call>`/`</tool_call>` -> `tool_calls`, regular text -> `content`).
/// Guaranteed 100% bit-identical to `parse_qwen4_assistant_response_ids`!
struct Qwen4ResponseStreamParser {
    tokenizer: Arc<Qwen4Tokenizer>,
    decoder: IncrementalDecoder,
    mode: Qwen4ParseMode,
    tool_buf_ids: Vec<u32>,
    next_tc_num: usize,
    pub total_reasoning: String,
    pub total_content: String,
    pub total_tool_calls: Vec<(String, String, String)>,
}

impl Qwen4ResponseStreamParser {
    fn new(tokenizer: Arc<Qwen4Tokenizer>, starts_in_thinking: bool) -> Self {
        let decoder = IncrementalDecoder::new(ServerTokenizer::Qwen4(Arc::clone(&tokenizer)));
        Self {
            tokenizer,
            decoder,
            mode: if starts_in_thinking {
                Qwen4ParseMode::Reasoning
            } else {
                Qwen4ParseMode::Content
            },
            tool_buf_ids: Vec::new(),
            next_tc_num: 1,
            total_reasoning: String::new(),
            total_content: String::new(),
            total_tool_calls: Vec::new(),
        }
    }

    fn flush_into(&mut self, delta: &mut Qwen4StreamDelta) {
        let tail = self.decoder.flush();
        if tail.is_empty() {
            return;
        }
        match self.mode {
            Qwen4ParseMode::Reasoning => {
                self.total_reasoning.push_str(&tail);
                delta.reasoning_content.push_str(&tail);
            }
            Qwen4ParseMode::Content => {
                self.total_content.push_str(&tail);
                delta.content.push_str(&tail);
            }
            Qwen4ParseMode::ToolCall => {}
        }
    }

    fn push_token(&mut self, tok: u32) -> Qwen4StreamDelta {
        let mut delta = Qwen4StreamDelta::default();
        match tok {
            QWEN4_TOK_THINK_OPEN => {
                self.flush_into(&mut delta);
                self.mode = Qwen4ParseMode::Reasoning;
            }
            QWEN4_TOK_THINK_CLOSE => {
                self.flush_into(&mut delta);
                self.mode = Qwen4ParseMode::Content;
            }
            QWEN4_TOK_TOOL_CALL_OPEN => {
                self.flush_into(&mut delta);
                self.tool_buf_ids.clear();
                self.tool_buf_ids.push(QWEN4_TOK_TOOL_CALL_OPEN);
                self.mode = Qwen4ParseMode::ToolCall;
            }
            QWEN4_TOK_TOOL_CALL_CLOSE if self.mode == Qwen4ParseMode::ToolCall => {
                self.tool_buf_ids.push(QWEN4_TOK_TOOL_CALL_CLOSE);
                match parse_qwen4_assistant_response_ids(&self.tool_buf_ids, &self.tokenizer) {
                    Ok(parsed) if !parsed.tool_calls.is_empty() => {
                        for tc in parsed.tool_calls {
                            let id = format!("call_qwen4_{}", self.next_tc_num);
                            self.next_tc_num += 1;
                            let args_json = serde_json::to_string(&tc.arguments)
                                .unwrap_or_else(|_| "{}".to_string());
                            let item = (id, tc.name, args_json);
                            self.total_tool_calls.push(item.clone());
                            delta.tool_calls.push(item);
                        }
                    }
                    _ => {
                        // QA-5 (D18): Malformed tool-call markup falls back to raw text consistently across JSON & SSE!
                        self.flush_malformed_tool_buf(&mut delta);
                    }
                }
                self.tool_buf_ids.clear();
                self.mode = Qwen4ParseMode::Content;
            }
            QWEN4_TOK_IM_END | QWEN4_TOK_ENDOFTEXT => {
                self.flush_into(&mut delta);
            }
            _ => match self.mode {
                Qwen4ParseMode::ToolCall => {
                    self.tool_buf_ids.push(tok);
                }
                Qwen4ParseMode::Reasoning => {
                    let piece = self.decoder.push(tok);
                    if !piece.is_empty() {
                        self.total_reasoning.push_str(&piece);
                        delta.reasoning_content.push_str(&piece);
                    }
                }
                Qwen4ParseMode::Content => {
                    let piece = self.decoder.push(tok);
                    if !piece.is_empty() {
                        self.total_content.push_str(&piece);
                        delta.content.push_str(&piece);
                    }
                }
            },
        }
        delta
    }

    fn flush_malformed_tool_buf(&mut self, delta: &mut Qwen4StreamDelta) {
        if self.tool_buf_ids.is_empty() {
            return;
        }
        let raw = self.tokenizer.decode(&self.tool_buf_ids, false).unwrap_or_default();
        if !raw.is_empty() {
            self.total_content.push_str(&raw);
            delta.content.push_str(&raw);
        }
        self.tool_buf_ids.clear();
    }

    fn finish(&mut self) -> Qwen4StreamDelta {
        let mut delta = Qwen4StreamDelta::default();
        if self.mode == Qwen4ParseMode::ToolCall && !self.tool_buf_ids.is_empty() {
            // Truncated `<tool_call>` without closing `</tool_call>`: fall back to raw content text!
            self.flush_malformed_tool_buf(&mut delta);
            self.mode = Qwen4ParseMode::Content;
        }
        self.flush_into(&mut delta);
        delta
    }
}

fn to_qwen4_messages(messages: &[ChatMessage]) -> Vec<Qwen4ChatMessage> {
    messages
        .iter()
        .map(|m| {
            let tcs = m.tool_calls.as_ref().map(|list| {
                list.iter()
                    .filter_map(|tc| serde_json::to_value(tc).ok())
                    .collect()
            });
            Qwen4ChatMessage {
                role: m.role.clone(),
                content: m.content.clone(),
                reasoning_content: m.reasoning_content.clone().map(Value::String),
                reasoning: None,
                tool_calls: tcs,
                tool_call_id: m.tool_call_id.clone(),
                id: None,
                name: m.name.clone(),
            }
        })
        .collect()
}

fn to_qwen4_tools(tools: Option<&[OpenAiToolSpec]>) -> Option<Vec<Value>> {
    tools.map(|list| {
        list.iter()
            .filter_map(|t| serde_json::to_value(t).ok())
            .collect()
    })
}

fn parse_qwen4_reasoning_params(
    req_effort: Option<&Value>,
    kwargs: Option<&Value>,
) -> std::result::Result<(Option<bool>, Option<String>, Option<bool>), String> {
    let enable_thinking = kwargs
        .and_then(|kw| kw.get("enable_thinking"))
        .and_then(|v| v.as_bool());
    let preserve_thinking = kwargs
        .and_then(|kw| kw.get("preserve_thinking"))
        .and_then(|v| v.as_bool());
    let eff_val = req_effort.or_else(|| kwargs.and_then(|kw| kw.get("reasoning_effort")));
    let reasoning_effort = match eff_val {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => {
            let low = s.trim().to_ascii_lowercase();
            // Accept OpenAI alias "none" -> Qwen4 "off"
            if low == "none" {
                Some("off".to_string())
            } else {
                Some(low)
            }
        }
        Some(other) => {
            return Err(format!("invalid reasoning_effort: {other} (expected xhigh|high|low|off)"));
        }
    };
    Ok((enable_thinking, reasoning_effort, preserve_thinking))
}

fn priority_from_header_or_body<'a>(
    headers: &'a HeaderMap,
    body_priority: Option<&'a str>,
) -> Option<&'a str> {
    headers
        .get("x-genesis-priority")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or(body_priority)
}

/// Tail-only `O(1)` stop-string scan on `accumulated` after appending `added_len` bytes.
fn check_stop_strings_tail(
    accumulated: &str,
    added_len: usize,
    max_stop_len: usize,
    stops: &[String],
) -> Option<usize> {
    if stops.is_empty() || max_stop_len == 0 {
        return None;
    }
    let mut start = accumulated
        .len()
        .saturating_sub(added_len.saturating_add(max_stop_len));
    while start > 0 && !accumulated.is_char_boundary(start) {
        start -= 1;
    }
    let window = &accumulated[start..];
    check_stop_strings(window, stops).map(|rel| start + rel)
}

/// Check if `accumulated` ends with or contains any stop string; returns earliest byte offset.
fn check_stop_strings(accumulated: &str, stops: &[String]) -> Option<usize> {
    if stops.is_empty() {
        return None;
    }
    let mut earliest: Option<usize> = None;
    for s in stops {
        if let Some(pos) = accumulated.find(s.as_str()) {
            earliest = Some(match earliest {
                Some(prev) => prev.min(pos),
                None => pos,
            });
        }
    }
    earliest
}

/// Streaming SSE stop-string holdback filter:
/// holds back up to `max_stop_len - 1` bytes (aligned to UTF-8 char boundaries) across
/// chunks so a stop string split across token boundaries NEVER leaks to the client,
/// and scans/flushes the remaining tail on `finish()`.
struct StopHoldbackFilter {
    stops: Vec<String>,
    max_stop_len: usize,
    pending: String,
    stopped: bool,
}

impl StopHoldbackFilter {
    fn new(stops: Vec<String>) -> Self {
        let max_stop_len = stops.iter().map(|s| s.len()).max().unwrap_or(0);
        Self {
            stops,
            max_stop_len,
            pending: String::new(),
            stopped: false,
        }
    }

    fn push(&mut self, piece: &str) -> (String, bool) {
        if self.stopped {
            return (String::new(), true);
        }
        if self.stops.is_empty() {
            return (piece.to_string(), false);
        }
        if !piece.is_empty() {
            self.pending.push_str(piece);
        }
        if let Some(pos) = check_stop_strings(&self.pending, &self.stops) {
            let out = self.pending[..pos].to_string();
            self.pending.clear();
            self.stopped = true;
            return (out, true);
        }
        let keep = self.max_stop_len.saturating_sub(1);
        if self.pending.len() <= keep {
            return (String::new(), false);
        }
        let mut emit_end = self.pending.len() - keep;
        while emit_end > 0 && !self.pending.is_char_boundary(emit_end) {
            emit_end -= 1;
        }
        if emit_end == 0 {
            return (String::new(), false);
        }
        let out = self.pending[..emit_end].to_string();
        self.pending.drain(..emit_end);
        (out, false)
    }

    fn finish(&mut self, tail: &str) -> (String, bool) {
        if self.stopped {
            return (String::new(), true);
        }
        if self.stops.is_empty() {
            return (tail.to_string(), false);
        }
        if !tail.is_empty() {
            self.pending.push_str(tail);
        }
        if let Some(pos) = check_stop_strings(&self.pending, &self.stops) {
            let out = self.pending[..pos].to_string();
            self.pending.clear();
            self.stopped = true;
            return (out, true);
        }
        let out = std::mem::take(&mut self.pending);
        (out, false)
    }
}

async fn add_server_header(mut res: Response) -> Response {
    res.headers_mut().insert(
        SERVER,
        HeaderValue::from_static(concat!("genesis/", env!("CARGO_PKG_VERSION"))),
    );
    res
}

pub fn build_router(handle: EngineHandle) -> Router {
    Router::new()
        .route("/health", get(handle_health))
        .route("/v1/models", get(handle_models))
        .route("/v1/chat/completions", post(handle_chat_completions))
        .route("/v1/completions", post(handle_completions))
        .layer(DefaultBodyLimit::max(MAX_HTTP_BODY_BYTES))
        .layer(middleware::map_response(add_server_header))
        .with_state(handle)
}

async fn handle_health(State(handle): State<EngineHandle>) -> Response {
    match handle.health().await {
        Ok(h) => (StatusCode::OK, Json(h)).into_response(),
        Err(e) => api_error(StatusCode::SERVICE_UNAVAILABLE, e.to_string()),
    }
}

async fn handle_models(State(handle): State<EngineHandle>) -> Json<ModelListResponse> {
    let data = handle
        .models
        .iter()
        .map(|(id, _)| ModelCard {
            id: id.clone(),
            object: "model".to_string(),
            created: handle.created_unix,
            owned_by: "genesis".to_string(),
            max_model_len: handle.max_context_len,
        })
        .collect();
    Json(ModelListResponse {
        object: "list".to_string(),
        data,
    })
}

async fn handle_chat_completions(
    State(handle): State<EngineHandle>,
    headers: HeaderMap,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    let (model_name, bank_id) = match handle.resolve_model(req.model.as_deref()) {
        Ok(v) => v,
        Err(e) => return api_error(StatusCode::NOT_FOUND, e.to_string()),
    };
    if matches!(req.n, Some(n) if n != 1) {
        return api_error(StatusCode::BAD_REQUEST, "only n=1 is supported");
    }
    let stops = match validate_stop_sequences(
        req.stop
            .map(crate::protocol::StopParam::into_raw_vec)
            .unwrap_or_default(),
    ) {
        Ok(v) => v,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, msg),
    };

    // Qwen 4 first-class chat completions path (`Qwen4Tokenizer` + reasoning_effort + Lazy 27L Vision)
    if let Some(qwen4_tok) = handle.tokenizer.as_qwen4().cloned() {
        let (enable_thinking, reasoning_effort, preserve_thinking) =
            match parse_qwen4_reasoning_params(
                req.reasoning_effort.as_ref(),
                req.chat_template_kwargs.as_ref(),
            ) {
                Ok(v) => v,
                Err(msg) => return api_error(StatusCode::BAD_REQUEST, msg),
            };
        let norm_effort = match qwen4_normalize_thinking_controls(
            enable_thinking,
            reasoning_effort.as_deref(),
        ) {
            Ok(e) => e,
            Err(e) => return api_error(StatusCode::BAD_REQUEST, format!("reasoning_effort error: {e}")),
        };
        let starts_in_thinking = norm_effort != Qwen4ReasoningEffort::Off;

        let q4_msgs = to_qwen4_messages(&req.messages);
        let q4_tools = to_qwen4_tools(req.tools.as_deref());

        let h_tok = handle.clone();
        // QA-5 (D15): Extract image URLs strictly AFTER `reorder_tool_results` inside the template renderer,
        // rejecting unsupported video/audio parts and missing image URLs with HTTP 400!
        let (prompt_tokens, img_urls) = {
            let eff_owned = reasoning_effort.clone();
            let opts = Qwen4ChatOptions {
                add_generation_prompt: true,
                enable_thinking,
                reasoning_effort: eff_owned.as_deref(),
                preserve_thinking,
                ..Default::default()
            };
            let (segs, extracted_urls) =
                match encode_qwen4_chat_segments_with_media(&q4_msgs, q4_tools.as_deref(), &opts, true) {
                    Ok(pair) => pair,
                    Err(e) => {
                        return api_error(StatusCode::BAD_REQUEST, format!("chat template error: {e}"));
                    }
                };
            let total_bytes: usize = segs.iter().map(|s| s.text.len()).sum();
            let tok_res = if total_bytes >= 8192 {
                tokio::task::spawn_blocking(move || h_tok.encode_qwen4_segments_cached(&segs))
                    .await
                    .map_err(|e| anyhow::anyhow!("tokenization task failed: {e}"))
                    .and_then(|r| r)
            } else {
                h_tok.encode_qwen4_segments_cached(&segs)
            };
            let ids = match tok_res {
                Ok(ids) if !ids.is_empty() => ids,
                Ok(_) => return api_error(StatusCode::BAD_REQUEST, "empty prompt after tokenization"),
                Err(e) => return api_error(StatusCode::BAD_REQUEST, format!("chat template error: {e}")),
            };
            let pad_count = ids.iter().filter(|&&t| t == QWEN4_TOK_IMAGE_PAD).count();
            if pad_count != extracted_urls.len() {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    format!(
                        "image placeholder count ({pad_count}) does not match image_url count ({})",
                        extracted_urls.len()
                    ),
                );
            }
            (ids, extracted_urls)
        };

        let mut decoded_q4_images = Vec::with_capacity(img_urls.len());
        let mut extra_img_tokens = 0usize;
        if !img_urls.is_empty() {
            let allowed_root = handle.image_root.clone();
            let decode_res = tokio::task::spawn_blocking(move || {
                let mut imgs = Vec::with_capacity(img_urls.len());
                for url in &img_urls {
                    imgs.push(crate::vision_decode::decode_qwen4_image_url(
                        url,
                        allowed_root.as_deref(),
                    )?);
                }
                Ok::<_, anyhow::Error>(imgs)
            })
            .await;
            match decode_res {
                Ok(Ok(imgs)) => {
                    for img in imgs {
                        extra_img_tokens += img.num_merged_tokens().saturating_sub(1);
                        decoded_q4_images.push(img);
                    }
                }
                Ok(Err(e)) => {
                    return api_error(StatusCode::BAD_REQUEST, format!("image decode error: {e}"));
                }
                Err(e) => {
                    return api_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        format!("image decode task failed: {e}"),
                    );
                }
            }
        }
        if prompt_tokens.len() + extra_img_tokens >= handle.max_context_len {
            return api_error(
                StatusCode::BAD_REQUEST,
                format!(
                    "prompt length {} exceeds max_context_len {}",
                    prompt_tokens.len() + extra_img_tokens,
                    handle.max_context_len
                ),
            );
        }

        let max_avail = handle.max_context_len - (prompt_tokens.len() + extra_img_tokens);
        let max_tokens = req
            .max_completion_tokens
            .or(req.max_tokens)
            .unwrap_or(2048)
            .min(max_avail);

        let (temperature, top_p) = match validate_sampling_params(req.temperature, req.top_p) {
            Ok(v) => v,
            Err(msg) => return api_error(StatusCode::BAD_REQUEST, msg),
        };
        let seed = req.seed.unwrap_or_else(next_default_seed);
        let stream = req.stream.unwrap_or(false);
        let prio_str = priority_from_header_or_body(&headers, req.priority.as_deref());
        let priority = resolve_priority(
            prio_str,
            prompt_tokens.len() + extra_img_tokens,
            handle.voice_token_threshold,
        );

        let req_id = next_req_id("chatcmpl");
        let created = now_unix();
        let gen_req = GenerateRequest {
            request_id: req_id.clone(),
            model_name: model_name.clone(),
            bank_id,
            prompt_tokens,
            images: Vec::new(),
            qwen4_images: decoded_q4_images,
            max_tokens,
            sample_cfg: SampleConfig {
                temperature,
                top_p,
                seed,
            },
            priority,
        };
        let rx = match handle.submit(gen_req) {
            Ok(rx) => rx,
            Err(e) => return submit_error_response(e),
        };

        return if stream {
            build_qwen4_chat_sse_response(
                qwen4_tok,
                rx,
                req_id,
                created,
                model_name,
                starts_in_thinking,
                stops,
            )
        } else {
            collect_qwen4_chat_json_response(
                qwen4_tok,
                rx,
                req_id,
                created,
                model_name,
                starts_in_thinking,
                stops,
            )
            .await
        };
    }

    let has_tools = req.tools.as_ref().map(|t| !t.is_empty()).unwrap_or(false);
    let eff_reasoning = req.reasoning_effort.as_ref().or_else(|| {
        req.chat_template_kwargs
            .as_ref()
            .and_then(|kw| kw.get("reasoning_effort"))
    });
    let rendered = match render_inkling2_chat_prompt(
        &req.messages,
        req.tools.as_deref(),
        eff_reasoning,
    ) {
        Ok(r) => r,
        Err(e) => return api_error(StatusCode::BAD_REQUEST, format!("chat template error: {e}")),
    };

    let prompt_tokens = {
        let h_tok = handle.clone();
        let rendered_tok = rendered.clone();
        let tok_res = if rendered.text.len() >= 4096 {
            tokio::task::spawn_blocking(move || h_tok.encode_chat_prompt_cached(&rendered_tok))
                .await
                .map_err(|e| anyhow::anyhow!("tokenization task failed: {e}"))
                .and_then(|r| r)
        } else {
            h_tok.encode_chat_prompt_cached(&rendered_tok)
        };
        match tok_res {
            Ok(ids) if !ids.is_empty() => ids,
            Ok(_) => return api_error(StatusCode::BAD_REQUEST, "empty prompt after tokenization"),
            Err(e) => return api_error(StatusCode::BAD_REQUEST, format!("tokenization error: {e}")),
        }
    };
    if prompt_tokens.len() >= handle.max_context_len {
        return api_error(
            StatusCode::BAD_REQUEST,
            format!(
                "prompt length {} exceeds max_context_len {}",
                prompt_tokens.len(),
                handle.max_context_len
            ),
        );
    }

    let mut decoded_images = Vec::with_capacity(rendered.images.len());
    let mut extra_img_tokens = 0usize;
    if !rendered.images.is_empty() {
        let img_urls: Vec<String> = rendered.images.iter().map(|r| r.url.clone()).collect();
        let allowed_root = handle.image_root.clone();
        let decode_res = tokio::task::spawn_blocking(move || {
            let mut imgs = Vec::with_capacity(img_urls.len());
            for url in &img_urls {
                imgs.push(crate::vision_decode::decode_image_url(
                    url,
                    allowed_root.as_deref(),
                )?);
            }
            Ok::<_, anyhow::Error>(imgs)
        })
        .await;
        match decode_res {
            Ok(Ok(imgs)) => {
                for img in imgs {
                    // Each image replaces 1 placeholder `<|image|>` token already counted in `prompt_tokens`.
                    extra_img_tokens += img.num_merged_tokens().saturating_sub(1);
                    decoded_images.push(img);
                }
            }
            Ok(Err(e)) => {
                return api_error(StatusCode::BAD_REQUEST, format!("image decode error: {e}"));
            }
            Err(e) => {
                return api_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("image decode task failed: {e}"),
                );
            }
        }
    }
    if prompt_tokens.len() + extra_img_tokens >= handle.max_context_len {
        return api_error(
            StatusCode::BAD_REQUEST,
            format!(
                "multimodal prompt length {} exceeds max_context_len {}",
                prompt_tokens.len() + extra_img_tokens,
                handle.max_context_len
            ),
        );
    }

    let max_avail = handle.max_context_len - (prompt_tokens.len() + extra_img_tokens);
    let max_tokens = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or(2048)
        .min(max_avail);

    let (temperature, top_p) = match validate_sampling_params(req.temperature, req.top_p) {
        Ok(v) => v,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, msg),
    };
    let seed = req.seed.unwrap_or_else(next_default_seed);
    let stream = req.stream.unwrap_or(false);
    let prio_str = priority_from_header_or_body(&headers, req.priority.as_deref());
    let priority = resolve_priority(
        prio_str,
        prompt_tokens.len() + extra_img_tokens,
        handle.voice_token_threshold,
    );

    let req_id = next_req_id("chatcmpl");
    let created = now_unix();
    let gen_req = GenerateRequest {
        request_id: req_id.clone(),
        model_name: model_name.clone(),
        bank_id,
        prompt_tokens,
        images: decoded_images,
        qwen4_images: Vec::new(),
        max_tokens,
        sample_cfg: SampleConfig {
            temperature,
            top_p,
            seed,
        },
        priority,
    };

    let rx = match handle.submit(gen_req) {
        Ok(rx) => rx,
        Err(e) => return submit_error_response(e),
    };

    if stream {
        build_chat_sse_response(
            handle.tokenizer.clone(),
            rx,
            req_id,
            created,
            model_name,
            has_tools,
            rendered.starts_in_text,
            stops,
        )
    } else {
        collect_chat_json_response(
            handle.tokenizer.clone(),
            rx,
            req_id,
            created,
            model_name,
            has_tools,
            rendered.starts_in_text,
            stops,
        )
        .await
    }
}

#[allow(clippy::too_many_arguments)]
fn build_chat_sse_response(
    tokenizer: ServerTokenizer,
    mut rx: mpsc::Receiver<StreamEvent>,
    req_id: String,
    created: u64,
    model: String,
    has_tools: bool,
    starts_in_text: bool,
    stops: Vec<String>,
) -> Response {
    let (sse_tx, sse_rx) = mpsc::channel::<Result<Event, Infallible>>(SSE_CHANNEL_CAPACITY);

    tokio::spawn(async move {
        let mut decoder = IncrementalDecoder::new(tokenizer);
        let mut parser = InklingResponseParser::new_with_start(has_tools, starts_in_text);
        let mut stop_filter = StopHoldbackFilter::new(stops);
        let mut sent_role = false;
        let mut tool_idx = 0usize;
        let mut prompt_tokens = 0usize;
        let mut cached_tokens = 0usize;
        let mut completion_tokens = 0usize;

        async fn send_chunk(
            tx: &mpsc::Sender<Result<Event, Infallible>>,
            chunk: &ChatCompletionChunk,
        ) -> bool {
            match serde_json::to_string(chunk) {
                Ok(data) => tx.send(Ok(Event::default().data(data))).await.is_ok(),
                Err(_) => false,
            }
        }

        loop {
            let ev = tokio::select! {
                biased;
                _ = sse_tx.closed() => {
                    drop(rx);
                    return;
                }
                maybe_ev = rx.recv() => match maybe_ev {
                    Some(ev) => ev,
                    None => break,
                }
            };
            match ev {
                StreamEvent::PrefillDone {
                    prompt_tokens: pt,
                    cached_tokens: ct,
                } => {
                    prompt_tokens = pt;
                    cached_tokens = ct;
                }
                StreamEvent::Token(tok) => {
                    completion_tokens += 1;
                    let piece = decoder.push(tok);
                    let delta = parser.push_token(tok, &piece);

                    // UTF-8-safe stop-string holdback across SSE chunks (zero stop-prefix leaks!)
                    let (content_out, stopped_early) = stop_filter.push(&delta.content);

                    let mut chunk_delta = ChatChunkDelta::default();
                    let mut has_any = false;
                    if !sent_role {
                        chunk_delta.role = Some("assistant".to_string());
                        sent_role = true;
                        has_any = true;
                    }
                    if !delta.reasoning_content.is_empty() {
                        chunk_delta.reasoning_content = Some(delta.reasoning_content);
                        has_any = true;
                    }
                    if !content_out.is_empty() {
                        chunk_delta.content = Some(content_out);
                        has_any = true;
                    }
                    if !delta.tool_calls.is_empty() {
                        let tcs: Vec<StreamToolCallDelta> = delta
                            .tool_calls
                            .into_iter()
                            .map(|tc| {
                                let idx = tool_idx;
                                tool_idx += 1;
                                StreamToolCallDelta {
                                    index: idx,
                                    id: Some(tc.id),
                                    call_type: Some("function".to_string()),
                                    function: ResponseToolFunction {
                                        name: tc.name,
                                        arguments: tc.arguments,
                                    },
                                }
                            })
                            .collect();
                        chunk_delta.tool_calls = Some(tcs);
                        has_any = true;
                    }

                    if has_any {
                        let chunk = ChatCompletionChunk {
                            id: req_id.clone(),
                            object: "chat.completion.chunk".to_string(),
                            created,
                            model: model.clone(),
                            choices: vec![ChatChunkChoice {
                                index: 0,
                                delta: chunk_delta,
                                finish_reason: None,
                            }],
                            usage: None,
                        };
                        if !send_chunk(&sse_tx, &chunk).await {
                            drop(rx);
                            return;
                        }
                    }
                    if stopped_early {
                        drop(rx);
                        let final_chunk = ChatCompletionChunk {
                            id: req_id.clone(),
                            object: "chat.completion.chunk".to_string(),
                            created,
                            model: model.clone(),
                            choices: vec![ChatChunkChoice {
                                index: 0,
                                delta: ChatChunkDelta::default(),
                                finish_reason: Some("stop".to_string()),
                            }],
                            usage: Some(UsageStats {
                                prompt_tokens,
                                completion_tokens,
                                total_tokens: prompt_tokens + completion_tokens,
                                prompt_tokens_details: Some(PromptTokensDetails { cached_tokens }),
                            }),
                        };
                        let _ = send_chunk(&sse_tx, &final_chunk).await;
                        let _ = sse_tx.send(Ok(Event::default().data("[DONE]"))).await;
                        return;
                    }
                }
                StreamEvent::Done {
                    finish_reason,
                    prompt_tokens: pt,
                    cached_tokens: ct,
                    completion_tokens: comp,
                } => {
                    let dec_tail = decoder.flush();
                    let mut flush_piece = String::new();
                    if !dec_tail.is_empty() {
                        let d_tail = parser.push_token(0, &dec_tail);
                        flush_piece.push_str(&d_tail.content);
                    }
                    let tail = parser.finish();
                    flush_piece.push_str(&tail.content);
                    let (flushed_content, hit_stop_on_flush) = stop_filter.finish(&flush_piece);
                    if !flushed_content.is_empty() || !tail.tool_calls.is_empty() {
                        let mut chunk_delta = ChatChunkDelta::default();
                        if !sent_role {
                            chunk_delta.role = Some("assistant".to_string());
                        }
                        if !flushed_content.is_empty() {
                            chunk_delta.content = Some(flushed_content);
                        }
                        if !tail.tool_calls.is_empty() {
                            let tcs: Vec<StreamToolCallDelta> = tail
                                .tool_calls
                                .into_iter()
                                .map(|tc| {
                                    let idx = tool_idx;
                                    tool_idx += 1;
                                    StreamToolCallDelta {
                                        index: idx,
                                        id: Some(tc.id),
                                        call_type: Some("function".to_string()),
                                        function: ResponseToolFunction {
                                            name: tc.name,
                                            arguments: tc.arguments,
                                        },
                                    }
                                })
                                .collect();
                            chunk_delta.tool_calls = Some(tcs);
                        }
                        let chunk = ChatCompletionChunk {
                            id: req_id.clone(),
                            object: "chat.completion.chunk".to_string(),
                            created,
                            model: model.clone(),
                            choices: vec![ChatChunkChoice {
                                index: 0,
                                delta: chunk_delta,
                                finish_reason: None,
                            }],
                            usage: None,
                        };
                        let _ = send_chunk(&sse_tx, &chunk).await;
                    }
                    let fr = if hit_stop_on_flush {
                        "stop".to_string()
                    } else if !parser.total_tool_calls.is_empty() && finish_reason == "stop" {
                        "tool_calls".to_string()
                    } else {
                        finish_reason
                    };
                    let final_chunk = ChatCompletionChunk {
                        id: req_id.clone(),
                        object: "chat.completion.chunk".to_string(),
                        created,
                        model: model.clone(),
                        choices: vec![ChatChunkChoice {
                            index: 0,
                            delta: ChatChunkDelta::default(),
                            finish_reason: Some(fr),
                        }],
                        usage: Some(UsageStats {
                            prompt_tokens: pt,
                            completion_tokens: comp,
                            total_tokens: pt + comp,
                            prompt_tokens_details: Some(PromptTokensDetails { cached_tokens: ct }),
                        }),
                    };
                    let _ = send_chunk(&sse_tx, &final_chunk).await;
                    let _ = sse_tx.send(Ok(Event::default().data("[DONE]"))).await;
                    return;
                }
                StreamEvent::Error(msg) => {
                    let err_json = json!({"error": {"message": msg}}).to_string();
                    let _ = sse_tx.send(Ok(Event::default().data(err_json))).await;
                    let _ = sse_tx.send(Ok(Event::default().data("[DONE]"))).await;
                    return;
                }
            }
        }
        // Unexpected producer EOF (e.g. dropped slow consumer or worker abort): emit explicit error + [DONE]!
        let err_json = json!({"error": {"message": "stream terminated unexpectedly before completion"}}).to_string();
        let _ = sse_tx.send(Ok(Event::default().data(err_json))).await;
        let _ = sse_tx.send(Ok(Event::default().data("[DONE]"))).await;
    });

    Sse::new(ReceiverStream::new(sse_rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

#[allow(clippy::too_many_arguments)]
async fn collect_chat_json_response(
    tokenizer: ServerTokenizer,
    mut rx: mpsc::Receiver<StreamEvent>,
    req_id: String,
    created: u64,
    model: String,
    has_tools: bool,
    starts_in_text: bool,
    stops: Vec<String>,
) -> Response {
    let mut decoder = IncrementalDecoder::new(tokenizer);
    let mut parser = InklingResponseParser::new_with_start(has_tools, starts_in_text);
    let max_stop_len = stops.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut prompt_tokens = 0usize;
    let mut cached_tokens = 0usize;
    let mut completion_tokens = 0usize;
    let mut finish_reason = "stop".to_string();
    let mut hit_stop_string = false;
    let mut completed = false;

    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::PrefillDone {
                prompt_tokens: pt,
                cached_tokens: ct,
            } => {
                prompt_tokens = pt;
                cached_tokens = ct;
            }
            StreamEvent::Token(tok) => {
                completion_tokens += 1;
                let piece = decoder.push(tok);
                let delta = parser.push_token(tok, &piece);
                if !delta.content.is_empty() {
                    if let Some(cut) = check_stop_strings_tail(
                        &parser.total_content,
                        delta.content.len(),
                        max_stop_len,
                        &stops,
                    ) {
                        parser.total_content.truncate(cut);
                        finish_reason = "stop".to_string();
                        hit_stop_string = true;
                        completed = true;
                        drop(rx);
                        break;
                    }
                }
            }
            StreamEvent::Done {
                finish_reason: fr,
                prompt_tokens: pt,
                cached_tokens: ct,
                completion_tokens: comp,
            } => {
                let dec_tail = decoder.flush();
                let mut flush_added = 0usize;
                if !dec_tail.is_empty() {
                    let d_tail = parser.push_token(0, &dec_tail);
                    flush_added += d_tail.content.len();
                }
                let tail = parser.finish();
                flush_added += tail.content.len();
                if let Some(cut) = check_stop_strings_tail(
                    &parser.total_content,
                    flush_added,
                    max_stop_len,
                    &stops,
                ) {
                    parser.total_content.truncate(cut);
                    finish_reason = "stop".to_string();
                    hit_stop_string = true;
                } else {
                    finish_reason = fr;
                }
                prompt_tokens = pt;
                cached_tokens = ct;
                completion_tokens = comp;
                completed = true;
                break;
            }
            StreamEvent::Error(msg) => {
                return api_error(StatusCode::INTERNAL_SERVER_ERROR, msg);
            }
        }
    }
    if !completed {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "generation stream closed unexpectedly before completion",
        );
    }

    let tool_calls: Option<Vec<ResponseToolCall>> = if parser.total_tool_calls.is_empty() {
        None
    } else {
        if !hit_stop_string && finish_reason == "stop" {
            finish_reason = "tool_calls".to_string();
        }
        Some(
            parser
                .total_tool_calls
                .into_iter()
                .map(|tc| ResponseToolCall {
                    id: tc.id,
                    call_type: "function".to_string(),
                    function: ResponseToolFunction {
                        name: tc.name,
                        arguments: tc.arguments,
                    },
                })
                .collect(),
        )
    };
    let reasoning_content = if parser.total_reasoning.is_empty() {
        None
    } else {
        Some(parser.total_reasoning)
    };
    let content = if parser.total_content.is_empty() && tool_calls.is_some() {
        None
    } else {
        Some(parser.total_content)
    };

    let resp = ChatCompletionResponse {
        id: req_id,
        object: "chat.completion".to_string(),
        created,
        model,
        choices: vec![ChatChoice {
            index: 0,
            message: ChatResponseMessage {
                role: "assistant".to_string(),
                content,
                reasoning_content,
                tool_calls,
            },
            finish_reason,
        }],
        usage: UsageStats {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
            prompt_tokens_details: Some(PromptTokensDetails { cached_tokens }),
        },
    };
    (StatusCode::OK, Json(resp)).into_response()
}

#[allow(clippy::too_many_arguments)]
fn build_qwen4_chat_sse_response(
    tokenizer: Arc<Qwen4Tokenizer>,
    mut rx: mpsc::Receiver<StreamEvent>,
    req_id: String,
    created: u64,
    model: String,
    starts_in_thinking: bool,
    stops: Vec<String>,
) -> Response {
    let (sse_tx, sse_rx) = mpsc::channel::<Result<Event, Infallible>>(SSE_CHANNEL_CAPACITY);

    tokio::spawn(async move {
        let mut parser = Qwen4ResponseStreamParser::new(tokenizer, starts_in_thinking);
        let mut stop_filter = StopHoldbackFilter::new(stops);
        let mut sent_role = false;
        let mut tool_idx = 0usize;
        let mut prompt_tokens = 0usize;
        let mut cached_tokens = 0usize;
        let mut completion_tokens = 0usize;

        async fn send_chunk(
            tx: &mpsc::Sender<Result<Event, Infallible>>,
            chunk: &ChatCompletionChunk,
        ) -> bool {
            match serde_json::to_string(chunk) {
                Ok(data) => tx.send(Ok(Event::default().data(data))).await.is_ok(),
                Err(_) => false,
            }
        }

        loop {
            let ev = tokio::select! {
                biased;
                _ = sse_tx.closed() => {
                    drop(rx);
                    return;
                }
                maybe_ev = rx.recv() => match maybe_ev {
                    Some(ev) => ev,
                    None => break,
                }
            };
            match ev {
                StreamEvent::PrefillDone {
                    prompt_tokens: pt,
                    cached_tokens: ct,
                } => {
                    prompt_tokens = pt;
                    cached_tokens = ct;
                }
                StreamEvent::Token(tok) => {
                    completion_tokens += 1;
                    let delta = parser.push_token(tok);
                    let (content_out, stopped_early) = stop_filter.push(&delta.content);

                    let mut chunk_delta = ChatChunkDelta::default();
                    let mut has_any = false;
                    if !sent_role {
                        chunk_delta.role = Some("assistant".to_string());
                        sent_role = true;
                        has_any = true;
                    }
                    if !delta.reasoning_content.is_empty() {
                        chunk_delta.reasoning_content = Some(delta.reasoning_content);
                        has_any = true;
                    }
                    if !content_out.is_empty() {
                        chunk_delta.content = Some(content_out);
                        has_any = true;
                    }
                    if !delta.tool_calls.is_empty() {
                        let tcs: Vec<StreamToolCallDelta> = delta
                            .tool_calls
                            .into_iter()
                            .map(|(id, name, arguments)| {
                                let idx = tool_idx;
                                tool_idx += 1;
                                StreamToolCallDelta {
                                    index: idx,
                                    id: Some(id),
                                    call_type: Some("function".to_string()),
                                    function: ResponseToolFunction { name, arguments },
                                }
                            })
                            .collect();
                        chunk_delta.tool_calls = Some(tcs);
                        has_any = true;
                    }

                    if has_any {
                        let chunk = ChatCompletionChunk {
                            id: req_id.clone(),
                            object: "chat.completion.chunk".to_string(),
                            created,
                            model: model.clone(),
                            choices: vec![ChatChunkChoice {
                                index: 0,
                                delta: chunk_delta,
                                finish_reason: None,
                            }],
                            usage: None,
                        };
                        if !send_chunk(&sse_tx, &chunk).await {
                            drop(rx);
                            return;
                        }
                    }
                    if stopped_early {
                        drop(rx);
                        let final_chunk = ChatCompletionChunk {
                            id: req_id.clone(),
                            object: "chat.completion.chunk".to_string(),
                            created,
                            model: model.clone(),
                            choices: vec![ChatChunkChoice {
                                index: 0,
                                delta: ChatChunkDelta::default(),
                                finish_reason: Some("stop".to_string()),
                            }],
                            usage: Some(UsageStats {
                                prompt_tokens,
                                completion_tokens,
                                total_tokens: prompt_tokens + completion_tokens,
                                prompt_tokens_details: Some(PromptTokensDetails { cached_tokens }),
                            }),
                        };
                        let _ = send_chunk(&sse_tx, &final_chunk).await;
                        let _ = sse_tx.send(Ok(Event::default().data("[DONE]"))).await;
                        return;
                    }
                }
                StreamEvent::Done {
                    finish_reason,
                    prompt_tokens: pt,
                    cached_tokens: ct,
                    completion_tokens: comp,
                } => {
                    let tail = parser.finish();
                    let (flushed_content, hit_stop_on_flush) = stop_filter.finish(&tail.content);
                    if !tail.reasoning_content.is_empty()
                        || !flushed_content.is_empty()
                        || !tail.tool_calls.is_empty()
                    {
                        let mut chunk_delta = ChatChunkDelta::default();
                        if !sent_role {
                            chunk_delta.role = Some("assistant".to_string());
                        }
                        if !tail.reasoning_content.is_empty() {
                            chunk_delta.reasoning_content = Some(tail.reasoning_content);
                        }
                        if !flushed_content.is_empty() {
                            chunk_delta.content = Some(flushed_content);
                        }
                        if !tail.tool_calls.is_empty() {
                            let tcs: Vec<StreamToolCallDelta> = tail
                                .tool_calls
                                .into_iter()
                                .map(|(id, name, arguments)| {
                                    let idx = tool_idx;
                                    tool_idx += 1;
                                    StreamToolCallDelta {
                                        index: idx,
                                        id: Some(id),
                                        call_type: Some("function".to_string()),
                                        function: ResponseToolFunction { name, arguments },
                                    }
                                })
                                .collect();
                            chunk_delta.tool_calls = Some(tcs);
                        }
                        let chunk = ChatCompletionChunk {
                            id: req_id.clone(),
                            object: "chat.completion.chunk".to_string(),
                            created,
                            model: model.clone(),
                            choices: vec![ChatChunkChoice {
                                index: 0,
                                delta: chunk_delta,
                                finish_reason: None,
                            }],
                            usage: None,
                        };
                        let _ = send_chunk(&sse_tx, &chunk).await;
                    }
                    let fr = if hit_stop_on_flush {
                        "stop".to_string()
                    } else if !parser.total_tool_calls.is_empty() && finish_reason == "stop" {
                        "tool_calls".to_string()
                    } else {
                        finish_reason
                    };
                    let final_chunk = ChatCompletionChunk {
                        id: req_id.clone(),
                        object: "chat.completion.chunk".to_string(),
                        created,
                        model: model.clone(),
                        choices: vec![ChatChunkChoice {
                            index: 0,
                            delta: ChatChunkDelta::default(),
                            finish_reason: Some(fr),
                        }],
                        usage: Some(UsageStats {
                            prompt_tokens: pt,
                            completion_tokens: comp,
                            total_tokens: pt + comp,
                            prompt_tokens_details: Some(PromptTokensDetails { cached_tokens: ct }),
                        }),
                    };
                    let _ = send_chunk(&sse_tx, &final_chunk).await;
                    let _ = sse_tx.send(Ok(Event::default().data("[DONE]"))).await;
                    return;
                }
                StreamEvent::Error(msg) => {
                    let err_json = json!({"error": {"message": msg}}).to_string();
                    let _ = sse_tx.send(Ok(Event::default().data(err_json))).await;
                    let _ = sse_tx.send(Ok(Event::default().data("[DONE]"))).await;
                    return;
                }
            }
        }
        let err_json =
            json!({"error": {"message": "stream terminated unexpectedly before completion"}})
                .to_string();
        let _ = sse_tx.send(Ok(Event::default().data(err_json))).await;
        let _ = sse_tx.send(Ok(Event::default().data("[DONE]"))).await;
    });

    Sse::new(ReceiverStream::new(sse_rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

#[allow(clippy::too_many_arguments)]
async fn collect_qwen4_chat_json_response(
    tokenizer: Arc<Qwen4Tokenizer>,
    mut rx: mpsc::Receiver<StreamEvent>,
    req_id: String,
    created: u64,
    model: String,
    starts_in_thinking: bool,
    stops: Vec<String>,
) -> Response {
    let mut parser = Qwen4ResponseStreamParser::new(tokenizer, starts_in_thinking);
    let max_stop_len = stops.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut prompt_tokens = 0usize;
    let mut cached_tokens = 0usize;
    let mut completion_tokens = 0usize;
    let mut finish_reason = "stop".to_string();
    let mut hit_stop_string = false;
    let mut completed = false;

    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::PrefillDone {
                prompt_tokens: pt,
                cached_tokens: ct,
            } => {
                prompt_tokens = pt;
                cached_tokens = ct;
            }
            StreamEvent::Token(tok) => {
                completion_tokens += 1;
                let delta = parser.push_token(tok);
                if !delta.content.is_empty() {
                    if let Some(cut) = check_stop_strings_tail(
                        &parser.total_content,
                        delta.content.len(),
                        max_stop_len,
                        &stops,
                    ) {
                        parser.total_content.truncate(cut);
                        finish_reason = "stop".to_string();
                        hit_stop_string = true;
                        completed = true;
                        drop(rx);
                        break;
                    }
                }
            }
            StreamEvent::Done {
                finish_reason: fr,
                prompt_tokens: pt,
                cached_tokens: ct,
                completion_tokens: comp,
            } => {
                let tail = parser.finish();
                if let Some(cut) = check_stop_strings_tail(
                    &parser.total_content,
                    tail.content.len(),
                    max_stop_len,
                    &stops,
                ) {
                    parser.total_content.truncate(cut);
                    finish_reason = "stop".to_string();
                    hit_stop_string = true;
                } else {
                    finish_reason = fr;
                }
                prompt_tokens = pt;
                cached_tokens = ct;
                completion_tokens = comp;
                completed = true;
                break;
            }
            StreamEvent::Error(msg) => {
                return api_error(StatusCode::INTERNAL_SERVER_ERROR, msg);
            }
        }
    }
    if !completed {
        return api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "generation stream closed unexpectedly before completion",
        );
    }

    let tool_calls: Option<Vec<ResponseToolCall>> = if parser.total_tool_calls.is_empty() {
        None
    } else {
        if !hit_stop_string && finish_reason == "stop" {
            finish_reason = "tool_calls".to_string();
        }
        Some(
            parser
                .total_tool_calls
                .into_iter()
                .map(|(id, name, arguments)| ResponseToolCall {
                    id,
                    call_type: "function".to_string(),
                    function: ResponseToolFunction { name, arguments },
                })
                .collect(),
        )
    };
    let reasoning_content = if parser.total_reasoning.is_empty() {
        None
    } else {
        Some(parser.total_reasoning)
    };
    let content = if parser.total_content.is_empty() && tool_calls.is_some() {
        None
    } else {
        Some(parser.total_content)
    };

    let resp = ChatCompletionResponse {
        id: req_id,
        object: "chat.completion".to_string(),
        created,
        model,
        choices: vec![ChatChoice {
            index: 0,
            message: ChatResponseMessage {
                role: "assistant".to_string(),
                content,
                reasoning_content,
                tool_calls,
            },
            finish_reason,
        }],
        usage: UsageStats {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
            prompt_tokens_details: Some(PromptTokensDetails { cached_tokens }),
        },
    };
    (StatusCode::OK, Json(resp)).into_response()
}

async fn handle_completions(
    State(handle): State<EngineHandle>,
    headers: HeaderMap,
    Json(req): Json<CompletionRequest>,
) -> Response {
    let (model_name, bank_id) = match handle.resolve_model(req.model.as_deref()) {
        Ok(v) => v,
        Err(e) => return api_error(StatusCode::NOT_FOUND, e.to_string()),
    };
    if matches!(req.n, Some(n) if n != 1) {
        return api_error(StatusCode::BAD_REQUEST, "only n=1 is supported");
    }
    let stops = match validate_stop_sequences(
        req.stop
            .map(crate::protocol::StopParam::into_raw_vec)
            .unwrap_or_default(),
    ) {
        Ok(v) => v,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, msg),
    };

    let prompt_text = match req.prompt.into_text() {
        Ok(s) => s,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, msg),
    };
    let prompt_tokens = {
        let h_tok = handle.clone();
        let tok_res = if prompt_text.len() >= 4096 {
            let p_owned = prompt_text;
            tokio::task::spawn_blocking(move || h_tok.encode_cached(&p_owned))
                .await
                .map_err(|e| anyhow::anyhow!("tokenization task failed: {e}"))
                .and_then(|r| r)
        } else {
            h_tok.encode_cached(&prompt_text)
        };
        match tok_res {
            Ok(ids) if !ids.is_empty() => ids,
            Ok(_) => return api_error(StatusCode::BAD_REQUEST, "empty prompt"),
            Err(e) => return api_error(StatusCode::BAD_REQUEST, format!("tokenization error: {e}")),
        }
    };
    if prompt_tokens.len() >= handle.max_context_len {
        return api_error(
            StatusCode::BAD_REQUEST,
            format!(
                "prompt length {} exceeds max_context_len {}",
                prompt_tokens.len(),
                handle.max_context_len
            ),
        );
    }

    let max_avail = handle.max_context_len - prompt_tokens.len();
    let max_tokens = req.max_tokens.unwrap_or(256).min(max_avail);
    let (temperature, top_p) = match validate_sampling_params(req.temperature, req.top_p) {
        Ok(v) => v,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, msg),
    };
    let seed = req.seed.unwrap_or_else(next_default_seed);
    let stream = req.stream.unwrap_or(false);
    let prio_str = priority_from_header_or_body(&headers, req.priority.as_deref());
    let priority = resolve_priority(
        prio_str,
        prompt_tokens.len(),
        handle.voice_token_threshold,
    );

    let req_id = next_req_id("cmpl");
    let created = now_unix();
    let gen_req = GenerateRequest {
        request_id: req_id.clone(),
        model_name: model_name.clone(),
        bank_id,
        prompt_tokens,
        images: Vec::new(),
        qwen4_images: Vec::new(),
        max_tokens,
        sample_cfg: SampleConfig {
            temperature,
            top_p,
            seed,
        },
        priority,
    };

    let rx = match handle.submit(gen_req) {
        Ok(rx) => rx,
        Err(e) => return submit_error_response(e),
    };

    if stream {
        let (sse_tx, sse_rx) = mpsc::channel::<Result<Event, Infallible>>(SSE_CHANNEL_CAPACITY);
        let tokenizer = handle.tokenizer.clone();
        tokio::spawn(async move {
            let mut decoder = IncrementalDecoder::new(tokenizer);
            let mut stop_filter = StopHoldbackFilter::new(stops);
            let mut prompt_tokens = 0usize;
            let mut cached_tokens = 0usize;
            let mut completion_tokens = 0usize;
            let mut rx = rx;

            loop {
                let ev = tokio::select! {
                    biased;
                    _ = sse_tx.closed() => {
                        drop(rx);
                        return;
                    }
                    maybe_ev = rx.recv() => match maybe_ev {
                        Some(ev) => ev,
                        None => break,
                    }
                };
                match ev {
                    StreamEvent::PrefillDone {
                        prompt_tokens: pt,
                        cached_tokens: ct,
                    } => {
                        prompt_tokens = pt;
                        cached_tokens = ct;
                    }
                    StreamEvent::Token(tok) => {
                        completion_tokens += 1;
                        let raw_piece = decoder.push(tok);
                        let (piece, stopped) = stop_filter.push(&raw_piece);
                        if !piece.is_empty() {
                            let chunk = CompletionChunk {
                                id: req_id.clone(),
                                object: "text_completion".to_string(),
                                created,
                                model: model_name.clone(),
                                choices: vec![CompletionChunkChoice {
                                    index: 0,
                                    text: piece,
                                    finish_reason: None,
                                }],
                                usage: None,
                            };
                            if let Ok(data) = serde_json::to_string(&chunk) {
                                if sse_tx.send(Ok(Event::default().data(data))).await.is_err() {
                                    drop(rx);
                                    return;
                                }
                            }
                        }
                        if stopped {
                            drop(rx);
                            let fin = CompletionChunk {
                                id: req_id.clone(),
                                object: "text_completion".to_string(),
                                created,
                                model: model_name.clone(),
                                choices: vec![CompletionChunkChoice {
                                    index: 0,
                                    text: String::new(),
                                    finish_reason: Some("stop".to_string()),
                                }],
                                usage: Some(UsageStats {
                                    prompt_tokens,
                                    completion_tokens,
                                    total_tokens: prompt_tokens + completion_tokens,
                                    prompt_tokens_details: Some(PromptTokensDetails {
                                        cached_tokens,
                                    }),
                                }),
                            };
                            if let Ok(data) = serde_json::to_string(&fin) {
                                let _ = sse_tx.send(Ok(Event::default().data(data))).await;
                            }
                            let _ = sse_tx.send(Ok(Event::default().data("[DONE]"))).await;
                            return;
                        }
                    }
                    StreamEvent::Done {
                        finish_reason,
                        prompt_tokens: pt,
                        cached_tokens: ct,
                        completion_tokens: comp,
                    } => {
                        let dec_tail = decoder.flush();
                        let (flushed, hit_stop) = stop_filter.finish(&dec_tail);
                        if !flushed.is_empty() {
                            let chunk = CompletionChunk {
                                id: req_id.clone(),
                                object: "text_completion".to_string(),
                                created,
                                model: model_name.clone(),
                                choices: vec![CompletionChunkChoice {
                                    index: 0,
                                    text: flushed,
                                    finish_reason: None,
                                }],
                                usage: None,
                            };
                            if let Ok(data) = serde_json::to_string(&chunk) {
                                let _ = sse_tx.send(Ok(Event::default().data(data))).await;
                            }
                        }
                        let fr = if hit_stop {
                            "stop".to_string()
                        } else {
                            finish_reason
                        };
                        let fin = CompletionChunk {
                            id: req_id.clone(),
                            object: "text_completion".to_string(),
                            created,
                            model: model_name.clone(),
                            choices: vec![CompletionChunkChoice {
                                index: 0,
                                text: String::new(),
                                finish_reason: Some(fr),
                            }],
                            usage: Some(UsageStats {
                                prompt_tokens: pt,
                                completion_tokens: comp,
                                total_tokens: pt + comp,
                                prompt_tokens_details: Some(PromptTokensDetails {
                                    cached_tokens: ct,
                                }),
                            }),
                        };
                        if let Ok(data) = serde_json::to_string(&fin) {
                            let _ = sse_tx.send(Ok(Event::default().data(data))).await;
                        }
                        let _ = sse_tx.send(Ok(Event::default().data("[DONE]"))).await;
                        return;
                    }
                    StreamEvent::Error(msg) => {
                        let err_json = json!({"error": {"message": msg}}).to_string();
                        let _ = sse_tx.send(Ok(Event::default().data(err_json))).await;
                        let _ = sse_tx.send(Ok(Event::default().data("[DONE]"))).await;
                        return;
                    }
                }
            }
            // Unexpected producer EOF: emit explicit error + [DONE]!
            let err_json = json!({"error": {"message": "stream terminated unexpectedly before completion"}}).to_string();
            let _ = sse_tx.send(Ok(Event::default().data(err_json))).await;
            let _ = sse_tx.send(Ok(Event::default().data("[DONE]"))).await;
        });
        Sse::new(ReceiverStream::new(sse_rx))
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
        let mut decoder = IncrementalDecoder::new(handle.tokenizer.clone());
        let max_stop_len = stops.iter().map(|s| s.len()).max().unwrap_or(0);
        let mut text = String::new();
        let mut prompt_tokens = 0usize;
        let mut cached_tokens = 0usize;
        let mut completion_tokens = 0usize;
        let mut finish_reason = "stop".to_string();
        let mut completed = false;
        let mut rx = rx;

        while let Some(ev) = rx.recv().await {
            match ev {
                StreamEvent::PrefillDone {
                    prompt_tokens: pt,
                    cached_tokens: ct,
                } => {
                    prompt_tokens = pt;
                    cached_tokens = ct;
                }
                StreamEvent::Token(tok) => {
                    completion_tokens += 1;
                    let piece = decoder.push(tok);
                    if !piece.is_empty() {
                        text.push_str(&piece);
                        if let Some(cut) =
                            check_stop_strings_tail(&text, piece.len(), max_stop_len, &stops)
                        {
                            text.truncate(cut);
                            finish_reason = "stop".to_string();
                            completed = true;
                            drop(rx);
                            break;
                        }
                    }
                }
                StreamEvent::Done {
                    finish_reason: fr,
                    prompt_tokens: pt,
                    cached_tokens: ct,
                    completion_tokens: comp,
                } => {
                    let dec_tail = decoder.flush();
                    if !dec_tail.is_empty() {
                        text.push_str(&dec_tail);
                    }
                    // QA-5 (D18): Run stop-string filter on `dec_tail` flush identically to SSE!
                    if let Some(cut) =
                        check_stop_strings_tail(&text, dec_tail.len(), max_stop_len, &stops)
                    {
                        text.truncate(cut);
                        finish_reason = "stop".to_string();
                    } else {
                        finish_reason = fr;
                    }
                    prompt_tokens = pt;
                    cached_tokens = ct;
                    completion_tokens = comp;
                    completed = true;
                    break;
                }
                StreamEvent::Error(msg) => {
                    return api_error(StatusCode::INTERNAL_SERVER_ERROR, msg);
                }
            }
        }
        if !completed {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "generation stream closed unexpectedly before completion",
            );
        }
        let resp = CompletionResponse {
            id: req_id,
            object: "text_completion".to_string(),
            created,
            model: model_name,
            choices: vec![CompletionChoice {
                index: 0,
                text,
                finish_reason,
            }],
            usage: UsageStats {
                prompt_tokens,
                completion_tokens,
                total_tokens: prompt_tokens + completion_tokens,
                prompt_tokens_details: Some(PromptTokensDetails { cached_tokens }),
            },
        };
        (StatusCode::OK, Json(resp)).into_response()
    }
}

/// Bind TCP listener (`host:port`) and optional Unix Domain Socket listener concurrently.
pub async fn serve_listeners(
    router: Router,
    host: &str,
    port: u16,
    unix_socket: Option<&Path>,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> Result<()> {
    let tcp_addr = format!("{host}:{port}");
    let tcp_listener = TcpListener::bind(&tcp_addr)
        .await
        .with_context(|| format!("failed to bind TCP listener on {tcp_addr}"))?;
    tracing::info!(addr = %tcp_addr, "Listening on TCP");

    let uds_listener = if let Some(sock_path) = unix_socket {
        use std::os::unix::fs::{FileTypeExt, MetadataExt, PermissionsExt};
        if let Some(parent) = sock_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).with_context(|| {
                    format!("failed to create Unix socket parent dir {}", parent.display())
                })?;
            }
        }
        match std::fs::symlink_metadata(sock_path) {
            Ok(meta) => {
                if !meta.file_type().is_socket() {
                    bail!(
                        "refusing to overwrite non-socket path '{}' for --unix-socket",
                        sock_path.display()
                    );
                }
                match std::os::unix::net::UnixStream::connect(sock_path) {
                    Ok(_) => {
                        bail!(
                            "refusing to overwrite active Unix socket '{}'",
                            sock_path.display()
                        );
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::ConnectionRefused => {
                        std::fs::remove_file(sock_path).with_context(|| {
                            format!("failed to remove stale Unix socket '{}'", sock_path.display())
                        })?;
                    }
                    Err(e) => {
                        bail!(
                            "cannot safely verify stale Unix socket '{}': {e}",
                            sock_path.display()
                        );
                    }
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                bail!("failed to stat Unix socket path '{}': {e}", sock_path.display());
            }
        }
        // Atomically bind Unix socket under umask 0177 so the inode is created 0600 from birth
        // (zero window where another local user could connect before set_permissions).
        let l = {
            static UMASK_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
            unsafe extern "C" {
                fn umask(mask: u32) -> u32;
            }
            struct UmaskGuard {
                prev: u32,
                _lock: std::sync::MutexGuard<'static, ()>,
            }
            impl Drop for UmaskGuard {
                fn drop(&mut self) {
                    unsafe {
                        umask(self.prev);
                    }
                }
            }
            let lock = UMASK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let prev = unsafe { umask(0o177) };
            let _guard = UmaskGuard { prev, _lock: lock };
            UnixListener::bind(sock_path)
                .with_context(|| format!("failed to bind Unix socket at {}", sock_path.display()))?
        };
        std::fs::set_permissions(sock_path, std::fs::Permissions::from_mode(0o600)).with_context(
            || format!("failed to set 0600 permissions on Unix socket {}", sock_path.display()),
        )?;
        let bound_id = std::fs::symlink_metadata(sock_path)
            .ok()
            .map(|m| (m.dev(), m.ino()));
        tracing::info!(path = %sock_path.display(), "Listening on Unix Domain Socket (0600)");
        Some((l, sock_path.to_path_buf(), bound_id))
    } else {
        None
    };

    let (stop_tx, mut stop_rx1) = tokio::sync::broadcast::channel::<()>(1);
    let mut stop_rx2 = stop_tx.subscribe();
    tokio::spawn(async move {
        shutdown.await;
        let _ = stop_tx.send(());
    });

    if let Some((uds, sock_path, bound_id)) = uds_listener {
        use std::os::unix::fs::{FileTypeExt, MetadataExt};
        let r_tcp = router.clone();
        let r_uds = router;
        let tcp_fut = axum::serve(tcp_listener, r_tcp).with_graceful_shutdown(async move {
            let _ = stop_rx1.recv().await;
        });
        let uds_fut = axum::serve(uds, r_uds).with_graceful_shutdown(async move {
            let _ = stop_rx2.recv().await;
        });
        let (res_tcp, res_uds) = tokio::join!(tcp_fut, uds_fut);
        if let (Some((bdev, bino)), Ok(meta)) = (bound_id, std::fs::symlink_metadata(&sock_path)) {
            if meta.file_type().is_socket() && meta.dev() == bdev && meta.ino() == bino {
                let _ = std::fs::remove_file(&sock_path);
            }
        }
        res_tcp.context("TCP server error")?;
        res_uds.context("Unix socket server error")?;
    } else {
        axum::serve(tcp_listener, router)
            .with_graceful_shutdown(async move {
                let _ = stop_rx1.recv().await;
            })
            .await
            .context("TCP server error")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::PromptParam;

    #[test]
    fn test_stop_holdback_across_chunk_and_utf8_boundaries() {
        // Stop string split across 4 tiny chunks: must leak ZERO bytes of stop!
        let mut f = StopHoldbackFilter::new(vec!["END_STOP".to_string()]);
        let mut emitted = String::new();
        for piece in ["Hello ", "🦀 ", "EN", "D_", "ST", "OP", " trailing"] {
            let (out, hit) = f.push(piece);
            emitted.push_str(&out);
            if hit {
                break;
            }
        }
        assert_eq!(emitted, "Hello 🦀 ");

        // Partial stop prefix at EOF must flush cleanly on finish()!
        let mut f2 = StopHoldbackFilter::new(vec!["END_STOP".to_string()]);
        let mut out2 = String::new();
        let (a, h1) = f2.push("Hello EN");
        assert!(!h1);
        out2.push_str(&a);
        let (b, h2) = f2.finish("D");
        assert!(!h2);
        out2.push_str(&b);
        assert_eq!(out2, "Hello END");

        // Stop completed only during finish() tail must still stop!
        let mut f3 = StopHoldbackFilter::new(vec!["</done>".to_string()]);
        let mut out3 = String::new();
        let (a, h1) = f3.push("answer</do");
        assert!(!h1);
        out3.push_str(&a);
        let (b, h2) = f3.finish("ne>ignored");
        assert!(h2);
        out3.push_str(&b);
        assert_eq!(out3, "answer");
    }

    #[test]
    fn test_prompt_param_rejects_multi_prompt_list() {
        assert_eq!(PromptParam::Single("hi".into()).into_text().unwrap(), "hi");
        assert_eq!(
            PromptParam::List(vec!["only".into()]).into_text().unwrap(),
            "only"
        );
        assert!(PromptParam::List(vec![]).into_text().is_err());
        assert!(PromptParam::List(vec!["a".into(), "b".into()]).into_text().is_err());
    }

    #[test]
    fn test_loopback_and_stop_validation() {
        assert!(is_loopback_host("127.0.0.1"));
        assert!(is_loopback_host("localhost"));
        assert!(is_loopback_host("::1"));
        assert!(is_loopback_host("[::1]"));
        assert!(!is_loopback_host("0.0.0.0"));
        assert!(!is_loopback_host("192.168.1.5"));

        let ok_stops = vec!["END".to_string(); 16];
        assert!(validate_stop_sequences(ok_stops).is_ok());
        let too_many = vec!["x".to_string(); 17];
        assert!(validate_stop_sequences(too_many).is_err());
        let too_big = vec!["a".repeat(4097)];
        assert!(validate_stop_sequences(too_big).is_err());
    }

    #[test]
    fn test_qa5_d15_post_reorder_tool_images_and_bad_media() {
        // Out-of-order tool results (`call_2` with img_B before `call_1` with img_A):
        // after `reorder_tool_results`, `img_A` MUST come before `img_B`!
        let msgs = vec![
            Qwen4ChatMessage {
                role: "user".to_string(),
                content: Some(json!("Inspect two images.")),
                reasoning_content: None,
                reasoning: None,
                tool_calls: None,
                tool_call_id: None,
                id: None,
                name: None,
            },
            Qwen4ChatMessage {
                role: "assistant".to_string(),
                content: Some(json!("")),
                reasoning_content: None,
                reasoning: None,
                tool_calls: Some(vec![
                    json!({"id": "call_1", "type": "function", "function": {"name": "fetch", "arguments": "{\"k\":\"a\"}"}}),
                    json!({"id": "call_2", "type": "function", "function": {"name": "fetch", "arguments": "{\"k\":\"b\"}"}}),
                ]),
                tool_call_id: None,
                id: None,
                name: None,
            },
            Qwen4ChatMessage {
                role: "tool".to_string(),
                content: Some(json!([
                    {"type": "text", "text": "result B"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,SU1HX0I="}}
                ])),
                reasoning_content: None,
                reasoning: None,
                tool_calls: None,
                tool_call_id: Some("call_2".to_string()),
                id: None,
                name: None,
            },
            Qwen4ChatMessage {
                role: "tool".to_string(),
                content: Some(json!([
                    {"type": "text", "text": "result A"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,SU1HX0E="}}
                ])),
                reasoning_content: None,
                reasoning: None,
                tool_calls: None,
                tool_call_id: Some("call_1".to_string()),
                id: None,
                name: None,
            },
        ];
        let opts = Qwen4ChatOptions::default();
        let (segs, urls) = encode_qwen4_chat_segments_with_media(&msgs, None, &opts, true)
            .expect("reordered tool images must succeed");
        assert_eq!(
            urls,
            vec![
                "data:image/png;base64,SU1HX0E=".to_string(),
                "data:image/png;base64,SU1HX0I=".to_string(),
            ],
            "image URLs must follow post-reordered tool message order"
        );
        let rendered: String = segs.iter().map(|s| s.text.as_str()).collect();
        let pos_a = rendered.find("result A").expect("result A present");
        let pos_b = rendered.find("result B").expect("result B present");
        assert!(pos_a < pos_b, "result A must precede result B after reordering");

        // Unsupported video_url / audio_url / missing image_url must fail loudly (HTTP 400)!
        for bad_part in [
            json!({"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AA=="}}),
            json!({"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64,AA=="}}),
            json!({"type": "image_url", "image_url": {"url": "   "}}),
            json!({"type": "image_url"}),
        ] {
            let bad_msgs = vec![Qwen4ChatMessage {
                role: "user".to_string(),
                content: Some(Value::Array(vec![bad_part.clone()])),
                reasoning_content: None,
                reasoning: None,
                tool_calls: None,
                tool_call_id: None,
                id: None,
                name: None,
            }];
            assert!(
                encode_qwen4_chat_segments_with_media(&bad_msgs, None, &opts, true).is_err(),
                "expected strict_image_only error for {bad_part}"
            );
        }
    }

    #[test]
    fn test_qa5_d18_sampling_validation_and_malformed_tool_fallback() {
        // Non-finite temperature / top_p rejected; sub-GREEDY_EPS normalized to 0.0!
        assert!(validate_sampling_params(Some(f32::INFINITY), Some(0.95)).is_err());
        assert!(validate_sampling_params(Some(f32::NAN), Some(0.95)).is_err());
        assert!(validate_sampling_params(Some(-0.01), Some(0.95)).is_err());
        assert!(validate_sampling_params(Some(10.5), Some(0.95)).is_err());
        assert!(validate_sampling_params(Some(0.7), Some(f32::NAN)).is_err());
        assert_eq!(validate_sampling_params(Some(1e-6), Some(0.95)).unwrap(), (0.0, 0.95));
        assert_eq!(validate_sampling_params(Some(0.8), Some(1.0)).unwrap(), (0.8, 1.0));

        // Malformed AND truncated `<tool_call>` fallback to raw content text when Qwen4 tokenizer exists
        let q4_dir_str = std::env::var("GENESIS_QWEN4_MODEL_DIR")
            .unwrap_or_else(|_| "./models/Qwen4-35B-A3B-NVFP4".to_string());
        let q4_dir = std::path::Path::new(&q4_dir_str);
        if q4_dir.join("tokenizer.json").exists() {
            let tok = Arc::new(Qwen4Tokenizer::from_model_dir(q4_dir).unwrap());
            let bad_ids = tok.tokenize_segment("not valid tool xml", false).unwrap();

            // Case 1: closed malformed `<tool_call>not valid tool xml</tool_call>`
            let mut p1 = Qwen4ResponseStreamParser::new(Arc::clone(&tok), false);
            let mut streamed = String::new();
            let d0 = p1.push_token(QWEN4_TOK_TOOL_CALL_OPEN);
            streamed.push_str(&d0.content);
            for &id in &bad_ids {
                streamed.push_str(&p1.push_token(id).content);
            }
            streamed.push_str(&p1.push_token(QWEN4_TOK_TOOL_CALL_CLOSE).content);
            streamed.push_str(&p1.finish().content);
            assert!(p1.total_tool_calls.is_empty());
            assert!(
                p1.total_content.contains("not valid tool xml"),
                "malformed tool call must fall back to raw text, got {:?}",
                p1.total_content
            );
            assert_eq!(streamed, p1.total_content, "SSE and JSON fallback must match bit-for-bit");

            // Case 2: truncated `<tool_call>not valid tool xml` (EOF before `</tool_call>`)
            let mut p2 = Qwen4ResponseStreamParser::new(Arc::clone(&tok), false);
            let mut streamed2 = String::new();
            streamed2.push_str(&p2.push_token(QWEN4_TOK_TOOL_CALL_OPEN).content);
            for &id in &bad_ids {
                streamed2.push_str(&p2.push_token(id).content);
            }
            streamed2.push_str(&p2.finish().content);
            assert!(p2.total_tool_calls.is_empty());
            assert!(p2.total_content.contains("not valid tool xml"));
            assert_eq!(streamed2, p2.total_content);
        }
    }
}
