//! Clean-sheet Qwen4 BPE (`tiktoken.model`) Tokenizer & Chat Encoding Protocol
//! matching `encoding_qwen4.py` and `tokenization_qwen4.py` from the Qwen 4 checkpoint.
//!
//! Key invariant: Control tokens (`<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`,
//! `<tool_call>`, `</tool_call>`, etc.) are ONLY recognized on protocol scaffolding segments
//! (`allow_special = true`). Untrusted user/system/assistant/tool text is ALWAYS encoded with
//! `allow_special = false` so literal `<think>` or `<|im_end|>` in user text stays ordinary text
//! tokenized continuously with its surrounding context.

use anyhow::{bail, Context, Result};
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use base64::Engine;
use fancy_regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

// Exact Qwen4 control / special token IDs verified from `tokenizer_config.json`:
pub const QWEN4_NUM_BASE_TOKENS: usize = 248_044;
pub const QWEN4_NUM_RESERVED_SPECIAL: usize = 276;
pub const QWEN4_VOCAB_SIZE: usize = QWEN4_NUM_BASE_TOKENS + QWEN4_NUM_RESERVED_SPECIAL; // 248_320

pub const QWEN4_TOK_ENDOFTEXT: u32 = 248_044;
pub const QWEN4_TOK_IM_START: u32 = 248_045;
pub const QWEN4_TOK_IM_END: u32 = 248_046;
pub const QWEN4_TOK_OBJECT_REF_START: u32 = 248_047;
pub const QWEN4_TOK_OBJECT_REF_END: u32 = 248_048;
pub const QWEN4_TOK_BOX_START: u32 = 248_049;
pub const QWEN4_TOK_BOX_END: u32 = 248_050;
pub const QWEN4_TOK_QUAD_START: u32 = 248_051;
pub const QWEN4_TOK_QUAD_END: u32 = 248_052;
pub const QWEN4_TOK_VISION_START: u32 = 248_053;
pub const QWEN4_TOK_VISION_END: u32 = 248_054;
pub const QWEN4_TOK_VISION_PAD: u32 = 248_055;
pub const QWEN4_TOK_IMAGE_PAD: u32 = 248_056;
pub const QWEN4_TOK_VIDEO_PAD: u32 = 248_057;
pub const QWEN4_TOK_TOOL_CALL_OPEN: u32 = 248_058;
pub const QWEN4_TOK_TOOL_CALL_CLOSE: u32 = 248_059;
pub const QWEN4_TOK_FIM_PREFIX: u32 = 248_060;
pub const QWEN4_TOK_FIM_MIDDLE: u32 = 248_061;
pub const QWEN4_TOK_FIM_SUFFIX: u32 = 248_062;
pub const QWEN4_TOK_FIM_PAD: u32 = 248_063;
pub const QWEN4_TOK_REPO_NAME: u32 = 248_064;
pub const QWEN4_TOK_FILE_SEP: u32 = 248_065;
pub const QWEN4_TOK_TOOL_RESP_OPEN: u32 = 248_066;
pub const QWEN4_TOK_TOOL_RESP_CLOSE: u32 = 248_067;
pub const QWEN4_TOK_THINK_OPEN: u32 = 248_068;
pub const QWEN4_TOK_THINK_CLOSE: u32 = 248_069;
pub const QWEN4_TOK_AUDIO_START: u32 = 248_070;
pub const QWEN4_TOK_AUDIO_END: u32 = 248_071;
pub const QWEN4_TOK_TTS_PAD: u32 = 248_072;
pub const QWEN4_TOK_TTS_TEXT_BOS: u32 = 248_073;
pub const QWEN4_TOK_TTS_TEXT_EOD: u32 = 248_074;
pub const QWEN4_TOK_TTS_TEXT_BOS_SINGLE: u32 = 248_075;
pub const QWEN4_TOK_AUDIO_PAD: u32 = 248_076;
pub const QWEN4_TOK_MASK: u32 = 248_077; // DFlash 2 mask token

/// Exact Qwen4 pre-tokenization regex from `tokenization_qwen4.py` / `tokenizer_config.json`.
pub const QWEN4_PRETOKENIZE_PAT: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

/// Exact Qwen4 tiktoken BPE tokenizer with strict control-token separation.
pub struct Qwen4Tokenizer {
    encoder: HashMap<Vec<u8>, u32>,
    decoder: Vec<Vec<u8>>,
    special_tokens: HashMap<String, u32>,
    pat_re: Regex,
    special_re: Regex,
    num_base_tokens: usize,
}

impl Qwen4Tokenizer {
    /// Load `tiktoken.model` and `tokenizer_config.json` from a Qwen4 model directory.
    pub fn from_model_dir(model_dir: impl AsRef<Path>) -> Result<Self> {
        let dir = model_dir.as_ref();
        let vocab_path = dir.join("tiktoken.model");
        let cfg_path = dir.join("tokenizer_config.json");

        let raw_vocab = std::fs::read_to_string(&vocab_path)
            .with_context(|| format!("failed to read {}", vocab_path.display()))?;

        let mut encoder = HashMap::with_capacity(QWEN4_NUM_BASE_TOKENS + 16);
        let mut base_entries: Vec<(u32, Vec<u8>)> = Vec::with_capacity(QWEN4_NUM_BASE_TOKENS);

        for (line_no, line) in raw_vocab.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let mut it = trimmed.split_whitespace();
            let b64 = it
                .next()
                .with_context(|| format!("missing base64 token on line {}", line_no + 1))?;
            let rank_str = it
                .next()
                .with_context(|| format!("missing rank on line {}", line_no + 1))?;
            let bytes = BASE64_STANDARD
                .decode(b64)
                .with_context(|| format!("invalid base64 on line {}", line_no + 1))?;
            let rank: u32 = rank_str
                .parse()
                .with_context(|| format!("invalid rank '{rank_str}' on line {}", line_no + 1))?;
            encoder.insert(bytes.clone(), rank);
            base_entries.push((rank, bytes));
        }

        let num_base_tokens = base_entries.len();
        let final_vocab_size = num_base_tokens + QWEN4_NUM_RESERVED_SPECIAL;
        if final_vocab_size != QWEN4_VOCAB_SIZE {
            bail!(
                "unexpected Qwen4 vocabulary size: {} base + {} reserved = {} (expected {})",
                num_base_tokens,
                QWEN4_NUM_RESERVED_SPECIAL,
                final_vocab_size,
                QWEN4_VOCAB_SIZE
            );
        }

        let mut decoder: Vec<Vec<u8>> = vec![Vec::new(); final_vocab_size];
        for (rank, bytes) in base_entries {
            let idx = rank as usize;
            if idx >= num_base_tokens {
                bail!("tiktoken rank {rank} out of range 0..{num_base_tokens}");
            }
            decoder[idx] = bytes;
        }

        // Parse known special tokens from tokenizer_config.json
        let mut known_specials: HashMap<u32, String> = HashMap::new();
        let mut pat_str = QWEN4_PRETOKENIZE_PAT.to_string();
        if cfg_path.exists() {
            let cfg_raw = std::fs::read(&cfg_path)
                .with_context(|| format!("failed to read {}", cfg_path.display()))?;
            let cfg_val: Value = serde_json::from_slice(&cfg_raw)
                .with_context(|| format!("failed to parse {}", cfg_path.display()))?;
            if let Some(p) = cfg_val.get("pretokenize_regex").and_then(|v| v.as_str()) {
                pat_str = p.to_string();
            }
            if let Some(atd) = cfg_val
                .get("added_tokens_decoder")
                .and_then(|v| v.as_object())
            {
                for (id_str, ent) in atd {
                    let id: u32 = id_str
                        .parse()
                        .with_context(|| format!("invalid added_tokens_decoder id '{id_str}'"))?;
                    let content = ent
                        .get("content")
                        .and_then(|v| v.as_str())
                        .or_else(|| ent.as_str())
                        .with_context(|| format!("missing content for special token {id}"))?;
                    known_specials.insert(id, content.to_string());
                }
            }
        }

        let mut special_tokens: HashMap<String, u32> =
            HashMap::with_capacity(QWEN4_NUM_RESERVED_SPECIAL);
        let mut special_strings: Vec<String> = Vec::with_capacity(QWEN4_NUM_RESERVED_SPECIAL);
        for tid in num_base_tokens..final_vocab_size {
            let id = tid as u32;
            let text = known_specials
                .remove(&id)
                .unwrap_or_else(|| format!("<|reserved_token_{id}|>"));
            decoder[tid] = text.as_bytes().to_vec();
            special_tokens.insert(text.clone(), id);
            special_strings.push(text);
        }

        // Longest-first alternation so any prefix special token never shadows a longer match.
        special_strings.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        let special_alt = special_strings
            .iter()
            .map(|s| fancy_regex::escape(s))
            .collect::<Vec<_>>()
            .join("|");

        let pat_re = Regex::new(&pat_str)
            .with_context(|| format!("failed to compile Qwen4 pretokenize regex: {pat_str}"))?;
        let special_re = Regex::new(&special_alt)
            .context("failed to compile Qwen4 special-token regex")?;

        Ok(Self {
            encoder,
            decoder,
            special_tokens,
            pat_re,
            special_re,
            num_base_tokens,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.decoder.len()
    }

    pub fn num_base_tokens(&self) -> usize {
        self.num_base_tokens
    }

    pub fn special_tokens(&self) -> &HashMap<String, u32> {
        &self.special_tokens
    }

    /// Encode plain text with ALL special-token matching DISABLED (`allow_special = false`).
    /// Exact byte-pair merge identical to `tiktoken.Encoding.encode(text, disallowed_special=())`.
    pub fn encode_ordinary(&self, text: &str) -> Result<Vec<u32>> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        for m in self.pat_re.find_iter(text) {
            let mat = m.map_err(|e| anyhow::anyhow!("regex match error: {e}"))?;
            let piece = mat.as_str().as_bytes();
            if let Some(&id) = self.encoder.get(piece) {
                out.push(id);
            } else {
                self.byte_pair_encode(piece, &mut out)?;
            }
        }
        Ok(out)
    }

    /// Encode text recognizing all Qwen4 special/control tokens (`allow_special = true`).
    /// Exact match to `tiktoken.Encoding.encode(text, allowed_special="all")`.
    pub fn encode_with_special(&self, text: &str) -> Result<Vec<u32>> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        let mut start = 0usize;
        while start < text.len() {
            let next_sp = self
                .special_re
                .find_from_pos(text, start)
                .map_err(|e| anyhow::anyhow!("special regex error: {e}"))?;
            match next_sp {
                Some(m) => {
                    if m.start() > start {
                        let plain = &text[start..m.start()];
                        out.extend_from_slice(&self.encode_ordinary(plain)?);
                    }
                    let tok_id = *self
                        .special_tokens
                        .get(m.as_str())
                        .with_context(|| format!("unregistered special token '{}'", m.as_str()))?;
                    out.push(tok_id);
                    start = m.end();
                }
                None => {
                    out.extend_from_slice(&self.encode_ordinary(&text[start..])?);
                    break;
                }
            }
        }
        Ok(out)
    }

    /// Matches `TokenizerProtocol.tokenize_segment(text, allow_special=...)`.
    pub fn tokenize_segment(&self, text: &str, allow_special: bool) -> Result<Vec<u32>> {
        if allow_special {
            self.encode_with_special(text)
        } else {
            self.encode_ordinary(text)
        }
    }

    /// Decode token IDs back to UTF-8 text (lossy replacement for incomplete byte sequences).
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        let mut buf = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            let idx = id as usize;
            if idx >= self.decoder.len() {
                bail!("token id {id} out of range 0..{}", self.decoder.len());
            }
            if skip_special_tokens && idx >= self.num_base_tokens {
                continue;
            }
            buf.extend_from_slice(&self.decoder[idx]);
        }
        Ok(String::from_utf8_lossy(&buf).into_owned())
    }

    /// Decode raw bytes for a single token ID (exact match to `decode_single_token_bytes`).
    pub fn decode_single_token_bytes(&self, id: u32) -> Result<&[u8]> {
        self.decoder
            .get(id as usize)
            .map(Vec::as_slice)
            .with_context(|| format!("token id {id} out of range"))
    }

    /// Exact tiktoken greedy lowest-rank BPE merge (`_byte_pair_merge`).
    fn byte_pair_encode(&self, piece: &[u8], out: &mut Vec<u32>) -> Result<()> {
        debug_assert!(piece.len() >= 2);
        // `parts` stores `(byte_offset, rank_of_merged_pair_at_this_pos)`.
        // Length starts at `piece.len() + 1` with sentinel `(piece.len(), u32::MAX)`.
        let mut parts: Vec<(usize, u32)> = Vec::with_capacity(piece.len() + 1);
        let mut min_rank: (u32, usize) = (u32::MAX, usize::MAX);
        for i in 0..piece.len() - 1 {
            let rank = self
                .encoder
                .get(&piece[i..i + 2])
                .copied()
                .unwrap_or(u32::MAX);
            if rank < min_rank.0 {
                min_rank = (rank, i);
            }
            parts.push((i, rank));
        }
        parts.push((piece.len() - 1, u32::MAX));
        parts.push((piece.len(), u32::MAX));

        let get_rank = |parts: &[(usize, u32)], i: usize| -> u32 {
            if i + 3 < parts.len() {
                self.encoder
                    .get(&piece[parts[i].0..parts[i + 3].0])
                    .copied()
                    .unwrap_or(u32::MAX)
            } else {
                u32::MAX
            }
        };

        while min_rank.0 != u32::MAX {
            let i = min_rank.1;
            if i > 0 {
                parts[i - 1].1 = get_rank(&parts, i - 1);
            }
            parts[i].1 = get_rank(&parts, i);
            parts.remove(i + 1);

            min_rank = (u32::MAX, usize::MAX);
            for (idx, &(_, r)) in parts[..parts.len() - 1].iter().enumerate() {
                if r < min_rank.0 {
                    min_rank = (r, idx);
                }
            }
        }

        for w in parts.windows(2) {
            let slice = &piece[w[0].0..w[1].0];
            let id = *self
                .encoder
                .get(slice)
                .with_context(|| format!("missing BPE token for bytes {:?}", slice))?;
            out.push(id);
        }
        Ok(())
    }
}

// ============================================================================
// Exact Qwen4 Chat Encoding Protocol (`encoding_qwen4.py`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Qwen4ReasoningEffort {
    XHigh,
    High,
    Low,
    Off,
}

impl Qwen4ReasoningEffort {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::XHigh => "xhigh",
            Self::High => "high",
            Self::Low => "low",
            Self::Off => "off",
        }
    }

    pub fn parse_str(s: &str) -> Result<Self> {
        match s {
            "xhigh" => Ok(Self::XHigh),
            "high" => Ok(Self::High),
            "low" => Ok(Self::Low),
            "off" => Ok(Self::Off),
            other => bail!(
                "unsupported reasoning_effort value: {other:?}, expected one of (\"xhigh\", \"high\", \"low\", \"off\")"
            ),
        }
    }

    pub fn instruction(self) -> String {
        format!("Reasoning effort is set to {}.", self.as_str())
    }
}

/// Normalize `(enable_thinking, reasoning_effort)` using the exact `THINKING_MAPPING`
/// table in `encoding_qwen4.py`.
pub fn qwen4_normalize_thinking_controls(
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
) -> Result<Qwen4ReasoningEffort> {
    let effort = match reasoning_effort {
        None => None,
        Some(s) => Some(Qwen4ReasoningEffort::parse_str(s)?),
    };
    match (enable_thinking, effort) {
        (None, None) | (Some(true), None) => Ok(Qwen4ReasoningEffort::High),
        (None, Some(e)) => Ok(e),
        (Some(false), None) | (Some(false), Some(Qwen4ReasoningEffort::Off)) => {
            Ok(Qwen4ReasoningEffort::Off)
        }
        (Some(true), Some(Qwen4ReasoningEffort::Low)) => Ok(Qwen4ReasoningEffort::Low),
        (Some(true), Some(Qwen4ReasoningEffort::High)) => Ok(Qwen4ReasoningEffort::High),
        (Some(true), Some(Qwen4ReasoningEffort::XHigh)) => Ok(Qwen4ReasoningEffort::XHigh),
        _ => bail!(
            "conflict thinking settings: enable_thinking={enable_thinking:?}, reasoning_effort={reasoning_effort:?}"
        ),
    }
}

/// One contiguous segment of a rendered Qwen4 conversation (exact mirror of `EncodeSegment`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4EncodeSegment {
    pub text: String,
    pub allow_special: bool,
    pub trainable: bool,
    pub tag: String,
}

/// OpenAI-compatible message representation for Qwen4 chat encoding.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen4ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<Value>,
    #[serde(default)]
    pub reasoning_content: Option<Value>,
    #[serde(default)]
    pub reasoning: Option<Value>,
    #[serde(default)]
    pub tool_calls: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
}

/// Options for `Qwen4ChatEncoder::encode`.
#[derive(Debug, Clone)]
pub struct Qwen4ChatOptions<'a> {
    pub add_generation_prompt: bool,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<&'a str>,
    pub preserve_thinking: Option<bool>,
    pub strict_arguments: bool,
    pub reorder_tool_results: bool,
}

impl Default for Qwen4ChatOptions<'_> {
    fn default() -> Self {
        Self {
            add_generation_prompt: true,
            enable_thinking: None,
            reasoning_effort: None,
            preserve_thinking: Some(true),
            strict_arguments: true,
            reorder_tool_results: true,
        }
    }
}

/// Format a `serde_json::Value` identically to Python's `json.dumps(v, ensure_ascii=False)`
/// (default separators `", "` and `": "`).
fn json_dumps_py(v: &Value) -> String {
    match v {
        Value::Null => "null".to_string(),
        Value::Bool(b) => if *b { "true" } else { "false" }.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => serde_json::to_string(s).unwrap(),
        Value::Array(arr) => {
            let mut out = String::from("[");
            for (i, elem) in arr.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&json_dumps_py(elem));
            }
            out.push(']');
            out
        }
        Value::Object(map) => {
            let mut out = String::from("{");
            for (i, (k, val)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&serde_json::to_string(k).unwrap());
                out.push_str(": ");
                out.push_str(&json_dumps_py(val));
            }
            out.push('}');
            out
        }
    }
}

fn value_as_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => json_dumps_py(other),
    }
}

fn reasoning_to_text(v: Option<&Value>) -> String {
    let Some(val) = v else {
        return String::new();
    };
    match val {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        Value::Array(parts) => {
            let mut out = String::new();
            for p in parts {
                match p {
                    Value::String(s) => out.push_str(s),
                    Value::Object(obj) => {
                        let ptype = obj.get("type").and_then(|x| x.as_str());
                        if ptype.is_none() || ptype == Some("text") {
                            if let Some(t) = obj.get("text").and_then(|x| x.as_str()) {
                                out.push_str(t);
                            }
                        } else {
                            out.push_str(&value_as_text(p));
                        }
                    }
                    other => out.push_str(&value_as_text(other)),
                }
            }
            out
        }
        other => value_as_text(other),
    }
}

fn sp(segs: &mut Vec<Qwen4EncodeSegment>, text: impl Into<String>, tag: &str, trainable: bool) {
    let text = text.into();
    if text.is_empty() {
        return;
    }
    segs.push(Qwen4EncodeSegment {
        text,
        allow_special: true,
        trainable,
        tag: tag.to_string(),
    });
}

fn dt(segs: &mut Vec<Qwen4EncodeSegment>, text: impl Into<String>, tag: &str, trainable: bool) {
    let text = text.into();
    if text.is_empty() {
        return;
    }
    segs.push(Qwen4EncodeSegment {
        text,
        allow_special: false,
        trainable,
        tag: tag.to_string(),
    });
}

fn normalize_tools(tools: Option<&[Value]>) -> Result<Vec<Value>> {
    let Some(list) = tools else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(list.len());
    for t in list {
        let Some(obj) = t.as_object() else {
            bail!("unsupported tool spec: {t}");
        };
        if obj.get("type").and_then(|v| v.as_str()) == Some("function") && obj.contains_key("function")
        {
            out.push(t.clone());
        } else if let Some(func) = obj.get("function") {
            let mut m = Map::new();
            m.insert("type".to_string(), Value::String("function".to_string()));
            m.insert("function".to_string(), func.clone());
            out.push(Value::Object(m));
        } else {
            let mut m = Map::new();
            m.insert("type".to_string(), Value::String("function".to_string()));
            m.insert("function".to_string(), t.clone());
            out.push(Value::Object(m));
        }
    }
    Ok(out)
}

fn tool_call_id_index(tool_calls: Option<&[Value]>) -> HashMap<String, (usize, Option<String>)> {
    let mut idx = HashMap::new();
    let Some(tcs) = tool_calls else {
        return idx;
    };
    for (pos0, tc) in tcs.iter().enumerate() {
        let pos = pos0 + 1;
        let Some(obj) = tc.as_object() else {
            continue;
        };
        let Some(cid_val) = obj.get("id") else {
            continue;
        };
        if cid_val.is_null() {
            continue;
        }
        let key = match cid_val {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        };
        if idx.contains_key(&key) {
            continue;
        }
        let name = obj
            .get("function")
            .and_then(|f| f.as_object())
            .and_then(|f| f.get("name"))
            .and_then(|v| v.as_str())
            .or_else(|| obj.get("name").and_then(|v| v.as_str()))
            .map(ToOwned::to_owned);
        idx.insert(key, (pos, name));
    }
    idx
}

fn reorder_tool_results(messages: Vec<Qwen4ChatMessage>) -> Vec<Qwen4ChatMessage> {
    let mut out = Vec::with_capacity(messages.len());
    let mut id_index: HashMap<String, (usize, Option<String>)> = HashMap::new();
    let mut i = 0usize;
    let n = messages.len();
    while i < n {
        if messages[i].role == "assistant" {
            id_index = tool_call_id_index(messages[i].tool_calls.as_deref());
            out.push(messages[i].clone());
            i += 1;
            continue;
        }
        if messages[i].role != "tool" {
            out.push(messages[i].clone());
            i += 1;
            continue;
        }
        let mut run: Vec<(Option<usize>, usize, Qwen4ChatMessage, Option<String>)> = Vec::new();
        let mut off = 0usize;
        let mut unresolved = false;
        while i < n && messages[i].role == "tool" {
            let tm = messages[i].clone();
            let cid = tm.tool_call_id.as_deref().or(tm.id.as_deref());
            match cid.and_then(|k| id_index.get(k)) {
                Some((pos, name)) => run.push((Some(*pos), off, tm, name.clone())),
                None => {
                    unresolved = true;
                    run.push((None, off, tm, None));
                }
            }
            off += 1;
            i += 1;
        }
        if unresolved {
            out.extend(run.into_iter().map(|t| t.2));
        } else {
            run.sort_by_key(|t| (t.0.unwrap(), t.1));
            for (_, _, mut tm, name) in run {
                if let Some(n_str) = name {
                    if tm.name.is_some() {
                        tm.name = Some(n_str);
                    }
                }
                out.push(tm);
            }
        }
    }
    out
}

fn extract_image_url_from_part(obj: &Map<String, Value>) -> Option<String> {
    obj.get("image_url")
        .and_then(|iu| iu.get("url").and_then(|v| v.as_str()).or_else(|| iu.as_str()))
        .or_else(|| obj.get("url").and_then(|v| v.as_str()))
        .or_else(|| obj.get("image").and_then(|v| v.as_str()))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

fn render_content(
    segs: &mut Vec<Qwen4EncodeSegment>,
    content: Option<&Value>,
    tag: &str,
    trainable: bool,
    image_urls_out: Option<&mut Vec<String>>,
    strict_image_only: bool,
) -> Result<()> {
    let Some(val) = content else {
        return Ok(());
    };
    let mut image_urls_out = image_urls_out;
    match val {
        Value::Null => Ok(()),
        Value::String(s) => {
            dt(segs, s, tag, trainable);
            Ok(())
        }
        Value::Array(parts) => {
            for part in parts {
                if let Some(s) = part.as_str() {
                    dt(segs, s, tag, trainable);
                    continue;
                }
                let Some(obj) = part.as_object() else {
                    dt(segs, value_as_text(part), tag, trainable);
                    continue;
                };
                let ptype = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
                match ptype {
                    "text" => {
                        let t = obj.get("text").and_then(|v| v.as_str()).unwrap_or("");
                        dt(segs, t, tag, trainable);
                    }
                    "image" | "image_url" => {
                        if let Some(urls) = image_urls_out.as_deref_mut() {
                            match extract_image_url_from_part(obj) {
                                Some(u) => urls.push(u),
                                None if strict_image_only => {
                                    bail!("image content part is missing a non-empty url");
                                }
                                None => {}
                            }
                        } else if strict_image_only && extract_image_url_from_part(obj).is_none() {
                            bail!("image content part is missing a non-empty url");
                        }
                        sp(
                            segs,
                            "<|vision_start|><|image_pad|><|vision_end|>",
                            &format!("{tag}/image"),
                            false,
                        );
                    }
                    "video" | "video_url" => {
                        if strict_image_only {
                            bail!("unsupported media content part type {ptype:?}; only text and image_url are supported");
                        }
                        sp(
                            segs,
                            "<|vision_start|><|video_pad|><|vision_end|>",
                            &format!("{tag}/video"),
                            false,
                        );
                    }
                    "audio" | "audio_url" => {
                        if strict_image_only {
                            bail!("unsupported media content part type {ptype:?}; only text and image_url are supported");
                        }
                        sp(
                            segs,
                            "<|audio_start|><|audio_pad|><|audio_end|>",
                            &format!("{tag}/audio"),
                            false,
                        );
                    }
                    other => bail!("unsupported content part type: {other:?}"),
                }
            }
            Ok(())
        }
        other => {
            dt(segs, value_as_text(other), tag, trainable);
            Ok(())
        }
    }
}

fn render_tools_block(segs: &mut Vec<Qwen4EncodeSegment>, tools_norm: &[Value]) {
    sp(
        segs,
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
        "tools/prose",
        false,
    );
    for t in tools_norm {
        dt(segs, json_dumps_py(t), "tools/schema", false);
        sp(segs, "\n", "tools/sep", false);
    }
    sp(
        segs,
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
        "tools/prose2",
        false,
    );
    sp(segs, "<tool_call>\n", "tools/ex", false);
    dt(
        segs,
        "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n",
        "tools/ex",
        false,
    );
    sp(segs, "</tool_call>", "tools/ex", false);
}

fn normalize_tool_arguments(
    arguments: Option<&Value>,
    strict: bool,
) -> Result<Vec<(String, Value)>> {
    let Some(val) = arguments else {
        return Ok(Vec::new());
    };
    let parsed: Value = match val {
        Value::Null => return Ok(Vec::new()),
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Ok(Vec::new());
            }
            match serde_json::from_str::<Value>(trimmed) {
                Ok(v) => v,
                Err(_) if !strict => return Ok(vec![(String::new(), val.clone())]),
                Err(e) => bail!("tool arguments not valid JSON ({s:?}): {e}"),
            }
        }
        other => other.clone(),
    };
    match parsed {
        Value::Object(map) => Ok(map.into_iter().collect()),
        Value::Array(items) => {
            let mut pairs = Vec::new();
            for item in items {
                match item {
                    Value::Object(m) => pairs.extend(m.into_iter()),
                    other if strict => {
                        bail!("list argument element must be object, got {other}")
                    }
                    _ => {}
                }
            }
            Ok(pairs)
        }
        other if strict => bail!("unsupported arguments type: {other}"),
        other => Ok(vec![(String::new(), other)]),
    }
}

fn tool_call_segments(
    tc: &Value,
    strict_arguments: bool,
    trainable: bool,
) -> Result<Vec<Qwen4EncodeSegment>> {
    let obj = tc
        .as_object()
        .context("tool_call entry must be a JSON object")?;
    let (name, args_val) = if let Some(func) = obj.get("function").and_then(|v| v.as_object()) {
        (
            func.get("name").and_then(|v| v.as_str()).unwrap_or(""),
            func.get("arguments"),
        )
    } else {
        (
            obj.get("name").and_then(|v| v.as_str()).unwrap_or(""),
            obj.get("arguments"),
        )
    };
    let pairs = normalize_tool_arguments(args_val, strict_arguments)?;
    let mut body = format!("<function={name}>\n");
    for (k, v) in pairs {
        body.push_str("<parameter=");
        body.push_str(&k);
        body.push_str(">\n");
        body.push_str(&value_as_text(&v));
        body.push_str("\n</parameter>\n");
    }
    body.push_str("</function>\n");
    Ok(vec![
        Qwen4EncodeSegment {
            text: "<tool_call>\n".to_string(),
            allow_special: true,
            trainable,
            tag: "tc/open".to_string(),
        },
        Qwen4EncodeSegment {
            text: body,
            allow_special: false,
            trainable,
            tag: "tc/body".to_string(),
        },
        Qwen4EncodeSegment {
            text: "</tool_call>".to_string(),
            allow_special: true,
            trainable,
            tag: "tc/close".to_string(),
        },
    ])
}

/// Build the exact `Qwen4EncodeSegment` IR matching `Qwen4ChatEncoder.encode(...)`.
pub fn encode_qwen4_chat_segments(
    messages: &[Qwen4ChatMessage],
    tools: Option<&[Value]>,
    opts: &Qwen4ChatOptions<'_>,
) -> Result<Vec<Qwen4EncodeSegment>> {
    let (segs, _) = encode_qwen4_chat_segments_with_media(messages, tools, opts, false)?;
    Ok(segs)
}

/// Build the exact `Qwen4EncodeSegment` IR AND extract image URLs in the **exact post-reordered**
/// `<|image_pad|>` order (after `reorder_tool_results`!). When `strict_image_only == true` (server mode),
/// rejects unsupported `video`/`audio` parts and image parts with missing/empty URLs (QA-5 D15).
pub fn encode_qwen4_chat_segments_with_media(
    messages: &[Qwen4ChatMessage],
    tools: Option<&[Value]>,
    opts: &Qwen4ChatOptions<'_>,
    strict_image_only: bool,
) -> Result<(Vec<Qwen4EncodeSegment>, Vec<String>)> {
    let effort = qwen4_normalize_thinking_controls(opts.enable_thinking, opts.reasoning_effort)?;
    let preserve = opts.preserve_thinking.unwrap_or(true);

    let mut msgs: Vec<Qwen4ChatMessage> = messages.to_vec();
    for m in &mut msgs {
        if m.role == "developer" {
            m.role = "system".to_string();
        }
        if !matches!(m.role.as_str(), "system" | "user" | "assistant" | "tool") {
            bail!("unsupported message role: {:?}", m.role);
        }
        if m.reasoning_content.is_none() && m.reasoning.is_some() {
            m.reasoning_content = m.reasoning.take();
        }
    }

    if !preserve {
        if let Some(last_user) = msgs.iter().rposition(|m| m.role == "user") {
            for (i, m) in msgs.iter_mut().enumerate() {
                if i < last_user && m.role == "assistant" {
                    m.reasoning_content = Some(Value::Array(Vec::new()));
                }
            }
        }
    }

    if opts.reorder_tool_results {
        msgs = reorder_tool_results(msgs);
    }

    let tools_norm = normalize_tools(tools)?;

    // Prepend reasoning effort system instruction
    msgs.insert(
        0,
        Qwen4ChatMessage {
            role: "system".to_string(),
            content: Some(Value::String(effort.instruction())),
            reasoning_content: None,
            reasoning: None,
            tool_calls: None,
            tool_call_id: None,
            id: None,
            name: None,
        },
    );

    let tools_target = if !tools_norm.is_empty() {
        if msgs.first().is_some_and(|m| m.role == "system") {
            Some(0usize)
        } else {
            msgs.insert(
                0,
                Qwen4ChatMessage {
                    role: "system".to_string(),
                    content: Some(Value::String(String::new())),
                    reasoning_content: None,
                    reasoning: None,
                    tool_calls: None,
                    tool_call_id: None,
                    id: None,
                    name: None,
                },
            );
            Some(0usize)
        }
    } else {
        None
    };

    let mut segs: Vec<Qwen4EncodeSegment> = Vec::with_capacity(msgs.len() * 5 + 8);
    let mut image_urls: Vec<String> = Vec::new();
    for (i, m) in msgs.iter().enumerate() {
        match m.role.as_str() {
            "system" => {
                sp(&mut segs, "<|im_start|>system\n", "sys/role", false);
                let mut content_segs = Vec::new();
                render_content(
                    &mut content_segs,
                    m.content.as_ref(),
                    "sys/content",
                    false,
                    Some(&mut image_urls),
                    strict_image_only,
                )?;
                let has_text = content_segs.iter().any(|s| !s.text.is_empty());
                segs.extend(content_segs);
                if tools_target == Some(i) {
                    if has_text {
                        sp(&mut segs, "\n\n", "sys/sep", false);
                    }
                    render_tools_block(&mut segs, &tools_norm);
                }
                sp(&mut segs, "<|im_end|>\n", "sys/role", false);
            }
            "user" => {
                sp(&mut segs, "<|im_start|>user\n", "user/role", false);
                render_content(
                    &mut segs,
                    m.content.as_ref(),
                    "user/content",
                    false,
                    Some(&mut image_urls),
                    strict_image_only,
                )?;
                sp(&mut segs, "<|im_end|>\n", "user/role", false);
            }
            "tool" => {
                sp(&mut segs, "<|im_start|>tool\n", "tool/role", false);
                render_content(
                    &mut segs,
                    m.content.as_ref(),
                    "tool/content",
                    false,
                    Some(&mut image_urls),
                    strict_image_only,
                )?;
                sp(&mut segs, "\n<|im_end|>\n", "tool/role", false);
            }
            "assistant" => {
                sp(&mut segs, "<|im_start|>assistant\n", "asst/role", false);
                let mut content_block = Vec::new();
                render_content(
                    &mut content_block,
                    m.content.as_ref(),
                    "asst/content",
                    true,
                    Some(&mut image_urls),
                    strict_image_only,
                )?;
                for seg in &mut content_block {
                    if seg.text.is_empty() {
                        continue;
                    }
                    if seg.allow_special {
                        break;
                    }
                    seg.text = seg.text.trim_start().to_string();
                    if !seg.text.is_empty() {
                        break;
                    }
                }
                for seg in content_block.iter_mut().rev() {
                    if seg.text.is_empty() {
                        continue;
                    }
                    if seg.allow_special {
                        break;
                    }
                    seg.text = seg.text.trim_end().to_string();
                    if !seg.text.is_empty() {
                        break;
                    }
                }
                sp(&mut segs, "<think>", "asst/think", true);
                let rtxt = reasoning_to_text(m.reasoning_content.as_ref());
                dt(&mut segs, rtxt.trim(), "asst/think", true);
                sp(&mut segs, "</think>", "asst/think", true);
                segs.extend(content_block);
                if let Some(ref tcs) = m.tool_calls {
                    for tc in tcs {
                        segs.extend(tool_call_segments(tc, opts.strict_arguments, true)?);
                    }
                }
                sp(&mut segs, "<|im_end|>", "asst/role", true);
                sp(&mut segs, "\n", "asst/role", false);
            }
            other => bail!("unsupported message role: {other:?}"),
        }
    }

    if opts.add_generation_prompt {
        sp(&mut segs, "<|im_start|>assistant\n", "gen", false);
        sp(&mut segs, "<think>", "gen", false);
        if effort == Qwen4ReasoningEffort::Off {
            sp(&mut segs, "</think>", "gen", false);
        }
    }

    Ok((segs, image_urls))
}

impl Qwen4Tokenizer {
    /// Convert rendered `Qwen4EncodeSegment`s to exact token IDs.
    pub fn encode_segments(&self, segments: &[Qwen4EncodeSegment]) -> Result<Vec<u32>> {
        let mut ids = Vec::with_capacity(segments.len() * 8);
        for seg in segments {
            if !seg.text.is_empty() {
                ids.extend_from_slice(&self.tokenize_segment(&seg.text, seg.allow_special)?);
            }
        }
        Ok(ids)
    }

    /// Render and tokenize a Qwen4 conversation end-to-end (exact mirror of
    /// `Qwen4ChatEncoder.render_tokens` / `Qwen4Tokenizer.apply_chat_template(..., tokenize=True)`).
    pub fn render_chat_tokens(
        &self,
        messages: &[Qwen4ChatMessage],
        tools: Option<&[Value]>,
        opts: &Qwen4ChatOptions<'_>,
    ) -> Result<Vec<u32>> {
        let segs = encode_qwen4_chat_segments(messages, tools, opts)?;
        self.encode_segments(&segs)
    }
}

/// Parsed tool call produced by `parse_qwen4_assistant_response_ids`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Qwen4ParsedToolCall {
    pub name: String,
    pub arguments: BTreeMap<String, Value>,
}

/// Parsed assistant response body produced by `parse_qwen4_assistant_response_ids`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Qwen4ParsedAssistantResponse {
    pub reasoning_content: Option<String>,
    pub content: Option<String>,
    pub tool_calls: Vec<Qwen4ParsedToolCall>,
}

fn parse_qwen4_tool_parameters(body: &str) -> BTreeMap<String, Value> {
    let mut args = BTreeMap::new();
    let mut rest = body;
    while let Some(open_pos) = rest.find("<parameter=") {
        let after_open = &rest[open_pos + "<parameter=".len()..];
        let Some(gt_pos) = after_open.find('>') else {
            break;
        };
        let key = &after_open[..gt_pos];
        let after_gt = &after_open[gt_pos + 1..];
        let val_start = if let Some(s) = after_gt.strip_prefix("\r\n") {
            s
        } else if let Some(s) = after_gt.strip_prefix('\n') {
            s
        } else {
            break;
        };
        let close_tag_lf = "\n</parameter>";
        let close_tag_crlf = "\r\n</parameter>";
        let (val_str, next_rest) = match (val_start.find(close_tag_crlf), val_start.find(close_tag_lf))
        {
            (Some(c), Some(l)) if c < l => (&val_start[..c], &val_start[c + close_tag_crlf.len()..]),
            (Some(c), None) => (&val_start[..c], &val_start[c + close_tag_crlf.len()..]),
            (_, Some(l)) => (&val_start[..l], &val_start[l + close_tag_lf.len()..]),
            (None, None) => break,
        };
        let parsed_val = serde_json::from_str::<Value>(val_str)
            .unwrap_or_else(|_| Value::String(val_str.to_string()));
        args.insert(key.to_string(), parsed_val);
        rest = next_rest;
    }
    args
}

/// Exact Rust port of `parse_assistant_response_ids(token_ids, tokenizer)` from `encoding_qwen4.py`.
/// Boundaries are delimited strictly by control token IDs (never re-encoding text).
pub fn parse_qwen4_assistant_response_ids(
    token_ids: &[u32],
    tokenizer: &Qwen4Tokenizer,
) -> Result<Qwen4ParsedAssistantResponse> {
    let ids = match token_ids.iter().position(|&id| id == QWEN4_TOK_IM_END) {
        Some(end) => &token_ids[..end],
        None => token_ids,
    };

    let close_after = |tag_id: u32, tag_name: &str, start: usize| -> Result<usize> {
        ids[start..]
            .iter()
            .position(|&id| id == tag_id)
            .map(|off| start + off)
            .ok_or_else(|| {
                anyhow::anyhow!("incomplete assistant block: missing {tag_name} control ID")
            })
    };

    let mut reasoning_content = None;
    let mut start = 0usize;
    if ids.first() == Some(&QWEN4_TOK_THINK_OPEN) {
        let close = close_after(QWEN4_TOK_THINK_CLOSE, "</think>", 1)?;
        reasoning_content = Some(tokenizer.decode(&ids[1..close], false)?);
        start = close + 1;
    }

    let first_tc = ids[start..]
        .iter()
        .position(|&id| id == QWEN4_TOK_TOOL_CALL_OPEN)
        .map(|off| start + off)
        .unwrap_or(ids.len());

    let prefix = tokenizer.decode(&ids[start..first_tc], false)?;
    let mut result = Qwen4ParsedAssistantResponse {
        reasoning_content,
        content: if prefix.is_empty() {
            None
        } else {
            Some(prefix)
        },
        tool_calls: Vec::new(),
    };

    if first_tc == ids.len() {
        return Ok(result);
    }

    let mut pos = first_tc;
    while pos < ids.len() {
        let close = close_after(QWEN4_TOK_TOOL_CALL_CLOSE, "</tool_call>", pos + 1)?;
        let inner = tokenizer.decode(&ids[pos + 1..close], false)?;
        let after_nl = inner
            .strip_prefix("\r\n")
            .or_else(|| inner.strip_prefix('\n'))
            .context("invalid tool-call function/parameter markup: missing leading newline")?;
        let after_fn = after_nl
            .strip_prefix("<function=")
            .context("invalid tool-call function/parameter markup: missing <function=")?;
        let gt_pos = after_fn
            .find('>')
            .context("invalid tool-call function/parameter markup: missing >")?;
        let fn_name = &after_fn[..gt_pos];
        let rest_after_name = after_fn[gt_pos + 1..]
            .strip_prefix("\r\n")
            .or_else(|| after_fn[gt_pos + 1..].strip_prefix('\n'))
            .context("invalid tool-call function/parameter markup: missing newline after function")?;
        let body = rest_after_name
            .strip_suffix("</function>\r\n")
            .or_else(|| rest_after_name.strip_suffix("</function>\n"))
            .context("invalid tool-call function/parameter markup: missing </function>")?;

        result.tool_calls.push(Qwen4ParsedToolCall {
            name: fn_name.to_string(),
            arguments: parse_qwen4_tool_parameters(body),
        });

        pos = ids[close + 1..]
            .iter()
            .position(|&id| id == QWEN4_TOK_TOOL_CALL_OPEN)
            .map(|off| close + 1 + off)
            .unwrap_or(ids.len());
    }

    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn qwen4_model_dir() -> Option<PathBuf> {
        let dir = PathBuf::from(
            std::env::var("QWEN4_MODEL_DIR")
                .unwrap_or_else(|_| "./models/Qwen4-35B-A3B-NVFP4".to_string()),
        );
        dir.exists().then_some(dir)
    }

    #[test]
    fn test_qwen4_thinking_control_normalization() {
        assert_eq!(
            qwen4_normalize_thinking_controls(None, None).unwrap(),
            Qwen4ReasoningEffort::High
        );
        assert_eq!(
            qwen4_normalize_thinking_controls(Some(false), None).unwrap(),
            Qwen4ReasoningEffort::Off
        );
        assert_eq!(
            qwen4_normalize_thinking_controls(Some(true), Some("xhigh")).unwrap(),
            Qwen4ReasoningEffort::XHigh
        );
        assert!(qwen4_normalize_thinking_controls(Some(false), Some("high")).is_err());
        assert!(qwen4_normalize_thinking_controls(Some(true), Some("off")).is_err());
        assert!(qwen4_normalize_thinking_controls(None, Some("medium")).is_err());
    }

    #[test]
    fn test_qwen4_tokenizer_exact_against_readme_and_python_oracle() {
        let Some(model_dir) = qwen4_model_dir() else {
            return;
        };
        let tok = Qwen4Tokenizer::from_model_dir(&model_dir)
            .expect("failed to load Qwen4Tokenizer from checkpoint");
        assert_eq!(tok.vocab_size(), QWEN4_VOCAB_SIZE);

        // 1. Exact README-tokenizer.md <think> user-message edge case!
        let readme_msgs = vec![Qwen4ChatMessage {
            role: "user".to_string(),
            content: Some(Value::String(
                "Write a Python function to merge two sorted linked lists. <think>".to_string(),
            )),
            reasoning_content: None,
            reasoning: None,
            tool_calls: None,
            tool_call_id: None,
            id: None,
            name: None,
        }];
        let readme_ids = tok
            .render_chat_tokens(
                &readme_msgs,
                Some(&[]),
                &Qwen4ChatOptions {
                    add_generation_prompt: true,
                    enable_thinking: None,
                    reasoning_effort: Some("high"),
                    preserve_thinking: Some(true),
                    ..Default::default()
                },
            )
            .unwrap();
        let expected_readme: Vec<u32> = vec![
            248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846,
            198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29,
            248046, 198, 248045, 74455, 198, 248068,
        ];
        assert_eq!(
            readme_ids, expected_readme,
            "README <think> user-text edge case mismatch"
        );
        // Verify user `<think>` became [361 (' <'), 26003 ('think'), 29 ('>')] while protocol `<think>` is 248068!
        assert_eq!(&readme_ids[27..30], &[361, 26003, 29]);
        assert_eq!(*readme_ids.last().unwrap(), QWEN4_TOK_THINK_OPEN);

        // 2. test_tokenization_qwen4.py regression checks:
        assert_eq!(
            tok.encode_ordinary("<|im_end|>").unwrap(),
            vec![27, 91, 316, 6018, 91, 29]
        );
        for (marker, &tid) in tok.special_tokens() {
            assert_eq!(tok.encode_with_special(marker).unwrap(), vec![tid]);
            let lit = tok.encode_ordinary(marker).unwrap();
            assert!(
                !lit.contains(&tid),
                "ordinary encode must not emit control ID {tid} for {marker}"
            );
        }

        // 3. reasoning_effort == "off" appends empty <think></think>
        let off_ids = tok
            .render_chat_tokens(
                &readme_msgs,
                None,
                &Qwen4ChatOptions {
                    add_generation_prompt: true,
                    reasoning_effort: Some("off"),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(
            &off_ids[off_ids.len() - 2..],
            &[QWEN4_TOK_THINK_OPEN, QWEN4_TOK_THINK_CLOSE]
        );

        // 4. parse_assistant_response_ids round-trip
        let mut resp_ids = Vec::new();
        resp_ids.push(QWEN4_TOK_THINK_OPEN);
        resp_ids.extend_from_slice(&tok.encode_ordinary("Step 1: call tool.").unwrap());
        resp_ids.push(QWEN4_TOK_THINK_CLOSE);
        resp_ids.extend_from_slice(&tok.encode_ordinary("Calling now.").unwrap());
        resp_ids.extend_from_slice(&tok.encode_with_special("<tool_call>\n").unwrap());
        resp_ids.extend_from_slice(
            &tok.encode_ordinary(
                "<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n",
            )
            .unwrap(),
        );
        resp_ids.push(QWEN4_TOK_TOOL_CALL_CLOSE);
        resp_ids.push(QWEN4_TOK_IM_END);

        let parsed = parse_qwen4_assistant_response_ids(&resp_ids, &tok).unwrap();
        assert_eq!(
            parsed.reasoning_content.as_deref(),
            Some("Step 1: call tool.")
        );
        assert_eq!(parsed.content.as_deref(), Some("Calling now."));
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "get_weather");
        assert_eq!(
            parsed.tool_calls[0].arguments.get("city"),
            Some(&Value::String("Paris".into()))
        );
        assert_eq!(
            parsed.tool_calls[0].arguments.get("days"),
            Some(&Value::Number(3.into()))
        );

        // 5. Cross-check directly against Python `encoding_qwen4.py` oracle if venv python is available!
        let venv_py = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join(".venv/bin/python3");
        if venv_py.exists() {
            let py_script = r#"
import sys, json, importlib.util
from pathlib import Path
import tiktoken
from tiktoken.load import load_tiktoken_bpe

model_dir = Path(sys.argv[1])
cfg = json.loads((model_dir / "tokenizer_config.json").read_text())
known = {int(k): v["content"] for k, v in cfg["added_tokens_decoder"].items()}
ranks = load_tiktoken_bpe(str(model_dir / "tiktoken.model"))
n_base = len(ranks)
specials = {known.get(i, f"<|reserved_token_{i}|>"): i for i in range(n_base, n_base + 276)}
pat_str = cfg["pretokenize_regex"]
enc = tiktoken.Encoding(name="tiktoken.model", pat_str=pat_str, mergeable_ranks=ranks, special_tokens=specials)

spec = importlib.util.spec_from_file_location("encoding_qwen4", model_dir / "encoding_qwen4.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["encoding_qwen4"] = mod
spec.loader.exec_module(mod)

class TokAdapter:
    def tokenize_segment(self, text: str, *, allow_special: bool = False):
        return enc.encode(text, allowed_special="all") if allow_special else enc.encode(text, disallowed_special=())
    def decode(self, token_ids, **kwargs):
        return enc.decode([token_ids] if isinstance(token_ids, int) else token_ids)

tok = TokAdapter()
chat = mod.Qwen4ChatEncoder(tok)

msgs_multi = [
    {"role": "developer", "content": "Be concise."},
    {"role": "user", "content": "Q1 <|im_end|> <think>"},
    {"role": "assistant", "reasoning_content": "  old thought  ", "content": "  A1  "},
    {"role": "user", "content": "Q2"},
]
# Sorted keys so Rust serde_json::Map matches Python dict insertion order
tools = [{"function": {"description": "Get weather", "name": "get_weather", "parameters": {"properties": {"city": {"type": "string"}}, "type": "object"}}, "type": "function"}]
msgs_tools = [
    {"role": "user", "content": "Weather in Paris and Tokyo?"},
    {
        "role": "assistant",
        "reasoning_content": "Check both cities.",
        "content": "",
        "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}},
            {"id": "c2", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Tokyo\"}"}},
        ],
    },
    {"role": "tool", "tool_call_id": "c2", "content": "22C sunny"},
    {"role": "tool", "tool_call_id": "c1", "content": "15C rainy"},
]
out = {
    "multi_preserve_true": chat.render_tokens(msgs_multi, add_generation_prompt=True, reasoning_effort="xhigh", preserve_thinking=True),
    "multi_preserve_false": chat.render_tokens(msgs_multi, add_generation_prompt=True, reasoning_effort="xhigh", preserve_thinking=False),
    "tools_reordered": chat.render_tokens(msgs_tools, tools=tools, add_generation_prompt=True, reasoning_effort="low", preserve_thinking=True),
    "unicode_cjk": tok.tokenize_segment("hello 中文 🚀 e\u0301 line1\nline2  \t12345", allow_special=False),
    "aaa_im_end_bbb": tok.tokenize_segment("AAA<|im_end|>BBB", allow_special=False),
}
print(json.dumps(out))
"#;
            let output = std::process::Command::new(&venv_py)
                .args(["-B", "-c", py_script, model_dir.to_str().unwrap()])
                .output()
                .expect("failed to invoke Python oracle");
            assert!(
                output.status.success(),
                "Python oracle failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let oracle: BTreeMap<String, Vec<u32>> =
                serde_json::from_slice(&output.stdout).expect("invalid oracle JSON");

            let msgs_multi = vec![
                Qwen4ChatMessage {
                    role: "developer".into(),
                    content: Some(Value::String("Be concise.".into())),
                    reasoning_content: None,
                    reasoning: None,
                    tool_calls: None,
                    tool_call_id: None,
                    id: None,
                    name: None,
                },
                Qwen4ChatMessage {
                    role: "user".into(),
                    content: Some(Value::String("Q1 <|im_end|> <think>".into())),
                    reasoning_content: None,
                    reasoning: None,
                    tool_calls: None,
                    tool_call_id: None,
                    id: None,
                    name: None,
                },
                Qwen4ChatMessage {
                    role: "assistant".into(),
                    content: Some(Value::String("  A1  ".into())),
                    reasoning_content: Some(Value::String("  old thought  ".into())),
                    reasoning: None,
                    tool_calls: None,
                    tool_call_id: None,
                    id: None,
                    name: None,
                },
                Qwen4ChatMessage {
                    role: "user".into(),
                    content: Some(Value::String("Q2".into())),
                    reasoning_content: None,
                    reasoning: None,
                    tool_calls: None,
                    tool_call_id: None,
                    id: None,
                    name: None,
                },
            ];
            let rust_multi_true = tok
                .render_chat_tokens(
                    &msgs_multi,
                    None,
                    &Qwen4ChatOptions {
                        add_generation_prompt: true,
                        reasoning_effort: Some("xhigh"),
                        preserve_thinking: Some(true),
                        ..Default::default()
                    },
                )
                .unwrap();
            assert_eq!(rust_multi_true, oracle["multi_preserve_true"]);

            let rust_multi_false = tok
                .render_chat_tokens(
                    &msgs_multi,
                    None,
                    &Qwen4ChatOptions {
                        add_generation_prompt: true,
                        reasoning_effort: Some("xhigh"),
                        preserve_thinking: Some(false),
                        ..Default::default()
                    },
                )
                .unwrap();
            assert_eq!(rust_multi_false, oracle["multi_preserve_false"]);

            let tools: Vec<Value> = vec![serde_json::json!({
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}}
                    }
                }
            })];
            let msgs_tools = vec![
                Qwen4ChatMessage {
                    role: "user".into(),
                    content: Some(Value::String("Weather in Paris and Tokyo?".into())),
                    reasoning_content: None,
                    reasoning: None,
                    tool_calls: None,
                    tool_call_id: None,
                    id: None,
                    name: None,
                },
                Qwen4ChatMessage {
                    role: "assistant".into(),
                    content: Some(Value::String(String::new())),
                    reasoning_content: Some(Value::String("Check both cities.".into())),
                    reasoning: None,
                    tool_calls: Some(vec![
                        serde_json::json!({"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}),
                        serde_json::json!({"id": "c2", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Tokyo\"}"}}),
                    ]),
                    tool_call_id: None,
                    id: None,
                    name: None,
                },
                Qwen4ChatMessage {
                    role: "tool".into(),
                    content: Some(Value::String("22C sunny".into())),
                    reasoning_content: None,
                    reasoning: None,
                    tool_calls: None,
                    tool_call_id: Some("c2".into()),
                    id: None,
                    name: None,
                },
                Qwen4ChatMessage {
                    role: "tool".into(),
                    content: Some(Value::String("15C rainy".into())),
                    reasoning_content: None,
                    reasoning: None,
                    tool_calls: None,
                    tool_call_id: Some("c1".into()),
                    id: None,
                    name: None,
                },
            ];
            let rust_tools = tok
                .render_chat_tokens(
                    &msgs_tools,
                    Some(&tools),
                    &Qwen4ChatOptions {
                        add_generation_prompt: true,
                        reasoning_effort: Some("low"),
                        preserve_thinking: Some(true),
                        ..Default::default()
                    },
                )
                .unwrap();
            assert_eq!(rust_tools, oracle["tools_reordered"]);

            assert_eq!(
                tok.encode_ordinary("hello 中文 🚀 e\u{0301} line1\nline2  \t12345")
                    .unwrap(),
                oracle["unicode_cjk"]
            );
            assert_eq!(
                tok.encode_ordinary("AAA<|im_end|>BBB").unwrap(),
                oracle["aaa_im_end_bbb"]
            );
        }
    }
}
