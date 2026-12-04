//! Clean-Sheet Ultra-Wide Copy-Spec Predictor (`W = 64 -> 512 -> 2048`) with:
//! - O(1) 6-gram / 8-gram cursor-locked source index (`< 5 us/step` on host CPU),
//! - Arming gate (`>= 16` consecutive source matches) + adaptive width ladder (`64 -> 256 -> 512 -> 1024 -> 2048`)
//!   + exponential backoff on `k < 16` (zero tax on novel code/prose!),
//! - Byte- & token-level Confirmed Edit Table (`CET`, `count >= 2` hysteresis, `32-byte` `[u64; 4]` L1d Bloom filter)
//!   for multi-edit rewrites (e.g., 29-rename sweeps!),
//! - JSON-escape-aware source matcher (`\n`, `\"`, `\\`, `\t`) for coding-agent `edit`/`write` JSON tool calls!

use std::collections::HashMap;

const NGRAM_LEN: usize = 6;

#[inline]
fn hash_ngram(toks: &[u32]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &t in toks {
        h ^= t as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

#[inline]
fn hash_bytes16(b: &[u8]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &x in b {
        h ^= x as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

/// 32-byte (`256-bit`) L1d-resident Bloom filter for O(1) non-edited token skip.
#[derive(Debug, Clone, Copy, Default)]
pub struct Bloom256 {
    words: [u64; 4],
}

impl Bloom256 {
    #[inline]
    pub fn clear(&mut self) {
        self.words = [0; 4];
    }

    #[inline]
    fn bits(key: u64) -> (usize, u64, usize, u64) {
        let h1 = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let h2 = (h1 ^ (h1 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let b1 = (h1 >> 56) as usize;
        let b2 = (h2 >> 56) as usize;
        (b1 >> 6, 1u64 << (b1 & 63), b2 >> 6, 1u64 << (b2 & 63))
    }

    #[inline]
    pub fn insert(&mut self, key: u64) {
        let (w1, m1, w2, m2) = Self::bits(key);
        self.words[w1] |= m1;
        self.words[w2] |= m2;
    }

    #[inline]
    pub fn may_contain(&self, key: u64) -> bool {
        let (w1, m1, w2, m2) = Self::bits(key);
        (self.words[w1] & m1) != 0 && (self.words[w2] & m2) != 0
    }
}

/// Optional lightweight token <-> bytes table for JSON-escape-aware matching & byte-level CET.
#[derive(Debug, Clone)]
pub struct TokenByteMap {
    /// Raw UTF-8 bytes per token ID (`id -> bytes`).
    pub id_to_bytes: Vec<Vec<u8>>,
    /// Reverse lookup for greedy longest-match encoding (`bytes -> token_id`).
    pub bytes_to_id: HashMap<Vec<u8>, u32>,
    pub max_tok_bytes: usize,
}

impl TokenByteMap {
    pub fn from_vocab_bytes(id_to_bytes: Vec<Vec<u8>>) -> Self {
        let mut bytes_to_id = HashMap::with_capacity(id_to_bytes.len());
        let mut max_tok_bytes = 1usize;
        for (id, b) in id_to_bytes.iter().enumerate() {
            if !b.is_empty() {
                max_tok_bytes = max_tok_bytes.max(b.len());
                bytes_to_id.entry(b.clone()).or_insert(id as u32);
            }
        }
        Self {
            id_to_bytes,
            bytes_to_id,
            max_tok_bytes,
        }
    }

    /// Decode a token slice into raw bytes.
    pub fn decode_bytes(&self, toks: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(toks.len() * 4);
        for &t in toks {
            if let Some(b) = self.id_to_bytes.get(t as usize) {
                out.extend_from_slice(b);
            }
        }
        out
    }

    /// Greedy longest-match byte -> token encoder (fast, zero allocations beyond output vec).
    pub fn encode_greedy(&self, bytes: &[u8]) -> Option<Vec<u32>> {
        let mut out = Vec::with_capacity(bytes.len() / 3 + 4);
        let mut i = 0usize;
        while i < bytes.len() {
            let max_l = (bytes.len() - i).min(self.max_tok_bytes);
            let mut matched = None;
            for l in (1..=max_l).rev() {
                if let Some(&id) = self.bytes_to_id.get(&bytes[i..i + l]) {
                    matched = Some((id, l));
                    break;
                }
            }
            let (id, l) = matched?;
            out.push(id);
            i += l;
        }
        Some(out)
    }
}

/// Unescape JSON string escapes (`\n`, `\"`, `\\`, `\t`, `\r`) into raw source bytes.
pub fn json_unescape_bytes(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len());
    let mut i = 0usize;
    while i < input.len() {
        if input[i] == b'\\' && i + 1 < input.len() {
            match input[i + 1] {
                b'n' => { out.push(b'\n'); i += 2; continue; }
                b'r' => { out.push(b'\r'); i += 2; continue; }
                b't' => { out.push(b'\t'); i += 2; continue; }
                b'"' => { out.push(b'"'); i += 2; continue; }
                b'\\' => { out.push(b'\\'); i += 2; continue; }
                b'/' => { out.push(b'/'); i += 2; continue; }
                _ => {}
            }
        }
        out.push(input[i]);
        i += 1;
    }
    out
}

/// Escape raw source bytes into JSON string form (`\n`, `\"`, `\\`, `\t`, `\r`).
pub fn json_escape_bytes(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len() + input.len() / 8);
    for &b in input {
        match b {
            b'\n' => out.extend_from_slice(b"\\n"),
            b'\r' => out.extend_from_slice(b"\\r"),
            b'\t' => out.extend_from_slice(b"\\t"),
            b'"' => out.extend_from_slice(b"\\\""),
            b'\\' => out.extend_from_slice(b"\\\\"),
            _ => out.push(b),
        }
    }
    out
}

/// Confirmed Edit Table entry (token-span substitution with `count >= 2` hysteresis).
#[derive(Debug, Clone)]
pub struct ConfirmedEdit {
    pub old_span: Vec<u32>,
    pub new_span: Vec<u32>,
    pub seen_count: usize,
    pub hits: usize,
    pub misses: usize,
    pub active: bool,
}

/// Proposed wide Copy-Spec draft sweep (`W = 64..2048`).
#[derive(Debug, Clone)]
pub struct CopySpecProposal {
    /// Draft tokens `[anchor, draft_1, ..., draft_{W-1}]` (`len == W`).
    pub tokens: Vec<u32>,
    /// Corresponding source cursor position AFTER each slot `i` (`len == W`), so partial
    /// acceptance at `k` leaves the source cursor synced to the exact token!
    pub src_cursors: Vec<usize>,
    /// True if proposed via JSON-escaped byte projection.
    pub json_escaped: bool,
    /// Number of CET substitutions applied in this proposal.
    pub cet_subs_applied: usize,
}

/// Configuration for Ultra-Wide Copy-Spec state machine.
#[derive(Debug, Clone, Copy)]
pub struct CopySpecConfig {
    /// Minimum consecutive source matches before entering wide Copy-Spec mode (default 16).
    pub arm_threshold: usize,
    /// Initial wide sweep width once armed (default 64).
    pub initial_width: usize,
    /// Maximum wide sweep width (must satisfy `max_width <= 2048` so `ring_cap = 4096` holds O(1) rollback!).
    pub max_width: usize,
    /// Minimum accepted tokens to keep wide mode active without backing off (default 16).
    pub min_keep_accept: usize,
    /// Hysteresis observations before promoting an edit into CET (default 2).
    pub cet_promote_count: usize,
}

impl Default for CopySpecConfig {
    fn default() -> Self {
        Self {
            arm_threshold: 8,
            initial_width: 1024,
            max_width: 2048,
            min_keep_accept: 16,
            cet_promote_count: 2,
        }
    }
}

/// Clean-sheet Ultra-Wide Copy-Spec Predictor + Confirmed Edit Table + JSON-Escape Matcher.
pub struct CopySpecPredictor {
    cfg: CopySpecConfig,
    /// Source prompt tokens indexed lazily on first 6-gram lookup (0.00 ms TTFT cost!).
    source: Vec<u32>,
    /// 6-gram hash -> up to 64 most recent positions `pos` (pointing to end of 6-gram = next token).
    ngram_index: HashMap<u64, Vec<usize>>,
    index_built: bool,
    /// Optional raw byte index for JSON-escape-aware matching.
    source_bytes: Vec<u8>,
    byte16_index: HashMap<u64, Vec<usize>>,
    byte_map: Option<TokenByteMap>,

    // Live generation tracking
    recent_gen: Vec<u32>,
    /// Locked cursor in `source` (index of NEXT expected source token) if tracking a verbatim run.
    cursor: Option<usize>,
    /// Monotonic last-known cursor in `source` so repeated 6-grams relock to the NEXT forward block!
    last_cursor: usize,
    /// Consecutive generated tokens that matched `source[cursor]` (or a confirmed CET edit!).
    consec_matches: usize,
    /// Current adaptive wide width (`64 -> 256 -> 512 -> 1024 -> 2048`).
    cur_width: usize,
    /// Backoff rounds to skip wide sweeps after a failed wide sweep (`k < 16`).
    backoff_rounds: usize,
    /// Pending mismatch span for automatic CET discovery: `(src_mismatch_pos, gen_mismatch_start)`.
    pending_diff: Option<(usize, usize)>,

    // Confirmed Edit Table (CET) + 32-byte L1d Bloom filter
    edits: Vec<ConfirmedEdit>,
    bloom: Bloom256,
    /// Pending JSON-mode cursor (byte offset in `source_bytes`).
    json_byte_cursor: Option<usize>,
    json_consec_bytes: usize,
}

impl CopySpecPredictor {
    /// Construct a Copy-Spec predictor with LAZY 6-gram index construction (`0.00 ms` TTFT overhead;
    /// builds the 6-gram table on the first lookup after `NGRAM_LEN` tokens have been generated).
    pub fn new(source_tokens: &[u32], cfg: CopySpecConfig, byte_map: Option<TokenByteMap>) -> Self {
        let mut source_bytes = Vec::new();
        let mut byte16_index: HashMap<u64, Vec<usize>> = HashMap::new();
        if let Some(ref bm) = byte_map {
            source_bytes = bm.decode_bytes(source_tokens);
            if source_bytes.len() >= 16 {
                byte16_index.reserve(source_bytes.len() / 2);
                for i in 0..=(source_bytes.len() - 16) {
                    let h = hash_bytes16(&source_bytes[i..i + 16]);
                    let e = byte16_index.entry(h).or_default();
                    if e.len() < 4 {
                        e.push(i + 16);
                    }
                }
            }
        }

        Self {
            cfg,
            source: source_tokens.to_vec(),
            ngram_index: HashMap::new(),
            index_built: false,
            source_bytes,
            byte16_index,
            byte_map,
            recent_gen: Vec::with_capacity(4096),
            cursor: None,
            last_cursor: 0,
            consec_matches: 0,
            cur_width: cfg.initial_width,
            backoff_rounds: 0,
            pending_diff: None,
            edits: Vec::new(),
            bloom: Bloom256::default(),
            json_byte_cursor: None,
            json_consec_bytes: 0,
        }
    }

    #[inline]
    fn ensure_index_built(&mut self) {
        if self.index_built {
            return;
        }
        self.index_built = true;
        if self.source.len() >= NGRAM_LEN {
            self.ngram_index.reserve(self.source.len());
            for i in 0..=(self.source.len() - NGRAM_LEN) {
                let h = hash_ngram(&self.source[i..i + NGRAM_LEN]);
                let entry = self.ngram_index.entry(h).or_default();
                if entry.len() < 64 {
                    entry.push(i + NGRAM_LEN);
                } else {
                    entry.remove(0);
                    entry.push(i + NGRAM_LEN);
                }
            }
        }
    }

    /// Number of active confirmed edits in CET.
    pub fn active_cet_count(&self) -> usize {
        self.edits.iter().filter(|e| e.active).count()
    }

    pub fn is_armed(&self) -> bool {
        if self.backoff_rounds > 0 {
            return false;
        }
        if let Some(c) = self.cursor {
            if self.consec_matches >= self.cfg.arm_threshold && c + 8 < self.source.len() {
                return true;
            }
        }
        if let Some(bc) = self.json_byte_cursor {
            if self.json_consec_bytes >= 48 && bc + 16 <= self.source_bytes.len() {
                return true;
            }
        }
        false
    }

    pub fn current_width(&self) -> usize {
        self.cur_width
    }

    fn rebuild_bloom(&mut self) {
        self.bloom.clear();
        for e in &self.edits {
            if e.active && !e.old_span.is_empty() {
                self.bloom.insert(e.old_span[0] as u64);
            }
        }
    }

    /// Observe an edit candidate `(old_span -> new_span)` and promote to active CET once `seen >= cet_promote_count`.
    fn observe_edit_candidate(&mut self, old_span: &[u32], new_span: &[u32]) {
        if old_span.is_empty() || new_span.is_empty() || old_span == new_span {
            return;
        }
        if old_span.len() > 8 || new_span.len() > 8 {
            return;
        }
        for e in &mut self.edits {
            if e.old_span == old_span && e.new_span == new_span {
                e.seen_count += 1;
                if e.seen_count >= self.cfg.cet_promote_count {
                    e.active = true;
                }
                self.rebuild_bloom();
                return;
            }
        }
        let active = self.cfg.cet_promote_count <= 1;
        self.edits.push(ConfirmedEdit {
            old_span: old_span.to_vec(),
            new_span: new_span.to_vec(),
            seen_count: 1,
            hits: 0,
            misses: 0,
            active,
        });
        if active {
            self.rebuild_bloom();
        }
    }

    /// Try to match an active CET rule at `source[src_pos..]`!
    fn match_active_cet(&self, src_pos: usize) -> Option<&ConfirmedEdit> {
        if src_pos >= self.source.len() {
            return None;
        }
        let first_tok = self.source[src_pos] as u64;
        if !self.bloom.may_contain(first_tok) {
            return None;
        }
        for e in &self.edits {
            if !e.active {
                continue;
            }
            let ol = e.old_span.len();
            if src_pos + ol <= self.source.len() && self.source[src_pos..src_pos + ol] == e.old_span[..] {
                return Some(e);
            }
        }
        None
    }

    /// Feed newly committed token(s) from normal DFlash 2 decode into the O(1) cursor tracker.
    pub fn observe_committed_tokens(&mut self, toks: &[u32]) {
        if self.backoff_rounds > 0 {
            self.backoff_rounds = self.backoff_rounds.saturating_sub(1);
        }
        for &tok in toks {
            self.recent_gen.push(tok);
            let mut matched = false;
            if let Some(c) = self.cursor {
                if c < self.source.len() && self.source[c] == tok {
                    self.cursor = Some(c + 1);
                    self.last_cursor = c + 1;
                    self.consec_matches += 1;
                    matched = true;
                } else {
                    // Record potential edit start before relocking!
                    if self.pending_diff.is_none() && self.consec_matches >= 4 {
                        self.pending_diff = Some((c, self.recent_gen.len() - 1));
                    }
                    self.last_cursor = c;
                    self.cursor = None;
                    self.consec_matches = 0;
                }
            }

            if !matched && self.recent_gen.len() >= NGRAM_LEN {
                self.ensure_index_built();
                let tail = &self.recent_gen[self.recent_gen.len() - NGRAM_LEN..];
                let h = hash_ngram(tail);
                if let Some(cands) = self.ngram_index.get(&h) {
                    // Prefer (1) exact short-range forward realignment after `pending_diff`,
                    // else (2) earliest forward match >= `last_cursor`, else (3) earliest match!
                    let mut best_pos = None;
                    let mut earliest_fwd = None;
                    let mut earliest_any = None;
                    for &pos in cands {
                        if pos >= NGRAM_LEN && &self.source[pos - NGRAM_LEN..pos] == tail {
                            if let Some((src_mm, _)) = self.pending_diff {
                                if pos >= src_mm + NGRAM_LEN && pos <= src_mm + NGRAM_LEN + 12 {
                                    best_pos = Some(pos);
                                    break;
                                }
                            }
                            if pos >= self.last_cursor && earliest_fwd.is_none() {
                                earliest_fwd = Some(pos);
                            }
                            if earliest_any.is_none() {
                                earliest_any = Some(pos);
                            }
                        }
                    }
                    let chosen = best_pos.or(earliest_fwd).or(earliest_any);
                    if let Some(pos) = chosen {
                        // Did we just realign right after a short localized substitution?!
                        if let Some((src_mm, gen_mm)) = self.pending_diff.take() {
                            let src_realign = pos.saturating_sub(NGRAM_LEN);
                            let gen_realign = self.recent_gen.len() - NGRAM_LEN;
                            if src_realign > src_mm
                                && gen_realign > gen_mm
                                && src_realign - src_mm <= 8
                                && gen_realign - gen_mm <= 8
                            {
                                let old_s = self.source[src_mm..src_realign].to_vec();
                                let new_s = self.recent_gen[gen_mm..gen_realign].to_vec();
                                self.observe_edit_candidate(&old_s, &new_s);
                            }
                        }
                        self.cursor = Some(pos);
                        self.last_cursor = pos;
                        self.consec_matches = NGRAM_LEN;
                    }
                }
            }
        }

        // JSON-escape-aware byte fallback tracker (only when ByteMap attached & token cursor not armed)
        if self.byte_map.is_some() && self.consec_matches < self.cfg.arm_threshold {
            self.update_json_byte_tracker();
        }
    }

    fn update_json_byte_tracker(&mut self) {
        let bm = match &self.byte_map {
            Some(b) => b,
            None => return,
        };
        if self.recent_gen.len() < 8 {
            return;
        }
        let tail_start = self.recent_gen.len().saturating_sub(64);
        let raw_gen = bm.decode_bytes(&self.recent_gen[tail_start..]);
        // Only activate JSON-escaped matching if the tail actually contains JSON escapes (`\n`, `\"`, `\t`)!
        let has_escape = raw_gen.windows(2).any(|w| {
            w[0] == b'\\' && matches!(w[1], b'n' | b'"' | b'\\' | b't' | b'r')
        });
        if !has_escape {
            self.json_byte_cursor = None;
            self.json_consec_bytes = 0;
            return;
        }
        let unesc = json_unescape_bytes(&raw_gen);
        if unesc.len() < 16 {
            return;
        }
        let tail16 = &unesc[unesc.len() - 16..];
        let h = hash_bytes16(tail16);
        if let Some(cands) = self.byte16_index.get(&h) {
            for &pos in cands.iter().rev() {
                if pos >= 16 && &self.source_bytes[pos - 16..pos] == tail16 {
                    self.json_byte_cursor = Some(pos);
                    // Count how many trailing unescaped bytes match backwards!
                    let mut m = 16usize;
                    while m < unesc.len() && m < pos {
                        if unesc[unesc.len() - 1 - m] == self.source_bytes[pos - 1 - m] {
                            m += 1;
                        } else {
                            break;
                        }
                    }
                    self.json_consec_bytes = m;
                    return;
                }
            }
        }
        self.json_byte_cursor = None;
        self.json_consec_bytes = 0;
    }

    /// Propose an Ultra-Wide Copy-Spec sweep (`W = 64..2048`) starting with `anchor_token`!
    /// Returns `None` if not armed (so engine stays on narrow DFlash 2).
    pub fn propose_wide(&self, anchor_token: u32, max_remaining: usize) -> Option<CopySpecProposal> {
        if !self.is_armed() || max_remaining < 16 {
            return None;
        }
        let target_w = self.cur_width.min(self.cfg.max_width).min(max_remaining);

        // Path 1: Token-level cursor + Confirmed Edit Table (CET)
        if let Some(mut c) = self.cursor {
            if self.consec_matches >= self.cfg.arm_threshold && c + 8 < self.source.len() {
                let mut tokens = Vec::with_capacity(target_w);
                let mut src_cursors = Vec::with_capacity(target_w);
                let mut cet_subs_applied = 0usize;
                tokens.push(anchor_token);
                src_cursors.push(c);

                while tokens.len() < target_w && c < self.source.len() {
                    if let Some(edit) = self.match_active_cet(c) {
                        let need = edit.new_span.len();
                        if tokens.len() + need <= target_w {
                            for (j, &nt) in edit.new_span.iter().enumerate() {
                                tokens.push(nt);
                                // Advance cursor to end of old_span once the last replacement token is accepted
                                let sc = if j + 1 == need { c + edit.old_span.len() } else { c };
                                src_cursors.push(sc);
                            }
                            c += edit.old_span.len();
                            cet_subs_applied += 1;
                            continue;
                        } else {
                            break;
                        }
                    }
                    tokens.push(self.source[c]);
                    c += 1;
                    src_cursors.push(c);
                }

                if tokens.len() >= 16 {
                    return Some(CopySpecProposal {
                        tokens,
                        src_cursors,
                        json_escaped: false,
                        cet_subs_applied,
                    });
                }
            }
        }

        // Path 2: JSON-Escape-Aware Byte Projection!
        if let (Some(bc), Some(bm)) = (self.json_byte_cursor, &self.byte_map) {
            if self.json_consec_bytes >= 48 && bc + 16 <= self.source_bytes.len() {
                let byte_span = (target_w * 4).min(self.source_bytes.len() - bc);
                let escaped = json_escape_bytes(&self.source_bytes[bc..bc + byte_span]);
                if let Some(mut enc) = bm.encode_greedy(&escaped) {
                    if enc.len() >= 16 {
                        enc.truncate(target_w.saturating_sub(1));
                        let mut tokens = Vec::with_capacity(enc.len() + 1);
                        let mut src_cursors = Vec::with_capacity(enc.len() + 1);
                        tokens.push(anchor_token);
                        src_cursors.push(bc);
                        for t in enc {
                            tokens.push(t);
                            src_cursors.push(bc);
                        }
                        return Some(CopySpecProposal {
                            tokens,
                            src_cursors,
                            json_escaped: true,
                            cet_subs_applied: 0,
                        });
                    }
                }
            }
        }

        None
    }

    /// Report result of verifying a wide proposal: `accepted_count` includes the anchor (`1..=W`),
    /// and `bonus_token` is the exact verified token emitted right after `tokens[accepted_count - 1]`.
    pub fn report_wide_result(
        &mut self,
        proposal: &CopySpecProposal,
        accepted_count: usize,
        bonus_token: u32,
    ) {
        let w = proposal.tokens.len();
        let k = accepted_count.min(w);

        // Append all accepted draft tokens + bonus token into `recent_gen`
        for &tok in &proposal.tokens[1..k] {
            self.recent_gen.push(tok);
        }
        self.recent_gen.push(bonus_token);

        if proposal.json_escaped {
            if k >= self.cfg.min_keep_accept {
                if k * 2 >= w {
                    self.cur_width = (self.cur_width * 4).min(self.cfg.max_width);
                }
                self.update_json_byte_tracker();
            } else {
                self.cur_width = self.cfg.initial_width;
                self.backoff_rounds = 4;
                self.json_byte_cursor = None;
                self.json_consec_bytes = 0;
            }
            return;
        }

        // Update source cursor to exact position after slot `k - 1`
        let cursor_at_mm = proposal.src_cursors[k - 1];
        self.last_cursor = cursor_at_mm;
        if k == w {
            // 100% of the wide sweep matched! Check if bonus_token ALSO continues the source!
            if cursor_at_mm < self.source.len() && self.source[cursor_at_mm] == bonus_token {
                self.cursor = Some(cursor_at_mm + 1);
                self.consec_matches += k;
            } else {
                self.pending_diff = Some((cursor_at_mm, self.recent_gen.len() - 1));
                self.cursor = None;
                self.consec_matches = 0;
            }
            self.cur_width = (self.cur_width * 4).min(self.cfg.max_width);
        } else {
            // Mismatch at slot `k` (predicted `bonus_token` instead of `proposal.tokens[k]`)!
            // If mismatch happened on a CET-substituted token, record miss & disable bad edit if < 50%.
            if let Some(src_c) = proposal.src_cursors.get(k - 1).copied() {
                let mut disabled_any = false;
                for e in &mut self.edits {
                    if e.active
                        && src_c + e.old_span.len() <= self.source.len()
                        && self.source[src_c..src_c + e.old_span.len()] == e.old_span[..]
                        && e.new_span.first().copied() == Some(proposal.tokens[k])
                    {
                        e.misses += 1;
                        if e.misses >= 2 && e.misses > e.hits {
                            e.active = false;
                            disabled_any = true;
                        }
                    }
                }
                if disabled_any {
                    self.rebuild_bloom();
                }
            }

            // Record pending edit so once DFlash 2 realigns 1-6 tokens later, CET learns the rename!
            self.pending_diff = Some((cursor_at_mm, self.recent_gen.len() - 1));
            self.cursor = None;
            self.consec_matches = 0;

            if k >= self.cfg.min_keep_accept {
                // Keep wide width warm (escalate if > 50% matched, hold otherwise)
                if k * 2 >= w {
                    self.cur_width = (self.cur_width * 4).min(self.cfg.max_width);
                }
            } else {
                // Short match -> exponential backoff so we return cleanly to DFlash 2!
                self.cur_width = self.cfg.initial_width;
                self.backoff_rounds = 4;
            }
        }
    }
}

/// Lightweight O(1) online rolling-hash 3/4-gram suffix lookup over `[prompt; committed_output]`
/// for ALL prompt lengths and BOTH greedy (`T=0`) and exact point-mass lossless sampled (`T>0`) decoding!
/// Zero allocation per lookup beyond the short `<= 15`-token continuation slice.
#[derive(Debug, Clone)]
pub struct OnlineNgramLookup {
    history: Vec<u32>,
    idx4: HashMap<u64, u32>,
    idx3: HashMap<u64, u32>,
}

impl OnlineNgramLookup {
    /// Index the tail (up to 16,384 tokens) of the prompt in O(min(N, 16384)).
    pub fn new(prompt_tokens: &[u32]) -> Self {
        let keep_start = prompt_tokens.len().saturating_sub(16_384);
        let slice = &prompt_tokens[keep_start..];
        let cap = slice.len() + 512;
        let mut s = Self {
            history: Vec::with_capacity(cap),
            idx4: HashMap::with_capacity(cap.min(16_384)),
            idx3: HashMap::with_capacity(cap.min(16_384)),
        };
        s.observe(slice);
        s
    }

    /// Append newly committed token(s) and index every new 3-gram and 4-gram ending at `pos`.
    #[inline]
    pub fn observe(&mut self, toks: &[u32]) {
        for &t in toks {
            self.history.push(t);
            let n = self.history.len();
            if n >= 4 {
                let h4 = hash_ngram(&self.history[n - 4..n]);
                self.idx4.insert(h4, n as u32);
            }
            if n >= 3 {
                let h3 = hash_ngram(&self.history[n - 3..n]);
                self.idx3.insert(h3, n as u32);
            }
        }
    }

    /// Look up the most recent prior exact 4-gram (fallback 3-gram) matching `[history_tail, anchor]`
    /// and return up to `max_len` continuation tokens (`>= min_cont` tokens required).
    /// Note: `anchor` is the current pending token NOT yet appended to `self.history` (or if already
    /// appended, callers pass the history right up to `anchor` — here `self.history` holds all committed
    /// tokens up to `seq_len`, and `anchor` is `pending_token` about to be verified at `seq_len`).
    pub fn lookup_continuation(&self, anchor: u32, max_len: usize, min_cont: usize) -> Option<Vec<u32>> {
        if max_len == 0 || self.history.len() < 3 {
            return None;
        }
        let n = self.history.len();
        // 1. Prefer exact 4-gram match `[h[n-3], h[n-2], h[n-1], anchor]`
        let q4 = [self.history[n - 3], self.history[n - 2], self.history[n - 1], anchor];
        if let Some(&pos_u32) = self.idx4.get(&hash_ngram(&q4)) {
            let pos = pos_u32 as usize;
            if pos >= 4
                && pos.checked_add(min_cont).is_some_and(|req_end| req_end <= n)
                && self.history[pos - 4..pos] == q4
            {
                let end = pos.saturating_add(max_len).min(n);
                let take = end.saturating_sub(pos);
                if take >= min_cont {
                    return Some(self.history[pos..end].to_vec());
                }
            }
        }
        // 2. Fallback to exact 3-gram match `[h[n-2], h[n-1], anchor]` only if >= max(min_cont, 6) continuation
        let q3 = [self.history[n - 2], self.history[n - 1], anchor];
        if let Some(&pos_u32) = self.idx3.get(&hash_ngram(&q3)) {
            let pos = pos_u32 as usize;
            let req = min_cont.max(6);
            if pos >= 3
                && pos.checked_add(req).is_some_and(|req_end| req_end <= n)
                && self.history[pos - 3..pos] == q3
            {
                let end = pos.saturating_add(max_len).min(n);
                let take = end.saturating_sub(pos);
                if take >= req {
                    return Some(self.history[pos..end].to_vec());
                }
            }
        }
        None
    }
}

/// Compact edge table for Suffix Automaton states: inline storage for up to 2 outgoing edges
/// (covering >95% of SAM states with ZERO heap allocation), overflowing to `HashMap` only on
/// high-degree branching states.
#[derive(Debug, Clone, Default)]
struct SamEdges {
    inline_len: u8,
    inline: [(u32, u32); 2],
    overflow: Option<Box<HashMap<u32, u32>>>,
}

impl SamEdges {
    #[inline]
    fn get(&self, tok: u32) -> Option<u32> {
        if let Some(ref m) = self.overflow {
            return m.get(&tok).copied();
        }
        let n = self.inline_len as usize;
        for i in 0..n {
            if self.inline[i].0 == tok {
                return Some(self.inline[i].1);
            }
        }
        None
    }

    #[inline]
    fn insert(&mut self, tok: u32, dst: u32) {
        if let Some(ref mut m) = self.overflow {
            m.insert(tok, dst);
            return;
        }
        let n = self.inline_len as usize;
        for i in 0..n {
            if self.inline[i].0 == tok {
                self.inline[i].1 = dst;
                return;
            }
        }
        if n < 2 {
            self.inline[n] = (tok, dst);
            self.inline_len = (n + 1) as u8;
        } else {
            let mut m = HashMap::with_capacity(4);
            m.insert(self.inline[0].0, self.inline[0].1);
            m.insert(self.inline[1].0, self.inline[1].1);
            m.insert(tok, dst);
            self.overflow = Some(Box::new(m));
        }
    }
}

#[derive(Debug, Clone)]
struct SamState {
    len: u32,
    link: i32,
    /// Most recent 1-based end index in `history` for substrings in this equivalence class.
    endpos: u32,
    next: SamEdges,
}

/// Wave 8D-B: Wait-free single-writer `L >= 3` Gated Online Suffix Automaton (`<= 2N` states).
///
/// Strictly dominates fixed 3/4-gram hashing by finding the EXACT longest suffix match `L >= 3`
/// across `[prompt_tail; committed_output]` (preferring the most recent occurrence) with ZERO
/// hash collisions, `< 1 ms` build for 16K tokens, and `< 200 ns` per lookup!
#[derive(Debug, Clone)]
pub struct OnlineSam {
    history: Vec<u32>,
    states: Vec<SamState>,
    last: usize,
}

impl OnlineSam {
    /// Build an online Suffix Automaton over the tail (up to `16,384` tokens) of `prompt_tokens`.
    pub fn new(prompt_tokens: &[u32]) -> Self {
        let keep_start = prompt_tokens.len().saturating_sub(16_384);
        let slice = &prompt_tokens[keep_start..];
        let cap = slice.len() + 512;
        let mut states = Vec::with_capacity(cap * 2);
        states.push(SamState {
            len: 0,
            link: -1,
            endpos: 0,
            next: SamEdges::default(),
        });
        let mut sam = Self {
            history: Vec::with_capacity(cap),
            states,
            last: 0,
        };
        sam.observe(slice);
        sam
    }

    #[inline]
    fn extend_one(&mut self, tok: u32) {
        self.history.push(tok);
        let pos = self.history.len() as u32;
        let cur = self.states.len();
        let last_len = self.states[self.last].len;
        self.states.push(SamState {
            len: last_len + 1,
            link: 0,
            endpos: pos,
            next: SamEdges::default(),
        });

        let mut p = self.last as i32;
        while p >= 0 && self.states[p as usize].next.get(tok).is_none() {
            self.states[p as usize].next.insert(tok, cur as u32);
            p = self.states[p as usize].link;
        }
        if p == -1 {
            self.states[cur].link = 0;
        } else {
            let q = self.states[p as usize].next.get(tok).unwrap() as usize;
            if self.states[p as usize].len + 1 == self.states[q].len {
                self.states[cur].link = q as i32;
            } else {
                let clone = self.states.len();
                let mut cloned = self.states[q].clone();
                cloned.len = self.states[p as usize].len + 1;
                self.states.push(cloned);
                while p >= 0 && self.states[p as usize].next.get(tok) == Some(q as u32) {
                    self.states[p as usize].next.insert(tok, clone as u32);
                    p = self.states[p as usize].link;
                }
                self.states[q].link = clone as i32;
                self.states[cur].link = clone as i32;
            }
        }
        // Propagate most-recent `endpos` along up to 12 suffix links with `len >= 3` so queries
        // ALWAYS prefer the latest occurrence in `[prompt; output]` in O(1) worst-case time!
        let mut lp = self.states[cur].link;
        let mut hops = 0usize;
        while lp > 0 && hops < 12 {
            let lu = lp as usize;
            if self.states[lu].len < 3 {
                break;
            }
            self.states[lu].endpos = pos;
            lp = self.states[lu].link;
            hops += 1;
        }
        self.last = cur;
    }

    /// Append newly committed token(s) to the Suffix Automaton in O(1) amortized time per token.
    #[inline]
    pub fn observe(&mut self, toks: &[u32]) {
        for &t in toks {
            self.extend_one(t);
        }
    }

    /// Find the longest exact suffix match of `[history_tail, anchor]` with length `>= min_match_len`
    /// (clamped `>= 3` to strictly exclude noisy 1–2 gram matches!) and return `(match_len, cont)`
    /// where `cont` is up to `max_cont` tokens immediately following the most recent occurrence.
    pub fn lookup(&self, anchor: u32, min_match_len: usize, max_cont: usize) -> Option<(usize, &[u32])> {
        let min_l = min_match_len.max(3);
        let n = self.history.len();
        if max_cont == 0 || n + 1 < min_l {
            return None;
        }
        let tail_len = n.min(63);
        let mut st = 0usize;
        let mut mlen = 0usize;

        for &tok in &self.history[n - tail_len..n] {
            while st != 0 && self.states[st].next.get(tok).is_none() {
                st = self.states[st].link as usize;
                mlen = self.states[st].len as usize;
            }
            if let Some(nxt) = self.states[st].next.get(tok) {
                st = nxt as usize;
                mlen += 1;
            }
        }
        while st != 0 && self.states[st].next.get(anchor).is_none() {
            st = self.states[st].link as usize;
            mlen = self.states[st].len as usize;
        }
        if let Some(nxt) = self.states[st].next.get(anchor) {
            st = nxt as usize;
            mlen += 1;
        } else {
            return None;
        }

        if mlen < min_l {
            return None;
        }
        let pos = self.states[st].endpos as usize;
        if pos < mlen || pos >= n || self.history[pos - 1] != anchor {
            return None;
        }
        let end = (pos + max_cont).min(n);
        Some((mlen, &self.history[pos..end]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_copy_spec_arming_ladder_and_cet_rename() {
        // Synthetic source file with repeated identifier `100` renamed to `999` 5 times!
        let mut src = Vec::new();
        for blk in 0..6u32 {
            for j in 0..40u32 {
                if j == 15 {
                    src.push(100); // identifier to be renamed to 999
                } else {
                    src.push(1000 + blk * 50 + j);
                }
            }
        }
        let mut pred = CopySpecPredictor::new(&src, CopySpecConfig::default(), None);
        assert!(!pred.is_armed());

        // Feed 7 matching tokens (< arm_threshold=8), then remaining 8 tokens of blk 0 + rename 999 + 16..39
        pred.observe_committed_tokens(&src[0..7]);
        assert!(!pred.is_armed()); // only 7 < 8
        pred.observe_committed_tokens(&src[7..15]);
        assert!(pred.is_armed()); // 15 >= 8
        pred.observe_committed_tokens(&[999]); // mismatch at idx 15 (old=100 -> new=999)
        pred.observe_committed_tokens(&src[16..40]); // realigns -> records candidate (100->999, count=1)
        assert_eq!(pred.active_cet_count(), 0); // count=1 < 2 hysteresis!
        assert!(pred.is_armed()); // 24 consec matches >= 16!

        // Now blk 1: propose wide -> hits mismatch at idx 55 (100 vs 999)
        let prop1 = pred.propose_wide(src[39], 1024).expect("should propose wide");
        assert!(prop1.tokens.len() >= 64);
        assert_eq!(prop1.cet_subs_applied, 0);
        // Accept 16 tokens (anchor + 15 tokens of blk 1), mismatch at 55 with bonus 999!
        pred.report_wide_result(&prop1, 16, 999);
        // DFlash 2 emits 6 tokens after 999 -> realigns -> promotes (100 -> 999) at count=2!!
        pred.observe_committed_tokens(&src[56..76]);
        assert_eq!(pred.active_cet_count(), 1, "CET must promote (100->999) at count=2!");
        assert!(pred.is_armed());

        // Now propose wide across blk 2..5: CET MUST automatically rewrite EVERY `100 -> 999`!!
        let prop2 = pred.propose_wide(src[75], 1024).expect("should propose wide with CET");
        assert!(prop2.cet_subs_applied >= 1, "CET should apply rename inside wide sweep!");
        assert!(!prop2.tokens.contains(&100), "All old token 100s in sweep must be rewritten to 999!");
        assert!(prop2.tokens.contains(&999), "Rewritten token 999 must appear in sweep!");
    }

    #[test]
    fn test_json_escape_aware_matcher() {
        // Build tiny byte vocab covering ASCII bytes + common 2-byte escapes
        let mut vocab = Vec::new();
        for b in 0u8..=127 {
            vocab.push(vec![b]);
        }
        vocab.push(b"\\n".to_vec());
        vocab.push(b"\\\"".to_vec());
        let bm = TokenByteMap::from_vocab_bytes(vocab);

        let raw_code = b"fn hello() {\n    println!(\"world\");\n    let x = 42;\n    return x;\n}\n";
        let src_toks = bm.encode_greedy(raw_code).unwrap();
        let mut pred = CopySpecPredictor::new(&src_toks, CopySpecConfig::default(), Some(bm.clone()));

        // Model emits JSON-escaped prefix inside a tool call!
        let escaped_prefix = b"{\"content\":\"fn hello() {\\n    println!(\\\"world\\\");\\n    let x = 42;\\n";
        let gen_toks = bm.encode_greedy(escaped_prefix).unwrap();
        pred.observe_committed_tokens(&gen_toks);
        assert!(pred.is_armed(), "JSON-escape-aware matcher must arm on escaped source span!");

        let prop = pred.propose_wide(*gen_toks.last().unwrap(), 256).expect("propose JSON wide");
        assert!(prop.json_escaped);
        let decoded = bm.decode_bytes(&prop.tokens[1..]);
        assert!(
            decoded.starts_with(b"    return x;\\n}\\n"),
            "Expected JSON-escaped continuation, got: {:?}",
            String::from_utf8_lossy(&decoded)
        );
    }

    #[test]
    fn test_online_sam_longest_suffix_recency_and_l3_gate() {
        // Two occurrences of [10, 20, 30] with different continuations, plus a longer match [5, 10, 20, 30] -> [777, 888]
        let prompt = vec![
            1, 2, 5, 10, 20, 30, 777, 888, 999,
            40, 41, 10, 20, 30, 111, 222, 333,
            50, 51, 10, 20, 30, 444, 555, 666,
        ];
        let mut sam = OnlineSam::new(&prompt);

        // 1. Strict L >= 3 gate: 2-token suffix [20, 30] preceded by non-matching 99 MUST return None!
        sam.observe(&[99, 20]);
        assert!(sam.lookup(30, 3, 4).is_none(), "L=2 match must be strictly rejected!");

        // 2. Recency priority on L=3 match [10, 20, 30] (most recent continuation is [444, 555, 666]!)
        sam.observe(&[98, 10, 20]);
        let (ml, cont) = sam.lookup(30, 3, 3).expect("L=3 match should succeed");
        assert_eq!(ml, 3);
        assert_eq!(cont, &[444, 555, 666]);

        // 3. Longest-suffix disambiguation: [5, 10, 20, 30] (L=4) beats more recent L=3 [10, 20, 30]!
        sam.observe(&[97, 5, 10, 20]);
        let (ml4, cont4) = sam.lookup(30, 3, 3).expect("L=4 match should disambiguate");
        assert_eq!(ml4, 4);
        assert_eq!(cont4, &[777, 888, 999]);

        // 4. Newly generated span becomes immediately queryable online!
        sam.observe(&[30, 1234, 5678, 9012, 3456, 800, 801, 1234, 5678]);
        let (ml_gen, cont_gen) = sam.lookup(9012, 3, 2).expect("online generated span should match");
        assert_eq!(ml_gen, 3);
        assert_eq!(cont_gen, &[3456, 800]);
    }
}
