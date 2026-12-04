//! `pos % 64`-Aligned Host-DDR5 Radix Prefix Cache for Qwen4-GENESIS.
//!
//! Aligns every cached prefix checkpoint strictly to `64`-token boundaries (`pos % 64 == 0`),
//! matching BOTH:
//! - QSA `4`-token index-key compression blocks (`64 % 4 == 0`), AND
//! - Gated DeltaNet `chunk = 64` WY recurrence boundaries.
//!
//! Each cached checkpoint stores an `Arc<Qwen4PrefixSnapshot>` in pinned Host DDR5 RAM
//! (`30L` FP32 GDN `S` + `conv_ring`, `10L` QSA KV + `k_bar`, `PLE` 9-frame `conv_ring` +
//! `PleSequenceState`, AND `5L` `DFlash 2` SWA-2048 KV ring — preventing DFlash2 ring desync!).
//! Exact `64`-token chunk keys guarantee **zero hash-collision risk**, and strict LRU eviction
//! enforces `used_host_bytes <= max_host_bytes` with automatic empty-branch pruning.

use std::collections::HashMap;
use std::sync::Arc;

/// Prefix cache alignment granularity (tokens). Must divide both GDN WY chunk (64) and QSA block (4).
pub const QWEN4_RADIX_CHUNK_TOKENS: usize = 64;

/// Default pinned Host DDR5 budget for Qwen4 prefix snapshots (`2 GiB`).
pub const DEFAULT_QWEN4_RADIX_HOST_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// Trait for values stored in the generic `pos % 64` Radix prefix cache.
pub trait PrefixSnapshotValue {
    fn host_bytes(&self) -> usize;
}

impl PrefixSnapshotValue for genesis_cuda::Qwen4PrefixSnapshot {
    fn host_bytes(&self) -> usize {
        self.host_bytes()
    }
}

struct RadixNode<V> {
    parent: Option<usize>,
    key_from_parent: Vec<u32>,
    depth_tokens: usize,
    children: HashMap<Vec<u32>, usize>,
    value: Option<Arc<V>>,
    value_bytes: usize,
    last_touch: u64,
}

/// Bounded LRU `pos % 64` Radix prefix cache keyed by exact `64`-token chunks.
pub struct Qwen4RadixCache<V: PrefixSnapshotValue = genesis_cuda::Qwen4PrefixSnapshot> {
    nodes: Vec<Option<RadixNode<V>>>,
    free_list: Vec<usize>,
    max_host_bytes: usize,
    used_host_bytes: usize,
    cached_entries: usize,
    clock: u64,
    hits: u64,
    misses: u64,
}

impl<V: PrefixSnapshotValue> Qwen4RadixCache<V> {
    pub fn new(max_host_bytes: usize) -> Self {
        let root = RadixNode {
            parent: None,
            key_from_parent: Vec::new(),
            depth_tokens: 0,
            children: HashMap::new(),
            value: None,
            value_bytes: 0,
            last_touch: 0,
        };
        Self {
            nodes: vec![Some(root)],
            free_list: Vec::new(),
            max_host_bytes,
            used_host_bytes: 0,
            cached_entries: 0,
            clock: 0,
            hits: 0,
            misses: 0,
        }
    }

    pub fn max_host_bytes(&self) -> usize {
        self.max_host_bytes
    }

    pub fn used_host_bytes(&self) -> usize {
        self.used_host_bytes
    }

    pub fn cached_entries(&self) -> usize {
        self.cached_entries
    }

    pub fn hits(&self) -> u64 {
        self.hits
    }

    pub fn misses(&self) -> u64 {
        self.misses
    }

    /// Compute the largest `pos % 64 == 0` prefix strictly smaller than `prompt_len`
    /// (always leaves `>= 1` token for suffix prefill so final-token logits are computed!).
    #[inline]
    pub fn align_prefix_len(prompt_len: usize) -> usize {
        if prompt_len <= QWEN4_RADIX_CHUNK_TOKENS {
            return 0;
        }
        ((prompt_len - 1) / QWEN4_RADIX_CHUNK_TOKENS) * QWEN4_RADIX_CHUNK_TOKENS
    }

    fn alloc_node(&mut self, node: RadixNode<V>) -> usize {
        if let Some(id) = self.free_list.pop() {
            self.nodes[id] = Some(node);
            id
        } else {
            let id = self.nodes.len();
            self.nodes.push(Some(node));
            id
        }
    }

    /// Find the longest cached `pos % 64` prefix strictly shorter than `prompt_tokens.len()`.
    /// Updates LRU timestamp on hit.
    pub fn longest_match(&mut self, prompt_tokens: &[u32]) -> Option<(usize, Arc<V>)> {
        let max_prefix = Self::align_prefix_len(prompt_tokens.len());
        if max_prefix == 0 {
            self.misses += 1;
            return None;
        }
        let mut cur = 0usize;
        let mut best_node: Option<usize> = None;
        let num_chunks = max_prefix / QWEN4_RADIX_CHUNK_TOKENS;
        for c in 0..num_chunks {
            let chunk =
                &prompt_tokens[c * QWEN4_RADIX_CHUNK_TOKENS..(c + 1) * QWEN4_RADIX_CHUNK_TOKENS];
            let next = self.nodes[cur]
                .as_ref()
                .and_then(|n| n.children.get(chunk).copied());
            match next {
                Some(child_id) => {
                    cur = child_id;
                    if self.nodes[cur]
                        .as_ref()
                        .is_some_and(|n| n.value.is_some())
                    {
                        best_node = Some(cur);
                    }
                }
                None => break,
            }
        }
        if let Some(nid) = best_node {
            self.clock = self.clock.wrapping_add(1);
            let ts = self.clock;
            if let Some(node) = self.nodes[nid].as_mut() {
                node.last_touch = ts;
                if let Some(val) = node.value.as_ref() {
                    self.hits += 1;
                    return Some((node.depth_tokens, Arc::clone(val)));
                }
            }
        }
        self.misses += 1;
        None
    }

    /// Insert (or refresh) a `pos % 64`-aligned prefix snapshot, evicting LRU entries as needed
    /// to strictly stay within `max_host_bytes`.
    pub fn insert(&mut self, prefix_tokens: &[u32], value: V) -> bool {
        if prefix_tokens.is_empty() || prefix_tokens.len() % QWEN4_RADIX_CHUNK_TOKENS != 0 {
            return false;
        }
        let val_bytes = value.host_bytes();
        if self.max_host_bytes == 0 || val_bytes > self.max_host_bytes {
            return false;
        }

        // Walk/create path first so we know if this replaces an existing entry.
        let num_chunks = prefix_tokens.len() / QWEN4_RADIX_CHUNK_TOKENS;
        let mut cur = 0usize;
        for c in 0..num_chunks {
            let chunk =
                &prefix_tokens[c * QWEN4_RADIX_CHUNK_TOKENS..(c + 1) * QWEN4_RADIX_CHUNK_TOKENS];
            let existing = self.nodes[cur]
                .as_ref()
                .and_then(|n| n.children.get(chunk).copied());
            cur = match existing {
                Some(child_id) => child_id,
                None => {
                    let key = chunk.to_vec();
                    let child_id = self.alloc_node(RadixNode {
                        parent: Some(cur),
                        key_from_parent: key.clone(),
                        depth_tokens: (c + 1) * QWEN4_RADIX_CHUNK_TOKENS,
                        children: HashMap::new(),
                        value: None,
                        value_bytes: 0,
                        last_touch: 0,
                    });
                    if let Some(parent_node) = self.nodes[cur].as_mut() {
                        parent_node.children.insert(key, child_id);
                    }
                    child_id
                }
            };
        }

        // Account for any existing value at `cur` before evicting.
        if let Some(node) = self.nodes[cur].as_mut() {
            if node.value.take().is_some() {
                self.used_host_bytes = self.used_host_bytes.saturating_sub(node.value_bytes);
                self.cached_entries = self.cached_entries.saturating_sub(1);
                node.value_bytes = 0;
            }
        }

        // Evict LRU entries until `used_host_bytes + val_bytes <= max_host_bytes`.
        while self.used_host_bytes.saturating_add(val_bytes) > self.max_host_bytes {
            if !self.evict_one_lru(Some(cur)) {
                break;
            }
        }
        if self.used_host_bytes.saturating_add(val_bytes) > self.max_host_bytes {
            self.prune_upward(cur, None);
            return false;
        }

        self.clock = self.clock.wrapping_add(1);
        let ts = self.clock;
        if let Some(node) = self.nodes[cur].as_mut() {
            node.value = Some(Arc::new(value));
            node.value_bytes = val_bytes;
            node.last_touch = ts;
            self.used_host_bytes += val_bytes;
            self.cached_entries += 1;
            true
        } else {
            false
        }
    }

    fn evict_one_lru(&mut self, protect: Option<usize>) -> bool {
        let mut victim: Option<(usize, u64)> = None;
        for (idx, slot) in self.nodes.iter().enumerate() {
            if idx == 0 || Some(idx) == protect {
                continue;
            }
            if let Some(node) = slot.as_ref() {
                if node.value.is_some() {
                    match victim {
                        None => victim = Some((idx, node.last_touch)),
                        Some((_, best_ts)) if node.last_touch < best_ts => {
                            victim = Some((idx, node.last_touch));
                        }
                        _ => {}
                    }
                }
            }
        }
        let Some((vid, _)) = victim else {
            return false;
        };
        if let Some(node) = self.nodes[vid].as_mut() {
            if node.value.take().is_some() {
                self.used_host_bytes = self.used_host_bytes.saturating_sub(node.value_bytes);
                self.cached_entries = self.cached_entries.saturating_sub(1);
                node.value_bytes = 0;
            }
        }
        self.prune_upward(vid, protect);
        true
    }

    fn prune_upward(&mut self, mut nid: usize, protect: Option<usize>) {
        while nid != 0 && Some(nid) != protect {
            let can_remove = self.nodes[nid]
                .as_ref()
                .is_some_and(|n| n.value.is_none() && n.children.is_empty());
            if !can_remove {
                break;
            }
            let node = self.nodes[nid].take().unwrap();
            self.free_list.push(nid);
            if let Some(pid) = node.parent {
                if let Some(pnode) = self.nodes[pid].as_mut() {
                    pnode.children.remove(&node.key_from_parent);
                }
                nid = pid;
            } else {
                break;
            }
        }
    }

    pub fn clear(&mut self) {
        let root = RadixNode {
            parent: None,
            key_from_parent: Vec::new(),
            depth_tokens: 0,
            children: HashMap::new(),
            value: None,
            value_bytes: 0,
            last_touch: 0,
        };
        self.nodes.clear();
        self.nodes.push(Some(root));
        self.free_list.clear();
        self.used_host_bytes = 0;
        self.cached_entries = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct MockSnap {
        tag: u32,
        bytes: usize,
    }

    impl PrefixSnapshotValue for MockSnap {
        fn host_bytes(&self) -> usize {
            self.bytes
        }
    }

    #[test]
    fn test_radix_prefix_cache_align_longest_match_and_lru_eviction() {
        assert_eq!(Qwen4RadixCache::<MockSnap>::align_prefix_len(0), 0);
        assert_eq!(Qwen4RadixCache::<MockSnap>::align_prefix_len(64), 0);
        assert_eq!(Qwen4RadixCache::<MockSnap>::align_prefix_len(65), 64);
        assert_eq!(Qwen4RadixCache::<MockSnap>::align_prefix_len(128), 64);
        assert_eq!(Qwen4RadixCache::<MockSnap>::align_prefix_len(129), 128);

        let mut cache: Qwen4RadixCache<MockSnap> = Qwen4RadixCache::new(200);
        let p128: Vec<u32> = (1000..1128).collect();
        let p64 = &p128[..64];
        assert!(cache.insert(p64, MockSnap { tag: 1, bytes: 100 }));
        assert!(cache.insert(&p128, MockSnap { tag: 2, bytes: 100 }));
        assert_eq!(cache.cached_entries(), 2);
        assert_eq!(cache.used_host_bytes(), 200);

        // Prompt of len 130 shares full 128-tok prefix -> hits tag 2 (and refreshes LRU!).
        let mut q130 = p128.clone();
        q130.extend_from_slice(&[99, 100]);
        let (matched_len, snap) = cache.longest_match(&q130).expect("must hit 128");
        assert_eq!(matched_len, 128);
        assert_eq!(snap.tag, 2);

        // Prompt of len 128 must strictly stop at 64 (leaves >= 1 suffix token!).
        let (matched_len2, snap2) = cache.longest_match(&p128).expect("must hit 64");
        assert_eq!(matched_len2, 64);
        assert_eq!(snap2.tag, 1);

        // Refresh tag 2 so tag 1 becomes LRU, then insert a third 100-byte entry -> evicts tag 1!
        let _ = cache.longest_match(&q130).unwrap();
        let alt64: Vec<u32> = (5000..5064).collect();
        assert!(cache.insert(&alt64, MockSnap { tag: 3, bytes: 100 }));
        assert_eq!(cache.cached_entries(), 2);
        assert_eq!(cache.used_host_bytes(), 200);

        // tag 1 (p64) was evicted; tag 2 (p128) and tag 3 (alt64) remain!
        assert!(cache.longest_match(&p128).is_none());
        let (m_len, m_snap) = cache.longest_match(&q130).expect("tag 2 must still exist");
        assert_eq!((m_len, m_snap.tag), (128, 2));
        let mut q_alt = alt64.clone();
        q_alt.push(7);
        let (a_len, a_snap) = cache.longest_match(&q_alt).expect("tag 3 must exist");
        assert_eq!((a_len, a_snap.tag), (64, 3));

        // Exact collision-free check: flipping a single token in chunk 0 misses completely!
        let mut flipped = q_alt.clone();
        flipped[31] ^= 1;
        assert!(cache.longest_match(&flipped).is_none());
    }

    #[test]
    fn test_qa4_d17_prune_upward_protects_target_ancestor() {
        // QA-4 (D17): Inserting a child prefix `p128` that forces eviction of its own ancestor `p64`
        // must NEVER prune the newly-allocated target node `cur` (`p128`) or corrupt its parent link!
        let mut cache: Qwen4RadixCache<MockSnap> = Qwen4RadixCache::new(200);
        let p128: Vec<u32> = (2000..2128).collect();
        let p64 = &p128[..64];
        let alt64: Vec<u32> = (9000..9064).collect();
        assert!(cache.insert(p64, MockSnap { tag: 10, bytes: 100 }));
        assert!(cache.insert(&alt64, MockSnap { tag: 20, bytes: 100 }));
        // Touch `alt64` so `p64` (the ancestor of `p128`!) is strictly LRU.
        let mut q_alt = alt64.clone();
        q_alt.push(1);
        assert_eq!(cache.longest_match(&q_alt).unwrap().1.tag, 20);

        // Insert `p128` (100B) -> evicts its ancestor `p64`! `p128` MUST remain reachable!
        assert!(cache.insert(&p128, MockSnap { tag: 30, bytes: 100 }));
        assert_eq!(cache.cached_entries(), 2);
        assert_eq!(cache.used_host_bytes(), 200);

        let mut q130 = p128.clone();
        q130.extend_from_slice(&[7, 8]);
        let (mlen, snap) = cache.longest_match(&q130).expect("p128 must survive ancestor eviction");
        assert_eq!((mlen, snap.tag), (128, 30));
    }
}
