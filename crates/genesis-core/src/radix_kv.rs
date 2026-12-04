//! Clean-Sheet Tiered Global-8 FP8 Radix KV Allocator, Namespace-Isolated Prefix Trie,
//! Host-DDR5 Spillover Tracker, and Multi-Sequence CoW Slot Pool (Milestone 4A).
//!
//! Architectural invariants (`ARCHITECTURE-DECISIONS-v2.md` §5 & Phase 4A spec):
//! 1. **Strict Namespace Isolation**: Every trie root is keyed by `RadixNamespaceId = u64`
//!    (`hash(base_quant_rev, adapter_sha256, scale)`). Bank 0 (`inkling-2-mini`) and
//!    Bank 1 (`inkling-2-mini-pi`) live in disjoint trie roots and NEVER share KV pages!
//! 2. **Exact 64-Token Block Matching**: Trie edges are keyed by exact `[u32; 64]` token
//!    arrays — zero hash-collision ambiguity!
//! 3. **Pinned Copy-on-Write Sharing**: Full 64-token prefix pages are immutable, pinned
//!    while referenced by any active sequence (`pin_count > 0`), and shared across `C=1..8`
//!    concurrent streams. Partial tail pages are private CoW pages owned by each sequence.
//! 4. **Namespace-Aware LRU Eviction + Lossless DDR5 Spillover**: When the GPU page pool
//!    fills (`~600K` max FP8 context on 32 GiB RTX 5090 = `9,375` pages), the oldest unpinned
//!    leaf GPU page is evicted cleanly; if DDR5 spillover is enabled, the node transitions to
//!    `PageLocation::HostSpill` and can be reloaded losslessly on a future prefix hit!
//! 5. **Frontier Checkpoint Awareness**: Because Inkling 2 Mini combines 8 Global KV visits
//!    with 40 SWA-1024 rings and 192 `sconv4` 3-token histories, prefix resumption MUST land
//!    on a trie node with an attached Frontier Checkpoint (`has_frontier == true`) to ensure
//!    `0.00000000` bit-exact parity vs cold prefill.

use std::collections::{HashMap, VecDeque};

/// Number of tokens per Global-8 FP8 KV page (exact match to SM120a 64-tok paged `colv` layout).
pub const RADIX_PAGE_TOKENS: usize = 64;

/// Unique namespace hash isolating KV pages by `(base_quant_rev, adapter_sha256, scale)`.
pub type RadixNamespaceId = u64;

/// Physical Global-8 GPU page index (`0..max_gpu_pages`).
pub type PhysPageId = i32;

/// Unique ID of a node in the Radix prefix trie.
pub type RadixNodeId = usize;

/// Unique ID of an active sequence in the multi-sequence slot pool.
pub type SeqId = usize;

/// Where a cached Radix trie node's 64-token Global-8 FP8 KV page currently resides.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageLocation {
    /// Live in GPU Global-8 physical page pool (`phys_page in 0..max_gpu_pages`).
    Gpu(PhysPageId),
    /// Losslessly spilled to Host DDR5 spillover cache (keyed by `RadixNodeId`).
    HostSpill,
}

/// Side-effect actions emitted by `RadixKvManager` that the GPU runtime must execute
/// (clean separation keeps the trie 100% deterministic & CPU unit-testable!).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KvPoolAction {
    /// Copy Global-8 FP8 page `phys_page` from GPU -> Host DDR5 under `node_id` before recycling!
    SpillGpuPageToHost { node_id: RadixNodeId, phys_page: PhysPageId },
    /// Drop a previously spilled Host DDR5 page (evicted from DDR5 LRU).
    DropHostSpillPage { node_id: RadixNodeId },
    /// Drop a Host DDR5 Frontier Checkpoint (node evicted from trie).
    DropFrontier { node_id: RadixNodeId },
    /// Reload a previously spilled Global-8 FP8 page from Host DDR5 into freshly allocated `phys_page`!
    ReloadHostPageToGpu { node_id: RadixNodeId, phys_page: PhysPageId },
}

#[derive(Debug, Clone)]
struct RadixNode {
    id: RadixNodeId,
    namespace: RadixNamespaceId,
    tokens: [u32; RADIX_PAGE_TOKENS],
    parent: Option<RadixNodeId>,
    children: HashMap<[u32; RADIX_PAGE_TOKENS], RadixNodeId>,
    location: PageLocation,
    pin_count: usize,
    last_used_tick: u64,
    has_frontier: bool,
}

/// Result of matching a prompt against the namespace-isolated Radix prefix trie.
#[derive(Debug, Clone)]
pub struct PrefixMatch {
    /// Number of full 64-token pages matched UP TO the deepest usable Frontier Checkpoint.
    pub matched_pages: usize,
    /// Matched prefix length in tokens (`matched_pages * 64`). Always `< prompt.len()` when `strict_prefix`.
    pub matched_tokens: usize,
    /// Ordered Radix node IDs for logical pages `0..matched_pages`.
    pub node_ids: Vec<RadixNodeId>,
    /// Deepest matched Radix node that holds a Frontier Checkpoint (if `matched_pages > 0`).
    pub frontier_node: Option<RadixNodeId>,
    /// Number of matched pages currently spilled in Host DDR5 (will be reloaded on attach).
    pub host_spill_hits: usize,
}

/// Active concurrent sequence slot metadata (Copy-on-Write shared prefix + private tail).
#[derive(Debug, Clone)]
pub struct SequenceSlot {
    pub seq_id: SeqId,
    pub namespace: RadixNamespaceId,
    pub bank_id: usize,
    pub seq_len: usize,
    /// All committed tokens `0..seq_len`.
    pub tokens: Vec<u32>,
    /// Pinned immutable Radix nodes covering logical pages `0..pinned_nodes.len()`.
    pub pinned_nodes: Vec<RadixNodeId>,
    /// Private writable GPU pages covering logical pages `pinned_nodes.len()..page_table.len()`.
    pub private_pages: Vec<PhysPageId>,
    /// Full logical-to-physical Global-8 page table (`len == ceil(seq_len/64)` or allocated cap).
    pub page_table: Vec<PhysPageId>,
    /// Last promoted Radix node ID (parent for next 64-token block promotion).
    pub radix_tip: Option<RadixNodeId>,
}

/// Live pool statistics for observability and server health endpoints.
#[derive(Debug, Clone, Copy, Default)]
pub struct RadixPoolStats {
    pub max_gpu_pages: usize,
    pub free_gpu_pages: usize,
    pub pinned_gpu_pages: usize,
    pub cached_gpu_pages: usize,
    pub host_spilled_pages: usize,
    pub frontier_count: usize,
    pub active_sequences: usize,
    pub namespace_count: usize,
    pub total_gpu_evictions: u64,
    pub total_host_reloads: u64,
}

/// Clean-Sheet Tiered Global-8 FP8 Radix KV Cache & Multi-Sequence Slot Pool Manager.
pub struct RadixKvManager {
    max_gpu_pages: usize,
    max_host_spill_pages: usize,
    max_frontiers: usize,
    max_slots: usize,

    free_gpu_pages: VecDeque<PhysPageId>,
    /// Disjoint trie roots keyed by `RadixNamespaceId` (guarantees zero cross-bank sharing!).
    roots: HashMap<RadixNamespaceId, HashMap<[u32; RADIX_PAGE_TOKENS], RadixNodeId>>,
    nodes: HashMap<RadixNodeId, RadixNode>,
    next_node_id: RadixNodeId,
    tick: u64,

    /// Active sequence slots (`0..max_slots`).
    slots: HashMap<SeqId, SequenceSlot>,
    next_seq_id: SeqId,

    /// Cumulative counters.
    total_gpu_evictions: u64,
    total_host_reloads: u64,
    host_spilled_count: usize,
    frontier_count: usize,
}

impl RadixKvManager {
    pub fn new(
        max_gpu_pages: usize,
        max_host_spill_pages: usize,
        max_frontiers: usize,
        max_slots: usize,
    ) -> Self {
        assert!(max_gpu_pages >= 2, "RadixKvManager needs at least 2 GPU pages");
        assert!(max_slots >= 1, "RadixKvManager needs at least 1 active sequence slot");
        let free_gpu_pages = (0..max_gpu_pages as PhysPageId).collect();
        Self {
            max_gpu_pages,
            max_host_spill_pages,
            max_frontiers,
            max_slots,
            free_gpu_pages,
            roots: HashMap::new(),
            nodes: HashMap::new(),
            next_node_id: 1,
            tick: 1,
            slots: HashMap::new(),
            next_seq_id: 1,
            total_gpu_evictions: 0,
            total_host_reloads: 0,
            host_spilled_count: 0,
            frontier_count: 0,
        }
    }

    #[inline]
    fn bump_tick(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    pub fn max_gpu_pages(&self) -> usize {
        self.max_gpu_pages
    }

    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    pub fn slot(&self, seq_id: SeqId) -> Option<&SequenceSlot> {
        self.slots.get(&seq_id)
    }

    pub fn slot_mut(&mut self, seq_id: SeqId) -> Option<&mut SequenceSlot> {
        self.slots.get_mut(&seq_id)
    }

    pub fn active_seq_ids(&self) -> Vec<SeqId> {
        let mut ids: Vec<SeqId> = self.slots.keys().copied().collect();
        ids.sort_unstable();
        ids
    }

    pub fn stats(&self) -> RadixPoolStats {
        let mut pinned_gpu = 0usize;
        let mut cached_gpu = 0usize;
        for node in self.nodes.values() {
            if matches!(node.location, PageLocation::Gpu(_)) {
                cached_gpu += 1;
                if node.pin_count > 0 {
                    pinned_gpu += 1;
                }
            }
        }
        RadixPoolStats {
            max_gpu_pages: self.max_gpu_pages,
            free_gpu_pages: self.free_gpu_pages.len(),
            pinned_gpu_pages: pinned_gpu,
            cached_gpu_pages: cached_gpu,
            host_spilled_pages: self.host_spilled_count,
            frontier_count: self.frontier_count,
            active_sequences: self.slots.len(),
            namespace_count: self.roots.len(),
            total_gpu_evictions: self.total_gpu_evictions,
            total_host_reloads: self.total_host_reloads,
        }
    }

    /// Match the longest exact 64-token block prefix under `namespace` that ends on a node
    /// with an attached Frontier Checkpoint (and strictly `< prompt.len()` when `strict_prefix`).
    pub fn match_prefix(
        &self,
        namespace: RadixNamespaceId,
        prompt: &[u32],
        strict_prefix: bool,
    ) -> PrefixMatch {
        let max_blocks = if strict_prefix {
            prompt.len().saturating_sub(1) / RADIX_PAGE_TOKENS
        } else {
            prompt.len() / RADIX_PAGE_TOKENS
        };
        if max_blocks == 0 {
            return PrefixMatch {
                matched_pages: 0,
                matched_tokens: 0,
                node_ids: Vec::new(),
                frontier_node: None,
                host_spill_hits: 0,
            };
        }
        let Some(ns_roots) = self.roots.get(&namespace) else {
            return PrefixMatch {
                matched_pages: 0,
                matched_tokens: 0,
                node_ids: Vec::new(),
                frontier_node: None,
                host_spill_hits: 0,
            };
        };

        let mut path = Vec::with_capacity(max_blocks);
        let mut best_frontier_len = 0usize;
        let mut best_frontier_node = None;

        let mut cur_children = ns_roots;
        for b in 0..max_blocks {
            let block: [u32; RADIX_PAGE_TOKENS] = prompt
                [b * RADIX_PAGE_TOKENS..(b + 1) * RADIX_PAGE_TOKENS]
                .try_into()
                .unwrap();
            let Some(&nid) = cur_children.get(&block) else {
                break;
            };
            let node = &self.nodes[&nid];
            debug_assert_eq!(node.namespace, namespace);
            path.push(nid);
            if node.has_frontier {
                best_frontier_len = path.len();
                best_frontier_node = Some(nid);
            }
            cur_children = &node.children;
        }

        path.truncate(best_frontier_len);
        let host_spill_hits = path
            .iter()
            .filter(|&&nid| matches!(self.nodes[&nid].location, PageLocation::HostSpill))
            .count();

        PrefixMatch {
            matched_pages: best_frontier_len,
            matched_tokens: best_frontier_len * RADIX_PAGE_TOKENS,
            node_ids: path,
            frontier_node: best_frontier_node,
            host_spill_hits,
        }
    }

    /// Allocate ONE physical GPU page, evicting the oldest unpinned GPU leaf node via
    /// namespace-aware LRU if the free list is empty.
    pub fn alloc_gpu_page(&mut self, actions: &mut Vec<KvPoolAction>) -> Result<PhysPageId, String> {
        if let Some(pid) = self.free_gpu_pages.pop_front() {
            return Ok(pid);
        }

        // Find the oldest unpinned GPU node that has NO GPU children (leaf of the GPU-resident subtree!).
        // This guarantees a child in GPU memory never outlives its parent in GPU memory unless spilled cleanly.
        let mut victim_id: Option<RadixNodeId> = None;
        let mut oldest_tick = u64::MAX;

        for node in self.nodes.values() {
            if !matches!(node.location, PageLocation::Gpu(_)) {
                continue;
            }
            if node.pin_count > 0 {
                continue;
            }
            let has_gpu_child = node
                .children
                .values()
                .any(|cid| matches!(self.nodes[cid].location, PageLocation::Gpu(_)));
            if has_gpu_child {
                continue;
            }
            if node.last_used_tick < oldest_tick {
                oldest_tick = node.last_used_tick;
                victim_id = Some(node.id);
            }
        }

        let Some(vid) = victim_id else {
            return Err(format!(
                "Out of Global-8 GPU KV pages (all {} pages are pinned by {} active sequences!)",
                self.max_gpu_pages,
                self.slots.len()
            ));
        };

        let phys_page = match self.nodes[&vid].location {
            PageLocation::Gpu(p) => p,
            PageLocation::HostSpill => unreachable!(),
        };
        self.total_gpu_evictions += 1;

        if self.max_host_spill_pages > 0 {
            // Ensure DDR5 spillover budget is respected before spilling this node
            while self.host_spilled_count >= self.max_host_spill_pages {
                if !self.evict_one_host_spill_leaf(actions) {
                    break;
                }
            }
            if self.host_spilled_count < self.max_host_spill_pages {
                self.nodes.get_mut(&vid).unwrap().location = PageLocation::HostSpill;
                self.host_spilled_count += 1;
                actions.push(KvPoolAction::SpillGpuPageToHost {
                    node_id: vid,
                    phys_page,
                });
                return Ok(phys_page);
            }
        }

        // No spillover capacity: remove this unpinned leaf node completely from the trie!
        // Note: if it had HostSpill children (possible only if spillover was shrunk), prune them too.
        self.remove_subtree_unpinned(vid, actions);
        Ok(phys_page)
    }

    /// Evict the oldest unpinned HostSpill leaf node (with no children) from DDR5 + trie.
    fn evict_one_host_spill_leaf(&mut self, actions: &mut Vec<KvPoolAction>) -> bool {
        let mut victim: Option<RadixNodeId> = None;
        let mut oldest_tick = u64::MAX;
        for node in self.nodes.values() {
            if !matches!(node.location, PageLocation::HostSpill) {
                continue;
            }
            if node.pin_count > 0 || !node.children.is_empty() {
                continue;
            }
            if node.last_used_tick < oldest_tick {
                oldest_tick = node.last_used_tick;
                victim = Some(node.id);
            }
        }
        if let Some(vid) = victim {
            self.remove_subtree_unpinned(vid, actions);
            true
        } else {
            false
        }
    }

    fn remove_subtree_unpinned(&mut self, root_id: RadixNodeId, actions: &mut Vec<KvPoolAction>) {
        // Post-order removal of `root_id` and any descendants
        let mut stack = vec![root_id];
        let mut order = Vec::new();
        while let Some(nid) = stack.pop() {
            if let Some(n) = self.nodes.get(&nid) {
                for &cid in n.children.values() {
                    stack.push(cid);
                }
                order.push(nid);
            }
        }
        for nid in order.into_iter().rev() {
            let Some(node) = self.nodes.remove(&nid) else {
                continue;
            };
            debug_assert_eq!(node.pin_count, 0, "cannot evict pinned Radix node {nid}");
            if let Some(pid) = node.parent {
                if let Some(pnode) = self.nodes.get_mut(&pid) {
                    pnode.children.remove(&node.tokens);
                }
            } else if let Some(ns_roots) = self.roots.get_mut(&node.namespace) {
                ns_roots.remove(&node.tokens);
                if ns_roots.is_empty() {
                    self.roots.remove(&node.namespace);
                }
            }
            if matches!(node.location, PageLocation::HostSpill) {
                self.host_spilled_count = self.host_spilled_count.saturating_sub(1);
                actions.push(KvPoolAction::DropHostSpillPage { node_id: nid });
            }
            if node.has_frontier {
                self.frontier_count = self.frontier_count.saturating_sub(1);
                actions.push(KvPoolAction::DropFrontier { node_id: nid });
            }
        }
    }

    /// Enforce `max_frontiers` budget by dropping the oldest unpinned frontier checkpoint
    /// (keeps the Global-8 KV pages intact in the trie!).
    fn enforce_frontier_budget(&mut self, keep_node: RadixNodeId, actions: &mut Vec<KvPoolAction>) {
        while self.frontier_count > self.max_frontiers {
            let mut victim: Option<RadixNodeId> = None;
            let mut oldest = u64::MAX;
            for node in self.nodes.values() {
                if !node.has_frontier || node.id == keep_node || node.pin_count > 0 {
                    continue;
                }
                if node.last_used_tick < oldest {
                    oldest = node.last_used_tick;
                    victim = Some(node.id);
                }
            }
            if let Some(vid) = victim {
                self.nodes.get_mut(&vid).unwrap().has_frontier = false;
                self.frontier_count -= 1;
                actions.push(KvPoolAction::DropFrontier { node_id: vid });
            } else {
                break;
            }
        }
    }

    /// Count total GPU pages currently free or evictable without touching any pinned node
    /// or any node in `excluded` (nor their ancestors, which are also non-evictable).
    fn count_available_gpu_pages_excluding(&self, excluded: &[RadixNodeId]) -> usize {
        let excl: std::collections::HashSet<RadixNodeId> = excluded.iter().copied().collect();
        let evictable = self
            .nodes
            .values()
            .filter(|n| {
                matches!(n.location, PageLocation::Gpu(_))
                    && n.pin_count == 0
                    && !excl.contains(&n.id)
            })
            .count();
        self.free_gpu_pages.len() + evictable
    }

    /// Clear `has_frontier` on a node if frontier capture failed after `commit_tokens_and_promote`.
    pub fn clear_node_frontier(&mut self, node_id: RadixNodeId) {
        if let Some(node) = self.nodes.get_mut(&node_id) {
            if node.has_frontier {
                node.has_frontier = false;
                self.frontier_count = self.frontier_count.saturating_sub(1);
            }
        }
    }

    /// Publish `has_frontier = true` on `node_id` ONLY AFTER GPU/Host frontier capture succeeds!
    /// Returns any `DropFrontier` actions required to stay within `max_frontiers`.
    pub fn mark_node_frontier(&mut self, node_id: RadixNodeId) -> Vec<KvPoolAction> {
        let mut actions = Vec::new();
        let now = self.bump_tick();
        if let Some(node) = self.nodes.get_mut(&node_id) {
            node.last_used_tick = now;
            if !node.has_frontier {
                node.has_frontier = true;
                self.frontier_count += 1;
                self.enforce_frontier_budget(node_id, &mut actions);
            }
        }
        actions
    }

    /// Return the promoted Radix node ID at an exact 64-token page boundary (`boundary_tokens > 0`),
    /// if the sequence slot has promoted at least `boundary_tokens / 64` pages.
    pub fn slot_node_at_boundary(
        &self,
        seq_id: SeqId,
        boundary_tokens: usize,
    ) -> Option<RadixNodeId> {
        if boundary_tokens == 0 || boundary_tokens % RADIX_PAGE_TOKENS != 0 {
            return None;
        }
        let page_idx = boundary_tokens / RADIX_PAGE_TOKENS - 1;
        self.slots.get(&seq_id)?.pinned_nodes.get(page_idx).copied()
    }

    /// Check whether a promoted Radix node currently has a published Frontier Checkpoint.
    pub fn node_has_frontier(&self, node_id: RadixNodeId) -> bool {
        self.nodes
            .get(&node_id)
            .map(|n| n.has_frontier)
            .unwrap_or(false)
    }

    /// Open a new active sequence slot under `(namespace, bank_id)`, attach any matched Radix
    /// prefix (pinning all prefix nodes & reloading any HostSpill pages back to GPU), and
    /// pre-allocate private CoW GPU pages for the uncached suffix of `prompt`!
    ///
    /// Transactional: pre-checks GPU page capacity BEFORE mutating any victim to `HostSpill`,
    /// guaranteeing zero phantom `HostSpill` pages and zero leaked pins on OOM.
    pub fn open_sequence(
        &mut self,
        namespace: RadixNamespaceId,
        bank_id: usize,
        prompt: &[u32],
        strict_prefix: bool,
    ) -> Result<(SeqId, PrefixMatch, Vec<KvPoolAction>), String> {
        if self.slots.len() >= self.max_slots {
            return Err(format!(
                "Max active sequence slots ({}) reached",
                self.max_slots
            ));
        }
        let pm = self.match_prefix(namespace, prompt, strict_prefix);
        let total_pages_needed = prompt.len().div_ceil(RADIX_PAGE_TOKENS).max(1);
        let suffix_pages = total_pages_needed.saturating_sub(pm.matched_pages);
        let pages_to_alloc = pm.host_spill_hits + suffix_pages;
        let available = self.count_available_gpu_pages_excluding(&pm.node_ids);
        if pages_to_alloc > available {
            return Err(format!(
                "Out of Global-8 GPU KV pages: need {} ({} reload + {} suffix), available {} (max {}, active seqs {})",
                pages_to_alloc,
                pm.host_spill_hits,
                suffix_pages,
                available,
                self.max_gpu_pages,
                self.slots.len()
            ));
        }

        let mut actions = Vec::new();
        let now = self.bump_tick();

        // Pin all matched prefix nodes FIRST so allocating pages for reloads/suffix NEVER evicts them!
        for &nid in &pm.node_ids {
            let n = self.nodes.get_mut(&nid).unwrap();
            n.pin_count += 1;
            n.last_used_tick = now;
        }

        // Reload any HostSpill prefix pages back onto GPU!
        let mut page_table = Vec::with_capacity(total_pages_needed);
        for &nid in &pm.node_ids {
            let loc = self.nodes[&nid].location;
            let phys = match loc {
                PageLocation::Gpu(p) => p,
                PageLocation::HostSpill => {
                    let p = self
                        .alloc_gpu_page(&mut actions)
                        .expect("transactional pre-check guaranteed GPU page availability");
                    self.nodes.get_mut(&nid).unwrap().location = PageLocation::Gpu(p);
                    self.host_spilled_count = self.host_spilled_count.saturating_sub(1);
                    self.total_host_reloads += 1;
                    actions.push(KvPoolAction::ReloadHostPageToGpu {
                        node_id: nid,
                        phys_page: p,
                    });
                    p
                }
            };
            page_table.push(phys);
        }

        // Allocate private CoW pages for the uncached suffix
        let mut private_pages = Vec::with_capacity(suffix_pages);
        for _ in 0..suffix_pages {
            let p = self
                .alloc_gpu_page(&mut actions)
                .expect("transactional pre-check guaranteed GPU page availability");
            private_pages.push(p);
            page_table.push(p);
        }

        let seq_id = self.next_seq_id;
        self.next_seq_id += 1;
        let radix_tip = pm.node_ids.last().copied();
        let slot = SequenceSlot {
            seq_id,
            namespace,
            bank_id,
            seq_len: pm.matched_tokens,
            tokens: prompt[..pm.matched_tokens].to_vec(),
            pinned_nodes: pm.node_ids.clone(),
            private_pages,
            page_table,
            radix_tip,
        };
        self.slots.insert(seq_id, slot);
        Ok((seq_id, pm, actions))
    }

    /// Ensure an active sequence has enough private GPU pages to hold `target_len` tokens.
    /// Transactional: pre-checks available capacity before evicting any victim node.
    pub fn ensure_sequence_capacity(
        &mut self,
        seq_id: SeqId,
        target_len: usize,
    ) -> Result<Vec<KvPoolAction>, String> {
        let needed_pages = target_len.div_ceil(RADIX_PAGE_TOKENS).max(1);
        let cur_pages = self
            .slots
            .get(&seq_id)
            .ok_or_else(|| format!("unknown seq_id {seq_id}"))?
            .page_table
            .len();
        let mut actions = Vec::new();
        if needed_pages <= cur_pages {
            return Ok(actions);
        }
        let add = needed_pages - cur_pages;
        let available = self.count_available_gpu_pages_excluding(&[]);
        if add > available {
            return Err(format!(
                "Out of Global-8 GPU KV pages: seq {seq_id} needs +{add} pages, available {available} (max {}, active seqs {})",
                self.max_gpu_pages,
                self.slots.len()
            ));
        }
        let mut new_pages = Vec::with_capacity(add);
        for _ in 0..add {
            let p = self
                .alloc_gpu_page(&mut actions)
                .expect("transactional pre-check guaranteed GPU page availability");
            new_pages.push(p);
        }
        let slot = self.slots.get_mut(&seq_id).unwrap();
        for p in new_pages {
            slot.private_pages.push(p);
            slot.page_table.push(p);
        }
        Ok(actions)
    }

    /// Roll back optimistic `PageLocation::HostSpill -> PageLocation::Gpu(phys)` transitions when
    /// host-spill DMA reload fails before completion so the trie NEVER advertises an invalid page!
    pub fn rollback_failed_reloads(&mut self, reloads: &[(RadixNodeId, PhysPageId)]) {
        for &(nid, phys_page) in reloads {
            if let Some(node) = self.nodes.get_mut(&nid) {
                if node.location == PageLocation::Gpu(phys_page) {
                    node.location = PageLocation::HostSpill;
                    self.host_spilled_count += 1;
                    self.total_host_reloads = self.total_host_reloads.saturating_sub(1);
                    self.free_gpu_pages.push_back(phys_page);
                }
            }
        }
    }

    /// Append newly committed tokens to `seq_id`, promote every newly completed 64-token
    /// private page into the namespace-isolated Radix trie (deduplicating automatically if
    /// another concurrent sequence already committed the exact same 64-token block!), and
    /// optionally mark the promoted tip node as having a Frontier Checkpoint.
    ///
    /// Returns `(promoted_tip_node_if_frontier_marked, actions)`.
    pub fn commit_tokens_and_promote(
        &mut self,
        seq_id: SeqId,
        new_tokens: &[u32],
        mark_tip_frontier: bool,
    ) -> Result<(Option<RadixNodeId>, Vec<KvPoolAction>), String> {
        let mut actions = Vec::new();
        let now = self.bump_tick();

        let (ns, start_page, total_full_pages, blocks_to_promote, mut tip) = {
            let slot = self
                .slots
                .get_mut(&seq_id)
                .ok_or_else(|| format!("unknown seq_id {seq_id}"))?;
            slot.tokens.extend_from_slice(new_tokens);
            slot.seq_len = slot.tokens.len();
            let already_promoted = slot.pinned_nodes.len();
            let total_full = slot.seq_len / RADIX_PAGE_TOKENS;
            let mut blocks = Vec::new();
            for p in already_promoted..total_full {
                let blk: [u32; RADIX_PAGE_TOKENS] = slot.tokens
                    [p * RADIX_PAGE_TOKENS..(p + 1) * RADIX_PAGE_TOKENS]
                    .try_into()
                    .unwrap();
                blocks.push(blk);
            }
            (slot.namespace, already_promoted, total_full, blocks, slot.radix_tip)
        };

        for (i, blk) in blocks_to_promote.into_iter().enumerate() {
            let logical_p = start_page + i;
            let priv_phys = self.slots.get_mut(&seq_id).unwrap().private_pages.remove(0);

            // Check if an identical 64-token block ALREADY exists under `(ns, tip)`!
            let existing_id = if let Some(pid) = tip {
                self.nodes[&pid].children.get(&blk).copied()
            } else {
                self.roots.get(&ns).and_then(|m| m.get(&blk).copied())
            };

            let nid = if let Some(eid) = existing_id {
                // Concurrent deduplication! Reuse existing node, keep it on GPU (or upgrade HostSpill!),
                // and recycle our duplicate private page!
                let enode = self.nodes.get_mut(&eid).unwrap();
                enode.pin_count += 1;
                enode.last_used_tick = now;
                let keep_phys = match enode.location {
                    PageLocation::Gpu(existing_phys) => {
                        // Recycle our redundant private GPU page!
                        self.free_gpu_pages.push_back(priv_phys);
                        existing_phys
                    }
                    PageLocation::HostSpill => {
                        // Our private GPU page already holds the exact computed KV -> upgrade node to GPU directly!
                        enode.location = PageLocation::Gpu(priv_phys);
                        self.host_spilled_count = self.host_spilled_count.saturating_sub(1);
                        actions.push(KvPoolAction::DropHostSpillPage { node_id: eid });
                        priv_phys
                    }
                };
                self.slots.get_mut(&seq_id).unwrap().page_table[logical_p] = keep_phys;
                eid
            } else {
                // Insert new immutable Radix node owning `priv_phys`!
                let nid = self.next_node_id;
                self.next_node_id += 1;
                let node = RadixNode {
                    id: nid,
                    namespace: ns,
                    tokens: blk,
                    parent: tip,
                    children: HashMap::new(),
                    location: PageLocation::Gpu(priv_phys),
                    pin_count: 1,
                    last_used_tick: now,
                    has_frontier: false,
                };
                self.nodes.insert(nid, node);
                if let Some(pid) = tip {
                    self.nodes.get_mut(&pid).unwrap().children.insert(blk, nid);
                } else {
                    self.roots.entry(ns).or_default().insert(blk, nid);
                }
                nid
            };

            let slot = self.slots.get_mut(&seq_id).unwrap();
            slot.pinned_nodes.push(nid);
            slot.radix_tip = Some(nid);
            tip = Some(nid);
        }

        debug_assert_eq!(self.slots[&seq_id].pinned_nodes.len(), total_full_pages);

        let frontier_marked = if mark_tip_frontier {
            if let Some(tip_id) = tip {
                let n = self.nodes.get_mut(&tip_id).unwrap();
                n.last_used_tick = now;
                if !n.has_frontier {
                    n.has_frontier = true;
                    self.frontier_count += 1;
                    self.enforce_frontier_budget(tip_id, &mut actions);
                }
                Some(tip_id)
            } else {
                None
            }
        } else {
            None
        };

        Ok((frontier_marked, actions))
    }

    /// Release an active sequence slot: unpins all its Radix prefix nodes (keeping them warm in
    /// the LRU cache for future turns!) and frees any unpromoted private tail pages.
    pub fn close_sequence(&mut self, seq_id: SeqId) -> Result<(), String> {
        let slot = self
            .slots
            .remove(&seq_id)
            .ok_or_else(|| format!("unknown seq_id {seq_id}"))?;
        let now = self.bump_tick();
        for nid in slot.pinned_nodes {
            if let Some(n) = self.nodes.get_mut(&nid) {
                n.pin_count = n.pin_count.saturating_sub(1);
                n.last_used_tick = now;
            }
        }
        for p in slot.private_pages {
            self.free_gpu_pages.push_back(p);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_tokens(base: u32, len: usize) -> Vec<u32> {
        (0..len).map(|i| base + i as u32).collect()
    }

    #[test]
    fn test_radix_prefix_match_and_strict_namespace_isolation() {
        let mut mgr = RadixKvManager::new(32, 16, 16, 4);
        let ns_bank0 = 0xB000_0000_0000_0001u64;
        let ns_bank1 = 0xB111_0000_0000_0002u64;
        let prompt = make_tokens(100, 192); // 3 full 64-tok pages

        // Turn 1 on Bank 0: cold miss, promote 3 pages + frontier at page 2 (len 192)
        let (s1, pm1, act1) = mgr.open_sequence(ns_bank0, 0, &prompt, true).unwrap();
        assert_eq!(pm1.matched_pages, 0);
        assert!(act1.is_empty());
        let (fnode, _) = mgr.commit_tokens_and_promote(s1, &prompt, true).unwrap();
        assert!(fnode.is_some());
        let b0_pages = mgr.slot(s1).unwrap().page_table.clone();
        mgr.close_sequence(s1).unwrap();

        // Turn 2 on Bank 0 extending prompt with +32 new tokens: MUST hit all 3 pages (192 tok)!
        let mut turn2 = prompt.clone();
        turn2.extend_from_slice(&make_tokens(9000, 32));
        let (s2, pm2, _) = mgr.open_sequence(ns_bank0, 0, &turn2, true).unwrap();
        assert_eq!(pm2.matched_pages, 3);
        assert_eq!(pm2.matched_tokens, 192);
        assert_eq!(pm2.frontier_node, fnode);
        assert_eq!(&mgr.slot(s2).unwrap().page_table[..3], &b0_pages[..3]);

        // Simultaneous Turn 2 on Bank 1 (`pi-adapted`) with IDENTICAL tokens: MUST get 0 hits & DISJOINT pages!
        let (s3, pm3, _) = mgr.open_sequence(ns_bank1, 1, &turn2, true).unwrap();
        assert_eq!(pm3.matched_pages, 0, "Bank 1 MUST NEVER share Bank 0 KV pages!");
        let b1_pages = &mgr.slot(s3).unwrap().page_table;
        for &p in b1_pages {
            assert!(!b0_pages.contains(&p), "Bank 1 collided with Bank 0 phys page {p}!");
        }
        mgr.close_sequence(s2).unwrap();
        mgr.close_sequence(s3).unwrap();
    }

    #[test]
    fn test_cow_multi_sequence_pinning_lru_eviction_and_host_spill_reload() {
        // Tiny 6-page GPU pool + 8-page DDR5 spillover pool to stress eviction & reload!
        let mut mgr = RadixKvManager::new(6, 8, 8, 4);
        let ns = 42u64;

        // Session A commits 3 pages (192 tok) and closes -> 3 pages warm in GPU cache, 3 free
        let p_a = make_tokens(1000, 192);
        let (sa, _, _) = mgr.open_sequence(ns, 0, &p_a, true).unwrap();
        let (fa, _) = mgr.commit_tokens_and_promote(sa, &p_a, true).unwrap();
        assert!(fa.is_some());
        mgr.close_sequence(sa).unwrap();
        assert_eq!(mgr.stats().free_gpu_pages, 3);
        assert_eq!(mgr.stats().cached_gpu_pages, 3);

        // Session B opens 5 brand-new pages (320 tok) -> forces 2 oldest unpinned pages of Session A to spill to DDR5!
        let p_b = make_tokens(5000, 320);
        let (sb, pmb, acts_b) = mgr.open_sequence(ns, 0, &p_b, true).unwrap();
        assert_eq!(pmb.matched_pages, 0);
        let spill_count = acts_b
            .iter()
            .filter(|a| matches!(a, KvPoolAction::SpillGpuPageToHost { .. }))
            .count();
        assert_eq!(spill_count, 2, "Expected 2 GPU pages spilled to Host DDR5, got {acts_b:?}");
        assert_eq!(mgr.stats().host_spilled_pages, 2);
        mgr.commit_tokens_and_promote(sb, &p_b, true).unwrap();
        mgr.close_sequence(sb).unwrap();

        // Now Session A returns with +10 tokens -> MUST match all 3 pages (2 from DDR5 spillover + 1 still on GPU)
        // and emit ReloadHostPageToGpu for the 2 spilled pages while spilling 2 of Session B's pages!
        let mut p_a2 = p_a.clone();
        p_a2.extend_from_slice(&make_tokens(9999, 10));
        let (sa2, pma2, acts_a2) = mgr.open_sequence(ns, 0, &p_a2, true).unwrap();
        assert_eq!(pma2.matched_pages, 3);
        assert_eq!(pma2.host_spill_hits, 2);
        let reload_count = acts_a2
            .iter()
            .filter(|a| matches!(a, KvPoolAction::ReloadHostPageToGpu { .. }))
            .count();
        assert_eq!(reload_count, 2, "Expected 2 Host DDR5 reloads, got {acts_a2:?}");
        assert_eq!(mgr.stats().total_host_reloads, 2);
        mgr.close_sequence(sa2).unwrap();
    }

    #[test]
    fn test_concurrent_duplicate_block_dedup_on_promote() {
        let mut mgr = RadixKvManager::new(16, 0, 8, 4);
        let ns = 7u64;
        let shared = make_tokens(1, 128); // 2 full pages

        // Two concurrent sequences start cold on the SAME prompt
        let (s1, _, _) = mgr.open_sequence(ns, 0, &shared, true).unwrap();
        let (s2, _, _) = mgr.open_sequence(ns, 0, &shared, true).unwrap();
        assert_eq!(mgr.stats().free_gpu_pages, 12);

        // Both promote the exact same 2 blocks -> s2 deduplicates & immediately frees its 2 duplicate pages!
        mgr.commit_tokens_and_promote(s1, &shared, true).unwrap();
        mgr.commit_tokens_and_promote(s2, &shared, true).unwrap();
        assert_eq!(mgr.stats().free_gpu_pages, 14, "Duplicate pages must be recycled immediately!");
        assert_eq!(mgr.slot(s1).unwrap().page_table, mgr.slot(s2).unwrap().page_table);

        mgr.close_sequence(s1).unwrap();
        mgr.close_sequence(s2).unwrap();
    }

    #[test]
    fn test_radix_transactional_oom_no_phantom_host_spill() {
        // Transactional pool-exhaustion repro: 6 GPU pages total, 8 host spill slots.
        let mut mgr = RadixKvManager::new(6, 8, 8, 4);
        let ns = 99u64;

        // 1. Commit and close A (3 pages = 192 tokens) -> 3 unpinned GPU pages, 3 free
        let p_a = make_tokens(100, 192);
        let (sa, _, _) = mgr.open_sequence(ns, 0, &p_a, true).unwrap();
        mgr.commit_tokens_and_promote(sa, &p_a, true).unwrap();
        mgr.close_sequence(sa).unwrap();
        assert_eq!(mgr.stats().free_gpu_pages, 3);
        assert_eq!(mgr.stats().cached_gpu_pages, 3);
        assert_eq!(mgr.stats().host_spilled_pages, 0);

        // 2. Hold C open (2 pages = 128 tokens) -> 1 free page + 3 unpinned GPU pages = 4 available
        let p_c = make_tokens(2000, 128);
        let (sc, _, _) = mgr.open_sequence(ns, 0, &p_c, true).unwrap();
        assert_eq!(mgr.stats().free_gpu_pages, 1);

        // 3. Attempt to open B needing 5 pages (320 tokens) -> MUST return Err WITHOUT mutating A to HostSpill!
        let p_b = make_tokens(5000, 320);
        let err = mgr.open_sequence(ns, 0, &p_b, true);
        assert!(err.is_err(), "expected OOM error when 5 pages requested with only 4 available");
        assert_eq!(
            mgr.stats().host_spilled_pages,
            0,
            "transactional OOM must leave ZERO phantom HostSpill pages!"
        );
        assert_eq!(mgr.stats().cached_gpu_pages, 3);
        assert_eq!(mgr.stats().free_gpu_pages, 1);
        assert_eq!(mgr.stats().active_sequences, 1);

        // 4. Also test ensure_sequence_capacity transactional OOM on C (needs +5 pages, only 4 available)
        let err2 = mgr.ensure_sequence_capacity(sc, 7 * RADIX_PAGE_TOKENS);
        assert!(err2.is_err());
        assert_eq!(mgr.stats().host_spilled_pages, 0);
        assert_eq!(mgr.stats().cached_gpu_pages, 3);
        assert_eq!(mgr.stats().free_gpu_pages, 1);

        // 5. Re-opening A with +10 tokens MUST hit all 3 GPU pages with ZERO HostSpill reloads!
        let mut p_a2 = p_a.clone();
        p_a2.extend_from_slice(&make_tokens(9000, 10));
        let (sa2, pma2, acts) = mgr.open_sequence(ns, 0, &p_a2, true).unwrap();
        assert_eq!(pma2.matched_pages, 3);
        assert_eq!(pma2.host_spill_hits, 0);
        assert!(acts.is_empty());

        mgr.close_sequence(sa2).unwrap();
        mgr.close_sequence(sc).unwrap();
        assert_eq!(mgr.stats().active_sequences, 0);
        assert_eq!(mgr.stats().free_gpu_pages, 3);
    }
}
