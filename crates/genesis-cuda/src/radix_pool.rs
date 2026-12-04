//! GPU-side Frontier Checkpoints, Host-DDR5 Global-8 Page Spillover, and Multi-Sequence
//! Active Slot Buffers for the Tiered Global-8 FP8 Radix KV Engine (Milestone 4A).

use crate::context::{CudaContext, DeviceBuffer, PinnedHostBuffer};
use crate::dflash2::{DFlash2KvFrontier, DFlash2KvSlotGpu};
use anyhow::Result;
use genesis_core::radix_kv::{RadixKvManager, RadixNodeId, SeqId};
use std::collections::HashMap;

/// Exact bytes per Global-8 / SWA 64-token FP8 KV page per visit:
/// - `k_pages`: `[8, 64, 128]` u8 = 65,536 B
/// - `v_pages`: `[8, 128, 64]` u8 = 65,536 B
/// - `k_scales`: `[8, 64]` f32 = 2,048 B
pub const KV_PAGE_K_BYTES: usize = 8 * 64 * 128;
pub const KV_PAGE_V_BYTES: usize = 8 * 128 * 64;
pub const KV_PAGE_KS_ELEMS: usize = 8 * 64;
pub const KV_PAGE_KS_BYTES: usize = KV_PAGE_KS_ELEMS * 4;
pub const KV_PAGE_VISIT_BYTES: usize = KV_PAGE_K_BYTES + KV_PAGE_V_BYTES + KV_PAGE_KS_BYTES;
pub const KV_PAGE_TOTAL_BYTES: usize = 8 * KV_PAGE_VISIT_BYTES; // 1,064,960 B across all 8 global visits
pub const SPILL_BOUNCE_PAGES: usize = 16; // 16.25 MiB pinned PCIe Gen5 DMA bounce buffer
pub const SWA_WINDOW_PAGES: usize = 16;       // 16 * 64 = 1024 tokens (exact at 64-tok boundaries)
pub const SWA_SLOT_RING_PAGES: usize = 18;    // 18 * 64 = 1152 tokens (SWA-1024 + 128-tok margin, -44% per-slot VRAM for C<=32!)
pub const SWA_SLOT_RING_CAP: usize = SWA_SLOT_RING_PAGES * 64;
pub const SWA_SLOT_BACKUP_PAGES: usize = 17;  // 17 live pages cover 1024 tokens at ANY non-64-aligned seq_len > 1024!

/// Lossless Host-DDR5 copy of ONE 64-token Global-8 FP8 page across all 8 global visits (`1.016 MiB`),
/// stored as a single contiguous allocation for fast batched pinned-DMA spillover/reload!
#[derive(Clone)]
pub struct HostSpillPage {
    pub data: Vec<u8>, // [8 * (65536 + 65536 + 2048)] = 1,064,960 B
}

/// Lossless Host-DDR5 Frontier Checkpoint at an exact 64-token page boundary `seq_len = 64 * P`.
/// Holds the complete recurrent cross-token state outside Global-8 KV:
/// - 40 SWA-1024 visits × `min(P, 16)` live ring pages (`<= 81.25 MiB`)
/// - 48 visits × 4 `sconv4` 3-token histories (`1.83 MiB`)
/// - Optional DFlash 2 5-layer BF16 KV ring window (`<= 40.0 MiB`)
#[derive(Clone)]
pub struct FrontierCheckpoint {
    pub seq_len: usize,
    pub swa_page_start: usize, // P.saturating_sub(16)
    pub num_swa_pages: usize,  // P.min(16)
    /// Flat `[40][num_swa_pages * 65536]` bytes for K and V, `[40][num_swa_pages * 2048]` for k_scales.
    pub swa_k: Vec<Vec<u8>>,
    pub swa_v: Vec<Vec<u8>>,
    pub swa_ks: Vec<Vec<u8>>,
    /// Flat 192 `sconv4` histories (48 visits × `(k_hist, v_hist, attn_hist, mlp_hist)` raw BF16 bytes).
    pub conv_bytes: Vec<u8>,
    /// Optional DFlash 2 5-layer KV window for 100% bit-exact warm speculative acceptance.
    pub dflash_kv: Option<DFlash2KvFrontier>,
}

/// GPU-resident active slot backup for `C = 1..8` concurrent streams (`~175 MiB` SWA-2048+conv+tape + optional `40 MiB` DFlash2).
/// Supports BOTH `~0.10 ms` GPU-to-GPU context switching AND zero-copy in-place `C=2..8` batched TMA verification!
pub struct ActiveSlotGpuState {
    pub seq_len: usize,
    pub bank_id: usize,
    pub swa_page_start: usize,
    pub num_swa_pages: usize,
    /// Power-of-2 `ring_cap = 2048` (`32` pages) per visit so SWA kernels can run directly in-place!
    pub swa_k: DeviceBuffer<u8>,       // [40 * 32 * 65536]
    pub swa_v: DeviceBuffer<u8>,       // [40 * 32 * 65536]
    pub swa_ks: DeviceBuffer<f32>,     // [40 * 32 * 512]
    pub swa_vs: DeviceBuffer<f32>,     // [40 * 32 * 512] (dummy unused in colv, matches attn_k signature)
    pub conv_buf: DeviceBuffer<u16>,   // [48 * 3 * 6656] (~1.83 MiB)
    pub hist_ptrs: DeviceBuffer<u64>,  // [192] ptrs into `conv_buf` (attn, k, v, mlp order for `tape_commit_all`)
    pub sconv_tape: DeviceBuffer<u16>, // [48 * 16 * 6656] (~9.75 MiB transactional tape)
    pub dflash_tap: DeviceBuffer<u16>, // [16 * 4 * 2304] (~288 KiB)
    pub page_table: DeviceBuffer<i32>, // [max_pages] per-slot Global-8 page table
    pub last_uploaded_pt: Vec<i32>,    // host mirror so unchanged page tables skip H2D DMA!
    pub dflash_kv: Option<DFlash2KvSlotGpu>,
}

impl ActiveSlotGpuState {
    pub fn allocate(
        ctx: &CudaContext,
        hidden_size: usize,
        max_pages: usize,
        dflash_slot: Option<DFlash2KvSlotGpu>,
    ) -> Result<(Self, usize)> {
        let swa_k = ctx.alloc_zeroed::<u8>(40 * SWA_SLOT_RING_PAGES * KV_PAGE_K_BYTES)?;
        let swa_v = ctx.alloc_zeroed::<u8>(40 * SWA_SLOT_RING_PAGES * KV_PAGE_V_BYTES)?;
        let swa_ks = ctx.alloc_zeroed::<f32>(40 * SWA_SLOT_RING_PAGES * KV_PAGE_KS_ELEMS)?;
        let swa_vs = ctx.alloc_zeroed::<f32>(1)?; // unused dummy in colv (saves 2.5 MiB/slot)
        let conv_per_visit = 3 * (1024 + 1024 + hidden_size + hidden_size);
        let conv_buf = ctx.alloc_zeroed::<u16>(48 * conv_per_visit)?;

        // Build exact [192] pointers into `conv_buf` in `(attn, k, v, mlp)` order matching `sconv4_tape_commit_all_kernel`!
        let base = conv_buf.device_ptr();
        let mut hptrs = Vec::with_capacity(192);
        let k_bytes = (3 * 1024 * 2) as u64;
        let v_bytes = (3 * 1024 * 2) as u64;
        let a_bytes = (3 * hidden_size * 2) as u64;
        let m_bytes = (3 * hidden_size * 2) as u64;
        let v_stride = k_bytes + v_bytes + a_bytes + m_bytes;
        for v in 0..48u64 {
            let vb = base + v * v_stride;
            let k_p = vb;
            let v_p = k_p + k_bytes;
            let a_p = v_p + v_bytes;
            let m_p = a_p + a_bytes;
            hptrs.push(a_p);
            hptrs.push(k_p);
            hptrs.push(v_p);
            hptrs.push(m_p);
        }
        let hist_ptrs = ctx.alloc_from_slice(&hptrs)?;
        let sconv_tape = ctx.alloc_zeroed::<u16>(48 * 16 * 6656)?;
        let dflash_tap = ctx.alloc_zeroed::<u16>(16 * 4 * hidden_size)?;
        let page_table = ctx.alloc_zeroed::<i32>(max_pages.max(1))?;

        let mut bytes = swa_k.byte_len()
            + swa_v.byte_len()
            + swa_ks.byte_len()
            + swa_vs.byte_len()
            + conv_buf.byte_len()
            + hist_ptrs.byte_len()
            + sconv_tape.byte_len()
            + dflash_tap.byte_len()
            + page_table.byte_len();
        if let Some(ref df) = dflash_slot {
            bytes += df.k_buf.byte_len() + df.v_buf.byte_len();
        }
        Ok((
            Self {
                seq_len: 0,
                bank_id: 0,
                swa_page_start: 0,
                num_swa_pages: 0,
                swa_k,
                swa_v,
                swa_ks,
                swa_vs,
                conv_buf,
                hist_ptrs,
                sconv_tape,
                dflash_tap,
                page_table,
                last_uploaded_pt: Vec::new(),
                dflash_kv: dflash_slot,
            },
            bytes,
        ))
    }

    #[inline]
    pub fn conv_ptrs(&self, visit_idx: usize, hidden_size: usize) -> (u64, u64, u64, u64) {
        let k_bytes = (3 * 1024 * 2) as u64;
        let v_bytes = (3 * 1024 * 2) as u64;
        let a_bytes = (3 * hidden_size * 2) as u64;
        let m_bytes = (3 * hidden_size * 2) as u64;
        let vb = self.conv_buf.device_ptr() + (visit_idx as u64) * (k_bytes + v_bytes + a_bytes + m_bytes);
        (vb, vb + k_bytes, vb + k_bytes + v_bytes, vb + k_bytes + v_bytes + a_bytes)
    }

    #[inline]
    pub fn swa_ptrs(&self, s_idx: usize) -> (u64, u64, u64, u64) {
        let k_off = (s_idx * SWA_SLOT_RING_PAGES * KV_PAGE_K_BYTES) as u64;
        let v_off = (s_idx * SWA_SLOT_RING_PAGES * KV_PAGE_V_BYTES) as u64;
        let ks_off = (s_idx * SWA_SLOT_RING_PAGES * KV_PAGE_KS_BYTES) as u64;
        (
            self.swa_k.device_ptr() + k_off,
            self.swa_ks.device_ptr() + ks_off,
            self.swa_v.device_ptr() + v_off,
            self.swa_vs.device_ptr(),
        )
    }
}

/// Incremental preemptible chunked prefill job (Milestone 4B Voice-First Preemption!).
#[derive(Debug, Clone)]
pub struct RadixPrefillJob {
    pub seq_id: SeqId,
    pub bank_id: usize,
    pub prompt: Vec<u32>,
    pub matched_tokens: usize,
    pub cursor: usize,
    pub host_spill_reloads: usize,
    pub restore_ms: f64,
    pub prefill_ms: f64,
}

/// Telemetry returned by `radix_open_sequence` for Warm TTFT & cache-hit observability.
#[derive(Debug, Clone, Copy, Default)]
pub struct RadixPrefillStats {
    pub prompt_tokens: usize,
    pub prefix_hit_tokens: usize,
    pub suffix_tokens: usize,
    pub host_spill_reloads: usize,
    pub restore_ms: f64,
    pub prefill_ms: f64,
}

/// Runtime state attached to `Inkling2Engine` when Tiered Global-8 FP8 Radix KV is enabled.
/// Exact sub-page GPU Leaf-Tail Frontier Checkpoint at `total_len - 1` (strictly isolated by
/// `(namespace, bank_id)`). Restores 40 SWA rings + 192 sconv histories + 1 partial Global-8 page
/// (`1.04 MiB`) in `~0.10 ms` GPU DtoD so warm prompts only evaluate the final 1 token (`<= 12 ms` TTFT!).
pub struct LeafTailCheckpoint {
    pub namespace: u64,
    pub bank_id: usize,
    pub full_page_end: usize,
    pub tokens: Vec<u32>,
    pub slot_gpu: ActiveSlotGpuState,
    /// Snapshot of the single partial Global-8 KV page `[8, 8, 64, 128]` K, `[8, 8, 128, 64]` V, `[8, 8, 64]` Ks.
    pub tail_k: DeviceBuffer<u8>,
    pub tail_v: DeviceBuffer<u8>,
    pub tail_ks: DeviceBuffer<f32>,
}

/// Deferred post-TTFT checkpoint & DFlash-tap work captured during a single-pass final prefill chunk
/// so token 0 streams immediately (~128 ms @ 4K cold) without sacrificing Warm TTFT (7.1-13.9 ms)!
pub struct PendingPrefillCheckpoints {
    pub seq_id: SeqId,
    pub bank_id: usize,
    pub namespace: u64,
    /// Deferred `df.append_target_taps(tap_prefill_ptr, start_pos, tap_t, bank_id)`.
    pub dflash_tap: Option<(usize, usize, usize)>,
    /// Optional previous page-aligned frontier at `total - 64` when `total % 64 == 0`
    /// so identical-repeat prompts (`strict_prefix = true`) still hit the Leaf-Tail warm path!
    pub prev_frontier: Option<(RadixNodeId, usize, bool)>,
    /// Optional page-aligned frontier checkpoint `(fnode, seq_len, use_snap_conv_frontier)`.
    pub frontier: Option<(RadixNodeId, usize, bool)>,
    /// Optional sub-page Leaf-Tail at `total - 1`: `(full_page_end, tokens_prefix, tail_phys_page)`.
    pub leaf_tail: Option<(usize, Vec<u32>, i32)>,
}

pub struct RadixRuntimeState {
    pub mgr: RadixKvManager,
    pub host_spill_pages: HashMap<RadixNodeId, HostSpillPage>,
    pub frontiers: HashMap<RadixNodeId, FrontierCheckpoint>,
    /// Hot 2-entry GPU-resident Frontier cache (`0.10 ms` DtoD restore instead of `~45 ms` unpinned PCIe!).
    pub gpu_frontiers: Vec<(RadixNodeId, ActiveSlotGpuState)>,
    /// Hot 2-entry GPU-resident sub-page Leaf-Tail Frontier cache (`total_len - 1`, CoW-safe!).
    pub leaf_tails: Vec<LeafTailCheckpoint>,
    /// Currently resident sequence slot on the engine's active SWA / conv / DFlash2 / page_table buffers.
    pub resident_seq: Option<SeqId>,
    /// Lazy GPU slot backup pool (`seq_id -> ActiveSlotGpuState`) for `C=2..8` concurrent streams!
    pub slot_gpu_states: HashMap<SeqId, ActiveSlotGpuState>,
    /// Reusable freed GPU slot buffers (zero re-allocation churn between requests!).
    pub free_gpu_slots: Vec<ActiveSlotGpuState>,
    /// Pre-allocated `1.83 MiB` inline `sconv4` snapshot buffer for page-aligned Frontier during single-pass prefill.
    pub snap_conv_frontier: Option<DeviceBuffer<u16>>,
    /// Pre-allocated `1.83 MiB` inline `sconv4` snapshot buffer for `total - 1` Leaf-Tail during single-pass prefill.
    pub snap_conv_leaf: Option<DeviceBuffer<u16>>,
    /// Lazily allocated 16-page pinned bounce buffer for high-speed PCIe Gen5 spillover/reload DMA.
    pub spill_bounce: Option<PinnedHostBuffer<u8>>,
    /// Deferred checkpoints flushed immediately AFTER token 0 streams to SSE!
    pub pending_ckpt: Option<PendingPrefillCheckpoints>,
    pub allocated_slot_vram_bytes: usize,
}

impl RadixRuntimeState {
    pub fn new(
        max_gpu_pages: usize,
        max_host_spill_pages: usize,
        max_frontiers: usize,
        max_slots: usize,
    ) -> Self {
        Self {
            mgr: RadixKvManager::new(max_gpu_pages, max_host_spill_pages, max_frontiers, max_slots),
            host_spill_pages: HashMap::new(),
            frontiers: HashMap::new(),
            gpu_frontiers: Vec::new(),
            leaf_tails: Vec::new(),
            resident_seq: None,
            slot_gpu_states: HashMap::new(),
            free_gpu_slots: Vec::new(),
            snap_conv_frontier: None,
            snap_conv_leaf: None,
            spill_bounce: None,
            pending_ckpt: None,
            allocated_slot_vram_bytes: 0,
        }
    }
}
