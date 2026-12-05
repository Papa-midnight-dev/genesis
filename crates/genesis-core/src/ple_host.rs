//! Host-Pinned Per-Layer Embedding (PLE) & Token Embedding Engine for Qwen4 (`0 GiB` GPU VRAM).
//!
//! Streams all 128 FP8 E4M3 n-gram shards (`160,003,584 × 128` = `19.074 GiB`) and `embed_tokens`
//! (`248,320 × 2048` BF16 = `0.947 GiB`) into contiguous 64-byte-aligned / CUDA-pinned host DDR5
//! memory, implements exact SplitMix64/XOR/prime-mod 16-head hashing with EOS-reset 2-token
//! history + speculative rollback snapshot/restore, and gathers `[T, 2048]` rows using Rayon +
//! x86 `_mm_prefetch`.

use crate::quant::e4m3_to_f32;
use crate::registry::find_nth_prime_after;
use crate::safetensors::SafetensorsStore;
use anyhow::{bail, ensure, Context, Result};
use half::bf16;
use rayon::prelude::*;
use std::alloc::{alloc, dealloc, Layout};
use std::ptr::NonNull;
use std::sync::Arc;
use std::thread::JoinHandle;

// Exact SplitMix64 constants from `modeling_qwen4_moe.py` lines 745-756.
const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_1: u64 = 10_007;

#[inline]
pub fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(SPLITMIX_GAMMA);
    value = (value ^ (value >> 30)).wrapping_mul(SPLITMIX_M1);
    value = (value ^ (value >> 27)).wrapping_mul(SPLITMIX_M2);
    value ^ (value >> 31)
}

/// Deterministic layer multiplier derivation matching `_build_layer_multipliers` in `modeling_qwen4_moe.py`.
pub fn build_ple_layer_multipliers(
    unigram_vocab_size: usize,
    ngram_size: usize,
    ple_layer_index: usize,
    seed: u64,
) -> Vec<i64> {
    let max_long: u64 = (1u64 << 63) - 1;
    let multiplier_max = max_long / (unigram_vocab_size.max(1) as u64);
    let half_bound = (multiplier_max / 2).max(1);
    let base_seed = seed.wrapping_add(PRIME_1.wrapping_mul(ple_layer_index as u64));
    (0..ngram_size)
        .map(|idx| {
            let v = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul((idx + 1) as u64));
            (2 * (splitmix64(v) % half_bound) + 1) as i64
        })
        .collect()
}

/// Derive per-head prime vocabulary sizes and cumulative offsets matching `Qwen4MoeTextNGramEmbedding`.
pub fn build_ple_head_primes_and_offsets(
    ngram_vocab_size_base: usize,
    ngram_heads: usize,
    ple_layer_index: usize,
) -> (Vec<i64>, Vec<i64>, usize) {
    let mut sizes = Vec::with_capacity(ngram_heads);
    let mut offsets = Vec::with_capacity(ngram_heads);
    let mut total = 0usize;
    for head_idx in 0..ngram_heads {
        let global_idx = ple_layer_index * ngram_heads + head_idx;
        let p = find_nth_prime_after((ngram_vocab_size_base - 1) as u64, global_idx + 1) as usize;
        sizes.push(p as i64);
        offsets.push(total as i64);
        total += p;
    }
    (sizes, offsets, total)
}

/// 64-byte-aligned host byte buffer with optional custom free callback (enabling seamless
/// `cudaHostAllocMapped` backing in `genesis-cuda` while keeping `genesis-core` 100% CPU-pure).
pub struct PinnedHostBuffer {
    ptr: NonNull<u8>,
    len: usize,
    align: usize,
    custom_free: Option<unsafe fn(*mut u8, usize)>,
}

// SAFETY: PinnedHostBuffer owns an immutable/exclusively-owned contiguous host memory region.
unsafe impl Send for PinnedHostBuffer {}
unsafe impl Sync for PinnedHostBuffer {}

impl PinnedHostBuffer {
    /// Allocate a 64-byte-aligned host DDR5 buffer (`align = 64` for cache-line & AVX-512 alignment).
    pub fn alloc_aligned(len: usize) -> Result<Self> {
        let align = 64usize;
        if len == 0 {
            return Ok(Self {
                ptr: NonNull::dangling(),
                len: 0,
                align,
                custom_free: None,
            });
        }
        let layout = Layout::from_size_align(len, align)
            .with_context(|| format!("invalid aligned buffer layout len={len}, align={align}"))?;
        // SAFETY: layout has non-zero size and power-of-two alignment.
        let raw = unsafe { alloc(layout) };
        let ptr = NonNull::new(raw)
            .ok_or_else(|| anyhow::anyhow!("host allocation failed for {len} bytes"))?;
        Ok(Self {
            ptr,
            len,
            align,
            custom_free: None,
        })
    }

    /// Wrap an externally allocated pinned host buffer (e.g. `cudaHostAlloc(..., cudaHostAllocMapped)`)
    /// with a custom deallocator.
    ///
    /// # Safety
    /// `ptr` must be valid for reads/writes of `len` bytes and owned exclusively until `custom_free` runs.
    pub unsafe fn from_external(
        ptr: NonNull<u8>,
        len: usize,
        custom_free: unsafe fn(*mut u8, usize),
    ) -> Self {
        Self {
            ptr,
            len,
            align: 64,
            custom_free: Some(custom_free),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: ptr is valid for `self.len` bytes for the lifetime of `&self`.
            unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: ptr is valid for `self.len` bytes for the lifetime of `&mut self`.
            unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
        }
    }
}

impl Drop for PinnedHostBuffer {
    fn drop(&mut self) {
        if self.len == 0 {
            return;
        }
        if let Some(free_fn) = self.custom_free {
            // SAFETY: caller contract guarantees `free_fn` matches `from_external`.
            unsafe { free_fn(self.ptr.as_ptr(), self.len) };
        } else {
            let layout = Layout::from_size_align(self.len, self.align).unwrap();
            // SAFETY: allocated with the exact same `layout` in `alloc_aligned`.
            unsafe { dealloc(self.ptr.as_ptr(), layout) };
        }
    }
}

/// Exact Qwen4 PLE n-gram hashing metadata (`ngram_size = 3`, `16` heads = 8 bigram + 8 trigram).
#[derive(Debug, Clone)]
pub struct PleHashConfig {
    pub eos_token_id: u32,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub layer_multipliers: Vec<i64>,
    pub head_vocab_sizes: Vec<i64>,
    pub head_offsets: Vec<i64>,
    pub total_rows: usize,
    pub head_dim: usize,
}

impl PleHashConfig {
    pub fn num_heads(&self) -> usize {
        self.head_vocab_sizes.len()
    }

    pub fn embed_dim(&self) -> usize {
        self.num_heads() * self.head_dim
    }

    /// Compute the 16 table row indices for a single step given `(s0, s1, s2)` after EOS reset.
    #[inline]
    pub fn hash_step_3(&self, s0: u32, s1: u32, s2: u32, out_rows: &mut [u32]) {
        debug_assert_eq!(self.ngram_size, 3);
        debug_assert_eq!(self.heads_per_ngram, 8);
        debug_assert_eq!(out_rows.len(), 16);

        let m0 = self.layer_multipliers[0];
        let m1 = self.layer_multipliers[1];
        let m2 = self.layer_multipliers[2];

        let mixed_2 = (s0 as i64).wrapping_mul(m0) ^ (s1 as i64).wrapping_mul(m1);
        let mixed_3 = mixed_2 ^ (s2 as i64).wrapping_mul(m2);

        for j in 0..8 {
            let r = mixed_2.rem_euclid(self.head_vocab_sizes[j]) + self.head_offsets[j];
            out_rows[j] = r as u32;
        }
        for j in 8..16 {
            let r = mixed_3.rem_euclid(self.head_vocab_sizes[j]) + self.head_offsets[j];
            out_rows[j] = r as u32;
        }
    }

    /// General n-gram hash for any `ngram_size >= 2`.
    pub fn hash_step_general(&self, shifted: &[u32], out_rows: &mut [u32]) {
        if self.ngram_size == 3 && self.heads_per_ngram == 8 && out_rows.len() == 16 {
            self.hash_step_3(shifted[0], shifted[1], shifted[2], out_rows);
            return;
        }
        debug_assert_eq!(shifted.len(), self.ngram_size);
        let mut mixed = (shifted[0] as i64).wrapping_mul(self.layer_multipliers[0]);
        for ngram in 2..=self.ngram_size {
            mixed ^= (shifted[ngram - 1] as i64).wrapping_mul(self.layer_multipliers[ngram - 1]);
            let start = (ngram - 2) * self.heads_per_ngram;
            let end = start + self.heads_per_ngram;
            for j in start..end {
                let r = mixed.rem_euclid(self.head_vocab_sizes[j]) + self.head_offsets[j];
                out_rows[j] = r as u32;
            }
        }
    }

    /// Compute table row indices for a sequence of `tokens` starting from `state` WITHOUT mutating
    /// `state` (used for speculative verify `W = 2..8`!).
    pub fn hash_sequence_readonly(&self, state: &PleSequenceState, tokens: &[u32]) -> Vec<u32> {
        let mut tmp = *state;
        let nh = self.num_heads();
        let mut out = vec![0u32; tokens.len() * nh];
        for (i, &tok) in tokens.iter().enumerate() {
            let shifted = tmp.step_and_shift(tok, self.eos_token_id);
            self.hash_step_general(&shifted[..self.ngram_size], &mut out[i * nh..(i + 1) * nh]);
        }
        out
    }

    /// Compute table row indices for `tokens` AND advance `state` in place.
    pub fn hash_sequence_advance(&self, state: &mut PleSequenceState, tokens: &[u32]) -> Vec<u32> {
        let nh = self.num_heads();
        let mut out = vec![0u32; tokens.len() * nh];
        for (i, &tok) in tokens.iter().enumerate() {
            let shifted = state.step_and_shift(tok, self.eos_token_id);
            self.hash_step_general(&shifted[..self.ngram_size], &mut out[i * nh..(i + 1) * nh]);
        }
        out
    }
}

/// Per-sequence 2-token PLE n-gram history state with O(1) rollback snapshot/restore
/// for speculative verification (`W = 2..8`).
///
/// Matches `Qwen4MoeTextNGramEmbedding._shift_right_ignore_eos` 100% identically, including
/// mid-sequence EOS resets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PleSequenceState {
    /// `[prev_2, prev_1]` where `prev_1` is the most recent token before the current step.
    /// Initialized to `[eos_token_id, eos_token_id]`.
    pub prev_tokens: [u32; 2],
}

impl PleSequenceState {
    #[inline]
    pub const fn new(eos_token_id: u32) -> Self {
        Self {
            prev_tokens: [eos_token_id, eos_token_id],
        }
    }

    #[inline]
    pub fn reset(&mut self, eos_token_id: u32) {
        self.prev_tokens = [eos_token_id, eos_token_id];
    }

    #[inline]
    pub const fn snapshot(&self) -> Self {
        *self
    }

    #[inline]
    pub fn restore(&mut self, snap: Self) {
        *self = snap;
    }

    /// Compute `[s0, s1, s2]` for `tok` with exact EOS reset and advance history by 1 token.
    #[inline]
    pub fn step_and_shift(&mut self, tok: u32, eos: u32) -> [u32; 3] {
        let prev_2 = self.prev_tokens[0];
        let prev_1 = self.prev_tokens[1];
        let s0 = tok;
        let s1 = prev_1;
        // If `prev_1 == eos`, any lookback shift >= 2 crosses the EOS boundary and resets to `eos`.
        let s2 = if prev_1 == eos { eos } else { prev_2 };
        self.prev_tokens = [prev_1, tok];
        [s0, s1, s2]
    }

    /// Commit ONLY the `accepted_tokens` after a speculative verify step.
    #[inline]
    pub fn commit_accepted(&mut self, accepted_tokens: &[u32]) {
        for &tok in accepted_tokens {
            self.prev_tokens = [self.prev_tokens[1], tok];
        }
    }
}

#[inline(always)]
fn prefetch_128b(ptr: *const u8) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `_mm_prefetch` is a non-faulting hint instruction on x86_64.
    unsafe {
        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(ptr as *const i8);
        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
            ptr.add(64) as *const i8
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = ptr;
    }
}

enum PleBacking {
    Contiguous(PinnedHostBuffer),
    MmapShards {
        store: Arc<SafetensorsStore>,
        /// `(shard_index, data_start, data_end)` per shard (`128` shards).
        shards: Vec<(usize, usize, usize)>,
        shard_rows: usize,
        warm_handle: Option<JoinHandle<()>>,
    },
}

impl PleBacking {
    #[inline]
    fn row_slice(&self, row: usize, hd: usize) -> &[u8] {
        match self {
            PleBacking::Contiguous(buf) => {
                let s = buf.as_slice();
                let off = row * hd;
                &s[off..off + hd]
            }
            PleBacking::MmapShards { store, shards, shard_rows, .. } => {
                let s_idx = row / *shard_rows;
                let r_loc = row - s_idx * *shard_rows;
                let (fi, ds, de) = shards[s_idx];
                let slice = store.raw_shard_slice(fi, ds, de);
                let off = r_loc * hd;
                &slice[off..off + hd]
            }
        }
    }

    #[inline]
    fn row_ptr(&self, row: usize, hd: usize) -> *const u8 {
        self.row_slice(row, hd).as_ptr()
    }
}

/// Host-pinned or zero-copy mmap FP8 PLE N-gram Embedding Table (`19.074 GiB` in DDR5/page-cache, `0 GiB` GPU VRAM).
pub struct PleHostTable {
    pub config: PleHashConfig,
    pub weight_scale: f32,
    backing: PleBacking,
    e4m3_scaled_f32_lut: [f32; 256],
    e4m3_scaled_bf16_lut: [u16; 256],
}

impl PleHostTable {
    fn build_luts(weight_scale: f32) -> ([f32; 256], [u16; 256]) {
        let mut f32_lut = [0.0f32; 256];
        let mut bf16_lut = [0u16; 256];
        for i in 0..256 {
            let v = e4m3_to_f32(i as u8) * weight_scale;
            f32_lut[i] = v;
            bf16_lut[i] = bf16::from_f32(v).to_bits();
        }
        (f32_lut, bf16_lut)
    }

    /// Construct directly from an in-memory buffer (used for unit tests or custom pinned allocators).
    pub fn from_parts(
        config: PleHashConfig,
        weight_scale: f32,
        fp8_table: PinnedHostBuffer,
    ) -> Result<Self> {
        let expected_bytes = config.total_rows * config.head_dim;
        ensure!(
            fp8_table.len() == expected_bytes,
            "PLE FP8 table length {} != expected {} ({} rows x {} dim)",
            fp8_table.len(),
            expected_bytes,
            config.total_rows,
            config.head_dim
        );
        let (e4m3_scaled_f32_lut, e4m3_scaled_bf16_lut) = Self::build_luts(weight_scale);
        Ok(Self {
            config,
            weight_scale,
            backing: PleBacking::Contiguous(fp8_table),
            e4m3_scaled_f32_lut,
            e4m3_scaled_bf16_lut,
        })
    }

    /// Instant zero-copy mmap view over all `split_ngram_parts` (128) FP8 shards in `SafetensorsStore`!
    /// Eliminates the `19.07 GiB` allocation & copy at startup (~18 s -> ~1 ms, -19.07 GiB RAM!).
    pub fn load_mmap_from_store(
        store: Arc<SafetensorsStore>,
        lm_prefix: &str,
        layer_idx: usize,
        eos_token_id: u32,
        heads_per_ngram: usize,
        split_ngram_parts: usize,
    ) -> Result<Self> {
        let (cfg, weight_scale, shard_rows) = Self::load_metadata_from_store(
            &store,
            lm_prefix,
            layer_idx,
            eos_token_id,
            heads_per_ngram,
            split_ngram_parts,
        )?;
        let shard_bytes = shard_rows * cfg.head_dim;
        let p = format!("{lm_prefix}.layers.{layer_idx}.ple.ple_embedding");
        let mut shards = Vec::with_capacity(split_ngram_parts);
        for s in 0..split_ngram_parts {
            let name = format!("{p}.ngram_embedding.shard_{s}.weight");
            let info = store
                .tensor_info(&name)
                .with_context(|| format!("missing PLE shard {name}"))?;
            ensure!(
                info.dtype == crate::dtype::DType::F8E4M3,
                "PLE shard {name} has dtype {:?}, expected F8E4M3",
                info.dtype
            );
            ensure!(
                info.shape == [shard_rows, cfg.head_dim],
                "PLE shard {name} shape {:?} != expected [{shard_rows}, {}]",
                info.shape,
                cfg.head_dim
            );
            ensure!(
                info.nbytes() == shard_bytes,
                "PLE shard {name} length {} != expected {shard_bytes}",
                info.nbytes()
            );
            shards.push((info.shard_index, info.data_start, info.data_end));
            store.advise_random_shard(info.shard_index, info.data_start, info.data_end);
        }
        // Populate hardware PTEs in parallel WHILE GPU layers upload (~0.8 s overlapped with 2.9 s GPU load!).
        // Call `wait_warm()` at the end of `Qwen4Engine::load()` so ZERO background traffic remains during decode!
        let warm_store = Arc::clone(&store);
        let warm_shards = shards.clone();
        let warm_handle = std::thread::Builder::new()
            .name("ple-pte-warm".to_string())
            .spawn(move || {
                warm_shards.par_iter().for_each(|&(fi, ds, de)| {
                    warm_store.populate_read_shard(fi, ds, de);
                });
            })
            .ok();
        let (e4m3_scaled_f32_lut, e4m3_scaled_bf16_lut) = Self::build_luts(weight_scale);
        Ok(Self {
            config: cfg,
            weight_scale,
            backing: PleBacking::MmapShards {
                store,
                shards,
                shard_rows,
                warm_handle,
            },
            e4m3_scaled_f32_lut,
            e4m3_scaled_bf16_lut,
        })
    }

    /// Join the parallel PTE warmer so all hardware page-table entries are populated before decode starts.
    pub fn wait_warm(&mut self) {
        if let PleBacking::MmapShards { warm_handle, .. } = &mut self.backing {
            if let Some(h) = warm_handle.take() {
                let _ = h.join();
            }
        }
    }
}

impl Drop for PleHostTable {
    fn drop(&mut self) {
        self.wait_warm();
    }
}

impl PleHostTable {

    /// Load only the PLE hash metadata + scalar `weight_scale` from a `SafetensorsStore` (instant,
    /// zero 19 GiB allocation — ideal for hashing & metadata verification).
    pub fn load_metadata_from_store(
        store: &SafetensorsStore,
        lm_prefix: &str,
        layer_idx: usize,
        eos_token_id: u32,
        heads_per_ngram: usize,
        split_ngram_parts: usize,
    ) -> Result<(PleHashConfig, f32, usize)> {
        let p = format!("{lm_prefix}.layers.{layer_idx}.ple.ple_embedding");
        let mult_bytes = store.tensor_bytes(&format!("{p}.layer_multipliers"))?;
        let sizes_bytes = store.tensor_bytes(&format!("{p}.ngram_heads_vocab_sizes"))?;
        let offs_bytes = store.tensor_bytes(&format!("{p}.ngram_heads_offsets"))?;
        let scale_bytes = store.tensor_bytes(&format!("{p}.ngram_embedding.weight_scale"))?;

        let read_i64s = |b: &[u8]| -> Vec<i64> {
            b.chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        let layer_multipliers = read_i64s(mult_bytes);
        let head_vocab_sizes = read_i64s(sizes_bytes);
        let head_offsets = read_i64s(offs_bytes);
        let weight_scale = f32::from_le_bytes(
            scale_bytes
                .try_into()
                .context("PLE weight_scale must be 4-byte F32")?,
        );

        let shard0_info = store
            .tensor_info(&format!("{p}.ngram_embedding.shard_0.weight"))
            .context("missing PLE shard_0.weight")?;
        ensure!(
            shard0_info.shape.len() == 2,
            "unexpected PLE shard_0 shape: {:?}",
            shard0_info.shape
        );
        let shard_rows = shard0_info.shape[0];
        let head_dim = shard0_info.shape[1];
        let total_rows = shard_rows * split_ngram_parts;

        let cfg = PleHashConfig {
            eos_token_id,
            ngram_size: layer_multipliers.len(),
            heads_per_ngram,
            layer_multipliers,
            head_vocab_sizes,
            head_offsets,
            total_rows,
            head_dim,
        };
        Ok((cfg, weight_scale, shard_rows))
    }

    /// Stream all `split_ngram_parts` (128) FP8 shards from `SafetensorsStore` into a contiguous
    /// pinned host buffer using Rayon parallel copy!
    pub fn load_from_store_with_allocator<F>(
        store: &SafetensorsStore,
        lm_prefix: &str,
        layer_idx: usize,
        eos_token_id: u32,
        heads_per_ngram: usize,
        split_ngram_parts: usize,
        alloc_fn: F,
    ) -> Result<Self>
    where
        F: FnOnce(usize) -> Result<PinnedHostBuffer>,
    {
        let (cfg, weight_scale, shard_rows) = Self::load_metadata_from_store(
            store,
            lm_prefix,
            layer_idx,
            eos_token_id,
            heads_per_ngram,
            split_ngram_parts,
        )?;
        let shard_bytes = shard_rows * cfg.head_dim;
        let total_bytes = shard_bytes * split_ngram_parts;
        let mut buf = alloc_fn(total_bytes)?;
        ensure!(
            buf.len() == total_bytes,
            "allocator returned {} bytes, expected {}",
            buf.len(),
            total_bytes
        );

        let p = format!("{lm_prefix}.layers.{layer_idx}.ple.ple_embedding");
        let dst_chunks: Vec<&mut [u8]> = buf.as_mut_slice().chunks_exact_mut(shard_bytes).collect();
        dst_chunks
            .into_par_iter()
            .enumerate()
            .try_for_each(|(s, dst)| -> Result<()> {
                let name = format!("{p}.ngram_embedding.shard_{s}.weight");
                let src = store.tensor_bytes(&name)?;
                ensure!(
                    src.len() == shard_bytes,
                    "PLE shard {s} length {} != expected {shard_bytes}",
                    src.len()
                );
                dst.copy_from_slice(src);
                Ok(())
            })?;

        Self::from_parts(cfg, weight_scale, buf)
    }

    /// Stream all 128 FP8 shards into a 64-byte-aligned host DDR5 buffer.
    pub fn load_from_store(
        store: &SafetensorsStore,
        lm_prefix: &str,
        layer_idx: usize,
        eos_token_id: u32,
        heads_per_ngram: usize,
        split_ngram_parts: usize,
    ) -> Result<Self> {
        Self::load_from_store_with_allocator(
            store,
            lm_prefix,
            layer_idx,
            eos_token_id,
            heads_per_ngram,
            split_ngram_parts,
            PinnedHostBuffer::alloc_aligned,
        )
    }

    /// Gather raw FP8 E4M3 rows `[T, num_heads * head_dim]` (`2 KiB/tok`) using `_mm_prefetch`
    /// and Rayon parallelism for multi-token prefill/verify batches.
    pub fn gather_fp8_raw(&self, row_indices: &[u32], out_fp8: &mut [u8]) -> Result<()> {
        let nh = self.config.num_heads();
        let hd = self.config.head_dim;
        let embed_dim = nh * hd;
        ensure!(
            row_indices.len().is_multiple_of(nh),
            "row_indices len {} must be divisible by num_heads {nh}",
            row_indices.len()
        );
        let t_len = row_indices.len() / nh;
        ensure!(
            out_fp8.len() == t_len * embed_dim,
            "out_fp8 len {} != {}",
            out_fp8.len(),
            t_len * embed_dim
        );
        let backing = &self.backing;
        let total_rows = self.config.total_rows;

        let gather_token = |tok_rows: &[u32], dst: &mut [u8]| -> Result<()> {
            // Prefetch first 4 heads ahead
            for &r in tok_rows.iter().take(4) {
                let ri = r as usize;
                if ri < total_rows {
                    prefetch_128b(backing.row_ptr(ri, hd));
                }
            }
            for h in 0..nh {
                if h + 4 < nh {
                    let next_r = tok_rows[h + 4] as usize;
                    if next_r < total_rows {
                        prefetch_128b(backing.row_ptr(next_r, hd));
                    }
                }
                let r = tok_rows[h] as usize;
                if r >= total_rows {
                    bail!("PLE row index {r} out of bounds (total_rows={total_rows})");
                }
                dst[h * hd..(h + 1) * hd].copy_from_slice(backing.row_slice(r, hd));
            }
            Ok(())
        };

        if t_len >= 4 {
            out_fp8
                .par_chunks_exact_mut(embed_dim)
                .enumerate()
                .try_for_each(|(t, dst)| gather_token(&row_indices[t * nh..(t + 1) * nh], dst))
        } else {
            for t in 0..t_len {
                gather_token(
                    &row_indices[t * nh..(t + 1) * nh],
                    &mut out_fp8[t * embed_dim..(t + 1) * embed_dim],
                )?;
            }
            Ok(())
        }
    }

    /// Gather and dequantize `[T, 2048]` PLE embeddings to FP32 (`e4m3(byte) * weight_scale`).
    pub fn gather_f32(&self, row_indices: &[u32], out_f32: &mut [f32]) -> Result<()> {
        let nh = self.config.num_heads();
        let hd = self.config.head_dim;
        let embed_dim = nh * hd;
        ensure!(row_indices.len().is_multiple_of(nh));
        let t_len = row_indices.len() / nh;
        ensure!(out_f32.len() == t_len * embed_dim);
        let backing = &self.backing;
        let total_rows = self.config.total_rows;
        let lut = &self.e4m3_scaled_f32_lut;

        let gather_token = |tok_rows: &[u32], dst: &mut [f32]| -> Result<()> {
            for &r in tok_rows.iter().take(4) {
                let ri = r as usize;
                if ri < total_rows {
                    prefetch_128b(backing.row_ptr(ri, hd));
                }
            }
            for h in 0..nh {
                if h + 4 < nh {
                    let next_r = tok_rows[h + 4] as usize;
                    if next_r < total_rows {
                        prefetch_128b(backing.row_ptr(next_r, hd));
                    }
                }
                let r = tok_rows[h] as usize;
                if r >= total_rows {
                    bail!("PLE row index {r} out of bounds (total_rows={total_rows})");
                }
                let src = backing.row_slice(r, hd);
                let out = &mut dst[h * hd..(h + 1) * hd];
                for i in 0..hd {
                    out[i] = lut[src[i] as usize];
                }
            }
            Ok(())
        };

        if t_len >= 4 {
            out_f32
                .par_chunks_exact_mut(embed_dim)
                .enumerate()
                .try_for_each(|(t, dst)| gather_token(&row_indices[t * nh..(t + 1) * nh], dst))
        } else {
            for t in 0..t_len {
                gather_token(
                    &row_indices[t * nh..(t + 1) * nh],
                    &mut out_f32[t * embed_dim..(t + 1) * embed_dim],
                )?;
            }
            Ok(())
        }
    }

    /// Gather and dequantize `[T, 2048]` PLE embeddings to BF16 (`u16` bits).
    pub fn gather_bf16(&self, row_indices: &[u32], out_bf16: &mut [u16]) -> Result<()> {
        let nh = self.config.num_heads();
        let hd = self.config.head_dim;
        let embed_dim = nh * hd;
        ensure!(row_indices.len().is_multiple_of(nh));
        let t_len = row_indices.len() / nh;
        ensure!(out_bf16.len() == t_len * embed_dim);
        let backing = &self.backing;
        let total_rows = self.config.total_rows;
        let lut = &self.e4m3_scaled_bf16_lut;

        let gather_token = |tok_rows: &[u32], dst: &mut [u16]| -> Result<()> {
            for &r in tok_rows.iter().take(4) {
                let ri = r as usize;
                if ri < total_rows {
                    prefetch_128b(backing.row_ptr(ri, hd));
                }
            }
            for h in 0..nh {
                if h + 4 < nh {
                    let next_r = tok_rows[h + 4] as usize;
                    if next_r < total_rows {
                        prefetch_128b(backing.row_ptr(next_r, hd));
                    }
                }
                let r = tok_rows[h] as usize;
                if r >= total_rows {
                    bail!("PLE row index {r} out of bounds (total_rows={total_rows})");
                }
                let src = backing.row_slice(r, hd);
                let out = &mut dst[h * hd..(h + 1) * hd];
                for i in 0..hd {
                    out[i] = lut[src[i] as usize];
                }
            }
            Ok(())
        };

        if t_len >= 4 {
            out_bf16
                .par_chunks_exact_mut(embed_dim)
                .enumerate()
                .try_for_each(|(t, dst)| gather_token(&row_indices[t * nh..(t + 1) * nh], dst))
        } else {
            for t in 0..t_len {
                gather_token(
                    &row_indices[t * nh..(t + 1) * nh],
                    &mut out_bf16[t * embed_dim..(t + 1) * embed_dim],
                )?;
            }
            Ok(())
        }
    }
}

enum EmbedBacking {
    Owned(PinnedHostBuffer),
    Mmap {
        store: Arc<SafetensorsStore>,
        shard_index: usize,
        data_start: usize,
        data_end: usize,
    },
}

impl EmbedBacking {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            EmbedBacking::Owned(b) => b.as_slice(),
            EmbedBacking::Mmap {
                store,
                shard_index,
                data_start,
                data_end,
            } => store.raw_shard_slice(*shard_index, *data_start, *data_end),
        }
    }
}

/// Host-pinned or zero-copy mmap `embed_tokens` BF16 table (`[248320, 2048]` = `0.947 GiB`, `0 GiB` GPU VRAM).
pub struct HostEmbedTable {
    pub vocab_size: usize,
    pub hidden_size: usize,
    backing: EmbedBacking,
}

impl HostEmbedTable {
    pub fn load_from_store_with_allocator<F>(
        store: &SafetensorsStore,
        tensor_name: &str,
        alloc_fn: F,
    ) -> Result<Self>
    where
        F: FnOnce(usize) -> Result<PinnedHostBuffer>,
    {
        let info = store
            .tensor_info(tensor_name)
            .with_context(|| format!("missing embedding tensor {tensor_name}"))?;
        ensure!(
            info.dtype == crate::dtype::DType::BF16,
            "embedding tensor {tensor_name} has dtype {:?}, expected BF16",
            info.dtype
        );
        ensure!(
            info.shape.len() == 2,
            "unexpected embed_tokens shape {:?} for {tensor_name}",
            info.shape
        );
        let vocab_size = info.shape[0];
        let hidden_size = info.shape[1];
        let expected_bytes = vocab_size
            .checked_mul(hidden_size)
            .and_then(|v| v.checked_mul(2))
            .with_context(|| format!("embed_tokens byte size overflow for {tensor_name}"))?;
        ensure!(
            info.nbytes() == expected_bytes,
            "embedding tensor {tensor_name} byte length {} != expected {expected_bytes}",
            info.nbytes()
        );
        let src = store.tensor_bytes(tensor_name)?;
        let mut buf = alloc_fn(src.len())?;
        buf.as_mut_slice().copy_from_slice(src);
        Ok(Self {
            vocab_size,
            hidden_size,
            backing: EmbedBacking::Owned(buf),
        })
    }

    pub fn load_from_store(store: &SafetensorsStore, tensor_name: &str) -> Result<Self> {
        Self::load_from_store_with_allocator(store, tensor_name, PinnedHostBuffer::alloc_aligned)
    }

    /// Instant zero-copy mmap view over `embed_tokens` (`0` copy, `0` extra RAM!).
    pub fn load_mmap_from_store(store: Arc<SafetensorsStore>, tensor_name: &str) -> Result<Self> {
        let info = store
            .tensor_info(tensor_name)
            .with_context(|| format!("missing embedding tensor {tensor_name}"))?;
        ensure!(
            info.dtype == crate::dtype::DType::BF16,
            "embedding tensor {tensor_name} has dtype {:?}, expected BF16",
            info.dtype
        );
        ensure!(
            info.shape.len() == 2,
            "unexpected embed_tokens shape {:?} for {tensor_name}",
            info.shape
        );
        let vocab_size = info.shape[0];
        let hidden_size = info.shape[1];
        let expected_bytes = vocab_size
            .checked_mul(hidden_size)
            .and_then(|v| v.checked_mul(2))
            .with_context(|| format!("embed_tokens byte size overflow for {tensor_name}"))?;
        ensure!(
            info.nbytes() == expected_bytes,
            "embedding tensor {tensor_name} byte length {} != expected {expected_bytes}",
            info.nbytes()
        );
        let (shard_index, data_start, data_end) = (info.shard_index, info.data_start, info.data_end);
        store.advise_random_shard(shard_index, data_start, data_end);
        store.populate_read_shard(shard_index, data_start, data_end);
        Ok(Self {
            vocab_size,
            hidden_size,
            backing: EmbedBacking::Mmap {
                store,
                shard_index,
                data_start,
                data_end,
            },
        })
    }

    /// Gather `[T, hidden_size]` BF16 raw bytes (`4 KiB/tok`) for H2D transfer.
    pub fn gather_bf16_bytes(&self, token_ids: &[u32], out_bytes: &mut [u8]) -> Result<()> {
        let row_bytes = self.hidden_size * 2;
        ensure!(out_bytes.len() == token_ids.len() * row_bytes);
        let src = self.backing.as_slice();
        for (i, &tid) in token_ids.iter().enumerate() {
            let idx = tid as usize;
            if idx >= self.vocab_size {
                bail!("token id {tid} >= vocab_size {}", self.vocab_size);
            }
            out_bytes[i * row_bytes..(i + 1) * row_bytes]
                .copy_from_slice(&src[idx * row_bytes..(idx + 1) * row_bytes]);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::f32_to_e4m3_rn;
    use std::path::PathBuf;

    #[test]
    fn test_ple_splitmix64_and_primes_match_checkpoint_constants() {
        // Exact checkpoint constants from Qwen4-35B-A3B-NVFP4:
        // vocab_size=248320, ngram_size=3, ple_layer_index=0, seed=1234
        let mults = build_ple_layer_multipliers(248_320, 3, 0, 1234);
        assert_eq!(mults, vec![23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]);

        let (sizes, offsets, total) = build_ple_head_primes_and_offsets(10_000_000, 16, 0);
        assert_eq!(
            sizes,
            vec![
                10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
                10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
            ]
        );
        assert_eq!(
            offsets,
            vec![
                0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
                80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444,
                150002747,
            ]
        );
        assert_eq!(total, 160_003_086);
        assert_eq!(total.div_ceil(512) * 512, 160_003_584);
    }

    #[test]
    fn test_ple_hash_eos_reset_rollback_and_python_reference_parity() {
        let eos: u32 = 248_044;
        let mults = build_ple_layer_multipliers(248_320, 3, 0, 1234);
        let (sizes, offsets, _) = build_ple_head_primes_and_offsets(10_000_000, 16, 0);
        let cfg = PleHashConfig {
            eos_token_id: eos,
            ngram_size: 3,
            heads_per_ngram: 8,
            layer_multipliers: mults,
            head_vocab_sizes: sizes,
            head_offsets: offsets,
            total_rows: 160_003_584,
            head_dim: 128,
        };

        // Sequence with EOS mid-sequence + repeated EOS + normal tokens
        let seq: Vec<u32> = vec![101, 202, 303, eos, 404, 505, 606, eos, eos, 707, 808];
        let mut st = PleSequenceState::new(eos);
        let all_at_once = cfg.hash_sequence_advance(&mut st, &seq);

        // Verify token-by-token streaming matches full-sequence batching 100% identically!
        let mut st_stream = PleSequenceState::new(eos);
        let mut streamed = Vec::new();
        for &tok in &seq {
            streamed.extend_from_slice(&cfg.hash_sequence_advance(&mut st_stream, &[tok]));
        }
        assert_eq!(all_at_once, streamed);
        assert_eq!(st, st_stream);

        // Verify speculative verify read-only + partial accept + rollback!
        let mut st_spec = PleSequenceState::new(eos);
        let _ = cfg.hash_sequence_advance(&mut st_spec, &seq[..3]); // [101, 202, 303]
        let snap = st_spec.snapshot();

        // Draft 4 speculative tokens [999, 888, 777, 666], peek read-only, verify state untouched!
        let _draft_rows = cfg.hash_sequence_readonly(&st_spec, &[999, 888, 777, 666]);
        assert_eq!(st_spec, snap);

        // Simulate bad advance + restore rollback, then commit only real tokens [eos, 404]
        let _ = cfg.hash_sequence_advance(&mut st_spec, &[999, 888]);
        assert_ne!(st_spec, snap);
        st_spec.restore(snap);
        assert_eq!(st_spec, snap);
        st_spec.commit_accepted(&seq[3..5]); // [eos, 404]
        let tail_rows = cfg.hash_sequence_advance(&mut st_spec, &seq[5..]);
        assert_eq!(tail_rows, all_at_once[5 * 16..]);

        // Cross-check directly against exact Python `modeling_qwen4_moe.py` `_shift_right_ignore_eos` + hash!
        let venv_py = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join(".venv/bin/python3");
        if venv_py.exists() {
            let py = r#"
import json, torch
eos = 248044
mult = torch.tensor([23703573157769, 20109073645365, 8052911324071], dtype=torch.long)
sizes = torch.tensor([10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339], dtype=torch.long)
offs = torch.tensor([0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747], dtype=torch.long)

def shift_right_ignore_eos(token_ids, shift):
    if shift == 0:
        return token_ids
    bs, sl = token_ids.shape
    pos = torch.arange(sl, dtype=torch.long)
    eos_pos = torch.where(token_ids == eos, pos, -1)
    prev_inc = torch.cummax(eos_pos, dim=1).values
    prev = torch.cat([eos_pos.new_full((bs, 1), -1), prev_inc[:, :-1]], dim=1)
    seg_start = prev + 1
    pos_in_seg = pos.unsqueeze(0) - seg_start
    src_pos = pos - shift
    gpos = src_pos.clamp_min(0).unsqueeze(0).expand(bs, -1)
    shifted = token_ids.gather(1, gpos)
    valid = (pos_in_seg >= shift) & (src_pos.unsqueeze(0) >= 0)
    return torch.where(valid, shifted, token_ids.new_full((), eos))

inp = torch.tensor([[101, 202, 303, eos, 404, 505, 606, eos, eos, 707, 808]], dtype=torch.long)
hist = torch.cat([inp.new_full((1, 2), eos), inp], dim=-1)
sh = [shift_right_ignore_eos(hist, s) for s in range(3)]
blocks = []
for ng in range(2, 4):
    sidx = (ng - 2) * 8
    eidx = sidx + 8
    mixed = sh[0] * mult[0]
    for p in range(1, ng):
        mixed = torch.bitwise_xor(mixed, sh[p] * mult[p])
    blocks.append(torch.remainder(mixed.unsqueeze(-1), sizes[sidx:eidx].view(1, 1, -1)) + offs[sidx:eidx].view(1, 1, -1))
ids = torch.cat(blocks, dim=-1)[:, -inp.shape[1]:].reshape(-1).tolist()
print(json.dumps(ids))
"#;
            let out = std::process::Command::new(&venv_py)
                .args(["-B", "-c", py])
                .output()
                .expect("failed to run python PLE oracle");
            assert!(
                out.status.success(),
                "python PLE oracle failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let py_rows: Vec<u32> = serde_json::from_slice(&out.stdout).unwrap();
            assert_eq!(all_at_once, py_rows, "PLE hash mismatch vs PyTorch reference");
        }
    }

    #[test]
    fn test_ple_host_table_synthetic_gather_and_real_checkpoint_spot_check() {
        // 1. Synthetic gather test (T=1 single-token and T=8 Rayon parallel)
        let num_rows = 2048usize;
        let head_dim = 128usize;
        let scale = 0.005126953125f32;
        let mut buf = PinnedHostBuffer::alloc_aligned(num_rows * head_dim).unwrap();
        for r in 0..num_rows {
            for c in 0..head_dim {
                let val = (((r * 17 + c * 31) % 251) as f32 - 125.0) * 0.5;
                buf.as_mut_slice()[r * head_dim + c] = f32_to_e4m3_rn(val);
            }
        }
        let cfg = PleHashConfig {
            eos_token_id: 248_044,
            ngram_size: 3,
            heads_per_ngram: 8,
            layer_multipliers: vec![13, 29, 47],
            head_vocab_sizes: vec![127; 16],
            head_offsets: (0..16).map(|i| i * 128).collect(),
            total_rows: num_rows,
            head_dim,
        };
        let tbl = PleHostTable::from_parts(cfg, scale, buf).unwrap();
        let mut st = PleSequenceState::new(248_044);
        let tokens = [10u32, 20, 30, 40, 50, 60, 70, 80];
        let rows = tbl.config.hash_sequence_advance(&mut st, &tokens);

        let mut out_fp8 = vec![0u8; 8 * 2048];
        let mut out_f32 = vec![0.0f32; 8 * 2048];
        let mut out_bf16 = vec![0u16; 8 * 2048];
        tbl.gather_fp8_raw(&rows, &mut out_fp8).unwrap();
        tbl.gather_f32(&rows, &mut out_f32).unwrap();
        tbl.gather_bf16(&rows, &mut out_bf16).unwrap();

        for t in 0..8 {
            for h in 0..16 {
                let r = rows[t * 16 + h] as usize;
                for c in 0..128 {
                    let b = tbl.backing.row_slice(r, 128)[c];
                    let idx = t * 2048 + h * 128 + c;
                    assert_eq!(out_fp8[idx], b);
                    let expected_f32 = e4m3_to_f32(b) * scale;
                    assert_eq!(out_f32[idx].to_bits(), expected_f32.to_bits());
                    assert_eq!(out_bf16[idx], bf16::from_f32(expected_f32).to_bits());
                }
            }
        }

        // 2. Real checkpoint metadata + direct shard lookup verification (zero 19 GiB RAM overhead!)
        let model_dir = PathBuf::from(
            std::env::var("QWEN4_MODEL_DIR")
                .unwrap_or_else(|_| "./models/Qwen4-35B-A3B-NVFP4".to_string()),
        );
        if model_dir.exists() {
            let store = SafetensorsStore::open_from_dir(&model_dir).unwrap();
            let (real_cfg, real_scale, shard_rows) = PleHostTable::load_metadata_from_store(
                &store,
                "model.language_model",
                1,
                248_044,
                8,
                128,
            )
            .unwrap();
            assert_eq!(shard_rows, 1_250_028);
            assert_eq!(real_cfg.total_rows, 160_003_584);
            assert_eq!(real_cfg.head_dim, 128);
            assert!((real_scale - 0.005126953125).abs() < 1e-12);
            assert_eq!(
                real_cfg.layer_multipliers,
                vec![23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]
            );
            // Verify every hashed index for real prompt tokens lands strictly within valid shard bounds
            let mut st_real = PleSequenceState::new(248_044);
            let real_rows = real_cfg.hash_sequence_advance(&mut st_real, &[248045, 846, 198, 7734]);
            for &r in &real_rows {
                let shard = (r as usize) / shard_rows;
                let local = (r as usize) % shard_rows;
                assert!(shard < 128 && local < shard_rows);
            }
        }
    }
}
