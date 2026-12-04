use crate::context::{CudaContext, CudaStream, DeviceBuffer, PinnedHostBuffer};
use crate::graph::GuardedStepGraph;
use crate::ops_decode::DecodeFastKernels;
use crate::ops_dflash2::{DFlash2Kernels, DFlash2MsSlotDesc, DFlash2MsTapWriteDesc};
use anyhow::{bail, Context, Result};
use genesis_core::{
    quantize_bf16_matrix_to_nvfp4_4bit, quantize_bf16_matrix_to_rowfp8,
    tokenizer::VocabShortlist, CheckpointConfig, DFlash2Config, SafetensorsStore,
};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn bytes_to_u16_vec(bytes: &[u8]) -> Vec<u16> {
    assert_eq!(bytes.len() % 2, 0);
    if (bytes.as_ptr() as usize) % 2 == 0 {
        unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const u16, bytes.len() / 2) }.to_vec()
    } else {
        bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }
}

fn read_bf16(store: &SafetensorsStore, name: &str) -> Result<Vec<u16>> {
    let raw = store.tensor_bytes(name).with_context(|| format!("missing DFlash 2 tensor {name}"))?;
    Ok(bytes_to_u16_vec(raw))
}

enum DFlashMat {
    RowFp8 {
        q_e4m3: DeviceBuffer<u8>,
        row_scales: DeviceBuffer<f32>,
        cols: usize,
    },
    Nvfp4 {
        packed_q: DeviceBuffer<u8>,
        bases: DeviceBuffer<u8>,
        offsets_u32: DeviceBuffer<u32>,
        global_scale: f32,
        cols: usize,
    },
}

impl DFlashMat {
    fn from_bf16(
        ctx: &CudaContext,
        w_bf16: &[u16],
        rows: usize,
        cols: usize,
        use_nvfp4: bool,
    ) -> Result<(Self, usize)> {
        if use_nvfp4 && cols % 128 == 0 {
            let q = quantize_bf16_matrix_to_nvfp4_4bit(w_bf16, rows, cols);
            let packed_q = ctx.alloc_from_slice(&q.packed_q)?;
            let bases = ctx.alloc_from_slice(&q.bases)?;
            let offsets_u32 = ctx.alloc_from_slice(&q.offsets_u32)?;
            let bytes = packed_q.byte_len() + bases.byte_len() + offsets_u32.byte_len();
            Ok((
                Self::Nvfp4 {
                    packed_q,
                    bases,
                    offsets_u32,
                    global_scale: q.global_scale,
                    cols,
                },
                bytes,
            ))
        } else {
            let q = quantize_bf16_matrix_to_rowfp8(w_bf16, rows, cols);
            let q_e4m3 = ctx.alloc_from_slice(&q.q_e4m3)?;
            let row_scales = ctx.alloc_from_slice(&q.row_scales)?;
            let bytes = q_e4m3.byte_len() + row_scales.byte_len();
            Ok((
                Self::RowFp8 {
                    q_e4m3,
                    row_scales,
                    cols,
                },
                bytes,
            ))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm(
        &self,
        k: &DFlash2Kernels,
        stream: &CudaStream,
        x_bf16: u64,
        out_bf16: u64,
        t: usize,
        n: usize,
    ) -> Result<()> {
        match self {
            Self::RowFp8 { q_e4m3, row_scales, cols } => {
                k.rowfp8_gemm(stream, x_bf16, q_e4m3.device_ptr(), row_scales.device_ptr(), out_bf16, t, n, *cols)?;
            }
            Self::Nvfp4 { packed_q, bases, offsets_u32, global_scale, cols } => {
                k.nvfp4_gemm(
                    stream,
                    x_bf16,
                    packed_q.device_ptr(),
                    bases.device_ptr(),
                    offsets_u32.device_ptr(),
                    *global_scale,
                    out_bf16,
                    t,
                    n,
                    *cols,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_typed(
        &self,
        k: &DFlash2Kernels,
        stream: &CudaStream,
        x_in: u64,
        out_bf16: u64,
        t: usize,
        n: usize,
        x_is_h16: bool,
    ) -> Result<()> {
        match self {
            Self::RowFp8 { q_e4m3, row_scales, cols } => {
                k.rowfp8_gemm_typed(stream, x_in, q_e4m3.device_ptr(), row_scales.device_ptr(), out_bf16, t, n, *cols, x_is_h16)?;
            }
            Self::Nvfp4 { packed_q, bases, offsets_u32, global_scale, cols } => {
                k.nvfp4_gemm_typed(
                    stream,
                    x_in,
                    packed_q.device_ptr(),
                    bases.device_ptr(),
                    offsets_u32.device_ptr(),
                    *global_scale,
                    out_bf16,
                    t,
                    n,
                    *cols,
                    x_is_h16,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_conv1_resid(
        &self,
        k: &DFlash2Kernels,
        stream: &CudaStream,
        x_in: u64,
        tmp_bf16: u64,
        dyn_delta: u64,
        base_kernel: u64,
        resid_io: u64,
        t: usize,
        block_b: usize,
        n: usize,
        grp: usize,
        conv_flags: usize,
        x_is_h16: bool,
    ) -> Result<()> {
        let max_b = if t <= 8 { 8usize } else { 16usize };
        let can_fuse = block_b <= max_b && (max_b % block_b == 0);
        if can_fuse {
            match self {
                Self::RowFp8 { q_e4m3, row_scales, cols } => {
                    k.rowfp8_gemm_conv1_resid(
                        stream,
                        x_in,
                        q_e4m3.device_ptr(),
                        row_scales.device_ptr(),
                        dyn_delta,
                        base_kernel,
                        resid_io,
                        resid_io,
                        t,
                        n,
                        *cols,
                        grp,
                        conv_flags,
                        x_is_h16,
                    )?;
                    return Ok(());
                }
                Self::Nvfp4 { packed_q, bases, offsets_u32, global_scale, cols } => {
                    k.nvfp4_gemm_conv1_resid(
                        stream,
                        x_in,
                        packed_q.device_ptr(),
                        bases.device_ptr(),
                        offsets_u32.device_ptr(),
                        *global_scale,
                        dyn_delta,
                        base_kernel,
                        resid_io,
                        resid_io,
                        t,
                        n,
                        *cols,
                        grp,
                        conv_flags,
                        x_is_h16,
                    )?;
                    return Ok(());
                }
            }
        }
        self.gemm_typed(k, stream, x_in, tmp_bf16, t, n, x_is_h16)?;
        k.grouped_dyn_conv(stream, tmp_bf16, dyn_delta, base_kernel, resid_io, resid_io, t, n, grp, conv_flags)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_row_slice(
        &self,
        row_offset: usize,
        rows_sub: usize,
        k: &DFlash2Kernels,
        stream: &CudaStream,
        x_bf16: u64,
        out_bf16: u64,
        t: usize,
    ) -> Result<()> {
        match self {
            Self::RowFp8 { q_e4m3, row_scales, cols } => {
                let q_ptr = q_e4m3.device_ptr() + (row_offset * *cols) as u64;
                let s_ptr = row_scales.device_ptr() + (row_offset * 4) as u64;
                k.rowfp8_gemm(stream, x_bf16, q_ptr, s_ptr, out_bf16, t, rows_sub, *cols)?;
            }
            Self::Nvfp4 { packed_q, bases, offsets_u32, global_scale, cols } => {
                let pq_ptr = packed_q.device_ptr() + (row_offset * (*cols / 2)) as u64;
                let b_ptr = bases.device_ptr() + row_offset as u64;
                let o_ptr = offsets_u32.device_ptr() + (row_offset * (*cols / 128) * 4) as u64;
                k.nvfp4_gemm(stream, x_bf16, pq_ptr, b_ptr, o_ptr, *global_scale, out_bf16, t, rows_sub, *cols)?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn swiglu(
        gate: &Self,
        up: &Self,
        k: &DFlash2Kernels,
        stream: &CudaStream,
        x_in: u64,
        out_ptr: u64,
        t: usize,
        inter: usize,
        io_is_h16: bool,
    ) -> Result<()> {
        match (gate, up) {
            (
                Self::RowFp8 { q_e4m3: wg, row_scales: wgs, cols },
                Self::RowFp8 { q_e4m3: wu, row_scales: wus, .. },
            ) => {
                k.swiglu_rowfp8_typed(
                    stream,
                    x_in,
                    wg.device_ptr(),
                    wgs.device_ptr(),
                    wu.device_ptr(),
                    wus.device_ptr(),
                    out_ptr,
                    t,
                    inter,
                    *cols,
                    io_is_h16,
                )?;
            }
            (
                Self::Nvfp4 { packed_q: wgp, bases: wgb, offsets_u32: wgo, global_scale: wgs, cols },
                Self::Nvfp4 { packed_q: wup, bases: wub, offsets_u32: wuo, global_scale: wus, .. },
            ) => {
                k.swiglu_nvfp4_typed(
                    stream,
                    x_in,
                    wgp.device_ptr(),
                    wgb.device_ptr(),
                    wgo.device_ptr(),
                    *wgs,
                    wup.device_ptr(),
                    wub.device_ptr(),
                    wuo.device_ptr(),
                    *wus,
                    out_ptr,
                    t,
                    inter,
                    *cols,
                    io_is_h16,
                )?;
            }
            _ => bail!("DFlashMat::swiglu requires matching gate/up precision"),
        }
        Ok(())
    }
}

struct DFlash2Layer {
    input_ln: DeviceBuffer<u16>,
    post_attn_ln: DeviceBuffer<u16>,
    q_norm: DeviceBuffer<u16>,
    k_norm: DeviceBuffer<u16>,
    attn_conv_base: DeviceBuffer<u16>,  // [2, 2, 2304]
    attn_conv_kproj: DFlashMat,         // [576, 2304]
    mlp_conv_base: DeviceBuffer<u16>,   // [2, 2, 2304]
    mlp_conv_kproj: DFlashMat,          // [576, 2304]
    qkv_w: DFlashMat,                   // [6144, 2304] = [q(4096); k(1024); v(1024)]
    o_w: DFlashMat,                     // [2304, 4096]
    gate_w: DFlashMat,                  // [6912, 2304]
    up_w: DFlashMat,                    // [6912, 2304]
    down_w: DFlashMat,                  // [2304, 6912]
    // 5-layer BF16 KV ring cache [ring_cap, 8, 128]
    k_ring: DeviceBuffer<u16>,
    v_ring: DeviceBuffer<u16>,
}

struct Nvfp4DrafterLmHead {
    packed_q: DeviceBuffer<u8>,
    bases: DeviceBuffer<u8>,
    offsets_u32: DeviceBuffer<u32>,
    global_scale: f32,
    vocab_remap: Option<DeviceBuffer<u32>>,
    shortlist_n: usize,
    is_shortlist: Vec<bool>,
}

/// Optional tuning/ablation toggles for empirical DFlash 2 verification.
#[derive(Debug, Clone, Copy)]
pub struct DFlash2Options {
    /// Apply target `embed_norm` to draft block embeddings (required for Inkling 2 Mini!).
    pub use_embed_norm: bool,
    /// Enable DFlash 2 pairwise candidate selector (false = unary argmax ablation).
    pub use_selector: bool,
    /// Compute `kernel_projection` on post-layernorm `h_norm` (true) vs pre-layernorm `h` (false).
    pub kproj_on_norm: bool,
    /// Compute `candidate_selector.hidden_projection` on post-final-norm `h_final` (true) vs pre-norm `h` (false).
    pub hproj_on_norm: bool,
    /// Dynamic conv mode: 0 = base + delta, 1 = base + tanh(delta), 2 = identity (no conv).
    pub conv_mode: usize,
    /// Use dedicated 4-bit NVFP4 drafter LM head (~234 MiB, 2x faster!) while keeping target verifier 100% RowFP8!
    pub use_nvfp4_lm_head: bool,
    /// Use sorted-row ~103K ASCII+Ġ/Ċ/ĉ shortlist on the drafter NVFP4 LM head (-48% DRAM traffic, 0 quality loss!).
    pub use_shortlist: bool,
}

impl Default for DFlash2Options {
    fn default() -> Self {
        Self {
            use_embed_norm: true,
            use_selector: true,
            kproj_on_norm: true,
            hproj_on_norm: true,
            conv_mode: 0,
            use_nvfp4_lm_head: true,
            use_shortlist: std::env::var("GENESIS_DFLASH_NO_SHORTLIST").as_deref() != Ok("1"),
        }
    }
}

/// Lossless Host-DDR5 snapshot of DFlash 2's 5-layer BF16 KV ring window (`<= 2048` tokens)
/// attached to a Radix Frontier Checkpoint for 100% bit-exact warm-turn speculative acceptance!
#[derive(Debug, Clone)]
pub struct DFlash2KvFrontier {
    pub ctx_len: usize,
    pub start_pos: usize,
    pub num_tokens: usize,
    /// `[5, num_tokens * 1024 * 2]` bytes each for K and V in logical order `[start_pos..start_pos+num_tokens)`.
    pub k_layers: Vec<Vec<u8>>,
    pub v_layers: Vec<Vec<u8>>,
}

/// GPU-resident active slot backup of DFlash 2's live 2048-token KV window (`~40 MiB/slot`)
/// for `< 0.05 ms` GPU-to-GPU slot switching across `C=1..8` concurrent streams!
pub struct DFlash2KvSlotGpu {
    pub ctx_len: usize,
    pub start_pos: usize,
    pub num_tokens: usize,
    pub k_buf: DeviceBuffer<u16>, // [5, 2048, 1024]
    pub v_buf: DeviceBuffer<u16>, // [5, 2048, 1024]
}

/// Output of one DFlash 2 draft block (`B = 8` tokens: `tokens[0] = anchor`, `tokens[1..B]` drafted).
#[derive(Debug, Clone)]
pub struct DraftBlockOutput {
    pub tokens: Vec<u32>,            // [B]
    pub cand_ids: Vec<[u32; 16]>,    // [B - 1]
    pub sel_logits: Vec<[f32; 16]>,  // [B - 1] softcapped S_t(a_{t-1}, b) along chosen path
    pub raw_logits: Vec<[f32; 16]>,  // [B - 1] raw un-softcapped U_t(b)
    pub h_proj: Vec<[f32; 256]>,     // [B - 1] H_t for instant zero-forward-pass 2nd tree branch!
}

/// Clean-sheet Blackwell SM120a DFlash 2 Drafter (Per-Row FP8 weights + BF16 KV ring + CandidateSelector).
pub struct DFlash2Drafter {
    pub cfg: DFlash2Config,
    pub opts: DFlash2Options,
    model_dir: PathBuf,
    k: DFlash2Kernels,
    ring_cap: usize,
    slot_kv_window: usize,
    valid_kv_window: usize,
    ctx_len: usize,
    alloc_bytes: usize,

    // Context fusion + final norm + candidate selector + optional drafter-only NVFP4 LM head
    use_nvfp4_weights: bool,
    allow_shortlist: bool,
    fc_w: DFlashMat,                       // [2304, 9216] (Bank 0 base)
    fc_w_bank1: Option<DFlashMat>,         // [2304, 9216] (optional 3F-4 Ridge-aligned Bank 1)
    nvfp4_lm_head: Option<Nvfp4DrafterLmHead>, // [200058, 2304] (~234 MiB, 2x faster draft LM head!)
    hidden_norm: DeviceBuffer<u16>,        // [2304]
    final_norm: DeviceBuffer<u16>,         // [2304]
    sel_hidden_proj: DeviceBuffer<u16>,    // [256, 2304]
    sel_pred_cb: DeviceBuffer<u16>,        // [201024, 256]
    sel_succ_cb: DeviceBuffer<u16>,        // [201024, 256]
    // Host-side mirrors of selector codebooks for <2 us zero-sync 2nd-branch tree scoring
    pred_cb_host: Vec<u16>,
    succ_cb_host: Vec<u16>,

    layers: Vec<DFlash2Layer>,

    // Device scratch buffers (sized for max_ctx_batch=2048 for prefill ctx KV + C*B <= 32 batched draft!)
    d_meta_pos: DeviceBuffer<i32>,         // [4] = base_pos per stream (graph-capturable!)
    d_meta_tap_pos: DeviceBuffer<i32>,     // [1] = tap start_pos (graph-capturable!)
    d_ms_slots: DeviceBuffer<DFlash2MsSlotDesc>, // [4] per-stream KV slot descriptors
    d_block_tokens: DeviceBuffer<u32>,     // [32]
    d_h: DeviceBuffer<u16>,                // [32, 2304]
    d_h_norm: DeviceBuffer<u16>,           // [32, 2304]
    d_h_conv: DeviceBuffer<u16>,           // [32, 2304]
    d_dyn_delta: DeviceBuffer<u16>,        // [32, 576]
    d_qkv: DeviceBuffer<u16>,              // [32, 6144]
    d_q: DeviceBuffer<u16>,                // [32, 4096]
    d_k_draft: DeviceBuffer<u16>,          // [32, 1024]
    d_v_draft: DeviceBuffer<u16>,          // [32, 1024]
    d_attn_out: DeviceBuffer<u16>,         // [32, 4096]
    d_attn_pm: DeviceBuffer<f32>,          // [32 * 32 * 16] Split-K Q-packed partials
    d_attn_pl: DeviceBuffer<f32>,          // [32 * 32 * 16]
    d_attn_po: DeviceBuffer<f32>,          // [32 * 32 * 16 * 128]
    d_o_out: DeviceBuffer<u16>,            // [32, 2304]
    d_mlp_mid: DeviceBuffer<u16>,          // [32, 6912]
    d_h_final_h16: DeviceBuffer<u16>,      // [32, 2304] (__half for RowFP8/NVFP4 LM head!)
    d_h_proj: DeviceBuffer<f32>,           // [32, 256]
    d_raw_logits: DeviceBuffer<f32>,       // [32, 200058] (~24.4 MiB)
    d_topk_part_v: DeviceBuffer<f32>,      // [32, 32, 16]
    d_topk_part_i: DeviceBuffer<u32>,      // [32, 32, 16]
    d_topk_v: DeviceBuffer<f32>,           // [32, 16]
    d_topk_i: DeviceBuffer<u32>,           // [32, 16]
    d_sel_logits: DeviceBuffer<f32>,       // [32, 16]
    d_draft_out: DeviceBuffer<u32>,        // [32]
    // Context KV update scratch (chunks up to 256 tokens at a time)
    d_ctx_fc: DeviceBuffer<u16>,           // [256, 2304]
    d_ctx_norm: DeviceBuffer<u16>,         // [256, 2304]
    d_ctx_kv: DeviceBuffer<u16>,           // [256, 2048]
    d_ms_tap_pack: DeviceBuffer<u16>,      // [64, 4 * 2304] packed taps for zero-copy C=2..4 commit!
    d_ms_tap_descs: DeviceBuffer<DFlash2MsTapWriteDesc>, // [64] per-token ring write targets!
    // Cached static CUDA Graphs for B=8/12/16 solo, C=2..64 batched draft blocks, & <=16-token tap appends!
    draft_graphs: HashMap<(usize, usize, u64, u8), GuardedStepGraph>,
    draft_ms_graphs: HashMap<(usize, usize, u64, u8), GuardedStepGraph>,
    draft_fork_graphs: HashMap<(usize, usize, usize, u64, u8), GuardedStepGraph>,
    tap_graphs: HashMap<(usize, u64, usize), GuardedStepGraph>,
    // Page-locked host staging buffers for zero-staging async H2D & D2H on every draft step!
    h_block_tokens: PinnedHostBuffer<u32>,
    h_meta_pos: PinnedHostBuffer<i32>,
    h_ms_slots: PinnedHostBuffer<DFlash2MsSlotDesc>,
    h_draft_out: PinnedHostBuffer<u32>,
    h_topk_i: PinnedHostBuffer<u32>,
    h_topk_v: PinnedHostBuffer<f32>,
    h_sel_logits: PinnedHostBuffer<f32>,
    h_h_proj: PinnedHostBuffer<f32>,
}

impl DFlash2Drafter {
    pub fn load(ctx: &CudaContext, model_dir: impl AsRef<Path>, unpadded_vocab: usize) -> Result<Self> {
        Self::load_with_precision(ctx, model_dir, unpadded_vocab, false)
    }

    pub fn load_with_precision(
        ctx: &CudaContext,
        model_dir: impl AsRef<Path>,
        unpadded_vocab: usize,
        use_nvfp4_weights: bool,
    ) -> Result<Self> {
        Self::load_with_opts(ctx, model_dir, unpadded_vocab, use_nvfp4_weights, None)
    }

    pub fn load_with_opts(
        ctx: &CudaContext,
        model_dir: impl AsRef<Path>,
        unpadded_vocab: usize,
        use_nvfp4_weights: bool,
        slot_kv_window_override: Option<usize>,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let dir = model_dir.as_ref();
        let cfg = match CheckpointConfig::load_from_dir(dir)? {
            CheckpointConfig::DFlash2(c) => *c,
            _ => bail!("{} is not a DFlash 2 drafter checkpoint", dir.display()),
        };
        let store = SafetensorsStore::open_from_dir(dir)?;
        let k = DFlash2Kernels::load(ctx)?;
        let ring_cap = 4096usize; // >= sliding_window(2048) + max_copy_w(2048) for O(1) rollback!
        let max_win = cfg.sliding_window.min(ring_cap);
        let slot_kv_window = match slot_kv_window_override {
            Some(w) => {
                if !w.is_power_of_two() || w < 256 || w > max_win {
                    bail!(
                        "DFlash2 slot_kv_window must be a power of two in 256..={max_win}, got {w}"
                    );
                }
                w
            }
            None => max_win,
        };
        if !slot_kv_window.is_power_of_two() {
            bail!(
                "DFlash2 slot_kv_window must be a power of two (ring mask invariant), got {slot_kv_window}"
            );
        }
        let h = cfg.hidden_size; // 2304
        let inter = cfg.intermediate_size; // 6912
        let mut alloc_bytes = 0usize;

        let fc_bf = read_bf16(&store, "fc.weight")?;
        let (fc_w, b) = DFlashMat::from_bf16(ctx, &fc_bf, h, 4 * h, use_nvfp4_weights)?;
        alloc_bytes += b;

        let hidden_norm = ctx.alloc_from_slice(&read_bf16(&store, "hidden_norm.weight")?)?;
        let final_norm = ctx.alloc_from_slice(&read_bf16(&store, "norm.weight")?)?;
        let sel_hidden_proj = ctx.alloc_from_slice(&read_bf16(&store, "candidate_selector.hidden_projection.weight")?)?;
        let pred_cb_host = read_bf16(&store, "candidate_selector.predecessor_codebook")?;
        let succ_cb_host = read_bf16(&store, "candidate_selector.successor_codebook")?;
        let sel_pred_cb = ctx.alloc_from_slice(&pred_cb_host)?;
        let sel_succ_cb = ctx.alloc_from_slice(&succ_cb_host)?;
        alloc_bytes += hidden_norm.byte_len()
            + final_norm.byte_len()
            + sel_hidden_proj.byte_len()
            + sel_pred_cb.byte_len()
            + sel_succ_cb.byte_len();

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("layers.{l}");
            let input_ln = ctx.alloc_from_slice(&read_bf16(&store, &format!("{p}.input_layernorm.weight"))?)?;
            let post_attn_ln = ctx.alloc_from_slice(&read_bf16(&store, &format!("{p}.post_attention_layernorm.weight"))?)?;
            let q_norm = ctx.alloc_from_slice(&read_bf16(&store, &format!("{p}.self_attn.q_norm.weight"))?)?;
            let k_norm = ctx.alloc_from_slice(&read_bf16(&store, &format!("{p}.self_attn.k_norm.weight"))?)?;
            let attn_conv_base = ctx.alloc_from_slice(&read_bf16(&store, &format!("{p}.attention_conv.base_kernel"))?)?;
            let mlp_conv_base = ctx.alloc_from_slice(&read_bf16(&store, &format!("{p}.mlp_conv.base_kernel"))?)?;

            // Keep tiny 1.3 MiB conv kernel projections in RowFP8 for crisp dynamic conv deltas;
            // quantize the heavy QKV, O, Gate, Up, Down projections to 4-bit NVFP4 in turbo mode!
            let (attn_conv_kproj, b1) = DFlashMat::from_bf16(
                ctx,
                &read_bf16(&store, &format!("{p}.attention_conv.kernel_projection.weight"))?,
                576,
                h,
                false,
            )?;
            let (mlp_conv_kproj, b2) = DFlashMat::from_bf16(
                ctx,
                &read_bf16(&store, &format!("{p}.mlp_conv.kernel_projection.weight"))?,
                576,
                h,
                false,
            )?;

            // Stack Q [4096, 2304] + K [1024, 2304] + V [1024, 2304] -> [6144, 2304]
            let q_bf = read_bf16(&store, &format!("{p}.self_attn.q_proj.weight"))?;
            let k_bf = read_bf16(&store, &format!("{p}.self_attn.k_proj.weight"))?;
            let v_bf = read_bf16(&store, &format!("{p}.self_attn.v_proj.weight"))?;
            let mut qkv_bf = Vec::with_capacity(6144 * h);
            qkv_bf.extend_from_slice(&q_bf);
            qkv_bf.extend_from_slice(&k_bf);
            qkv_bf.extend_from_slice(&v_bf);
            let (qkv_w, b3) = DFlashMat::from_bf16(ctx, &qkv_bf, 6144, h, use_nvfp4_weights)?;

            let (o_w, b4) = DFlashMat::from_bf16(
                ctx,
                &read_bf16(&store, &format!("{p}.self_attn.o_proj.weight"))?,
                h,
                4096,
                use_nvfp4_weights,
            )?;
            let (gate_w, b5) = DFlashMat::from_bf16(
                ctx,
                &read_bf16(&store, &format!("{p}.mlp.gate_proj.weight"))?,
                inter,
                h,
                use_nvfp4_weights,
            )?;
            let (up_w, b6) = DFlashMat::from_bf16(
                ctx,
                &read_bf16(&store, &format!("{p}.mlp.up_proj.weight"))?,
                inter,
                h,
                use_nvfp4_weights,
            )?;
            let (down_w, b7) = DFlashMat::from_bf16(
                ctx,
                &read_bf16(&store, &format!("{p}.mlp.down_proj.weight"))?,
                h,
                inter,
                use_nvfp4_weights,
            )?;

            let k_ring = ctx.alloc_zeroed::<u16>(ring_cap * 8 * 128)?;
            let v_ring = ctx.alloc_zeroed::<u16>(ring_cap * 8 * 128)?;

            alloc_bytes += input_ln.byte_len()
                + post_attn_ln.byte_len()
                + q_norm.byte_len()
                + k_norm.byte_len()
                + attn_conv_base.byte_len()
                + mlp_conv_base.byte_len()
                + b1 + b2 + b3 + b4 + b5 + b6 + b7
                + k_ring.byte_len()
                + v_ring.byte_len();

            layers.push(DFlash2Layer {
                input_ln,
                post_attn_ln,
                q_norm,
                k_norm,
                attn_conv_base,
                attn_conv_kproj,
                mlp_conv_base,
                mlp_conv_kproj,
                qkv_w,
                o_w,
                gate_w,
                up_w,
                down_w,
                k_ring,
                v_ring,
            });
        }

        let d_meta_pos = ctx.alloc_zeroed::<i32>(64)?;
        let d_meta_tap_pos = ctx.alloc_zeroed::<i32>(1)?;
        let d_ms_slots = ctx.alloc_zeroed::<DFlash2MsSlotDesc>(64)?;
        let d_block_tokens = ctx.alloc_zeroed::<u32>(512)?;
        let d_h = ctx.alloc_zeroed::<u16>(512 * h)?;
        let d_h_norm = ctx.alloc_zeroed::<u16>(512 * h)?;
        let d_h_conv = ctx.alloc_zeroed::<u16>(512 * h)?;
        let d_dyn_delta = ctx.alloc_zeroed::<u16>(512 * 576)?;
        let d_qkv = ctx.alloc_zeroed::<u16>(512 * 6144)?;
        let d_q = ctx.alloc_zeroed::<u16>(512 * 4096)?;
        let d_k_draft = ctx.alloc_zeroed::<u16>(512 * 1024)?;
        let d_v_draft = ctx.alloc_zeroed::<u16>(512 * 1024)?;
        let d_attn_out = ctx.alloc_zeroed::<u16>(512 * 4096)?;
        let d_attn_pm = ctx.alloc_zeroed::<f32>(32 * 32 * 16)?;
        let d_attn_pl = ctx.alloc_zeroed::<f32>(32 * 32 * 16)?;
        let d_attn_po = ctx.alloc_zeroed::<f32>(32 * 32 * 16 * 128)?;
        let d_o_out = ctx.alloc_zeroed::<u16>(512 * h)?;
        let d_mlp_mid = ctx.alloc_zeroed::<u16>(512 * inter)?;
        let d_h_final_h16 = ctx.alloc_zeroed::<u16>(512 * h)?;
        let d_h_proj = ctx.alloc_zeroed::<f32>(512 * 256)?;
        let d_raw_logits = ctx.alloc_zeroed::<f32>((64 * unpadded_vocab).max(64 * 114_688))?;
        let d_topk_part_v = ctx.alloc_zeroed::<f32>(64 * 32 * 16)?;
        let d_topk_part_i = ctx.alloc_zeroed::<u32>(64 * 32 * 16)?;
        let d_topk_v = ctx.alloc_zeroed::<f32>(512 * 16)?;
        let d_topk_i = ctx.alloc_zeroed::<u32>(512 * 16)?;
        let d_sel_logits = ctx.alloc_zeroed::<f32>(512 * 16)?;
        let d_draft_out = ctx.alloc_zeroed::<u32>(512)?;
        let d_ctx_fc = ctx.alloc_zeroed::<u16>(512 * h)?;
        let d_ctx_norm = ctx.alloc_zeroed::<u16>(512 * h)?;
        let d_ctx_kv = ctx.alloc_zeroed::<u16>(512 * 2048)?;
        let d_ms_tap_pack = ctx.alloc_zeroed::<u16>(512 * 4 * h)?;
        let d_ms_tap_descs = ctx.alloc_zeroed::<DFlash2MsTapWriteDesc>(512)?;

        alloc_bytes += d_block_tokens.byte_len()
            + d_h.byte_len()
            + d_h_norm.byte_len()
            + d_h_conv.byte_len()
            + d_dyn_delta.byte_len()
            + d_qkv.byte_len()
            + d_q.byte_len()
            + d_k_draft.byte_len()
            + d_v_draft.byte_len()
            + d_attn_out.byte_len()
            + d_attn_pm.byte_len()
            + d_attn_pl.byte_len()
            + d_attn_po.byte_len()
            + d_o_out.byte_len()
            + d_mlp_mid.byte_len()
            + d_h_final_h16.byte_len()
            + d_h_proj.byte_len()
            + d_raw_logits.byte_len()
            + d_topk_part_v.byte_len()
            + d_topk_part_i.byte_len()
            + d_topk_v.byte_len()
            + d_topk_i.byte_len()
            + d_sel_logits.byte_len()
            + d_draft_out.byte_len()
            + d_ctx_fc.byte_len()
            + d_ctx_norm.byte_len()
            + d_ctx_kv.byte_len()
            + d_ms_tap_pack.byte_len()
            + d_ms_tap_descs.byte_len();

        tracing::info!(
            elapsed_s = format_args!("{:.2}", t0.elapsed().as_secs_f64()),
            weights = if use_nvfp4_weights { "NVFP4-4bit" } else { "RowFP8" },
            ring_cap,
            slot_kv_window,
            vram_mib = format_args!("{:.1}", alloc_bytes as f64 / (1024.0 * 1024.0)),
            "DFlash2Drafter loaded"
        );

        let valid_kv_window = cfg.sliding_window.min(ring_cap);
        Ok(Self {
            cfg,
            opts: DFlash2Options::default(),
            model_dir: dir.to_path_buf(),
            k,
            ring_cap,
            slot_kv_window,
            valid_kv_window,
            ctx_len: 0,
            alloc_bytes,
            use_nvfp4_weights,
            allow_shortlist: true,
            fc_w,
            fc_w_bank1: None,
            nvfp4_lm_head: None,
            hidden_norm,
            final_norm,
            sel_hidden_proj,
            sel_pred_cb,
            sel_succ_cb,
            pred_cb_host,
            succ_cb_host,
            layers,
            d_meta_pos,
            d_meta_tap_pos,
            d_ms_slots,
            d_block_tokens,
            d_h,
            d_h_norm,
            d_h_conv,
            d_dyn_delta,
            d_qkv,
            d_q,
            d_k_draft,
            d_v_draft,
            d_attn_out,
            d_attn_pm,
            d_attn_pl,
            d_attn_po,
            d_o_out,
            d_mlp_mid,
            d_h_final_h16,
            d_h_proj,
            d_raw_logits,
            d_topk_part_v,
            d_topk_part_i,
            d_topk_v,
            d_topk_i,
            d_sel_logits,
            d_draft_out,
            d_ctx_fc,
            d_ctx_norm,
            d_ctx_kv,
            d_ms_tap_pack,
            d_ms_tap_descs,
            draft_graphs: HashMap::new(),
            draft_ms_graphs: HashMap::new(),
            draft_fork_graphs: HashMap::new(),
            tap_graphs: HashMap::new(),
            h_block_tokens: ctx.alloc_pinned_host_zeroed::<u32>(512)?,
            h_meta_pos: ctx.alloc_pinned_host_zeroed::<i32>(64)?,
            h_ms_slots: ctx.alloc_pinned_host_zeroed::<DFlash2MsSlotDesc>(64)?,
            h_draft_out: ctx.alloc_pinned_host_zeroed::<u32>(512)?,
            h_topk_i: ctx.alloc_pinned_host_zeroed::<u32>(512 * 16)?,
            h_topk_v: ctx.alloc_pinned_host_zeroed::<f32>(512 * 16)?,
            h_sel_logits: ctx.alloc_pinned_host_zeroed::<f32>(512 * 16)?,
            h_h_proj: ctx.alloc_pinned_host_zeroed::<f32>(512 * 256)?,
        })
    }

    /// Quantize the target `unembed` BF16 matrix (`[unpadded_vocab, H]`) into a drafter-only
    /// 4-bit offset-scale NVFP4 LM head (~234 MiB VRAM, cuts drafter LM head by ~2x while
    /// keeping the target verifier 100% RowFP8 bit-exact!). When `shortlist` is supplied, rows
    /// are ordered `[shortlist_n | tail]` so ASCII/code/JSON/math prompts read only ~103K rows
    /// (-48% traffic, zero extra VRAM!) while multilingual prompts read all `unpadded_vocab` rows!
    pub fn attach_nvfp4_lm_head(
        &mut self,
        ctx: &CudaContext,
        unembed_bf16: &[u16],
        unpadded_vocab: usize,
        h: usize,
        shortlist: Option<&VocabShortlist>,
    ) -> Result<usize> {
        let t0 = Instant::now();
        let (q, vocab_remap, shortlist_n, is_shortlist) = if let Some(sl) = shortlist.filter(|s| {
            s.perm.len() == unpadded_vocab && s.shortlist_n > 0 && s.shortlist_n <= unpadded_vocab
        }) {
            let mut reordered = vec![0u16; unpadded_vocab * h];
            for (dst_r, &src_id) in sl.perm.iter().enumerate() {
                let s = (src_id as usize) * h;
                let d = dst_r * h;
                reordered[d..d + h].copy_from_slice(&unembed_bf16[s..s + h]);
            }
            let q = quantize_bf16_matrix_to_nvfp4_4bit(&reordered, unpadded_vocab, h);
            let remap_dev = ctx.alloc_from_slice(&sl.perm)?;
            (q, Some(remap_dev), sl.shortlist_n, sl.is_shortlist.clone())
        } else {
            let q = quantize_bf16_matrix_to_nvfp4_4bit(unembed_bf16, unpadded_vocab, h);
            (q, None, 0, Vec::new())
        };
        let packed_q = ctx.alloc_from_slice(&q.packed_q)?;
        let bases = ctx.alloc_from_slice(&q.bases)?;
        let offsets_u32 = ctx.alloc_from_slice(&q.offsets_u32)?;
        let remap_bytes = vocab_remap.as_ref().map(|b| b.byte_len()).unwrap_or(0);
        let bytes = packed_q.byte_len() + bases.byte_len() + offsets_u32.byte_len() + remap_bytes;
        self.nvfp4_lm_head = Some(Nvfp4DrafterLmHead {
            packed_q,
            bases,
            offsets_u32,
            global_scale: q.global_scale,
            vocab_remap,
            shortlist_n,
            is_shortlist,
        });
        self.alloc_bytes += bytes;
        self.draft_graphs.clear();
        self.draft_ms_graphs.clear();
        self.draft_fork_graphs.clear();
        tracing::info!(
            elapsed_s = format_args!("{:.2}", t0.elapsed().as_secs_f64()),
            vram_mib = format_args!("{:.1}", bytes as f64 / (1024.0 * 1024.0)),
            gs = format_args!("{:.6}", q.global_scale),
            shortlist_n,
            unpadded_vocab,
            "DFlash2 NVFP4 drafter LM head attached"
        );
        Ok(bytes)
    }

    #[inline]
    pub fn tokens_in_shortlist(&self, tokens: &[u32]) -> bool {
        let Some(ref nv) = self.nvfp4_lm_head else {
            return false;
        };
        if nv.shortlist_n == 0 || nv.is_shortlist.is_empty() {
            return false;
        }
        tokens
            .iter()
            .all(|&id| (id as usize) < nv.is_shortlist.len() && nv.is_shortlist[id as usize])
    }

    #[inline]
    pub fn set_allow_shortlist(&mut self, allow: bool) {
        self.allow_shortlist = allow;
    }

    #[inline]
    fn active_nvfp4_shortlist(&self) -> bool {
        self.opts.use_nvfp4_lm_head
            && self.opts.use_shortlist
            && self.allow_shortlist
            && self.nvfp4_lm_head.as_ref().is_some_and(|nv| nv.shortlist_n > 0)
    }

    /// Read original BF16 `fc.weight` (`[2304, 9216]`) from the drafter checkpoint on disk (for 3F-4 Ridge alignment).
    pub fn read_base_fc_bf16(&self) -> Result<Vec<u16>> {
        let store = SafetensorsStore::open_from_dir(&self.model_dir)?;
        read_bf16(&store, "fc.weight")
    }

    pub fn has_nvfp4_lm_head(&self) -> bool {
        self.nvfp4_lm_head.is_some()
    }

    /// Attach a Bank-1-specific `fc.weight` (`[2304, 9216]`) while keeping Bank 0 untouched.
    pub fn set_fc_w_bank1(&mut self, ctx: &CudaContext, w_bf16: &[u16]) -> Result<usize> {
        let h = self.cfg.hidden_size;
        let (mat, bytes) = DFlashMat::from_bf16(ctx, w_bf16, h, 4 * h, self.use_nvfp4_weights)?;
        if self.fc_w_bank1.is_none() {
            self.alloc_bytes += bytes;
        }
        self.fc_w_bank1 = Some(mat);
        self.tap_graphs.clear();
        Ok(bytes)
    }

    pub fn clear_fc_w_bank1(&mut self) {
        self.fc_w_bank1 = None;
        self.tap_graphs.clear();
    }

    pub fn kernels(&self) -> &DFlash2Kernels {
        &self.k
    }

    pub fn clear_graphs(&mut self) {
        self.draft_graphs.clear();
        self.draft_ms_graphs.clear();
        self.draft_fork_graphs.clear();
        self.tap_graphs.clear();
    }

    pub fn vram_bytes(&self) -> usize {
        self.alloc_bytes
    }

    pub fn ctx_len(&self) -> usize {
        self.ctx_len
    }

    pub fn reset_state(&mut self) {
        self.ctx_len = 0;
        self.valid_kv_window = self.cfg.sliding_window.min(self.ring_cap);
    }

    pub fn set_ctx_len(&mut self, len: usize) {
        self.ctx_len = len;
    }

    #[inline]
    fn eff_kv_window(&self) -> usize {
        self.cfg.sliding_window.min(self.valid_kv_window).max(1)
    }

    /// Capture DFlash 2's live 5-layer BF16 KV window (`[max(0, seq_len-2048)..seq_len)`) into Host DDR5!
    pub fn capture_kv_frontier(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        seq_len: usize,
    ) -> Result<DFlash2KvFrontier> {
        let win = self.cfg.sliding_window.min(self.ring_cap);
        let num_tokens = seq_len.min(win);
        let start_pos = seq_len.saturating_sub(num_tokens);
        let tok_bytes = 8 * 128 * 2; // 2048 bytes per token per layer
        let mut k_layers = Vec::with_capacity(self.layers.len());
        let mut v_layers = Vec::with_capacity(self.layers.len());
        if num_tokens == 0 {
            return Ok(DFlash2KvFrontier {
                ctx_len: seq_len,
                start_pos,
                num_tokens: 0,
                k_layers,
                v_layers,
            });
        }
        let r0 = start_pos % self.ring_cap;
        let n1 = num_tokens.min(self.ring_cap - r0);
        let n2 = num_tokens - n1;
        let b1 = n1 * tok_bytes;
        let b2 = n2 * tok_bytes;
        for layer in &self.layers {
            let mut kb = vec![0u8; num_tokens * tok_bytes];
            let mut vb = vec![0u8; num_tokens * tok_bytes];
            unsafe {
                ctx.memcpy_dtoh_async(stream, kb.as_mut_ptr(), layer.k_ring.device_ptr() + (r0 * tok_bytes) as u64, b1)?;
                ctx.memcpy_dtoh_async(stream, vb.as_mut_ptr(), layer.v_ring.device_ptr() + (r0 * tok_bytes) as u64, b1)?;
                if b2 > 0 {
                    ctx.memcpy_dtoh_async(stream, kb.as_mut_ptr().add(b1), layer.k_ring.device_ptr(), b2)?;
                    ctx.memcpy_dtoh_async(stream, vb.as_mut_ptr().add(b1), layer.v_ring.device_ptr(), b2)?;
                }
            }
            k_layers.push(kb);
            v_layers.push(vb);
        }
        stream.synchronize()?;
        Ok(DFlash2KvFrontier {
            ctx_len: seq_len,
            start_pos,
            num_tokens,
            k_layers,
            v_layers,
        })
    }

    /// Restore DFlash 2's 5-layer BF16 KV window from a Host DDR5 Frontier Checkpoint!
    pub fn restore_kv_frontier(
        &mut self,
        ctx: &CudaContext,
        stream: &CudaStream,
        f: &DFlash2KvFrontier,
    ) -> Result<()> {
        if f.num_tokens == 0 {
            self.ctx_len = f.ctx_len;
            self.valid_kv_window = self.cfg.sliding_window.min(self.ring_cap);
            return Ok(());
        }
        if f.num_tokens > self.ring_cap {
            bail!(
                "restore_kv_frontier: num_tokens {} exceeds ring_cap {}",
                f.num_tokens,
                self.ring_cap
            );
        }
        let end_pos = f
            .start_pos
            .checked_add(f.num_tokens)
            .ok_or_else(|| anyhow::anyhow!("restore_kv_frontier: start_pos + num_tokens overflow"))?;
        if end_pos > f.ctx_len {
            bail!(
                "restore_kv_frontier: start_pos ({}) + num_tokens ({}) > ctx_len ({})",
                f.start_pos,
                f.num_tokens,
                f.ctx_len
            );
        }
        if f.k_layers.len() != self.layers.len() || f.v_layers.len() != self.layers.len() {
            bail!(
                "restore_kv_frontier: layer count mismatch (k={}, v={}, expected={})",
                f.k_layers.len(),
                f.v_layers.len(),
                self.layers.len()
            );
        }
        let tok_bytes = 8 * 128 * 2;
        let req_bytes = f
            .num_tokens
            .checked_mul(tok_bytes)
            .ok_or_else(|| anyhow::anyhow!("restore_kv_frontier: byte length overflow"))?;
        for l in 0..self.layers.len() {
            if f.k_layers[l].len() < req_bytes || f.v_layers[l].len() < req_bytes {
                bail!(
                    "restore_kv_frontier: layer {l} buffer too short (k={}, v={}, required={req_bytes})",
                    f.k_layers[l].len(),
                    f.v_layers[l].len()
                );
            }
        }
        let r0 = f.start_pos % self.ring_cap;
        let n1 = f.num_tokens.min(self.ring_cap - r0);
        let n2 = f.num_tokens - n1;
        let b1 = n1 * tok_bytes;
        let b2 = n2 * tok_bytes;
        let res: Result<()> = (|| {
            for (l, layer) in self.layers.iter().enumerate() {
                let kb = &f.k_layers[l];
                let vb = &f.v_layers[l];
                unsafe {
                    ctx.memcpy_htod_async(stream, layer.k_ring.device_ptr() + (r0 * tok_bytes) as u64, kb.as_ptr(), b1)?;
                    ctx.memcpy_htod_async(stream, layer.v_ring.device_ptr() + (r0 * tok_bytes) as u64, vb.as_ptr(), b1)?;
                    if b2 > 0 {
                        ctx.memcpy_htod_async(stream, layer.k_ring.device_ptr(), kb.as_ptr().add(b1), b2)?;
                        ctx.memcpy_htod_async(stream, layer.v_ring.device_ptr(), vb.as_ptr().add(b1), b2)?;
                    }
                }
            }
            Ok(())
        })();
        let sync_res = stream.synchronize();
        res?;
        sync_res?;
        self.ctx_len = f.ctx_len;
        self.valid_kv_window = if f.ctx_len > f.num_tokens {
            f.num_tokens.min(self.cfg.sliding_window)
        } else {
            self.cfg.sliding_window.min(self.ring_cap)
        };
        Ok(())
    }

    pub fn alloc_kv_slot_gpu(&self, ctx: &CudaContext) -> Result<DFlash2KvSlotGpu> {
        let win = self.slot_kv_window;
        let elems = self.layers.len() * win * 8 * 128;
        Ok(DFlash2KvSlotGpu {
            ctx_len: 0,
            start_pos: 0,
            num_tokens: 0,
            k_buf: ctx.alloc::<u16>(elems)?,
            v_buf: ctx.alloc::<u16>(elems)?,
        })
    }

    /// Save live DFlash 2 KV window to a GPU slot ring buffer (indexed by `pos & (win - 1)`!).
    pub fn save_kv_to_gpu_slot(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        seq_len: usize,
        slot: &mut DFlash2KvSlotGpu,
    ) -> Result<()> {
        let win = self.slot_kv_window;
        let num_tokens = seq_len.min(win);
        let start_pos = seq_len.saturating_sub(num_tokens);
        slot.ctx_len = seq_len;
        slot.start_pos = start_pos;
        slot.num_tokens = num_tokens;
        if num_tokens == 0 {
            return Ok(());
        }
        let tok_bytes = 8 * 128 * 2;
        let layer_stride = win * tok_bytes;
        let mut pos = start_pos;
        let mut rem = num_tokens;
        while rem > 0 {
            let r_src = pos % self.ring_cap;
            let r_dst = pos % win;
            let step = rem.min(self.ring_cap - r_src).min(win - r_dst);
            let bytes = step * tok_bytes;
            for (l, layer) in self.layers.iter().enumerate() {
                let dst_k = slot.k_buf.device_ptr() + (l * layer_stride + r_dst * tok_bytes) as u64;
                let dst_v = slot.v_buf.device_ptr() + (l * layer_stride + r_dst * tok_bytes) as u64;
                ctx.memcpy_dtod_async(
                    stream,
                    dst_k,
                    layer.k_ring.device_ptr() + (r_src * tok_bytes) as u64,
                    bytes,
                )?;
                ctx.memcpy_dtod_async(
                    stream,
                    dst_v,
                    layer.v_ring.device_ptr() + (r_src * tok_bytes) as u64,
                    bytes,
                )?;
            }
            pos += step;
            rem -= step;
        }
        Ok(())
    }

    /// Restore live DFlash 2 KV window from a GPU slot ring buffer (`pos & (win - 1)`).
    pub fn load_kv_from_gpu_slot(
        &mut self,
        ctx: &CudaContext,
        stream: &CudaStream,
        slot: &DFlash2KvSlotGpu,
    ) -> Result<()> {
        self.ctx_len = slot.ctx_len;
        self.valid_kv_window = if slot.ctx_len > slot.num_tokens {
            slot.num_tokens.min(self.slot_kv_window)
        } else {
            self.cfg.sliding_window.min(self.ring_cap)
        };
        if slot.num_tokens == 0 {
            return Ok(());
        }
        let win = self.slot_kv_window;
        let tok_bytes = 8 * 128 * 2;
        let layer_stride = win * tok_bytes;
        let mut pos = slot.start_pos;
        let mut rem = slot.num_tokens;
        while rem > 0 {
            let r_src = pos % win;
            let r_dst = pos % self.ring_cap;
            let step = rem.min(win - r_src).min(self.ring_cap - r_dst);
            let bytes = step * tok_bytes;
            for (l, layer) in self.layers.iter().enumerate() {
                let src_k = slot.k_buf.device_ptr() + (l * layer_stride + r_src * tok_bytes) as u64;
                let src_v = slot.v_buf.device_ptr() + (l * layer_stride + r_src * tok_bytes) as u64;
                ctx.memcpy_dtod_async(
                    stream,
                    layer.k_ring.device_ptr() + (r_dst * tok_bytes) as u64,
                    src_k,
                    bytes,
                )?;
                ctx.memcpy_dtod_async(
                    stream,
                    layer.v_ring.device_ptr() + (r_dst * tok_bytes) as u64,
                    src_v,
                    bytes,
                )?;
            }
            pos += step;
            rem -= step;
        }
        Ok(())
    }

    pub fn kv_window(&self) -> usize {
        self.slot_kv_window
    }

    /// Zero-copy batched `C=2..64` target hidden tap append directly into each stream's
    /// GPU KV slot ring buffer (`slot.k_buf` / `slot.v_buf`).
    /// Eliminates 320 MiB/step of load/save D2D copies AND reads DFlash 2 weights ONCE for all C streams!
    pub fn append_target_taps_multi_slot(
        &mut self,
        ctx: &CudaContext,
        stream: &CudaStream,
        items: &[(u64, usize, usize, u64, u64)], // (tap_src_ptr, prev_seq, k, k_buf_ptr, v_buf_ptr)
        bank_id: usize,
    ) -> Result<()> {
        let total_k: usize = items.iter().map(|x| x.2).sum();
        if total_k == 0 {
            return Ok(());
        }
        if total_k > 512 {
            bail!("append_target_taps_multi_slot supports total_k <= 512, got {total_k}");
        }
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps as f32;
        let theta = self.cfg.rope_parameters.rope_theta as f32;
        let win = self.slot_kv_window;
        let row_bytes = 4 * h * 2;

        let mut descs = Vec::with_capacity(total_k);
        let mut cur = 0usize;
        for &(tap_src, prev_seq, k, k_buf, v_buf) in items {
            if k == 0 {
                continue;
            }
            ctx.memcpy_dtod_async(
                stream,
                self.d_ms_tap_pack.device_ptr() + (cur * row_bytes) as u64,
                tap_src,
                k * row_bytes,
            )?;
            for j in 0..k {
                descs.push(DFlash2MsTapWriteDesc {
                    k_buf,
                    v_buf,
                    pos: (prev_seq + j) as i32,
                    _pad: 0,
                });
            }
            cur += k;
        }
        // SAFETY: `descs` is <= 6 KiB pageable (synchronously staged by CUDA driver) and stream is synced before reuse.
        unsafe { self.d_ms_tap_descs.copy_from_host_prefix_async(stream, &descs)?; }

        let eff_bank = if bank_id > 0 && self.fc_w_bank1.is_some() { 1 } else { 0 };
        let fc = if eff_bank > 0 {
            self.fc_w_bank1.as_ref().unwrap_or(&self.fc_w)
        } else {
            &self.fc_w
        };

        fc.gemm(&self.k, stream, self.d_ms_tap_pack.device_ptr(), self.d_ctx_fc.device_ptr(), total_k, h)?;
        self.k.rmsnorm_bf16(
            stream,
            self.d_ctx_fc.device_ptr(),
            self.hidden_norm.device_ptr(),
            self.d_ctx_norm.device_ptr(),
            0,
            total_k,
            h,
            eps,
        )?;

        for (l_idx, layer) in self.layers.iter().enumerate() {
            layer.qkv_w.gemm_row_slice(4096, 2048, &self.k, stream, self.d_ctx_norm.device_ptr(), self.d_ctx_kv.device_ptr(), total_k)?;
            self.k.ctx_kv_write_ms(
                stream,
                self.d_ctx_kv.device_ptr(),
                layer.k_norm.device_ptr(),
                self.d_ms_tap_descs.device_ptr(),
                total_k,
                l_idx,
                win,
                theta,
                eps,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_append_taps_chunk(
        &self,
        stream: &CudaStream,
        src_ptr: u64,
        meta_pos_ptr: u64,
        pos0: usize,
        chunk: usize,
        eff_bank: usize,
    ) -> Result<()> {
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps as f32;
        let theta = self.cfg.rope_parameters.rope_theta as f32;
        let fc = if eff_bank > 0 {
            self.fc_w_bank1.as_ref().unwrap_or(&self.fc_w)
        } else {
            &self.fc_w
        };

        // 1. fc [2304, 9216] -> hidden_norm [2304]
        fc.gemm(&self.k, stream, src_ptr, self.d_ctx_fc.device_ptr(), chunk, h)?;
        self.k.rmsnorm_bf16(
            stream,
            self.d_ctx_fc.device_ptr(),
            self.hidden_norm.device_ptr(),
            self.d_ctx_norm.device_ptr(),
            0,
            chunk,
            h,
            eps,
        )?;

        // 2. For each of 5 draft layers: stacked KV projection (rows 4096..6144 of qkv_w!) + k_norm + RoPE -> ring
        for layer in &self.layers {
            layer.qkv_w.gemm_row_slice(4096, 2048, &self.k, stream, self.d_ctx_norm.device_ptr(), self.d_ctx_kv.device_ptr(), chunk)?;
            self.k.ctx_kv_write(
                stream,
                self.d_ctx_kv.device_ptr(),
                layer.k_norm.device_ptr(),
                layer.k_ring.device_ptr(),
                layer.v_ring.device_ptr(),
                meta_pos_ptr,
                pos0,
                chunk,
                self.ring_cap,
                theta,
                eps,
            )?;
        }
        Ok(())
    }

    /// Project newly accepted target hidden taps `tap_bf16 [num_tokens, 9216]` at `[start_pos, start_pos + num_tokens)`
    /// through `fc -> hidden_norm -> 5x (k_proj/v_proj + k_norm + RoPE)` into DFlash 2's 5-layer KV ring!
    /// Uses cached static CUDA Graphs for `num_tokens <= 16` (~0.04 ms!).
    pub fn append_target_taps(
        &mut self,
        ctx: &CudaContext,
        stream: &CudaStream,
        tap_bf16_ptr: u64,
        start_pos: usize,
        num_tokens: usize,
        bank_id: usize,
    ) -> Result<()> {
        if num_tokens == 0 {
            return Ok(());
        }
        let h = self.cfg.hidden_size;
        let eff_bank = if bank_id > 0 && self.fc_w_bank1.is_some() { 1 } else { 0 };

        if num_tokens <= 16 {
            // SAFETY: 4-byte scalar staged synchronously by CUDA driver.
            unsafe {
                self.d_meta_tap_pos
                    .copy_from_host_async(stream, &[start_pos as i32])?;
            }
            let key = (num_tokens, tap_bf16_ptr, eff_bank);
            if !self.tap_graphs.contains_key(&key) {
                let cap_stream = ctx.create_stream()?;
                let meta_ptr = self.d_meta_tap_pos.device_ptr();
                let graph = GuardedStepGraph::capture_plain(ctx, &cap_stream, |s| {
                    self.emit_append_taps_chunk(s, tap_bf16_ptr, meta_ptr, 0, num_tokens, eff_bank)
                        .map_err(|e| crate::ffi::CudaError::InvalidArgument(e.to_string()))
                })?;
                self.tap_graphs.insert(key, graph);
            }
            self.tap_graphs.get(&key).unwrap().launch(stream)?;
            self.ctx_len = start_pos + num_tokens;
            return Ok(());
        }

        // Keep up to `sliding_window + 64` (2112 <= ring_cap 4096) so deferred Frontier checkpoints
        // up to 63 tokens behind `total` still capture a 100% bit-exact 2048-token DFlash 2 KV window!
        let win = (self.cfg.sliding_window + 64).min(self.ring_cap);
        let skip = num_tokens.saturating_sub(win);
        let mut off = skip;
        while off < num_tokens {
            let chunk = (num_tokens - off).min(256);
            let src_ptr = tap_bf16_ptr + (off * 4 * h * 2) as u64;
            let pos0 = start_pos + off;
            self.emit_append_taps_chunk(stream, src_ptr, 0, pos0, chunk, eff_bank)?;
            off += chunk;
        }
        self.ctx_len = start_pos + num_tokens;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_draft_block(
        &self,
        stream: &CudaStream,
        fast_k: &DecodeFastKernels,
        target_embed_ptr: u64,
        target_embed_norm_ptr: u64,
        target_lm_q_ptr: u64,
        target_lm_s_ptr: u64,
        unpadded_vocab: usize,
        b: usize,
    ) -> Result<()> {
        let h = self.cfg.hidden_size; // 2304
        let inter = self.cfg.intermediate_size; // 6912
        let eps = self.cfg.rms_norm_eps as f32;
        let theta = self.cfg.rope_parameters.rope_theta as f32;
        let grp = self.cfg.dflash_config.conv_group_size;
        let softcap = self.cfg.dflash_config.final_logit_softcapping_f32();

        // 1. Embed block using shared target embed_tokens (with embed_norm!)
        let en_ptr = if self.opts.use_embed_norm { target_embed_norm_ptr } else { 0 };
        self.k.embed_block(
            stream,
            target_embed_ptr,
            en_ptr,
            self.d_block_tokens.device_ptr(),
            self.d_h.device_ptr(),
            b,
            h,
            eps,
        )?;

        // 2. Run 5 DFlash 2 layers (direct FP16 activation pipeline for BOTH RowFP8 and NVFP4 -> 0 BF16->FP16 converts!)
        let use_h16 = true;
        let conv_pre = ((self.opts.conv_mode << 1) | 0) | if use_h16 { 0x1000 } else { 0 };
        let conv_post = (self.opts.conv_mode << 1) | 1;
        for layer in &self.layers {
            self.k.rmsnorm_bf16(
                stream,
                self.d_h.device_ptr(),
                layer.input_ln.device_ptr(),
                self.d_h_norm.device_ptr(),
                if use_h16 && self.opts.kproj_on_norm { self.d_h_final_h16.device_ptr() } else { 0 },
                b,
                h,
                eps,
            )?;
            let (kp_in, kp_h16) = if self.opts.kproj_on_norm {
                if use_h16 { (self.d_h_final_h16.device_ptr(), true) } else { (self.d_h_norm.device_ptr(), false) }
            } else {
                (self.d_h.device_ptr(), false)
            };
            layer.attn_conv_kproj.gemm_typed(&self.k, stream, kp_in, self.d_dyn_delta.device_ptr(), b, 576, kp_h16)?;
            self.k.grouped_dyn_conv(
                stream,
                self.d_h_norm.device_ptr(),
                self.d_dyn_delta.device_ptr(),
                layer.attn_conv_base.device_ptr(),
                0,
                self.d_h_conv.device_ptr(),
                b,
                h,
                grp,
                conv_pre,
            )?;
            layer.qkv_w.gemm_typed(&self.k, stream, self.d_h_conv.device_ptr(), self.d_qkv.device_ptr(), b, 6144, use_h16)?;
            self.k.draft_qkv_rope(
                stream,
                self.d_qkv.device_ptr(),
                layer.q_norm.device_ptr(),
                layer.k_norm.device_ptr(),
                self.d_q.device_ptr(),
                self.d_k_draft.device_ptr(),
                self.d_v_draft.device_ptr(),
                self.d_meta_pos.device_ptr(),
                b,
                theta,
                eps,
            )?;
            static DF_QPACK_ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let use_df_qpack = *DF_QPACK_ENABLED
                .get_or_init(|| std::env::var("GENESIS_DISABLE_DF_QPACK").as_deref() != Ok("1"));
            let eff_win = self.eff_kv_window();
            if use_df_qpack {
                self.k.attn_noncausal_qpack(
                    stream,
                    self.d_q.device_ptr(),
                    layer.k_ring.device_ptr(),
                    layer.v_ring.device_ptr(),
                    self.d_k_draft.device_ptr(),
                    self.d_v_draft.device_ptr(),
                    self.d_meta_pos.device_ptr(),
                    self.d_attn_pm.device_ptr(),
                    self.d_attn_pl.device_ptr(),
                    self.d_attn_po.device_ptr(),
                    self.d_attn_out.device_ptr(),
                    b,
                    eff_win,
                    self.ring_cap,
                    16,
                    use_h16,
                )?;
            } else if use_h16 {
                self.k.attn_noncausal_h16(
                    stream,
                    self.d_q.device_ptr(),
                    layer.k_ring.device_ptr(),
                    layer.v_ring.device_ptr(),
                    self.d_k_draft.device_ptr(),
                    self.d_v_draft.device_ptr(),
                    self.d_attn_out.device_ptr(),
                    self.d_meta_pos.device_ptr(),
                    b,
                    eff_win,
                    self.ring_cap,
                )?;
            } else {
                self.k.attn_noncausal(
                    stream,
                    self.d_q.device_ptr(),
                    layer.k_ring.device_ptr(),
                    layer.v_ring.device_ptr(),
                    self.d_k_draft.device_ptr(),
                    self.d_v_draft.device_ptr(),
                    self.d_attn_out.device_ptr(),
                    self.d_meta_pos.device_ptr(),
                    b,
                    eff_win,
                    self.ring_cap,
                )?;
            }
            layer.o_w.gemm_conv1_resid(
                &self.k,
                stream,
                self.d_attn_out.device_ptr(),
                self.d_o_out.device_ptr(),
                self.d_dyn_delta.device_ptr(),
                layer.attn_conv_base.device_ptr(),
                self.d_h.device_ptr(),
                b,
                b,
                h,
                grp,
                conv_post,
                use_h16,
            )?;

            self.k.rmsnorm_bf16(
                stream,
                self.d_h.device_ptr(),
                layer.post_attn_ln.device_ptr(),
                self.d_h_norm.device_ptr(),
                if use_h16 && self.opts.kproj_on_norm { self.d_h_final_h16.device_ptr() } else { 0 },
                b,
                h,
                eps,
            )?;
            let (mkp_in, mkp_h16) = if self.opts.kproj_on_norm {
                if use_h16 { (self.d_h_final_h16.device_ptr(), true) } else { (self.d_h_norm.device_ptr(), false) }
            } else {
                (self.d_h.device_ptr(), false)
            };
            layer.mlp_conv_kproj.gemm_typed(&self.k, stream, mkp_in, self.d_dyn_delta.device_ptr(), b, 576, mkp_h16)?;
            self.k.grouped_dyn_conv(
                stream,
                self.d_h_norm.device_ptr(),
                self.d_dyn_delta.device_ptr(),
                layer.mlp_conv_base.device_ptr(),
                0,
                self.d_h_conv.device_ptr(),
                b,
                h,
                grp,
                conv_pre,
            )?;
            DFlashMat::swiglu(&layer.gate_w, &layer.up_w, &self.k, stream, self.d_h_conv.device_ptr(), self.d_mlp_mid.device_ptr(), b, inter, use_h16)?;
            layer.down_w.gemm_conv1_resid(
                &self.k,
                stream,
                self.d_mlp_mid.device_ptr(),
                self.d_o_out.device_ptr(),
                self.d_dyn_delta.device_ptr(),
                layer.mlp_conv_base.device_ptr(),
                self.d_h.device_ptr(),
                b,
                b,
                h,
                grp,
                conv_post,
                use_h16,
            )?;
        }

        // 3. Final norm on draft positions 1..B -> BF16 + FP16 directly!
        //    NVFP4 LM head expects x_h16 pre-scaled by 1/64 (matching BATCH_MOE_SX_SCALE = 64.0).
        let use_nvfp4 = self.opts.use_nvfp4_lm_head && self.nvfp4_lm_head.is_some();
        let h16_scale = if use_nvfp4 { 1.0f32 / 64.0f32 } else { 1.0f32 };
        let n_draft = b - 1;
        let h_draft_ptr = self.d_h.device_ptr() + (h * 2) as u64;
        self.k.rmsnorm_bf16_scaled(
            stream,
            h_draft_ptr,
            self.final_norm.device_ptr(),
            self.d_h_norm.device_ptr(),
            self.d_h_final_h16.device_ptr(),
            n_draft,
            h,
            eps,
            h16_scale,
        )?;

        // 4. Drafter LM Head with softcap = 0.0 (RAW unigram logits U_t!):
        //    Uses drafter-only 4-bit NVFP4 (~0.17 ms full / ~0.09 ms 103K shortlist!) when attached!
        let (eff_vocab, remap_ptr) = if use_nvfp4 {
            let nv = self.nvfp4_lm_head.as_ref().unwrap();
            let ev = if self.active_nvfp4_shortlist() {
                nv.shortlist_n
            } else {
                unpadded_vocab
            };
            let rp = nv.vocab_remap.as_ref().map(|b| b.device_ptr()).unwrap_or(0);
            fast_k.lm_head_nvfp4_h2_batch(
                stream,
                self.d_h_final_h16.device_ptr(),
                nv.packed_q.device_ptr(),
                nv.bases.device_ptr(),
                nv.offsets_u32.device_ptr(),
                nv.global_scale,
                0.0,
                self.d_raw_logits.device_ptr(),
                n_draft,
                ev,
                h,
            )?;
            (ev, rp)
        } else {
            fast_k.lm_head_rowfp8_h2_batch(
                stream,
                self.d_h_final_h16.device_ptr(),
                target_lm_q_ptr,
                target_lm_s_ptr,
                0.0,
                self.d_raw_logits.device_ptr(),
                n_draft,
                unpadded_vocab,
                h,
            )?;
            (unpadded_vocab, 0u64)
        };

        // 5. 2-Stage Top-16 Extraction (< 8 us, remapping local shortlist row -> original vocab ID!)
        self.k.topk16_remap(
            stream,
            self.d_raw_logits.device_ptr(),
            self.d_topk_part_v.device_ptr(),
            self.d_topk_part_i.device_ptr(),
            self.d_topk_v.device_ptr(),
            self.d_topk_i.device_ptr(),
            remap_ptr,
            n_draft,
            eff_vocab,
        )?;

        // 6. CandidateSelector hidden_projection [256, 2304] + Pairwise Path Walk (< 5 us!)
        let hp_in = if self.opts.hproj_on_norm {
            self.d_h_norm.device_ptr()
        } else {
            h_draft_ptr
        };
        self.k.bf16_gemm(
            stream,
            hp_in,
            self.sel_hidden_proj.device_ptr(),
            self.d_h_proj.device_ptr(),
            0,
            n_draft,
            256,
            h,
        )?;
        self.k.candidate_selector(
            stream,
            self.d_block_tokens.device_ptr(),
            self.d_topk_v.device_ptr(),
            self.d_topk_i.device_ptr(),
            self.d_h_proj.device_ptr(),
            self.sel_pred_cb.device_ptr(),
            self.sel_succ_cb.device_ptr(),
            self.d_sel_logits.device_ptr(),
            self.d_draft_out.device_ptr(),
            b,
            softcap,
            self.opts.use_selector,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_draft_graph(
        &mut self,
        ctx: &CudaContext,
        stream: &CudaStream,
        fast_k: &DecodeFastKernels,
        target_embed_ptr: u64,
        target_embed_norm_ptr: u64,
        target_lm_q_ptr: u64,
        target_lm_s_ptr: u64,
        unpadded_vocab: usize,
        anchor_token: u32,
        base_pos: usize,
        b: usize,
    ) -> Result<()> {
        assert!((2..=16).contains(&b), "DFlash 2 draft block_size must be in 2..=16, got {b}");
        let mask_id = self.cfg.dflash_config.mask_token_id;
        {
            let toks = self.h_block_tokens.as_mut_slice();
            toks[0] = anchor_token;
            toks[1..b].fill(mask_id);
            self.h_meta_pos.as_mut_slice()[0] = base_pos as i32;
        }
        unsafe {
            ctx.memcpy_htod_async(
                stream,
                self.d_block_tokens.device_ptr(),
                self.h_block_tokens.as_ptr() as *const u8,
                b * 4,
            )?;
            ctx.memcpy_htod_async(
                stream,
                self.d_meta_pos.device_ptr(),
                self.h_meta_pos.as_ptr() as *const u8,
                4,
            )?;
        }

        let use_nvfp4 = self.opts.use_nvfp4_lm_head && self.nvfp4_lm_head.is_some();
        let use_short = self.active_nvfp4_shortlist();
        let opts_key = (self.opts.use_embed_norm as u8)
            | ((self.opts.use_selector as u8) << 1)
            | ((self.opts.kproj_on_norm as u8) << 2)
            | ((self.opts.hproj_on_norm as u8) << 3)
            | (((self.opts.conv_mode & 0x3) as u8) << 4)
            | ((use_nvfp4 as u8) << 6)
            | ((use_short as u8) << 7);
        let eff_win = self.eff_kv_window();
        let key = (b, eff_win, target_lm_q_ptr, opts_key);
        let launch_res: Result<()> = (|| {
            if !self.draft_graphs.contains_key(&key) {
                let cap_stream = ctx.create_stream()?;
                let graph = GuardedStepGraph::capture_plain(ctx, &cap_stream, |s| {
                    self.emit_draft_block(
                        s,
                        fast_k,
                        target_embed_ptr,
                        target_embed_norm_ptr,
                        target_lm_q_ptr,
                        target_lm_s_ptr,
                        unpadded_vocab,
                        b,
                    )
                    .map_err(|e| crate::ffi::CudaError::InvalidArgument(e.to_string()))
                })?;
                self.draft_graphs.insert(key, graph);
            }
            self.draft_graphs.get(&key).unwrap().launch(stream)?;
            Ok(())
        })();
        if launch_res.is_err() {
            let _ = stream.synchronize();
        }
        launch_res
    }

    /// Pre-capture canonical DFlash 2 single-stream draft CUDA Graphs at server startup
    /// (zero kernel execution, zero KV mutation!).
    #[allow(clippy::too_many_arguments)]
    pub fn prewarm_draft_graphs(
        &mut self,
        ctx: &CudaContext,
        fast_k: &DecodeFastKernels,
        target_embed_ptr: u64,
        target_embed_norm_ptr: u64,
        target_lm_q_ptr: u64,
        target_lm_s_ptr: u64,
        unpadded_vocab: usize,
        block_sizes: &[usize],
    ) -> Result<usize> {
        let cap_stream = ctx.create_stream()?;
        let orig_short = self.allow_shortlist;
        let use_nvfp4 = self.opts.use_nvfp4_lm_head && self.nvfp4_lm_head.is_some();
        let has_shortlist = use_nvfp4
            && self.nvfp4_lm_head.as_ref().is_some_and(|nv| nv.shortlist_n < unpadded_vocab);
        let short_modes: &[bool] = if has_shortlist { &[true, false] } else { &[false] };
        let eff_win = self.eff_kv_window();
        let mut captured = 0usize;
        for &short_on in short_modes {
            self.allow_shortlist = short_on;
            let use_short = self.active_nvfp4_shortlist();
            let opts_key = (self.opts.use_embed_norm as u8)
                | ((self.opts.use_selector as u8) << 1)
                | ((self.opts.kproj_on_norm as u8) << 2)
                | ((self.opts.hproj_on_norm as u8) << 3)
                | (((self.opts.conv_mode & 0x3) as u8) << 4)
                | ((use_nvfp4 as u8) << 6)
                | ((use_short as u8) << 7);
            for &b in block_sizes {
                if !(2..=16).contains(&b) {
                    continue;
                }
                let key = (b, eff_win, target_lm_q_ptr, opts_key);
                if self.draft_graphs.contains_key(&key) {
                    continue;
                }
                let graph = GuardedStepGraph::capture_plain(ctx, &cap_stream, |s| {
                    self.emit_draft_block(
                        s,
                        fast_k,
                        target_embed_ptr,
                        target_embed_norm_ptr,
                        target_lm_q_ptr,
                        target_lm_s_ptr,
                        unpadded_vocab,
                        b,
                    )
                    .map_err(|e| crate::ffi::CudaError::InvalidArgument(e.to_string()))
                })?;
                self.draft_graphs.insert(key, graph);
                captured += 1;
            }
        }
        self.allow_shortlist = orig_short;
        Ok(captured)
    }

    /// Pre-capture canonical DFlash 2 conditioned-fork CUDA Graphs `(c, b)` at server startup
    /// (zero kernel execution, zero KV mutation!).
    #[allow(clippy::too_many_arguments)]
    pub fn prewarm_draft_fork_graphs(
        &mut self,
        ctx: &CudaContext,
        fast_k: &DecodeFastKernels,
        target_embed_ptr: u64,
        target_embed_norm_ptr: u64,
        target_lm_q_ptr: u64,
        target_lm_s_ptr: u64,
        unpadded_vocab: usize,
        fork_shapes: &[(usize, usize)],
    ) -> Result<usize> {
        let cap_stream = ctx.create_stream()?;
        let orig_short = self.allow_shortlist;
        let use_nvfp4 = self.opts.use_nvfp4_lm_head && self.nvfp4_lm_head.is_some();
        let has_shortlist = use_nvfp4
            && self.nvfp4_lm_head.as_ref().is_some_and(|nv| nv.shortlist_n < unpadded_vocab);
        let short_modes: &[bool] = if has_shortlist { &[true, false] } else { &[false] };
        let eff_win = self.eff_kv_window();
        let mut captured = 0usize;
        for &short_on in short_modes {
            self.allow_shortlist = short_on;
            let use_short = self.active_nvfp4_shortlist();
            let opts_key = (self.opts.use_embed_norm as u8)
                | ((self.opts.use_selector as u8) << 1)
                | ((self.opts.kproj_on_norm as u8) << 2)
                | ((self.opts.hproj_on_norm as u8) << 3)
                | (((self.opts.conv_mode & 0x3) as u8) << 4)
                | ((use_nvfp4 as u8) << 6)
                | ((use_short as u8) << 7);
            for &(c, b) in fork_shapes {
                if !(2..=4).contains(&c) || !(3..=8).contains(&b) || c * b > 32 {
                    continue;
                }
                let key = (c, b, eff_win, target_lm_q_ptr, opts_key);
                if self.draft_fork_graphs.contains_key(&key) {
                    continue;
                }
                let graph = GuardedStepGraph::capture_plain(ctx, &cap_stream, |s| {
                    self.emit_draft_conditioned_fork(
                        s,
                        fast_k,
                        target_embed_ptr,
                        target_embed_norm_ptr,
                        target_lm_q_ptr,
                        target_lm_s_ptr,
                        unpadded_vocab,
                        c,
                        b,
                    )
                    .map_err(|e| crate::ffi::CudaError::InvalidArgument(e.to_string()))
                })?;
                self.draft_fork_graphs.insert(key, graph);
                captured += 1;
            }
        }
        self.allow_shortlist = orig_short;
        Ok(captured)
    }

    /// Ultra-fast CUDA-Graphed greedy draft block (`<= 0.45 ms`, copies back ONLY 32 bytes!).
    #[allow(clippy::too_many_arguments)]
    pub fn draft_block_greedy(
        &mut self,
        ctx: &CudaContext,
        stream: &CudaStream,
        fast_k: &DecodeFastKernels,
        target_embed_ptr: u64,
        target_embed_norm_ptr: u64,
        target_lm_q_ptr: u64,
        target_lm_s_ptr: u64,
        unpadded_vocab: usize,
        anchor_token: u32,
        base_pos: usize,
        block_size: usize,
    ) -> Result<Vec<u32>> {
        self.launch_draft_graph(
            ctx, stream, fast_k, target_embed_ptr, target_embed_norm_ptr,
            target_lm_q_ptr, target_lm_s_ptr, unpadded_vocab, anchor_token, base_pos, block_size,
        )?;
        unsafe {
            ctx.memcpy_dtoh_async(
                stream,
                self.h_draft_out.as_mut_ptr() as *mut u8,
                self.d_draft_out.device_ptr(),
                block_size * 4,
            )?;
        }
        stream.synchronize()?;
        Ok(self.h_draft_out.as_slice()[..block_size].to_vec())
    }

    /// Full CUDA-Graphed draft block returning candidate IDs, softcapped selector logits, raw logits, and h_proj
    /// (for sampled verification, 4-counter diagnostic, and zero-forward-pass 2-branch trees!).
    #[allow(clippy::too_many_arguments)]
    pub fn draft_block(
        &mut self,
        ctx: &CudaContext,
        stream: &CudaStream,
        fast_k: &DecodeFastKernels,
        target_embed_ptr: u64,
        target_embed_norm_ptr: u64,
        target_lm_q_ptr: u64,
        target_lm_s_ptr: u64,
        unpadded_vocab: usize,
        anchor_token: u32,
        base_pos: usize,
        block_size: usize,
    ) -> Result<DraftBlockOutput> {
        let b = block_size;
        let n_draft = b - 1;
        self.launch_draft_graph(
            ctx, stream, fast_k, target_embed_ptr, target_embed_norm_ptr,
            target_lm_q_ptr, target_lm_s_ptr, unpadded_vocab, anchor_token, base_pos, b,
        )?;
        unsafe {
            ctx.memcpy_dtoh_async(stream, self.h_draft_out.as_mut_ptr() as *mut u8, self.d_draft_out.device_ptr(), b * 4)?;
            ctx.memcpy_dtoh_async(stream, self.h_topk_i.as_mut_ptr() as *mut u8, self.d_topk_i.device_ptr(), n_draft * 16 * 4)?;
            ctx.memcpy_dtoh_async(stream, self.h_topk_v.as_mut_ptr() as *mut u8, self.d_topk_v.device_ptr(), n_draft * 16 * 4)?;
            ctx.memcpy_dtoh_async(stream, self.h_sel_logits.as_mut_ptr() as *mut u8, self.d_sel_logits.device_ptr(), n_draft * 16 * 4)?;
            ctx.memcpy_dtoh_async(stream, self.h_h_proj.as_mut_ptr() as *mut u8, self.d_h_proj.device_ptr(), n_draft * 256 * 4)?;
        }
        stream.synchronize()?;

        let tokens = self.h_draft_out.as_slice()[..b].to_vec();
        let topk_i_flat = &self.h_topk_i.as_slice()[..n_draft * 16];
        let raw_v_flat = &self.h_topk_v.as_slice()[..n_draft * 16];
        let sel_v_flat = &self.h_sel_logits.as_slice()[..n_draft * 16];
        let hproj_flat = &self.h_h_proj.as_slice()[..n_draft * 256];

        let mut cand_ids = Vec::with_capacity(n_draft);
        let mut raw_logits = Vec::with_capacity(n_draft);
        let mut sel_logits = Vec::with_capacity(n_draft);
        let mut h_proj = Vec::with_capacity(n_draft);
        for t in 0..n_draft {
            let mut ci = [0u32; 16];
            let mut rl = [0.0f32; 16];
            let mut sl = [0.0f32; 16];
            let mut hp = [0.0f32; 256];
            ci.copy_from_slice(&topk_i_flat[t * 16..(t + 1) * 16]);
            rl.copy_from_slice(&raw_v_flat[t * 16..(t + 1) * 16]);
            sl.copy_from_slice(&sel_v_flat[t * 16..(t + 1) * 16]);
            hp.copy_from_slice(&hproj_flat[t * 256..(t + 1) * 256]);
            cand_ids.push(ci);
            raw_logits.push(rl);
            sel_logits.push(sl);
            h_proj.push(hp);
        }

        Ok(DraftBlockOutput {
            tokens,
            cand_ids,
            sel_logits,
            raw_logits,
            h_proj,
        })
    }

    /// P10-1: Fast sampled draft readback — skips unused `h_draft_out` and `h_sel_logits` DtoH DMA
    /// and allocations (sampled planners use `cand_ids`, `raw_logits`, and `h_proj` only).
    #[allow(clippy::too_many_arguments)]
    pub fn draft_block_sampled(
        &mut self,
        ctx: &CudaContext,
        stream: &CudaStream,
        fast_k: &DecodeFastKernels,
        target_embed_ptr: u64,
        target_embed_norm_ptr: u64,
        target_lm_q_ptr: u64,
        target_lm_s_ptr: u64,
        unpadded_vocab: usize,
        anchor_token: u32,
        base_pos: usize,
        block_size: usize,
    ) -> Result<DraftBlockOutput> {
        let b = block_size;
        let n_draft = b - 1;
        self.launch_draft_graph(
            ctx, stream, fast_k, target_embed_ptr, target_embed_norm_ptr,
            target_lm_q_ptr, target_lm_s_ptr, unpadded_vocab, anchor_token, base_pos, b,
        )?;
        unsafe {
            ctx.memcpy_dtoh_async(stream, self.h_topk_i.as_mut_ptr() as *mut u8, self.d_topk_i.device_ptr(), n_draft * 16 * 4)?;
            ctx.memcpy_dtoh_async(stream, self.h_topk_v.as_mut_ptr() as *mut u8, self.d_topk_v.device_ptr(), n_draft * 16 * 4)?;
            ctx.memcpy_dtoh_async(stream, self.h_h_proj.as_mut_ptr() as *mut u8, self.d_h_proj.device_ptr(), n_draft * 256 * 4)?;
        }
        stream.synchronize()?;

        let topk_i_flat = &self.h_topk_i.as_slice()[..n_draft * 16];
        let raw_v_flat = &self.h_topk_v.as_slice()[..n_draft * 16];
        let hproj_flat = &self.h_h_proj.as_slice()[..n_draft * 256];

        let mut cand_ids = Vec::with_capacity(n_draft);
        let mut raw_logits = Vec::with_capacity(n_draft);
        let mut h_proj = Vec::with_capacity(n_draft);
        for t in 0..n_draft {
            let mut ci = [0u32; 16];
            let mut rl = [0.0f32; 16];
            let mut hp = [0.0f32; 256];
            ci.copy_from_slice(&topk_i_flat[t * 16..(t + 1) * 16]);
            rl.copy_from_slice(&raw_v_flat[t * 16..(t + 1) * 16]);
            hp.copy_from_slice(&hproj_flat[t * 256..(t + 1) * 256]);
            cand_ids.push(ci);
            raw_logits.push(rl);
            h_proj.push(hp);
        }

        Ok(DraftBlockOutput {
            tokens: Vec::new(),
            cand_ids,
            sel_logits: Vec::new(),
            raw_logits,
            h_proj,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_draft_blocks_ms(
        &self,
        stream: &CudaStream,
        fast_k: &DecodeFastKernels,
        target_embed_ptr: u64,
        target_embed_norm_ptr: u64,
        target_lm_q_ptr: u64,
        target_lm_s_ptr: u64,
        unpadded_vocab: usize,
        c: usize,
        b: usize,
    ) -> Result<()> {
        let total_b = c * b;
        let n_draft_tot = c * (b - 1);
        let h = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let eps = self.cfg.rms_norm_eps as f32;
        let theta = self.cfg.rope_parameters.rope_theta as f32;
        let grp = self.cfg.dflash_config.conv_group_size;
        let softcap = self.cfg.dflash_config.final_logit_softcapping_f32();
        let use_h16 = true;
        let conv_pre = ((b << 3) | (self.opts.conv_mode << 1) | 0) | if use_h16 { 0x1000 } else { 0 };
        let conv_post = (b << 3) | (self.opts.conv_mode << 1) | 1;

        let en_ptr = if self.opts.use_embed_norm { target_embed_norm_ptr } else { 0 };
        self.k.embed_block(
            stream,
            target_embed_ptr,
            en_ptr,
            self.d_block_tokens.device_ptr(),
            self.d_h.device_ptr(),
            total_b,
            h,
            eps,
        )?;

        let win = self.slot_kv_window;
        for (l_idx, layer) in self.layers.iter().enumerate() {
            self.k.rmsnorm_bf16(
                stream, self.d_h.device_ptr(), layer.input_ln.device_ptr(),
                self.d_h_norm.device_ptr(),
                if use_h16 && self.opts.kproj_on_norm { self.d_h_final_h16.device_ptr() } else { 0 },
                total_b, h, eps,
            )?;
            let (kp_in, kp_h16) = if self.opts.kproj_on_norm {
                if use_h16 { (self.d_h_final_h16.device_ptr(), true) } else { (self.d_h_norm.device_ptr(), false) }
            } else {
                (self.d_h.device_ptr(), false)
            };
            layer.attn_conv_kproj.gemm_typed(&self.k, stream, kp_in, self.d_dyn_delta.device_ptr(), total_b, 576, kp_h16)?;
            self.k.grouped_dyn_conv(
                stream, self.d_h_norm.device_ptr(), self.d_dyn_delta.device_ptr(),
                layer.attn_conv_base.device_ptr(), 0, self.d_h_conv.device_ptr(),
                total_b, h, grp, conv_pre,
            )?;
            layer.qkv_w.gemm_typed(&self.k, stream, self.d_h_conv.device_ptr(), self.d_qkv.device_ptr(), total_b, 6144, use_h16)?;
            self.k.draft_qkv_rope_ms(
                stream, self.d_qkv.device_ptr(), layer.q_norm.device_ptr(), layer.k_norm.device_ptr(),
                self.d_q.device_ptr(), self.d_k_draft.device_ptr(), self.d_v_draft.device_ptr(),
                self.d_meta_pos.device_ptr(), total_b, b, theta, eps,
            )?;
            if use_h16 {
                self.k.attn_noncausal_ms_h16(
                    stream, self.d_q.device_ptr(), self.d_k_draft.device_ptr(), self.d_v_draft.device_ptr(),
                    self.d_attn_out.device_ptr(), self.d_ms_slots.device_ptr(),
                    total_b, b, l_idx, win,
                )?;
            } else {
                self.k.attn_noncausal_ms(
                    stream, self.d_q.device_ptr(), self.d_k_draft.device_ptr(), self.d_v_draft.device_ptr(),
                    self.d_attn_out.device_ptr(), self.d_ms_slots.device_ptr(),
                    total_b, b, l_idx, win,
                )?;
            }
            layer.o_w.gemm_conv1_resid(
                &self.k, stream, self.d_attn_out.device_ptr(), self.d_o_out.device_ptr(),
                self.d_dyn_delta.device_ptr(), layer.attn_conv_base.device_ptr(), self.d_h.device_ptr(),
                total_b, b, h, grp, conv_post, use_h16,
            )?;

            self.k.rmsnorm_bf16(
                stream, self.d_h.device_ptr(), layer.post_attn_ln.device_ptr(),
                self.d_h_norm.device_ptr(),
                if use_h16 && self.opts.kproj_on_norm { self.d_h_final_h16.device_ptr() } else { 0 },
                total_b, h, eps,
            )?;
            let (mkp_in, mkp_h16) = if self.opts.kproj_on_norm {
                if use_h16 { (self.d_h_final_h16.device_ptr(), true) } else { (self.d_h_norm.device_ptr(), false) }
            } else {
                (self.d_h.device_ptr(), false)
            };
            layer.mlp_conv_kproj.gemm_typed(&self.k, stream, mkp_in, self.d_dyn_delta.device_ptr(), total_b, 576, mkp_h16)?;
            self.k.grouped_dyn_conv(
                stream, self.d_h_norm.device_ptr(), self.d_dyn_delta.device_ptr(),
                layer.mlp_conv_base.device_ptr(), 0, self.d_h_conv.device_ptr(),
                total_b, h, grp, conv_pre,
            )?;
            DFlashMat::swiglu(&layer.gate_w, &layer.up_w, &self.k, stream, self.d_h_conv.device_ptr(), self.d_mlp_mid.device_ptr(), total_b, inter, use_h16)?;
            layer.down_w.gemm_conv1_resid(
                &self.k, stream, self.d_mlp_mid.device_ptr(), self.d_o_out.device_ptr(),
                self.d_dyn_delta.device_ptr(), layer.mlp_conv_base.device_ptr(), self.d_h.device_ptr(),
                total_b, b, h, grp, conv_post, use_h16,
            )?;
        }

        let use_nvfp4 = self.opts.use_nvfp4_lm_head && self.nvfp4_lm_head.is_some();
        let h16_scale = if use_nvfp4 { 1.0f32 / 64.0f32 } else { 1.0f32 };
        self.k.extract_draft_norm_ms(
            stream,
            self.d_h.device_ptr(),
            self.final_norm.device_ptr(),
            self.d_h_norm.device_ptr(),
            self.d_h_final_h16.device_ptr(),
            c,
            b,
            h,
            eps,
            h16_scale,
        )?;

        // Stream drafter LM head + topk16 in <=64-row strips (d_raw_logits holds 64 * unpadded_vocab).
        let use_short = self.active_nvfp4_shortlist();
        let max_strip = 64usize;
        let mut strip_off = 0usize;
        while strip_off < n_draft_tot {
            let strip = (n_draft_tot - strip_off).min(max_strip);
            let (eff_vocab, remap_ptr) = if use_nvfp4 {
                let nv = self.nvfp4_lm_head.as_ref().unwrap();
                let ev = if use_short { nv.shortlist_n } else { unpadded_vocab };
                let rp = nv.vocab_remap.as_ref().map(|b| b.device_ptr()).unwrap_or(0);
                fast_k.lm_head_nvfp4_h2_batch(
                    stream,
                    self.d_h_final_h16.device_ptr() + (strip_off * h * 2) as u64,
                    nv.packed_q.device_ptr(),
                    nv.bases.device_ptr(),
                    nv.offsets_u32.device_ptr(),
                    nv.global_scale,
                    0.0,
                    self.d_raw_logits.device_ptr(),
                    strip,
                    ev,
                    h,
                )?;
                (ev, rp)
            } else {
                self.k.lm_head_rowfp8_strip64_bf16(
                    stream,
                    self.d_h_norm.device_ptr() + (strip_off * h * 2) as u64,
                    target_lm_q_ptr,
                    target_lm_s_ptr,
                    0.0,
                    self.d_raw_logits.device_ptr(),
                    strip,
                    unpadded_vocab,
                    h,
                )?;
                (unpadded_vocab, 0u64)
            };

            self.k.topk16_remap(
                stream,
                self.d_raw_logits.device_ptr(),
                self.d_topk_part_v.device_ptr(),
                self.d_topk_part_i.device_ptr(),
                self.d_topk_v.device_ptr() + (strip_off * 16 * 4) as u64,
                self.d_topk_i.device_ptr() + (strip_off * 16 * 4) as u64,
                remap_ptr,
                strip,
                eff_vocab,
            )?;
            strip_off += strip;
        }

        self.k.bf16_gemm(
            stream,
            self.d_h_norm.device_ptr(),
            self.sel_hidden_proj.device_ptr(),
            self.d_h_proj.device_ptr(),
            0,
            n_draft_tot,
            256,
            h,
        )?;

        self.k.candidate_selector_ms(
            stream,
            self.d_block_tokens.device_ptr(),
            self.d_topk_v.device_ptr(),
            self.d_topk_i.device_ptr(),
            self.d_h_proj.device_ptr(),
            self.sel_pred_cb.device_ptr(),
            self.sel_succ_cb.device_ptr(),
            self.d_sel_logits.device_ptr(),
            self.d_draft_out.device_ptr(),
            c,
            b,
            softcap,
            self.opts.use_selector,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_draft_ms_graph(
        &mut self,
        ctx: &CudaContext,
        stream: &CudaStream,
        fast_k: &DecodeFastKernels,
        target_embed_ptr: u64,
        target_embed_norm_ptr: u64,
        target_lm_q_ptr: u64,
        target_lm_s_ptr: u64,
        unpadded_vocab: usize,
        slot_descs: &[DFlash2MsSlotDesc],
        anchors: &[u32],
        block_size: usize,
    ) -> Result<()> {
        let c = slot_descs.len();
        assert!((2..=64).contains(&c), "draft_blocks_ms supports C in 2..=64, got {c}");
        assert_eq!(anchors.len(), c);

        // Snap `c` cleanly to fixed CUDA-graph buckets `{2, 4, 8, 12, 16, 24, 32, 48, 64}` so stream churn
        // (`C = 64 -> ... -> 2`) triggers ZERO mid-batch DFlash 2 graph captures!
        // Dummy slots `c..c_cap` mirror `slot_descs[0]` (read-only!) and write only to unused output lanes.
        let c_cap = if c <= 2 {
            2
        } else if c <= 4 {
            4
        } else if c <= 8 {
            8
        } else if c <= 12 {
            12
        } else if c <= 16 {
            16
        } else if c <= 24 {
            24
        } else if c <= 32 {
            32
        } else if c <= 48 {
            48
        } else {
            64
        };
        assert!(
            (2..=16).contains(&block_size) && c_cap * block_size <= 512,
            "draft_blocks_ms requires B in 2..=16 and c_cap*B <= 512, got C={c} c_cap={c_cap} B={block_size}"
        );
        let mask_id = self.cfg.dflash_config.mask_token_id;
        {
            let h_toks = self.h_block_tokens.as_mut_slice();
            h_toks[..c_cap * block_size].fill(mask_id);
            let h_pos = self.h_meta_pos.as_mut_slice();
            let padded_descs = self.h_ms_slots.as_mut_slice();
            for s in 0..c {
                h_toks[s * block_size] = anchors[s];
                h_pos[s] = slot_descs[s].base_pos;
                padded_descs[s] = slot_descs[s];
            }
            for s in c..c_cap {
                h_toks[s * block_size] = anchors[0];
                h_pos[s] = slot_descs[0].base_pos;
                padded_descs[s] = slot_descs[0];
            }
        }
        unsafe {
            ctx.memcpy_htod_async(
                stream,
                self.d_block_tokens.device_ptr(),
                self.h_block_tokens.as_ptr() as *const u8,
                c_cap * block_size * 4,
            )?;
            ctx.memcpy_htod_async(
                stream,
                self.d_meta_pos.device_ptr(),
                self.h_meta_pos.as_ptr() as *const u8,
                c_cap * 4,
            )?;
            ctx.memcpy_htod_async(
                stream,
                self.d_ms_slots.device_ptr(),
                self.h_ms_slots.as_ptr() as *const u8,
                c_cap * std::mem::size_of::<DFlash2MsSlotDesc>(),
            )?;
        }

        let use_nvfp4 = self.opts.use_nvfp4_lm_head && self.nvfp4_lm_head.is_some();
        let use_short = self.active_nvfp4_shortlist();
        let opts_key = (self.opts.use_embed_norm as u8)
            | ((self.opts.use_selector as u8) << 1)
            | ((self.opts.kproj_on_norm as u8) << 2)
            | ((self.opts.hproj_on_norm as u8) << 3)
            | (((self.opts.conv_mode & 0x3) as u8) << 4)
            | ((use_nvfp4 as u8) << 6)
            | ((use_short as u8) << 7);
        let key = (c_cap, block_size, target_lm_q_ptr, opts_key);
        let launch_res: Result<()> = (|| {
            if !self.draft_ms_graphs.contains_key(&key) {
                let cap_stream = ctx.create_stream()?;
                let graph = GuardedStepGraph::capture_plain(ctx, &cap_stream, |s| {
                    self.emit_draft_blocks_ms(
                        s,
                        fast_k,
                        target_embed_ptr,
                        target_embed_norm_ptr,
                        target_lm_q_ptr,
                        target_lm_s_ptr,
                        unpadded_vocab,
                        c_cap,
                        block_size,
                    )
                    .map_err(|e| crate::ffi::CudaError::InvalidArgument(e.to_string()))
                })?;
                self.draft_ms_graphs.insert(key, graph);
            }
            self.draft_ms_graphs.get(&key).unwrap().launch(stream)?;
            Ok(())
        })();
        if launch_res.is_err() {
            let _ = stream.synchronize();
        }
        launch_res
    }

    /// Batched `C = 2..4` CUDA-Graphed DFlash 2 greedy draft (~0.95 ms TOTAL for all 4 streams, 0 KV copies!).
    #[allow(clippy::too_many_arguments)]
    pub fn draft_blocks_ms_greedy(
        &mut self,
        ctx: &CudaContext,
        stream: &CudaStream,
        fast_k: &DecodeFastKernels,
        target_embed_ptr: u64,
        target_embed_norm_ptr: u64,
        target_lm_q_ptr: u64,
        target_lm_s_ptr: u64,
        unpadded_vocab: usize,
        slot_descs: &[DFlash2MsSlotDesc],
        anchors: &[u32],
        block_size: usize,
    ) -> Result<Vec<Vec<u32>>> {
        let c = slot_descs.len();
        self.launch_draft_ms_graph(
            ctx, stream, fast_k, target_embed_ptr, target_embed_norm_ptr,
            target_lm_q_ptr, target_lm_s_ptr, unpadded_vocab, slot_descs, anchors, block_size,
        )?;
        unsafe {
            ctx.memcpy_dtoh_async(stream, self.h_draft_out.as_mut_ptr() as *mut u8, self.d_draft_out.device_ptr(), c * block_size * 4)?;
        }
        stream.synchronize()?;
        let flat = &self.h_draft_out.as_slice()[..c * block_size];
        Ok((0..c).map(|s| flat[s * block_size..(s + 1) * block_size].to_vec()).collect())
    }

    /// Batched `C = 2..4` CUDA-Graphed full DFlash 2 draft (returns per-stream `DraftBlockOutput`, 0 KV copies!).
    #[allow(clippy::too_many_arguments)]
    pub fn draft_blocks_ms(
        &mut self,
        ctx: &CudaContext,
        stream: &CudaStream,
        fast_k: &DecodeFastKernels,
        target_embed_ptr: u64,
        target_embed_norm_ptr: u64,
        target_lm_q_ptr: u64,
        target_lm_s_ptr: u64,
        unpadded_vocab: usize,
        slot_descs: &[DFlash2MsSlotDesc],
        anchors: &[u32],
        block_size: usize,
    ) -> Result<Vec<DraftBlockOutput>> {
        let c = slot_descs.len();
        let b = block_size;
        let n_draft = b - 1;
        let n_draft_tot = c * n_draft;
        self.launch_draft_ms_graph(
            ctx, stream, fast_k, target_embed_ptr, target_embed_norm_ptr,
            target_lm_q_ptr, target_lm_s_ptr, unpadded_vocab, slot_descs, anchors, b,
        )?;

        unsafe {
            ctx.memcpy_dtoh_async(stream, self.h_draft_out.as_mut_ptr() as *mut u8, self.d_draft_out.device_ptr(), c * b * 4)?;
            ctx.memcpy_dtoh_async(stream, self.h_topk_i.as_mut_ptr() as *mut u8, self.d_topk_i.device_ptr(), n_draft_tot * 16 * 4)?;
            ctx.memcpy_dtoh_async(stream, self.h_topk_v.as_mut_ptr() as *mut u8, self.d_topk_v.device_ptr(), n_draft_tot * 16 * 4)?;
            ctx.memcpy_dtoh_async(stream, self.h_sel_logits.as_mut_ptr() as *mut u8, self.d_sel_logits.device_ptr(), n_draft_tot * 16 * 4)?;
            ctx.memcpy_dtoh_async(stream, self.h_h_proj.as_mut_ptr() as *mut u8, self.d_h_proj.device_ptr(), n_draft_tot * 256 * 4)?;
        }
        stream.synchronize()?;

        let flat_toks = &self.h_draft_out.as_slice()[..c * b];
        let topk_i_flat = &self.h_topk_i.as_slice()[..n_draft_tot * 16];
        let raw_v_flat = &self.h_topk_v.as_slice()[..n_draft_tot * 16];
        let sel_v_flat = &self.h_sel_logits.as_slice()[..n_draft_tot * 16];
        let hproj_flat = &self.h_h_proj.as_slice()[..n_draft_tot * 256];

        let mut outs = Vec::with_capacity(c);
        for s in 0..c {
            let tokens = flat_toks[s * b..(s + 1) * b].to_vec();
            let mut cand_ids = Vec::with_capacity(n_draft);
            let mut raw_logits = Vec::with_capacity(n_draft);
            let mut sel_logits = Vec::with_capacity(n_draft);
            let mut h_proj = Vec::with_capacity(n_draft);
            for t in 0..n_draft {
                let row = s * n_draft + t;
                let mut ci = [0u32; 16];
                let mut rl = [0.0f32; 16];
                let mut sl = [0.0f32; 16];
                let mut hp = [0.0f32; 256];
                ci.copy_from_slice(&topk_i_flat[row * 16..(row + 1) * 16]);
                rl.copy_from_slice(&raw_v_flat[row * 16..(row + 1) * 16]);
                sl.copy_from_slice(&sel_v_flat[row * 16..(row + 1) * 16]);
                hp.copy_from_slice(&hproj_flat[row * 256..(row + 1) * 256]);
                cand_ids.push(ci);
                raw_logits.push(rl);
                sel_logits.push(sl);
                h_proj.push(hp);
            }
            outs.push(DraftBlockOutput {
                tokens,
                cand_ids,
                sel_logits,
                raw_logits,
                h_proj,
            });
        }
        Ok(outs)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_draft_conditioned_fork(
        &self,
        stream: &CudaStream,
        fast_k: &DecodeFastKernels,
        target_embed_ptr: u64,
        target_embed_norm_ptr: u64,
        target_lm_q_ptr: u64,
        target_lm_s_ptr: u64,
        unpadded_vocab: usize,
        c: usize,
        b: usize,
    ) -> Result<()> {
        let total_b = c * b;
        let n_draft_tot = c * (b - 1);
        let h = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let eps = self.cfg.rms_norm_eps as f32;
        let theta = self.cfg.rope_parameters.rope_theta as f32;
        let grp = self.cfg.dflash_config.conv_group_size;
        let softcap = self.cfg.dflash_config.final_logit_softcapping_f32();
        let use_h16 = true;
        let conv_pre = ((b << 3) | (self.opts.conv_mode << 1) | 0) | if use_h16 { 0x1000 } else { 0 };
        let conv_post = (b << 3) | (self.opts.conv_mode << 1) | 1;

        let en_ptr = if self.opts.use_embed_norm { target_embed_norm_ptr } else { 0 };
        self.k.embed_block(
            stream,
            target_embed_ptr,
            en_ptr,
            self.d_block_tokens.device_ptr(),
            self.d_h.device_ptr(),
            total_b,
            h,
            eps,
        )?;

        for layer in &self.layers {
            self.k.rmsnorm_bf16(
                stream,
                self.d_h.device_ptr(),
                layer.input_ln.device_ptr(),
                self.d_h_norm.device_ptr(),
                if use_h16 && self.opts.kproj_on_norm { self.d_h_final_h16.device_ptr() } else { 0 },
                total_b,
                h,
                eps,
            )?;
            let (kp_in, kp_h16) = if self.opts.kproj_on_norm {
                if use_h16 { (self.d_h_final_h16.device_ptr(), true) } else { (self.d_h_norm.device_ptr(), false) }
            } else {
                (self.d_h.device_ptr(), false)
            };
            layer.attn_conv_kproj.gemm_typed(&self.k, stream, kp_in, self.d_dyn_delta.device_ptr(), total_b, 576, kp_h16)?;
            self.k.grouped_dyn_conv(
                stream,
                self.d_h_norm.device_ptr(),
                self.d_dyn_delta.device_ptr(),
                layer.attn_conv_base.device_ptr(),
                0,
                self.d_h_conv.device_ptr(),
                total_b,
                h,
                grp,
                conv_pre,
            )?;
            layer.qkv_w.gemm_typed(&self.k, stream, self.d_h_conv.device_ptr(), self.d_qkv.device_ptr(), total_b, 6144, use_h16)?;
            self.k.draft_qkv_rope_ms(
                stream,
                self.d_qkv.device_ptr(),
                layer.q_norm.device_ptr(),
                layer.k_norm.device_ptr(),
                self.d_q.device_ptr(),
                self.d_k_draft.device_ptr(),
                self.d_v_draft.device_ptr(),
                self.d_meta_pos.device_ptr(),
                total_b,
                b,
                theta,
                eps,
            )?;
            let eff_win = self.eff_kv_window();
            self.k.attn_noncausal_qpack_fork(
                stream,
                self.d_q.device_ptr(),
                layer.k_ring.device_ptr(),
                layer.v_ring.device_ptr(),
                self.d_k_draft.device_ptr(),
                self.d_v_draft.device_ptr(),
                self.d_meta_pos.device_ptr(),
                self.d_attn_pm.device_ptr(),
                self.d_attn_pl.device_ptr(),
                self.d_attn_po.device_ptr(),
                self.d_attn_out.device_ptr(),
                c,
                b,
                eff_win,
                self.ring_cap,
                16,
                use_h16,
            )?;
            layer.o_w.gemm_conv1_resid(
                &self.k,
                stream,
                self.d_attn_out.device_ptr(),
                self.d_o_out.device_ptr(),
                self.d_dyn_delta.device_ptr(),
                layer.attn_conv_base.device_ptr(),
                self.d_h.device_ptr(),
                total_b,
                b,
                h,
                grp,
                conv_post,
                use_h16,
            )?;

            self.k.rmsnorm_bf16(
                stream,
                self.d_h.device_ptr(),
                layer.post_attn_ln.device_ptr(),
                self.d_h_norm.device_ptr(),
                if use_h16 && self.opts.kproj_on_norm { self.d_h_final_h16.device_ptr() } else { 0 },
                total_b,
                h,
                eps,
            )?;
            let (mkp_in, mkp_h16) = if self.opts.kproj_on_norm {
                if use_h16 { (self.d_h_final_h16.device_ptr(), true) } else { (self.d_h_norm.device_ptr(), false) }
            } else {
                (self.d_h.device_ptr(), false)
            };
            layer.mlp_conv_kproj.gemm_typed(&self.k, stream, mkp_in, self.d_dyn_delta.device_ptr(), total_b, 576, mkp_h16)?;
            self.k.grouped_dyn_conv(
                stream,
                self.d_h_norm.device_ptr(),
                self.d_dyn_delta.device_ptr(),
                layer.mlp_conv_base.device_ptr(),
                0,
                self.d_h_conv.device_ptr(),
                total_b,
                h,
                grp,
                conv_pre,
            )?;
            DFlashMat::swiglu(&layer.gate_w, &layer.up_w, &self.k, stream, self.d_h_conv.device_ptr(), self.d_mlp_mid.device_ptr(), total_b, inter, use_h16)?;
            layer.down_w.gemm_conv1_resid(
                &self.k,
                stream,
                self.d_mlp_mid.device_ptr(),
                self.d_o_out.device_ptr(),
                self.d_dyn_delta.device_ptr(),
                layer.mlp_conv_base.device_ptr(),
                self.d_h.device_ptr(),
                total_b,
                b,
                h,
                grp,
                conv_post,
                use_h16,
            )?;
        }

        let use_nvfp4 = self.opts.use_nvfp4_lm_head && self.nvfp4_lm_head.is_some();
        let h16_scale = if use_nvfp4 { 1.0f32 / 64.0f32 } else { 1.0f32 };
        self.k.extract_draft_norm_ms(
            stream,
            self.d_h.device_ptr(),
            self.final_norm.device_ptr(),
            self.d_h_norm.device_ptr(),
            self.d_h_final_h16.device_ptr(),
            c,
            b,
            h,
            eps,
            h16_scale,
        )?;

        let (eff_vocab, remap_ptr) = if use_nvfp4 {
            let nv = self.nvfp4_lm_head.as_ref().unwrap();
            let ev = if self.active_nvfp4_shortlist() {
                nv.shortlist_n
            } else {
                unpadded_vocab
            };
            let rp = nv.vocab_remap.as_ref().map(|buf| buf.device_ptr()).unwrap_or(0);
            fast_k.lm_head_nvfp4_h2_batch(
                stream,
                self.d_h_final_h16.device_ptr(),
                nv.packed_q.device_ptr(),
                nv.bases.device_ptr(),
                nv.offsets_u32.device_ptr(),
                nv.global_scale,
                0.0,
                self.d_raw_logits.device_ptr(),
                n_draft_tot,
                ev,
                h,
            )?;
            (ev, rp)
        } else {
            fast_k.lm_head_rowfp8_h2_batch(
                stream,
                self.d_h_final_h16.device_ptr(),
                target_lm_q_ptr,
                target_lm_s_ptr,
                0.0,
                self.d_raw_logits.device_ptr(),
                n_draft_tot,
                unpadded_vocab,
                h,
            )?;
            (unpadded_vocab, 0u64)
        };

        self.k.topk16_remap(
            stream,
            self.d_raw_logits.device_ptr(),
            self.d_topk_part_v.device_ptr(),
            self.d_topk_part_i.device_ptr(),
            self.d_topk_v.device_ptr(),
            self.d_topk_i.device_ptr(),
            remap_ptr,
            n_draft_tot,
            eff_vocab,
        )?;

        self.k.bf16_gemm(
            stream,
            self.d_h_norm.device_ptr(),
            self.sel_hidden_proj.device_ptr(),
            self.d_h_proj.device_ptr(),
            0,
            n_draft_tot,
            256,
            h,
        )?;

        self.k.candidate_selector_ms(
            stream,
            self.d_block_tokens.device_ptr(),
            self.d_topk_v.device_ptr(),
            self.d_topk_i.device_ptr(),
            self.d_h_proj.device_ptr(),
            self.sel_pred_cb.device_ptr(),
            self.sel_succ_cb.device_ptr(),
            self.d_sel_logits.device_ptr(),
            self.d_draft_out.device_ptr(),
            c,
            b,
            softcap,
            self.opts.use_selector,
        )?;
        Ok(())
    }

    /// Wave 8D-A: CUDA-Graphed Batched Hop-2 Conditioned-Fork DFlash 2 Pass!
    /// Given `anchor` at `base_pos` and `branch_toks[0..C]` (`C in 2..=4`) at `base_pos + 1`,
    /// runs ONE batched L2-hot DFlash 2 pass over `[anchor, branch_toks[s], MASK, ...]` (`block_size <= 8`,
    /// `C * block_size <= 32`) sharing the resident `k_ring`/`v_ring` via TC Q-Pack attention (ZERO KV copies!).
    #[allow(clippy::too_many_arguments)]
    pub fn draft_conditioned_fork(
        &mut self,
        ctx: &CudaContext,
        stream: &CudaStream,
        fast_k: &DecodeFastKernels,
        target_embed_ptr: u64,
        target_embed_norm_ptr: u64,
        target_lm_q_ptr: u64,
        target_lm_s_ptr: u64,
        unpadded_vocab: usize,
        anchor_token: u32,
        branch_toks: &[u32],
        base_pos: usize,
        block_size: usize,
    ) -> Result<Vec<DraftBlockOutput>> {
        let c = branch_toks.len();
        let b = block_size;
        assert!(
            (2..=4).contains(&c) && (3..=8).contains(&b) && c * b <= 32,
            "draft_conditioned_fork requires C in 2..=4, B in 3..=8, C*B <= 32 (got C={c} B={b})"
        );
        let mask_id = self.cfg.dflash_config.mask_token_id;
        {
            let h_toks = self.h_block_tokens.as_mut_slice();
            h_toks[..c * b].fill(mask_id);
            let h_pos = self.h_meta_pos.as_mut_slice();
            for s in 0..c {
                h_toks[s * b] = anchor_token;
                h_toks[s * b + 1] = branch_toks[s];
                h_pos[s] = base_pos as i32;
            }
        }
        unsafe {
            ctx.memcpy_htod_async(
                stream,
                self.d_block_tokens.device_ptr(),
                self.h_block_tokens.as_ptr() as *const u8,
                c * b * 4,
            )?;
            ctx.memcpy_htod_async(
                stream,
                self.d_meta_pos.device_ptr(),
                self.h_meta_pos.as_ptr() as *const u8,
                c * 4,
            )?;
        }

        let use_nvfp4 = self.opts.use_nvfp4_lm_head && self.nvfp4_lm_head.is_some();
        let use_short = self.active_nvfp4_shortlist();
        let opts_key = (self.opts.use_embed_norm as u8)
            | ((self.opts.use_selector as u8) << 1)
            | ((self.opts.kproj_on_norm as u8) << 2)
            | ((self.opts.hproj_on_norm as u8) << 3)
            | (((self.opts.conv_mode & 0x3) as u8) << 4)
            | ((use_nvfp4 as u8) << 6)
            | ((use_short as u8) << 7);
        let eff_win = self.eff_kv_window();
        let key = (c, b, eff_win, target_lm_q_ptr, opts_key);
        let launch_res: Result<()> = (|| {
            if !self.draft_fork_graphs.contains_key(&key) {
                let cap_stream = ctx.create_stream()?;
                let graph = GuardedStepGraph::capture_plain(ctx, &cap_stream, |s| {
                    self.emit_draft_conditioned_fork(
                        s,
                        fast_k,
                        target_embed_ptr,
                        target_embed_norm_ptr,
                        target_lm_q_ptr,
                        target_lm_s_ptr,
                        unpadded_vocab,
                        c,
                        b,
                    )
                    .map_err(|e| crate::ffi::CudaError::InvalidArgument(e.to_string()))
                })?;
                self.draft_fork_graphs.insert(key, graph);
            }
            self.draft_fork_graphs.get(&key).unwrap().launch(stream)?;
            Ok(())
        })();
        if launch_res.is_err() {
            let _ = stream.synchronize();
            return Err(launch_res.unwrap_err());
        }

        let n_draft = b - 1;
        let n_draft_tot = c * n_draft;
        unsafe {
            ctx.memcpy_dtoh_async(stream, self.h_draft_out.as_mut_ptr() as *mut u8, self.d_draft_out.device_ptr(), c * b * 4)?;
            ctx.memcpy_dtoh_async(stream, self.h_topk_i.as_mut_ptr() as *mut u8, self.d_topk_i.device_ptr(), n_draft_tot * 16 * 4)?;
            ctx.memcpy_dtoh_async(stream, self.h_topk_v.as_mut_ptr() as *mut u8, self.d_topk_v.device_ptr(), n_draft_tot * 16 * 4)?;
            ctx.memcpy_dtoh_async(stream, self.h_sel_logits.as_mut_ptr() as *mut u8, self.d_sel_logits.device_ptr(), n_draft_tot * 16 * 4)?;
            ctx.memcpy_dtoh_async(stream, self.h_h_proj.as_mut_ptr() as *mut u8, self.d_h_proj.device_ptr(), n_draft_tot * 256 * 4)?;
        }
        stream.synchronize()?;

        let flat_toks = &self.h_draft_out.as_slice()[..c * b];
        let topk_i_flat = &self.h_topk_i.as_slice()[..n_draft_tot * 16];
        let raw_v_flat = &self.h_topk_v.as_slice()[..n_draft_tot * 16];
        let sel_v_flat = &self.h_sel_logits.as_slice()[..n_draft_tot * 16];
        let hproj_flat = &self.h_h_proj.as_slice()[..n_draft_tot * 256];

        let mut outs = Vec::with_capacity(c);
        for s in 0..c {
            let tokens = flat_toks[s * b..(s + 1) * b].to_vec();
            let mut cand_ids = Vec::with_capacity(n_draft);
            let mut raw_logits = Vec::with_capacity(n_draft);
            let mut sel_logits = Vec::with_capacity(n_draft);
            let mut h_proj = Vec::with_capacity(n_draft);
            for t in 0..n_draft {
                let row = s * n_draft + t;
                let mut ci = [0u32; 16];
                let mut rl = [0.0f32; 16];
                let mut sl = [0.0f32; 16];
                let mut hp = [0.0f32; 256];
                ci.copy_from_slice(&topk_i_flat[row * 16..(row + 1) * 16]);
                rl.copy_from_slice(&raw_v_flat[row * 16..(row + 1) * 16]);
                sl.copy_from_slice(&sel_v_flat[row * 16..(row + 1) * 16]);
                hp.copy_from_slice(&hproj_flat[row * 256..(row + 1) * 256]);
                cand_ids.push(ci);
                raw_logits.push(rl);
                sel_logits.push(sl);
                h_proj.push(hp);
            }
            outs.push(DraftBlockOutput {
                tokens,
                cand_ids,
                sel_logits,
                raw_logits,
                h_proj,
            });
        }
        Ok(outs)
    }

    /// Ultra-fast CPU selector scoring (< 1 us!) for tracing a 2nd tree branch or sampling
    /// conditioned on ANY predecessor token `prev_tok` at draft step `t` (0..B-2).
    pub fn score_candidates_given_prev(
        &self,
        out: &DraftBlockOutput,
        t: usize,
        prev_tok: u32,
    ) -> [f32; 16] {
        let softcap = self.cfg.dflash_config.final_logit_softcapping_f32();
        let pred_row = &self.pred_cb_host[(prev_tok as usize) * 256..(prev_tok as usize + 1) * 256];
        let hp = &out.h_proj[t];
        let mut gate = [0.0f32; 256];
        for r in 0..256 {
            gate[r] = f32::from_bits((pred_row[r] as u32) << 16) * hp[r];
        }
        let mut scores = [0.0f32; 16];
        for c in 0..16 {
            let cid = out.cand_ids[t][c] as usize;
            let corr = if self.opts.use_selector {
                let succ_row = &self.succ_cb_host[cid * 256..(cid + 1) * 256];
                let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let mut r = 0usize;
                while r < 256 {
                    a0 += gate[r] * f32::from_bits((succ_row[r] as u32) << 16);
                    a1 += gate[r + 1] * f32::from_bits((succ_row[r + 1] as u32) << 16);
                    a2 += gate[r + 2] * f32::from_bits((succ_row[r + 2] as u32) << 16);
                    a3 += gate[r + 3] * f32::from_bits((succ_row[r + 3] as u32) << 16);
                    r += 4;
                }
                (a0 + a1) + (a2 + a3)
            } else {
                0.0
            };
            let s_raw = out.raw_logits[t][c] + corr;
            scores[c] = if softcap > 0.0 {
                softcap * (s_raw / softcap).tanh()
            } else {
                s_raw
            };
        }
        scores
    }

    /// Phase 9B: Exact Stochastic FFBS (Forward-Filtering Backward-Sampling) backward log-partition
    /// messages `beta[0..=n_draft]` over DFlash 2's top-16 pairwise trellis (`O(B * 16^2)`).
    /// Adding `beta[t + 1][c] * draft_temp` to `score_candidates_given_prev(out, t, prev)[c]`
    /// yields the exact marginal conditional `q_FFBS(x_{t+1}=c | x_t=prev)` of the full joint
    /// pairwise Boltzmann model, preserving exact `0.0000` TVD under BlockVerify/Leviathan!
    pub fn compute_trellis_ffbs_beta(
        &self,
        out: &DraftBlockOutput,
        step_temps: &[f32],
    ) -> Vec<[f32; 16]> {
        let n = if step_temps.is_empty() {
            out.cand_ids.len()
        } else {
            out.cand_ids.len().min(step_temps.len())
        };
        let mut beta = vec![[0.0f32; 16]; out.cand_ids.len() + 1];
        if n <= 1 || !self.opts.use_selector {
            return beta;
        }
        let softcap = self.cfg.dflash_config.final_logit_softcapping_f32();
        let default_temp = step_temps.last().copied().unwrap_or(1.0);
        let mut succ_f32 = [[0.0f32; 256]; 16];
        let mut gate = [0.0f32; 256];

        let vocab_succ = self.succ_cb_host.len() / 256;
        let vocab_pred = self.pred_cb_host.len() / 256;

        for t in (1..n).rev() {
            let step_t = step_temps.get(t).copied().unwrap_or(default_temp);
            let inv_t = 1.0f32 / if step_t.is_finite() { step_t.max(1e-4) } else { 1.0 };
            let hp = &out.h_proj[t];
            if hp.len() < 256 {
                continue;
            }
            for c in 0..16 {
                let cid = out.cand_ids[t][c] as usize;
                if cid < vocab_succ {
                    let succ_row = &self.succ_cb_host[cid * 256..(cid + 1) * 256];
                    for r in 0..256 {
                        succ_f32[c][r] = half::bf16::from_bits(succ_row[r]).to_f32() * hp[r];
                    }
                } else {
                    succ_f32[c] = [0.0f32; 256];
                }
            }
            let mut row_max = f32::NEG_INFINITY;
            for a in 0..16 {
                let prev_id = out.cand_ids[t - 1][a] as usize;
                if prev_id < vocab_pred {
                    let pred_row = &self.pred_cb_host[prev_id * 256..(prev_id + 1) * 256];
                    for r in 0..256 {
                        gate[r] = half::bf16::from_bits(pred_row[r]).to_f32();
                    }
                } else {
                    gate = [0.0f32; 256];
                }
                let mut vals = [f32::NEG_INFINITY; 16];
                let mut vmax = f32::NEG_INFINITY;
                for c in 0..16 {
                    let raw = out.raw_logits[t][c];
                    if !raw.is_finite() {
                        continue;
                    }
                    let mut corr = 0.0f32;
                    for r in 0..256 {
                        corr += gate[r] * succ_f32[c][r];
                    }
                    let s_raw = raw + corr;
                    if !s_raw.is_finite() {
                        continue;
                    }
                    let s = if softcap > 0.0 {
                        softcap * (s_raw / softcap).tanh()
                    } else {
                        s_raw
                    };
                    let v = s * inv_t + beta[t + 1][c];
                    if v.is_finite() {
                        vals[c] = v;
                        if v > vmax {
                            vmax = v;
                        }
                    }
                }
                if !vmax.is_finite() {
                    beta[t][a] = 0.0;
                    continue;
                }
                let mut sum_e = 0.0f32;
                for &v in &vals {
                    if v.is_finite() {
                        sum_e += (v - vmax).exp();
                    }
                }
                let res = vmax + sum_e.max(1e-30).ln();
                beta[t][a] = if res.is_finite() { res } else { 0.0 };
                if beta[t][a] > row_max {
                    row_max = beta[t][a];
                }
            }
            if row_max.is_finite() {
                for a in 0..16 {
                    beta[t][a] -= row_max;
                }
            }
        }
        beta
    }
}
