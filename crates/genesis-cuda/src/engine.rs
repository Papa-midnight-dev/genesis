use crate::context::{CudaContext, CudaStream, DeviceBuffer, MappedHostBuffer, PinnedHostBuffer};
use crate::dflash2::{DFlash2Drafter, DraftBlockOutput};
use crate::ffi::CUtensorMap;
use crate::graph::GuardedStepGraph;
use crate::ops_attn::AttentionKernels;
use crate::ops_decode::{DecodeFastKernels, StepControlBlock, TokenSlotDesc};
use crate::ops_dense::{DenseGemmKernels, ElementwiseKernels};
use crate::ops_dense_tma::DensePrefillTmaKernels;
use crate::ops_dflash2::{DFlash2Kernels, DFlash2MsSlotDesc, SampleControlBlock};
use crate::ops_flash_attn::{FlashAttnPrecision, FlashAttnPrefillKernels};
use crate::ops_loop::{build_linear_ancestors, linear_commit_slots, LoopOpsKernels, SConv4Kernels};
use crate::ops_moe::MoeKernels;
use crate::ops_moe_tma::{MoePrefillTmaKernels, TileDesc};
use crate::ops_ms::{MsStreamDesc, MsTokenMeta, MultiStreamKernels};
use crate::radix_pool::{
    ActiveSlotGpuState, FrontierCheckpoint, HostSpillPage, LeafTailCheckpoint,
    PendingPrefillCheckpoints, RadixPrefillJob, RadixPrefillStats, RadixRuntimeState,
    KV_PAGE_KS_BYTES, KV_PAGE_K_BYTES, KV_PAGE_TOTAL_BYTES, KV_PAGE_VISIT_BYTES, KV_PAGE_V_BYTES,
    SPILL_BOUNCE_PAGES, SWA_SLOT_BACKUP_PAGES, SWA_SLOT_RING_PAGES, SWA_WINDOW_PAGES,
};
use crate::vision::{VisionEncoder, VisionImageInput};
use anyhow::{bail, Context, Result};
use genesis_core::lora::{LoraAttnAdapter, LoraProjPair};
use genesis_core::radix_kv::{KvPoolAction, RadixPoolStats, SeqId, RADIX_PAGE_TOKENS};
use genesis_core::spec_decode::{
    LeviathanRowDesc, SampleConfig, SpecTreePlan, TreeBlockVerifyTopology,
};
use genesis_core::{
    compensate_clamped_nvfp4_nibbles, pack_nvfp4_scales_4bit, quantize_bf16_matrix_to_mxfp8,
    quantize_bf16_matrix_to_nvfp4_4bit, quantize_bf16_matrix_to_rowfp8,
    quantize_mxfp8_experts_to_nvfp4_4bit, CheckpointConfig, Inkling2Config, SafetensorsStore,
};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Prefill pipeline strategy for Phase 3C 3-way 450 W silicon shootout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefillPipelineMode {
    /// Adaptive Layer-Major 8K span with 4x32-expert-batch MoE subtiling (lowest VRAM).
    LayerMajor8KSubtiled,
    /// Adaptive Layer-Major 8K span with full 128-expert MoE.
    LayerMajor8KFull,
    /// Layer-Major 16K span with 4x32-expert-batch MoE subtiling.
    LayerMajor16K,
    /// Coalesced M=4096 3-Pass Core Wavefront (12,288 rows per physical core layer).
    Wavefront4096,
}

impl PrefillPipelineMode {
    pub fn chunk_size(self) -> usize {
        match self {
            Self::LayerMajor8KSubtiled | Self::LayerMajor8KFull => 8192,
            Self::LayerMajor16K => 16384,
            Self::Wavefront4096 => 4096,
        }
    }

    pub fn moe_subtile_batches(self) -> usize {
        match self {
            Self::LayerMajor8KFull | Self::Wavefront4096 => 1,
            Self::LayerMajor8KSubtiled | Self::LayerMajor16K => 4,
        }
    }

    pub fn is_wavefront(self) -> bool {
        matches!(self, Self::Wavefront4096)
    }

    pub fn default_winner() -> Self {
        Self::LayerMajor8KFull
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::LayerMajor8KSubtiled => "LayerMajor-8K (4x32-MoE)",
            Self::LayerMajor8KFull => "LayerMajor-8K (Full-128)",
            Self::LayerMajor16K => "LayerMajor-16K (4x32-MoE)",
            Self::Wavefront4096 => "Wavefront-M4096 (3-Pass)",
        }
    }
}

/// Measured end-to-end prefill benchmark summary (450 W silicon).
#[derive(Debug, Clone)]
pub struct PrefillBenchResult {
    pub mode: PrefillPipelineMode,
    pub num_tokens: usize,
    pub elapsed_s: f64,
    pub tok_per_s: f64,
    pub max_preempt_ms: f64,
    pub engine_vram_gib: f64,
    pub device_used_gib: f64,
}

/// Precision mode for the LM head (`unembed` `[200058, 2304]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LmHeadPrecision {
    Bf16,
    Fp8,
    Mxfp8,
    Nvfp4,
}

/// Precision mode for dense attention projections (`wq, wk, wv, wo, gate_attn`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DensePrecision {
    Bf16,
    Fp8,
    Mxfp8,
    Nvfp4,
}

fn align256(n: usize) -> usize {
    (n + 255) & !255
}

fn bytes_as_u16(bytes: &[u8]) -> &[u16] {
    assert_eq!(bytes.len() % 2, 0);
    assert_eq!((bytes.as_ptr() as usize) % 2, 0);
    unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const u16, bytes.len() / 2) }
}

fn bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn bytes_to_u16_vec(bytes: &[u8]) -> Vec<u16> {
    assert_eq!(bytes.len() % 2, 0);
    bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn read_bf16_slice(store: &SafetensorsStore, name: &str) -> Result<Vec<u16>> {
    let raw = store.tensor_bytes(name).with_context(|| format!("missing {name}"))?;
    if (raw.as_ptr() as usize) % 2 == 0 {
        Ok(bytes_as_u16(raw).to_vec())
    } else {
        Ok(bytes_to_u16_vec(raw))
    }
}

fn upload_bf16(ctx: &CudaContext, store: &SafetensorsStore, name: &str) -> Result<DeviceBuffer<u16>> {
    let raw = store.tensor_bytes(name).with_context(|| format!("missing {name}"))?;
    if (raw.as_ptr() as usize) % 2 == 0 {
        Ok(ctx.alloc_from_slice(bytes_as_u16(raw))?)
    } else {
        Ok(ctx.alloc_from_slice(&bytes_to_u16_vec(raw))?)
    }
}

fn upload_f32(ctx: &CudaContext, store: &SafetensorsStore, name: &str) -> Result<DeviceBuffer<f32>> {
    let raw = store.tensor_bytes(name).with_context(|| format!("missing {name}"))?;
    Ok(ctx.alloc_from_slice(&bytes_to_f32_vec(raw))?)
}

fn upload_u8(ctx: &CudaContext, store: &SafetensorsStore, name: &str) -> Result<DeviceBuffer<u8>> {
    let raw = store.tensor_bytes(name).with_context(|| format!("missing {name}"))?;
    Ok(ctx.alloc_from_slice(raw)?)
}

fn upload_dense_matrix(
    ctx: &CudaContext,
    store: &SafetensorsStore,
    name: &str,
    rows: usize,
    cols: usize,
    prec: DensePrecision,
    l2_slab: Option<(&DeviceBuffer<u8>, &mut usize)>,
) -> Result<(DenseMatrix, usize)> {
    match prec {
        DensePrecision::Bf16 => {
            let buf = upload_bf16(ctx, store, name)?;
            let bytes = buf.byte_len();
            Ok((DenseMatrix::Bf16(buf), bytes))
        }
        DensePrecision::Fp8 => {
            let w_bf = read_bf16_slice(store, name)?;
            let q = quantize_bf16_matrix_to_rowfp8(&w_bf, rows, cols);
            let q_bytes = q.q_e4m3.len();
            let (q_e4m3, owned_q_bytes) = if let Some((slab, cursor)) = l2_slab {
                let off = (*cursor + 255) & !255;
                if off + q_bytes <= slab.byte_len() {
                    // SAFETY: `slab` is stored in `ModelWeights::_l2_persist_slab` which is declared
                    // after `ModelWeights::layers`, so all layer sub-views drop before `slab`.
                    // `cursor` advances monotonically so sub-ranges are strictly disjoint.
                    let sub = unsafe { ctx.sub_alloc_from_slice(slab, off, &q.q_e4m3)? };
                    *cursor = off + q_bytes;
                    (sub, 0usize)
                } else {
                    let buf = ctx.alloc_from_slice(&q.q_e4m3)?;
                    let b = buf.byte_len();
                    (buf, b)
                }
            } else {
                let buf = ctx.alloc_from_slice(&q.q_e4m3)?;
                let b = buf.byte_len();
                (buf, b)
            };
            let row_scales = ctx.alloc_from_slice(&q.row_scales)?;
            let tmap_b = DensePrefillTmaKernels::encode_matrix_tmap_u8(ctx, q_e4m3.device_ptr(), rows, cols)?;
            let bytes = owned_q_bytes + row_scales.byte_len();
            Ok((DenseMatrix::RowFp8 { q_e4m3, row_scales, tmap_b }, bytes))
        }
        DensePrecision::Mxfp8 => {
            let w_bf = read_bf16_slice(store, name)?;
            let q = quantize_bf16_matrix_to_mxfp8(&w_bf, rows, cols);
            let q_e4m3 = ctx.alloc_from_slice(&q.q_e4m3)?;
            let s_ue8m0 = ctx.alloc_from_slice(&q.s_ue8m0)?;
            let tmap_b = DensePrefillTmaKernels::encode_matrix_tmap_u8(ctx, q_e4m3.device_ptr(), rows, cols)?;
            let bytes = q_e4m3.byte_len() + s_ue8m0.byte_len();
            Ok((DenseMatrix::Mxfp8 { q_e4m3, s_ue8m0, tmap_b }, bytes))
        }
        DensePrecision::Nvfp4 => {
            let w_bf = read_bf16_slice(store, name)?;
            let q = quantize_bf16_matrix_to_nvfp4_4bit(&w_bf, rows, cols);
            let packed_q = ctx.alloc_from_slice(&q.packed_q)?;
            let bases = ctx.alloc_from_slice(&q.bases)?;
            let offsets_u32 = ctx.alloc_from_slice(&q.offsets_u32)?;
            let bytes = packed_q.byte_len() + bases.byte_len() + offsets_u32.byte_len();
            Ok((
                DenseMatrix::Nvfp4 {
                    packed_q,
                    bases,
                    offsets_u32,
                    global_scale: q.global_scale,
                },
                bytes,
            ))
        }
    }
}

/// Metadata returned when attaching a pre-merged LoRA attention bank (Milestone 3E).
#[derive(Debug, Clone)]
pub struct AdapterBankInfo {
    pub bank_id: usize,
    pub name: String,
    pub namespace_hash: u64,
    pub vram_bytes: usize,
    pub rank: usize,
    pub scale: f32,
    pub total_tensors: usize,
}

struct AttnBankLayer {
    wq: DenseMatrix,
    wk: DenseMatrix,
    wv: DenseMatrix,
    wo: DenseMatrix,
}

struct AdapterBank {
    info: AdapterBankInfo,
    layers: Vec<AttnBankLayer>, // 24 physical layers
}

fn load_merged_dense_matrix(
    ctx: &CudaContext,
    store: &SafetensorsStore,
    base_name: &str,
    pair: &LoraProjPair,
    scale: f32,
    prec: DensePrecision,
) -> Result<(DenseMatrix, usize)> {
    let base_bf16 = read_bf16_slice(store, base_name)?;
    let rows = pair.out_dim;
    let cols = pair.in_dim;
    match prec {
        DensePrecision::Bf16 => {
            let merged_bf = pair.merge_to_bf16(&base_bf16, scale);
            let buf = ctx.alloc_from_slice(&merged_bf)?;
            let bytes = buf.byte_len();
            Ok((DenseMatrix::Bf16(buf), bytes))
        }
        DensePrecision::Fp8 => {
            let q = pair.merge_to_rowfp8(&base_bf16, scale);
            let q_e4m3 = ctx.alloc_from_slice(&q.q_e4m3)?;
            let row_scales = ctx.alloc_from_slice(&q.row_scales)?;
            let tmap_b = DensePrefillTmaKernels::encode_matrix_tmap_u8(ctx, q_e4m3.device_ptr(), rows, cols)?;
            let bytes = q_e4m3.byte_len() + row_scales.byte_len();
            Ok((DenseMatrix::RowFp8 { q_e4m3, row_scales, tmap_b }, bytes))
        }
        DensePrecision::Mxfp8 => {
            let merged_bf = pair.merge_to_bf16(&base_bf16, scale);
            let q = quantize_bf16_matrix_to_mxfp8(&merged_bf, rows, cols);
            let q_e4m3 = ctx.alloc_from_slice(&q.q_e4m3)?;
            let s_ue8m0 = ctx.alloc_from_slice(&q.s_ue8m0)?;
            let tmap_b = DensePrefillTmaKernels::encode_matrix_tmap_u8(ctx, q_e4m3.device_ptr(), rows, cols)?;
            let bytes = q_e4m3.byte_len() + s_ue8m0.byte_len();
            Ok((DenseMatrix::Mxfp8 { q_e4m3, s_ue8m0, tmap_b }, bytes))
        }
        DensePrecision::Nvfp4 => {
            let merged_bf = pair.merge_to_bf16(&base_bf16, scale);
            let q = quantize_bf16_matrix_to_nvfp4_4bit(&merged_bf, rows, cols);
            let packed_q = ctx.alloc_from_slice(&q.packed_q)?;
            let bases = ctx.alloc_from_slice(&q.bases)?;
            let offsets_u32 = ctx.alloc_from_slice(&q.offsets_u32)?;
            let bytes = packed_q.byte_len() + bases.byte_len() + offsets_u32.byte_len();
            Ok((
                DenseMatrix::Nvfp4 {
                    packed_q,
                    bases,
                    offsets_u32,
                    global_scale: q.global_scale,
                },
                bytes,
            ))
        }
    }
}

enum UnembedWeights {
    Bf16(DeviceBuffer<u16>),
    RowFp8 {
        q_e4m3: DeviceBuffer<u8>,
        row_scales: DeviceBuffer<f32>,
    },
    Mxfp8 {
        q_e4m3: DeviceBuffer<u8>,
        s_ue8m0: DeviceBuffer<u8>,
    },
    Nvfp4 {
        packed_q: DeviceBuffer<u8>,
        bases: DeviceBuffer<u8>,
        offsets_u32: DeviceBuffer<u32>,
        global_scale: f32,
    },
}

enum DenseMatrix {
    Bf16(DeviceBuffer<u16>),
    RowFp8 {
        q_e4m3: DeviceBuffer<u8>,
        row_scales: DeviceBuffer<f32>,
        tmap_b: CUtensorMap,
    },
    Mxfp8 {
        q_e4m3: DeviceBuffer<u8>,
        s_ue8m0: DeviceBuffer<u8>,
        tmap_b: CUtensorMap,
    },
    Nvfp4 {
        packed_q: DeviceBuffer<u8>,
        bases: DeviceBuffer<u8>,
        offsets_u32: DeviceBuffer<u32>,
        global_scale: f32,
    },
}

struct ControllerRowFp8 {
    down_q: DeviceBuffer<u8>,
    down_s: DeviceBuffer<f32>,
    forget_q: DeviceBuffer<u8>,
    forget_s: DeviceBuffer<f32>,
    gain_q: DeviceBuffer<u8>,
    gain_s: DeviceBuffer<f32>,
}

struct ControllerWeights {
    down: DeviceBuffer<u16>,         // [64, 4608] (W<=16 decode path)
    down_m: DeviceBuffer<u16>,       // [64, 2304] (split msg half for prefill)
    down_h: Option<DeviceBuffer<u16>>, // [64, 2304] (Some for mlp; attn/k/v live stacked in CoreControllers)
    forget: DeviceBuffer<u16>,       // [2304, 64]
    gain: DeviceBuffer<u16>,         // [2304, 64]
    rowfp8: Option<ControllerRowFp8>,
}

struct CoreControllers {
    attn: ControllerWeights,
    k: ControllerWeights,
    v: ControllerWeights,
    mlp: ControllerWeights,
    attn_down_h_qkv: DeviceBuffer<u16>, // [192, 2304] stacked [attn.down_h; k.down_h; v.down_h]
}

enum KvSConvWeights {
    Static {
        k_w: DeviceBuffer<u16>, // [1024, 4]
        v_w: DeviceBuffer<u16>, // [1024, 4]
    },
    Dynamic {
        k_static: DeviceBuffer<u16>, // [4, 1024]
        k_proj: DeviceBuffer<u16>,   // [32, 2304]
        v_static: DeviceBuffer<u16>, // [4, 1024]
        v_proj: DeviceBuffer<u16>,   // [32, 2304]
    },
}

enum AttnNormWeights {
    Shared(DeviceBuffer<u16>),
    Separate {
        q: DeviceBuffer<u16>,
        k: DeviceBuffer<u16>,
        v: DeviceBuffer<u16>,
    },
}

enum ExpertWeights {
    Nvfp4 {
        w13_q: DeviceBuffer<u8>,
        w13_bases: DeviceBuffer<u8>,
        w13_offs: DeviceBuffer<u32>,
        w13_gs: DeviceBuffer<f32>,
        w2_q: DeviceBuffer<u8>,
        w2_bases: DeviceBuffer<u8>,
        w2_offs: DeviceBuffer<u32>,
        w2_gs: DeviceBuffer<f32>,
        tmap_w13: CUtensorMap,
        tmap_w2: CUtensorMap,
    },
    Mxfp8 {
        w13_q: DeviceBuffer<u8>,
        w13_s: DeviceBuffer<u8>,
        w2_q: DeviceBuffer<u8>,
        w2_s: DeviceBuffer<u8>,
        tmap_w13: CUtensorMap,
        tmap_w2: CUtensorMap,
    },
}

struct LayerWeights {
    is_global: bool,
    is_boundary: bool,
    attn_norm: AttnNormWeights,
    attn_sconv: DeviceBuffer<u16>,
    wq: DenseMatrix,
    wk: DenseMatrix,
    wv: DenseMatrix,
    wo: DenseMatrix,
    wr: DeviceBuffer<u16>,
    wr_rowfp8: Option<(DeviceBuffer<u8>, DeviceBuffer<f32>, CUtensorMap)>,
    gate_attn: DenseMatrix,
    sink_proj: DeviceBuffer<u16>,
    q_clip_scale: DeviceBuffer<u16>,
    rel_clip_scale: DeviceBuffer<u16>,
    rel_proj_t: DeviceBuffer<u16>,     // transposed [1024, 16] BF16
    rel_proj_t_f16: DeviceBuffer<u16>, // transposed [1024, 16] FP16 (32 KiB L1-pinned for zero-barrier FlashAttn)
    kv_sconv: KvSConvWeights,
    controllers: Option<CoreControllers>,
    mlp_norm: DeviceBuffer<u16>,
    mlp_sconv: DeviceBuffer<u16>,
    router_w: DeviceBuffer<u16>,
    router_bias: DeviceBuffer<f32>,
    experts: ExpertWeights,
}

enum EmbedStorage {
    Device(DeviceBuffer<u16>),
    MappedHost(MappedHostBuffer<u16>),
}

impl EmbedStorage {
    #[inline]
    fn device_ptr(&self) -> u64 {
        match self {
            Self::Device(b) => b.device_ptr(),
            Self::MappedHost(b) => b.device_ptr(),
        }
    }

    #[inline]
    fn vram_bytes(&self) -> usize {
        match self {
            Self::Device(b) => b.byte_len(),
            Self::MappedHost(_) => 0,
        }
    }

    #[inline]
    fn is_host_mapped(&self) -> bool {
        matches!(self, Self::MappedHost(_))
    }
}

struct ModelWeights {
    embed: EmbedStorage,
    embed_norm: DeviceBuffer<u16>,
    final_norm: DeviceBuffer<u16>,
    unembed: UnembedWeights,
    attn_queries: Vec<DeviceBuffer<f32>>,       // len 23: index L-1 for layer L=1..23
    mlp_queries: Vec<DeviceBuffer<f32>>,        // len 24
    output_query: DeviceBuffer<f32>,
    cross_pass_queries: Vec<DeviceBuffer<f32>>, // len 12, each [4, 2304] in (q, k, v, mlp) order
    layers: Vec<LayerWeights>,
    // Dropped AFTER `layers` (field drop order): contiguous <=56 MiB persisting L2 slab backing core routers + hot dense weights.
    _l2_persist_slab: Option<DeviceBuffer<u8>>,
    l2_persist_window: Option<(u64, usize)>,
}

struct VisitConvState {
    k_hist: DeviceBuffer<u16>,    // [3, 1024]
    v_hist: DeviceBuffer<u16>,    // [3, 1024]
    attn_hist: DeviceBuffer<u16>, // [3, 2304]
    mlp_hist: DeviceBuffer<u16>,  // [3, 2304]
}

struct GlobalKvVisit {
    k_pages: DeviceBuffer<u8>,  // [max_pages, 8, 64, 128]
    k_scales: DeviceBuffer<f32>,
    v_pages: DeviceBuffer<u8>,  // [max_pages, 8, 64, 128] (decode) or [max_pages, 8, 128, 64] (prefill colv)
    v_scales: DeviceBuffer<f32>,
    tmap_k: CUtensorMap,
    tmap_v_col: CUtensorMap,
}

struct SwaKvVisit {
    k_ring: DeviceBuffer<u8>,  // [8, ring_cap, 128] == [ring_pages, 8, 64, 128]
    k_scales: DeviceBuffer<f32>,
    v_ring: DeviceBuffer<u8>,  // [8, ring_cap, 128] == [ring_pages, 8, 128, 64]
    v_scales: DeviceBuffer<f32>,
    tmap_k: CUtensorMap,
    tmap_v_col: CUtensorMap,
}

/// Extra per-chunk persistent state for Wavefront-M4096 slots 1 and 2
/// (slot 0 reuses `ScratchArena`'s persistent buffers directly — zero wasted VRAM!).
struct WavefrontSlotBufs {
    h: DeviceBuffer<f32>,            // [M, H]
    block_states: DeviceBuffer<f32>, // [4, M, H]
    pre_loop_h: DeviceBuffer<f32>,   // [M, H]
    prev_block: DeviceBuffer<f32>,   // [M, H]
    prev_h: DeviceBuffer<f32>,       // [M, H]
    tok_ids: DeviceBuffer<u32>,      // [M]
    pos_ids: DeviceBuffer<i32>,      // [M]
    ancestors: DeviceBuffer<i32>,    // [M * 3]
}

impl WavefrontSlotBufs {
    fn allocate(ctx: &CudaContext, m: usize, h: usize) -> Result<(Self, usize)> {
        let h_buf = ctx.alloc::<f32>(m * h)?;
        let block_states = ctx.alloc::<f32>(4 * m * h)?;
        let pre_loop_h = ctx.alloc::<f32>(m * h)?;
        let prev_block = ctx.alloc::<f32>(m * h)?;
        let prev_h = ctx.alloc::<f32>(m * h)?;
        let tok_ids = ctx.alloc::<u32>(m)?;
        let pos_ids = ctx.alloc::<i32>(m)?;
        let ancestors = ctx.alloc::<i32>(m * 3)?;
        let bytes = h_buf.byte_len()
            + block_states.byte_len()
            + pre_loop_h.byte_len()
            + prev_block.byte_len()
            + prev_h.byte_len()
            + tok_ids.byte_len()
            + pos_ids.byte_len()
            + ancestors.byte_len();
        Ok((
            Self {
                h: h_buf,
                block_states,
                pre_loop_h,
                prev_block,
                prev_h,
                tok_ids,
                pos_ids,
                ancestors,
            },
            bytes,
        ))
    }
}

/// Aliased Scratch Arena (Phases 2 & 3C):
/// Persistent cross-stage state stays dedicated; mutually exclusive Attention+Dense+SWAWork,
/// TMA Grouped MoE (32-expert-batch subtiled or full-128), and Final Logits share ONE
/// contiguous 256-byte-aligned transient device arena!
struct ScratchArena {
    max_chunk: usize,
    max_eff: usize,
    moe_m_cap: usize,
    swa_work_pages: usize,

    // Persistent across layer stages
    h: DeviceBuffer<f32>,            // [max_chunk, H]
    residual: DeviceBuffer<f32>,     // [max_eff, H]
    block_states: DeviceBuffer<f32>, // [4, max_chunk, H]
    pre_loop_h: DeviceBuffer<f32>,   // [max_chunk, H]
    prev_block: DeviceBuffer<f32>,   // [max_chunk, H]
    prev_h: DeviceBuffer<f32>,       // [max_chunk, H]
    msgs: DeviceBuffer<u16>,         // [4, max_chunk, H] FP16 for prefill (t>16) / FP32 for decode (t<=16)
    xq: DeviceBuffer<u16>,           // [max_eff, H]
    topk_idx: DeviceBuffer<i32>,     // [max_eff, 8]
    topk_w: DeviceBuffer<f32>,       // [max_eff, 8]
    tok_ids: DeviceBuffer<u32>,      // [max_chunk]
    pos_ids: DeviceBuffer<i32>,      // [max_chunk]
    ancestors: DeviceBuffer<i32>,    // [max_chunk * 3]
    wf_extra: Option<[WavefrontSlotBufs; 2]>,

    // Single shared transient arena (Overlay A: Attn+Dense+SWAWork | Overlay B: TMA MoE | Overlay C: Logits)
    _arena: DeviceBuffer<u8>,
    arena_bytes: usize,
    persistent_bytes: usize,

    // Overlay A Base (live across attention stage; decode mg_tmp kept disjoint from QKV!)
    mg_tmp: u64,       // [3, 16, H] f32 (for Phase 2.5 decode W<=16)
    xk: u64,           // [max_eff, H] u16
    xv: u64,           // [max_eff, H] u16
    swa_work_k: u64,   // [swa_work_pages, 8, 64, 128] u8
    swa_work_ks: u64,  // [swa_work_pages, 8, 64] f32
    swa_work_v: u64,   // [swa_work_pages, 8, 128, 64] u8
    swa_work_tmap_k: Option<CUtensorMap>,
    swa_work_tmap_v_col: Option<CUtensorMap>,

    // Overlay A1 (AttnRes + MessageGate pre-norm; aliased with Overlay A2!)
    attn_res_out: u64,    // [3, max_chunk, H] f32
    mg_tmp_prefill: u64,  // [max_chunk, H] f32
    mg_norm_tmp: u64,     // [max_chunk, H] u16
    mg_row_sq: u64,       // [max_chunk, ceil(H / 128)] f32
    mg_z: u64,            // [max_chunk, 192] f32

    // Overlay A2 (Dense TMA + QKV + FlashAttn + SplitK; aliased with Overlay A1!)
    dense_aq: u64, // [align128(max_eff), 3072] u8
    dense_as: u64, // [align128(max_eff), 96] u8
    tmap_dense_a_2304: CUtensorMap,
    tmap_dense_a_3072: CUtensorMap,
    q: u64,           // [max_eff, 3072] u16
    k_raw: u64,       // [max_eff, 1024] u16
    k_conv: u64,      // [max_eff, 1024] u16
    v_raw: u64,       // [max_eff, 1024] u16
    v_conv: u64,      // [max_eff, 1024] u16
    dyn_w: u64,       // [max_eff, 32] f32
    dyn_w_v: u64,     // [max_eff, 32] f32
    r: u64,           // [max_eff, 384] u16
    sinks: u64,       // [max_eff, 24] f32
    attn_out: u64,    // [max_eff, 3072] u16
    gate_attn: u64,   // [max_eff, 3072] u16
    wo_out: u64,      // [max_eff, H] u16
    sc_out_attn: u64, // [max_eff, H] u16
    splitk_m: u64,    // [16, 24, 32] f32
    splitk_l: u64,    // [16, 24, 32] f32
    splitk_o: u64,    // [16, 24, 32, 128] f32

    // Overlay B: Phase 3A TMA Grouped MoE + Phase 1 Small-M Decode MoE (starts at arena base 0)
    moe_out: u64,           // [max_eff, H] u16
    sc_out_moe: u64,        // [max_eff, H] u16
    moe_router_logits: u64, // [max_eff, 128] f32
    moe_x_q: u64,           // [max_eff, H] u8
    moe_x_s: u64,           // [max_eff, H / 16] u8
    moe_x_gs: u64,          // [max_eff] f32
    moe_accum_f32: u64,     // [max_eff, H] f32 (for 4x32 subtiled scatter)
    moe_t2s: u64,           // [max_eff * 8] i32
    moe_st: u64,            // [moe_m_cap] i32
    moe_counts: u64,        // [128] i32
    moe_offsets: u64,       // [129] i32
    moe_cursors: u64,       // [128] i32
    moe_ends: u64,          // [128] i32
    moe_meta: u64,          // [8] i32
    moe_w13_tiles: u64,     // [max_tiles] TileDesc
    moe_w2_tiles: u64,      // [max_tiles] TileDesc
    moe_perm_q: u64,        // [moe_m_cap, H] u8
    moe_perm_s: u64,        // [moe_m_cap, H / 16] u8
    moe_perm_gs: u64,       // [moe_m_cap] f32
    moe_mid_q: u64,         // [moe_m_cap, inter] u8
    moe_mid_s: u64,         // [moe_m_cap, inter / 16] u8
    moe_w2_out: u64,        // [moe_m_cap, H] u16
    moe_mid: u64,           // aliased onto moe_w2_out (for t <= 8 / W<=16 decode)
    grp_f32: u64,           // aliased onto moe_perm_q (for W<=16 union w2 output; >= 16*8*H*4)
    tmap_moe_perm_nvfp4: CUtensorMap,
    tmap_moe_mid_nvfp4: CUtensorMap,
    tmap_moe_perm_nvfp4_bm16: CUtensorMap,
    tmap_moe_mid_nvfp4_bm16: CUtensorMap,
    tmap_moe_perm_nvfp4_bm32: CUtensorMap,
    tmap_moe_mid_nvfp4_bm32: CUtensorMap,
    tmap_moe_perm_mxfp8: CUtensorMap,
    tmap_moe_mid_mxfp8: CUtensorMap,
    tmap_moe_perm_mxfp8_bm16: CUtensorMap,
    tmap_moe_mid_mxfp8_bm16: CUtensorMap,
    tmap_moe_perm_mxfp8_bm32: CUtensorMap,
    tmap_moe_mid_mxfp8_bm32: CUtensorMap,

    // Overlay C: Final Logits (starts at arena base 0; covers up to 16 tokens * unpadded_vocab!)
    logits_f32: u64, // [16 * unpadded_vocab] f32
}

impl ScratchArena {
    #[allow(clippy::too_many_arguments)]
    fn allocate(
        ctx: &CudaContext,
        max_chunk: usize,
        ring_cap: usize,
        moe_subtile_batches: usize,
        wavefront_enabled: bool,
        h: usize,
        inter: usize,
        unpadded_vocab: usize,
    ) -> Result<Self> {
        let max_eff = if wavefront_enabled { max_chunk * 3 } else { max_chunk };
        let dense_m_cap = max_eff.div_ceil(128).max(1) * 128;
        let ring_pages = ring_cap / 64;
        // Worst-case logical 64-token page span across any unaligned `start_pos`:
        // `[start_pos - 1024, start_pos + max_chunk - 1]` spans at most `ceil((1024 + max_chunk)/64) + 1` pages.
        let max_swa_span_pages = (1024 + max_chunk).div_ceil(64) + 1;
        let swa_work_pages = if max_swa_span_pages > ring_pages {
            max_swa_span_pages
        } else {
            0
        };
        // Allocate worst-case M * 8 (+ 128*16 tile alignment slack) for ALL chunk sizes (incl. <= 16)
        // so adversarial 100%-skew routing NEVER overflows perm/mid/w2 scratch!
        let moe_m_cap = (max_eff * 8 + 128 * 16 + 256).div_ceil(128) * 128;
        // MXFP8 layers (L20..23) only ever run on max_chunk (postlude), never wavefront 3*max_chunk!
        let mxfp8_m_cap = (max_chunk * 8 + 128 * 16 + 256).div_ceil(128) * 128;
        let _ = moe_subtile_batches;
        let max_moe_tiles = (moe_m_cap / 128 + 128).max(320) * ((2 * inter) / 128);

        let h_buf = ctx.alloc::<f32>(max_chunk * h)?;
        let residual = ctx.alloc::<f32>(max_eff * h)?;
        let block_states = ctx.alloc::<f32>(4 * max_chunk * h)?;
        let pre_loop_h = ctx.alloc::<f32>(max_chunk * h)?;
        let prev_block = ctx.alloc::<f32>(max_chunk * h)?;
        let prev_h = ctx.alloc::<f32>(max_chunk * h)?;
        // Size for both prefill FP16 (`4 * max_chunk * h * 2 B`) and multi-stream RowFP8 FP32 (`4 * 256 * h * 4 B`).
        let msgs = ctx.alloc::<u16>((4 * max_chunk * h).max(4 * 256 * h * 2))?;
        let xq = ctx.alloc::<u16>(max_eff * h)?;
        let topk_idx = ctx.alloc::<i32>(max_eff * 8)?;
        let topk_w = ctx.alloc::<f32>(max_eff * 8)?;
        let tok_ids = ctx.alloc::<u32>(max_chunk)?;
        let pos_ids = ctx.alloc::<i32>(max_chunk)?;
        let ancestors = ctx.alloc::<i32>(max_chunk * 3)?;

        let mut persistent_bytes = h_buf.byte_len()
            + residual.byte_len()
            + block_states.byte_len()
            + pre_loop_h.byte_len()
            + prev_block.byte_len()
            + prev_h.byte_len()
            + msgs.byte_len()
            + xq.byte_len()
            + topk_idx.byte_len()
            + topk_w.byte_len()
            + tok_ids.byte_len()
            + pos_ids.byte_len()
            + ancestors.byte_len();

        let wf_extra = if wavefront_enabled {
            let (s1, b1) = WavefrontSlotBufs::allocate(ctx, max_chunk, h)?;
            let (s2, b2) = WavefrontSlotBufs::allocate(ctx, max_chunk, h)?;
            persistent_bytes += b1 + b2;
            Some([s1, s2])
        } else {
            None
        };

        // Overlay A Base (live across whole attention stage; mg_tmp for W<=16 decode stays disjoint!)
        let mut off_a_base = 0usize;
        let mut push_ab = |bytes: usize| -> usize {
            let cur = off_a_base;
            off_a_base += align256(bytes);
            cur
        };
        let o_mg_tmp = push_ab(3 * 32 * h * 4);
        let o_xk = push_ab(max_eff * h * 2);
        let o_xv = push_ab(max_eff * h * 2);
        let o_swa_work_k = push_ab(swa_work_pages * 8 * 64 * 128);
        let o_swa_work_ks = push_ab(swa_work_pages * 8 * 64 * 4);
        let o_swa_work_v = push_ab(swa_work_pages * 8 * 128 * 64);

        // Sub-Overlay A1 (AttnRes + MessageGate pre-norm)
        let mut off_a1 = off_a_base;
        let mut push_a1 = |bytes: usize| -> usize {
            let cur = off_a1;
            off_a1 += align256(bytes);
            cur
        };
        let o_attn_res_out = push_a1(3 * max_chunk * h * 4);
        let o_mg_tmp_prefill = push_a1((max_chunk * h * 2).max(3 * 512 * h * 4));
        let o_mg_norm_tmp = push_a1(max_chunk * h * 2);
        let o_mg_row_sq = push_a1(max_chunk * h.div_ceil(128) * 4);
        let o_mg_z = push_a1(max_chunk * 192 * 4);

        // Sub-Overlay A2 (Dense TMA + QKV + FlashAttn + SplitK) — aliases A1 for prefill!
        // For W <= 16 decode, keep attn_res_out disjoint from QKV/SplitK (tiny < 1.5 MiB) just in case.
        let mut off_a2 = if max_chunk <= 16 { off_a1 } else { off_a_base };
        let mut push_a2 = |bytes: usize| -> usize {
            let cur = off_a2;
            off_a2 += align256(bytes);
            cur
        };
        let o_dense_aq = push_a2(dense_m_cap * 3072);
        let o_dense_as = push_a2(dense_m_cap * (3072 / 32));
        let o_q = push_a2(max_eff * 3072 * 2);
        let o_k_raw = push_a2(max_eff * 1024 * 2);
        let o_k_conv = push_a2(max_eff * 1024 * 2);
        let o_v_raw = push_a2(max_eff * 1024 * 2);
        let o_v_conv = push_a2(max_eff * 1024 * 2);
        let o_dyn_w = push_a2(max_eff * 32 * 4);
        let o_dyn_w_v = push_a2(max_eff * 32 * 4);
        let o_r = push_a2(max_eff * 384 * 2);
        let o_sinks = push_a2(max_eff * 24 * 4);
        let o_attn_out = push_a2(max_eff * 3072 * 2);
        let o_gate_attn = push_a2(max_eff * 3072 * 2);
        let o_wo_out = push_a2(max_eff * h * 2);
        let o_sc_out_attn = push_a2(max_eff * h * 2);
        let o_splitk_m = push_a2(32 * 24 * 32 * 4);
        let o_splitk_l = push_a2(32 * 24 * 32 * 4);
        let o_splitk_o = push_a2(32 * 24 * 32 * 128 * 4);
        let off_a = off_a1.max(off_a2);

        // Overlay B: TMA Grouped MoE (starts at arena base 0)
        let mut off_b = 0usize;
        let mut push_b = |bytes: usize| -> usize {
            let cur = off_b;
            off_b += align256(bytes);
            cur
        };
        let o_moe_out = push_b(max_eff * h * 2);
        let o_sc_out_moe = push_b(max_eff * h * 2);
        let o_moe_router_logits = push_b(max_eff * 128 * 4);
        let o_moe_x_q = push_b(max_eff * h);
        let o_moe_x_s = push_b(max_eff * (h / 16));
        let o_moe_x_gs = push_b(max_eff * 4);
        let o_moe_accum_f32 = push_b(if moe_subtile_batches > 1 { max_eff * h * 4 } else { 256 });
        let o_moe_t2s = push_b(max_eff * 8 * 4);
        let o_moe_st = push_b(moe_m_cap * 4);
        let o_moe_counts = push_b(128 * 4);
        let o_moe_offsets = push_b(129 * 4);
        let o_moe_cursors = push_b(128 * 4);
        let o_moe_ends = push_b(128 * 4);
        let o_moe_meta = push_b(8 * 4);
        let o_moe_w13_tiles = push_b(max_moe_tiles * std::mem::size_of::<TileDesc>());
        let o_moe_w2_tiles = push_b(max_moe_tiles * std::mem::size_of::<TileDesc>());
        // moe_mid_{q,s} stay live across w13 -> w2 (and alias tiny W<=32 decode `moe_mid`).
        let moe_mid_q_bytes = (moe_m_cap * (inter / 2))
            .max(mxfp8_m_cap * inter)
            .max(32 * 8 * inter * 2);
        let o_moe_mid_q = push_b(moe_mid_q_bytes);
        let o_moe_mid_s = push_b(moe_m_cap * (inter / 16));
        // moe_perm_{q,s,gs} are 100% dead once w13 finishes, so moe_w2_out aliases directly onto them!
        // Saves ~165-240 MiB VRAM cleanly (also keeps W<=32 `grp_f32` disjoint from `moe_mid`)!
        let perm_q_bytes = (moe_m_cap * (h / 2))
            .max(mxfp8_m_cap * h)
            .max(32 * 8 * h * 4);
        let perm_total = align256(perm_q_bytes)
            + align256(moe_m_cap * (h / 16))
            + align256(moe_m_cap * 4);
        let w2_out_bytes = (moe_m_cap * h * 2).max(max_eff * 8 * inter * 2);
        let o_moe_perm_q = push_b(perm_total.max(w2_out_bytes));
        let o_moe_perm_s = o_moe_perm_q + align256(perm_q_bytes);
        let o_moe_perm_gs = o_moe_perm_s + align256(moe_m_cap * (h / 16));
        let o_moe_w2_out = o_moe_perm_q;

        // Overlay C: Final Logits (starts at arena base 0)
        let off_c = align256(16 * unpadded_vocab * 4);

        let arena_bytes = off_a.max(off_b).max(off_c);
        let arena = ctx.alloc::<u8>(arena_bytes)?;
        let base = arena.device_ptr();

        let dense_aq = base + o_dense_aq as u64;
        let tmap_dense_a_2304 = DensePrefillTmaKernels::encode_matrix_tmap_u8(ctx, dense_aq, dense_m_cap, h)?;
        let tmap_dense_a_3072 = DensePrefillTmaKernels::encode_matrix_tmap_u8(ctx, dense_aq, dense_m_cap, 3072)?;

        let moe_perm_q = base + o_moe_perm_q as u64;
        let moe_mid_q = base + o_moe_mid_q as u64;
        let tmap_moe_perm_nvfp4 = MoePrefillTmaKernels::encode_a_tmap_nvfp4(ctx, moe_perm_q, moe_m_cap, h / 2)?;
        let tmap_moe_mid_nvfp4 = MoePrefillTmaKernels::encode_a_tmap_nvfp4(ctx, moe_mid_q, moe_m_cap, inter / 2)?;
        let tmap_moe_perm_nvfp4_bm16 = MoePrefillTmaKernels::encode_a_tmap_nvfp4_bm(ctx, moe_perm_q, moe_m_cap, h / 2, 16)?;
        let tmap_moe_mid_nvfp4_bm16 = MoePrefillTmaKernels::encode_a_tmap_nvfp4_bm(ctx, moe_mid_q, moe_m_cap, inter / 2, 16)?;
        let tmap_moe_perm_nvfp4_bm32 = MoePrefillTmaKernels::encode_a_tmap_nvfp4_bm(ctx, moe_perm_q, moe_m_cap, h / 2, 32)?;
        let tmap_moe_mid_nvfp4_bm32 = MoePrefillTmaKernels::encode_a_tmap_nvfp4_bm(ctx, moe_mid_q, moe_m_cap, inter / 2, 32)?;
        let tmap_moe_perm_mxfp8 = MoePrefillTmaKernels::encode_a_tmap_mxfp8(ctx, moe_perm_q, mxfp8_m_cap, h)?;
        let tmap_moe_mid_mxfp8 = MoePrefillTmaKernels::encode_a_tmap_mxfp8(ctx, moe_mid_q, mxfp8_m_cap, inter)?;
        let tmap_moe_perm_mxfp8_bm16 = MoePrefillTmaKernels::encode_a_tmap_mxfp8_bm(ctx, moe_perm_q, mxfp8_m_cap, h, 16)?;
        let tmap_moe_mid_mxfp8_bm16 = MoePrefillTmaKernels::encode_a_tmap_mxfp8_bm(ctx, moe_mid_q, mxfp8_m_cap, inter, 16)?;
        let tmap_moe_perm_mxfp8_bm32 = MoePrefillTmaKernels::encode_a_tmap_mxfp8_bm(ctx, moe_perm_q, mxfp8_m_cap, h, 32)?;
        let tmap_moe_mid_mxfp8_bm32 = MoePrefillTmaKernels::encode_a_tmap_mxfp8_bm(ctx, moe_mid_q, mxfp8_m_cap, inter, 32)?;

        let swa_work_k = base + o_swa_work_k as u64;
        let swa_work_v = base + o_swa_work_v as u64;
        let (swa_work_tmap_k, swa_work_tmap_v_col) = if swa_work_pages > 0 {
            (
                Some(FlashAttnPrefillKernels::encode_k_tmap(ctx, swa_work_k, swa_work_pages)?),
                Some(FlashAttnPrefillKernels::encode_v_col_tmap(ctx, swa_work_v, swa_work_pages)?),
            )
        } else {
            (None, None)
        };

        Ok(Self {
            max_chunk,
            max_eff,
            moe_m_cap,
            swa_work_pages,
            h: h_buf,
            residual,
            block_states,
            pre_loop_h,
            prev_block,
            prev_h,
            msgs,
            xq,
            topk_idx,
            topk_w,
            tok_ids,
            pos_ids,
            ancestors,
            wf_extra,
            _arena: arena,
            arena_bytes,
            persistent_bytes,
            mg_tmp: base + o_mg_tmp as u64,
            xk: base + o_xk as u64,
            xv: base + o_xv as u64,
            swa_work_k,
            swa_work_ks: base + o_swa_work_ks as u64,
            swa_work_v,
            swa_work_tmap_k,
            swa_work_tmap_v_col,
            attn_res_out: base + o_attn_res_out as u64,
            mg_tmp_prefill: base + o_mg_tmp_prefill as u64,
            mg_norm_tmp: base + o_mg_norm_tmp as u64,
            mg_row_sq: base + o_mg_row_sq as u64,
            mg_z: base + o_mg_z as u64,
            dense_aq,
            dense_as: base + o_dense_as as u64,
            tmap_dense_a_2304,
            tmap_dense_a_3072,
            q: base + o_q as u64,
            k_raw: base + o_k_raw as u64,
            k_conv: base + o_k_conv as u64,
            v_raw: base + o_v_raw as u64,
            v_conv: base + o_v_conv as u64,
            dyn_w: base + o_dyn_w as u64,
            dyn_w_v: base + o_dyn_w_v as u64,
            r: base + o_r as u64,
            sinks: base + o_sinks as u64,
            attn_out: base + o_attn_out as u64,
            gate_attn: base + o_gate_attn as u64,
            wo_out: base + o_wo_out as u64,
            sc_out_attn: base + o_sc_out_attn as u64,
            splitk_m: base + o_splitk_m as u64,
            splitk_l: base + o_splitk_l as u64,
            splitk_o: base + o_splitk_o as u64,
            moe_out: base + o_moe_out as u64,
            sc_out_moe: base + o_sc_out_moe as u64,
            moe_router_logits: base + o_moe_router_logits as u64,
            moe_x_q: base + o_moe_x_q as u64,
            moe_x_s: base + o_moe_x_s as u64,
            moe_x_gs: base + o_moe_x_gs as u64,
            moe_accum_f32: base + o_moe_accum_f32 as u64,
            moe_t2s: base + o_moe_t2s as u64,
            moe_st: base + o_moe_st as u64,
            moe_counts: base + o_moe_counts as u64,
            moe_offsets: base + o_moe_offsets as u64,
            moe_cursors: base + o_moe_cursors as u64,
            moe_ends: base + o_moe_ends as u64,
            moe_meta: base + o_moe_meta as u64,
            moe_w13_tiles: base + o_moe_w13_tiles as u64,
            moe_w2_tiles: base + o_moe_w2_tiles as u64,
            moe_perm_q,
            moe_perm_s: base + o_moe_perm_s as u64,
            moe_perm_gs: base + o_moe_perm_gs as u64,
            moe_mid_q,
            moe_mid_s: base + o_moe_mid_s as u64,
            moe_w2_out: base + o_moe_w2_out as u64,
            moe_mid: moe_mid_q,
            grp_f32: moe_perm_q,
            tmap_moe_perm_nvfp4,
            tmap_moe_mid_nvfp4,
            tmap_moe_perm_nvfp4_bm16,
            tmap_moe_mid_nvfp4_bm16,
            tmap_moe_perm_nvfp4_bm32,
            tmap_moe_mid_nvfp4_bm32,
            tmap_moe_perm_mxfp8,
            tmap_moe_mid_mxfp8,
            tmap_moe_perm_mxfp8_bm16,
            tmap_moe_mid_mxfp8_bm16,
            tmap_moe_perm_mxfp8_bm32,
            tmap_moe_mid_mxfp8_bm32,
            logits_f32: base,
        })
    }
}

/// Device-resident Unified Token-Slot IR, StepControlBlock, GPU route buffers, and
/// pre-instantiated bucketed CUDA Graphs (`W in {1, 8, 12, 16}`).
struct DecodeFastState {
    ctrl: DeviceBuffer<StepControlBlock>,
    slots: DeviceBuffer<TokenSlotDesc>,
    moe_ue: DeviceBuffer<i32>,
    moe_eo: DeviceBuffer<i32>,
    moe_st: DeviceBuffer<i32>,
    moe_ss: DeviceBuffer<i32>,
    moe_t2s: DeviceBuffer<i32>,
    moe_nu: DeviceBuffer<i32>,
    router_logits: DeviceBuffer<f32>,
    mg_concat: DeviceBuffer<u16>,
    mg_z3: DeviceBuffer<f32>,
    mg_sum_sq: DeviceBuffer<u64>,
    argmax_pv: DeviceBuffer<f32>,
    argmax_pi: DeviceBuffer<u32>,
    graphs: HashMap<(usize, usize, usize, bool, usize), GuardedStepGraph>,
    // Phase 3D Transactional Speculative Decode & Tree Verification state
    sconv_tape_w16: DeviceBuffer<u16>,     // [48 * 16 * 6656] BF16 (9.75 MiB)
    hist_ptrs: DeviceBuffer<u64>,          // [192] device ptrs to committed [3, D] hists
    dflash_tap_w16: DeviceBuffer<u16>,     // [16 * 4 * 2304] BF16 (288 KiB)
    dflash_tap_gather: DeviceBuffer<u16>,  // [16 * 4 * 2304] BF16 (non-linear tree gather)
    accepted_slots: DeviceBuffer<i32>,     // [16]
    tree_mask: DeviceBuffer<u32>,          // [16]
    compact_src: DeviceBuffer<i32>,        // [16]
    compact_dst: DeviceBuffer<i32>,        // [16]
    batch_argmax_pv: DeviceBuffer<f32>,    // [16 * 32]
    batch_argmax_pi: DeviceBuffer<u32>,    // [16 * 32]
    batch_argmax_out: DeviceBuffer<u32>,   // [16]
    sample_ctrl: DeviceBuffer<SampleControlBlock>, // [1] (GPU Gumbel-Max / Leviathan params!)
    sample_pos_ids: DeviceBuffer<i32>,             // [16] (logical abs_pos per slot!)
    leviathan_descs: DeviceBuffer<LeviathanRowDesc>, // [256] (per-row sparse draft dists for Leviathan!)
    // Phase 5F 2-stage 32-CTA-per-row float4 vectorized nucleus sampler scratch (0.56 MiB total!)
    sample_part_max: DeviceBuffer<f32>,            // [64 * 32]
    sample_part_arg: DeviceBuffer<u32>,            // [64 * 32]
    sample_part_z: DeviceBuffer<f64>,              // [64 * 32]
    sample_part_cm: DeviceBuffer<f64>,             // [64 * 32]
    sample_row_cnt: DeviceBuffer<u32>,             // [64]
    sample_cand_l: DeviceBuffer<f32>,              // [64 * 1024]
    sample_cand_id: DeviceBuffer<u32>,             // [64 * 1024]
    // Phase 9A-2 Fused LM-Head per-128-row tile stats for single-stage tiled Gumbel/Leviathan (1.2 MiB total!)
    sample_tile_max: DeviceBuffer<f32>,            // [64 * 1600]
    sample_tile_arg: DeviceBuffer<u32>,            // [64 * 1600]
    sample_tile_z: DeviceBuffer<f64>,              // [64 * 1600] FP64 exact!
    // Phase 9B / 10 Exact BlockVerify & TreeBlockVerify per-row target-prob & shared nucleus cache ([32] x 192 B)
    block_verify_info: DeviceBuffer<u8>,           // [32 * 192]
    tree_bv_topo: DeviceBuffer<TreeBlockVerifyTopology>, // [1] (64 B)
    // Key: (w, g_splits, s_splits, tap_df, verify_mode: 0=logits|1=argmax|2=gumbel|3=leviathan|4=block_verify|5=tree_block_verify, is_tree, bank_id)
    spec_graphs: HashMap<(usize, usize, usize, bool, u8, bool, usize), GuardedStepGraph>,
    // Phase 6D Multi-Stream Continuous Batching (`C = 2..32`, `T <= 256`) metadata & graphs!
    ms_streams: DeviceBuffer<MsStreamDesc>,      // [32]
    ms_tokens: DeviceBuffer<MsTokenMeta>,        // [256]
    ms_scfg: DeviceBuffer<SampleControlBlock>,   // [32]
    ms_stream_ids: DeviceBuffer<i32>,            // [256]
    // Key: (total_t, c_cap, sub_tiles, bank_id, g_splits, tap_dflash, sample_mode: 0=argmax|1=gumbel|2=leviathan|3=prefill_only, bf16_moe_act)
    ms_graphs: HashMap<(usize, usize, usize, usize, usize, bool, u8, bool), GuardedStepGraph>,
    ms_graph_lru: std::collections::VecDeque<(usize, usize, usize, usize, usize, bool, u8, bool)>,
    last_verified_w: usize,
    /// Page-locked host staging buffers for sound, zero-UAF async H2D & D2H DMA!
    pinned_out_u32: PinnedHostBuffer<u32>,
    pinned_ms_streams: PinnedHostBuffer<MsStreamDesc>,
    pinned_ms_tokens: PinnedHostBuffer<MsTokenMeta>,
    pinned_ms_scfg: PinnedHostBuffer<SampleControlBlock>,
    pinned_ms_stream_ids: PinnedHostBuffer<i32>,
    pinned_leviathan_descs: PinnedHostBuffer<LeviathanRowDesc>,
    pinned_ms_toks: PinnedHostBuffer<u32>,
    pinned_ms_pos: PinnedHostBuffer<i32>,
    pinned_ms_anc: PinnedHostBuffer<i32>,
    pinned_ctrl: PinnedHostBuffer<StepControlBlock>,
    pinned_slots: PinnedHostBuffer<TokenSlotDesc>,
    pinned_tree_mask: PinnedHostBuffer<u32>,
    pinned_pos_ids: PinnedHostBuffer<i32>,
    pinned_scfg: PinnedHostBuffer<SampleControlBlock>,
    pinned_tree_bv_topo: PinnedHostBuffer<TreeBlockVerifyTopology>,
}

impl DecodeFastState {
    fn allocate(ctx: &CudaContext, hidden_size: usize, conv_states: &[VisitConvState]) -> Result<Self> {
        let mut hptrs = Vec::with_capacity(192);
        for cs in conv_states {
            hptrs.push(cs.attn_hist.device_ptr());
            hptrs.push(cs.k_hist.device_ptr());
            hptrs.push(cs.v_hist.device_ptr());
            hptrs.push(cs.mlp_hist.device_ptr());
        }
        Ok(Self {
            ctrl: ctx.alloc_zeroed::<StepControlBlock>(1)?,
            slots: ctx.alloc_zeroed::<TokenSlotDesc>(16)?,
            moe_ue: ctx.alloc_zeroed::<i32>(128)?,
            moe_eo: ctx.alloc_zeroed::<i32>(129)?,
            moe_st: ctx.alloc_zeroed::<i32>(256)?,
            moe_ss: ctx.alloc_zeroed::<i32>(256)?,
            moe_t2s: ctx.alloc_zeroed::<i32>(256)?,
            moe_nu: ctx.alloc_zeroed::<i32>(1)?,
            router_logits: ctx.alloc_zeroed::<f32>(9 * 32 * 128)?,
            mg_concat: ctx.alloc_zeroed::<u16>(4 * 512 * 2 * hidden_size)?,
            mg_z3: ctx.alloc_zeroed::<f32>(9 * 3 * 512 * 64)?,
            mg_sum_sq: ctx.alloc_zeroed::<u64>(128)?,
            argmax_pv: ctx.alloc_zeroed::<f32>(128)?,
            argmax_pi: ctx.alloc_zeroed::<u32>(128)?,
            graphs: HashMap::new(),
            sconv_tape_w16: ctx.alloc_zeroed::<u16>(48 * 16 * 6656)?,
            hist_ptrs: ctx.alloc_from_slice(&hptrs)?,
            dflash_tap_w16: ctx.alloc_zeroed::<u16>(16 * 4 * hidden_size)?,
            dflash_tap_gather: ctx.alloc_zeroed::<u16>(16 * 4 * hidden_size)?,
            accepted_slots: ctx.alloc_zeroed::<i32>(16)?,
            tree_mask: ctx.alloc_zeroed::<u32>(16)?,
            compact_src: ctx.alloc_zeroed::<i32>(16)?,
            compact_dst: ctx.alloc_zeroed::<i32>(16)?,
            batch_argmax_pv: ctx.alloc_zeroed::<f32>(32 * 32)?,
            batch_argmax_pi: ctx.alloc_zeroed::<u32>(32 * 32)?,
            batch_argmax_out: ctx.alloc_zeroed::<u32>(32)?,
            sample_ctrl: ctx.alloc_zeroed::<SampleControlBlock>(1)?,
            sample_pos_ids: ctx.alloc_zeroed::<i32>(32)?,
            leviathan_descs: ctx.alloc_zeroed::<LeviathanRowDesc>(512)?,
            sample_part_max: ctx.alloc_zeroed::<f32>(64 * 32)?,
            sample_part_arg: ctx.alloc_zeroed::<u32>(64 * 32)?,
            sample_part_z: ctx.alloc_zeroed::<f64>(64 * 32)?,
            sample_part_cm: ctx.alloc_zeroed::<f64>(64 * 32)?,
            sample_row_cnt: ctx.alloc_zeroed::<u32>(64)?,
            sample_cand_l: ctx.alloc_zeroed::<f32>(64 * 1024)?,
            sample_cand_id: ctx.alloc_zeroed::<u32>(64 * 1024)?,
            sample_tile_max: ctx.alloc_zeroed::<f32>(64 * 1600)?,
            sample_tile_arg: ctx.alloc_zeroed::<u32>(64 * 1600)?,
            sample_tile_z: ctx.alloc_zeroed::<f64>(64 * 1600)?,
            block_verify_info: ctx.alloc_zeroed::<u8>(32 * 192)?,
            tree_bv_topo: ctx.alloc_zeroed::<TreeBlockVerifyTopology>(1)?,
            spec_graphs: HashMap::new(),
            ms_streams: ctx.alloc_zeroed::<MsStreamDesc>(65)?,
            ms_tokens: ctx.alloc_zeroed::<MsTokenMeta>(512)?,
            ms_scfg: ctx.alloc_zeroed::<SampleControlBlock>(65)?,
            ms_stream_ids: ctx.alloc_zeroed::<i32>(512)?,
            ms_graphs: HashMap::new(),
            ms_graph_lru: std::collections::VecDeque::new(),
            last_verified_w: 0,
            pinned_out_u32: ctx.alloc_pinned_host_zeroed::<u32>(512)?,
            pinned_ms_streams: ctx.alloc_pinned_host_zeroed::<MsStreamDesc>(65)?,
            pinned_ms_tokens: ctx.alloc_pinned_host_zeroed::<MsTokenMeta>(512)?,
            pinned_ms_scfg: ctx.alloc_pinned_host_zeroed::<SampleControlBlock>(65)?,
            pinned_ms_stream_ids: ctx.alloc_pinned_host_zeroed::<i32>(512)?,
            pinned_leviathan_descs: ctx.alloc_pinned_host_zeroed::<LeviathanRowDesc>(512)?,
            pinned_ms_toks: ctx.alloc_pinned_host_zeroed::<u32>(512)?,
            pinned_ms_pos: ctx.alloc_pinned_host_zeroed::<i32>(512)?,
            pinned_ms_anc: ctx.alloc_pinned_host_zeroed::<i32>(512 * 3)?,
            pinned_ctrl: ctx.alloc_pinned_host_zeroed::<StepControlBlock>(1)?,
            pinned_slots: ctx.alloc_pinned_host_zeroed::<TokenSlotDesc>(16)?,
            pinned_tree_mask: ctx.alloc_pinned_host_zeroed::<u32>(16)?,
            pinned_pos_ids: ctx.alloc_pinned_host_zeroed::<i32>(16)?,
            pinned_scfg: ctx.alloc_pinned_host_zeroed::<SampleControlBlock>(1)?,
            pinned_tree_bv_topo: ctx.alloc_pinned_host_zeroed::<TreeBlockVerifyTopology>(1)?,
        })
    }
}

#[derive(Clone, Copy, Default)]
struct SpecExecMode {
    use_sconv_tape: bool,
    tap_dflash: bool,
    is_tree: bool,
}

#[derive(Clone, Copy)]
enum FastLmHeadMode {
    LogitsOnly,
    FusedArgmax { out_ids: u64 },
    FusedSampleStats { scfg: u64, stream_ids: u64 },
}

/// Lazy-allocated scratch for Ultra-Wide Copy-Spec (`W = 64..2048`):
/// - `sconv_ckpt_slab`: 33 checkpoints (`ckpt 0` = pre-sweep, `1..=32` = every 64 tok) across all 192 streams (`63.3 MiB`)
/// - `strip64_logits`: 64-row streamed LM-head logits (`48.8 MiB`, NEVER allocates `[2048, 200058]` = `1.6 GiB`!)
/// - `strip64_argmax_*`: 2-stage argmax outputs (`< 20 KiB`)
struct WideCopyScratch {
    sconv_ckpt_slab: DeviceBuffer<u16>, // [48 * 33 * 3 * 6656]
    strip64_logits: DeviceBuffer<f32>,  // [64 * unpadded_vocab]
    strip64_pv: DeviceBuffer<f32>,      // [64 * 32]
    strip64_pi: DeviceBuffer<u32>,      // [64 * 32]
    strip64_out: DeviceBuffer<u32>,     // [256] (batches up to 4x64 / 8x32 strips per sync!)
    max_ckpts: usize,
}

impl WideCopyScratch {
    fn new(ctx: &CudaContext, unpadded_vocab: usize) -> Result<Self> {
        const MAX_CKPTS: usize = 33; // 0 + 32 (covers up to W = 2048!)
        Ok(Self {
            sconv_ckpt_slab: ctx.alloc_zeroed::<u16>(48 * MAX_CKPTS * 3 * 6656)?,
            strip64_logits: ctx.alloc_zeroed::<f32>(64 * unpadded_vocab)?,
            strip64_pv: ctx.alloc_zeroed::<f32>(64 * 32)?,
            strip64_pi: ctx.alloc_zeroed::<u32>(64 * 32)?,
            strip64_out: ctx.alloc_zeroed::<u32>(512)?,
            max_ckpts: MAX_CKPTS,
        })
    }

    /// Byte pointer to checkpoint 1 (`ckpt_idx = 1`) for `(visit_idx, kind)` where
    /// `kind`: `0=attn(2304)`, `1=k(1024)`, `2=v(1024)`, `3=mlp(2304)`.
    fn ckpt1_ptr(&self, visit_idx: usize, kind: usize) -> u64 {
        let mc = self.max_ckpts;
        let d = if kind == 0 || kind == 3 { 2304 } else { 1024 };
        let kind_off = match kind {
            0 => 0,
            1 => mc * 3 * 2304,
            2 => mc * 3 * 3328,
            _ => mc * 3 * 4352,
        };
        let elem_off = visit_idx * (mc * 3 * 6656) + kind_off + 3 * d;
        self.sconv_ckpt_slab.device_ptr() + (elem_off * 2) as u64
    }
}

/// Complete 48-visit Inkling 2 Mini SM120a inference engine (Phases 1 & 2).
/// NOTE: `stream` and `ctx` are declared LAST so Rust Drop destroys all CUDA graphs,
/// buffers, and modules BEFORE releasing the primary CUDA context!
pub struct Inkling2Engine {
    model_dir: PathBuf,
    cfg: Inkling2Config,
    weights: ModelWeights,
    adapter_banks: Vec<AdapterBank>, // Bank 1..=N (Bank 0 = base `weights.layers`, 0 extra VRAM!)
    active_bank_id: usize,           // 0 = base (`inkling-2-mini`), 1 = first attached LoRA bank (`inkling-2-mini-pi`)
    lm_head_prec: LmHeadPrecision,
    dense_prec: DensePrecision,
    sconv_k: SConv4Kernels,
    loop_k: LoopOpsKernels,
    dense_k: DenseGemmKernels,
    dense_tma_k: DensePrefillTmaKernels,
    elem_k: ElementwiseKernels,
    moe_k: MoeKernels,
    moe_tma_k: MoePrefillTmaKernels,
    attn_k: AttentionKernels,
    flash_attn_k: FlashAttnPrefillKernels,
    fast_k: DecodeFastKernels,
    ms_k: MultiStreamKernels,
    dflash_k: DFlash2Kernels,
    // State across 48 visits
    conv_states: Vec<VisitConvState>, // len 48
    global_kv: Vec<GlobalKvVisit>,    // len 8
    swa_kv: Vec<SwaKvVisit>,          // len 40
    visit_to_global: [Option<usize>; 48],
    visit_to_swa: [Option<usize>; 48],
    page_table: DeviceBuffer<i32>,
    last_uploaded_pt: Vec<i32>,
    max_pages: usize,
    ring_cap: usize,
    moe_subtile_batches: usize,
    seq_len: usize,
    bf16_moe_act: bool,
    flash_attn_prefill: Option<FlashAttnPrecision>,
    engine_alloc_bytes: usize,
    scratch: ScratchArena,
    fast: DecodeFastState,
    dflash2: Option<DFlash2Drafter>,
    dflash_tap_prefill: Option<DeviceBuffer<u16>>,
    // 0=[4,22,40,v47], 1=[5,23,41,v47], 2=[5,23,41,out_ar], 3=[4,22,40,out_ar],
    // 4=[4,22,40,final_norm], 5=[ar@5,ar@23,ar@41,final_norm], 6=[ar@6,ar@24,ar@42,final_norm], 7=[ar@5,ar@23,ar@41,out_ar]
    dflash_tap_mode: u8,
    wide_copy: Option<WideCopyScratch>,
    wide_ckpt_active: bool,
    skip_prefill_dflash_taps: bool,
    /// Inline `sconv4` 3-row snapshot requests `(snap_t_in_chunk, dst_conv_buf_ptr)` captured during
    /// single-pass final prefill chunks (0 extra forward passes!).
    prefill_conv_snaps: Vec<(usize, u64)>,
    /// When `true`, `forward_chunk_internal` populates `dflash_tap_prefill` but defers `df.append_target_taps`
    /// into `deferred_dflash_tap` so token 0 streams before the `~4 ms` DFlash ring write!
    defer_dflash_tap_append: bool,
    deferred_dflash_tap: Option<(usize, usize, usize)>,
    fast_last_sample_cfg: Option<SampleConfig>,
    fast_last_sample_tok: u32,
    radix: Option<RadixRuntimeState>,
    vision: Option<VisionEncoder>,
    pending_vision_embeds: Option<(DeviceBuffer<u16>, Vec<i32>, bool)>,
    moe_sketch_u128: Option<Vec<u128>>,
    dead_tail_l23_enabled: bool,
    stream: CudaStream,
    ctx: CudaContext,
}

/// Precision mode for MoE routed expert layers (`L0..19` native NVFP4, `L20..23` native MXFP8).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertPrecision {
    /// Strict native checkpoint precision (`L0..19` NVFP4, `L20..23` MXFP8).
    Native,
    /// Opt-in `--profile turbo`: load-time 4-bit offset-scale NVFP4 across ALL 24 layers (`L0..23`).
    Nvfp4All,
}

impl Inkling2Engine {
    #[inline]
    fn l2_miss_prop() -> i32 {
        static MISS_STREAMING: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *MISS_STREAMING.get_or_init(|| {
            std::env::var("GENESIS_L2_MISS_STREAMING")
                .map(|v| v == "1")
                .unwrap_or(false)
        }) {
            crate::ffi::CU_ACCESS_PROPERTY_STREAMING
        } else {
            crate::ffi::CU_ACCESS_PROPERTY_NORMAL
        }
    }

    #[inline]
    fn create_capture_stream(&self) -> Result<CudaStream> {
        let s = self.ctx.create_stream()?;
        if let Some((base_ptr, num_bytes)) = self.weights.l2_persist_window {
            if let Err(e) = s.set_access_policy_window(
                base_ptr,
                num_bytes,
                1.0,
                crate::ffi::CU_ACCESS_PROPERTY_PERSISTING,
                Self::l2_miss_prop(),
            ) {
                tracing::warn!(error = %e, "Failed to apply persisting L2 access policy window on capture stream");
            }
        }
        Ok(s)
    }

    pub fn load(
        model_dir: impl AsRef<Path>,
        device_ordinal: i32,
        max_seq_len: usize,
        max_chunk: usize,
    ) -> Result<Self> {
        Self::load_with_options(
            model_dir,
            device_ordinal,
            max_seq_len,
            max_chunk,
            LmHeadPrecision::Bf16,
            DensePrecision::Bf16,
        )
    }

    pub fn load_with_options(
        model_dir: impl AsRef<Path>,
        device_ordinal: i32,
        max_seq_len: usize,
        max_chunk: usize,
        lm_head_prec: LmHeadPrecision,
        dense_prec: DensePrecision,
    ) -> Result<Self> {
        Self::load_with_full_options(
            model_dir,
            device_ordinal,
            max_seq_len,
            max_chunk,
            lm_head_prec,
            dense_prec,
            ExpertPrecision::Native,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_with_full_options(
        model_dir: impl AsRef<Path>,
        device_ordinal: i32,
        max_seq_len: usize,
        max_chunk: usize,
        lm_head_prec: LmHeadPrecision,
        dense_prec: DensePrecision,
        expert_prec: ExpertPrecision,
    ) -> Result<Self> {
        // Empirical 450 W Phase 3C winner: Full-128 (zero subtiling) up to max_chunk=8192 (19.73 GiB VRAM @ 128K).
        let moe_subtile_batches = if max_chunk > 8192 { 4 } else { 1 };
        Self::load_for_prefill_with_experts(
            model_dir,
            device_ordinal,
            max_seq_len,
            max_chunk,
            moe_subtile_batches,
            false,
            lm_head_prec,
            dense_prec,
            expert_prec,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_for_prefill(
        model_dir: impl AsRef<Path>,
        device_ordinal: i32,
        max_seq_len: usize,
        max_chunk: usize,
        moe_subtile_batches: usize,
        wavefront_enabled: bool,
        lm_head_prec: LmHeadPrecision,
        dense_prec: DensePrecision,
    ) -> Result<Self> {
        Self::load_for_prefill_with_experts(
            model_dir,
            device_ordinal,
            max_seq_len,
            max_chunk,
            moe_subtile_batches,
            wavefront_enabled,
            lm_head_prec,
            dense_prec,
            ExpertPrecision::Native,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_with_all_options(
        model_dir: impl AsRef<Path>,
        device_ordinal: i32,
        max_seq_len: usize,
        max_chunk: usize,
        lm_head_prec: LmHeadPrecision,
        dense_prec: DensePrecision,
        expert_prec: ExpertPrecision,
        host_embed: bool,
    ) -> Result<Self> {
        let moe_subtile_batches = if max_chunk > 8192 { 4 } else { 1 };
        Self::load_for_prefill_with_all_options(
            model_dir,
            device_ordinal,
            max_seq_len,
            max_chunk,
            moe_subtile_batches,
            false,
            lm_head_prec,
            dense_prec,
            expert_prec,
            host_embed,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_for_prefill_with_experts(
        model_dir: impl AsRef<Path>,
        device_ordinal: i32,
        max_seq_len: usize,
        max_chunk: usize,
        moe_subtile_batches: usize,
        wavefront_enabled: bool,
        lm_head_prec: LmHeadPrecision,
        dense_prec: DensePrecision,
        expert_prec: ExpertPrecision,
    ) -> Result<Self> {
        Self::load_for_prefill_with_all_options(
            model_dir,
            device_ordinal,
            max_seq_len,
            max_chunk,
            moe_subtile_batches,
            wavefront_enabled,
            lm_head_prec,
            dense_prec,
            expert_prec,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_for_prefill_with_all_options(
        model_dir: impl AsRef<Path>,
        device_ordinal: i32,
        max_seq_len: usize,
        max_chunk: usize,
        moe_subtile_batches: usize,
        wavefront_enabled: bool,
        lm_head_prec: LmHeadPrecision,
        dense_prec: DensePrecision,
        expert_prec: ExpertPrecision,
        host_embed: bool,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let ctx = CudaContext::new(device_ordinal)?;
        let stream = ctx.create_stream()?;
        let use_host_embed = host_embed
            || matches!(std::env::var("GENESIS_HOST_EMBED").as_deref(), Ok("1") | Ok("true"));

        let cfg = match CheckpointConfig::load_from_dir(&model_dir)? {
            CheckpointConfig::Inkling2Mini { config, .. } => *config,
            _ => bail!("expected Inkling 2 Mini checkpoint"),
        };
        // E7: Validate checkpoint tensor manifest (shapes, dtypes, 100% coverage) at engine load!
        let insp = genesis_core::inspect_checkpoint(&model_dir)
            .with_context(|| format!("checkpoint inspection failed for {}", model_dir.as_ref().display()))?;
        if !insp.is_clean() {
            bail!(
                "checkpoint validation failed for {}: {}",
                model_dir.as_ref().display(),
                insp
            );
        }
        let store = SafetensorsStore::open_from_dir(&model_dir)?;
        let tc = &cfg.text_config;
        let h = tc.hidden_size; // 2304
        let inter = tc.intermediate_size; // 1152
        let mut alloc_bytes = 0usize;

        // Load global tensors (optional zero-copy pinned DDR5 embed_tokens frees 883.4 MiB GDDR7!)
        let embed = if use_host_embed {
            let raw = store.tensor_bytes("model.llm.embed.weight")?;
            let bf16 = bytes_as_u16(raw);
            EmbedStorage::MappedHost(ctx.alloc_mapped_host_from_slice(bf16)?)
        } else {
            EmbedStorage::Device(upload_bf16(&ctx, &store, "model.llm.embed.weight")?)
        };
        let embed_norm = upload_bf16(&ctx, &store, "model.llm.embed_norm.weight")?;
        let final_norm = upload_bf16(&ctx, &store, "model.llm.norm.weight")?;
        alloc_bytes += embed.vram_bytes() + embed_norm.byte_len() + final_norm.byte_len();

        // Unembed (unpadded 200058 rows): BF16 or load-time 4-bit offset-scale NVFP4!
        let unembed_raw = store.tensor_bytes("model.llm.unembed.weight")?;
        let unembed_bf16 = &bytes_as_u16(unembed_raw)[..tc.unpadded_vocab_size * h];
        let unembed = match lm_head_prec {
            LmHeadPrecision::Bf16 => {
                let buf = ctx.alloc_from_slice(unembed_bf16)?;
                alloc_bytes += buf.byte_len();
                UnembedWeights::Bf16(buf)
            }
            LmHeadPrecision::Fp8 => {
                let q = quantize_bf16_matrix_to_rowfp8(unembed_bf16, tc.unpadded_vocab_size, h);
                let q_e4m3 = ctx.alloc_from_slice(&q.q_e4m3)?;
                let row_scales = ctx.alloc_from_slice(&q.row_scales)?;
                alloc_bytes += q_e4m3.byte_len() + row_scales.byte_len();
                UnembedWeights::RowFp8 { q_e4m3, row_scales }
            }
            LmHeadPrecision::Mxfp8 => {
                let q = quantize_bf16_matrix_to_mxfp8(unembed_bf16, tc.unpadded_vocab_size, h);
                let q_e4m3 = ctx.alloc_from_slice(&q.q_e4m3)?;
                let s_ue8m0 = ctx.alloc_from_slice(&q.s_ue8m0)?;
                alloc_bytes += q_e4m3.byte_len() + s_ue8m0.byte_len();
                UnembedWeights::Mxfp8 { q_e4m3, s_ue8m0 }
            }
            LmHeadPrecision::Nvfp4 => {
                let q = quantize_bf16_matrix_to_nvfp4_4bit(unembed_bf16, tc.unpadded_vocab_size, h);
                let packed_q = ctx.alloc_from_slice(&q.packed_q)?;
                let bases = ctx.alloc_from_slice(&q.bases)?;
                let offsets_u32 = ctx.alloc_from_slice(&q.offsets_u32)?;
                alloc_bytes += packed_q.byte_len() + bases.byte_len() + offsets_u32.byte_len();
                UnembedWeights::Nvfp4 {
                    packed_q,
                    bases,
                    offsets_u32,
                    global_scale: q.global_scale,
                }
            }
        };

        let mut attn_queries = Vec::with_capacity(tc.num_hidden_layers - 1);
        for i in 0..tc.num_hidden_layers - 1 {
            let b = upload_f32(&ctx, &store, &format!("model.llm.attn_res.attn_queries.{i}"))?;
            alloc_bytes += b.byte_len();
            attn_queries.push(b);
        }
        let mut mlp_queries = Vec::with_capacity(tc.num_hidden_layers);
        for i in 0..tc.num_hidden_layers {
            let b = upload_f32(&ctx, &store, &format!("model.llm.attn_res.mlp_queries.{i}"))?;
            alloc_bytes += b.byte_len();
            mlp_queries.push(b);
        }
        let output_query = upload_f32(&ctx, &store, "model.llm.attn_res.output_query")?;
        alloc_bytes += output_query.byte_len();

        let cp_qm = bytes_to_f32_vec(store.tensor_bytes("model.llm.middle_cycle_cross_pass_queries")?);
        let cp_kv = bytes_to_f32_vec(store.tensor_bytes("model.llm.middle_cycle_cross_pass_kv_queries")?);
        let core_len = tc.loop_config.core_end - tc.loop_config.core_start; // 12
        let mut cross_pass_queries = Vec::with_capacity(core_len);
        for ll in 0..core_len {
            let mut merged = Vec::with_capacity(4 * h);
            merged.extend_from_slice(&cp_qm[(2 * ll) * h..(2 * ll + 1) * h]);
            merged.extend_from_slice(&cp_kv[(2 * ll) * h..(2 * ll + 1) * h]);
            merged.extend_from_slice(&cp_kv[(2 * ll + 1) * h..(2 * ll + 2) * h]);
            merged.extend_from_slice(&cp_qm[(2 * ll + 1) * h..(2 * ll + 2) * h]);
            let b = ctx.alloc_from_slice(&merged)?;
            alloc_bytes += b.byte_len();
            cross_pass_queries.push(b);
        }

        // Wave 9C-4A: Opt-in Persisting L2 Hot Core Slab (`GENESIS_L2_PERSIST_MIB=8|24|54`, within RTX 5090's 60 MiB cap).
        // Default 0 keeps the full 96 MiB L2 available for W=1 experts and C=32/64 TMA tiles; setting 8 pins all 12 core
        // routers (6.75 MiB) and 24/54 additionally packs L6..L7 core dense RowFP8 weights with ZERO extra VRAM.
        let max_l2_persist = ctx.max_persisting_l2_cache_size().unwrap_or(0);
        let max_apw = ctx.max_access_policy_window_size().unwrap_or(0);
        let req_persist_mib: usize = std::env::var("GENESIS_L2_PERSIST_MIB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let router_slot_bytes = (tc.n_routed_experts * h * 2 + 255) & !255;
        let all_core_routers_bytes = core_len * router_slot_bytes;
        let l2_slab_cap = if matches!(dense_prec, DensePrecision::Fp8) && req_persist_mib > 0 && max_l2_persist > 0 {
            match req_persist_mib.checked_mul(1024 * 1024) {
                Some(req_bytes) => {
                    let cap = req_bytes
                        .min(max_l2_persist)
                        .min(if max_apw > 0 { max_apw } else { usize::MAX });
                    if cap >= all_core_routers_bytes { cap } else { 0 }
                }
                None => {
                    tracing::warn!(req_persist_mib, "GENESIS_L2_PERSIST_MIB overflowed byte conversion; disabling persisting L2 arena");
                    0
                }
            }
        } else {
            0
        };
        let l2_persist_slab = if l2_slab_cap > 0 {
            let slab = ctx.alloc::<u8>(l2_slab_cap)?;
            alloc_bytes += slab.byte_len();
            Some(slab)
        } else {
            None
        };
        let mut l2_dense_cursor = all_core_routers_bytes;

        // Load all 24 physical layers
        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        for l in 0..tc.num_hidden_layers {
            let p = format!("model.llm.layers.{l}");
            let is_global = tc.is_global_layer(l);
            let is_boundary = l % tc.n_layers_per_attn_res_block == 0;

            let attn_norm = if is_global {
                let q = upload_bf16(&ctx, &store, &format!("{p}.q_input_norm.weight"))?;
                let k = upload_bf16(&ctx, &store, &format!("{p}.k_input_norm.weight"))?;
                let v = upload_bf16(&ctx, &store, &format!("{p}.v_input_norm.weight"))?;
                alloc_bytes += q.byte_len() + k.byte_len() + v.byte_len();
                AttnNormWeights::Separate { q, k, v }
            } else {
                let b = upload_bf16(&ctx, &store, &format!("{p}.attn_norm.weight"))?;
                alloc_bytes += b.byte_len();
                AttnNormWeights::Shared(b)
            };

            let kv_sconv = if is_global {
                let k_static = upload_bf16(&ctx, &store, &format!("{p}.attn.k_sconv.static_w"))?;
                let k_proj = upload_bf16(&ctx, &store, &format!("{p}.attn.k_sconv.weight_proj"))?;
                let v_static = upload_bf16(&ctx, &store, &format!("{p}.attn.v_sconv.static_w"))?;
                let v_proj = upload_bf16(&ctx, &store, &format!("{p}.attn.v_sconv.weight_proj"))?;
                alloc_bytes += k_static.byte_len() + k_proj.byte_len() + v_static.byte_len() + v_proj.byte_len();
                KvSConvWeights::Dynamic { k_static, k_proj, v_static, v_proj }
            } else {
                let k_w = upload_bf16(&ctx, &store, &format!("{p}.attn.k_sconv.weight"))?;
                let v_w = upload_bf16(&ctx, &store, &format!("{p}.attn.v_sconv.weight"))?;
                alloc_bytes += k_w.byte_len() + v_w.byte_len();
                KvSConvWeights::Static { k_w, v_w }
            };

            let rp_raw = bytes_to_u16_vec(store.tensor_bytes(&format!("{p}.attn.rel_logits_proj.proj"))?);
            let mut rp_t = vec![0u16; tc.rel_extent * tc.d_rel];
            for m in 0..tc.d_rel {
                for d in 0..tc.rel_extent {
                    rp_t[d * tc.d_rel + m] = rp_raw[m * tc.rel_extent + d];
                }
            }
            let rel_proj_t = ctx.alloc_from_slice(&rp_t)?;
            let rp_t_f16: Vec<u16> = rp_t
                .iter()
                .map(|&b| half::f16::from_f32(half::bf16::from_bits(b).to_f32()).to_bits())
                .collect();
            let rel_proj_t_f16 = ctx.alloc_from_slice(&rp_t_f16)?;
            alloc_bytes += rel_proj_t.byte_len() + rel_proj_t_f16.byte_len();

            let controllers = if tc.is_core_layer(l) {
                let rank = tc.loop_config.gate_rank;
                let mut load_ctrl = |sub: &str, keep_down_h: bool| -> Result<(ControllerWeights, Vec<u16>)> {
                    let down_name = format!("{p}.controllers.{sub}.down_weight");
                    let forget_name = format!("{p}.controllers.{sub}.forget_weight");
                    let gain_name = format!("{p}.controllers.{sub}.gain_weight");
                    let down_host = read_bf16_slice(&store, &down_name)?;
                    let mut dh_vec = Vec::with_capacity(rank * h);
                    let mut dm_vec = Vec::with_capacity(rank * h);
                    for r in 0..rank {
                        let row = &down_host[r * 2 * h..(r + 1) * 2 * h];
                        dh_vec.extend_from_slice(&row[..h]);
                        dm_vec.extend_from_slice(&row[h..]);
                    }
                    let down = ctx.alloc_from_slice(&down_host)?;
                    let down_m = ctx.alloc_from_slice(&dm_vec)?;
                    let down_h = if keep_down_h {
                        let buf = ctx.alloc_from_slice(&dh_vec)?;
                        alloc_bytes += buf.byte_len();
                        Some(buf)
                    } else {
                        None
                    };
                    let forget = upload_bf16(&ctx, &store, &forget_name)?;
                    let gain = upload_bf16(&ctx, &store, &gain_name)?;
                    alloc_bytes += down.byte_len() + down_m.byte_len() + forget.byte_len() + gain.byte_len();
                    let rowfp8 = if matches!(dense_prec, DensePrecision::Fp8 | DensePrecision::Nvfp4) {
                        let dq = quantize_bf16_matrix_to_rowfp8(&down_host, rank, 2 * h);
                        let fq = quantize_bf16_matrix_to_rowfp8(&read_bf16_slice(&store, &forget_name)?, h, rank);
                        let gq = quantize_bf16_matrix_to_rowfp8(&read_bf16_slice(&store, &gain_name)?, h, rank);
                        let down_q = ctx.alloc_from_slice(&dq.q_e4m3)?;
                        let down_s = ctx.alloc_from_slice(&dq.row_scales)?;
                        let forget_q = ctx.alloc_from_slice(&fq.q_e4m3)?;
                        let forget_s = ctx.alloc_from_slice(&fq.row_scales)?;
                        let gain_q = ctx.alloc_from_slice(&gq.q_e4m3)?;
                        let gain_s = ctx.alloc_from_slice(&gq.row_scales)?;
                        alloc_bytes += down_q.byte_len() + down_s.byte_len()
                            + forget_q.byte_len() + forget_s.byte_len()
                            + gain_q.byte_len() + gain_s.byte_len();
                        Some(ControllerRowFp8 { down_q, down_s, forget_q, forget_s, gain_q, gain_s })
                    } else {
                        None
                    };
                    Ok((ControllerWeights { down, down_m, down_h, forget, gain, rowfp8 }, dh_vec))
                };
                let (attn, dh_a) = load_ctrl("attn", false)?;
                let (k, dh_k) = load_ctrl("k", false)?;
                let (v, dh_v) = load_ctrl("v", false)?;
                let (mlp, _) = load_ctrl("mlp", true)?;
                let mut qkv_dh = Vec::with_capacity(3 * rank * h);
                qkv_dh.extend_from_slice(&dh_a);
                qkv_dh.extend_from_slice(&dh_k);
                qkv_dh.extend_from_slice(&dh_v);
                let attn_down_h_qkv = ctx.alloc_from_slice(&qkv_dh)?;
                alloc_bytes += attn_down_h_qkv.byte_len();
                Some(CoreControllers { attn, k, v, mlp, attn_down_h_qkv })
            } else {
                None
            };

            let experts = if l < 20 {
                let mut w13_raw = store.tensor_bytes(&format!("{p}.mlp.experts.w13_weight"))?.to_vec();
                let w13_s_raw = store.tensor_bytes(&format!("{p}.mlp.experts.w13_weight_scale"))?;
                let (w13_p, _) = pack_nvfp4_scales_4bit(w13_s_raw, tc.n_routed_experts * 2 * inter, h / 16, "w13");
                compensate_clamped_nvfp4_nibbles(&mut w13_raw, w13_s_raw, &w13_p);
                let w13_amax = bytes_to_f32_vec(store.tensor_bytes(&format!("{p}.mlp.experts.w13_weight_amax"))?);
                let w13_den = bytes_to_f32_vec(store.tensor_bytes(&format!("{p}.mlp.experts.w13_weight_outer_scale_denominator"))?)[0];
                let w13_gs: Vec<f32> = w13_amax.iter().map(|&a| a / w13_den).collect();

                let mut w2_raw = store.tensor_bytes(&format!("{p}.mlp.experts.w2_weight"))?.to_vec();
                let w2_s_raw = store.tensor_bytes(&format!("{p}.mlp.experts.w2_weight_scale"))?;
                let (w2_p, _) = pack_nvfp4_scales_4bit(w2_s_raw, tc.n_routed_experts * h, inter / 16, "w2");
                compensate_clamped_nvfp4_nibbles(&mut w2_raw, w2_s_raw, &w2_p);
                let w2_amax = bytes_to_f32_vec(store.tensor_bytes(&format!("{p}.mlp.experts.w2_weight_amax"))?);
                let w2_den = bytes_to_f32_vec(store.tensor_bytes(&format!("{p}.mlp.experts.w2_weight_outer_scale_denominator"))?)[0];
                let w2_gs: Vec<f32> = w2_amax.iter().map(|&a| a / w2_den).collect();

                let w13_q = ctx.alloc_from_slice(&w13_raw)?;
                let w13_bases = ctx.alloc_from_slice(&w13_p.bases)?;
                let w13_offs = ctx.alloc_from_slice(&w13_p.offsets_u32)?;
                let w13_gs = ctx.alloc_from_slice(&w13_gs)?;
                let w2_q = ctx.alloc_from_slice(&w2_raw)?;
                let w2_bases = ctx.alloc_from_slice(&w2_p.bases)?;
                let w2_offs = ctx.alloc_from_slice(&w2_p.offsets_u32)?;
                let w2_gs = ctx.alloc_from_slice(&w2_gs)?;
                let tmap_w13 = MoePrefillTmaKernels::encode_b_tmap_nvfp4(
                    &ctx, w13_q.device_ptr(), tc.n_routed_experts, 2 * inter, h / 2, true,
                )?;
                let tmap_w2 = MoePrefillTmaKernels::encode_b_tmap_nvfp4(
                    &ctx, w2_q.device_ptr(), tc.n_routed_experts, h, inter / 2, false,
                )?;
                alloc_bytes += w13_q.byte_len() + w13_bases.byte_len() + w13_offs.byte_len() + w13_gs.byte_len()
                    + w2_q.byte_len() + w2_bases.byte_len() + w2_offs.byte_len() + w2_gs.byte_len();
                ExpertWeights::Nvfp4 {
                    w13_q, w13_bases, w13_offs, w13_gs, w2_q, w2_bases, w2_offs, w2_gs, tmap_w13, tmap_w2,
                }
            } else if expert_prec == ExpertPrecision::Nvfp4All {
                // Opt-in `--profile turbo`: re-quantize native MXFP8 layers L20..23 -> 4-bit offset-scale NVFP4!
                let w13_mxfp8_q = store.tensor_bytes(&format!("{p}.mlp.experts.w13_weight"))?;
                let w13_mxfp8_s = store.tensor_bytes(&format!("{p}.mlp.experts.w13_weight_scale"))?;
                let w13_nv = quantize_mxfp8_experts_to_nvfp4_4bit(
                    w13_mxfp8_q,
                    w13_mxfp8_s,
                    tc.n_routed_experts,
                    2 * inter,
                    h,
                );
                let w2_mxfp8_q = store.tensor_bytes(&format!("{p}.mlp.experts.w2_weight"))?;
                let w2_mxfp8_s = store.tensor_bytes(&format!("{p}.mlp.experts.w2_weight_scale"))?;
                let w2_nv = quantize_mxfp8_experts_to_nvfp4_4bit(
                    w2_mxfp8_q,
                    w2_mxfp8_s,
                    tc.n_routed_experts,
                    h,
                    inter,
                );
                let w13_q = ctx.alloc_from_slice(&w13_nv.packed_q)?;
                let w13_bases = ctx.alloc_from_slice(&w13_nv.bases)?;
                let w13_offs = ctx.alloc_from_slice(&w13_nv.offsets_u32)?;
                let w13_gs = ctx.alloc_from_slice(&w13_nv.global_scales)?;
                let w2_q = ctx.alloc_from_slice(&w2_nv.packed_q)?;
                let w2_bases = ctx.alloc_from_slice(&w2_nv.bases)?;
                let w2_offs = ctx.alloc_from_slice(&w2_nv.offsets_u32)?;
                let w2_gs = ctx.alloc_from_slice(&w2_nv.global_scales)?;
                let tmap_w13 = MoePrefillTmaKernels::encode_b_tmap_nvfp4(
                    &ctx, w13_q.device_ptr(), tc.n_routed_experts, 2 * inter, h / 2, true,
                )?;
                let tmap_w2 = MoePrefillTmaKernels::encode_b_tmap_nvfp4(
                    &ctx, w2_q.device_ptr(), tc.n_routed_experts, h, inter / 2, false,
                )?;
                alloc_bytes += w13_q.byte_len() + w13_bases.byte_len() + w13_offs.byte_len() + w13_gs.byte_len()
                    + w2_q.byte_len() + w2_bases.byte_len() + w2_offs.byte_len() + w2_gs.byte_len();
                ExpertWeights::Nvfp4 {
                    w13_q, w13_bases, w13_offs, w13_gs, w2_q, w2_bases, w2_offs, w2_gs, tmap_w13, tmap_w2,
                }
            } else {
                let w13_q = upload_u8(&ctx, &store, &format!("{p}.mlp.experts.w13_weight"))?;
                let w13_s = upload_u8(&ctx, &store, &format!("{p}.mlp.experts.w13_weight_scale"))?;
                let w2_q = upload_u8(&ctx, &store, &format!("{p}.mlp.experts.w2_weight"))?;
                let w2_s = upload_u8(&ctx, &store, &format!("{p}.mlp.experts.w2_weight_scale"))?;
                let tmap_w13 = MoePrefillTmaKernels::encode_b_tmap_mxfp8(
                    &ctx, w13_q.device_ptr(), tc.n_routed_experts, 2 * inter, h,
                )?;
                let tmap_w2 = MoePrefillTmaKernels::encode_b_tmap_mxfp8(
                    &ctx, w2_q.device_ptr(), tc.n_routed_experts, h, inter,
                )?;
                alloc_bytes += w13_q.byte_len() + w13_s.byte_len() + w2_q.byte_len() + w2_s.byte_len();
                ExpertWeights::Mxfp8 { w13_q, w13_s, w2_q, w2_s, tmap_w13, tmap_w2 }
            };

            let is_core = tc.is_core_layer(l);
            let (wq, bq) = upload_dense_matrix(
                &ctx, &store, &format!("{p}.attn.wq_du.weight"), 3072, h, dense_prec,
                if is_core { l2_persist_slab.as_ref().map(|s| (s, &mut l2_dense_cursor)) } else { None },
            )?;
            let (wk, bk) = upload_dense_matrix(
                &ctx, &store, &format!("{p}.attn.wk_dv.weight"), 1024, h, dense_prec,
                if is_core { l2_persist_slab.as_ref().map(|s| (s, &mut l2_dense_cursor)) } else { None },
            )?;
            let (wv, bv) = upload_dense_matrix(
                &ctx, &store, &format!("{p}.attn.wv_dv.weight"), 1024, h, dense_prec,
                if is_core { l2_persist_slab.as_ref().map(|s| (s, &mut l2_dense_cursor)) } else { None },
            )?;
            let (wo, bo) = upload_dense_matrix(
                &ctx, &store, &format!("{p}.attn.wo_ud.weight"), h, 3072, dense_prec,
                if is_core { l2_persist_slab.as_ref().map(|s| (s, &mut l2_dense_cursor)) } else { None },
            )?;
            let (gate_attn, bg) = upload_dense_matrix(
                &ctx, &store, &format!("{p}.attn.gate_attn.weight"), 3072, h, dense_prec,
                if is_core { l2_persist_slab.as_ref().map(|s| (s, &mut l2_dense_cursor)) } else { None },
            )?;
            alloc_bytes += bq + bk + bv + bo + bg;

            let attn_sconv = upload_bf16(&ctx, &store, &format!("{p}.attn_sconv.weight"))?;
            let wr_name = format!("{p}.attn.wr_du.weight");
            let wr = upload_bf16(&ctx, &store, &wr_name)?;
            let wr_rowfp8 = if matches!(dense_prec, DensePrecision::Fp8 | DensePrecision::Nvfp4) {
                let q = quantize_bf16_matrix_to_rowfp8(&read_bf16_slice(&store, &wr_name)?, 384, h);
                let q_buf = ctx.alloc_from_slice(&q.q_e4m3)?;
                let s_buf = ctx.alloc_from_slice(&q.row_scales)?;
                let tmap_b = DensePrefillTmaKernels::encode_matrix_tmap_u8(&ctx, q_buf.device_ptr(), 384, h)?;
                alloc_bytes += q_buf.byte_len() + s_buf.byte_len();
                Some((q_buf, s_buf, tmap_b))
            } else {
                None
            };
            let sink_proj = upload_bf16(&ctx, &store, &format!("{p}.attn.attn_sink_proj.weight"))?;
            let q_clip_scale = upload_bf16(&ctx, &store, &format!("{p}.attn.q_l2_clip.scale"))?;
            let rel_clip_scale = upload_bf16(&ctx, &store, &format!("{p}.attn.rel_l2_clip.scale"))?;
            let mlp_norm = upload_bf16(&ctx, &store, &format!("{p}.mlp_norm.weight"))?;
            let mlp_sconv = upload_bf16(&ctx, &store, &format!("{p}.mlp_sconv.weight"))?;
            let (router_w, router_owned_bytes) = if is_core {
                if let Some(ref slab) = l2_persist_slab {
                    let ll = l - tc.loop_config.core_start;
                    let rw_host = read_bf16_slice(&store, &format!("{p}.mlp.gate.weight"))?;
                    // SAFETY: `slab` (`ModelWeights::_l2_persist_slab`) is declared after `layers` and
                    // outlives `router_w`; each core layer `ll` occupies a disjoint `router_slot_bytes` slot.
                    (unsafe { ctx.sub_alloc_from_slice(slab, ll * router_slot_bytes, &rw_host)? }, 0usize)
                } else {
                    let buf = upload_bf16(&ctx, &store, &format!("{p}.mlp.gate.weight"))?;
                    let b = buf.byte_len();
                    (buf, b)
                }
            } else {
                let buf = upload_bf16(&ctx, &store, &format!("{p}.mlp.gate.weight"))?;
                let b = buf.byte_len();
                (buf, b)
            };
            let router_bias = upload_f32(&ctx, &store, &format!("{p}.mlp.gate.bias"))?;
            alloc_bytes += attn_sconv.byte_len() + wr.byte_len() + sink_proj.byte_len()
                + q_clip_scale.byte_len() + rel_clip_scale.byte_len() + mlp_norm.byte_len()
                + mlp_sconv.byte_len() + router_owned_bytes + router_bias.byte_len();

            layers.push(LayerWeights {
                is_global,
                is_boundary,
                attn_norm,
                attn_sconv,
                wq,
                wk,
                wv,
                wo,
                wr,
                wr_rowfp8,
                gate_attn,
                sink_proj,
                q_clip_scale,
                rel_clip_scale,
                rel_proj_t,
                rel_proj_t_f16,
                kv_sconv,
                controllers,
                mlp_norm,
                mlp_sconv,
                router_w,
                router_bias,
                experts,
            });
        }

        let l2_persist_window = if let Some(ref slab) = l2_persist_slab {
            let win_bytes = l2_dense_cursor.min(slab.byte_len());
            if win_bytes > 0 {
                // Clamp set-aside to hardware cap (>= win_bytes) so hitRatio=1.0 never self-evicts,
                // while leaving the rest of the 96 MiB L2 free for normal activations/KV/experts!
                let set_aside = win_bytes
                    .checked_add((1 << 20) - 1)
                    .map(|v| v & !((1 << 20) - 1))
                    .unwrap_or(max_l2_persist)
                    .min(max_l2_persist);
                let miss_prop = Self::l2_miss_prop();
                match ctx.set_persisting_l2_cache_size(set_aside) {
                    Ok(()) => match stream.set_access_policy_window(
                        slab.device_ptr(),
                        win_bytes,
                        1.0,
                        crate::ffi::CU_ACCESS_PROPERTY_PERSISTING,
                        miss_prop,
                    ) {
                        Ok(()) => {
                            tracing::info!(
                                win_mib = format_args!("{:.2}", win_bytes as f64 / (1024.0 * 1024.0)),
                                cap_mib = format_args!("{:.2}", max_l2_persist as f64 / (1024.0 * 1024.0)),
                                miss_streaming = (miss_prop == crate::ffi::CU_ACCESS_PROPERTY_STREAMING),
                                "Pinned core hot weights in persisting L2 arena"
                            );
                            Some((slab.device_ptr(), win_bytes))
                        }
                        Err(e) => {
                            tracing::warn!(error = %e, "cuStreamSetAttribute(ACCESS_POLICY_WINDOW) failed; resetting persisting L2 limit to 0");
                            let _ = ctx.set_persisting_l2_cache_size(0);
                            None
                        }
                    },
                    Err(e) => {
                        tracing::warn!(error = %e, set_aside, "cuCtxSetLimit(PERSISTING_L2_CACHE_SIZE) failed; persisting L2 disabled");
                        None
                    }
                }
            } else {
                None
            }
        } else {
            None
        };

        let weights = ModelWeights {
            embed,
            embed_norm,
            final_norm,
            unembed,
            attn_queries,
            mlp_queries,
            output_query,
            cross_pass_queries,
            layers,
            _l2_persist_slab: l2_persist_slab,
            l2_persist_window,
        };

        // Load all SM120a CUDA kernel modules
        let sconv_k = SConv4Kernels::load(&ctx)?;
        let loop_k = LoopOpsKernels::load(&ctx)?;
        let dense_k = DenseGemmKernels::load(&ctx)?;
        let dense_tma_k = DensePrefillTmaKernels::load(&ctx)?;
        let elem_k = ElementwiseKernels::load(&ctx)?;
        let moe_k = MoeKernels::load(&ctx)?;
        let moe_tma_k = MoePrefillTmaKernels::load(&ctx)?;
        let attn_k = AttentionKernels::load(&ctx)?;
        let flash_attn_k = FlashAttnPrefillKernels::load(&ctx)?;
        let fast_k = DecodeFastKernels::load(&ctx)?;
        let ms_k = MultiStreamKernels::load(&ctx)?;
        let dflash_k = DFlash2Kernels::load(&ctx)?;

        // Map 48 logical visits -> global (8) vs swa (40)
        let mut visit_to_global = [None; 48];
        let mut visit_to_swa = [None; 48];
        let mut g_idx = 0usize;
        let mut s_idx = 0usize;
        let visit_phys_layer = |v: usize| -> usize {
            if v < 6 {
                v
            } else if v < 42 {
                6 + ((v - 6) % 12)
            } else {
                18 + (v - 42)
            }
        };
        for v in 0..48 {
            let l = visit_phys_layer(v);
            if tc.is_global_layer(l) {
                visit_to_global[v] = Some(g_idx);
                g_idx += 1;
            } else {
                visit_to_swa[v] = Some(s_idx);
                s_idx += 1;
            }
        }
        assert_eq!(g_idx, 8);
        assert_eq!(s_idx, 40);

        let mut conv_states = Vec::with_capacity(48);
        for _ in 0..48 {
            let cs = VisitConvState {
                k_hist: ctx.alloc::<u16>(3 * 1024)?,
                v_hist: ctx.alloc::<u16>(3 * 1024)?,
                attn_hist: ctx.alloc::<u16>(3 * h)?,
                mlp_hist: ctx.alloc::<u16>(3 * h)?,
            };
            alloc_bytes += cs.k_hist.byte_len() + cs.v_hist.byte_len() + cs.attn_hist.byte_len() + cs.mlp_hist.byte_len();
            conv_states.push(cs);
        }

        // +2 page slack guarantees speculative verify overshoot never indexes past page_table/KV pool!
        let max_pages = max_seq_len.div_ceil(64).max(1) + 2;
        let pt_host: Vec<i32> = (0..max_pages as i32).collect();
        let page_table = ctx.alloc_from_slice(&pt_host)?;
        alloc_bytes += page_table.byte_len();

        let mut global_kv = Vec::with_capacity(8);
        for _ in 0..8 {
            let k_pages = ctx.alloc_zeroed::<u8>(max_pages * 8 * 64 * 128)?;
            let k_scales = ctx.alloc_zeroed::<f32>(max_pages * 8 * 64)?;
            let v_pages = ctx.alloc_zeroed::<u8>(max_pages * 8 * 64 * 128)?;
            let v_scales = ctx.alloc_zeroed::<f32>(max_pages * 8 * 64)?;
            let tmap_k = FlashAttnPrefillKernels::encode_k_tmap(&ctx, k_pages.device_ptr(), max_pages)?;
            let tmap_v_col = FlashAttnPrefillKernels::encode_v_col_tmap(&ctx, v_pages.device_ptr(), max_pages)?;
            let gkv = GlobalKvVisit {
                k_pages,
                k_scales,
                v_pages,
                v_scales,
                tmap_k,
                tmap_v_col,
            };
            alloc_bytes += gkv.k_pages.byte_len() + gkv.k_scales.byte_len() + gkv.v_pages.byte_len() + gkv.v_scales.byte_len();
            global_kv.push(gkv);
        }

        // Persistent SWA rings are fixed at 4096 tokens (64 pages = 346 MiB across 40 visits)
        // so Ultra-Wide Copy-Spec W=2048 ALWAYS has O(1) rollback without evicting SWA-1024 context!
        let ring_pages = 64usize;
        let ring_cap = ring_pages * 64;
        let mut swa_kv = Vec::with_capacity(40);
        for _ in 0..40 {
            let k_ring = ctx.alloc_zeroed::<u8>(8 * ring_cap * 128)?;
            let k_scales = ctx.alloc_zeroed::<f32>(8 * ring_cap)?;
            let v_ring = ctx.alloc_zeroed::<u8>(8 * ring_cap * 128)?;
            let v_scales = ctx.alloc_zeroed::<f32>(8 * ring_cap)?;
            let tmap_k = FlashAttnPrefillKernels::encode_k_tmap(&ctx, k_ring.device_ptr(), ring_pages)?;
            let tmap_v_col = FlashAttnPrefillKernels::encode_v_col_tmap(&ctx, v_ring.device_ptr(), ring_pages)?;
            let skv = SwaKvVisit {
                k_ring,
                k_scales,
                v_ring,
                v_scales,
                tmap_k,
                tmap_v_col,
            };
            alloc_bytes += skv.k_ring.byte_len() + skv.k_scales.byte_len() + skv.v_ring.byte_len() + skv.v_scales.byte_len();
            swa_kv.push(skv);
        }

        let scratch = ScratchArena::allocate(
            &ctx,
            max_chunk,
            ring_cap,
            moe_subtile_batches,
            wavefront_enabled,
            h,
            inter,
            tc.unpadded_vocab_size,
        )?;
        alloc_bytes += scratch.persistent_bytes + scratch.arena_bytes;
        let fast = DecodeFastState::allocate(&ctx, h, &conv_states)?;
        alloc_bytes += fast.sconv_tape_w16.byte_len()
            + fast.dflash_tap_w16.byte_len()
            + fast.dflash_tap_gather.byte_len()
            + fast.sample_tile_max.byte_len()
            + fast.sample_tile_arg.byte_len()
            + fast.sample_tile_z.byte_len()
            + fast.block_verify_info.byte_len();

        let mut engine = Self {
            model_dir: model_dir.as_ref().to_path_buf(),
            ctx,
            stream,
            cfg,
            weights,
            adapter_banks: Vec::new(),
            active_bank_id: 0,
            lm_head_prec,
            dense_prec,
            sconv_k,
            loop_k,
            dense_k,
            dense_tma_k,
            elem_k,
            moe_k,
            moe_tma_k,
            attn_k,
            flash_attn_k,
            fast_k,
            ms_k,
            dflash_k,
            conv_states,
            global_kv,
            swa_kv,
            visit_to_global,
            visit_to_swa,
            page_table,
            last_uploaded_pt: pt_host,
            max_pages,
            ring_cap,
            moe_subtile_batches,
            seq_len: 0,
            bf16_moe_act: false,
            flash_attn_prefill: Some(FlashAttnPrecision::Mxfp8),
            engine_alloc_bytes: alloc_bytes,
            scratch,
            fast,
            dflash2: None,
            dflash_tap_prefill: None,
            dflash_tap_mode: 4, // empirically verified [h@4, h@22, h@40, final_norm] (tau=5.94!)
            wide_copy: None,
            wide_ckpt_active: false,
            skip_prefill_dflash_taps: false,
            prefill_conv_snaps: Vec::new(),
            defer_dflash_tap_append: false,
            deferred_dflash_tap: None,
            fast_last_sample_cfg: None,
            fast_last_sample_tok: 0,
            radix: None,
            vision: None,
            pending_vision_embeds: None,
            moe_sketch_u128: None,
            dead_tail_l23_enabled: std::env::var("GENESIS_DISABLE_DEAD_TAIL_L23").as_deref() != Ok("1"),
        };
        engine.reset_state()?;
        let (eng_gib, dev_used_gib, dev_tot_gib) = engine.vram_stats()?;
        tracing::info!(
            elapsed_s = format_args!("{:.2}", t0.elapsed().as_secs_f64()),
            lm_head = ?lm_head_prec,
            dense = ?dense_prec,
            embed = if engine.weights.embed.is_host_mapped() { "host-pinned" } else { "vram" },
            max_seq = max_pages * 64,
            ring_cap,
            aliased_arena_mib = format_args!("{:.1}", engine.scratch.arena_bytes as f64 / (1024.0 * 1024.0)),
            eng_gib = format_args!("{:.2}", eng_gib),
            dev_used_gib = format_args!("{:.2}", dev_used_gib),
            dev_tot_gib = format_args!("{:.2}", dev_tot_gib),
            "Inkling2Engine loaded"
        );
        Ok(engine)
    }

    /// Record a lightweight GPU event (`CU_EVENT_DISABLE_TIMING`) on the engine's primary stream.
    /// Used by the server scheduler's epoch quarantine queue so Radix KV pages & slot refcounts
    /// are NEVER released until `cuEventQuery(ev) == CUDA_SUCCESS`.
    pub fn record_step_done_event(&self) -> Result<crate::context::CudaEvent> {
        let ev = crate::context::CudaEvent::create_fast(&self.ctx)?;
        ev.record(&self.stream)?;
        Ok(ev)
    }

    /// Synchronize the engine's primary CUDA stream.
    pub fn sync_stream(&self) -> Result<()> {
        Ok(self.stream.synchronize()?)
    }

    /// Query the active SM120 CUDA device properties (SM count, VRAM, compute capability).
    pub fn device_info(&self) -> Result<crate::context::DeviceInfo> {
        Ok(self.ctx.device_info()?)
    }

    pub fn vram_stats(&self) -> Result<(f64, f64, f64)> {
        let info = self.ctx.device_info()?;
        let gib = 1024.0 * 1024.0 * 1024.0;
        Ok((
            self.engine_alloc_bytes as f64 / gib,
            (info.total_vram_bytes - info.free_vram_bytes) as f64 / gib,
            info.total_vram_bytes as f64 / gib,
        ))
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn lm_head_precision(&self) -> LmHeadPrecision {
        self.lm_head_prec
    }

    pub fn dense_precision(&self) -> DensePrecision {
        self.dense_prec
    }

    pub fn set_bf16_moe_act(&mut self, enabled: bool) {
        if self.bf16_moe_act != enabled {
            self.bf16_moe_act = enabled;
            self.fast.ms_graphs.clear();
        self.fast.ms_graph_lru.clear();
        }
    }

    pub fn set_flash_attn_prefill(&mut self, prec: Option<FlashAttnPrecision>) {
        self.flash_attn_prefill = prec;
    }

    pub fn reset_state(&mut self) -> Result<()> {
        for cs in &self.conv_states {
            self.ctx.memset_zero_async(&self.stream, cs.k_hist.device_ptr(), cs.k_hist.byte_len())?;
            self.ctx.memset_zero_async(&self.stream, cs.v_hist.device_ptr(), cs.v_hist.byte_len())?;
            self.ctx.memset_zero_async(&self.stream, cs.attn_hist.device_ptr(), cs.attn_hist.byte_len())?;
            self.ctx.memset_zero_async(&self.stream, cs.mlp_hist.device_ptr(), cs.mlp_hist.byte_len())?;
        }
        self.ctx.memset_zero_async(&self.stream, self.scratch.block_states.device_ptr(), self.scratch.block_states.byte_len())?;
        self.last_uploaded_pt.clear();
        if let Some(ref wf) = self.scratch.wf_extra {
            for slot in wf {
                self.ctx.memset_zero_async(&self.stream, slot.block_states.device_ptr(), slot.block_states.byte_len())?;
            }
        }
        self.ctx.memset_zero_async(&self.stream, self.scratch._arena.device_ptr(), self.scratch._arena.byte_len())?;
        self.ctx.memset_zero_async(&self.stream, self.scratch.msgs.device_ptr(), self.scratch.msgs.byte_len())?;
        self.ctx.memset_zero_async(&self.stream, self.fast.mg_sum_sq.device_ptr(), self.fast.mg_sum_sq.byte_len())?;
        self.stream.synchronize()?;
        self.seq_len = 0;
        if let Some(ref mut df) = self.dflash2 {
            df.reset_state();
        }
        Ok(())
    }

    /// Populate global & SWA KV caches with synthetic non-zero FP8 data up to `target_ctx`
    /// (for instant `ctx=32768` decode benchmarking without waiting for 32K prefill!).
    pub fn seed_synthetic_context(&mut self, target_ctx: usize) -> Result<()> {
        if target_ctx > self.max_pages * 64 {
            bail!("target_ctx {target_ctx} exceeds max_seq {}", self.max_pages * 64);
        }
        let ones_g = vec![0.05f32; target_ctx.div_ceil(64) * 8 * 64];
        for gkv in &mut self.global_kv {
            self.ctx.memset_zero_async(&self.stream, gkv.k_pages.device_ptr(), gkv.k_pages.byte_len())?;
            self.ctx.memset_zero_async(&self.stream, gkv.v_pages.device_ptr(), gkv.v_pages.byte_len())?;
            gkv.k_scales.copy_from_host_prefix(&ones_g)?;
            gkv.v_scales.copy_from_host_prefix(&ones_g)?;
        }
        let ones_s = vec![0.05f32; 8 * self.ring_cap];
        for skv in &mut self.swa_kv {
            self.ctx.memset_zero_async(&self.stream, skv.k_ring.device_ptr(), skv.k_ring.byte_len())?;
            self.ctx.memset_zero_async(&self.stream, skv.v_ring.device_ptr(), skv.v_ring.byte_len())?;
            skv.k_scales.copy_from_host_prefix(&ones_s)?;
            skv.v_scales.copy_from_host_prefix(&ones_s)?;
        }
        self.stream.synchronize()?;
        self.seq_len = target_ctx;
        Ok(())
    }

    #[inline]
    fn dense_quantize_a(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        m: usize,
        k: usize,
    ) -> Result<()> {
        self.dense_tma_k.quantize_bf16_to_mxfp8_fast(
            stream,
            x_ptr,
            self.scratch.dense_aq,
            self.scratch.dense_as,
            m,
            k,
        )?;
        Ok(())
    }

    #[inline]
    fn dense_proj_prequant_bf16(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        mat: &DenseMatrix,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let tmap_a = if k == 2304 {
            self.scratch.tmap_dense_a_2304
        } else {
            self.scratch.tmap_dense_a_3072
        };
        match mat {
            DenseMatrix::RowFp8 { row_scales, tmap_b, .. } if m > 16 => {
                self.dense_tma_k.dense_tma_rowfp8_bf16(
                    stream,
                    tmap_a,
                    *tmap_b,
                    self.scratch.dense_as,
                    row_scales.device_ptr(),
                    out_ptr,
                    m,
                    n,
                    k,
                )?;
                Ok(())
            }
            DenseMatrix::Mxfp8 { s_ue8m0, tmap_b, .. } if m > 16 => {
                self.dense_tma_k.dense_tma_mxfp8_bf16(
                    stream,
                    tmap_a,
                    *tmap_b,
                    self.scratch.dense_as,
                    s_ue8m0.device_ptr(),
                    out_ptr,
                    m,
                    n,
                    k,
                )?;
                Ok(())
            }
            _ => self.dense_proj_bf16(stream, x_ptr, mat, out_ptr, m, n, k),
        }
    }

    #[inline]
    fn dense_proj_bf16(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        mat: &DenseMatrix,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        match mat {
            DenseMatrix::Bf16(w) => {
                if m <= 16 {
                    self.fast_k.gemv_bf16_fast_to_bf16(stream, x_ptr, w.device_ptr(), out_ptr, m, n, k)?;
                } else {
                    self.dense_k.matmul_bf16(stream, x_ptr, w.device_ptr(), out_ptr, m, n, k)?;
                }
            }
            DenseMatrix::RowFp8 { q_e4m3, row_scales, tmap_b } => {
                if m == 1 {
                    self.fast_k.gemv_rowfp8_h2_w1_bf16(
                        stream, x_ptr, q_e4m3.device_ptr(), row_scales.device_ptr(), out_ptr, n, k,
                    )?;
                } else if m <= 16 {
                    self.fast_k.gemv_rowfp8_bf16(
                        stream, x_ptr, q_e4m3.device_ptr(), row_scales.device_ptr(), out_ptr, m, n, k,
                    )?;
                } else {
                    self.dense_quantize_a(stream, x_ptr, m, k)?;
                    let tmap_a = if k == 2304 {
                        self.scratch.tmap_dense_a_2304
                    } else {
                        self.scratch.tmap_dense_a_3072
                    };
                    self.dense_tma_k.dense_tma_rowfp8_bf16(
                        stream,
                        tmap_a,
                        *tmap_b,
                        self.scratch.dense_as,
                        row_scales.device_ptr(),
                        out_ptr,
                        m,
                        n,
                        k,
                    )?;
                }
            }
            DenseMatrix::Mxfp8 { q_e4m3, s_ue8m0, tmap_b } => {
                if m <= 16 {
                    self.fast_k.gemv_mxfp8_bf16(
                        stream,
                        x_ptr,
                        q_e4m3.device_ptr(),
                        s_ue8m0.device_ptr(),
                        out_ptr,
                        m,
                        n,
                        k,
                    )?;
                } else {
                    self.dense_quantize_a(stream, x_ptr, m, k)?;
                    let tmap_a = if k == 2304 {
                        self.scratch.tmap_dense_a_2304
                    } else {
                        self.scratch.tmap_dense_a_3072
                    };
                    self.dense_tma_k.dense_tma_mxfp8_bf16(
                        stream,
                        tmap_a,
                        *tmap_b,
                        self.scratch.dense_as,
                        s_ue8m0.device_ptr(),
                        out_ptr,
                        m,
                        n,
                        k,
                    )?;
                }
            }
            DenseMatrix::Nvfp4 { packed_q, bases, offsets_u32, global_scale } => {
                self.fast_k.gemv_nvfp4_4bit_bf16(
                    stream,
                    x_ptr,
                    packed_q.device_ptr(),
                    bases.device_ptr(),
                    offsets_u32.device_ptr(),
                    *global_scale,
                    out_ptr,
                    m,
                    n,
                    k,
                )?;
            }
        }
        Ok(())
    }

    #[inline]
    fn lm_head_f32_softcap(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        out_ptr: u64,
        m: usize,
    ) -> Result<()> {
        let tc = &self.cfg.text_config;
        let unpadded_vocab = tc.unpadded_vocab_size;
        let h = tc.hidden_size;
        let softcap = tc.final_logit_softcapping as f32;
        match &self.weights.unembed {
            UnembedWeights::Bf16(w) => {
                if m <= 16 {
                    self.fast_k.gemv_bf16_fast_to_f32(stream, x_ptr, w.device_ptr(), out_ptr, m, unpadded_vocab, h)?;
                } else {
                    self.dense_k.matmul_bf16_to_f32(stream, x_ptr, w.device_ptr(), out_ptr, m, unpadded_vocab, h)?;
                }
                self.elem_k.softcap_f32_inplace(stream, out_ptr, m * unpadded_vocab, softcap)?;
            }
            UnembedWeights::RowFp8 { q_e4m3, row_scales } => {
                if m == 1 {
                    self.fast_k.gemv_rowfp8_h2_w1_f32(
                        stream, x_ptr, q_e4m3.device_ptr(), row_scales.device_ptr(), softcap, out_ptr, unpadded_vocab, h,
                    )?;
                } else {
                    self.fast_k.gemv_rowfp8_f32(
                        stream, x_ptr, q_e4m3.device_ptr(), row_scales.device_ptr(), softcap, out_ptr, m, unpadded_vocab, h,
                    )?;
                }
            }
            UnembedWeights::Mxfp8 { q_e4m3, s_ue8m0 } => {
                self.fast_k.gemv_mxfp8_f32(
                    stream,
                    x_ptr,
                    q_e4m3.device_ptr(),
                    s_ue8m0.device_ptr(),
                    out_ptr,
                    m,
                    unpadded_vocab,
                    h,
                )?;
                self.elem_k.softcap_f32_inplace(stream, out_ptr, m * unpadded_vocab, softcap)?;
            }
            UnembedWeights::Nvfp4 { packed_q, bases, offsets_u32, global_scale } => {
                if m == 1 {
                    self.fast_k.gemv_nvfp4_h2_w1_f32(
                        stream,
                        x_ptr,
                        packed_q.device_ptr(),
                        bases.device_ptr(),
                        offsets_u32.device_ptr(),
                        *global_scale,
                        softcap,
                        out_ptr,
                        unpadded_vocab,
                        h,
                    )?;
                } else {
                    self.fast_k.gemv_nvfp4_4bit_f32(
                        stream,
                        x_ptr,
                        packed_q.device_ptr(),
                        bases.device_ptr(),
                        offsets_u32.device_ptr(),
                        *global_scale,
                        softcap,
                        out_ptr,
                        m,
                        unpadded_vocab,
                        h,
                    )?;
                }
            }
        }
        Ok(())
    }

    // ========================================================================
    // Phase 2 Fast Decode Path (Unified Token-Slot Batch IR + Split-K + PDL + IF-Guarded CUDA Graphs)
    // ========================================================================

    /// Initialize device-resident `StepControlBlock` and `TokenSlotDesc[0..W]` from current `self.seq_len`.
    pub fn prepare_decode_ctrl(&mut self, tokens: &[u32], max_steps: usize) -> Result<()> {
        let w = tokens.len();
        if !(1..=16).contains(&w) {
            bail!("fast decode supports W in 1..=16, got {w}");
        }
        let seq = self.seq_len;
        let total_end = seq.saturating_add(w.saturating_mul(max_steps.max(1)));
        if total_end > self.max_pages * 64 {
            bail!(
                "fast decode span {seq} + {w}*{max_steps} = {total_end} exceeds allocated KV capacity {}",
                self.max_pages * 64
            );
        }
        let ctrl = StepControlBlock {
            active: 1,
            seq_len: seq as i32,
            batch_w: w as i32,
            eos_token_id: self.cfg.eos_token_id,
            last_token_id: tokens[0],
            steps_done: 0,
            max_steps: max_steps as i32,
            ring_cap: self.ring_cap as i32,
            cond_handle: 0,
        };
        let anc = build_linear_ancestors(w, seq);
        let mut slots = [TokenSlotDesc::default(); 16];
        for u in 0..w {
            slots[u] = TokenSlotDesc {
                token_id: tokens[u],
                position: (seq + u) as i32,
                anc1: anc[u * 3],
                anc2: anc[u * 3 + 1],
                anc3: anc[u * 3 + 2],
                stream_id: 0,
                parent_slot: if u == 0 { -1 } else { (u - 1) as i32 },
                pass: 0,
            };
        }
        unsafe {
            self.fast.ctrl.copy_from_host_async(&self.stream, &[ctrl])?;
            self.fast.slots.copy_from_host_async(&self.stream, &slots)?;
        }
        Ok(())
    }

    /// Synchronize stream, read back `StepControlBlock`, and update host `self.seq_len`.
    pub fn sync_and_read_ctrl(&mut self) -> Result<StepControlBlock> {
        self.stream.synchronize()?;
        let mut out = [StepControlBlock::default()];
        self.fast.ctrl.copy_to_host(&mut out)?;
        self.seq_len = out[0].seq_len as usize;
        Ok(out[0])
    }

    /// Emit the complete 48-visit fast decode step (+ LM head + on-device argmax/advance)
    /// into `stream` with ZERO host syncs (100% CUDA Graph capturable!).
    fn emit_decode_step_fast(
        &self,
        stream: &CudaStream,
        w: usize,
        global_splits: usize,
        swa_splits: usize,
        do_argmax_advance: bool,
    ) -> Result<()> {
        self.emit_decode_step_fast_mode(
            stream,
            w,
            global_splits,
            swa_splits,
            do_argmax_advance,
            SpecExecMode::default(),
        )
    }

    fn emit_decode_step_fast_mode(
        &self,
        stream: &CudaStream,
        w: usize,
        global_splits: usize,
        swa_splits: usize,
        do_argmax_advance: bool,
        spec: SpecExecMode,
    ) -> Result<()> {
        self.emit_decode_step_fast_mode_ex(
            stream,
            w,
            global_splits,
            swa_splits,
            do_argmax_advance,
            spec,
            FastLmHeadMode::LogitsOnly,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_decode_step_fast_mode_ex(
        &self,
        stream: &CudaStream,
        w: usize,
        global_splits: usize,
        swa_splits: usize,
        do_argmax_advance: bool,
        spec: SpecExecMode,
        lm_mode: FastLmHeadMode,
    ) -> Result<()> {
        let tc = &self.cfg.text_config;
        let h = tc.hidden_size; // 2304
        let eps = tc.rms_norm_eps as f32;
        let num_passes = tc.loop_config.num_passes;
        let unpadded_vocab = tc.unpadded_vocab_size;
        let tok_bytes_f32 = w * h * 4;

        let d_toks = self.scratch.tok_ids.device_ptr();
        let d_pos = self.scratch.pos_ids.device_ptr();
        let d_anc = self.scratch.ancestors.device_ptr();
        let d_ctrl = self.fast.ctrl.device_ptr();

        // 0. Unpack Unified TokenSlotDesc[0..W] -> tok_ids, pos_ids, ancestors (0 host syncs!)
        self.fast_k.step_unpack_slots(stream, self.fast.slots.device_ptr(), d_toks, d_pos, d_anc, w)?;

        // 1. Embed + embed_norm -> h [W, H] (FP32)
        self.elem_k.embed_norm_lookup(
            stream,
            d_toks,
            self.weights.embed.device_ptr(),
            self.weights.embed_norm.device_ptr(),
            self.scratch.h.device_ptr(),
            w,
            h,
            eps,
        )?;

        let mut num_blocks = 0usize;

        // Prelude (L0..5, visits 0..5)
        for l in 0..6 {
            self.emit_layer_fast(stream, l, l, w, &mut num_blocks, false, d_pos, d_anc, d_ctrl, global_splits, swa_splits, spec)?;
        }

        self.ctx.memcpy_dtod_async(stream, self.scratch.pre_loop_h.device_ptr(), self.scratch.h.device_ptr(), tok_bytes_f32)?;
        let pre_loop_num_blocks = num_blocks;

        // Core Pass 0 (L6..17, visits 6..17)
        for l in 6..18 {
            self.emit_layer_fast(stream, l, l, w, &mut num_blocks, false, d_pos, d_anc, d_ctrl, global_splits, swa_splits, spec)?;
        }

        // Core Passes 1 & 2 (visits 18..41)
        for pass in 1..num_passes {
            let prev_blk_src = self.scratch.block_states.device_ptr() + ((pre_loop_num_blocks + 1) * tok_bytes_f32) as u64;
            self.fast_k.pass_reset_copy_3x(
                stream,
                self.scratch.prev_block.device_ptr(),
                prev_blk_src,
                self.scratch.prev_h.device_ptr(),
                self.scratch.h.device_ptr(),
                self.scratch.pre_loop_h.device_ptr(),
                w,
            )?;
            num_blocks = pre_loop_num_blocks;

            for ll in 0..12 {
                let l = 6 + ll;
                let visit_idx = 6 + pass * 12 + ll;
                // Note: cross-pass message AttnRes + layer AttnRes are fused in parallel inside `emit_layer_fast`!
                self.emit_layer_fast(stream, l, visit_idx, w, &mut num_blocks, true, d_pos, d_anc, d_ctrl, global_splits, swa_splits, spec)?;
            }
        }

        // Postlude (L18..23, visits 42..47)
        for l in 18..24 {
            let visit_idx = 42 + (l - 18);
            self.emit_layer_fast(stream, l, visit_idx, w, &mut num_blocks, false, d_pos, d_anc, d_ctrl, global_splits, swa_splits, spec)?;
        }

        // Fused Final AttnRes + Final Norm -> xq [W, H] (unscaled __half mode=3 for TC RowFP8, __half*1/64 mode=2 for NVFP4!)
        let lm_prescaled_mode: i32 = if w > 1 {
            match &self.weights.unembed {
                UnembedWeights::RowFp8 { .. } => 3,
                UnembedWeights::Nvfp4 { .. } => 2,
                _ => 0,
            }
        } else {
            0
        };
        let tap_out_ar = matches!(self.dflash_tap_mode, 2 | 3 | 7);
        let tap_final_norm = matches!(self.dflash_tap_mode, 4 | 5 | 6);
        let final_ar_out = if spec.tap_dflash && (tap_out_ar || tap_final_norm) {
            self.scratch.attn_res_out
        } else {
            0
        };
        self.fast_k.fused_attn_res_rmsnorm_mode(
            stream,
            self.scratch.block_states.device_ptr(),
            self.scratch.h.device_ptr(),
            self.weights.output_query.device_ptr(),
            [self.weights.final_norm.device_ptr(), 0, 0],
            final_ar_out,
            [self.scratch.xq.device_ptr(), 0, 0],
            0,
            lm_prescaled_mode,
            w,
            h,
            num_blocks,
            1,
            eps,
        )?;
        if spec.tap_dflash && tap_out_ar {
            self.sconv_k.copy_f32_to_dflash_tap_bf16(
                stream,
                self.scratch.attn_res_out,
                self.fast.dflash_tap_w16.device_ptr(),
                3,
                w,
                h,
            )?;
        } else if spec.tap_dflash && tap_final_norm {
            // 100% graph-capturable BF16 final_norm(attn_res_out) -> tap slot 3!
            self.loop_k.launch_rmsnorm_f32_to_bf16(
                stream,
                self.scratch.attn_res_out,
                self.weights.final_norm.device_ptr(),
                self.scratch.mg_norm_tmp,
                w,
                h,
                eps,
            )?;
            self.sconv_k.copy_bf16_to_dflash_tap_bf16(
                stream,
                self.scratch.mg_norm_tmp,
                self.fast.dflash_tap_w16.device_ptr(),
                3,
                w,
                h,
            )?;
        }

        // LM Head (fused tile-local greedy argmax or fused per-tile sample stats when requested,
        // else ZERO-SMEM pre-scaled __half2 -> logits_f32 [W, unpadded_vocab]!)
        let softcap = tc.final_logit_softcapping as f32;
        if let FastLmHeadMode::FusedArgmax { out_ids: out_ids_ptr } = lm_mode {
            if (2..=16).contains(&w) {
                match &self.weights.unembed {
                    UnembedWeights::RowFp8 { q_e4m3, row_scales } => {
                        self.fast_k.lm_head_rowfp8_argmax_batch(
                            stream,
                            self.scratch.xq.device_ptr(),
                            q_e4m3.device_ptr(),
                            row_scales.device_ptr(),
                            softcap,
                            self.scratch.logits_f32,
                            out_ids_ptr,
                            w,
                            unpadded_vocab,
                            h,
                        )?;
                    }
                    UnembedWeights::Nvfp4 { packed_q, bases, offsets_u32, global_scale } => {
                        self.fast_k.lm_head_nvfp4_argmax_batch(
                            stream,
                            self.scratch.xq.device_ptr(),
                            packed_q.device_ptr(),
                            bases.device_ptr(),
                            offsets_u32.device_ptr(),
                            *global_scale,
                            softcap,
                            self.scratch.logits_f32,
                            out_ids_ptr,
                            w,
                            unpadded_vocab,
                            h,
                        )?;
                    }
                    _ => {
                        self.lm_head_f32_softcap(stream, self.scratch.xq.device_ptr(), self.scratch.logits_f32, w)?;
                        self.dflash_k.batch_argmax(
                            stream,
                            self.scratch.logits_f32,
                            self.fast.batch_argmax_pv.device_ptr(),
                            self.fast.batch_argmax_pi.device_ptr(),
                            out_ids_ptr,
                            w,
                            unpadded_vocab,
                        )?;
                    }
                }
                return Ok(());
            }
        }
        if let FastLmHeadMode::FusedSampleStats { scfg, stream_ids } = lm_mode {
            if (2..=32).contains(&w) && unpadded_vocab.div_ceil(128) <= 1600 {
                match &self.weights.unembed {
                    UnembedWeights::RowFp8 { q_e4m3, row_scales } => {
                        self.fast_k.lm_head_rowfp8_sample_batch(
                            stream,
                            self.scratch.xq.device_ptr(),
                            q_e4m3.device_ptr(),
                            row_scales.device_ptr(),
                            softcap,
                            self.scratch.logits_f32,
                            self.fast.sample_tile_max.device_ptr(),
                            self.fast.sample_tile_arg.device_ptr(),
                            self.fast.sample_tile_z.device_ptr(),
                            scfg,
                            stream_ids,
                            w,
                            unpadded_vocab,
                            h,
                        )?;
                        return Ok(());
                    }
                    UnembedWeights::Nvfp4 { packed_q, bases, offsets_u32, global_scale } => {
                        self.fast_k.lm_head_nvfp4_sample_batch(
                            stream,
                            self.scratch.xq.device_ptr(),
                            packed_q.device_ptr(),
                            bases.device_ptr(),
                            offsets_u32.device_ptr(),
                            *global_scale,
                            softcap,
                            self.scratch.logits_f32,
                            self.fast.sample_tile_max.device_ptr(),
                            self.fast.sample_tile_arg.device_ptr(),
                            self.fast.sample_tile_z.device_ptr(),
                            scfg,
                            stream_ids,
                            w,
                            unpadded_vocab,
                            h,
                        )?;
                        return Ok(());
                    }
                    _ => {}
                }
            }
        }
        match (w > 1, &self.weights.unembed) {
            (true, UnembedWeights::RowFp8 { q_e4m3, row_scales }) => {
                self.fast_k.lm_head_rowfp8_h2_batch(
                    stream,
                    self.scratch.xq.device_ptr(),
                    q_e4m3.device_ptr(),
                    row_scales.device_ptr(),
                    softcap,
                    self.scratch.logits_f32,
                    w,
                    unpadded_vocab,
                    h,
                )?;
            }
            (true, UnembedWeights::Nvfp4 { packed_q, bases, offsets_u32, global_scale }) => {
                self.fast_k.lm_head_nvfp4_h2_batch(
                    stream,
                    self.scratch.xq.device_ptr(),
                    packed_q.device_ptr(),
                    bases.device_ptr(),
                    offsets_u32.device_ptr(),
                    *global_scale,
                    softcap,
                    self.scratch.logits_f32,
                    w,
                    unpadded_vocab,
                    h,
                )?;
            }
            _ => {
                self.lm_head_f32_softcap(stream, self.scratch.xq.device_ptr(), self.scratch.logits_f32, w)?;
            }
        }

        // On-device argmax + StepControlBlock advance + TokenSlotDesc advance (0 host syncs!)
        if do_argmax_advance {
            self.fast_k.argmax_and_advance(
                stream,
                self.scratch.logits_f32,
                self.fast.argmax_pv.device_ptr(),
                self.fast.argmax_pi.device_ptr(),
                d_ctrl,
                self.fast.slots.device_ptr(),
                unpadded_vocab,
                w,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_layer_fast(
        &self,
        stream: &CudaStream,
        layer_idx: usize,
        visit_idx: usize,
        w: usize,
        num_blocks: &mut usize,
        has_messages: bool,
        pos_ids_ptr: u64,
        ancestors_ptr: u64,
        ctrl_ptr: u64,
        global_splits: usize,
        swa_splits: usize,
        spec: SpecExecMode,
    ) -> Result<()> {
        let tc = &self.cfg.text_config;
        let h = tc.hidden_size; // 2304
        let inter = tc.intermediate_size; // 1152
        let eps = tc.rms_norm_eps as f32;
        let tok_bytes_f32 = w * h * 4;
        let lw = &self.weights.layers[layer_idx];
        let cs = &self.conv_states[visit_idx];

        // Note: `self.scratch.h` stays untouched until final MLP residual add — no `block_res` copy needed!
        // Optional DFlash 2 pre-layer AttnRes tap (modes 5, 6, 7)
        if spec.tap_dflash && matches!(self.dflash_tap_mode, 5 | 6 | 7) && layer_idx > 0 {
            let ar_slot = match self.dflash_tap_mode {
                5 | 7 => match visit_idx { 5 => Some(0usize), 23 => Some(1), 41 => Some(2), _ => None },
                6 => match visit_idx { 6 => Some(0usize), 24 => Some(1), 42 => Some(2), _ => None },
                _ => None,
            };
            if let Some(slot) = ar_slot {
                self.loop_k.launch_block_attn_res(
                    stream,
                    self.scratch.block_states.device_ptr(),
                    self.scratch.h.device_ptr(),
                    self.weights.attn_queries[layer_idx - 1].device_ptr(),
                    self.scratch.attn_res_out,
                    w,
                    h,
                    *num_blocks,
                    1,
                    eps,
                )?;
                self.sconv_k.copy_f32_to_dflash_tap_bf16(
                    stream,
                    self.scratch.attn_res_out,
                    self.fast.dflash_tap_w16.device_ptr(),
                    slot,
                    w,
                    h,
                )?;
            }
        }

        // --- Step A: Mega-Fused BlockAttnRes (+ Optional RMSNorm) + Optional MessageGate ---
        let shared_qkv_in;
        let mut inline_attn_norm_nws: Option<[u64; 3]> = None;
        let mut xqkv_is_prescaled_h16 = false;
        let (bwq, bwk, bwv, bwo) = self.attn_mats(layer_idx);
        let is_rowfp8_dense = matches!(bwq, DenseMatrix::RowFp8 { .. });
        let (xq_ptr, xk_ptr, xv_ptr) = if !has_messages {
            // Non-message visit: fuse AttnRes + RMSNorm into ONE launch (mode 1 for W==1 RowFP8, mode 3 unscaled __half for W>1 TC!)
            if layer_idx == 0 {
                let AttnNormWeights::Shared(nw) = &lw.attn_norm else { unreachable!() };
                if w > 1 && is_rowfp8_dense {
                    self.fast_k.rmsnorm_multi_576_f32_to_out(
                        stream, self.scratch.h.device_ptr(),
                        [nw.device_ptr(), 0, 0], [self.scratch.xq.device_ptr(), 0, 0],
                        3, w, h, 1, eps,
                    )?;
                } else {
                    self.loop_k.launch_rmsnorm_f32_to_bf16(stream, self.scratch.h.device_ptr(), nw.device_ptr(), self.scratch.xq.device_ptr(), w, h, eps)?;
                }
                shared_qkv_in = true;
                let p = self.scratch.xq.device_ptr();
                (p, p, p)
            } else {
                xqkv_is_prescaled_h16 = w == 1 && is_rowfp8_dense;
                let attn_in_mode = if is_rowfp8_dense { if w == 1 { 1 } else { 3 } } else { 0 };
                match &lw.attn_norm {
                    AttnNormWeights::Shared(nw) => {
                        self.fast_k.fused_attn_res_rmsnorm_mode(
                            stream,
                            self.scratch.block_states.device_ptr(),
                            self.scratch.h.device_ptr(),
                            self.weights.attn_queries[layer_idx - 1].device_ptr(),
                            [nw.device_ptr(), 0, 0],
                            0,
                            [self.scratch.xq.device_ptr(), 0, 0],
                            0,
                            attn_in_mode,
                            w, h, *num_blocks, 1, eps,
                        )?;
                        shared_qkv_in = true;
                        let p = self.scratch.xq.device_ptr();
                        (p, p, p)
                    }
                    AttnNormWeights::Separate { q, k, v } => {
                        self.fast_k.fused_attn_res_rmsnorm_mode(
                            stream,
                            self.scratch.block_states.device_ptr(),
                            self.scratch.h.device_ptr(),
                            self.weights.attn_queries[layer_idx - 1].device_ptr(),
                            [q.device_ptr(), k.device_ptr(), v.device_ptr()],
                            0,
                            [self.scratch.xq.device_ptr(), self.scratch.xk, self.scratch.xv],
                            0,
                            attn_in_mode,
                            w, h, *num_blocks, 3, eps,
                        )?;
                        shared_qkv_in = false;
                        (self.scratch.xq.device_ptr(), self.scratch.xk, self.scratch.xv)
                    }
                }
            }
        } else {
            // Recurrent pass 1-2 visit: FULL-PDL non-cooperative fusion (0 mg_norm_concat + 0 ctrl_rmsnorm for W==1 RowFP8!)
            let nq = if lw.is_global { 3 } else { 1 };
            let ll = layer_idx - 6;
            let ctrl = lw.controllers.as_ref().expect("core layer controllers");
            let nws = match &lw.attn_norm {
                AttnNormWeights::Shared(nw) => {
                    let p = nw.device_ptr();
                    [p, p, p]
                }
                AttnNormWeights::Separate { q, k, v } => [q.device_ptr(), k.device_ptr(), v.device_ptr()],
            };
            shared_qkv_in = false;
            let use_w1_rowfp8 = w == 1 && ctrl.attn.rowfp8.is_some();
            // Phase 9A-3C: 100% bit-exact deterministic u64 fixed-point atomicAdd inline RMSNorm!
            let inline_qkv_norm = use_w1_rowfp8 && is_rowfp8_dense;
            let mg_concat_ptr = if ctrl.attn.rowfp8.is_some() { self.fast.mg_concat.device_ptr() } else { 0 };
            self.fast_k.fused_cross_pass_and_attn_res(
                stream,
                self.scratch.prev_block.device_ptr(),
                self.scratch.prev_h.device_ptr(),
                self.weights.cross_pass_queries[ll].device_ptr(),
                self.scratch.msgs.device_ptr(),
                self.scratch.block_states.device_ptr(),
                self.scratch.h.device_ptr(),
                self.weights.attn_queries[layer_idx - 1].device_ptr(),
                self.scratch.attn_res_out,
                mg_concat_ptr,
                w, h, *num_blocks, nq, eps,
            )?;
            let base = self.scratch.attn_res_out;
            let (hq_in, hk_in, hv_in) = if lw.is_global {
                (base, base + tok_bytes_f32 as u64, base + (2 * tok_bytes_f32) as u64)
            } else {
                (base, base, base)
            };
            let msg_base = self.scratch.msgs.device_ptr();
            let out_base = self.scratch.mg_tmp;
            if w > 1 && ctrl.attn.rowfp8.is_some() && ctrl.k.rowfp8.is_some() && ctrl.v.rowfp8.is_some() {
                let (ca, ck, cv) = (ctrl.attn.rowfp8.as_ref().unwrap(), ctrl.k.rowfp8.as_ref().unwrap(), ctrl.v.rowfp8.as_ref().unwrap());
                self.fast_k.mg_weight_reused_rowfp8_batch(
                    stream,
                    [hq_in, hk_in, hv_in],
                    msg_base,
                    self.fast.mg_concat.device_ptr(),
                    self.fast.mg_z3.device_ptr(),
                    [ca.down_q.device_ptr(), ck.down_q.device_ptr(), cv.down_q.device_ptr()],
                    [ca.down_s.device_ptr(), ck.down_s.device_ptr(), cv.down_s.device_ptr()],
                    [ca.forget_q.device_ptr(), ck.forget_q.device_ptr(), cv.forget_q.device_ptr()],
                    [ca.forget_s.device_ptr(), ck.forget_s.device_ptr(), cv.forget_s.device_ptr()],
                    [ca.gain_q.device_ptr(), ck.gain_q.device_ptr(), cv.gain_q.device_ptr()],
                    [ca.gain_s.device_ptr(), ck.gain_s.device_ptr(), cv.gain_s.device_ptr()],
                    out_base,
                    0,
                    w, 3,
                )?;
                let out_mode = if is_rowfp8_dense { 3 } else { 0 };
                self.fast_k.rmsnorm_multi_576_f32_to_out(
                    stream,
                    out_base,
                    nws,
                    [self.scratch.xq.device_ptr(), self.scratch.xk, self.scratch.xv],
                    out_mode, w, h, 3, eps,
                )?;
            } else {
                if let (Some(ca), Some(ck), Some(cv)) = (&ctrl.attn.rowfp8, &ctrl.k.rowfp8, &ctrl.v.rowfp8) {
                    self.fast_k.message_gate_multi_rowfp8(
                        stream,
                        [hq_in, hk_in, hv_in],
                        msg_base,
                        [ca.down_q.device_ptr(), ck.down_q.device_ptr(), cv.down_q.device_ptr()],
                        [ca.down_s.device_ptr(), ck.down_s.device_ptr(), cv.down_s.device_ptr()],
                        [ca.forget_q.device_ptr(), ck.forget_q.device_ptr(), cv.forget_q.device_ptr()],
                        [ca.forget_s.device_ptr(), ck.forget_s.device_ptr(), cv.forget_s.device_ptr()],
                        [ca.gain_q.device_ptr(), ck.gain_q.device_ptr(), cv.gain_q.device_ptr()],
                        [ca.gain_s.device_ptr(), ck.gain_s.device_ptr(), cv.gain_s.device_ptr()],
                        self.fast.mg_concat.device_ptr(),
                        self.fast.mg_z3.device_ptr(),
                        out_base,
                        if inline_qkv_norm { self.fast.mg_sum_sq.device_ptr() } else { 0 },
                        use_w1_rowfp8,
                        w, h, tc.loop_config.gate_rank, 3, eps,
                    )?;
                } else {
                    self.fast_k.message_gate_multi_fast(
                        stream,
                        [hq_in, hk_in, hv_in],
                        msg_base,
                        [ctrl.attn.down.device_ptr(), ctrl.k.down.device_ptr(), ctrl.v.down.device_ptr()],
                        [ctrl.attn.forget.device_ptr(), ctrl.k.forget.device_ptr(), ctrl.v.forget.device_ptr()],
                        [ctrl.attn.gain.device_ptr(), ctrl.k.gain.device_ptr(), ctrl.v.gain.device_ptr()],
                        self.fast.mg_concat.device_ptr(),
                        self.fast.mg_z3.device_ptr(),
                        out_base,
                        w, h, tc.loop_config.gate_rank, 3, eps,
                    )?;
                }
                if inline_qkv_norm {
                    inline_attn_norm_nws = Some(nws);
                } else {
                    xqkv_is_prescaled_h16 = w == 1 && is_rowfp8_dense;
                    let norm_mode = if xqkv_is_prescaled_h16 { 1 } else { 0 };
                    self.fast_k.rmsnorm_multi_576_f32_to_out(
                        stream,
                        out_base,
                        nws,
                        [self.scratch.xq.device_ptr(), self.scratch.xk, self.scratch.xv],
                        norm_mode,
                        w, h, 3, eps,
                    )?;
                }
            }
            (self.scratch.xq.device_ptr(), self.scratch.xk, self.scratch.xv)
        };

        // --- Step B: Attention Projections (Single 6/8-way wave-balanced 680-CTA RowFP8 launch for W=1!) ---
        let mut dyn_kv_fused = false;
        let (k_proj_ptr, v_proj_ptr) = match &lw.kv_sconv {
            KvSConvWeights::Static { .. } => (0u64, 0u64),
            KvSConvWeights::Dynamic { k_proj, v_proj, .. } => (k_proj.device_ptr(), v_proj.device_ptr()),
        };
        let (wr_q_ptr, wr_s_ptr) = match &lw.wr_rowfp8 {
            Some((q, s, _)) => (q.device_ptr(), s.device_ptr()),
            None => (lw.wr.device_ptr(), 0u64),
        };
        if let (
            DenseMatrix::RowFp8 { q_e4m3: wqq, row_scales: wqs, .. },
            DenseMatrix::RowFp8 { q_e4m3: wkq, row_scales: wks, .. },
            DenseMatrix::RowFp8 { q_e4m3: wvq, row_scales: wvs, .. },
            DenseMatrix::RowFp8 { q_e4m3: wgq, row_scales: wgs, .. },
        ) = (bwq, bwk, bwv, &lw.gate_attn) {
            if w == 1 {
                let (f32_q, mss, nwq, nwk, nwv) = match inline_attn_norm_nws {
                    Some(nws) => (self.scratch.mg_tmp, self.fast.mg_sum_sq.device_ptr(), nws[0], nws[1], nws[2]),
                    None => (0, 0, 0, 0, 0),
                };
                self.fast_k.fused_attn_proj_rowfp8_h2_w1(
                    stream, xq_ptr, xk_ptr, xv_ptr,
                    xqkv_is_prescaled_h16,
                    f32_q, mss, nwq, nwk, nwv, eps,
                    wqq.device_ptr(), wqs.device_ptr(), wkq.device_ptr(), wks.device_ptr(),
                    wvq.device_ptr(), wvs.device_ptr(), wgq.device_ptr(), wgs.device_ptr(),
                    wr_q_ptr, wr_s_ptr, lw.sink_proj.device_ptr(),
                    k_proj_ptr, v_proj_ptr,
                    self.scratch.q, self.scratch.k_raw, self.scratch.v_raw,
                    self.scratch.gate_attn, self.scratch.r, self.scratch.sinks,
                    self.scratch.dyn_w, self.scratch.dyn_w_v,
                )?;
                dyn_kv_fused = true;
            } else {
                self.fast_k.fused_attn_proj_rowfp8_h2_batch(
                    stream, xq_ptr, xk_ptr, xv_ptr,
                    wqq.device_ptr(), wqs.device_ptr(), wkq.device_ptr(), wks.device_ptr(),
                    wvq.device_ptr(), wvs.device_ptr(), wgq.device_ptr(), wgs.device_ptr(),
                    wr_q_ptr, wr_s_ptr, lw.sink_proj.device_ptr(),
                    k_proj_ptr, v_proj_ptr,
                    self.scratch.q, self.scratch.k_raw, self.scratch.v_raw,
                    self.scratch.gate_attn, self.scratch.r, self.scratch.sinks,
                    self.scratch.dyn_w, self.scratch.dyn_w_v, w,
                )?;
                dyn_kv_fused = true;
            }
        } else if let (
            DenseMatrix::Mxfp8 { q_e4m3: wqq, s_ue8m0: wqs, .. },
            DenseMatrix::Mxfp8 { q_e4m3: wkq, s_ue8m0: wks, .. },
            DenseMatrix::Mxfp8 { q_e4m3: wvq, s_ue8m0: wvs, .. },
            DenseMatrix::Mxfp8 { q_e4m3: wgq, s_ue8m0: wgs, .. },
        ) = (bwq, bwk, bwv, &lw.gate_attn) {
            let mode = if shared_qkv_in { 0 } else { 1 };
            self.fast_k.fused_attn_proj_mxfp8(
                stream, xq_ptr,
                wqq.device_ptr(), wqs.device_ptr(), wkq.device_ptr(), wks.device_ptr(),
                wvq.device_ptr(), wvs.device_ptr(), wgq.device_ptr(), wgs.device_ptr(),
                lw.wr.device_ptr(), lw.sink_proj.device_ptr(),
                self.scratch.q, self.scratch.k_raw, self.scratch.v_raw,
                self.scratch.gate_attn, self.scratch.r, self.scratch.sinks, w, mode,
            )?;
            if !shared_qkv_in {
                self.fast_k.gemv_mxfp8_bf16(stream, xk_ptr, wkq.device_ptr(), wks.device_ptr(), self.scratch.k_raw, w, 1024, h)?;
                self.fast_k.gemv_mxfp8_bf16(stream, xv_ptr, wvq.device_ptr(), wvs.device_ptr(), self.scratch.v_raw, w, 1024, h)?;
            }
        } else {
            self.dense_proj_bf16(stream, xq_ptr, bwq, self.scratch.q, w, 3072, h)?;
            self.dense_proj_bf16(stream, xk_ptr, bwk, self.scratch.k_raw, w, 1024, h)?;
            self.dense_proj_bf16(stream, xv_ptr, bwv, self.scratch.v_raw, w, 1024, h)?;
            self.dense_proj_bf16(stream, xq_ptr, &lw.gate_attn, self.scratch.gate_attn, w, 3072, h)?;
            self.fast_k.gemv_bf16_fast_to_bf16(stream, xq_ptr, lw.wr.device_ptr(), self.scratch.r, w, 384, h)?;
            self.fast_k.gemv_bf16_fast_to_f32(stream, xq_ptr, lw.sink_proj.device_ptr(), self.scratch.sinks, w, 24, h)?;
        }

        // Dynamic K/V sconv4 weights (only on 8 global visits; already fused for W==1 RowFP8!)
        let (k_sw_ptr, v_sw_ptr) = match &lw.kv_sconv {
            KvSConvWeights::Static { k_w, v_w } => (k_w.device_ptr(), v_w.device_ptr()),
            KvSConvWeights::Dynamic { k_static, k_proj, v_static, v_proj } => {
                if !dyn_kv_fused {
                    self.fast_k.gemv_bf16_fast_to_f32(stream, xk_ptr, k_proj.device_ptr(), self.scratch.dyn_w, w, 32, h)?;
                    self.fast_k.gemv_bf16_fast_to_f32(stream, xv_ptr, v_proj.device_ptr(), self.scratch.dyn_w_v, w, 32, h)?;
                }
                (k_static.device_ptr(), v_static.device_ptr())
            }
        };

        // Pre-scale attn_out to FP16: (y / 128) for W==1 RowFP8, exact unscaled (1.0) for W>1 TC RowFP8!
        let wo_is_rowfp8 = matches!(bwo, DenseMatrix::RowFp8 { .. });
        let attn_out_h16_scale: f32 = if wo_is_rowfp8 { if w == 1 { 1.0 / 128.0 } else { 1.0 } } else { 0.0 };

        // MEGA-FUSED Q/R clip + K/V sconv4 + K-clip + V-norm + FP8 KV append + Short Attention (1 SINGLE launch at W==1 splits==1!)
        let mut deferred_kv_hist = false;
        if let Some(g_idx) = self.visit_to_global[visit_idx] {
            let gkv = &self.global_kv[g_idx];
            if w == 1 && global_splits == 1 && wo_is_rowfp8 {
                self.fast_k.flash_decode_short_fused_qkvr_global(
                    stream,
                    self.scratch.q, lw.q_clip_scale.device_ptr(),
                    self.scratch.r, lw.rel_clip_scale.device_ptr(),
                    self.scratch.k_raw, cs.k_hist.device_ptr(), k_sw_ptr, self.scratch.dyn_w,
                    self.scratch.v_raw, cs.v_hist.device_ptr(), v_sw_ptr, self.scratch.dyn_w_v,
                    lw.rel_proj_t.device_ptr(), self.scratch.sinks,
                    gkv.k_pages.device_ptr(), gkv.k_scales.device_ptr(),
                    gkv.v_pages.device_ptr(), gkv.v_scales.device_ptr(),
                    self.page_table.device_ptr(), pos_ids_ptr, ancestors_ptr,
                    self.scratch.gate_attn, self.scratch.attn_out,
                    tc.rel_extent, tc.qk_l2_clip_threshold as f32, tc.rel_l2_clip_threshold as f32,
                    tc.log_scaling_alpha as f32, tc.log_scaling_n_floor as f32, eps,
                    attn_out_h16_scale,
                )?;
                deferred_kv_hist = true;
            } else {
                self.fast_k.fused_qkvr_sconv_clip_kv_append(
                    stream,
                    self.scratch.q, lw.q_clip_scale.device_ptr(),
                    self.scratch.r, lw.rel_clip_scale.device_ptr(),
                    self.scratch.k_raw, cs.k_hist.device_ptr(), k_sw_ptr, self.scratch.dyn_w,
                    self.scratch.v_raw, cs.v_hist.device_ptr(), v_sw_ptr, self.scratch.dyn_w_v,
                    pos_ids_ptr, ancestors_ptr,
                    gkv.k_pages.device_ptr(), gkv.k_scales.device_ptr(),
                    gkv.v_pages.device_ptr(), gkv.v_scales.device_ptr(),
                    self.page_table.device_ptr(), ctrl_ptr,
                    w, true, self.ring_cap,
                    tc.qk_l2_clip_threshold as f32, tc.rel_l2_clip_threshold as f32,
                    tc.log_scaling_alpha as f32, tc.log_scaling_n_floor as f32, eps,
                )?;
                if w > 1 {
                    if wo_is_rowfp8 {
                        deferred_kv_hist = true; // committed race-free inside wo epilogue!
                    } else {
                        self.fast_k.sconv4_commit_linear_ctrl(stream, self.scratch.k_raw, cs.k_hist.device_ptr(), ctrl_ptr, w, 1024)?;
                        self.fast_k.sconv4_commit_linear_ctrl(stream, self.scratch.v_raw, cs.v_hist.device_ptr(), ctrl_ptr, w, 1024)?;
                    }
                }
                // Wave 8D-D removed (empirical 600W A/B: +18..160 us overhead vs W_o at 1,170 GB/s).
                if spec.is_tree {
                    self.fast_k.flash_decode_qpack_tree_global(
                        stream,
                        self.scratch.q, self.scratch.r, lw.rel_proj_t.device_ptr(), self.scratch.sinks,
                        gkv.k_pages.device_ptr(), gkv.k_scales.device_ptr(),
                        gkv.v_pages.device_ptr(), gkv.v_scales.device_ptr(),
                        self.page_table.device_ptr(), pos_ids_ptr, self.fast.tree_mask.device_ptr(), ctrl_ptr,
                        self.scratch.splitk_m, self.scratch.splitk_l, self.scratch.splitk_o,
                        self.scratch.gate_attn, self.scratch.attn_out,
                        w, 24, 8, global_splits, tc.rel_extent, attn_out_h16_scale,
                    )?;
                } else {
                    self.fast_k.flash_decode_splitk_global(
                        stream,
                        self.scratch.q, self.scratch.r, lw.rel_proj_t.device_ptr(), self.scratch.sinks,
                        gkv.k_pages.device_ptr(), gkv.k_scales.device_ptr(),
                        gkv.v_pages.device_ptr(), gkv.v_scales.device_ptr(),
                        self.page_table.device_ptr(), pos_ids_ptr,
                        self.scratch.splitk_m, self.scratch.splitk_l, self.scratch.splitk_o,
                        self.scratch.gate_attn, self.scratch.attn_out,
                        w, 24, 8, global_splits, tc.rel_extent,
                        attn_out_h16_scale,
                    )?;
                }
            }
        } else {
            let s_idx = self.visit_to_swa[visit_idx].unwrap();
            let skv = &self.swa_kv[s_idx];
            if w == 1 && swa_splits == 1 && wo_is_rowfp8 {
                self.fast_k.flash_decode_short_fused_qkvr_swa(
                    stream,
                    self.scratch.q, lw.q_clip_scale.device_ptr(),
                    self.scratch.r, lw.rel_clip_scale.device_ptr(),
                    self.scratch.k_raw, cs.k_hist.device_ptr(), k_sw_ptr,
                    self.scratch.v_raw, cs.v_hist.device_ptr(), v_sw_ptr,
                    lw.rel_proj_t.device_ptr(), self.scratch.sinks,
                    skv.k_ring.device_ptr(), skv.k_scales.device_ptr(),
                    skv.v_ring.device_ptr(), skv.v_scales.device_ptr(),
                    pos_ids_ptr, ancestors_ptr,
                    self.scratch.gate_attn, self.scratch.attn_out,
                    tc.sliding_window_size, self.ring_cap, tc.rel_extent,
                    tc.qk_l2_clip_threshold as f32, tc.rel_l2_clip_threshold as f32, eps,
                    attn_out_h16_scale,
                )?;
                deferred_kv_hist = true;
            } else {
                self.fast_k.fused_qkvr_sconv_clip_kv_append(
                    stream,
                    self.scratch.q, lw.q_clip_scale.device_ptr(),
                    self.scratch.r, lw.rel_clip_scale.device_ptr(),
                    self.scratch.k_raw, cs.k_hist.device_ptr(), k_sw_ptr, 0,
                    self.scratch.v_raw, cs.v_hist.device_ptr(), v_sw_ptr, 0,
                    pos_ids_ptr, ancestors_ptr,
                    skv.k_ring.device_ptr(), skv.k_scales.device_ptr(),
                    skv.v_ring.device_ptr(), skv.v_scales.device_ptr(),
                    0, ctrl_ptr,
                    w, false, self.ring_cap,
                    tc.qk_l2_clip_threshold as f32, tc.rel_l2_clip_threshold as f32,
                    tc.log_scaling_alpha as f32, tc.log_scaling_n_floor as f32, eps,
                )?;
                if w > 1 {
                    if wo_is_rowfp8 {
                        deferred_kv_hist = true; // committed race-free inside wo epilogue!
                    } else {
                        self.fast_k.sconv4_commit_linear_ctrl(stream, self.scratch.k_raw, cs.k_hist.device_ptr(), ctrl_ptr, w, 1024)?;
                        self.fast_k.sconv4_commit_linear_ctrl(stream, self.scratch.v_raw, cs.v_hist.device_ptr(), ctrl_ptr, w, 1024)?;
                    }
                }
                // Wave 8D-D removed (empirical 600W A/B: +18..160 us overhead vs W_o at 1,170 GB/s).
                if spec.is_tree {
                    self.fast_k.flash_decode_qpack_tree_swa(
                        stream,
                        self.scratch.q, self.scratch.r, lw.rel_proj_t.device_ptr(), self.scratch.sinks,
                        skv.k_ring.device_ptr(), skv.k_scales.device_ptr(),
                        skv.v_ring.device_ptr(), skv.v_scales.device_ptr(),
                        pos_ids_ptr, self.fast.tree_mask.device_ptr(), ctrl_ptr,
                        self.scratch.splitk_m, self.scratch.splitk_l, self.scratch.splitk_o,
                        self.scratch.gate_attn, self.scratch.attn_out,
                        w, 24, 8, swa_splits, tc.sliding_window_size, self.ring_cap, tc.rel_extent,
                        attn_out_h16_scale,
                    )?;
                } else {
                    self.fast_k.flash_decode_splitk_swa(
                        stream,
                        self.scratch.q, self.scratch.r, lw.rel_proj_t.device_ptr(), self.scratch.sinks,
                        skv.k_ring.device_ptr(), skv.k_scales.device_ptr(),
                        skv.v_ring.device_ptr(), skv.v_scales.device_ptr(),
                        pos_ids_ptr,
                        self.scratch.splitk_m, self.scratch.splitk_l, self.scratch.splitk_o,
                        self.scratch.gate_attn, self.scratch.attn_out,
                        w, 24, 8, swa_splits, tc.sliding_window_size, self.ring_cap, tc.rel_extent,
                        attn_out_h16_scale,
                    )?;
                }
            }
        }

        // Output projection + FUSED EPILOGUE post-attn sconv4 + commit (+ deferred k/v_hist!) + boundary/residual!
        let blk_dst = if lw.is_boundary {
            let d = self.scratch.block_states.device_ptr() + (*num_blocks * tok_bytes_f32) as u64;
            *num_blocks += 1;
            d
        } else {
            0
        };
        if let DenseMatrix::RowFp8 { q_e4m3, row_scales, .. } = bwo {
            let (kr, kh, vr, vh) = if deferred_kv_hist {
                (self.scratch.k_raw, cs.k_hist.device_ptr(), self.scratch.v_raw, cs.v_hist.device_ptr())
            } else {
                (0, 0, 0, 0)
            };
            if w == 1 {
                self.fast_k.gemv_rowfp8_h2_w1_sconv_resid(
                    stream,
                    self.scratch.attn_out,
                    q_e4m3.device_ptr(),
                    row_scales.device_ptr(),
                    cs.attn_hist.device_ptr(),
                    lw.attn_sconv.device_ptr(),
                    ancestors_ptr,
                    self.scratch.h.device_ptr(),
                    blk_dst,
                    self.scratch.residual.device_ptr(),
                    ctrl_ptr,
                    0,
                    kr, kh, vr, vh,
                    0,
                    h,
                    3072,
                )?;
            } else {
                let visit_tape = if spec.use_sconv_tape {
                    self.fast.sconv_tape_w16.device_ptr() + (visit_idx * 16 * 6656 * 2) as u64
                } else {
                    0
                };
                self.fast_k.wo_rowfp8_h2_batch_sconv_resid_ex(
                    stream,
                    self.scratch.attn_out,
                    q_e4m3.device_ptr(),
                    row_scales.device_ptr(),
                    cs.attn_hist.device_ptr(),
                    lw.attn_sconv.device_ptr(),
                    ancestors_ptr,
                    self.scratch.h.device_ptr(),
                    blk_dst,
                    self.scratch.residual.device_ptr(),
                    ctrl_ptr,
                    kr, kh, vr, vh,
                    visit_tape,
                    w,
                    h,
                    3072,
                )?;
            }
        } else {
            self.dense_proj_bf16(stream, self.scratch.attn_out, bwo, self.scratch.wo_out, w, h, 3072)?;
            self.fast_k.fused_sconv4_resid_boundary(
                stream,
                self.scratch.wo_out, cs.attn_hist.device_ptr(), lw.attn_sconv.device_ptr(), ancestors_ptr,
                self.scratch.h.device_ptr(), blk_dst, self.scratch.residual.device_ptr(), ctrl_ptr,
                w, h,
            )?;
            if w > 1 {
                self.fast_k.sconv4_commit_linear_ctrl(stream, self.scratch.wo_out, cs.attn_hist.device_ptr(), ctrl_ptr, w, h)?;
            }
        }

        // --- Step D: MLP Prep + ZERO-FENCE/ZERO-ATOMIC 64-CTA Router MatVec (Top-8 runs FREE in w13_direct!) ---
        if w == 1 && !has_messages {
            self.fast_k.fused_attn_res_rmsnorm(
                stream,
                self.scratch.block_states.device_ptr(),
                self.scratch.residual.device_ptr(),
                self.weights.mlp_queries[layer_idx].device_ptr(),
                [lw.mlp_norm.device_ptr(), 0, 0],
                0,
                [self.scratch.xq.device_ptr(), 0, 0],
                0,
                false,
                w, h, *num_blocks, 1, eps,
            )?;
            self.fast_k.router_matvec_w1(
                stream,
                self.scratch.xq.device_ptr(),
                0, 0, 0, 0, eps,
                lw.router_w.device_ptr(),
                self.fast.router_logits.device_ptr(),
            )?;
        } else if w == 1 && has_messages && lw.controllers.as_ref().unwrap().mlp.rowfp8.is_some() {
            // Phase 9A-3C: 100% bit-exact deterministic u64 fixed-point inline RMSNorm inside router_matvec_w1!
            let cm = lw.controllers.as_ref().unwrap().mlp.rowfp8.as_ref().unwrap();
            let mlp_msg = self.scratch.msgs.device_ptr() + (3 * tok_bytes_f32) as u64;
            let mg_concat_mlp = self.fast.mg_concat.device_ptr() + (3 * 2 * h * 2) as u64;
            self.fast_k.fused_attn_res_rmsnorm(
                stream,
                self.scratch.block_states.device_ptr(),
                self.scratch.residual.device_ptr(),
                self.weights.mlp_queries[layer_idx].device_ptr(),
                [0, 0, 0],
                self.scratch.attn_res_out,
                [0, 0, 0],
                mg_concat_mlp,
                false,
                w, h, *num_blocks, 1, eps,
            )?;
            self.fast_k.message_gate_multi_rowfp8(
                stream,
                [self.scratch.attn_res_out, 0, 0],
                mlp_msg,
                [cm.down_q.device_ptr(), 0, 0], [cm.down_s.device_ptr(), 0, 0],
                [cm.forget_q.device_ptr(), 0, 0], [cm.forget_s.device_ptr(), 0, 0],
                [cm.gain_q.device_ptr(), 0, 0], [cm.gain_s.device_ptr(), 0, 0],
                mg_concat_mlp,
                self.fast.mg_z3.device_ptr(),
                self.scratch.mg_tmp,
                self.fast.mg_sum_sq.device_ptr(),
                true,
                w, h, tc.loop_config.gate_rank, 1, eps,
            )?;
            self.fast_k.router_matvec_w1(
                stream,
                self.scratch.xq.device_ptr(),
                self.scratch.mg_tmp,
                self.fast.mg_sum_sq.device_ptr(),
                lw.mlp_norm.device_ptr(),
                self.scratch.xq.device_ptr(),
                eps,
                lw.router_w.device_ptr(),
                self.fast.router_logits.device_ptr(),
            )?;
        } else {
            // For W > 1: pre-scale xq to __half (* 1/64, mode=2) so router & TC MoE w13 read __half2!
            let mlp_out_mode = if w > 1 { 2 } else { 0 };
            let inline_mlp_norm_w16 = w > 1 && w <= 32 && has_messages
                && lw.controllers.as_ref().is_some_and(|c| c.mlp.rowfp8.is_some());
            if !has_messages {
                self.fast_k.fused_attn_res_rmsnorm_mode(
                    stream,
                    self.scratch.block_states.device_ptr(),
                    self.scratch.residual.device_ptr(),
                    self.weights.mlp_queries[layer_idx].device_ptr(),
                    [lw.mlp_norm.device_ptr(), 0, 0],
                    0,
                    [self.scratch.xq.device_ptr(), 0, 0],
                    0,
                    mlp_out_mode,
                    w, h, *num_blocks, 1, eps,
                )?;
            } else {
                let ctrl = lw.controllers.as_ref().unwrap();
                let mg_concat_mlp = if w > 1 && ctrl.mlp.rowfp8.is_some() {
                    self.fast.mg_concat.device_ptr() + (3 * w * 2 * h * 2) as u64
                } else {
                    0
                };
                self.fast_k.fused_attn_res_rmsnorm(
                    stream,
                    self.scratch.block_states.device_ptr(),
                    self.scratch.residual.device_ptr(),
                    self.weights.mlp_queries[layer_idx].device_ptr(),
                    [0, 0, 0],
                    self.scratch.attn_res_out,
                    [0, 0, 0],
                    mg_concat_mlp,
                    false,
                    w, h, *num_blocks, 1, eps,
                )?;
                let mlp_msg = self.scratch.msgs.device_ptr() + (3 * tok_bytes_f32) as u64;
                if w > 1 && ctrl.mlp.rowfp8.is_some() {
                    let cm = ctrl.mlp.rowfp8.as_ref().unwrap();
                    self.fast_k.mg_weight_reused_rowfp8_batch(
                        stream,
                        [self.scratch.attn_res_out, 0, 0],
                        mlp_msg,
                        mg_concat_mlp,
                        self.fast.mg_z3.device_ptr(),
                        [cm.down_q.device_ptr(), 0, 0], [cm.down_s.device_ptr(), 0, 0],
                        [cm.forget_q.device_ptr(), 0, 0], [cm.forget_s.device_ptr(), 0, 0],
                        [cm.gain_q.device_ptr(), 0, 0], [cm.gain_s.device_ptr(), 0, 0],
                        self.scratch.mg_tmp,
                        if inline_mlp_norm_w16 { self.fast.mg_sum_sq.device_ptr() } else { 0 },
                        w, 1,
                    )?;
                    if !inline_mlp_norm_w16 {
                        self.fast_k.rmsnorm_multi_576_f32_to_out(
                            stream,
                            self.scratch.mg_tmp,
                            [lw.mlp_norm.device_ptr(), 0, 0],
                            [self.scratch.xq.device_ptr(), 0, 0],
                            mlp_out_mode,
                            w, h, 1, eps,
                        )?;
                    }
                } else {
                    if let Some(cm) = &ctrl.mlp.rowfp8 {
                        self.fast_k.message_gate_multi_rowfp8(
                            stream,
                            [self.scratch.attn_res_out, 0, 0],
                            mlp_msg,
                            [cm.down_q.device_ptr(), 0, 0], [cm.down_s.device_ptr(), 0, 0],
                            [cm.forget_q.device_ptr(), 0, 0], [cm.forget_s.device_ptr(), 0, 0],
                            [cm.gain_q.device_ptr(), 0, 0], [cm.gain_s.device_ptr(), 0, 0],
                            self.fast.mg_concat.device_ptr(),
                            self.fast.mg_z3.device_ptr(),
                            self.scratch.mg_tmp,
                            0,
                            false,
                            w, h, tc.loop_config.gate_rank, 1, eps,
                        )?;
                    } else {
                        self.fast_k.message_gate_multi_fast(
                            stream,
                            [self.scratch.attn_res_out, 0, 0],
                            mlp_msg,
                            [ctrl.mlp.down.device_ptr(), 0, 0],
                            [ctrl.mlp.forget.device_ptr(), 0, 0],
                            [ctrl.mlp.gain.device_ptr(), 0, 0],
                            self.fast.mg_concat.device_ptr(),
                            self.fast.mg_z3.device_ptr(),
                            self.scratch.mg_tmp,
                            w, h, tc.loop_config.gate_rank, 1, eps,
                        )?;
                    }
                    self.fast_k.rmsnorm_multi_576_f32_to_out(
                        stream,
                        self.scratch.mg_tmp,
                        [lw.mlp_norm.device_ptr(), 0, 0],
                        [self.scratch.xq.device_ptr(), 0, 0],
                        mlp_out_mode,
                        w, h, 1, eps,
                    )?;
                }
            }

            if w == 1 {
                self.fast_k.router_matvec_w1(
                    stream,
                    self.scratch.xq.device_ptr(),
                    0, 0, 0, 0, eps,
                    lw.router_w.device_ptr(),
                    self.fast.router_logits.device_ptr(),
                )?;
            } else {
                let (fs, mss, mn, xo) = if inline_mlp_norm_w16 {
                    (self.scratch.mg_tmp, self.fast.mg_sum_sq.device_ptr(), lw.mlp_norm.device_ptr(), self.scratch.xq.device_ptr())
                } else {
                    (0, 0, 0, 0)
                };
                self.fast_k.moe_router_and_group_batch(
                    stream,
                    self.scratch.xq.device_ptr(),
                    true,
                    fs, mss, mn, xo, eps,
                    lw.router_w.device_ptr(),
                    lw.router_bias.device_ptr(),
                    self.fast.router_logits.device_ptr(),
                    self.scratch.topk_idx.device_ptr(),
                    self.scratch.topk_w.device_ptr(),
                    self.fast.moe_ue.device_ptr(),
                    self.fast.moe_eo.device_ptr(),
                    self.fast.moe_st.device_ptr(),
                    self.fast.moe_ss.device_ptr(),
                    self.fast.moe_t2s.device_ptr(),
                    self.fast.moe_nu.device_ptr(),
                    w, tc.route_scale as f32,
                )?;
            }
        }

        let tap_slot_opt = match self.dflash_tap_mode {
            0 => match visit_idx { 4 => Some(0), 22 => Some(1), 40 => Some(2), 47 => Some(3), _ => None },
            1 => match visit_idx { 5 => Some(0), 23 => Some(1), 41 => Some(2), 47 => Some(3), _ => None },
            2 => match visit_idx { 5 => Some(0), 23 => Some(1), 41 => Some(2), _ => None },
            3 | 4 => match visit_idx { 4 => Some(0), 22 => Some(1), 40 => Some(2), _ => None },
            _ => None,
        };
        let mlp_tape = if w > 1 && spec.use_sconv_tape {
            self.fast.sconv_tape_w16.device_ptr() + ((visit_idx * 16 * 6656 + 16 * 4352) * 2) as u64
        } else {
            0
        };
        let (tap_dst, tap_slot) = if w > 1 && spec.tap_dflash {
            if let Some(slot) = tap_slot_opt {
                (self.fast.dflash_tap_w16.device_ptr(), slot)
            } else {
                (0, 0)
            }
        } else {
            (0, 0)
        };
        match &lw.experts {
            ExpertWeights::Nvfp4 { w13_q, w13_bases, w13_offs, w13_gs, w2_q, w2_bases, w2_offs, w2_gs, .. } => {
                if w == 1 {
                    self.fast_k.decode1_nvfp4_4bit_w13_direct(
                        stream, self.scratch.xq.device_ptr(), self.scratch.topk_idx.device_ptr(),
                        self.fast.router_logits.device_ptr(), lw.router_bias.device_ptr(),
                        self.scratch.topk_w.device_ptr(), tc.route_scale as f32,
                        w13_q.device_ptr(), w13_bases.device_ptr(), w13_offs.device_ptr(), w13_gs.device_ptr(),
                        self.scratch.moe_mid, h, inter,
                    )?;
                    self.fast_k.decode1_nvfp4_4bit_w2_flat(
                        stream, self.scratch.moe_mid, self.scratch.topk_idx.device_ptr(), self.scratch.topk_w.device_ptr(),
                        w2_q.device_ptr(), w2_bases.device_ptr(), w2_offs.device_ptr(), w2_gs.device_ptr(),
                        cs.mlp_hist.device_ptr(), lw.mlp_sconv.device_ptr(), ancestors_ptr,
                        self.scratch.residual.device_ptr(), self.scratch.h.device_ptr(), ctrl_ptr,
                        h, inter,
                    )?;
                } else {
                    self.fast_k.union_nvfp4_4bit_w13_h2(
                        stream, self.scratch.xq.device_ptr(),
                        self.fast.moe_ue.device_ptr(), self.fast.moe_eo.device_ptr(),
                        self.fast.moe_st.device_ptr(), self.fast.moe_ss.device_ptr(), self.fast.moe_nu.device_ptr(),
                        w13_q.device_ptr(), w13_bases.device_ptr(), w13_offs.device_ptr(), w13_gs.device_ptr(),
                        self.scratch.moe_mid, w, h, inter,
                    )?;
                    self.fast_k.union_nvfp4_4bit_w2_h2(
                        stream, self.scratch.moe_mid,
                        self.fast.moe_ue.device_ptr(), self.fast.moe_eo.device_ptr(),
                        self.fast.moe_st.device_ptr(), self.fast.moe_ss.device_ptr(), self.fast.moe_nu.device_ptr(),
                        w2_q.device_ptr(), w2_bases.device_ptr(), w2_offs.device_ptr(), w2_gs.device_ptr(),
                        self.scratch.grp_f32, w, h, inter,
                    )?;
                }
            }
            ExpertWeights::Mxfp8 { w13_q, w13_s, w2_q, w2_s, .. } => {
                if w == 1 {
                    self.fast_k.decode1_mxfp8_w13_direct(
                        stream, self.scratch.xq.device_ptr(), self.scratch.topk_idx.device_ptr(),
                        self.fast.router_logits.device_ptr(), lw.router_bias.device_ptr(),
                        self.scratch.topk_w.device_ptr(), tc.route_scale as f32,
                        w13_q.device_ptr(), w13_s.device_ptr(),
                        self.scratch.moe_mid, h, inter,
                    )?;
                    self.fast_k.decode1_mxfp8_w2_flat(
                        stream, self.scratch.moe_mid, self.scratch.topk_idx.device_ptr(), self.scratch.topk_w.device_ptr(),
                        w2_q.device_ptr(), w2_s.device_ptr(),
                        cs.mlp_hist.device_ptr(), lw.mlp_sconv.device_ptr(), ancestors_ptr,
                        self.scratch.residual.device_ptr(), self.scratch.h.device_ptr(), ctrl_ptr,
                        h, inter,
                    )?;
                } else {
                    self.fast_k.union_mxfp8_w13_h2(
                        stream, self.scratch.xq.device_ptr(),
                        self.fast.moe_ue.device_ptr(), self.fast.moe_eo.device_ptr(),
                        self.fast.moe_st.device_ptr(), self.fast.moe_ss.device_ptr(), self.fast.moe_nu.device_ptr(),
                        w13_q.device_ptr(), w13_s.device_ptr(),
                        self.scratch.moe_mid, w, h, inter,
                    )?;
                    self.fast_k.union_mxfp8_w2_h2(
                        stream, self.scratch.moe_mid,
                        self.fast.moe_ue.device_ptr(), self.fast.moe_eo.device_ptr(),
                        self.fast.moe_st.device_ptr(), self.fast.moe_ss.device_ptr(), self.fast.moe_nu.device_ptr(),
                        w2_q.device_ptr(), w2_s.device_ptr(),
                        self.scratch.grp_f32, w, h, inter,
                    )?;
                }
            }
        }

        // For W == 1, post-MLP sconv4 + commit + residual add are ALREADY fused into w2_flat!
        if w > 1 {
            self.fast_k.moe_scatter_sconv4_resid_commit_ex(
                stream,
                self.scratch.grp_f32, self.fast.moe_t2s.device_ptr(), self.scratch.topk_w.device_ptr(),
                cs.mlp_hist.device_ptr(), lw.mlp_sconv.device_ptr(), ancestors_ptr,
                self.scratch.residual.device_ptr(), self.scratch.h.device_ptr(), ctrl_ptr,
                mlp_tape, tap_dst, tap_slot,
                w, h,
            )?;
        } else if spec.tap_dflash {
            if let Some(slot) = tap_slot_opt {
                self.sconv_k.copy_f32_to_dflash_tap_bf16(
                    stream,
                    self.scratch.h.device_ptr(),
                    self.fast.dflash_tap_w16.device_ptr(),
                    slot,
                    1,
                    h,
                )?;
            }
        }

        Ok(())
    }

    pub fn clear_decode_graphs(&mut self) {
        self.fast.graphs.clear();
        self.fast.spec_graphs.clear();
        self.fast.ms_graphs.clear();
        self.fast.ms_graph_lru.clear();
    }

    /// Capture (or reuse cached) bucketed single-step CUDA Graph (`W in {1, 8, 12, 16}`)
    /// with Blackwell PDL and optional CUDA 12.4+ Conditional `IF` guard node.
    pub fn ensure_decode_graph(
        &mut self,
        w: usize,
        global_splits: usize,
        swa_splits: usize,
        use_if_guard: bool,
    ) -> Result<()> {
        let key = (w, global_splits, swa_splits, use_if_guard, self.active_bank_id);
        if self.fast.graphs.contains_key(&key) {
            return Ok(());
        }
        // Capture on a dedicated temporary stream so we never leave self.stream in capture state on error
        let cap_stream = self.create_capture_stream()?;
        let graph = if use_if_guard {
            let ctrl_ptr = self.fast.ctrl.device_ptr();
            GuardedStepGraph::capture_if_guarded(
                &self.ctx,
                &cap_stream,
                |s, h| self.fast_k.step_guard_eval(s, ctrl_ptr, h),
                |s, _h| {
                    self.emit_decode_step_fast(s, w, global_splits, swa_splits, true)
                        .map_err(|e| crate::ffi::CudaError::InvalidArgument(e.to_string()))
                },
            )?
        } else {
            GuardedStepGraph::capture_plain(&self.ctx, &cap_stream, |s| {
                self.emit_decode_step_fast(s, w, global_splits, swa_splits, true)
                    .map_err(|e| crate::ffi::CudaError::InvalidArgument(e.to_string()))
            })?
        };
        self.fast.graphs.insert(key, graph);
        Ok(())
    }

    pub fn decode_graph_node_count(
        &self,
        w: usize,
        global_splits: usize,
        swa_splits: usize,
        use_if_guard: bool,
    ) -> Option<usize> {
        self.fast
            .graphs
            .get(&(w, global_splits, swa_splits, use_if_guard, self.active_bank_id))
            .map(|g| g.body_node_count())
    }

    /// Launch a cached single-step CUDA Graph onto `self.stream` (ZERO host sync!).
    pub fn launch_decode_graph(
        &self,
        w: usize,
        global_splits: usize,
        swa_splits: usize,
        use_if_guard: bool,
    ) -> Result<()> {
        let key = (w, global_splits, swa_splits, use_if_guard, self.active_bank_id);
        let g = self
            .fast
            .graphs
            .get(&key)
            .with_context(|| format!("decode graph {:?} not captured yet", key))?;
        g.launch(&self.stream)?;
        Ok(())
    }

    /// Execute one fast decode step (non-graph) and return `log_softmax` FP32 for each token `0..W`
    /// so we can cross-check numerical parity of the fast decode path against the BF16 oracle!
    pub fn decode_step_fast_logprobs(
        &mut self,
        tokens: &[u32],
        global_splits: usize,
        swa_splits: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let w = tokens.len();
        self.prepare_decode_ctrl(tokens, 1)?;
        self.emit_decode_step_fast(&self.stream, w, global_splits, swa_splits, true)?;
        let ctrl = self.sync_and_read_ctrl()?;
        assert_eq!(ctrl.steps_done, 1);

        let vocab = self.cfg.text_config.unpadded_vocab_size;
        let mut all_logits = vec![0.0f32; w * vocab];
        let api = self.ctx.driver_api();
        unsafe {
            api.check(
                "cuMemcpyDtoH_v2(fast_logits)",
                (api.cuMemcpyDtoH_v2)(
                    all_logits.as_mut_ptr() as *mut std::ffi::c_void,
                    self.scratch.logits_f32,
                    all_logits.len() * 4,
                ),
            )?;
        }
        let mut out = Vec::with_capacity(w);
        for t in 0..w {
            out.push(genesis_core::log_softmax_f32(&all_logits[t * vocab..(t + 1) * vocab]));
        }
        Ok(out)
    }

    // ========================================================================
    // Phase 3D: Native DFlash 2 Drafter + Transactional W<=16 Linear/Tree Verify
    //           + Real Diverse-Token Decode Benchmark
    // ========================================================================

    pub fn attach_dflash2(&mut self, dflash_dir: impl AsRef<Path>) -> Result<()> {
        self.attach_dflash2_with_precision(dflash_dir, false)
    }

    pub fn attach_dflash2_with_precision(
        &mut self,
        dflash_dir: impl AsRef<Path>,
        use_nvfp4_weights: bool,
    ) -> Result<()> {
        self.attach_dflash2_with_opts(dflash_dir, use_nvfp4_weights, None)
    }

    pub fn attach_dflash2_with_opts(
        &mut self,
        dflash_dir: impl AsRef<Path>,
        use_nvfp4_weights: bool,
        slot_kv_window: Option<usize>,
    ) -> Result<()> {
        let unpadded_vocab = self.cfg.text_config.unpadded_vocab_size;
        let h = self.cfg.text_config.hidden_size;
        let mut drafter = DFlash2Drafter::load_with_opts(
            &self.ctx,
            dflash_dir,
            unpadded_vocab,
            use_nvfp4_weights,
            slot_kv_window,
        )?;
        // Attach drafter-only 4-bit offset-scale NVFP4 LM head (~234 MiB, cuts draft LM head ~2x!)
        // while keeping the target verifier LM head independent!
        let base_store = SafetensorsStore::open_from_dir(&self.model_dir)?;
        let unembed_bf16 = read_bf16_slice(&base_store, "model.llm.unembed.weight")?;
        let shortlist =
            genesis_core::tokenizer::build_ascii_vocab_shortlist(&self.model_dir, unpadded_vocab);
        drafter.attach_nvfp4_lm_head(
            &self.ctx,
            &unembed_bf16[..unpadded_vocab * h],
            unpadded_vocab,
            h,
            shortlist.as_ref(),
        )?;
        let tap_buf = self.ctx.alloc_zeroed::<u16>(2112 * 4 * h)?;
        self.engine_alloc_bytes += drafter.vram_bytes() + tap_buf.byte_len();
        self.dflash2 = Some(drafter);
        self.dflash_tap_prefill = Some(tap_buf);
        self.fast.spec_graphs.clear();
        self.fast.ms_graphs.clear();
        self.fast.ms_graph_lru.clear();
        Ok(())
    }

    #[inline]
    pub fn dflash2_tokens_in_shortlist(&self, tokens: &[u32]) -> bool {
        self.dflash2
            .as_ref()
            .is_some_and(|df| df.tokens_in_shortlist(tokens))
    }

    #[inline]
    pub fn set_dflash2_allow_shortlist(&mut self, allow: bool) {
        if let Some(ref mut df) = self.dflash2 {
            df.set_allow_shortlist(allow);
        }
    }

    fn dflash_target_lm_ptrs(&self) -> Result<(u64, u64)> {
        let df = self.dflash2.as_ref().context("DFlash 2 drafter not attached")?;
        if df.opts.use_nvfp4_lm_head && df.has_nvfp4_lm_head() {
            // Drafter uses its own NVFP4 LM head; return a stable sentinel key per target unembed
            return Ok(match &self.weights.unembed {
                UnembedWeights::RowFp8 { q_e4m3, row_scales } => {
                    (q_e4m3.device_ptr(), row_scales.device_ptr())
                }
                UnembedWeights::Nvfp4 { packed_q, .. } => (packed_q.device_ptr(), 0u64),
                _ => (0u64, 0u64),
            });
        }
        match &self.weights.unembed {
            UnembedWeights::RowFp8 { q_e4m3, row_scales } => {
                Ok((q_e4m3.device_ptr(), row_scales.device_ptr()))
            }
            _ => bail!("DFlash 2 drafter requires RowFP8 target LM head or NVFP4 drafter LM head"),
        }
    }

    pub fn dflash2(&self) -> Option<&DFlash2Drafter> {
        self.dflash2.as_ref()
    }

    pub fn dflash2_mut(&mut self) -> Option<&mut DFlash2Drafter> {
        self.dflash2.as_mut()
    }

    pub fn set_dflash2_fc_bank1(&mut self, w_bf16: &[u16]) -> Result<usize> {
        let df = self.dflash2.as_mut().context("DFlash 2 drafter not attached")?;
        df.set_fc_w_bank1(&self.ctx, w_bf16)
    }

    pub fn clear_dflash2_fc_bank1(&mut self) {
        if let Some(ref mut df) = self.dflash2 {
            df.clear_fc_w_bank1();
        }
    }

    // ========================================================================
    // Phase 3E: Dual Pre-Merged Per-Row FP8 Attention Banks (`adapters/pi-adapted`)
    //   - Bank 0: Base `inkling-2-mini` (`self.weights.layers`, 0 extra VRAM, 100% bit-identical!)
    //   - Bank 1+: FP32-merged `W_merged = W_base_f32 + scale * (B @ A)` per physical layer 0..23
    //     freshly quantized to `self.dense_prec` (`~432.7 MiB` Per-Row FP8, `0.00 us/step` tax!)
    //   - Switching Bank 0 <-> Bank 1 takes `< 1 us` via immutable bank-keyed CUDA Graphs!
    // ========================================================================

    #[inline]
    fn attn_mats(&self, layer_idx: usize) -> (&DenseMatrix, &DenseMatrix, &DenseMatrix, &DenseMatrix) {
        if self.active_bank_id == 0 {
            let lw = &self.weights.layers[layer_idx];
            (&lw.wq, &lw.wk, &lw.wv, &lw.wo)
        } else {
            let bl = &self.adapter_banks[self.active_bank_id - 1].layers[layer_idx];
            (&bl.wq, &bl.wk, &bl.wv, &bl.wo)
        }
    }

    /// Load a PEFT LoRA attention adapter (`adapter_config.json` + `adapter_model.safetensors`),
    /// merge `W_base_f32 + scale * (B @ A)` ONCE in FP32 across physical layers `0..23`,
    /// freshly quantize to `self.dense_prec` (Per-Row FP8 + TMA descriptors or BF16 reference),
    /// and register it as a side-by-side immutable attention bank (`bank_id >= 1`).
    pub fn attach_lora_adapter_bank(
        &mut self,
        adapter_dir: impl AsRef<Path>,
        name: impl Into<String>,
    ) -> Result<AdapterBankInfo> {
        let t0 = Instant::now();
        let num_layers = self.cfg.text_config.num_hidden_layers;
        let adapter = LoraAttnAdapter::load_from_dir(adapter_dir.as_ref(), num_layers)?;
        let base_store = SafetensorsStore::open_from_dir(&self.model_dir)?;

        let mut layers = Vec::with_capacity(num_layers);
        let mut alloc_bytes = 0usize;
        for l in 0..num_layers {
            let p = format!("model.llm.layers.{l}.attn");
            let la = &adapter.layers[l];
            let (wq, bq) = load_merged_dense_matrix(
                &self.ctx, &base_store, &format!("{p}.wq_du.weight"), &la.q_proj, adapter.scale, self.dense_prec,
            )?;
            let (wk, bk) = load_merged_dense_matrix(
                &self.ctx, &base_store, &format!("{p}.wk_dv.weight"), &la.k_proj, adapter.scale, self.dense_prec,
            )?;
            let (wv, bv) = load_merged_dense_matrix(
                &self.ctx, &base_store, &format!("{p}.wv_dv.weight"), &la.v_proj, adapter.scale, self.dense_prec,
            )?;
            let (wo, bo) = load_merged_dense_matrix(
                &self.ctx, &base_store, &format!("{p}.wo_ud.weight"), &la.o_proj, adapter.scale, self.dense_prec,
            )?;
            alloc_bytes += bq + bk + bv + bo;
            layers.push(AttnBankLayer { wq, wk, wv, wo });
        }

        let bank_id = self.adapter_banks.len() + 1;
        let base_rev = format!("dense={:?},lm={:?}", self.dense_prec, self.lm_head_prec);
        let namespace_hash = adapter.radix_namespace_id(&base_rev);
        let info = AdapterBankInfo {
            bank_id,
            name: name.into(),
            namespace_hash,
            vram_bytes: alloc_bytes,
            rank: adapter.config.r,
            scale: adapter.scale,
            total_tensors: adapter.total_tensors,
        };
        self.engine_alloc_bytes += alloc_bytes;
        self.adapter_banks.push(AdapterBank { info: info.clone(), layers });
        tracing::info!(
            bank_id = info.bank_id,
            name = %info.name,
            elapsed_s = format_args!("{:.2}", t0.elapsed().as_secs_f64()),
            dense = ?self.dense_prec,
            tensors = info.total_tensors,
            rank = info.rank,
            scale = info.scale,
            vram_mib = format_args!("{:.1}", info.vram_bytes as f64 / (1024.0 * 1024.0)),
            ns = format_args!("0x{:016x}", info.namespace_hash),
            "LoRA Adapter Bank attached"
        );
        Ok(info)
    }

    /// Switch active attention bank (`0` = base `inkling-2-mini`, `1..=N` = attached LoRA bank).
    /// Immutable per-step switch (`< 1 us`, `0.00 us/step` runtime overhead, zero pointer mutation!).
    pub fn set_active_adapter_bank(&mut self, bank_id: usize) -> Result<()> {
        if bank_id > self.adapter_banks.len() {
            bail!(
                "adapter bank_id {bank_id} out of range (attached banks: 0..={})",
                self.adapter_banks.len()
            );
        }
        self.active_bank_id = bank_id;
        Ok(())
    }

    pub fn active_adapter_bank(&self) -> usize {
        self.active_bank_id
    }

    /// Global-8 Radix KV namespace ID for the currently active attention bank (guarantees zero KV collisions!).
    pub fn active_radix_namespace(&self) -> u64 {
        self.radix_namespace_for_bank(self.active_bank_id)
    }

    pub fn radix_namespace_for_bank(&self, bank_id: usize) -> u64 {
        if bank_id == 0 {
            0x4241_5345_5F42_4B30u64 ^ ((self.dense_prec as u64) << 8) ^ (self.lm_head_prec as u64)
        } else {
            self.adapter_banks[bank_id - 1].info.namespace_hash
        }
    }

    /// O(prompt / 64) read-only Radix prefix match length for SRPF voice-preemption classification.
    pub fn radix_prefix_match_len(&self, prompt: &[u32], bank_id: usize) -> usize {
        let Some(ref r) = self.radix else {
            return 0;
        };
        let ns = self.radix_namespace_for_bank(bank_id);
        r.mgr.match_prefix(ns, prompt, true).matched_tokens
    }

    pub fn adapter_bank_info(&self, bank_id: usize) -> Option<&AdapterBankInfo> {
        if bank_id == 0 {
            None
        } else {
            self.adapter_banks.get(bank_id - 1).map(|b| &b.info)
        }
    }

    pub fn set_dflash_tap_mode(&mut self, mode: u8) {
        if self.dflash_tap_mode != mode {
            self.dflash_tap_mode = mode;
            self.fast.spec_graphs.clear();
        self.fast.ms_graphs.clear();
        self.fast.ms_graph_lru.clear();
        }
    }

    pub fn eos_token_id(&self) -> u32 {
        self.cfg.eos_token_id
    }

    pub fn unpadded_vocab_size(&self) -> usize {
        self.cfg.text_config.unpadded_vocab_size
    }

    /// Ultra-fast CUDA-Graphed greedy DFlash 2 draft block (`<= 0.45 ms`, copies back ONLY 32 bytes!).
    pub fn draft_dflash2_greedy(&mut self, anchor_token: u32, block_size: usize) -> Result<Vec<u32>> {
        let (lm_q, lm_s) = self.dflash_target_lm_ptrs()?;
        let embed_ptr = self.weights.embed.device_ptr();
        let embed_norm_ptr = self.weights.embed_norm.device_ptr();
        let unpadded_vocab = self.cfg.text_config.unpadded_vocab_size;
        let seq_len = self.seq_len;
        let df = self.dflash2.as_mut().context("DFlash 2 drafter not attached")?;
        df.draft_block_greedy(
            &self.ctx,
            &self.stream,
            &self.fast_k,
            embed_ptr,
            embed_norm_ptr,
            lm_q,
            lm_s,
            unpadded_vocab,
            anchor_token,
            seq_len,
            block_size,
        )
    }

    /// Draft a parallel block of `block_size` tokens (`tokens[0] = anchor_token`, `tokens[1..block_size]` drafted)
    /// returning full candidate IDs, selector logits, raw logits, and h_proj (for sampled & 2-branch tree modes).
    pub fn draft_dflash2_block(&mut self, anchor_token: u32, block_size: usize) -> Result<DraftBlockOutput> {
        let (lm_q, lm_s) = self.dflash_target_lm_ptrs()?;
        let embed_ptr = self.weights.embed.device_ptr();
        let embed_norm_ptr = self.weights.embed_norm.device_ptr();
        let unpadded_vocab = self.cfg.text_config.unpadded_vocab_size;
        let seq_len = self.seq_len;
        let df = self.dflash2.as_mut().context("DFlash 2 drafter not attached")?;
        df.draft_block(
            &self.ctx,
            &self.stream,
            &self.fast_k,
            embed_ptr,
            embed_norm_ptr,
            lm_q,
            lm_s,
            unpadded_vocab,
            anchor_token,
            seq_len,
            block_size,
        )
    }

    /// Wave 8D-A: Batched Hop-2 Conditioned-Fork DFlash 2 pass for the resident sequence.
    pub fn draft_dflash2_conditioned_fork(
        &mut self,
        anchor_token: u32,
        branch_toks: &[u32],
        block_size: usize,
    ) -> Result<Vec<DraftBlockOutput>> {
        let (lm_q, lm_s) = self.dflash_target_lm_ptrs()?;
        let embed_ptr = self.weights.embed.device_ptr();
        let embed_norm_ptr = self.weights.embed_norm.device_ptr();
        let unpadded_vocab = self.cfg.text_config.unpadded_vocab_size;
        let seq_len = self.seq_len;
        let df = self.dflash2.as_mut().context("DFlash 2 drafter not attached")?;
        df.draft_conditioned_fork(
            &self.ctx,
            &self.stream,
            &self.fast_k,
            embed_ptr,
            embed_norm_ptr,
            lm_q,
            lm_s,
            unpadded_vocab,
            anchor_token,
            branch_toks,
            seq_len,
            block_size,
        )
    }

    /// Wave 8D-C: Compute the per-token 128-bit Top-12 Layer-0 MoE expert sketch (`[unpadded_vocab]`,
    /// ~3.05 MiB host RAM, 0 persistent VRAM) on GPU in `< 2 ms` once at startup.
    pub fn build_moe_set_cover_sketch(&self) -> Result<Vec<u128>> {
        let vocab = self.cfg.text_config.unpadded_vocab_size;
        let eps = self.cfg.text_config.rms_norm_eps as f32;
        let l0 = &self.weights.layers[0];
        let d_out = self.ctx.alloc_zeroed::<u64>(vocab * 2)?;
        self.fast_k.build_moe_sketch_u128(
            &self.stream,
            self.weights.embed.device_ptr(),
            self.weights.embed_norm.device_ptr(),
            l0.mlp_norm.device_ptr(),
            l0.router_w.device_ptr(),
            l0.router_bias.device_ptr(),
            d_out.device_ptr(),
            vocab,
            eps,
        )?;
        self.stream.synchronize()?;
        let raw = d_out.to_vec()?;
        let mut out = Vec::with_capacity(vocab);
        for v in 0..vocab {
            let lo = raw[v * 2] as u128;
            let hi = raw[v * 2 + 1] as u128;
            out.push(lo | (hi << 64));
        }
        Ok(out)
    }

    /// Lazily build and cache the Layer-0 MoE Set-Cover 128-bit sketch on host RAM (`~3.05 MiB`, 0 VRAM).
    pub fn ensure_moe_set_cover_sketch(&mut self) -> Result<&[u128]> {
        if self.moe_sketch_u128.is_none() {
            let sketch = self.build_moe_set_cover_sketch()?;
            self.moe_sketch_u128 = Some(sketch);
        }
        Ok(self.moe_sketch_u128.as_deref().unwrap())
    }

    /// Borrow cached MoE Set-Cover sketch without mutating `self` (call `ensure_moe_set_cover_sketch` first).
    #[inline]
    pub fn moe_set_cover_sketch(&self) -> Option<&[u128]> {
        self.moe_sketch_u128.as_deref()
    }

    /// Prefill a full prompt (chunked by `max_chunk`), populate DFlash 2's 5-layer KV ring
    /// automatically if attached, and return the final token's FP32 softcapped logits `[unpadded_vocab]`.
    pub fn prefill_prompt_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            bail!("prefill_prompt_logits requires at least 1 token");
        }
        let max_c = self.scratch.max_chunk;
        let total = tokens.len();
        let mut off = 0usize;
        let empty = HashSet::new();
        while off + max_c < total {
            let chunk = &tokens[off..off + max_c];
            self.forward_chunk_internal(chunk, &empty, None)?;
            off += max_c;
        }
        // Final chunk: compute logits for the very last token only
        let last_chunk = &tokens[off..total];
        let t = last_chunk.len();
        let start_pos = self.seq_len;
        let last_abs = (start_pos + t - 1) as u32;
        let mut sample_pos = HashSet::new();
        sample_pos.insert(last_abs);

        // Run final chunk without losing raw logits — compute directly and copy raw FP32 logits!
        self.forward_chunk_internal(last_chunk, &sample_pos, None)?;
        // Note: forward_chunk_internal left the last token's softcapped FP32 logits in self.scratch.logits_f32!
        let vocab = self.cfg.text_config.unpadded_vocab_size;
        let mut logits = vec![0.0f32; vocab];
        let api = self.ctx.driver_api();
        unsafe {
            api.check(
                "cuMemcpyDtoH_v2(prefill_last_logits)",
                (api.cuMemcpyDtoH_v2)(
                    logits.as_mut_ptr() as *mut std::ffi::c_void,
                    self.scratch.logits_f32,
                    vocab * 4,
                ),
            )?;
        }
        Ok(logits)
    }

    /// Diagnostic helper: prefill `tokens` (`<= max_chunk`) from `seq_len == 0` and return the
    /// 4 tapped target hidden states `[T, 4, H]` BF16 captured according to `dflash_tap_mode`.
    pub fn capture_prefill_taps_bf16(&mut self, tokens: &[u32]) -> Result<Vec<u16>> {
        let t = tokens.len();
        if t == 0 || t > self.scratch.max_chunk {
            bail!("capture_prefill_taps_bf16 requires 1 <= T <= {}", self.scratch.max_chunk);
        }
        let h = self.cfg.text_config.hidden_size;
        if self.dflash_tap_prefill.is_none() {
            self.dflash_tap_prefill = Some(self.ctx.alloc_zeroed::<u16>(self.scratch.max_chunk * 4 * h)?);
        }
        let empty = HashSet::new();
        self.forward_chunk_internal(tokens, &empty, None)?;
        self.stream.synchronize()?;
        let all = self.dflash_tap_prefill.as_ref().unwrap().to_vec()?;
        Ok(all[..t * 4 * h].to_vec())
    }

    /// Diagnostic helper: run the target model's exact LM head (+ softcap) on `[rows, H]` BF16 hidden states.
    pub fn eval_lm_head_from_bf16_hidden(&mut self, h_bf16: &[u16], rows: usize) -> Result<Vec<f32>> {
        let h = self.cfg.text_config.hidden_size;
        let vocab = self.cfg.text_config.unpadded_vocab_size;
        if rows == 0 || rows > 64 || h_bf16.len() != rows * h {
            bail!("eval_lm_head_from_bf16_hidden bad shape rows={rows}, len={}", h_bf16.len());
        }
        let softcap = self.cfg.text_config.final_logit_softcapping as f32;
        let d_x = self.ctx.alloc_from_slice(h_bf16)?;
        let d_out = self.ctx.alloc_zeroed::<f32>(rows * vocab)?;
        match &self.weights.unembed {
            UnembedWeights::RowFp8 { q_e4m3, row_scales } => {
                self.dflash_k.lm_head_rowfp8_strip64_bf16(
                    &self.stream,
                    d_x.device_ptr(),
                    q_e4m3.device_ptr(),
                    row_scales.device_ptr(),
                    softcap,
                    d_out.device_ptr(),
                    rows,
                    vocab,
                    h,
                )?;
            }
            _ => {
                self.lm_head_f32_softcap(&self.stream, d_x.device_ptr(), d_out.device_ptr(), rows)?;
            }
        }
        self.stream.synchronize()?;
        Ok(d_out.to_vec()?)
    }

    /// Diagnostic helper: look up target token embeddings `[T, H]` BF16 (optionally applying `embed_norm`).
    pub fn embed_tokens_bf16(&mut self, tokens: &[u32], apply_embed_norm: bool) -> Result<Vec<u16>> {
        let t = tokens.len();
        let h = self.cfg.text_config.hidden_size;
        let eps = self.cfg.text_config.rms_norm_eps as f32;
        let d_toks = self.ctx.alloc_from_slice(tokens)?;
        let d_f32 = self.ctx.alloc_zeroed::<f32>(t * h)?;
        if apply_embed_norm {
            self.elem_k.embed_norm_lookup(
                &self.stream,
                d_toks.device_ptr(),
                self.weights.embed.device_ptr(),
                self.weights.embed_norm.device_ptr(),
                d_f32.device_ptr(),
                t,
                h,
                eps,
            )?;
        } else {
            // Copy raw BF16 rows from embed table directly via a 1-weight unit norm? Simpler: read directly if VRAM
            let d_ones = self.ctx.alloc_from_slice(&vec![0x3F80u16; h])?;
            let _ = d_ones;
            // Read directly from embed buffer row-by-row on host
            let mut out = vec![0u16; t * h];
            let api = self.ctx.driver_api();
            for (i, &tok) in tokens.iter().enumerate() {
                let src = self.weights.embed.device_ptr() + (tok as u64) * (h as u64) * 2;
                unsafe {
                    api.check(
                        "cuMemcpyDtoH_v2(embed_row)",
                        (api.cuMemcpyDtoH_v2)(
                            out[i * h..].as_mut_ptr() as *mut std::ffi::c_void,
                            src,
                            h * 2,
                        ),
                    )?;
                }
            }
            return Ok(out);
        }
        self.stream.synchronize()?;
        let f32_vals = d_f32.to_vec()?;
        Ok(f32_vals.into_iter().map(|v| half::bf16::from_f32(v).to_bits()).collect())
    }

    /// Run a single-token baseline decode step (`W = 1`) and return its FP32 softcapped logits `[unpadded_vocab]`.
    /// Commits KV + `sconv4` + optional DFlash 2 tap immediately (`self.seq_len += 1`).
    pub fn decode_step_w1_logits(&mut self, token: u32, update_dflash_taps: bool) -> Result<Vec<f32>> {
        let prev_seq = self.seq_len;
        let g_splits = if prev_seq >= 65536 {
            32
        } else if prev_seq > 512 {
            16
        } else {
            1
        };
        let s_splits = 1usize;
        self.prepare_decode_ctrl(&[token], 1)?;
        let spec = SpecExecMode {
            use_sconv_tape: false,
            tap_dflash: update_dflash_taps && self.dflash2.is_some(),
            is_tree: false,
        };
        self.emit_decode_step_fast_mode(&self.stream, 1, g_splits, s_splits, false, spec)?;
        if spec.tap_dflash {
            if let Some(ref mut df) = self.dflash2 {
                df.append_target_taps(
                    &self.ctx,
                    &self.stream,
                    self.fast.dflash_tap_w16.device_ptr(),
                    prev_seq,
                    1,
                    self.active_bank_id,
                )?;
            }
        }
        self.stream.synchronize()?;
        self.seq_len = prev_seq + 1;

        let vocab = self.cfg.text_config.unpadded_vocab_size;
        let mut logits = vec![0.0f32; vocab];
        let api = self.ctx.driver_api();
        unsafe {
            api.check(
                "cuMemcpyDtoH_v2(w1_logits)",
                (api.cuMemcpyDtoH_v2)(
                    logits.as_mut_ptr() as *mut std::ffi::c_void,
                    self.scratch.logits_f32,
                    vocab * 4,
                ),
            )?;
        }
        Ok(logits)
    }

    /// CUDA-graphed live single-token decode (`W = 1`) with device-resident argmax or GPU Gumbel-Max CRN!
    /// Copies back ONLY 4 bytes via pinned staging instead of 800 KB of logits + CPU argmax.
    /// Commits KV + `sconv4` + optional DFlash 2 tap immediately (`self.seq_len += 1`).
    pub fn decode_step_w1_sampled(
        &mut self,
        token: u32,
        cfg: SampleConfig,
        update_dflash_taps: bool,
    ) -> Result<u32> {
        let prev_seq = self.seq_len;
        let vocab = self.cfg.text_config.unpadded_vocab_size;
        let g_splits = if prev_seq >= 65536 {
            32
        } else if prev_seq > 512 {
            16
        } else {
            1
        };
        let s_splits = 1usize;
        let tap_df = update_dflash_taps && self.dflash2.is_some();
        let is_greedy = cfg.temperature <= 1e-6;
        self.prepare_decode_ctrl(&[token], 1)?;

        if !is_greedy {
            let sctrl = SampleControlBlock {
                seed: cfg.seed,
                temperature: cfg.temperature,
                top_p: cfg.top_p,
            };
            unsafe {
                self.fast.sample_ctrl.copy_from_host_async(&self.stream, &[sctrl])?;
                self.fast
                    .sample_pos_ids
                    .copy_from_host_async(&self.stream, &[prev_seq as i32])?;
            }
        }

        // Capture & replay a full CUDA graph for RowFP8 dense; fall back to eager for non-RowFP8 dense.
        if self.dense_prec == DensePrecision::Fp8 {
            let mode_u8 = if is_greedy { 3u8 } else { 4u8 };
            let key = (1usize, g_splits, s_splits, tap_df, mode_u8, false, self.active_bank_id);
            if !self.fast.spec_graphs.contains_key(&key) {
                let cap_stream = self.create_capture_stream()?;
                let spec = SpecExecMode {
                    use_sconv_tape: false,
                    tap_dflash: tap_df,
                    is_tree: false,
                };
                let graph = GuardedStepGraph::capture_plain(&self.ctx, &cap_stream, |s| {
                    self.emit_decode_step_fast_mode(s, 1, g_splits, s_splits, false, spec)
                        .map_err(|e| crate::ffi::CudaError::InvalidArgument(e.to_string()))?;
                    if is_greedy {
                        self.dflash_k.batch_argmax(
                            s,
                            self.scratch.logits_f32,
                            self.fast.batch_argmax_pv.device_ptr(),
                            self.fast.batch_argmax_pi.device_ptr(),
                            self.fast.batch_argmax_out.device_ptr(),
                            1,
                            vocab,
                        )
                    } else {
                        self.dflash_k.batch_gumbel_topp_sample(
                            s,
                            self.scratch.logits_f32,
                            self.fast.sample_pos_ids.device_ptr(),
                            self.fast.sample_ctrl.device_ptr(),
                            self.fast.batch_argmax_out.device_ptr(),
                            1,
                            vocab,
                        )
                    }
                })?;
                self.fast.spec_graphs.insert(key, graph);
            }
            self.fast.spec_graphs.get(&key).unwrap().launch(&self.stream)?;
        } else {
            let spec = SpecExecMode {
                use_sconv_tape: false,
                tap_dflash: tap_df,
                is_tree: false,
            };
            self.emit_decode_step_fast_mode(&self.stream, 1, g_splits, s_splits, false, spec)?;
            if is_greedy {
                self.dflash_k.batch_argmax(
                    &self.stream,
                    self.scratch.logits_f32,
                    self.fast.batch_argmax_pv.device_ptr(),
                    self.fast.batch_argmax_pi.device_ptr(),
                    self.fast.batch_argmax_out.device_ptr(),
                    1,
                    vocab,
                )?;
            } else {
                self.dflash_k.batch_gumbel_topp_sample(
                    &self.stream,
                    self.scratch.logits_f32,
                    self.fast.sample_pos_ids.device_ptr(),
                    self.fast.sample_ctrl.device_ptr(),
                    self.fast.batch_argmax_out.device_ptr(),
                    1,
                    vocab,
                )?;
            }
        }

        if tap_df {
            if let Some(ref mut df) = self.dflash2 {
                df.append_target_taps(
                    &self.ctx,
                    &self.stream,
                    self.fast.dflash_tap_w16.device_ptr(),
                    prev_seq,
                    1,
                    self.active_bank_id,
                )?;
            }
        }

        // Async zero-staging pinned D2H of 4 bytes BEFORE stream sync!
        unsafe {
            self.ctx.memcpy_dtoh_async(
                &self.stream,
                self.fast.pinned_out_u32.as_mut_ptr() as *mut u8,
                self.fast.batch_argmax_out.device_ptr(),
                4,
            )?;
        }
        self.stream.synchronize()?;
        self.seq_len = prev_seq + 1;
        let tok = self.fast.pinned_out_u32.as_slice()[0];
        if (tok as usize) >= vocab {
            bail!("W=1 GPU sampler produced out-of-range token id {tok} (vocab={vocab})");
        }
        Ok(tok)
    }

    #[inline]
    fn decode_qpack_splits(seq: usize) -> (usize, usize) {
        static QPACK_MIN_CTX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let min_ctx = *QPACK_MIN_CTX.get_or_init(|| {
            std::env::var("GENESIS_QPACK_MIN_CTX")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(128)
        });
        let g = if seq >= 32768 {
            32
        } else if seq > 512 {
            16
        } else if seq > min_ctx {
            4
        } else {
            1
        };
        let s = if seq > 512 {
            8
        } else if seq > min_ctx {
            4
        } else {
            1
        };
        (g, s)
    }

    /// Validate all caller-supplied speculative verification inputs BEFORE touching CUDA staging or DMA!
    fn validate_spec_batch(
        &self,
        caller: &str,
        slots: &[TokenSlotDesc],
        tree_mask: Option<&[u32]>,
        descs: Option<&[LeviathanRowDesc]>,
    ) -> Result<()> {
        let w = slots.len();
        if !(2..=16).contains(&w) {
            bail!("{caller} requires W in 2..=16, got {w}");
        }
        let max_cap = self.max_pages * 64;
        if self.seq_len + w > max_cap {
            bail!("{caller} seq {} + {w} exceeds KV capacity {max_cap}", self.seq_len);
        }
        let vocab = self.cfg.text_config.vocab_size as u32;
        for (i, s) in slots.iter().enumerate() {
            if s.token_id >= vocab {
                bail!("{caller} slot[{i}].token_id={} >= vocab_size={vocab}", s.token_id);
            }
            if s.position < 0 || (s.position as usize) >= max_cap {
                bail!("{caller} slot[{i}].position={} out of bounds [0, {max_cap})", s.position);
            }
            for (ai, anc) in [s.anc1, s.anc2, s.anc3].into_iter().enumerate() {
                if anc < -4 || anc >= w as i32 {
                    bail!("{caller} slot[{i}].anc{}={anc} out of bounds [-4, {w})", ai + 1);
                }
            }
        }
        if let Some(tmask) = tree_mask {
            if tmask.len() != w {
                bail!("{caller} tree_mask len {} != w {w}", tmask.len());
            }
            let valid_bits = if w == 32 { u32::MAX } else { (1u32 << w) - 1 };
            for (i, &m) in tmask.iter().enumerate() {
                if (m & !valid_bits) != 0 {
                    bail!("{caller} tree_mask[{i}]=0x{m:x} has bits outside [0, {w})");
                }
            }
        }
        if let Some(ds) = descs {
            if ds.len() != w {
                bail!("{caller} descs len {} != w {w}", ds.len());
            }
            for (i, d) in ds.iter().enumerate() {
                if d.n_q > 16 {
                    bail!("{caller} descs[{i}].n_q={} exceeds max 16", d.n_q);
                }
                if d.num_children > 4 {
                    bail!("{caller} descs[{i}].num_children={} exceeds max 4", d.num_children);
                }
            }
        }
        Ok(())
    }

    /// Ultra-fast CUDA-Graphed greedy speculative verification: runs 48 visits + LM head + GPU batch_argmax
    /// and copies back ONLY `W * 4` bytes (32–64 bytes instead of 6.4 MB!!).
    pub fn verify_spec_batch_greedy(
        &mut self,
        slots: &[TokenSlotDesc],
        tree_mask: Option<&[u32]>,
    ) -> Result<Vec<u32>> {
        self.validate_spec_batch("verify_spec_batch_greedy", slots, tree_mask, None)?;
        let w = slots.len();
        if self.dense_prec != DensePrecision::Fp8 {
            bail!(
                "speculative taped verification requires --dense fp8 (RowFP8); got {:?}",
                self.dense_prec
            );
        }
        let seq = self.seq_len;
        self.fast.last_verified_w = w;
        let ctrl = StepControlBlock {
            active: 1,
            seq_len: seq as i32,
            batch_w: w as i32,
            eos_token_id: self.cfg.eos_token_id,
            last_token_id: slots[0].token_id,
            steps_done: 0,
            max_steps: 1,
            ring_cap: self.ring_cap as i32,
            cond_handle: 0,
        };
        self.fast.pinned_ctrl.as_mut_slice()[0] = ctrl;
        {
            let ps = self.fast.pinned_slots.as_mut_slice();
            ps[..w].copy_from_slice(slots);
            for slot in &mut ps[w..16] {
                *slot = TokenSlotDesc::default();
            }
        }
        unsafe {
            self.fast.ctrl.copy_from_host_async(&self.stream, self.fast.pinned_ctrl.as_slice())?;
            self.fast.slots.copy_from_host_async(&self.stream, self.fast.pinned_slots.as_slice())?;
        }

        let tap_df = self.dflash2.is_some();
        let (g_splits, s_splits) = Self::decode_qpack_splits(seq);
        let vocab = self.cfg.text_config.unpadded_vocab_size;

        let is_tree = if let Some(tmask) = tree_mask {
            let pm = self.fast.pinned_tree_mask.as_mut_slice();
            pm[..w].copy_from_slice(tmask);
            pm[w..16].fill(0);
            unsafe {
                self.fast.tree_mask.copy_from_host_async(&self.stream, self.fast.pinned_tree_mask.as_slice())?;
            }
            true
        } else {
            false
        };
        let key = (w, g_splits, s_splits, tap_df, 1u8, is_tree, self.active_bank_id);
        if !self.fast.spec_graphs.contains_key(&key) {
            let t_cap = Instant::now();
            let cap_stream = self.create_capture_stream()?;
            let spec = SpecExecMode {
                use_sconv_tape: true,
                tap_dflash: tap_df,
                is_tree,
            };
            let graph = GuardedStepGraph::capture_plain(&self.ctx, &cap_stream, |s| {
                self.emit_decode_step_fast_mode_ex(
                    s,
                    w,
                    g_splits,
                    s_splits,
                    false,
                    spec,
                    FastLmHeadMode::FusedArgmax {
                        out_ids: self.fast.batch_argmax_out.device_ptr(),
                    },
                )
                .map_err(|e| crate::ffi::CudaError::InvalidArgument(e.to_string()))
            })?;
            if std::env::var("GENESIS_LOG_CAPTURE").as_deref() == Ok("1") {
                tracing::info!(
                    ?key,
                    cap_ms = format_args!("{:.2}", t_cap.elapsed().as_secs_f64() * 1000.0),
                    "lazy spec_graph capture (greedy)"
                );
            }
            self.fast.spec_graphs.insert(key, graph);
        }
        self.fast.spec_graphs.get(&key).unwrap().launch(&self.stream)?;

        unsafe {
            self.ctx.memcpy_dtoh_async(
                &self.stream,
                self.fast.pinned_out_u32.as_mut_ptr() as *mut u8,
                self.fast.batch_argmax_out.device_ptr(),
                w * 4,
            )?;
        }
        self.stream.synchronize()?;
        let out = self.fast.pinned_out_u32.as_slice()[..w].to_vec();
        for &tok in &out {
            if (tok as usize) >= vocab {
                bail!("GPU argmax produced out-of-range token id {tok} (vocab={vocab})");
            }
        }
        Ok(out)
    }

    /// Ultra-fast CUDA-Graphed GPU-Side Exact Nucleus (`top_p`) + Gumbel-Max CRN speculative verification!
    /// Runs 48 visits + RowFP8 LM head + `batch_gumbel_topp_sample_kernel` INSIDE ONE CUDA GRAPH
    /// (for BOTH linear `tree_mask == None` AND 2-branch tree `tree_mask == Some(...)`!)
    /// and copies back ONLY `W * 4` bytes (32–64 bytes instead of 6.4–12.8 MB + 5 ms CPU sort!).
    pub fn verify_spec_batch_gumbel_gpu(
        &mut self,
        slots: &[TokenSlotDesc],
        tree_mask: Option<&[u32]>,
        cfg: SampleConfig,
    ) -> Result<Vec<u32>> {
        self.validate_spec_batch("verify_spec_batch_gumbel_gpu", slots, tree_mask, None)?;
        let w = slots.len();
        if self.dense_prec != DensePrecision::Fp8 {
            bail!(
                "speculative taped verification requires --dense fp8 (RowFP8); got {:?}",
                self.dense_prec
            );
        }
        let seq = self.seq_len;
        self.fast.last_verified_w = w;
        let ctrl = StepControlBlock {
            active: 1,
            seq_len: seq as i32,
            batch_w: w as i32,
            eos_token_id: self.cfg.eos_token_id,
            last_token_id: slots[0].token_id,
            steps_done: 0,
            max_steps: 1,
            ring_cap: self.ring_cap as i32,
            cond_handle: 0,
        };
        let mut padded_slots = [TokenSlotDesc::default(); 16];
        let mut pos_ids = [0i32; 16];
        for i in 0..w {
            padded_slots[i] = slots[i];
            pos_ids[i] = slots[i].position;
        }
        let scfg = SampleControlBlock {
            seed: cfg.seed,
            temperature: cfg.temperature,
            top_p: cfg.top_p,
        };
        self.fast.pinned_ctrl.as_mut_slice()[0] = ctrl;
        {
            let ps = self.fast.pinned_slots.as_mut_slice();
            ps[..w].copy_from_slice(slots);
            for slot in &mut ps[w..16] {
                *slot = TokenSlotDesc::default();
            }
        }
        self.fast.pinned_pos_ids.as_mut_slice()[..w].copy_from_slice(&pos_ids[..w]);
        self.fast.pinned_scfg.as_mut_slice()[0] = scfg;
        unsafe {
            self.fast.ctrl.copy_from_host_async(&self.stream, self.fast.pinned_ctrl.as_slice())?;
            self.fast.slots.copy_from_host_async(&self.stream, self.fast.pinned_slots.as_slice())?;
            self.fast.sample_pos_ids.copy_from_host_async(&self.stream, &self.fast.pinned_pos_ids.as_slice()[..w])?;
            self.fast.sample_ctrl.copy_from_host_async(&self.stream, self.fast.pinned_scfg.as_slice())?;
        }

        let tap_df = self.dflash2.is_some();
        let (g_splits, s_splits) = Self::decode_qpack_splits(seq);
        let vocab = self.cfg.text_config.unpadded_vocab_size;

        let is_tree = if let Some(tmask) = tree_mask {
            let pm = self.fast.pinned_tree_mask.as_mut_slice();
            pm[..w].copy_from_slice(tmask);
            pm[w..16].fill(0);
            unsafe {
                self.fast.tree_mask.copy_from_host_async(&self.stream, self.fast.pinned_tree_mask.as_slice())?;
            }
            true
        } else {
            false
        };
        let key = (w, g_splits, s_splits, tap_df, 2u8, is_tree, self.active_bank_id);
        if !self.fast.spec_graphs.contains_key(&key) {
            let cap_stream = self.create_capture_stream()?;
            let spec = SpecExecMode {
                use_sconv_tape: true,
                tap_dflash: tap_df,
                is_tree,
            };
            let use_tiled = (2..=32).contains(&w)
                && vocab.div_ceil(128) <= 1600
                && matches!(
                    self.weights.unembed,
                    UnembedWeights::RowFp8 { .. } | UnembedWeights::Nvfp4 { .. }
                );
            let graph = GuardedStepGraph::capture_plain(&self.ctx, &cap_stream, |s| {
                if use_tiled {
                    self.emit_decode_step_fast_mode_ex(
                        s,
                        w,
                        g_splits,
                        s_splits,
                        false,
                        spec,
                        FastLmHeadMode::FusedSampleStats {
                            scfg: self.fast.sample_ctrl.device_ptr(),
                            stream_ids: 0,
                        },
                    )
                    .map_err(|e| crate::ffi::CudaError::InvalidArgument(e.to_string()))?;
                    self.dflash_k.batch_gumbel_topp_tiled_ms(
                        s,
                        self.scratch.logits_f32,
                        self.fast.sample_tile_max.device_ptr(),
                        self.fast.sample_tile_arg.device_ptr(),
                        self.fast.sample_tile_z.device_ptr(),
                        self.fast.sample_pos_ids.device_ptr(),
                        self.fast.sample_ctrl.device_ptr(),
                        0,
                        self.fast.batch_argmax_out.device_ptr(),
                        w,
                        vocab,
                    )
                } else {
                    self.emit_decode_step_fast_mode(s, w, g_splits, s_splits, false, spec)
                        .map_err(|e| crate::ffi::CudaError::InvalidArgument(e.to_string()))?;
                    self.dflash_k.batch_gumbel_topp_fast_ms(
                        s,
                        self.scratch.logits_f32,
                        self.fast.sample_part_max.device_ptr(),
                        self.fast.sample_part_arg.device_ptr(),
                        self.fast.sample_part_z.device_ptr(),
                        self.fast.sample_part_cm.device_ptr(),
                        self.fast.sample_row_cnt.device_ptr(),
                        self.fast.sample_cand_l.device_ptr(),
                        self.fast.sample_cand_id.device_ptr(),
                        self.fast.sample_pos_ids.device_ptr(),
                        self.fast.sample_ctrl.device_ptr(),
                        0,
                        self.fast.batch_argmax_out.device_ptr(),
                        w,
                        vocab,
                    )
                }
            })?;
            self.fast.spec_graphs.insert(key, graph);
        }
        self.fast.spec_graphs.get(&key).unwrap().launch(&self.stream)?;

        unsafe {
            self.ctx.memcpy_dtoh_async(
                &self.stream,
                self.fast.pinned_out_u32.as_mut_ptr() as *mut u8,
                self.fast.batch_argmax_out.device_ptr(),
                w * 4,
            )?;
        }
        self.stream.synchronize()?;
        let out = self.fast.pinned_out_u32.as_slice()[..w].to_vec();
        for &tok in &out {
            if (tok as usize) >= vocab {
                bail!("GPU Gumbel-Max sampler produced out-of-range token id {tok} (vocab={vocab})");
            }
        }
        Ok(out)
    }

    /// Ultra-fast CUDA-Graphed GPU-Side Optimal-Coupling Exact Leviathan Rejection Sampling +
    /// 2-Branch SpecInfer Tree Verification!
    /// Runs 48 visits + RowFP8 LM head + `batch_leviathan_topp_verify_kernel` INSIDE ONE CUDA GRAPH
    /// and copies back ONLY `W * 4` bytes of packed `(choice << 30) | tok`!
    pub fn verify_spec_batch_leviathan_gpu(
        &mut self,
        slots: &[TokenSlotDesc],
        descs: &[LeviathanRowDesc],
        tree_mask: Option<&[u32]>,
        cfg: SampleConfig,
    ) -> Result<Vec<u32>> {
        self.validate_spec_batch("verify_spec_batch_leviathan_gpu", slots, tree_mask, Some(descs))?;
        let w = slots.len();
        if self.dense_prec != DensePrecision::Fp8 {
            bail!(
                "speculative taped verification requires --dense fp8 (RowFP8); got {:?}",
                self.dense_prec
            );
        }
        let seq = self.seq_len;
        self.fast.last_verified_w = w;
        let ctrl = StepControlBlock {
            active: 1,
            seq_len: seq as i32,
            batch_w: w as i32,
            eos_token_id: self.cfg.eos_token_id,
            last_token_id: slots[0].token_id,
            steps_done: 0,
            max_steps: 1,
            ring_cap: self.ring_cap as i32,
            cond_handle: 0,
        };
        let mut padded_slots = [TokenSlotDesc::default(); 16];
        let mut pos_ids = [0i32; 16];
        for i in 0..w {
            padded_slots[i] = slots[i];
            pos_ids[i] = slots[i].position;
        }
        let scfg = SampleControlBlock {
            seed: cfg.seed,
            temperature: cfg.temperature,
            top_p: cfg.top_p,
        };
        self.fast.pinned_ctrl.as_mut_slice()[0] = ctrl;
        {
            let ps = self.fast.pinned_slots.as_mut_slice();
            ps[..w].copy_from_slice(slots);
            for slot in &mut ps[w..16] {
                *slot = TokenSlotDesc::default();
            }
        }
        self.fast.pinned_pos_ids.as_mut_slice()[..w].copy_from_slice(&pos_ids[..w]);
        self.fast.pinned_scfg.as_mut_slice()[0] = scfg;
        self.fast.pinned_leviathan_descs.as_mut_slice()[..w].copy_from_slice(descs);
        unsafe {
            self.fast.ctrl.copy_from_host_async(&self.stream, self.fast.pinned_ctrl.as_slice())?;
            self.fast.slots.copy_from_host_async(&self.stream, self.fast.pinned_slots.as_slice())?;
            self.fast.sample_pos_ids.copy_from_host_async(&self.stream, &self.fast.pinned_pos_ids.as_slice()[..w])?;
            self.fast.sample_ctrl.copy_from_host_async(&self.stream, self.fast.pinned_scfg.as_slice())?;
            self.fast.leviathan_descs.copy_from_host_prefix_async(
                &self.stream,
                &self.fast.pinned_leviathan_descs.as_slice()[..w],
            )?;
        }

        let tap_df = self.dflash2.is_some();
        let (g_splits, s_splits) = Self::decode_qpack_splits(seq);
        let vocab = self.cfg.text_config.unpadded_vocab_size;

        let is_tree = if let Some(tmask) = tree_mask {
            let pm = self.fast.pinned_tree_mask.as_mut_slice();
            pm[..w].copy_from_slice(tmask);
            pm[w..16].fill(0);
            unsafe {
                self.fast.tree_mask.copy_from_host_async(&self.stream, self.fast.pinned_tree_mask.as_slice())?;
            }
            true
        } else {
            false
        };
        let key = (w, g_splits, s_splits, tap_df, 3u8, is_tree, self.active_bank_id);
        if !self.fast.spec_graphs.contains_key(&key) {
            let cap_stream = self.create_capture_stream()?;
            let spec = SpecExecMode {
                use_sconv_tape: true,
                tap_dflash: tap_df,
                is_tree,
            };
            let use_tiled = (2..=32).contains(&w)
                && vocab.div_ceil(128) <= 1600
                && matches!(
                    self.weights.unembed,
                    UnembedWeights::RowFp8 { .. } | UnembedWeights::Nvfp4 { .. }
                );
            let graph = GuardedStepGraph::capture_plain(&self.ctx, &cap_stream, |s| {
                if use_tiled {
                    self.emit_decode_step_fast_mode_ex(
                        s,
                        w,
                        g_splits,
                        s_splits,
                        false,
                        spec,
                        FastLmHeadMode::FusedSampleStats {
                            scfg: self.fast.sample_ctrl.device_ptr(),
                            stream_ids: 0,
                        },
                    )
                    .map_err(|e| crate::ffi::CudaError::InvalidArgument(e.to_string()))?;
                    self.dflash_k.batch_leviathan_topp_tiled_ms(
                        s,
                        self.scratch.logits_f32,
                        self.fast.sample_tile_max.device_ptr(),
                        self.fast.sample_tile_arg.device_ptr(),
                        self.fast.sample_tile_z.device_ptr(),
                        self.fast.sample_pos_ids.device_ptr(),
                        self.fast.sample_ctrl.device_ptr(),
                        0,
                        self.fast.leviathan_descs.device_ptr(),
                        self.fast.batch_argmax_out.device_ptr(),
                        w,
                        vocab,
                    )
                } else {
                    self.emit_decode_step_fast_mode(s, w, g_splits, s_splits, false, spec)
                        .map_err(|e| crate::ffi::CudaError::InvalidArgument(e.to_string()))?;
                    self.dflash_k.batch_leviathan_topp_fast_ms(
                        s,
                        self.scratch.logits_f32,
                        self.fast.sample_part_max.device_ptr(),
                        self.fast.sample_part_arg.device_ptr(),
                        self.fast.sample_part_z.device_ptr(),
                        self.fast.sample_part_cm.device_ptr(),
                        self.fast.sample_row_cnt.device_ptr(),
                        self.fast.sample_cand_l.device_ptr(),
                        self.fast.sample_cand_id.device_ptr(),
                        self.fast.sample_pos_ids.device_ptr(),
                        self.fast.sample_ctrl.device_ptr(),
                        0,
                        self.fast.leviathan_descs.device_ptr(),
                        self.fast.batch_argmax_out.device_ptr(),
                        w,
                        vocab,
                    )
                }
            })?;
            self.fast.spec_graphs.insert(key, graph);
        }
        self.fast.spec_graphs.get(&key).unwrap().launch(&self.stream)?;

        unsafe {
            self.ctx.memcpy_dtoh_async(
                &self.stream,
                self.fast.pinned_out_u32.as_mut_ptr() as *mut u8,
                self.fast.batch_argmax_out.device_ptr(),
                w * 4,
            )?;
        }
        self.stream.synchronize()?;
        let out = self.fast.pinned_out_u32.as_slice()[..w].to_vec();
        for &packed in &out {
            let tok = (packed & 0x3FFF_FFFF) as usize;
            if tok >= vocab {
                bail!("GPU Leviathan verifier produced out-of-range token id {tok} (vocab={vocab})");
            }
        }
        Ok(out)
    }

    /// Unified strict validator for BlockVerify descriptors (used by BOTH engine & host-logits paths!).
    fn validate_block_verify_descs(
        &self,
        caller: &str,
        w: usize,
        slots: Option<&[TokenSlotDesc]>,
        descs: &[LeviathanRowDesc],
    ) -> Result<()> {
        let vocab = self.cfg.text_config.unpadded_vocab_size;
        if !(2..=16).contains(&w) {
            bail!("{caller} requires w in 2..=16, got {w}");
        }
        if w > self.scratch.max_chunk {
            bail!("{caller} w={w} exceeds scratch.max_chunk={}", self.scratch.max_chunk);
        }
        if descs.len() != w {
            bail!("{caller} descs len {} != w {w}", descs.len());
        }
        if let Some(s) = slots {
            if s.len() != w {
                bail!("{caller} slots len {} != w {w}", s.len());
            }
            if s[0].parent_slot != -1 {
                bail!("{caller} requires linear chain: slots[0].parent_slot={} != -1", s[0].parent_slot);
            }
            for i in 1..w {
                if s[i].parent_slot != (i as i32) - 1 {
                    bail!(
                        "{caller} requires linear chain: slots[{i}].parent_slot={} != {}",
                        s[i].parent_slot,
                        (i as i32) - 1
                    );
                }
                if s[i].token_id != descs[i - 1].child_tok[0] {
                    bail!(
                        "{caller} slots[{i}].token_id={} != descs[{}].child_tok[0]={}",
                        s[i].token_id,
                        i - 1,
                        descs[i - 1].child_tok[0]
                    );
                }
            }
        }
        for (d_idx, d) in descs[..(w - 1)].iter().enumerate() {
            if d.num_children != 1 {
                bail!("{caller} descs[{d_idx}].num_children={} != 1 (BlockVerify requires linear 1-child chain)", d.num_children);
            }
            let nq = d.n_q as usize;
            if !(1..=16).contains(&nq) {
                bail!("{caller} descs[{d_idx}].n_q={nq} out of bounds [1, 16]");
            }
            let x1 = d.child_tok[0];
            if (x1 as usize) >= vocab {
                bail!("{caller} descs[{d_idx}].child_tok[0]={x1} >= vocab={vocab}");
            }
            let mut sum = 0.0f64;
            let mut found_x1: Option<f32> = None;
            for i in 0..nq {
                let id = d.q_ids[i];
                if (id as usize) >= vocab {
                    bail!("{caller} descs[{d_idx}].q_ids[{i}]={id} >= vocab={vocab}");
                }
                for j in 0..i {
                    if d.q_ids[j] == id {
                        bail!("{caller} descs[{d_idx}] has duplicate q_ids[{j}] == q_ids[{i}] == {id}");
                    }
                }
                let pr = d.q_probs[i];
                if !pr.is_finite() || pr < 0.0 {
                    bail!("{caller} descs[{d_idx}].q_probs[{i}]={pr} is not finite non-negative");
                }
                sum += pr as f64;
                if id == x1 {
                    found_x1 = Some(pr);
                }
            }
            if !sum.is_finite() || (sum - 1.0).abs() > 1e-3 {
                bail!("{caller} descs[{d_idx}] q_probs sum={sum:.6} not normalized within 1e-3");
            }
            let cq = d.child_q[0];
            if !cq.is_finite() || cq < 0.0 {
                bail!("{caller} descs[{d_idx}].child_q[0]={cq} is not finite non-negative");
            }
            match found_x1 {
                Some(pr) if (cq - pr).abs() <= 1e-5 => {}
                Some(pr) => bail!(
                    "{caller} descs[{d_idx}].child_q[0]={cq} does not match q_probs for token {x1} ({pr})"
                ),
                None => bail!("{caller} descs[{d_idx}].child_tok[0]={x1} missing from q_ids[0..{nq}]"),
            }
        }
        if descs[w - 1].num_children != 0 {
            bail!("{caller} leaf descs[{}].num_children={} != 0", w - 1, descs[w - 1].num_children);
        }
        Ok(())
    }

    /// Phase 9B: Ultra-fast CUDA-Graphed Exact Lossless Block Verification (`arXiv:2403.10444`)!
    /// Runs 48 visits + FusedSampleStats LM head + 2-stage BlockVerify INSIDE ONE CUDA GRAPH,
    /// sampling full-vocab residual on ONLY THE SINGLE WINNING ROW `acc_len` and copying back ONLY 8 bytes!
    /// Returns `(acc_len, next_token)` where `acc_len in 0..W` (number of accepted draft tokens in `slots[1..=acc_len]`)
    /// and `next_token` is the exact resampled/bonus token. Exact `0.0000` TVD!
    pub fn verify_spec_batch_block_verify_gpu(
        &mut self,
        slots: &[TokenSlotDesc],
        descs: &[LeviathanRowDesc],
        cfg: SampleConfig,
    ) -> Result<(usize, u32)> {
        self.fast.last_verified_w = 0;
        self.validate_spec_batch("verify_spec_batch_block_verify_gpu", slots, None, Some(descs))?;
        let w = slots.len();
        self.validate_block_verify_descs("verify_spec_batch_block_verify_gpu", w, Some(slots), descs)?;
        let vocab = self.cfg.text_config.unpadded_vocab_size;
        let can_tiled = (2..=16).contains(&w)
            && vocab.div_ceil(128) <= 1600
            && matches!(
                self.weights.unembed,
                UnembedWeights::RowFp8 { .. } | UnembedWeights::Nvfp4 { .. }
            );
        if !can_tiled || self.dense_prec != DensePrecision::Fp8 {
            // Fallback to exact token-level Leviathan if LM head is BF16/MXFP8 or W==1
            let packed = self.verify_spec_batch_leviathan_gpu(slots, descs, None, cfg)?;
            let mut acc_len = 0usize;
            let mut next_tok = packed[0] & 0x3FFF_FFFF;
            for i in 0..(w - 1) {
                let choice = packed[i] >> 30;
                if choice == 1 {
                    acc_len += 1;
                    next_tok = packed[i + 1] & 0x3FFF_FFFF;
                } else {
                    next_tok = packed[i] & 0x3FFF_FFFF;
                    break;
                }
            }
            return Ok((acc_len, next_tok));
        }

        let seq = self.seq_len;
        let ctrl = StepControlBlock {
            active: 1,
            seq_len: seq as i32,
            batch_w: w as i32,
            eos_token_id: self.cfg.eos_token_id,
            last_token_id: slots[0].token_id,
            steps_done: 0,
            max_steps: 1,
            ring_cap: self.ring_cap as i32,
            cond_handle: 0,
        };
        let mut padded_slots = [TokenSlotDesc::default(); 16];
        let mut pos_ids = [0i32; 16];
        for i in 0..w {
            padded_slots[i] = slots[i];
            pos_ids[i] = slots[i].position;
        }
        let scfg = SampleControlBlock {
            seed: cfg.seed,
            temperature: cfg.temperature,
            top_p: cfg.top_p,
        };
        let tap_df = self.dflash2.is_some();
        let (g_splits, s_splits) = Self::decode_qpack_splits(seq);
        let key = (w, g_splits, s_splits, tap_df, 4u8, false, self.active_bank_id);
        if !self.fast.spec_graphs.contains_key(&key) {
            let t_cap = Instant::now();
            let cap_stream = self.create_capture_stream()?;
            let spec = SpecExecMode {
                use_sconv_tape: true,
                tap_dflash: tap_df,
                is_tree: false,
            };
            let graph = GuardedStepGraph::capture_plain(&self.ctx, &cap_stream, |s| {
                self.emit_decode_step_fast_mode_ex(
                    s,
                    w,
                    g_splits,
                    s_splits,
                    false,
                    spec,
                    FastLmHeadMode::FusedSampleStats {
                        scfg: self.fast.sample_ctrl.device_ptr(),
                        stream_ids: 0,
                    },
                )
                .map_err(|e| crate::ffi::CudaError::InvalidArgument(e.to_string()))?;
                self.dflash_k.batch_block_verify_topp_tiled(
                    s,
                    self.scratch.logits_f32,
                    self.fast.sample_tile_max.device_ptr(),
                    self.fast.sample_tile_arg.device_ptr(),
                    self.fast.sample_tile_z.device_ptr(),
                    self.fast.sample_pos_ids.device_ptr(),
                    self.fast.sample_ctrl.device_ptr(),
                    self.fast.leviathan_descs.device_ptr(),
                    self.fast.block_verify_info.device_ptr(),
                    self.fast.batch_argmax_out.device_ptr(),
                    w,
                    vocab,
                )
            })?;
            if std::env::var("GENESIS_LOG_CAPTURE").as_deref() == Ok("1") {
                tracing::info!(
                    ?key,
                    cap_ms = format_args!("{:.2}", t_cap.elapsed().as_secs_f64() * 1000.0),
                    "lazy spec_graph capture (block_verify)"
                );
            }
            self.fast.spec_graphs.insert(key, graph);
        }

        // Enqueue async H2D (100% pinned host buffers!) + graph launch + D2H; always synchronize on error.
        let run_res: Result<()> = (|| {
            self.fast.pinned_ctrl.as_mut_slice()[0] = ctrl;
            {
                let ps = self.fast.pinned_slots.as_mut_slice();
                ps[..w].copy_from_slice(slots);
                for slot in &mut ps[w..16] {
                    *slot = TokenSlotDesc::default();
                }
            }
            self.fast.pinned_pos_ids.as_mut_slice()[..w].copy_from_slice(&pos_ids[..w]);
            self.fast.pinned_scfg.as_mut_slice()[0] = scfg;
            self.fast.pinned_leviathan_descs.as_mut_slice()[..w].copy_from_slice(descs);
            unsafe {
                self.fast.ctrl.copy_from_host_async(&self.stream, self.fast.pinned_ctrl.as_slice())?;
                self.fast.slots.copy_from_host_async(&self.stream, self.fast.pinned_slots.as_slice())?;
                self.fast.sample_pos_ids.copy_from_host_async(&self.stream, &self.fast.pinned_pos_ids.as_slice()[..w])?;
                self.fast.sample_ctrl.copy_from_host_async(&self.stream, self.fast.pinned_scfg.as_slice())?;
                self.fast.leviathan_descs.copy_from_host_prefix_async(
                    &self.stream,
                    &self.fast.pinned_leviathan_descs.as_slice()[..w],
                )?;
            }
            self.fast.spec_graphs.get(&key).unwrap().launch(&self.stream)?;
            unsafe {
                self.ctx.memcpy_dtoh_async(
                    &self.stream,
                    self.fast.pinned_out_u32.as_mut_ptr() as *mut u8,
                    self.fast.batch_argmax_out.device_ptr(),
                    8,
                )?;
            }
            self.stream.synchronize()?;
            Ok(())
        })();
        if let Err(e) = run_res {
            let _ = self.stream.synchronize();
            return Err(e);
        }
        let acc_len = self.fast.pinned_out_u32.as_slice()[0] as usize;
        let next_tok = self.fast.pinned_out_u32.as_slice()[1];
        if acc_len >= w || (next_tok as usize) >= vocab {
            bail!(
                "GPU BlockVerify produced out-of-range (acc_len={acc_len}/{w}, tok={next_tok}/{vocab})"
            );
        }
        self.fast.last_verified_w = w;
        Ok((acc_len, next_tok))
    }

    /// Strict validator for general rooted-tree `TreeBlockVerify` descriptors (`W in 2..=16`,
    /// `num_children in {0, 1, 2, 3, 4}`, verified against `plan` and `slots`).
    fn validate_tree_block_verify(
        &self,
        caller: &str,
        plan: &SpecTreePlan,
        slots: Option<&[TokenSlotDesc]>,
        descs: &[LeviathanRowDesc],
    ) -> Result<TreeBlockVerifyTopology> {
        let vocab = self.cfg.text_config.unpadded_vocab_size;
        let w = plan.tokens.len();
        if !(2..=16).contains(&w) {
            bail!("{caller} requires w in 2..=16, got {w}");
        }
        if w > self.scratch.max_chunk {
            bail!("{caller} w={w} exceeds scratch.max_chunk={}", self.scratch.max_chunk);
        }
        if descs.len() != w {
            bail!("{caller} descs len {} != w {w}", descs.len());
        }
        if let Some(s) = slots {
            if s.len() != w {
                bail!("{caller} slots len {} != w {w}", s.len());
            }
            for i in 0..w {
                if s[i].parent_slot != plan.parent_slots[i] || s[i].token_id != plan.tokens[i] {
                    bail!(
                        "{caller} slots[{i}] (tok={}, parent={}) mismatches plan (tok={}, parent={})",
                        s[i].token_id,
                        s[i].parent_slot,
                        plan.tokens[i],
                        plan.parent_slots[i]
                    );
                }
            }
        }
        for (u, d) in descs.iter().enumerate() {
            let expected_ch = match d.num_children {
                0 => 0usize,
                1 => 1usize,
                2 | 3 => 2usize,
                4 => 3usize,
                other => bail!("{caller} descs[{u}].num_children={other} unsupported"),
            };
            if plan.children[u].len() < expected_ch {
                bail!(
                    "{caller} slot {u} has {} children in plan but desc requires {expected_ch}",
                    plan.children[u].len()
                );
            }
            if expected_ch == 0 {
                continue;
            }
            // Verify plan child tokens match desc child tokens
            match d.num_children {
                1 => {
                    let c0 = plan.children[u][0];
                    if plan.tokens[c0] != d.child_tok[0] {
                        bail!("{caller} slot {u} child[0] tok {} != desc.child_tok[0] {}", plan.tokens[c0], d.child_tok[0]);
                    }
                }
                2 | 3 => {
                    let c0 = plan.children[u][0];
                    let c1 = plan.children[u][1];
                    if plan.tokens[c0] != d.child_tok[0] || plan.tokens[c1] != d.child_tok[1] {
                        bail!("{caller} slot {u} 2-branch child tokens mismatch desc");
                    }
                }
                4 => {
                    let c0 = plan.children[u][0];
                    let c1 = plan.children[u][1];
                    let c2 = plan.children[u][2];
                    if plan.tokens[c0] != d.child_tok[0]
                        || plan.tokens[c1] != d.child_tok2
                        || plan.tokens[c2] != d.child_tok[1]
                    {
                        bail!("{caller} slot {u} 3-branch Reverse-Slack child tokens mismatch desc");
                    }
                }
                _ => unreachable!(),
            }
            let nq = d.n_q as usize;
            if !(1..=16).contains(&nq) {
                bail!("{caller} descs[{u}].n_q={nq} out of bounds [1, 16]");
            }
            let mut sum = 0.0f64;
            for i in 0..nq {
                let id = d.q_ids[i];
                if (id as usize) >= vocab {
                    bail!("{caller} descs[{u}].q_ids[{i}]={id} >= vocab={vocab}");
                }
                let pr = d.q_probs[i];
                if !pr.is_finite() || pr < 0.0 {
                    bail!("{caller} descs[{u}].q_probs[{i}]={pr} invalid");
                }
                sum += pr as f64;
            }
            if !sum.is_finite() || (sum - 1.0).abs() > 1e-3 {
                bail!("{caller} descs[{u}] q_probs sum={sum:.6} not normalized within 1e-3");
            }
        }
        Ok(TreeBlockVerifyTopology::from_plan_and_descs(plan, descs))
    }

    /// Phase 10 (P10-1): Ultra-fast CUDA-Graphed Exact Lossless Recursive `TreeBlockVerify`!
    /// (`arXiv:2505.12398` + `arXiv:2403.10444` + Reverse-Slack Simplex OT, `0.0000` TVD!)
    /// Supports arbitrary rooted trees (`W in 2..=16`, linear OR branching!) inside ONE CUDA graph,
    /// sampling full-vocab residual on ONLY THE SINGLE WINNING ROW and copying back ONLY 72 bytes!
    /// Returns `(accepted_slots, emitted_tokens, next_token)`.
    pub fn verify_spec_batch_tree_block_verify_gpu(
        &mut self,
        plan: &SpecTreePlan,
        slots: &[TokenSlotDesc],
        descs: &[LeviathanRowDesc],
        tree_mask: Option<&[u32]>,
        cfg: SampleConfig,
    ) -> Result<(Vec<usize>, Vec<u32>, u32)> {
        self.fast.last_verified_w = 0;
        self.validate_spec_batch("verify_spec_batch_tree_block_verify_gpu", slots, tree_mask, Some(descs))?;
        let topo = self.validate_tree_block_verify(
            "verify_spec_batch_tree_block_verify_gpu",
            plan,
            Some(slots),
            descs,
        )?;
        let w = slots.len();
        let vocab = self.cfg.text_config.unpadded_vocab_size;
        let can_tiled = (2..=16).contains(&w)
            && vocab.div_ceil(128) <= 1600
            && matches!(
                self.weights.unembed,
                UnembedWeights::RowFp8 { .. } | UnembedWeights::Nvfp4 { .. }
            );
        if !can_tiled || self.dense_prec != DensePrecision::Fp8 {
            let packed = self.verify_spec_batch_leviathan_gpu(slots, descs, tree_mask, cfg)?;
            return Ok(plan.verify_leviathan_from_packed(&packed));
        }

        let seq = self.seq_len;
        let ctrl = StepControlBlock {
            active: 1,
            seq_len: seq as i32,
            batch_w: w as i32,
            eos_token_id: self.cfg.eos_token_id,
            last_token_id: slots[0].token_id,
            steps_done: 0,
            max_steps: 1,
            ring_cap: self.ring_cap as i32,
            cond_handle: 0,
        };
        let mut pos_ids = [0i32; 16];
        for i in 0..w {
            pos_ids[i] = slots[i].position;
        }
        let scfg = SampleControlBlock {
            seed: cfg.seed,
            temperature: cfg.temperature,
            top_p: cfg.top_p,
        };
        let tap_df = self.dflash2.is_some();
        let (g_splits, s_splits) = Self::decode_qpack_splits(seq);
        let is_tree = tree_mask.is_some();
        let key = (w, g_splits, s_splits, tap_df, 5u8, is_tree, self.active_bank_id);
        if !self.fast.spec_graphs.contains_key(&key) {
            let t_cap = Instant::now();
            let cap_stream = self.create_capture_stream()?;
            let spec = SpecExecMode {
                use_sconv_tape: true,
                tap_dflash: tap_df,
                is_tree,
            };
            let graph = GuardedStepGraph::capture_plain(&self.ctx, &cap_stream, |s| {
                self.emit_decode_step_fast_mode_ex(
                    s,
                    w,
                    g_splits,
                    s_splits,
                    false,
                    spec,
                    FastLmHeadMode::FusedSampleStats {
                        scfg: self.fast.sample_ctrl.device_ptr(),
                        stream_ids: 0,
                    },
                )
                .map_err(|e| crate::ffi::CudaError::InvalidArgument(e.to_string()))?;
                self.dflash_k.batch_tree_block_verify_topp_tiled(
                    s,
                    self.scratch.logits_f32,
                    self.fast.sample_tile_max.device_ptr(),
                    self.fast.sample_tile_arg.device_ptr(),
                    self.fast.sample_tile_z.device_ptr(),
                    self.fast.sample_pos_ids.device_ptr(),
                    self.fast.sample_ctrl.device_ptr(),
                    self.fast.leviathan_descs.device_ptr(),
                    self.fast.tree_bv_topo.device_ptr(),
                    self.fast.block_verify_info.device_ptr(),
                    self.fast.batch_argmax_out.device_ptr(),
                    w,
                    vocab,
                )
            })?;
            if std::env::var("GENESIS_LOG_CAPTURE").as_deref() == Ok("1") {
                tracing::info!(
                    ?key,
                    cap_ms = format_args!("{:.2}", t_cap.elapsed().as_secs_f64() * 1000.0),
                    "lazy spec_graph capture (tree_block_verify)"
                );
            }
            self.fast.spec_graphs.insert(key, graph);
        }

        let run_res: Result<()> = (|| {
            self.fast.pinned_ctrl.as_mut_slice()[0] = ctrl;
            {
                let ps = self.fast.pinned_slots.as_mut_slice();
                ps[..w].copy_from_slice(slots);
                for slot in &mut ps[w..16] {
                    *slot = TokenSlotDesc::default();
                }
            }
            self.fast.pinned_pos_ids.as_mut_slice()[..w].copy_from_slice(&pos_ids[..w]);
            self.fast.pinned_scfg.as_mut_slice()[0] = scfg;
            self.fast.pinned_leviathan_descs.as_mut_slice()[..w].copy_from_slice(descs);
            self.fast.pinned_tree_bv_topo.as_mut_slice()[0] = topo;
            if let Some(tmask) = tree_mask {
                let pm = self.fast.pinned_tree_mask.as_mut_slice();
                pm[..w].copy_from_slice(tmask);
                pm[w..16].fill(0);
            }
            unsafe {
                self.fast.ctrl.copy_from_host_async(&self.stream, self.fast.pinned_ctrl.as_slice())?;
                self.fast.slots.copy_from_host_async(&self.stream, self.fast.pinned_slots.as_slice())?;
                self.fast.sample_pos_ids.copy_from_host_async(&self.stream, &self.fast.pinned_pos_ids.as_slice()[..w])?;
                self.fast.sample_ctrl.copy_from_host_async(&self.stream, self.fast.pinned_scfg.as_slice())?;
                self.fast.leviathan_descs.copy_from_host_prefix_async(
                    &self.stream,
                    &self.fast.pinned_leviathan_descs.as_slice()[..w],
                )?;
                self.fast.tree_bv_topo.copy_from_host_async(&self.stream, self.fast.pinned_tree_bv_topo.as_slice())?;
                if is_tree {
                    self.fast.tree_mask.copy_from_host_async(&self.stream, self.fast.pinned_tree_mask.as_slice())?;
                }
            }
            self.fast.spec_graphs.get(&key).unwrap().launch(&self.stream)?;
            unsafe {
                self.ctx.memcpy_dtoh_async(
                    &self.stream,
                    self.fast.pinned_out_u32.as_mut_ptr() as *mut u8,
                    self.fast.batch_argmax_out.device_ptr(),
                    18 * 4,
                )?;
            }
            self.stream.synchronize()?;
            Ok(())
        })();
        if let Err(e) = run_res {
            let _ = self.stream.synchronize();
            return Err(e);
        }

        let out = self.fast.pinned_out_u32.as_slice();
        let n_acc = out[0] as usize;
        let next_tok = out[1];
        if n_acc == 0 || n_acc > w || (next_tok as usize) >= vocab {
            bail!(
                "GPU TreeBlockVerify produced out-of-range (n_acc={n_acc}/{w}, tok={next_tok}/{vocab})"
            );
        }
        let mut acc_slots = Vec::with_capacity(n_acc);
        let mut emitted = Vec::with_capacity(n_acc.saturating_sub(1));
        for i in 0..n_acc {
            let s = out[2 + i] as usize;
            if s >= w {
                bail!("GPU TreeBlockVerify accepted slot[{i}]={s} >= w={w}");
            }
            acc_slots.push(s);
            if i > 0 {
                emitted.push(plan.tokens[s]);
            }
        }
        self.fast.last_verified_w = w;
        Ok((acc_slots, emitted, next_tok))
    }

    /// Pre-warm canonical single-stream `spec_graphs` & DFlash 2 `draft_graphs` at server startup!
    /// Eliminates lazy `GuardedStepGraph::capture_plain` (~25–60 ms/capture) mid-request stalls
    /// across greedy (`W=2..=12`, linear + tree) and BlockVerify (`W=2,3,4,6,8`) without executing
    /// any kernel or mutating KV/conv state.
    pub fn prewarm_single_stream_graphs(&mut self, bank_ids: &[usize]) -> Result<(usize, usize)> {
        if self.dense_prec != DensePrecision::Fp8 {
            return Ok((0, 0));
        }
        let orig_bank = self.active_bank_id;
        let tap_df = self.dflash2.is_some();
        let vocab = self.cfg.text_config.unpadded_vocab_size;
        let can_bv = vocab.div_ceil(128) <= 1600
            && matches!(
                self.weights.unembed,
                UnembedWeights::RowFp8 { .. } | UnembedWeights::Nvfp4 { .. }
            );
        let cap_stream = self.create_capture_stream()?;
        let mut spec_captured = 0usize;

        for &bank_id in bank_ids {
            self.set_active_adapter_bank(bank_id)?;
            let is_base = bank_id == 0;
            let greedy_ws: &[usize] = if is_base {
                &[2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
            } else {
                &[2, 4, 6, 8, 12]
            };
            let split_pairs_base: &[(usize, usize)] = &[(1, 1), (4, 4)];
            for &(g_splits, s_splits) in split_pairs_base {
                for &w in greedy_ws {
                    let key = (w, g_splits, s_splits, tap_df, 1u8, false, bank_id);
                    if self.fast.spec_graphs.contains_key(&key) {
                        continue;
                    }
                    let spec = SpecExecMode { use_sconv_tape: true, tap_dflash: tap_df, is_tree: false };
                    let graph = GuardedStepGraph::capture_plain(&self.ctx, &cap_stream, |s| {
                        self.emit_decode_step_fast_mode_ex(
                            s, w, g_splits, s_splits, false, spec,
                            FastLmHeadMode::FusedArgmax { out_ids: self.fast.batch_argmax_out.device_ptr() },
                        )
                        .map_err(|e| crate::ffi::CudaError::InvalidArgument(e.to_string()))
                    })?;
                    self.fast.spec_graphs.insert(key, graph);
                    spec_captured += 1;
                }
            }
            if is_base {
                for &w in &[8usize, 12] {
                    let key = (w, 16, 8, tap_df, 1u8, false, bank_id);
                    if !self.fast.spec_graphs.contains_key(&key) {
                        let spec = SpecExecMode { use_sconv_tape: true, tap_dflash: tap_df, is_tree: false };
                        let graph = GuardedStepGraph::capture_plain(&self.ctx, &cap_stream, |s| {
                            self.emit_decode_step_fast_mode_ex(
                                s, w, 16, 8, false, spec,
                                FastLmHeadMode::FusedArgmax { out_ids: self.fast.batch_argmax_out.device_ptr() },
                            )
                            .map_err(|e| crate::ffi::CudaError::InvalidArgument(e.to_string()))
                        })?;
                        self.fast.spec_graphs.insert(key, graph);
                        spec_captured += 1;
                    }
                    for &(g_splits, s_splits) in split_pairs_base {
                        let key_t = (w, g_splits, s_splits, tap_df, 1u8, true, bank_id);
                        if !self.fast.spec_graphs.contains_key(&key_t) {
                            let spec = SpecExecMode { use_sconv_tape: true, tap_dflash: tap_df, is_tree: true };
                            let graph = GuardedStepGraph::capture_plain(&self.ctx, &cap_stream, |s| {
                                self.emit_decode_step_fast_mode_ex(
                                    s, w, g_splits, s_splits, false, spec,
                                    FastLmHeadMode::FusedArgmax { out_ids: self.fast.batch_argmax_out.device_ptr() },
                                )
                                .map_err(|e| crate::ffi::CudaError::InvalidArgument(e.to_string()))
                            })?;
                            self.fast.spec_graphs.insert(key_t, graph);
                            spec_captured += 1;
                        }
                    }
                }
            }
            if can_bv {
                let bv_ws: &[usize] = if is_base { &[2, 3, 4, 5, 6, 7, 8, 12] } else { &[2, 3, 4, 5, 6, 7, 8] };
                for &(g_splits, s_splits) in split_pairs_base {
                    for &w in bv_ws {
                        let key = (w, g_splits, s_splits, tap_df, 4u8, false, bank_id);
                        if self.fast.spec_graphs.contains_key(&key) {
                            continue;
                        }
                        let spec = SpecExecMode { use_sconv_tape: true, tap_dflash: tap_df, is_tree: false };
                        let graph = GuardedStepGraph::capture_plain(&self.ctx, &cap_stream, |s| {
                            self.emit_decode_step_fast_mode_ex(
                                s, w, g_splits, s_splits, false, spec,
                                FastLmHeadMode::FusedSampleStats {
                                    scfg: self.fast.sample_ctrl.device_ptr(),
                                    stream_ids: 0,
                                },
                            )
                            .map_err(|e| crate::ffi::CudaError::InvalidArgument(e.to_string()))?;
                            self.dflash_k.batch_block_verify_topp_tiled(
                                s,
                                self.scratch.logits_f32,
                                self.fast.sample_tile_max.device_ptr(),
                                self.fast.sample_tile_arg.device_ptr(),
                                self.fast.sample_tile_z.device_ptr(),
                                self.fast.sample_pos_ids.device_ptr(),
                                self.fast.sample_ctrl.device_ptr(),
                                self.fast.leviathan_descs.device_ptr(),
                                self.fast.block_verify_info.device_ptr(),
                                self.fast.batch_argmax_out.device_ptr(),
                                w,
                                vocab,
                            )
                        })?;
                        self.fast.spec_graphs.insert(key, graph);
                        spec_captured += 1;
                    }
                }
                if is_base {
                    for &w in &[2usize, 3, 4, 5, 6, 7, 8] {
                        let key = (w, 16, 8, tap_df, 4u8, false, bank_id);
                        if !self.fast.spec_graphs.contains_key(&key) {
                            let spec = SpecExecMode { use_sconv_tape: true, tap_dflash: tap_df, is_tree: false };
                            let graph = GuardedStepGraph::capture_plain(&self.ctx, &cap_stream, |s| {
                                self.emit_decode_step_fast_mode_ex(
                                    s, w, 16, 8, false, spec,
                                    FastLmHeadMode::FusedSampleStats {
                                        scfg: self.fast.sample_ctrl.device_ptr(),
                                        stream_ids: 0,
                                    },
                                )
                                .map_err(|e| crate::ffi::CudaError::InvalidArgument(e.to_string()))?;
                                self.dflash_k.batch_block_verify_topp_tiled(
                                    s,
                                    self.scratch.logits_f32,
                                    self.fast.sample_tile_max.device_ptr(),
                                    self.fast.sample_tile_arg.device_ptr(),
                                    self.fast.sample_tile_z.device_ptr(),
                                    self.fast.sample_pos_ids.device_ptr(),
                                    self.fast.sample_ctrl.device_ptr(),
                                    self.fast.leviathan_descs.device_ptr(),
                                    self.fast.block_verify_info.device_ptr(),
                                    self.fast.batch_argmax_out.device_ptr(),
                                    w,
                                    vocab,
                                )
                            })?;
                            self.fast.spec_graphs.insert(key, graph);
                            spec_captured += 1;
                        }
                    }
                    // Pre-warm P10-1 TreeBlockVerify graphs (exact W in 2..=12 + 16, ZERO dummy padding!)
                    for &(g_splits, s_splits) in split_pairs_base {
                        for &is_tree in &[true, false] {
                            let tbv_ws: &[usize] = if is_tree {
                                &[3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16]
                            } else {
                                &[2, 3, 4, 5, 6, 7, 8, 12]
                            };
                            for &w in tbv_ws {
                                let key = (w, g_splits, s_splits, tap_df, 5u8, is_tree, bank_id);
                                if self.fast.spec_graphs.contains_key(&key) {
                                    continue;
                                }
                                let spec = SpecExecMode { use_sconv_tape: true, tap_dflash: tap_df, is_tree };
                                let graph = GuardedStepGraph::capture_plain(&self.ctx, &cap_stream, |s| {
                                    self.emit_decode_step_fast_mode_ex(
                                        s, w, g_splits, s_splits, false, spec,
                                        FastLmHeadMode::FusedSampleStats {
                                            scfg: self.fast.sample_ctrl.device_ptr(),
                                            stream_ids: 0,
                                        },
                                    )
                                    .map_err(|e| crate::ffi::CudaError::InvalidArgument(e.to_string()))?;
                                    self.dflash_k.batch_tree_block_verify_topp_tiled(
                                        s,
                                        self.scratch.logits_f32,
                                        self.fast.sample_tile_max.device_ptr(),
                                        self.fast.sample_tile_arg.device_ptr(),
                                        self.fast.sample_tile_z.device_ptr(),
                                        self.fast.sample_pos_ids.device_ptr(),
                                        self.fast.sample_ctrl.device_ptr(),
                                        self.fast.leviathan_descs.device_ptr(),
                                        self.fast.tree_bv_topo.device_ptr(),
                                        self.fast.block_verify_info.device_ptr(),
                                        self.fast.batch_argmax_out.device_ptr(),
                                        w,
                                        vocab,
                                    )
                                })?;
                                self.fast.spec_graphs.insert(key, graph);
                                spec_captured += 1;
                            }
                        }
                    }
                }
            }
        }
        self.set_active_adapter_bank(orig_bank)?;

        let mut draft_captured = 0usize;
        if self.dflash2.is_some() {
            let (lm_q, lm_s) = self.dflash_target_lm_ptrs()?;
            let embed_ptr = self.weights.embed.device_ptr();
            let embed_norm_ptr = self.weights.embed_norm.device_ptr();
            if let Some(ref mut df) = self.dflash2 {
                draft_captured = df.prewarm_draft_graphs(
                    &self.ctx,
                    &self.fast_k,
                    embed_ptr,
                    embed_norm_ptr,
                    lm_q,
                    lm_s,
                    vocab,
                    &[2, 3, 4, 6, 8, 12],
                )?;
                draft_captured += df.prewarm_draft_fork_graphs(
                    &self.ctx,
                    &self.fast_k,
                    embed_ptr,
                    embed_norm_ptr,
                    lm_q,
                    lm_s,
                    vocab,
                    &[(2, 5), (2, 7), (3, 4), (3, 5), (3, 6)],
                )?;
            }
        }
        Ok((spec_captured, draft_captured))
    }

    /// Verify exact GPU BlockVerify (`arXiv:2403.10444`) outputs from arbitrary host FP32 logits `[W, vocab]`
    /// (for bit-exact GPU-vs-CPU parity & 0.0000 TVD testing!).
    pub fn verify_block_verify_gpu_from_host_logits(
        &mut self,
        logits: &[f32],
        pos_ids: &[i32],
        descs: &[LeviathanRowDesc],
        cfg: SampleConfig,
    ) -> Result<(usize, u32)> {
        let vocab = self.cfg.text_config.unpadded_vocab_size;
        let w = pos_ids.len();
        self.validate_block_verify_descs("verify_block_verify_gpu_from_host_logits", w, None, descs)?;
        if logits.len() != w * vocab {
            bail!("verify_block_verify_gpu_from_host_logits shape mismatch");
        }
        let grid_v = vocab.div_ceil(128);
        let mut h_tmax = vec![f32::NEG_INFINITY; w * grid_v];
        let mut h_targ = vec![vocab as u32; w * grid_v];
        let mut h_tz = vec![0.0f64; w * grid_v];
        let inv_t = if cfg.temperature > 1e-6 { 1.0f64 / (cfg.temperature as f64) } else { 0.0 };
        for r in 0..w {
            let row = &logits[r * vocab..(r + 1) * vocab];
            for blk in 0..grid_v {
                let lo = blk * 128;
                let hi = (lo + 128).min(vocab);
                let mut mv = f32::NEG_INFINITY;
                let mut mi = vocab as u32;
                for i in lo..hi {
                    let v = row[i];
                    if v.is_finite() && (v > mv || (v == mv && (i as u32) < mi)) {
                        mv = v;
                        mi = i as u32;
                    }
                }
                let mut z = 0.0f64;
                if mv.is_finite() && inv_t > 0.0 {
                    for i in lo..hi {
                        let v = row[i];
                        if v.is_finite() {
                            let dx = ((v as f64) - (mv as f64)) * inv_t;
                            z += dx.exp();
                        }
                    }
                }
                h_tmax[r * grid_v + blk] = mv;
                h_targ[r * grid_v + blk] = mi;
                h_tz[r * grid_v + blk] = z;
            }
        }
        let scfg = SampleControlBlock {
            seed: cfg.seed,
            temperature: cfg.temperature,
            top_p: cfg.top_p,
        };
        let run_res: Result<()> = (|| {
            let api = self.ctx.driver_api();
            unsafe {
                api.check(
                    "cuMemcpyHtoDAsync_v2(bv_test_logits)",
                    (api.cuMemcpyHtoDAsync_v2)(
                        self.scratch.logits_f32,
                        logits.as_ptr() as *const std::ffi::c_void,
                        logits.len() * 4,
                        self.stream.raw(),
                    ),
                )?;
                self.fast.sample_tile_max.copy_from_host_prefix_async(&self.stream, &h_tmax)?;
                self.fast.sample_tile_arg.copy_from_host_prefix_async(&self.stream, &h_targ)?;
                self.fast.sample_tile_z.copy_from_host_prefix_async(&self.stream, &h_tz)?;
            }
            self.fast.pinned_leviathan_descs.as_mut_slice()[..w].copy_from_slice(descs);
            unsafe {
                self.fast.sample_pos_ids.copy_from_host_async(&self.stream, pos_ids)?;
                self.fast.sample_ctrl.copy_from_host_async(&self.stream, &[scfg])?;
                self.fast.leviathan_descs.copy_from_host_prefix_async(
                    &self.stream,
                    &self.fast.pinned_leviathan_descs.as_slice()[..w],
                )?;
            }
            self.dflash_k.batch_block_verify_topp_tiled(
                &self.stream,
                self.scratch.logits_f32,
                self.fast.sample_tile_max.device_ptr(),
                self.fast.sample_tile_arg.device_ptr(),
                self.fast.sample_tile_z.device_ptr(),
                self.fast.sample_pos_ids.device_ptr(),
                self.fast.sample_ctrl.device_ptr(),
                self.fast.leviathan_descs.device_ptr(),
                self.fast.block_verify_info.device_ptr(),
                self.fast.batch_argmax_out.device_ptr(),
                w,
                vocab,
            )?;
            self.stream.synchronize()?;
            Ok(())
        })();
        if let Err(e) = run_res {
            let _ = self.stream.synchronize();
            return Err(e);
        }
        let mut out = [0u32; 2];
        self.fast.batch_argmax_out.copy_to_host_prefix(&mut out)?;
        Ok((out[0] as usize, out[1]))
    }

    /// Verify exact GPU Leviathan Optimal-Coupling outputs from arbitrary host FP32 logits `[W, vocab]`
    /// (for bit-exact GPU-vs-CPU parity testing!).
    pub fn verify_leviathan_gpu_from_host_logits(
        &mut self,
        logits: &[f32],
        pos_ids: &[i32],
        descs: &[LeviathanRowDesc],
        cfg: SampleConfig,
    ) -> Result<Vec<u32>> {
        let vocab = self.cfg.text_config.unpadded_vocab_size;
        let w = pos_ids.len();
        if !(1..=16).contains(&w) {
            bail!("verify_leviathan_gpu_from_host_logits requires w in 1..=16, got {w}");
        }
        if logits.len() != w * vocab || descs.len() != w {
            bail!("verify_leviathan_gpu_from_host_logits shape mismatch");
        }
        let api = self.ctx.driver_api();
        unsafe {
            api.check(
                "cuMemcpyHtoDAsync_v2(lev_test_logits)",
                (api.cuMemcpyHtoDAsync_v2)(
                    self.scratch.logits_f32,
                    logits.as_ptr() as *const std::ffi::c_void,
                    logits.len() * 4,
                    self.stream.raw(),
                ),
            )?;
        }
        let scfg = SampleControlBlock {
            seed: cfg.seed,
            temperature: cfg.temperature,
            top_p: cfg.top_p,
        };
        self.fast.pinned_leviathan_descs.as_mut_slice()[..w].copy_from_slice(descs);
        unsafe {
            self.fast.sample_pos_ids.copy_from_host_async(&self.stream, pos_ids)?;
            self.fast.sample_ctrl.copy_from_host_async(&self.stream, &[scfg])?;
            self.fast.leviathan_descs.copy_from_host_prefix_async(
                &self.stream,
                &self.fast.pinned_leviathan_descs.as_slice()[..w],
            )?;
        }
        self.dflash_k.batch_leviathan_topp_verify(
            &self.stream,
            self.scratch.logits_f32,
            self.fast.sample_pos_ids.device_ptr(),
            self.fast.sample_ctrl.device_ptr(),
            self.fast.leviathan_descs.device_ptr(),
            self.fast.batch_argmax_out.device_ptr(),
            w,
            vocab,
        )?;
        self.stream.synchronize()?;
        let mut out = vec![0u32; w];
        self.fast.batch_argmax_out.copy_to_host_prefix(&mut out)?;
        Ok(out)
    }

    /// Sample exact GPU Gumbel-Max CRN winners from arbitrary FP32 logits `[W, vocab]`
    /// (for direct GPU-vs-CPU parity verification in tests!).
    pub fn sample_gumbel_gpu_from_host_logits(
        &self,
        logits: &[f32],
        pos_ids: &[i32],
        cfg: SampleConfig,
    ) -> Result<Vec<u32>> {
        let vocab = self.cfg.text_config.unpadded_vocab_size;
        let w = pos_ids.len();
        if !(1..=16).contains(&w) {
            bail!("sample_gumbel_gpu_from_host_logits requires w in 1..=16, got {w}");
        }
        if logits.len() != w * vocab {
            bail!(
                "sample_gumbel_gpu_from_host_logits logits len {} != w * vocab ({})",
                logits.len(),
                w * vocab
            );
        }
        let api = self.ctx.driver_api();
        unsafe {
            api.check(
                "cuMemcpyHtoDAsync_v2(gumbel_test_logits)",
                (api.cuMemcpyHtoDAsync_v2)(
                    self.scratch.logits_f32,
                    logits.as_ptr() as *const std::ffi::c_void,
                    logits.len() * 4,
                    self.stream.raw(),
                ),
            )?;
        }
        let scfg = SampleControlBlock {
            seed: cfg.seed,
            temperature: cfg.temperature,
            top_p: cfg.top_p,
        };
        unsafe {
            self.fast.sample_pos_ids.copy_from_host_async(&self.stream, pos_ids)?;
            self.fast.sample_ctrl.copy_from_host_async(&self.stream, &[scfg])?;
        }
        self.dflash_k.batch_gumbel_topp_sample(
            &self.stream,
            self.scratch.logits_f32,
            self.fast.sample_pos_ids.device_ptr(),
            self.fast.sample_ctrl.device_ptr(),
            self.fast.batch_argmax_out.device_ptr(),
            w,
            vocab,
        )?;
        self.stream.synchronize()?;
        let mut out = vec![0u32; w];
        self.fast.batch_argmax_out.copy_to_host_prefix(&mut out)?;
        for &tok in &out {
            if (tok as usize) >= vocab {
                bail!("GPU Gumbel-Max sampler produced out-of-range token id {tok} (vocab={vocab})");
            }
        }
        Ok(out)
    }

    /// Transactional speculative verification for `W in 2..=16` linear OR 2-branch tree slots!
    /// - Leaves all 192 committed `sconv4` histories READ-ONLY (writes raw tokens into `sconv_tape_w16`).
    /// - Leaves `self.seq_len` unchanged until `commit_spec_accepted(...)` is called.
    /// - Captures DFlash 2 target hidden taps (`4, 22, 40, final_norm`) into `dflash_tap_w16` for FREE.
    /// - Uses cached PDL CUDA Graphs for linear verification (`tree_mask == None`).
    pub fn verify_spec_batch_logits(
        &mut self,
        slots: &[TokenSlotDesc],
        tree_mask: Option<&[u32]>,
    ) -> Result<Vec<f32>> {
        self.validate_spec_batch("verify_spec_batch_logits", slots, tree_mask, None)?;
        let w = slots.len();
        if self.dense_prec != DensePrecision::Fp8 {
            bail!(
                "speculative taped verification requires --dense fp8 (RowFP8); got {:?}",
                self.dense_prec
            );
        }
        let seq = self.seq_len;
        self.fast.last_verified_w = w;
        let ctrl = StepControlBlock {
            active: 1,
            seq_len: seq as i32,
            batch_w: w as i32,
            eos_token_id: self.cfg.eos_token_id,
            last_token_id: slots[0].token_id,
            steps_done: 0,
            max_steps: 1,
            ring_cap: self.ring_cap as i32,
            cond_handle: 0,
        };
        let mut padded_slots = [TokenSlotDesc::default(); 16];
        padded_slots[..w].copy_from_slice(slots);
        unsafe {
            self.fast.ctrl.copy_from_host_async(&self.stream, &[ctrl])?;
            self.fast.slots.copy_from_host_async(&self.stream, &padded_slots)?;
        }

        let tap_df = self.dflash2.is_some();
        let (g_splits, s_splits) = Self::decode_qpack_splits(seq);

        let is_tree = if let Some(tmask) = tree_mask {
            let mut padded_mask = [0u32; 16];
            padded_mask[..w].copy_from_slice(tmask);
            unsafe {
                self.fast.tree_mask.copy_from_host_async(&self.stream, &padded_mask)?;
            }
            true
        } else {
            false
        };
        let key = (w, g_splits, s_splits, tap_df, 0u8, is_tree, self.active_bank_id);
        if !self.fast.spec_graphs.contains_key(&key) {
            let cap_stream = self.create_capture_stream()?;
            let spec = SpecExecMode {
                use_sconv_tape: true,
                tap_dflash: tap_df,
                is_tree,
            };
            let graph = GuardedStepGraph::capture_plain(&self.ctx, &cap_stream, |s| {
                self.emit_decode_step_fast_mode(s, w, g_splits, s_splits, false, spec)
                    .map_err(|e| crate::ffi::CudaError::InvalidArgument(e.to_string()))
            })?;
            self.fast.spec_graphs.insert(key, graph);
        }
        self.fast.spec_graphs.get(&key).unwrap().launch(&self.stream)?;

        self.stream.synchronize()?;
        let vocab = self.cfg.text_config.unpadded_vocab_size;
        let mut logits = vec![0.0f32; w * vocab];
        let api = self.ctx.driver_api();
        unsafe {
            api.check(
                "cuMemcpyDtoH_v2(spec_verify_logits)",
                (api.cuMemcpyDtoH_v2)(
                    logits.as_mut_ptr() as *mut std::ffi::c_void,
                    self.scratch.logits_f32,
                    logits.len() * 4,
                ),
            )?;
        }
        Ok(logits)
    }

    /// Commit `accepted_slots` (len `k >= 1`, e.g. `[0, 1, 2, 3]` for linear or `[0, 1, 8, 9]` for tree Branch B):
    /// 1. O(1) `~8 us` stitch of all 192 `sconv4` histories from `sconv_tape_w16`.
    /// 2. O(1) KV rollback (`seq_len = prev_seq + k`), plus `< 5 us` KV compaction ONLY if non-linear Branch B won.
    /// 3. Update DFlash 2's 5-layer KV ring with the `k` accepted target hidden taps!
    pub fn commit_spec_accepted(&mut self, accepted_slots: &[usize], update_dflash_taps: bool) -> Result<()> {
        let k = accepted_slots.len();
        if !(1..=16).contains(&k) {
            bail!("commit_spec_accepted requires 1..=16 slots, got {k}");
        }
        let verified_w = if self.fast.last_verified_w > 0 {
            self.fast.last_verified_w
        } else {
            16
        };
        for (i, &s) in accepted_slots.iter().enumerate() {
            if s >= verified_w || s >= 16 {
                bail!("commit_spec_accepted accepted_slots[{i}]={s} exceeds last verified width {verified_w}");
            }
        }
        let prev_seq = self.seq_len;

        let mut h_acc = [0i32; 16];
        for (i, &s) in accepted_slots.iter().enumerate() {
            h_acc[i] = s as i32;
        }
        unsafe {
            self.fast.accepted_slots.copy_from_host_async(&self.stream, &h_acc[..k])?;
        }

        // 1. Stitch all 192 committed sconv4 histories in ONE 192-CTA launch (~8 us!)
        self.sconv_k.tape_commit_all(
            &self.stream,
            self.fast.hist_ptrs.device_ptr(),
            self.fast.sconv_tape_w16.device_ptr(),
            self.fast.accepted_slots.device_ptr(),
            k,
            prev_seq,
        )?;

        // 2. If non-linear tree branch won, compact only the moved KV slots (< 5 us!)
        let is_linear = accepted_slots.iter().enumerate().all(|(i, &s)| i == s);
        if !is_linear {
            let mut src_moves = Vec::new();
            let mut dst_moves = Vec::new();
            for (dst_i, &src_s) in accepted_slots.iter().enumerate() {
                if src_s != dst_i {
                    src_moves.push(src_s as i32);
                    dst_moves.push(dst_i as i32);
                }
            }
            let nm = src_moves.len();
            if nm > 0 {
                unsafe {
                    self.fast.compact_src.copy_from_host_async(&self.stream, &src_moves)?;
                    self.fast.compact_dst.copy_from_host_async(&self.stream, &dst_moves)?;
                }
                for gkv in &self.global_kv {
                    self.fast_k.kv_compact_tree(
                        &self.stream,
                        gkv.k_pages.device_ptr(),
                        gkv.k_scales.device_ptr(),
                        gkv.v_pages.device_ptr(),
                        self.page_table.device_ptr(),
                        self.fast.compact_src.device_ptr(),
                        self.fast.compact_dst.device_ptr(),
                        prev_seq,
                        nm,
                        self.ring_cap,
                    )?;
                }
                for skv in &self.swa_kv {
                    self.fast_k.kv_compact_tree(
                        &self.stream,
                        skv.k_ring.device_ptr(),
                        skv.k_scales.device_ptr(),
                        skv.v_ring.device_ptr(),
                        0,
                        self.fast.compact_src.device_ptr(),
                        self.fast.compact_dst.device_ptr(),
                        prev_seq,
                        nm,
                        self.ring_cap,
                    )?;
                }
            }
        }

        // 3. Feed accepted target hidden taps to DFlash 2's 5-layer KV ring
        if update_dflash_taps && self.dflash2.is_some() {
            let h = self.cfg.text_config.hidden_size;
            let row_bytes = 4 * h * 2;
            let tap_src = if is_linear {
                self.fast.dflash_tap_w16.device_ptr()
            } else {
                for (dst_i, &src_s) in accepted_slots.iter().enumerate() {
                    self.ctx.memcpy_dtod_async(
                        &self.stream,
                        self.fast.dflash_tap_gather.device_ptr() + (dst_i * row_bytes) as u64,
                        self.fast.dflash_tap_w16.device_ptr() + (src_s * row_bytes) as u64,
                        row_bytes,
                    )?;
                }
                self.fast.dflash_tap_gather.device_ptr()
            };
            if let Some(ref mut df) = self.dflash2 {
                df.append_target_taps(
                    &self.ctx,
                    &self.stream,
                    tap_src,
                    prev_seq,
                    k,
                    self.active_bank_id,
                )?;
            }
        }

        self.seq_len = prev_seq + k;
        Ok(())
    }

    /// Ultra-Wide Copy-Spec Verification (`W = 16..=2048`) through our Phase 3C TMA prefill engine!
    /// Transactional O(1) Commit/Rollback across all 4 subsystems (`ARCHITECTURE-DECISIONS-v2.md` §4.2):
    /// 1. Global 64-tok Paged FP8 KV & 40 SWA-1024 FP8 Rings (`ring_cap = 4096 >= 1024 + 2048`):
    ///    O(1) rollback by setting `seq_len = prev_seq + k` (zero copies, zero clobber!).
    /// 2. 192 `sconv4` 3-token histories: saved at `prev_seq` (`ckpt 0`) and every 64 tokens (`ckpt 1..=W/64`);
    ///    on mismatch at `k < W`, restores `ckpt[k/64]` in ~8 us and replays only `rem = k % 64` (`<= 63`) tokens!
    /// 3. Streamed 64-Row LM-Head Verification: NEVER allocates `[2048, 200058]` (`1.6 GiB`); runs 64-row
    ///    Tensor Core RowFP8 LM head + 2-stage GPU argmax (`256 B` DtoH/strip), stopping immediately on mismatch!
    /// 4. Feeds DFlash 2 target hidden taps for ONLY the `k` accepted tokens!
    ///
    /// Returns `(accepted_count_including_anchor, bonus_token)`.
    pub fn verify_wide_copy_spec(&mut self, draft_tokens: &[u32]) -> Result<(usize, u32)> {
        let w = draft_tokens.len();
        if w < 2 || w > 2048 {
            bail!("verify_wide_copy_spec requires 2 <= W <= 2048, got {w}");
        }
        if w > self.scratch.max_chunk {
            bail!(
                "verify_wide_copy_spec W={w} exceeds engine max_chunk={} (load with max_chunk >= 2048)",
                self.scratch.max_chunk
            );
        }
        if self.ring_cap < 1024 + w {
            bail!(
                "verify_wide_copy_spec W={w} requires ring_cap >= {} (actual {})",
                1024 + w,
                self.ring_cap
            );
        }

        let unpadded_vocab = self.cfg.text_config.unpadded_vocab_size;
        let h = self.cfg.text_config.hidden_size;
        let softcap = self.cfg.text_config.final_logit_softcapping as f32;
        if self.wide_copy.is_none() {
            let wc = WideCopyScratch::new(&self.ctx, unpadded_vocab)?;
            self.engine_alloc_bytes += wc.sconv_ckpt_slab.byte_len()
                + wc.strip64_logits.byte_len()
                + wc.strip64_pv.byte_len()
                + wc.strip64_pi.byte_len()
                + wc.strip64_out.byte_len();
            self.wide_copy = Some(wc);
        }

        let prev_seq = self.seq_len;
        let (ckpt_slab_ptr, max_ckpts, strip_logits_ptr, pv_ptr, pi_ptr, out_ptr) = {
            let wc = self.wide_copy.as_ref().unwrap();
            (
                wc.sconv_ckpt_slab.device_ptr(),
                wc.max_ckpts,
                wc.strip64_logits.device_ptr(),
                wc.strip64_pv.device_ptr(),
                wc.strip64_pi.device_ptr(),
                wc.strip64_out.device_ptr(),
            )
        };

        // 1. Snapshot all 192 committed sconv4 histories at `prev_seq` into ckpt 0 (~8 us!)
        self.sconv_k.ckpt_save_all(
            &self.stream,
            self.fast.hist_ptrs.device_ptr(),
            ckpt_slab_ptr,
            0,
            max_ckpts,
        )?;

        // 2. Run full-W TMA prefill sweep (records checkpoints 1..=W/64 & final_norm in scratch.xq!)
        self.wide_ckpt_active = true;
        let empty = HashSet::new();
        let sweep_res = self.forward_chunk_internal(draft_tokens, &empty, None);
        self.wide_ckpt_active = false;
        sweep_res?;

        // 3. Streamed LM-Head Verification:
        //    - Strict RowFP8 uses single-read QMMA.SF + Top-8 BF16 rescore (`0` flips vs strip64 BF16!)
        //      on up to 512 rows per single 461 MB weight read (strip 0 = 64 for fast mismatch bail-out).
        //    - Fallback / NVFP4 uses 64/32-row strips batched up to 256 rows per sync.
        let is_nvfp4_unembed = matches!(self.weights.unembed, UnembedWeights::Nvfp4 { .. });
        let use_mxfp8_rescore = matches!(self.weights.unembed, UnembedWeights::RowFp8 { .. })
            && {
                static USE_MX_LM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                *USE_MX_LM.get_or_init(|| {
                    std::env::var("GENESIS_LM_HEAD_MXFP8_ARGMAX").as_deref() != Ok("0")
                })
            };
        let max_strip = if is_nvfp4_unembed { 32usize } else { 64usize };
        let eps = self.cfg.text_config.rms_norm_eps as f32;
        let mut accepted = 1usize; // anchor draft_tokens[0] is always accepted!
        let mut bonus_tok = 0u32;
        let mut strip = 0usize;
        'verify_strips: while strip < w {
            let batch_cap = if strip == 0 {
                max_strip
            } else if use_mxfp8_rescore {
                512usize
            } else {
                256usize
            };
            let batch_rows = (w - strip).min(batch_cap);
            if use_mxfp8_rescore {
                let UnembedWeights::RowFp8 { q_e4m3, row_scales } = &self.weights.unembed else {
                    unreachable!()
                };
                let x_strip_ptr = self.scratch.xq.device_ptr() + (strip * h * 2) as u64;
                self.dense_tma_k.quantize_bf16_to_mxfp8_fast(
                    &self.stream,
                    x_strip_ptr,
                    self.scratch.dense_aq,
                    self.scratch.dense_as,
                    batch_rows,
                    h,
                )?;
                self.dense_tma_k.lm_head_rowfp8_mxfp8_argmax(
                    &self.stream,
                    self.scratch.dense_aq,
                    self.scratch.dense_as,
                    x_strip_ptr,
                    q_e4m3.device_ptr(),
                    row_scales.device_ptr(),
                    softcap,
                    strip_logits_ptr,
                    out_ptr,
                    batch_rows,
                    unpadded_vocab,
                    h,
                )?;
            } else {
                let mut sub_off = 0usize;
                while sub_off < batch_rows {
                    let rows = (batch_rows - sub_off).min(max_strip);
                    let g_off = strip + sub_off;
                    let x_strip_ptr = self.scratch.xq.device_ptr() + (g_off * h * 2) as u64;
                    match &self.weights.unembed {
                        UnembedWeights::RowFp8 { q_e4m3, row_scales } => {
                            self.dflash_k.lm_head_rowfp8_strip64_bf16(
                                &self.stream,
                                x_strip_ptr,
                                q_e4m3.device_ptr(),
                                row_scales.device_ptr(),
                                softcap,
                                strip_logits_ptr,
                                rows,
                                unpadded_vocab,
                                h,
                            )?;
                        }
                        UnembedWeights::Nvfp4 { packed_q, bases, offsets_u32, global_scale } => {
                            let ar_strip_ptr = self.scratch.attn_res_out + (g_off * h * 4) as u64;
                            self.fast_k.rmsnorm_multi_576_f32_to_out(
                                &self.stream,
                                ar_strip_ptr,
                                [self.weights.final_norm.device_ptr(), 0, 0],
                                [self.scratch.mg_norm_tmp, 0, 0],
                                2, // __half * 1/64 for SM120a NVFP4 Tensor Core LM head!
                                rows,
                                h,
                                1,
                                eps,
                            )?;
                            self.fast_k.lm_head_nvfp4_h2_batch(
                                &self.stream,
                                self.scratch.mg_norm_tmp,
                                packed_q.device_ptr(),
                                bases.device_ptr(),
                                offsets_u32.device_ptr(),
                                *global_scale,
                                softcap,
                                strip_logits_ptr,
                                rows,
                                unpadded_vocab,
                                h,
                            )?;
                        }
                        _ => {
                            self.lm_head_f32_softcap(&self.stream, x_strip_ptr, strip_logits_ptr, rows)?;
                        }
                    }
                    self.dflash_k.batch_argmax(
                        &self.stream,
                        strip_logits_ptr,
                        pv_ptr,
                        pi_ptr,
                        out_ptr + (sub_off * 4) as u64,
                        rows,
                        unpadded_vocab,
                    )?;
                    sub_off += rows;
                }
            }
            unsafe {
                self.ctx.memcpy_dtoh_async(
                    &self.stream,
                    self.fast.pinned_out_u32.as_mut_ptr() as *mut u8,
                    out_ptr,
                    batch_rows * 4,
                )?;
            }
            self.stream.synchronize()?;

            let preds_slice = &self.fast.pinned_out_u32.as_slice()[..batch_rows];
            for (i, &pred) in preds_slice.iter().enumerate() {
                if (pred as usize) >= unpadded_vocab {
                    bail!("verify_wide_copy_spec GPU argmax produced out-of-range token {pred} >= {unpadded_vocab}");
                }
                let g = strip + i;
                if g + 1 < w && pred == draft_tokens[g + 1] {
                    accepted += 1;
                } else {
                    bonus_tok = pred;
                    break 'verify_strips;
                }
            }
            strip += batch_rows;
        }

        // 4. Transactional O(1) Commit / Rollback across KV, sconv4, and DFlash 2 taps!
        if accepted == w {
            // 100% matched! All 192 sconv4 histories & KV caches are ALREADY exact at prev_seq + w!
            if let (Some(ref mut df), Some(ref tap_buf)) = (&mut self.dflash2, &self.dflash_tap_prefill) {
                let tap_skip = w.saturating_sub(2048);
                let tap_t = w - tap_skip;
                df.append_target_taps(
                    &self.ctx,
                    &self.stream,
                    tap_buf.device_ptr(),
                    prev_seq + tap_skip,
                    tap_t,
                    self.active_bank_id,
                )?;
            }
            self.seq_len = prev_seq + w;
        } else {
            let q = accepted / 64;
            let rem = accepted % 64;

            // Feed DFlash 2 taps for the aligned `64 * q` prefix BEFORE any replay overwrites `dflash_tap_prefill`!
            if q > 0 {
                if let (Some(ref mut df), Some(ref tap_buf)) = (&mut self.dflash2, &self.dflash_tap_prefill) {
                    let prefix_n = q * 64;
                    df.append_target_taps(
                        &self.ctx,
                        &self.stream,
                        tap_buf.device_ptr(),
                        prev_seq,
                        prefix_n,
                        self.active_bank_id,
                    )?;
                }
            }

            // Restore all 192 sconv4 histories to checkpoint `q` (`prev_seq + 64 * q`) in ~8 us!
            self.sconv_k.ckpt_restore_all(
                &self.stream,
                self.fast.hist_ptrs.device_ptr(),
                ckpt_slab_ptr,
                q,
                max_ckpts,
            )?;
            // O(1) Global KV & SWA-4096 ring rollback!
            self.seq_len = prev_seq + q * 64;

            // Exact <= 63-token replay ONLY when mismatch is not 64-aligned!
            if rem > 0 {
                let rem_slice = &draft_tokens[q * 64..accepted];
                self.forward_chunk_internal(rem_slice, &empty, None)?;
            } else {
                self.stream.synchronize()?;
            }
        }

        Ok((accepted, bonus_tok))
    }

    /// Sprint R2-3: Lossless `0.0000` TVD Sampled Ultra-Wide Copy-Spec Verification (`T > 0`, `W = 16..2048`)!
    ///
    /// Runs a single TMA prefill sweep over `draft_tokens`, then verifies each 64-row strip with exact
    /// BF16-activation logits + point-mass Leviathan rejection (`q_k(v) = 1[v == d_{k+1}]`):
    /// accepts `d_{k+1}` iff `u_k <= p_k(d_{k+1})`, else samples from the exact zeroed residual
    /// `p_k(v) / (1 - p_k(d_{k+1}))`. Provably `0.0000` TVD at any temperature / top_p!
    pub fn verify_wide_copy_spec_sampled(
        &mut self,
        draft_tokens: &[u32],
        cfg: SampleConfig,
        round_seed: u64,
    ) -> Result<(usize, u32)> {
        if !cfg.temperature.is_finite() || cfg.temperature <= 1e-6 {
            return self.verify_wide_copy_spec(draft_tokens);
        }
        let w = draft_tokens.len();
        if w < 2 || w > 2048 {
            bail!("verify_wide_copy_spec_sampled requires 2 <= W <= 2048, got {w}");
        }
        if w > self.scratch.max_chunk {
            bail!(
                "verify_wide_copy_spec_sampled W={w} exceeds engine max_chunk={}",
                self.scratch.max_chunk
            );
        }
        if self.ring_cap < 1024 + w {
            bail!(
                "verify_wide_copy_spec_sampled W={w} requires ring_cap >= {} (actual {})",
                1024 + w,
                self.ring_cap
            );
        }

        let unpadded_vocab = self.cfg.text_config.unpadded_vocab_size;
        let h = self.cfg.text_config.hidden_size;
        let softcap = self.cfg.text_config.final_logit_softcapping as f32;
        if self.wide_copy.is_none() {
            let wc = WideCopyScratch::new(&self.ctx, unpadded_vocab)?;
            self.engine_alloc_bytes += wc.sconv_ckpt_slab.byte_len()
                + wc.strip64_logits.byte_len()
                + wc.strip64_pv.byte_len()
                + wc.strip64_pi.byte_len()
                + wc.strip64_out.byte_len();
            self.wide_copy = Some(wc);
        }

        let prev_seq = self.seq_len;
        let (ckpt_slab_ptr, max_ckpts, strip_logits_ptr, out_ptr) = {
            let wc = self.wide_copy.as_ref().unwrap();
            (
                wc.sconv_ckpt_slab.device_ptr(),
                wc.max_ckpts,
                wc.strip64_logits.device_ptr(),
                wc.strip64_out.device_ptr(),
            )
        };

        // 1. Snapshot all 192 committed sconv4 histories at `prev_seq` into ckpt 0 (~8 us!)
        self.sconv_k.ckpt_save_all(
            &self.stream,
            self.fast.hist_ptrs.device_ptr(),
            ckpt_slab_ptr,
            0,
            max_ckpts,
        )?;

        // 2. Run full-W TMA prefill sweep (records checkpoints 1..=W/64 & final_norm in scratch.xq!)
        self.wide_ckpt_active = true;
        let empty = HashSet::new();
        let sweep_res = self.forward_chunk_internal(draft_tokens, &empty, None);
        self.wide_ckpt_active = false;
        sweep_res?;

        // 3. Streamed 64-row exact BF16-activation point-mass Leviathan verification (`0.0000` TVD!)
        let is_nvfp4_unembed = matches!(self.weights.unembed, UnembedWeights::Nvfp4 { .. });
        let max_strip = if is_nvfp4_unembed { 32usize } else { 64usize };
        let eps = self.cfg.text_config.rms_norm_eps as f32;

        self.fast.pinned_ms_scfg.as_mut_slice()[0] = SampleControlBlock {
            seed: round_seed,
            temperature: cfg.temperature,
            top_p: cfg.top_p,
        };
        self.fast.pinned_ms_stream_ids.as_mut_slice()[..max_strip].fill(0i32);
        // SAFETY: Persistent pinned host staging buffers outlive DMA + sync per strip below.
        unsafe {
            self.fast.ms_scfg.copy_from_host_prefix_async(
                &self.stream,
                &self.fast.pinned_ms_scfg.as_slice()[..1],
            )?;
            self.fast.ms_stream_ids.copy_from_host_prefix_async(
                &self.stream,
                &self.fast.pinned_ms_stream_ids.as_slice()[..max_strip],
            )?;
        }

        let mut accepted = 1usize; // anchor draft_tokens[0] is always accepted!
        let mut bonus_tok = 0u32;
        let mut strip = 0usize;
        'verify_strips: while strip < w {
            let rows = (w - strip).min(max_strip);
            let pos_dst = &mut self.fast.pinned_ms_pos.as_mut_slice()[..rows];
            let desc_dst = &mut self.fast.pinned_leviathan_descs.as_mut_slice()[..rows];
            for i in 0..rows {
                let g = strip + i;
                pos_dst[i] = g as i32;
                desc_dst[i] = if g + 1 < w {
                    LeviathanRowDesc::from_point_mass(draft_tokens[g + 1])
                } else {
                    LeviathanRowDesc::leaf()
                };
            }
            unsafe {
                self.scratch.pos_ids.copy_from_host_prefix_async(
                    &self.stream,
                    &self.fast.pinned_ms_pos.as_slice()[..rows],
                )?;
                self.fast.leviathan_descs.copy_from_host_prefix_async(
                    &self.stream,
                    &self.fast.pinned_leviathan_descs.as_slice()[..rows],
                )?;
            }

            let x_strip_ptr = self.scratch.xq.device_ptr() + (strip * h * 2) as u64;
            match &self.weights.unembed {
                UnembedWeights::RowFp8 { q_e4m3, row_scales } => {
                    self.dflash_k.lm_head_rowfp8_strip64_bf16(
                        &self.stream,
                        x_strip_ptr,
                        q_e4m3.device_ptr(),
                        row_scales.device_ptr(),
                        softcap,
                        strip_logits_ptr,
                        rows,
                        unpadded_vocab,
                        h,
                    )?;
                }
                UnembedWeights::Nvfp4 { packed_q, bases, offsets_u32, global_scale } => {
                    let ar_strip_ptr = self.scratch.attn_res_out + (strip * h * 4) as u64;
                    self.fast_k.rmsnorm_multi_576_f32_to_out(
                        &self.stream,
                        ar_strip_ptr,
                        [self.weights.final_norm.device_ptr(), 0, 0],
                        [self.scratch.mg_norm_tmp, 0, 0],
                        2,
                        rows,
                        h,
                        1,
                        eps,
                    )?;
                    self.fast_k.lm_head_nvfp4_h2_batch(
                        &self.stream,
                        self.scratch.mg_norm_tmp,
                        packed_q.device_ptr(),
                        bases.device_ptr(),
                        offsets_u32.device_ptr(),
                        *global_scale,
                        softcap,
                        strip_logits_ptr,
                        rows,
                        unpadded_vocab,
                        h,
                    )?;
                }
                _ => {
                    self.lm_head_f32_softcap(&self.stream, x_strip_ptr, strip_logits_ptr, rows)?;
                }
            }
            self.dflash_k.batch_leviathan_topp_fast_ms(
                &self.stream,
                strip_logits_ptr,
                self.fast.sample_part_max.device_ptr(),
                self.fast.sample_part_arg.device_ptr(),
                self.fast.sample_part_z.device_ptr(),
                self.fast.sample_part_cm.device_ptr(),
                self.fast.sample_row_cnt.device_ptr(),
                self.fast.sample_cand_l.device_ptr(),
                self.fast.sample_cand_id.device_ptr(),
                self.scratch.pos_ids.device_ptr(),
                self.fast.ms_scfg.device_ptr(),
                self.fast.ms_stream_ids.device_ptr(),
                self.fast.leviathan_descs.device_ptr(),
                out_ptr,
                rows,
                unpadded_vocab,
            )?;
            unsafe {
                self.ctx.memcpy_dtoh_async(
                    &self.stream,
                    self.fast.pinned_out_u32.as_mut_ptr() as *mut u8,
                    out_ptr,
                    rows * 4,
                )?;
            }
            self.stream.synchronize()?;

            let preds_slice = &self.fast.pinned_out_u32.as_slice()[..rows];
            for (i, &packed) in preds_slice.iter().enumerate() {
                let choice = packed >> 30;
                let tok = packed & 0x3FFF_FFFF;
                if (tok as usize) >= unpadded_vocab {
                    bail!(
                        "verify_wide_copy_spec_sampled GPU Leviathan produced out-of-range token {tok} >= {unpadded_vocab}"
                    );
                }
                let g = strip + i;
                if choice == 1 && g + 1 < w && tok == draft_tokens[g + 1] {
                    accepted += 1;
                } else {
                    bonus_tok = tok;
                    break 'verify_strips;
                }
            }
            strip += rows;
        }

        // 4. Transactional O(1) Commit / Rollback across KV, sconv4, and DFlash 2 taps!
        if accepted == w {
            if let (Some(ref mut df), Some(ref tap_buf)) = (&mut self.dflash2, &self.dflash_tap_prefill) {
                let tap_skip = w.saturating_sub(2048);
                let tap_t = w - tap_skip;
                df.append_target_taps(
                    &self.ctx,
                    &self.stream,
                    tap_buf.device_ptr(),
                    prev_seq + tap_skip,
                    tap_t,
                    self.active_bank_id,
                )?;
            }
            self.seq_len = prev_seq + w;
        } else {
            let q = accepted / 64;
            let rem = accepted % 64;
            if q > 0 {
                if let (Some(ref mut df), Some(ref tap_buf)) = (&mut self.dflash2, &self.dflash_tap_prefill) {
                    let prefix_n = q * 64;
                    df.append_target_taps(
                        &self.ctx,
                        &self.stream,
                        tap_buf.device_ptr(),
                        prev_seq,
                        prefix_n,
                        self.active_bank_id,
                    )?;
                }
            }
            self.sconv_k.ckpt_restore_all(
                &self.stream,
                self.fast.hist_ptrs.device_ptr(),
                ckpt_slab_ptr,
                q,
                max_ckpts,
            )?;
            self.seq_len = prev_seq + q * 64;
            if rem > 0 {
                let rem_slice = &draft_tokens[q * 64..accepted];
                self.forward_chunk_internal(rem_slice, &empty, None)?;
            } else {
                self.stream.synchronize()?;
            }
        }

        Ok((accepted, bonus_tok))
    }

    /// Real diverse-token `W = 8 / 12 / 16` decode verification benchmark (`|union E| = 33..44`)
    /// measuring true speculative-verify latency via cached `spec_graphs` (no replicated-token inflation!).
    /// Returns `(ms_per_step, raw_tok_per_s, mean_active_experts)`.
    pub fn bench_decode_diverse(
        &mut self,
        tokens: &[u32],
        ctx_len: usize,
        w: usize,
        steps: usize,
    ) -> Result<(f64, f64, f64)> {
        assert!((2..=16).contains(&w));
        assert!(tokens.len() >= w * (steps + 2));

        self.reset_state()?;
        if ctx_len > 0 {
            self.seed_synthetic_context(ctx_len)?;
        }

        // Measure real mean |union E| on the first diverse slice
        let unions = self.measure_active_expert_unions(&tokens[..w])?;
        let mean_ue = unions.iter().sum::<usize>() as f64 / unions.len().max(1) as f64;

        // Re-seed cleanly after union measurement
        self.reset_state()?;
        if ctx_len > 0 {
            self.seed_synthetic_context(ctx_len)?;
        }

        let (g_splits, s_splits) = Self::decode_qpack_splits(ctx_len);
        let key = (w, g_splits, s_splits, false, 0u8, false, self.active_bank_id);
        if !self.fast.spec_graphs.contains_key(&key) {
            let cap_stream = self.create_capture_stream()?;
            let spec = SpecExecMode {
                use_sconv_tape: true,
                tap_dflash: false,
                is_tree: false,
            };
            let graph = GuardedStepGraph::capture_plain(&self.ctx, &cap_stream, |s| {
                self.emit_decode_step_fast_mode(s, w, g_splits, s_splits, false, spec)
                    .map_err(|e| crate::ffi::CudaError::InvalidArgument(e.to_string()))
            })?;
            self.fast.spec_graphs.insert(key, graph);
        }

        let make_slots = |slice: &[u32], seq: usize| -> [TokenSlotDesc; 16] {
            let anc = build_linear_ancestors(w, seq);
            let mut slots = [TokenSlotDesc::default(); 16];
            for u in 0..w {
                slots[u] = TokenSlotDesc {
                    token_id: slice[u],
                    position: (seq + u) as i32,
                    anc1: anc[u * 3],
                    anc2: anc[u * 3 + 1],
                    anc3: anc[u * 3 + 2],
                    stream_id: 0,
                    parent_slot: if u == 0 { -1 } else { (u - 1) as i32 },
                    pass: 0,
                };
            }
            slots
        };

        // 2 warmup steps with diverse tokens
        for s in 0..2 {
            let seq = ctx_len + s * w;
            let ctrl = StepControlBlock {
                active: 1, seq_len: seq as i32, batch_w: w as i32,
                eos_token_id: self.cfg.eos_token_id, last_token_id: tokens[s * w],
                steps_done: 0, max_steps: 1, ring_cap: self.ring_cap as i32, cond_handle: 0,
            };
            let slots = make_slots(&tokens[s * w..(s + 1) * w], seq);
            unsafe {
                self.fast.ctrl.copy_from_host_async(&self.stream, &[ctrl])?;
                self.fast.slots.copy_from_host_async(&self.stream, &slots)?;
            }
            self.fast.spec_graphs.get(&key).unwrap().launch(&self.stream)?;
        }
        self.stream.synchronize()?;

        let t0 = Instant::now();
        for s in 0..steps {
            let tok_off = (s + 2) * w;
            let seq = ctx_len + s * w;
            let ctrl = StepControlBlock {
                active: 1, seq_len: seq as i32, batch_w: w as i32,
                eos_token_id: self.cfg.eos_token_id, last_token_id: tokens[tok_off],
                steps_done: 0, max_steps: 1, ring_cap: self.ring_cap as i32, cond_handle: 0,
            };
            let slots = make_slots(&tokens[tok_off..tok_off + w], seq);
            unsafe {
                self.fast.ctrl.copy_from_host_async(&self.stream, &[ctrl])?;
                self.fast.slots.copy_from_host_async(&self.stream, &slots)?;
            }
            self.fast.spec_graphs.get(&key).unwrap().launch(&self.stream)?;
        }
        self.stream.synchronize()?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let ms_per_step = elapsed_ms / steps as f64;
        let raw_tok_s = (w as f64 * 1000.0) / ms_per_step;
        Ok((ms_per_step, raw_tok_s, mean_ue))
    }

    /// Real CUDA-Graphed per-stage cold-HBM micro-breakdown for `W=1` and diverse `W=2..16`!
    /// Captures REAL per-visit routes from an actual forward pass into 48-slot route buffers,
    /// then times each stage across ALL 48 (or 44/4/40/8) distinct layers inside a single CUDA graph.
    pub fn bench_graph_stage_breakdown(&mut self, tokens: &[u32], ctx_len: usize) -> Result<()> {
        let w = tokens.len();
        assert!((1..=16).contains(&w));
        self.reset_state()?;
        if ctx_len > 0 {
            self.seed_synthetic_context(ctx_len)?;
        }
        self.prepare_decode_ctrl(tokens, 1)?;
        let (g_splits, s_splits) = Self::decode_qpack_splits(ctx_len);

        let tc = &self.cfg.text_config;
        let h = tc.hidden_size;
        let inter = tc.intermediate_size;
        let eps = tc.rms_norm_eps as f32;
        let tok_bytes_f32 = w * h * 4;
        let d_toks = self.scratch.tok_ids.device_ptr();
        let d_pos = self.scratch.pos_ids.device_ptr();
        let d_anc = self.scratch.ancestors.device_ptr();
        let d_ctrl = self.fast.ctrl.device_ptr();
        let spec = SpecExecMode { use_sconv_tape: w > 1, tap_dflash: false, is_tree: false };

        let visit_schedule: Vec<(usize, usize, bool)> = {
            let mut v = Vec::with_capacity(48);
            for l in 0..6 { v.push((l, l, false)); }
            for l in 6..18 { v.push((l, l, false)); }
            for pass in 1..3 {
                for ll in 0..12 { v.push((6 + ll, 6 + pass * 12 + ll, true)); }
            }
            for l in 18..24 { v.push((l, 42 + (l - 18), false)); }
            v
        };

        // Allocate 48-visit route snapshots so MoE stages run on 100% REAL diverse routes!
        let r_ue = self.ctx.alloc_zeroed::<i32>(48 * 128)?;
        let r_eo = self.ctx.alloc_zeroed::<i32>(48 * 129)?;
        let r_st = self.ctx.alloc_zeroed::<i32>(48 * 256)?;
        let r_ss = self.ctx.alloc_zeroed::<i32>(48 * 256)?;
        let r_t2s = self.ctx.alloc_zeroed::<i32>(48 * 256)?;
        let r_nu = self.ctx.alloc_zeroed::<i32>(48)?;
        let r_rlogits = self.ctx.alloc_zeroed::<f32>(48 * 128)?;
        let r_topk_i = self.ctx.alloc_zeroed::<i32>(48 * 8)?;
        let r_topk_w = self.ctx.alloc_zeroed::<f32>(48 * 128)?;

        // Run 1 real forward pass capturing each visit's actual routes
        self.fast_k.step_unpack_slots(&self.stream, self.fast.slots.device_ptr(), d_toks, d_pos, d_anc, w)?;
        self.elem_k.embed_norm_lookup(
            &self.stream, d_toks, self.weights.embed.device_ptr(),
            self.weights.embed_norm.device_ptr(), self.scratch.h.device_ptr(), w, h, eps,
        )?;
        let mut num_blocks = 0usize;
        for (idx, &(layer_idx, visit_idx, has_messages)) in visit_schedule.iter().enumerate() {
            if idx == 6 {
                self.ctx.memcpy_dtod_async(&self.stream, self.scratch.pre_loop_h.device_ptr(), self.scratch.h.device_ptr(), tok_bytes_f32)?;
            }
            if idx == 18 || idx == 30 {
                let prev_blk_src = self.scratch.block_states.device_ptr() + (2 * tok_bytes_f32) as u64;
                self.ctx.memcpy_dtod_async(&self.stream, self.scratch.prev_block.device_ptr(), prev_blk_src, tok_bytes_f32)?;
                self.ctx.memcpy_dtod_async(&self.stream, self.scratch.prev_h.device_ptr(), self.scratch.h.device_ptr(), tok_bytes_f32)?;
                self.ctx.memcpy_dtod_async(&self.stream, self.scratch.h.device_ptr(), self.scratch.pre_loop_h.device_ptr(), tok_bytes_f32)?;
                num_blocks = 1;
            }
            self.emit_layer_fast(&self.stream, layer_idx, visit_idx, w, &mut num_blocks, has_messages, d_pos, d_anc, d_ctrl, g_splits, s_splits, spec)?;
            self.ctx.memcpy_dtod_async(&self.stream, r_ue.device_ptr() + (idx * 128 * 4) as u64, self.fast.moe_ue.device_ptr(), 128 * 4)?;
            self.ctx.memcpy_dtod_async(&self.stream, r_eo.device_ptr() + (idx * 129 * 4) as u64, self.fast.moe_eo.device_ptr(), 129 * 4)?;
            self.ctx.memcpy_dtod_async(&self.stream, r_st.device_ptr() + (idx * 256 * 4) as u64, self.fast.moe_st.device_ptr(), 256 * 4)?;
            self.ctx.memcpy_dtod_async(&self.stream, r_ss.device_ptr() + (idx * 256 * 4) as u64, self.fast.moe_ss.device_ptr(), 256 * 4)?;
            self.ctx.memcpy_dtod_async(&self.stream, r_t2s.device_ptr() + (idx * 256 * 4) as u64, self.fast.moe_t2s.device_ptr(), 256 * 4)?;
            self.ctx.memcpy_dtod_async(&self.stream, r_nu.device_ptr() + (idx * 4) as u64, self.fast.moe_nu.device_ptr(), 4)?;
            self.ctx.memcpy_dtod_async(&self.stream, r_rlogits.device_ptr() + (idx * 128 * 4) as u64, self.fast.router_logits.device_ptr(), 128 * 4)?;
            self.ctx.memcpy_dtod_async(&self.stream, r_topk_i.device_ptr() + (idx * 8 * 4) as u64, self.scratch.topk_idx.device_ptr(), 8 * 4)?;
            self.ctx.memcpy_dtod_async(&self.stream, r_topk_w.device_ptr() + (idx * 128 * 4) as u64, self.scratch.topk_w.device_ptr(), (w * 8) * 4)?;
        }
        self.stream.synchronize()?;
        let mut h_nu = vec![0i32; 48];
        r_nu.copy_to_host_prefix(&mut h_nu)?;
        let mean_ue = if w == 1 { 8.0 } else { h_nu.iter().map(|&x| x as f64).sum::<f64>() / 48.0 };

        fn time_stage<F: FnMut(&CudaStream) -> Result<()>>(
            ctx: &CudaContext,
            stream: &CudaStream,
            name: &str,
            calls: usize,
            mut emit: F,
        ) -> Result<f64> {
            let cap_s = ctx.create_stream()?;
            let g = GuardedStepGraph::capture_plain(ctx, &cap_s, |s| {
                emit(s).map_err(|e| crate::ffi::CudaError::InvalidArgument(e.to_string()))
            })?;
            for _ in 0..4 { g.launch(stream)?; }
            stream.synchronize()?;
            let iters = 32usize;
            let t0 = Instant::now();
            for _ in 0..iters { g.launch(stream)?; }
            stream.synchronize()?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            let us = ms * 1000.0 / calls.max(1) as f64;
            println!("  {name:<26} {calls:>3} calls  {ms:>6.3} ms  ({us:>6.1} us/call)");
            Ok(ms)
        }
        macro_rules! run_stage {
            ($name:expr, $calls:expr, $body:expr) => {
                time_stage(&self.ctx, &self.stream, $name, $calls, $body)
            };
        }

        println!("\n=== IN-GRAPH COLD-HBM STAGE BREAKDOWN (W={w}, ctx={ctx_len}, G{g_splits:02}/S{s_splits:02}, mean |uE|={mean_ue:.1}) ===");
        let mut sum_ms = 0.0;

        // 1. AttnRes + Controllers + RMSNorm (matching emit_layer_fast exact calls across all 48 visits!)
        sum_ms += run_stage!("01_attnres_ctrl_norm", 48, |s| {
            let mut nb = 0usize;
            for &(l, _v, has_m) in &visit_schedule {
                let lw = &self.weights.layers[l];
                let (bwq, _, _, _) = self.attn_mats(l);
                let is_fp8 = matches!(bwq, DenseMatrix::RowFp8 { .. });
                if !has_m {
                    if l == 0 {
                        let AttnNormWeights::Shared(nw) = &lw.attn_norm else { unreachable!() };
                        if w > 1 && is_fp8 {
                            self.fast_k.rmsnorm_multi_576_f32_to_out(s, self.scratch.h.device_ptr(), [nw.device_ptr(), 0, 0], [self.scratch.xq.device_ptr(), 0, 0], 3, w, h, 1, eps)?;
                        } else {
                            self.loop_k.launch_rmsnorm_f32_to_bf16(s, self.scratch.h.device_ptr(), nw.device_ptr(), self.scratch.xq.device_ptr(), w, h, eps)?;
                        }
                    } else {
                        let m = if is_fp8 { if w == 1 { 1 } else { 3 } } else { 0 };
                        match &lw.attn_norm {
                            AttnNormWeights::Shared(nw) => self.fast_k.fused_attn_res_rmsnorm_mode(s, self.scratch.block_states.device_ptr(), self.scratch.h.device_ptr(), self.weights.attn_queries[l - 1].device_ptr(), [nw.device_ptr(), 0, 0], 0, [self.scratch.xq.device_ptr(), 0, 0], 0, m, w, h, nb, 1, eps)?,
                            AttnNormWeights::Separate { q, k, v } => self.fast_k.fused_attn_res_rmsnorm_mode(s, self.scratch.block_states.device_ptr(), self.scratch.h.device_ptr(), self.weights.attn_queries[l - 1].device_ptr(), [q.device_ptr(), k.device_ptr(), v.device_ptr()], 0, [self.scratch.xq.device_ptr(), self.scratch.xk, self.scratch.xv], 0, m, w, h, nb, 3, eps)?,
                        }
                    }
                } else {
                    let nq = if lw.is_global { 3 } else { 1 };
                    let ll = l - 6;
                    let ctrl = lw.controllers.as_ref().unwrap();
                    let nws = match &lw.attn_norm {
                        AttnNormWeights::Shared(nw) => [nw.device_ptr(); 3],
                        AttnNormWeights::Separate { q, k, v } => [q.device_ptr(), k.device_ptr(), v.device_ptr()],
                    };
                    self.fast_k.fused_cross_pass_and_attn_res(s, self.scratch.prev_block.device_ptr(), self.scratch.prev_h.device_ptr(), self.weights.cross_pass_queries[ll].device_ptr(), self.scratch.msgs.device_ptr(), self.scratch.block_states.device_ptr(), self.scratch.h.device_ptr(), self.weights.attn_queries[l - 1].device_ptr(), self.scratch.attn_res_out, self.fast.mg_concat.device_ptr(), w, h, nb, nq, eps)?;
                    let base = self.scratch.attn_res_out;
                    let (hq, hk, hv) = if lw.is_global { (base, base + tok_bytes_f32 as u64, base + (2 * tok_bytes_f32) as u64) } else { (base, base, base) };
                    let (ca, ck, cv) = (ctrl.attn.rowfp8.as_ref().unwrap(), ctrl.k.rowfp8.as_ref().unwrap(), ctrl.v.rowfp8.as_ref().unwrap());
                    if w > 1 {
                        self.fast_k.mg_weight_reused_rowfp8_batch(s, [hq, hk, hv], self.scratch.msgs.device_ptr(), self.fast.mg_concat.device_ptr(), self.fast.mg_z3.device_ptr(), [ca.down_q.device_ptr(), ck.down_q.device_ptr(), cv.down_q.device_ptr()], [ca.down_s.device_ptr(), ck.down_s.device_ptr(), cv.down_s.device_ptr()], [ca.forget_q.device_ptr(), ck.forget_q.device_ptr(), cv.forget_q.device_ptr()], [ca.forget_s.device_ptr(), ck.forget_s.device_ptr(), cv.forget_s.device_ptr()], [ca.gain_q.device_ptr(), ck.gain_q.device_ptr(), cv.gain_q.device_ptr()], [ca.gain_s.device_ptr(), ck.gain_s.device_ptr(), cv.gain_s.device_ptr()], self.scratch.mg_tmp, 0, w, 3)?;
                        self.fast_k.rmsnorm_multi_576_f32_to_out(s, self.scratch.mg_tmp, nws, [self.scratch.xq.device_ptr(), self.scratch.xk, self.scratch.xv], 3, w, h, 3, eps)?;
                    } else {
                        self.fast_k.message_gate_multi_rowfp8(s, [hq, hk, hv], self.scratch.msgs.device_ptr(), [ca.down_q.device_ptr(), ck.down_q.device_ptr(), cv.down_q.device_ptr()], [ca.down_s.device_ptr(), ck.down_s.device_ptr(), cv.down_s.device_ptr()], [ca.forget_q.device_ptr(), ck.forget_q.device_ptr(), cv.forget_q.device_ptr()], [ca.forget_s.device_ptr(), ck.forget_s.device_ptr(), cv.forget_s.device_ptr()], [ca.gain_q.device_ptr(), ck.gain_q.device_ptr(), cv.gain_q.device_ptr()], [ca.gain_s.device_ptr(), ck.gain_s.device_ptr(), cv.gain_s.device_ptr()], self.fast.mg_concat.device_ptr(), self.fast.mg_z3.device_ptr(), self.scratch.mg_tmp, self.fast.mg_sum_sq.device_ptr(), true, w, h, tc.loop_config.gate_rank, 3, eps)?;
                    }
                }
                if lw.is_boundary { nb = (nb + 1).min(4); }
                // MLP-side AttnRes + controller + norm
                if !has_m {
                    self.fast_k.fused_attn_res_rmsnorm_mode(s, self.scratch.block_states.device_ptr(), self.scratch.residual.device_ptr(), self.weights.mlp_queries[l].device_ptr(), [lw.mlp_norm.device_ptr(), 0, 0], 0, [self.scratch.xq.device_ptr(), 0, 0], 0, if w > 1 { 2 } else { 0 }, w, h, nb, 1, eps)?;
                } else {
                    let cm = lw.controllers.as_ref().unwrap().mlp.rowfp8.as_ref().unwrap();
                    let mlp_msg = self.scratch.msgs.device_ptr() + (3 * tok_bytes_f32) as u64;
                    let mg_c = self.fast.mg_concat.device_ptr() + (3 * w * 2 * h * 2) as u64;
                    self.fast_k.fused_attn_res_rmsnorm(s, self.scratch.block_states.device_ptr(), self.scratch.residual.device_ptr(), self.weights.mlp_queries[l].device_ptr(), [0, 0, 0], self.scratch.attn_res_out, [0, 0, 0], mg_c, false, w, h, nb, 1, eps)?;
                    if w > 1 {
                        self.fast_k.mg_weight_reused_rowfp8_batch(s, [self.scratch.attn_res_out, 0, 0], mlp_msg, mg_c, self.fast.mg_z3.device_ptr(), [cm.down_q.device_ptr(), 0, 0], [cm.down_s.device_ptr(), 0, 0], [cm.forget_q.device_ptr(), 0, 0], [cm.forget_s.device_ptr(), 0, 0], [cm.gain_q.device_ptr(), 0, 0], [cm.gain_s.device_ptr(), 0, 0], self.scratch.mg_tmp, self.fast.mg_sum_sq.device_ptr(), w, 1)?;
                    } else {
                        self.fast_k.message_gate_multi_rowfp8(s, [self.scratch.attn_res_out, 0, 0], mlp_msg, [cm.down_q.device_ptr(), 0, 0], [cm.down_s.device_ptr(), 0, 0], [cm.forget_q.device_ptr(), 0, 0], [cm.forget_s.device_ptr(), 0, 0], [cm.gain_q.device_ptr(), 0, 0], [cm.gain_s.device_ptr(), 0, 0], mg_c, self.fast.mg_z3.device_ptr(), self.scratch.mg_tmp, self.fast.mg_sum_sq.device_ptr(), true, w, h, tc.loop_config.gate_rank, 1, eps)?;
                    }
                }
            }
            Ok(())
        })?;
        // Sub-stage breakdown of 01 (informational, not added to sum_ms)
        let _ = run_stage!("  01a_attnres_only", 71, |s| {
            let mut nb = 0usize;
            for &(l, _v, has_m) in &visit_schedule {
                let lw = &self.weights.layers[l];
                let (bwq, _, _, _) = self.attn_mats(l);
                let is_fp8 = matches!(bwq, DenseMatrix::RowFp8 { .. });
                if !has_m && l > 0 {
                    let m = if is_fp8 { if w == 1 { 1 } else { 3 } } else { 0 };
                    match &lw.attn_norm {
                        AttnNormWeights::Shared(nw) => self.fast_k.fused_attn_res_rmsnorm_mode(s, self.scratch.block_states.device_ptr(), self.scratch.h.device_ptr(), self.weights.attn_queries[l - 1].device_ptr(), [nw.device_ptr(), 0, 0], 0, [self.scratch.xq.device_ptr(), 0, 0], 0, m, w, h, nb, 1, eps)?,
                        AttnNormWeights::Separate { q, k, v } => self.fast_k.fused_attn_res_rmsnorm_mode(s, self.scratch.block_states.device_ptr(), self.scratch.h.device_ptr(), self.weights.attn_queries[l - 1].device_ptr(), [q.device_ptr(), k.device_ptr(), v.device_ptr()], 0, [self.scratch.xq.device_ptr(), self.scratch.xk, self.scratch.xv], 0, m, w, h, nb, 3, eps)?,
                    }
                }
                if lw.is_boundary { nb = (nb + 1).min(4); }
                if !has_m {
                    self.fast_k.fused_attn_res_rmsnorm_mode(s, self.scratch.block_states.device_ptr(), self.scratch.residual.device_ptr(), self.weights.mlp_queries[l].device_ptr(), [lw.mlp_norm.device_ptr(), 0, 0], 0, [self.scratch.xq.device_ptr(), 0, 0], 0, if w > 1 { 2 } else { 0 }, w, h, nb, 1, eps)?;
                } else {
                    let mg_c = self.fast.mg_concat.device_ptr() + (3 * w * 2 * h * 2) as u64;
                    self.fast_k.fused_attn_res_rmsnorm(s, self.scratch.block_states.device_ptr(), self.scratch.residual.device_ptr(), self.weights.mlp_queries[l].device_ptr(), [0, 0, 0], self.scratch.attn_res_out, [0, 0, 0], mg_c, false, w, h, nb, 1, eps)?;
                }
            }
            Ok(())
        })?;
        let _ = run_stage!("  01b_crosspass_only", 24, |s| {
            let mut nb = 0usize;
            for &(l, _v, has_m) in &visit_schedule {
                let lw = &self.weights.layers[l];
                if has_m {
                    let nq = if lw.is_global { 3 } else { 1 };
                    let ll = l - 6;
                    self.fast_k.fused_cross_pass_and_attn_res(s, self.scratch.prev_block.device_ptr(), self.scratch.prev_h.device_ptr(), self.weights.cross_pass_queries[ll].device_ptr(), self.scratch.msgs.device_ptr(), self.scratch.block_states.device_ptr(), self.scratch.h.device_ptr(), self.weights.attn_queries[l - 1].device_ptr(), self.scratch.attn_res_out, self.fast.mg_concat.device_ptr(), w, h, nb, nq, eps)?;
                }
                if lw.is_boundary { nb = (nb + 1).min(4); }
            }
            Ok(())
        })?;
        let _ = run_stage!("  01c_mg_attn_3ctrl", 24, |s| {
            for &(l, _v, has_m) in &visit_schedule {
                if !has_m { continue; }
                let lw = &self.weights.layers[l];
                let ctrl = lw.controllers.as_ref().unwrap();
                let base = self.scratch.attn_res_out;
                let (hq, hk, hv) = if lw.is_global { (base, base + tok_bytes_f32 as u64, base + (2 * tok_bytes_f32) as u64) } else { (base, base, base) };
                let (ca, ck, cv) = (ctrl.attn.rowfp8.as_ref().unwrap(), ctrl.k.rowfp8.as_ref().unwrap(), ctrl.v.rowfp8.as_ref().unwrap());
                if w > 1 {
                    self.fast_k.mg_weight_reused_rowfp8_batch(s, [hq, hk, hv], self.scratch.msgs.device_ptr(), self.fast.mg_concat.device_ptr(), self.fast.mg_z3.device_ptr(), [ca.down_q.device_ptr(), ck.down_q.device_ptr(), cv.down_q.device_ptr()], [ca.down_s.device_ptr(), ck.down_s.device_ptr(), cv.down_s.device_ptr()], [ca.forget_q.device_ptr(), ck.forget_q.device_ptr(), cv.forget_q.device_ptr()], [ca.forget_s.device_ptr(), ck.forget_s.device_ptr(), cv.forget_s.device_ptr()], [ca.gain_q.device_ptr(), ck.gain_q.device_ptr(), cv.gain_q.device_ptr()], [ca.gain_s.device_ptr(), ck.gain_s.device_ptr(), cv.gain_s.device_ptr()], self.scratch.mg_tmp, 0, w, 3)?;
                } else {
                    self.fast_k.message_gate_multi_rowfp8(s, [hq, hk, hv], self.scratch.msgs.device_ptr(), [ca.down_q.device_ptr(), ck.down_q.device_ptr(), cv.down_q.device_ptr()], [ca.down_s.device_ptr(), ck.down_s.device_ptr(), cv.down_s.device_ptr()], [ca.forget_q.device_ptr(), ck.forget_q.device_ptr(), cv.forget_q.device_ptr()], [ca.forget_s.device_ptr(), ck.forget_s.device_ptr(), cv.forget_s.device_ptr()], [ca.gain_q.device_ptr(), ck.gain_q.device_ptr(), cv.gain_q.device_ptr()], [ca.gain_s.device_ptr(), ck.gain_s.device_ptr(), cv.gain_s.device_ptr()], self.fast.mg_concat.device_ptr(), self.fast.mg_z3.device_ptr(), self.scratch.mg_tmp, self.fast.mg_sum_sq.device_ptr(), true, w, h, tc.loop_config.gate_rank, 3, eps)?;
                }
            }
            Ok(())
        })?;
        let _ = run_stage!("  01d_mg_mlp_1ctrl", 24, |s| {
            for &(l, _v, has_m) in &visit_schedule {
                if !has_m { continue; }
                let lw = &self.weights.layers[l];
                let cm = lw.controllers.as_ref().unwrap().mlp.rowfp8.as_ref().unwrap();
                let mlp_msg = self.scratch.msgs.device_ptr() + (3 * tok_bytes_f32) as u64;
                let mg_c = self.fast.mg_concat.device_ptr() + (3 * w * 2 * h * 2) as u64;
                if w > 1 {
                    self.fast_k.mg_weight_reused_rowfp8_batch(s, [self.scratch.attn_res_out, 0, 0], mlp_msg, mg_c, self.fast.mg_z3.device_ptr(), [cm.down_q.device_ptr(), 0, 0], [cm.down_s.device_ptr(), 0, 0], [cm.forget_q.device_ptr(), 0, 0], [cm.forget_s.device_ptr(), 0, 0], [cm.gain_q.device_ptr(), 0, 0], [cm.gain_s.device_ptr(), 0, 0], self.scratch.mg_tmp, self.fast.mg_sum_sq.device_ptr(), w, 1)?;
                } else {
                    self.fast_k.message_gate_multi_rowfp8(s, [self.scratch.attn_res_out, 0, 0], mlp_msg, [cm.down_q.device_ptr(), 0, 0], [cm.down_s.device_ptr(), 0, 0], [cm.forget_q.device_ptr(), 0, 0], [cm.forget_s.device_ptr(), 0, 0], [cm.gain_q.device_ptr(), 0, 0], [cm.gain_s.device_ptr(), 0, 0], mg_c, self.fast.mg_z3.device_ptr(), self.scratch.mg_tmp, self.fast.mg_sum_sq.device_ptr(), true, w, h, tc.loop_config.gate_rank, 1, eps)?;
                }
            }
            Ok(())
        })?;
        if w > 1 {
            let _ = run_stage!("  01e_rmsnorm_attn_24", 24, |s| {
                for &(l, _v, has_m) in &visit_schedule {
                    if !has_m { continue; }
                    let lw = &self.weights.layers[l];
                    let nws = match &lw.attn_norm {
                        AttnNormWeights::Shared(nw) => [nw.device_ptr(); 3],
                        AttnNormWeights::Separate { q, k, v } => [q.device_ptr(), k.device_ptr(), v.device_ptr()],
                    };
                    self.fast_k.rmsnorm_multi_576_f32_to_out(s, self.scratch.mg_tmp, nws, [self.scratch.xq.device_ptr(), self.scratch.xk, self.scratch.xv], 3, w, h, 3, eps)?;
                }
                Ok(())
            })?;
        }

        // 2. Dense QKVGRS (all 48 visits)
        sum_ms += run_stage!("02_dense_qkvgrs", 48, |s| {
            for &(l, _v, _hm) in &visit_schedule {
                let lw = &self.weights.layers[l];
                let (bwq, bwk, bwv, _) = self.attn_mats(l);
                let (DenseMatrix::RowFp8 { q_e4m3: wqq, row_scales: wqs, .. }, DenseMatrix::RowFp8 { q_e4m3: wkq, row_scales: wks, .. }, DenseMatrix::RowFp8 { q_e4m3: wvq, row_scales: wvs, .. }, DenseMatrix::RowFp8 { q_e4m3: wgq, row_scales: wgs, .. }) = (bwq, bwk, bwv, &lw.gate_attn) else { continue };
                let (kp, vp) = match &lw.kv_sconv { KvSConvWeights::Static { .. } => (0, 0), KvSConvWeights::Dynamic { k_proj, v_proj, .. } => (k_proj.device_ptr(), v_proj.device_ptr()) };
                let (wrq, wrs) = match &lw.wr_rowfp8 { Some((q, sc, _)) => (q.device_ptr(), sc.device_ptr()), None => (lw.wr.device_ptr(), 0) };
                if w == 1 {
                    self.fast_k.fused_attn_proj_rowfp8_h2_w1(s, self.scratch.xq.device_ptr(), self.scratch.xk, self.scratch.xv, true, 0, 0, 0, 0, 0, eps, wqq.device_ptr(), wqs.device_ptr(), wkq.device_ptr(), wks.device_ptr(), wvq.device_ptr(), wvs.device_ptr(), wgq.device_ptr(), wgs.device_ptr(), wrq, wrs, lw.sink_proj.device_ptr(), kp, vp, self.scratch.q, self.scratch.k_raw, self.scratch.v_raw, self.scratch.gate_attn, self.scratch.r, self.scratch.sinks, self.scratch.dyn_w, self.scratch.dyn_w_v)?;
                } else {
                    self.fast_k.fused_attn_proj_rowfp8_h2_batch(s, self.scratch.xq.device_ptr(), self.scratch.xk, self.scratch.xv, wqq.device_ptr(), wqs.device_ptr(), wkq.device_ptr(), wks.device_ptr(), wvq.device_ptr(), wvs.device_ptr(), wgq.device_ptr(), wgs.device_ptr(), wrq, wrs, lw.sink_proj.device_ptr(), kp, vp, self.scratch.q, self.scratch.k_raw, self.scratch.v_raw, self.scratch.gate_attn, self.scratch.r, self.scratch.sinks, self.scratch.dyn_w, self.scratch.dyn_w_v, w)?;
                }
            }
            Ok(())
        })?;

        // 3. QKVR + Attention (48 visits: 8 global + 40 SWA)
        sum_ms += run_stage!("03_qkvr_and_attn", 48, |s| {
            let ohs = if w == 1 { 1.0 / 128.0 } else { 1.0 };
            for &(l, v, _hm) in &visit_schedule {
                let lw = &self.weights.layers[l];
                let cs = &self.conv_states[v];
                let (ksw, vsw) = match &lw.kv_sconv { KvSConvWeights::Static { k_w, v_w } => (k_w.device_ptr(), v_w.device_ptr()), KvSConvWeights::Dynamic { k_static, v_static, .. } => (k_static.device_ptr(), v_static.device_ptr()) };
                if let Some(gi) = self.visit_to_global[v] {
                    let gkv = &self.global_kv[gi];
                    if w == 1 && g_splits == 1 {
                        self.fast_k.flash_decode_short_fused_qkvr_global(s, self.scratch.q, lw.q_clip_scale.device_ptr(), self.scratch.r, lw.rel_clip_scale.device_ptr(), self.scratch.k_raw, cs.k_hist.device_ptr(), ksw, self.scratch.dyn_w, self.scratch.v_raw, cs.v_hist.device_ptr(), vsw, self.scratch.dyn_w_v, lw.rel_proj_t.device_ptr(), self.scratch.sinks, gkv.k_pages.device_ptr(), gkv.k_scales.device_ptr(), gkv.v_pages.device_ptr(), gkv.v_scales.device_ptr(), self.page_table.device_ptr(), d_pos, d_anc, self.scratch.gate_attn, self.scratch.attn_out, tc.rel_extent, tc.qk_l2_clip_threshold as f32, tc.rel_l2_clip_threshold as f32, tc.log_scaling_alpha as f32, tc.log_scaling_n_floor as f32, eps, ohs)?;
                    } else {
                        self.fast_k.fused_qkvr_sconv_clip_kv_append(s, self.scratch.q, lw.q_clip_scale.device_ptr(), self.scratch.r, lw.rel_clip_scale.device_ptr(), self.scratch.k_raw, cs.k_hist.device_ptr(), ksw, self.scratch.dyn_w, self.scratch.v_raw, cs.v_hist.device_ptr(), vsw, self.scratch.dyn_w_v, d_pos, d_anc, gkv.k_pages.device_ptr(), gkv.k_scales.device_ptr(), gkv.v_pages.device_ptr(), gkv.v_scales.device_ptr(), self.page_table.device_ptr(), d_ctrl, w, true, self.ring_cap, tc.qk_l2_clip_threshold as f32, tc.rel_l2_clip_threshold as f32, tc.log_scaling_alpha as f32, tc.log_scaling_n_floor as f32, eps)?;
                        self.fast_k.flash_decode_splitk_global(s, self.scratch.q, self.scratch.r, lw.rel_proj_t.device_ptr(), self.scratch.sinks, gkv.k_pages.device_ptr(), gkv.k_scales.device_ptr(), gkv.v_pages.device_ptr(), gkv.v_scales.device_ptr(), self.page_table.device_ptr(), d_pos, self.scratch.splitk_m, self.scratch.splitk_l, self.scratch.splitk_o, self.scratch.gate_attn, self.scratch.attn_out, w, 24, 8, g_splits, tc.rel_extent, ohs)?;
                    }
                } else {
                    let si = self.visit_to_swa[v].unwrap();
                    let skv = &self.swa_kv[si];
                    if w == 1 && s_splits == 1 {
                        self.fast_k.flash_decode_short_fused_qkvr_swa(s, self.scratch.q, lw.q_clip_scale.device_ptr(), self.scratch.r, lw.rel_clip_scale.device_ptr(), self.scratch.k_raw, cs.k_hist.device_ptr(), ksw, self.scratch.v_raw, cs.v_hist.device_ptr(), vsw, lw.rel_proj_t.device_ptr(), self.scratch.sinks, skv.k_ring.device_ptr(), skv.k_scales.device_ptr(), skv.v_ring.device_ptr(), skv.v_scales.device_ptr(), d_pos, d_anc, self.scratch.gate_attn, self.scratch.attn_out, tc.sliding_window_size, self.ring_cap, tc.rel_extent, tc.qk_l2_clip_threshold as f32, tc.rel_l2_clip_threshold as f32, eps, ohs)?;
                    } else {
                        self.fast_k.fused_qkvr_sconv_clip_kv_append(s, self.scratch.q, lw.q_clip_scale.device_ptr(), self.scratch.r, lw.rel_clip_scale.device_ptr(), self.scratch.k_raw, cs.k_hist.device_ptr(), ksw, 0, self.scratch.v_raw, cs.v_hist.device_ptr(), vsw, 0, d_pos, d_anc, skv.k_ring.device_ptr(), skv.k_scales.device_ptr(), skv.v_ring.device_ptr(), skv.v_scales.device_ptr(), 0, d_ctrl, w, false, self.ring_cap, tc.qk_l2_clip_threshold as f32, tc.rel_l2_clip_threshold as f32, tc.log_scaling_alpha as f32, tc.log_scaling_n_floor as f32, eps)?;
                        self.fast_k.flash_decode_splitk_swa(s, self.scratch.q, self.scratch.r, lw.rel_proj_t.device_ptr(), self.scratch.sinks, skv.k_ring.device_ptr(), skv.k_scales.device_ptr(), skv.v_ring.device_ptr(), skv.v_scales.device_ptr(), d_pos, self.scratch.splitk_m, self.scratch.splitk_l, self.scratch.splitk_o, self.scratch.gate_attn, self.scratch.attn_out, w, 24, 8, s_splits, tc.sliding_window_size, self.ring_cap, tc.rel_extent, ohs)?;
                    }
                }
            }
            Ok(())
        })?;
        if w > 1 {
            let _ = run_stage!("  03a_qkvr_append_only", 48, |s| {
                for &(l, v, _hm) in &visit_schedule {
                    let lw = &self.weights.layers[l];
                    let cs = &self.conv_states[v];
                    let (ksw, vsw) = match &lw.kv_sconv { KvSConvWeights::Static { k_w, v_w } => (k_w.device_ptr(), v_w.device_ptr()), KvSConvWeights::Dynamic { k_static, v_static, .. } => (k_static.device_ptr(), v_static.device_ptr()) };
                    if let Some(gi) = self.visit_to_global[v] {
                        let gkv = &self.global_kv[gi];
                        self.fast_k.fused_qkvr_sconv_clip_kv_append(s, self.scratch.q, lw.q_clip_scale.device_ptr(), self.scratch.r, lw.rel_clip_scale.device_ptr(), self.scratch.k_raw, cs.k_hist.device_ptr(), ksw, self.scratch.dyn_w, self.scratch.v_raw, cs.v_hist.device_ptr(), vsw, self.scratch.dyn_w_v, d_pos, d_anc, gkv.k_pages.device_ptr(), gkv.k_scales.device_ptr(), gkv.v_pages.device_ptr(), gkv.v_scales.device_ptr(), self.page_table.device_ptr(), d_ctrl, w, true, self.ring_cap, tc.qk_l2_clip_threshold as f32, tc.rel_l2_clip_threshold as f32, tc.log_scaling_alpha as f32, tc.log_scaling_n_floor as f32, eps)?;
                    } else {
                        let si = self.visit_to_swa[v].unwrap();
                        let skv = &self.swa_kv[si];
                        self.fast_k.fused_qkvr_sconv_clip_kv_append(s, self.scratch.q, lw.q_clip_scale.device_ptr(), self.scratch.r, lw.rel_clip_scale.device_ptr(), self.scratch.k_raw, cs.k_hist.device_ptr(), ksw, 0, self.scratch.v_raw, cs.v_hist.device_ptr(), vsw, 0, d_pos, d_anc, skv.k_ring.device_ptr(), skv.k_scales.device_ptr(), skv.v_ring.device_ptr(), skv.v_scales.device_ptr(), 0, d_ctrl, w, false, self.ring_cap, tc.qk_l2_clip_threshold as f32, tc.rel_l2_clip_threshold as f32, tc.log_scaling_alpha as f32, tc.log_scaling_n_floor as f32, eps)?;
                    }
                }
                Ok(())
            })?;
            let _ = run_stage!("  03b_attn_only", 48, |s| {
                let ohs = 1.0;
                for &(l, v, _hm) in &visit_schedule {
                    let lw = &self.weights.layers[l];
                    if let Some(gi) = self.visit_to_global[v] {
                        let gkv = &self.global_kv[gi];
                        self.fast_k.flash_decode_splitk_global(s, self.scratch.q, self.scratch.r, lw.rel_proj_t.device_ptr(), self.scratch.sinks, gkv.k_pages.device_ptr(), gkv.k_scales.device_ptr(), gkv.v_pages.device_ptr(), gkv.v_scales.device_ptr(), self.page_table.device_ptr(), d_pos, self.scratch.splitk_m, self.scratch.splitk_l, self.scratch.splitk_o, self.scratch.gate_attn, self.scratch.attn_out, w, 24, 8, g_splits, tc.rel_extent, ohs)?;
                    } else {
                        let si = self.visit_to_swa[v].unwrap();
                        let skv = &self.swa_kv[si];
                        self.fast_k.flash_decode_splitk_swa(s, self.scratch.q, self.scratch.r, lw.rel_proj_t.device_ptr(), self.scratch.sinks, skv.k_ring.device_ptr(), skv.k_scales.device_ptr(), skv.v_ring.device_ptr(), skv.v_scales.device_ptr(), d_pos, self.scratch.splitk_m, self.scratch.splitk_l, self.scratch.splitk_o, self.scratch.gate_attn, self.scratch.attn_out, w, 24, 8, s_splits, tc.sliding_window_size, self.ring_cap, tc.rel_extent, ohs)?;
                    }
                }
                Ok(())
            })?;
        }

        // 4. W_o + sconv4 + resid (48 visits)
        sum_ms += run_stage!("04_wo_sconv_resid", 48, |s| {
            for &(l, v, _hm) in &visit_schedule {
                let lw = &self.weights.layers[l];
                let cs = &self.conv_states[v];
                let (_, _, _, bwo) = self.attn_mats(l);
                let DenseMatrix::RowFp8 { q_e4m3, row_scales, .. } = bwo else { continue };
                if w == 1 {
                    self.fast_k.gemv_rowfp8_h2_w1_sconv_resid(s, self.scratch.attn_out, q_e4m3.device_ptr(), row_scales.device_ptr(), cs.attn_hist.device_ptr(), lw.attn_sconv.device_ptr(), d_anc, self.scratch.h.device_ptr(), 0, self.scratch.residual.device_ptr(), d_ctrl, 0, self.scratch.k_raw, cs.k_hist.device_ptr(), self.scratch.v_raw, cs.v_hist.device_ptr(), 0, h, 3072)?;
                } else {
                    let vt = self.fast.sconv_tape_w16.device_ptr() + (v * 16 * 6656 * 2) as u64;
                    self.fast_k.wo_rowfp8_h2_batch_sconv_resid_ex(s, self.scratch.attn_out, q_e4m3.device_ptr(), row_scales.device_ptr(), cs.attn_hist.device_ptr(), lw.attn_sconv.device_ptr(), d_anc, self.scratch.h.device_ptr(), 0, self.scratch.residual.device_ptr(), d_ctrl, self.scratch.k_raw, cs.k_hist.device_ptr(), self.scratch.v_raw, cs.v_hist.device_ptr(), vt, w, h, 3072)?;
                }
            }
            Ok(())
        })?;

        // 5. Router + Group (48 visits)
        sum_ms += run_stage!("05_router_and_group", 48, |s| {
            for &(l, _v, _hm) in &visit_schedule {
                let lw = &self.weights.layers[l];
                if w == 1 {
                    self.fast_k.router_matvec_w1(s, self.scratch.xq.device_ptr(), 0, 0, 0, 0, eps, lw.router_w.device_ptr(), self.fast.router_logits.device_ptr())?;
                } else {
                    self.fast_k.moe_router_and_group_batch(s, self.scratch.xq.device_ptr(), true, 0, 0, 0, 0, eps, lw.router_w.device_ptr(), lw.router_bias.device_ptr(), self.fast.router_logits.device_ptr(), self.scratch.topk_idx.device_ptr(), self.scratch.topk_w.device_ptr(), self.fast.moe_ue.device_ptr(), self.fast.moe_eo.device_ptr(), self.fast.moe_st.device_ptr(), self.fast.moe_ss.device_ptr(), self.fast.moe_t2s.device_ptr(), self.fast.moe_nu.device_ptr(), w, tc.route_scale as f32)?;
                }
            }
            Ok(())
        })?;
        if w > 1 {
            let _ = run_stage!("  05a_router_matvec", 48, |s| {
                for &(l, _v, _hm) in &visit_schedule {
                    let lw = &self.weights.layers[l];
                    self.fast_k.moe_router_matvec_only_batch(s, self.scratch.xq.device_ptr(), true, 0, 0, 0, 0, eps, lw.router_w.device_ptr(), self.fast.router_logits.device_ptr(), w)?;
                }
                Ok(())
            })?;
            let _ = run_stage!("  05b_router_topk8_grp", 48, |s| {
                for &(l, _v, _hm) in &visit_schedule {
                    let lw = &self.weights.layers[l];
                    self.fast_k.moe_router_topk8_group_only_batch(s, self.fast.router_logits.device_ptr(), lw.router_bias.device_ptr(), self.scratch.topk_idx.device_ptr(), self.scratch.topk_w.device_ptr(), self.fast.moe_ue.device_ptr(), self.fast.moe_eo.device_ptr(), self.fast.moe_st.device_ptr(), self.fast.moe_ss.device_ptr(), self.fast.moe_t2s.device_ptr(), self.fast.moe_nu.device_ptr(), w, tc.route_scale as f32)?;
                }
                Ok(())
            })?;
        }

        // 6. MoE NVFP4 W13 (44 visits on REAL captured routes!)
        sum_ms += run_stage!("06_moe_nvfp4_w13", 44, |s| {
            for (idx, &(l, _v, _hm)) in visit_schedule.iter().enumerate() {
                let lw = &self.weights.layers[l];
                let ExpertWeights::Nvfp4 { w13_q, w13_bases, w13_offs, w13_gs, .. } = &lw.experts else { continue };
                if w == 1 {
                    self.fast_k.decode1_nvfp4_4bit_w13_direct(s, self.scratch.xq.device_ptr(), r_topk_i.device_ptr() + (idx * 8 * 4) as u64, r_rlogits.device_ptr() + (idx * 128 * 4) as u64, lw.router_bias.device_ptr(), r_topk_w.device_ptr() + (idx * 128 * 4) as u64, tc.route_scale as f32, w13_q.device_ptr(), w13_bases.device_ptr(), w13_offs.device_ptr(), w13_gs.device_ptr(), self.scratch.moe_mid, h, inter)?;
                } else {
                    self.fast_k.union_nvfp4_4bit_w13_h2(s, self.scratch.xq.device_ptr(), r_ue.device_ptr() + (idx * 128 * 4) as u64, r_eo.device_ptr() + (idx * 129 * 4) as u64, r_st.device_ptr() + (idx * 256 * 4) as u64, r_ss.device_ptr() + (idx * 256 * 4) as u64, r_nu.device_ptr() + (idx * 4) as u64, w13_q.device_ptr(), w13_bases.device_ptr(), w13_offs.device_ptr(), w13_gs.device_ptr(), self.scratch.moe_mid, w, h, inter)?;
                }
            }
            Ok(())
        })?;

        // 7. MoE NVFP4 W2 (44 visits on REAL captured routes!)
        sum_ms += run_stage!("07_moe_nvfp4_w2", 44, |s| {
            for (idx, &(l, v, _hm)) in visit_schedule.iter().enumerate() {
                let lw = &self.weights.layers[l];
                let cs = &self.conv_states[v];
                let ExpertWeights::Nvfp4 { w2_q, w2_bases, w2_offs, w2_gs, .. } = &lw.experts else { continue };
                if w == 1 {
                    self.fast_k.decode1_nvfp4_4bit_w2_flat(s, self.scratch.moe_mid, r_topk_i.device_ptr() + (idx * 8 * 4) as u64, r_topk_w.device_ptr() + (idx * 128 * 4) as u64, w2_q.device_ptr(), w2_bases.device_ptr(), w2_offs.device_ptr(), w2_gs.device_ptr(), cs.mlp_hist.device_ptr(), lw.mlp_sconv.device_ptr(), d_anc, self.scratch.residual.device_ptr(), self.scratch.h.device_ptr(), d_ctrl, h, inter)?;
                } else {
                    self.fast_k.union_nvfp4_4bit_w2_h2(s, self.scratch.moe_mid, r_ue.device_ptr() + (idx * 128 * 4) as u64, r_eo.device_ptr() + (idx * 129 * 4) as u64, r_st.device_ptr() + (idx * 256 * 4) as u64, r_ss.device_ptr() + (idx * 256 * 4) as u64, r_nu.device_ptr() + (idx * 4) as u64, w2_q.device_ptr(), w2_bases.device_ptr(), w2_offs.device_ptr(), w2_gs.device_ptr(), self.scratch.grp_f32, w, h, inter)?;
                }
            }
            Ok(())
        })?;

        // 8. MoE MXFP8 W13 + W2 (4 visits on REAL captured routes!)
        sum_ms += run_stage!("08_moe_mxfp8_w13_w2", 4, |s| {
            for (idx, &(l, v, _hm)) in visit_schedule.iter().enumerate() {
                let lw = &self.weights.layers[l];
                let cs = &self.conv_states[v];
                let ExpertWeights::Mxfp8 { w13_q, w13_s, w2_q, w2_s, .. } = &lw.experts else { continue };
                if w == 1 {
                    self.fast_k.decode1_mxfp8_w13_direct(s, self.scratch.xq.device_ptr(), r_topk_i.device_ptr() + (idx * 8 * 4) as u64, r_rlogits.device_ptr() + (idx * 128 * 4) as u64, lw.router_bias.device_ptr(), r_topk_w.device_ptr() + (idx * 128 * 4) as u64, tc.route_scale as f32, w13_q.device_ptr(), w13_s.device_ptr(), self.scratch.moe_mid, h, inter)?;
                    self.fast_k.decode1_mxfp8_w2_flat(s, self.scratch.moe_mid, r_topk_i.device_ptr() + (idx * 8 * 4) as u64, r_topk_w.device_ptr() + (idx * 128 * 4) as u64, w2_q.device_ptr(), w2_s.device_ptr(), cs.mlp_hist.device_ptr(), lw.mlp_sconv.device_ptr(), d_anc, self.scratch.residual.device_ptr(), self.scratch.h.device_ptr(), d_ctrl, h, inter)?;
                } else {
                    self.fast_k.union_mxfp8_w13_h2(s, self.scratch.xq.device_ptr(), r_ue.device_ptr() + (idx * 128 * 4) as u64, r_eo.device_ptr() + (idx * 129 * 4) as u64, r_st.device_ptr() + (idx * 256 * 4) as u64, r_ss.device_ptr() + (idx * 256 * 4) as u64, r_nu.device_ptr() + (idx * 4) as u64, w13_q.device_ptr(), w13_s.device_ptr(), self.scratch.moe_mid, w, h, inter)?;
                    self.fast_k.union_mxfp8_w2_h2(s, self.scratch.moe_mid, r_ue.device_ptr() + (idx * 128 * 4) as u64, r_eo.device_ptr() + (idx * 129 * 4) as u64, r_st.device_ptr() + (idx * 256 * 4) as u64, r_ss.device_ptr() + (idx * 256 * 4) as u64, r_nu.device_ptr() + (idx * 4) as u64, w2_q.device_ptr(), w2_s.device_ptr(), self.scratch.grp_f32, w, h, inter)?;
                }
            }
            Ok(())
        })?;

        // 9. Scatter + sconv4 + resid
        if w > 1 {
            sum_ms += run_stage!("09_moe_scatter_sconv", 48, |s| {
                for (idx, &(l, v, _hm)) in visit_schedule.iter().enumerate() {
                    let lw = &self.weights.layers[l];
                    let cs = &self.conv_states[v];
                    let mt = self.fast.sconv_tape_w16.device_ptr() + ((v * 16 * 6656 + 16 * 4352) * 2) as u64;
                    self.fast_k.moe_scatter_sconv4_resid_commit_ex(s, self.scratch.grp_f32, r_t2s.device_ptr() + (idx * 256 * 4) as u64, r_topk_w.device_ptr() + (idx * 128 * 4) as u64, cs.mlp_hist.device_ptr(), lw.mlp_sconv.device_ptr(), d_anc, self.scratch.residual.device_ptr(), self.scratch.h.device_ptr(), d_ctrl, mt, 0, 0, w, h)?;
                }
                Ok(())
            })?;
        }

        // 10. LM Head
        sum_ms += run_stage!("10_lm_head_argmax", 1, |s| {
            let UnembedWeights::RowFp8 { q_e4m3, row_scales } = &self.weights.unembed else { return Ok(()); };
            if w == 1 {
                self.lm_head_f32_softcap(s, self.scratch.xq.device_ptr(), self.scratch.logits_f32, 1)?;
            } else {
                self.fast_k.lm_head_rowfp8_argmax_batch(s, self.scratch.xq.device_ptr(), q_e4m3.device_ptr(), row_scales.device_ptr(), tc.final_logit_softcapping as f32, self.scratch.logits_f32, self.fast.batch_argmax_out.device_ptr(), w, tc.unpadded_vocab_size, h)?;
            }
            Ok(())
        })?;

        println!("  -------------------------------------------------------");
        println!("  SUM OF COLD-HBM GRAPHED STAGES: {sum_ms:.3} ms");
        Ok(())
    }

    /// Measure isolated CUDA-Graphed DFlash 2 drafter latency (`draft_ms`, `append_taps_ms`)
    /// at a realistic context length (`ctx_len = 256`) for `block_size in {8, 12, 16}`!
    pub fn bench_dflash2_isolated(
        &mut self,
        block_size: usize,
        tap_k: usize,
        iters: usize,
    ) -> Result<(f64, f64)> {
        let (lm_q, lm_s) = match &self.weights.unembed {
            UnembedWeights::RowFp8 { q_e4m3, row_scales } => {
                (q_e4m3.device_ptr(), row_scales.device_ptr())
            }
            _ => bail!("bench_dflash2_isolated requires RowFP8 target LM head"),
        };
        let embed_ptr = self.weights.embed.device_ptr();
        let embed_norm_ptr = self.weights.embed_norm.device_ptr();
        let tap_ptr = self.fast.dflash_tap_w16.device_ptr();
        let unpadded_vocab = self.cfg.text_config.unpadded_vocab_size;
        let bank_id = self.active_bank_id;
        let df = self.dflash2.as_mut().context("DFlash 2 drafter not attached")?;
        df.set_ctx_len(256);

        // Warmup draft + taps
        for _ in 0..4 {
            let _ = df.draft_block_greedy(
                &self.ctx, &self.stream, &self.fast_k,
                embed_ptr, embed_norm_ptr, lm_q, lm_s, unpadded_vocab, 220, 256, block_size,
            )?;
            df.append_target_taps(&self.ctx, &self.stream, tap_ptr, 256, tap_k, bank_id)?;
        }
        self.stream.synchronize()?;

        let t0 = Instant::now();
        for i in 0..iters {
            let _ = df.draft_block_greedy(
                &self.ctx, &self.stream, &self.fast_k,
                embed_ptr, embed_norm_ptr, lm_q, lm_s, unpadded_vocab,
                220 + (i as u32 & 15), 256, block_size,
            )?;
        }
        let draft_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        let t1 = Instant::now();
        for i in 0..iters {
            df.append_target_taps(&self.ctx, &self.stream, tap_ptr, 256 + (i & 63), tap_k, bank_id)?;
        }
        self.stream.synchronize()?;
        let tap_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        Ok((draft_ms, tap_ms))
    }

    /// Prefill `tokens` (`<= 2048`) on the currently active adapter bank and copy out
    /// the target hidden taps `[tokens.len(), 9216]` BF16 for closed-form 3F-4 Ridge `fc` alignment.
    pub fn collect_target_taps_bf16(&mut self, tokens: &[u32]) -> Result<Vec<u16>> {
        if tokens.is_empty() || tokens.len() > 2048 {
            bail!("collect_target_taps_bf16 requires 1..=2048 tokens, got {}", tokens.len());
        }
        let h = self.cfg.text_config.hidden_size;
        self.reset_state()?;
        let empty = HashSet::new();
        self.forward_chunk_internal(tokens, &empty, None)?;
        let tap_buf = self
            .dflash_tap_prefill
            .as_ref()
            .context("collect_target_taps_bf16 requires attach_dflash2")?;
        let mut out = vec![0u16; tokens.len() * 4 * h];
        tap_buf.copy_to_host_prefix(&mut out)?;
        Ok(out)
    }

    // ========================================================================
    // Phase 4A: Tiered Global-8 FP8 Radix KV Cache (~600K ctx) + Frontier
    //           Checkpoints (SWA-1024 + sconv4 + DFlash2) + Multi-Sequence Pool
    // ========================================================================

    /// Enable the Tiered Global-8 FP8 Radix KV Manager & Multi-Sequence Slot Pool (`C=1..8`)
    /// using the engine's full `self.max_pages` physical Global-8 FP8 GPU page pool!
    pub fn enable_radix_kv(
        &mut self,
        max_host_spill_pages: usize,
        max_frontiers: usize,
        max_slots: usize,
    ) {
        self.radix = Some(RadixRuntimeState::new(
            self.max_pages,
            max_host_spill_pages,
            max_frontiers,
            max_slots,
        ));
    }

    pub fn radix_stats(&self) -> Option<RadixPoolStats> {
        self.radix.as_ref().map(|r| r.mgr.stats())
    }

    pub fn radix_slot_page_table(&self, seq_id: SeqId) -> Option<Vec<i32>> {
        self.radix
            .as_ref()
            .and_then(|r| r.mgr.slot(seq_id))
            .map(|s| s.page_table.clone())
    }

    pub fn radix_slot_seq_len(&self, seq_id: SeqId) -> Option<usize> {
        self.radix
            .as_ref()
            .and_then(|r| r.mgr.slot(seq_id))
            .map(|s| s.seq_len)
    }

    pub fn max_global_kv_pages(&self) -> usize {
        self.max_pages
    }

    fn upload_page_table_async(&mut self, pt: &[i32]) -> Result<()> {
        if pt.len() > self.max_pages {
            bail!(
                "sequence page_table len {} exceeds engine max_pages {}",
                pt.len(),
                self.max_pages
            );
        }
        if self.last_uploaded_pt.as_slice() == pt {
            return Ok(());
        }
        self.last_uploaded_pt.clear();
        self.last_uploaded_pt.extend_from_slice(pt);
        if !self.last_uploaded_pt.is_empty() {
            // SAFETY: `self.last_uploaded_pt` lives on `self` and is not mutated while DMA is in flight.
            unsafe {
                self.page_table
                    .copy_from_host_async(&self.stream, &self.last_uploaded_pt)?;
            }
        }
        Ok(())
    }

    /// Zero ONLY working `conv_states` + `seq_len` + DFlash2 `ctx_len` (NEVER touches Global-8 KV pages!).
    fn clear_working_frontier_for_cold_seq(&mut self) -> Result<()> {
        for cs in &self.conv_states {
            self.ctx.memset_zero_async(&self.stream, cs.k_hist.device_ptr(), cs.k_hist.byte_len())?;
            self.ctx.memset_zero_async(&self.stream, cs.v_hist.device_ptr(), cs.v_hist.byte_len())?;
            self.ctx.memset_zero_async(&self.stream, cs.attn_hist.device_ptr(), cs.attn_hist.byte_len())?;
            self.ctx.memset_zero_async(&self.stream, cs.mlp_hist.device_ptr(), cs.mlp_hist.byte_len())?;
        }
        self.seq_len = 0;
        if let Some(ref mut df) = self.dflash2 {
            df.reset_state();
        }
        Ok(())
    }

    fn queue_spill_page_into_bounce(
        ctx: &CudaContext,
        stream: &CudaStream,
        global_kv: &[GlobalKvVisit],
        phys_page: i32,
        dst_pinned: *mut u8,
    ) -> Result<()> {
        let p = phys_page as usize;
        let k_off = (p * KV_PAGE_K_BYTES) as u64;
        let v_off = (p * KV_PAGE_V_BYTES) as u64;
        let ks_off = (p * KV_PAGE_KS_BYTES) as u64;
        for (g, gkv) in global_kv.iter().enumerate() {
            let base = g * KV_PAGE_VISIT_BYTES;
            unsafe {
                ctx.memcpy_dtoh_async(
                    stream,
                    dst_pinned.add(base),
                    gkv.k_pages.device_ptr() + k_off,
                    KV_PAGE_K_BYTES,
                )?;
                ctx.memcpy_dtoh_async(
                    stream,
                    dst_pinned.add(base + KV_PAGE_K_BYTES),
                    gkv.v_pages.device_ptr() + v_off,
                    KV_PAGE_V_BYTES,
                )?;
                ctx.memcpy_dtoh_async(
                    stream,
                    dst_pinned.add(base + KV_PAGE_K_BYTES + KV_PAGE_V_BYTES),
                    gkv.k_scales.device_ptr() + ks_off,
                    KV_PAGE_KS_BYTES,
                )?;
            }
        }
        Ok(())
    }

    fn queue_reload_page_from_bounce(
        ctx: &CudaContext,
        stream: &CudaStream,
        global_kv: &[GlobalKvVisit],
        phys_page: i32,
        src_pinned: *const u8,
    ) -> Result<()> {
        let p = phys_page as usize;
        let k_off = (p * KV_PAGE_K_BYTES) as u64;
        let v_off = (p * KV_PAGE_V_BYTES) as u64;
        let ks_off = (p * KV_PAGE_KS_BYTES) as u64;
        for (g, gkv) in global_kv.iter().enumerate() {
            let base = g * KV_PAGE_VISIT_BYTES;
            unsafe {
                ctx.memcpy_htod_async(
                    stream,
                    gkv.k_pages.device_ptr() + k_off,
                    src_pinned.add(base),
                    KV_PAGE_K_BYTES,
                )?;
                ctx.memcpy_htod_async(
                    stream,
                    gkv.v_pages.device_ptr() + v_off,
                    src_pinned.add(base + KV_PAGE_K_BYTES),
                    KV_PAGE_V_BYTES,
                )?;
                ctx.memcpy_htod_async(
                    stream,
                    gkv.k_scales.device_ptr() + ks_off,
                    src_pinned.add(base + KV_PAGE_K_BYTES + KV_PAGE_V_BYTES),
                    KV_PAGE_KS_BYTES,
                )?;
            }
        }
        Ok(())
    }

    fn apply_radix_actions(&mut self, actions: Vec<KvPoolAction>) -> Result<()> {
        if actions.is_empty() {
            return Ok(());
        }
        let needs_bounce = actions.iter().any(|a| {
            matches!(
                a,
                KvPoolAction::SpillGpuPageToHost { .. } | KvPoolAction::ReloadHostPageToGpu { .. }
            )
        });
        if needs_bounce {
            let r = self.radix.as_mut().unwrap();
            if r.spill_bounce.is_none() {
                r.spill_bounce = Some(
                    self.ctx
                        .alloc_pinned_host_zeroed::<u8>(SPILL_BOUNCE_PAGES * KV_PAGE_TOTAL_BYTES)?,
                );
            }
        }

        let mut spill_batch: Vec<usize> = Vec::with_capacity(SPILL_BOUNCE_PAGES);
        let mut reload_batch: Vec<usize> = Vec::with_capacity(SPILL_BOUNCE_PAGES);
        let mut attempted_reloads: Vec<(usize, i32)> = Vec::new();
        let mut dropped_host_nodes: Vec<usize> = Vec::new();
        let mut dropped_frontiers: Vec<usize> = Vec::new();

        let flush_spills = |stream: &CudaStream,
                            radix: &mut RadixRuntimeState,
                            batch: &mut Vec<usize>|
         -> Result<()> {
            if batch.is_empty() {
                return Ok(());
            }
            stream.synchronize()?;
            let bounce = radix.spill_bounce.as_ref().unwrap().as_slice();
            for (slot, node_id) in batch.drain(..).enumerate() {
                let off = slot * KV_PAGE_TOTAL_BYTES;
                let mut data = Vec::with_capacity(KV_PAGE_TOTAL_BYTES);
                data.extend_from_slice(&bounce[off..off + KV_PAGE_TOTAL_BYTES]);
                radix.host_spill_pages.insert(node_id, HostSpillPage { data });
            }
            Ok(())
        };

        let flush_reloads = |stream: &CudaStream,
                             radix: &mut RadixRuntimeState,
                             batch: &mut Vec<usize>|
         -> Result<()> {
            if batch.is_empty() {
                return Ok(());
            }
            stream.synchronize()?;
            for node_id in batch.drain(..) {
                radix.host_spill_pages.remove(&node_id);
            }
            Ok(())
        };

        let r = self.radix.as_mut().unwrap();
        let res: Result<()> = (|| {
            for act in actions {
                match act {
                    KvPoolAction::SpillGpuPageToHost { node_id, phys_page } => {
                        flush_reloads(&self.stream, r, &mut reload_batch)?;
                        if spill_batch.len() == SPILL_BOUNCE_PAGES {
                            flush_spills(&self.stream, r, &mut spill_batch)?;
                        }
                        let slot = spill_batch.len();
                        let dst_ptr = unsafe {
                            r.spill_bounce
                                .as_mut()
                                .unwrap()
                                .as_mut_ptr()
                                .add(slot * KV_PAGE_TOTAL_BYTES)
                        };
                        Self::queue_spill_page_into_bounce(
                            &self.ctx,
                            &self.stream,
                            &self.global_kv,
                            phys_page,
                            dst_ptr,
                        )?;
                        spill_batch.push(node_id);
                    }
                    KvPoolAction::DropHostSpillPage { node_id } => {
                        // Defer removal until after any queued spill/reload batch syncs cleanly.
                        dropped_host_nodes.push(node_id);
                    }
                    KvPoolAction::DropFrontier { node_id } => {
                        dropped_frontiers.push(node_id);
                    }
                    KvPoolAction::ReloadHostPageToGpu { node_id, phys_page } => {
                        attempted_reloads.push((node_id, phys_page));
                        flush_spills(&self.stream, r, &mut spill_batch)?;
                        if reload_batch.len() == SPILL_BOUNCE_PAGES {
                            flush_reloads(&self.stream, r, &mut reload_batch)?;
                        }
                        let slot = reload_batch.len();
                        let off = slot * KV_PAGE_TOTAL_BYTES;
                        {
                            let page = r
                                .host_spill_pages
                                .get(&node_id)
                                .with_context(|| format!("missing HostSpillPage for node {node_id}"))?;
                            let bounce = r.spill_bounce.as_mut().unwrap().as_mut_slice();
                            bounce[off..off + KV_PAGE_TOTAL_BYTES].copy_from_slice(&page.data);
                        }
                        let src_ptr = unsafe {
                            r.spill_bounce.as_ref().unwrap().as_ptr().add(off)
                        };
                        Self::queue_reload_page_from_bounce(
                            &self.ctx,
                            &self.stream,
                            &self.global_kv,
                            phys_page,
                            src_ptr,
                        )?;
                        reload_batch.push(node_id);
                    }
                }
            }
            flush_spills(&self.stream, r, &mut spill_batch)?;
            flush_reloads(&self.stream, r, &mut reload_batch)?;
            Ok(())
        })();

        if let Err(e) = res {
            // Fence any in-flight pinned spill/reload DMA before returning so the bounce buffer
            // can never be overwritten while a partial async transfer is still active, AND roll
            // back any optimistic `HostSpill -> Gpu` location transitions in the Radix trie!
            let _ = self.stream.synchronize();
            if !attempted_reloads.is_empty() {
                let r = self.radix.as_mut().unwrap();
                r.mgr.rollback_failed_reloads(&attempted_reloads);
            }
            return Err(e);
        }

        for node_id in dropped_host_nodes {
            r.host_spill_pages.remove(&node_id);
        }
        for node_id in dropped_frontiers {
            r.frontiers.remove(&node_id);
            if let Some(pos) = r.gpu_frontiers.iter().position(|(id, _)| *id == node_id) {
                let (_, slot) = r.gpu_frontiers.remove(pos);
                r.free_gpu_slots.push(slot);
            }
        }
        Ok(())
    }

    /// Capture exact lossless Frontier Checkpoint at `seq_len = 64 * P` into Host DDR5
    /// (40 SWA-1024 visits × `min(P, 16)` pages + 192 `sconv4` histories + optional DFlash 2 KV ring).
    /// Capture exact FrontierCheckpoint into hot 2-entry GPU cache (`~0.10 ms` DtoD, zero PCIe!)
    /// and spill any evicted GPU frontier to Host DDR5 `frontiers` lazily!
    fn capture_frontier_for_node(&mut self, fnode: usize, seq_len: usize, bank_id: usize) -> Result<()> {
        self.capture_frontier_for_node_with_conv(fnode, seq_len, bank_id, None)
    }

    fn capture_frontier_for_node_with_conv(
        &mut self,
        fnode: usize,
        seq_len: usize,
        bank_id: usize,
        override_conv_ptr: Option<u64>,
    ) -> Result<()> {
        let res = self.capture_frontier_for_node_inner(fnode, seq_len, bank_id, override_conv_ptr);
        match res {
            Ok(()) => {
                // Publish `has_frontier = true` ONLY AFTER GPU/Host capture succeeded!
                let drop_acts = self.radix.as_mut().unwrap().mgr.mark_node_frontier(fnode);
                self.apply_radix_actions(drop_acts)?;
                Ok(())
            }
            Err(e) => {
                if let Some(ref mut r) = self.radix {
                    r.mgr.clear_node_frontier(fnode);
                }
                Err(e)
            }
        }
    }

    fn capture_frontier_for_node_inner(
        &mut self,
        fnode: usize,
        seq_len: usize,
        bank_id: usize,
        override_conv_ptr: Option<u64>,
    ) -> Result<()> {
        const MAX_GPU_FRONTIERS: usize = 2;
        let h = self.cfg.text_config.hidden_size;
        let max_pages = self.max_pages;

        // Reuse existing entry for `fnode`, else a free slot, else allocate up to MAX_GPU_FRONTIERS,
        // else evict LRU entry 0 -> spill to Host DDR5 first!
        let existing_pos = self
            .radix
            .as_ref()
            .unwrap()
            .gpu_frontiers
            .iter()
            .position(|(id, _)| *id == fnode);

        let mut slot_gpu = if let Some(pos) = existing_pos {
            self.radix.as_mut().unwrap().gpu_frontiers.remove(pos).1
        } else if self.radix.as_ref().unwrap().gpu_frontiers.len() < MAX_GPU_FRONTIERS {
            let free_opt = self.radix.as_mut().unwrap().free_gpu_slots.pop();
            if let Some(s) = free_opt {
                s
            } else {
                let df_slot = if let Some(ref df) = self.dflash2 {
                    Some(df.alloc_kv_slot_gpu(&self.ctx)?)
                } else {
                    None
                };
                let (s, bytes) = ActiveSlotGpuState::allocate(&self.ctx, h, max_pages, df_slot)?;
                self.engine_alloc_bytes += bytes;
                self.radix.as_mut().unwrap().allocated_slot_vram_bytes += bytes;
                s
            }
        } else {
            let (evict_id, evict_slot) = self.radix.as_mut().unwrap().gpu_frontiers.remove(0);
            if !self.radix.as_ref().unwrap().frontiers.contains_key(&evict_id) {
                match self.spill_gpu_slot_to_host_frontier(&evict_slot) {
                    Ok(host_ckpt) => {
                        self.radix.as_mut().unwrap().frontiers.insert(evict_id, host_ckpt);
                    }
                    Err(e) => {
                        self.radix.as_mut().unwrap().gpu_frontiers.insert(0, (evict_id, evict_slot));
                        return Err(e);
                    }
                }
            }
            evict_slot
        };

        self.save_working_to_gpu_slot_with_conv(&mut slot_gpu, seq_len, bank_id, override_conv_ptr)?;
        self.radix.as_mut().unwrap().gpu_frontiers.push((fnode, slot_gpu));
        Ok(())
    }

    /// Capture a 2-entry GPU sub-page Leaf-Tail Frontier Checkpoint at `seq_len = tokens.len()`
    /// (strictly isolated by `(namespace, bank_id)`) so warm follow-ups restore in `~0.10 ms` DtoD
    /// and evaluate ONLY the final 1 token (`<= 12 ms` Warm TTFT across 4K-128K!).
    fn capture_leaf_tail(
        &mut self,
        namespace: u64,
        bank_id: usize,
        full_page_end: usize,
        tokens: &[u32],
        tail_phys_page: i32,
    ) -> Result<()> {
        self.capture_leaf_tail_with_conv(namespace, bank_id, full_page_end, tokens, tail_phys_page, None)
    }

    fn capture_leaf_tail_with_conv(
        &mut self,
        namespace: u64,
        bank_id: usize,
        full_page_end: usize,
        tokens: &[u32],
        tail_phys_page: i32,
        override_conv_ptr: Option<u64>,
    ) -> Result<()> {
        const MAX_LEAF_TAILS: usize = 2;
        if tail_phys_page < 0 || tokens.len() <= full_page_end {
            return Ok(());
        }
        let h = self.cfg.text_config.hidden_size;
        let max_pages = self.max_pages;
        let seq_len = tokens.len();

        let existing_pos = self
            .radix
            .as_ref()
            .unwrap()
            .leaf_tails
            .iter()
            .position(|e| e.namespace == namespace && e.bank_id == bank_id && e.tokens == tokens);

        let mut entry = if let Some(pos) = existing_pos {
            self.radix.as_mut().unwrap().leaf_tails.remove(pos)
        } else if self.radix.as_ref().unwrap().leaf_tails.len() < MAX_LEAF_TAILS {
            let slot_gpu = if let Some(s) = self.radix.as_mut().unwrap().free_gpu_slots.pop() {
                s
            } else {
                let df_slot = if let Some(ref df) = self.dflash2 {
                    Some(df.alloc_kv_slot_gpu(&self.ctx)?)
                } else {
                    None
                };
                let (s, bytes) = ActiveSlotGpuState::allocate(&self.ctx, h, max_pages, df_slot)?;
                self.engine_alloc_bytes += bytes;
                self.radix.as_mut().unwrap().allocated_slot_vram_bytes += bytes;
                s
            };
            let tail_k = self.ctx.alloc_zeroed::<u8>(8 * KV_PAGE_K_BYTES)?;
            let tail_v = self.ctx.alloc_zeroed::<u8>(8 * KV_PAGE_V_BYTES)?;
            let tail_ks = self.ctx.alloc_zeroed::<f32>(8 * (KV_PAGE_KS_BYTES / 4))?;
            let page_bytes = 8 * (KV_PAGE_K_BYTES + KV_PAGE_V_BYTES + KV_PAGE_KS_BYTES);
            self.engine_alloc_bytes += page_bytes;
            self.radix.as_mut().unwrap().allocated_slot_vram_bytes += page_bytes;
            LeafTailCheckpoint {
                namespace,
                bank_id,
                full_page_end,
                tokens: tokens.to_vec(),
                slot_gpu,
                tail_k,
                tail_v,
                tail_ks,
            }
        } else {
            let mut ev = self.radix.as_mut().unwrap().leaf_tails.remove(0);
            ev.namespace = namespace;
            ev.bank_id = bank_id;
            ev.full_page_end = full_page_end;
            ev.tokens.clear();
            ev.tokens.extend_from_slice(tokens);
            ev
        };

        self.save_working_to_gpu_slot_with_conv(&mut entry.slot_gpu, seq_len, bank_id, override_conv_ptr)?;
        let p = tail_phys_page as usize;
        for (g, gkv) in self.global_kv.iter().enumerate() {
            self.ctx.memcpy_dtod_async(
                &self.stream,
                entry.tail_k.device_ptr() + (g * KV_PAGE_K_BYTES) as u64,
                gkv.k_pages.device_ptr() + (p * KV_PAGE_K_BYTES) as u64,
                KV_PAGE_K_BYTES,
            )?;
            self.ctx.memcpy_dtod_async(
                &self.stream,
                entry.tail_v.device_ptr() + (g * KV_PAGE_V_BYTES) as u64,
                gkv.v_pages.device_ptr() + (p * KV_PAGE_V_BYTES) as u64,
                KV_PAGE_V_BYTES,
            )?;
            self.ctx.memcpy_dtod_async(
                &self.stream,
                entry.tail_ks.device_ptr() + (g * KV_PAGE_KS_BYTES) as u64,
                gkv.k_scales.device_ptr() + (p * KV_PAGE_KS_BYTES) as u64,
                KV_PAGE_KS_BYTES,
            )?;
        }
        self.radix.as_mut().unwrap().leaf_tails.push(entry);
        Ok(())
    }

    fn spill_gpu_slot_to_host_frontier(&self, slot_gpu: &ActiveSlotGpuState) -> Result<FrontierCheckpoint> {
        let seq_len = slot_gpu.seq_len;
        let p_end = seq_len.div_ceil(RADIX_PAGE_TOKENS);
        let num_swa_pages = p_end.min(SWA_WINDOW_PAGES);
        let swa_page_start = p_end.saturating_sub(num_swa_pages);
        let mut swa_k = Vec::with_capacity(40);
        let mut swa_v = Vec::with_capacity(40);
        let mut swa_ks = Vec::with_capacity(40);
        if num_swa_pages > 0 {
            let rp32_0 = swa_page_start % SWA_SLOT_RING_PAGES;
            let n1 = num_swa_pages.min(SWA_SLOT_RING_PAGES - rp32_0);
            let n2 = num_swa_pages - n1;
            let kb1 = n1 * KV_PAGE_K_BYTES;
            let kb2 = n2 * KV_PAGE_K_BYTES;
            let vb1 = n1 * KV_PAGE_V_BYTES;
            let vb2 = n2 * KV_PAGE_V_BYTES;
            let ksb1 = n1 * KV_PAGE_KS_BYTES;
            let ksb2 = n2 * KV_PAGE_KS_BYTES;
            let k_stride = SWA_SLOT_RING_PAGES * KV_PAGE_K_BYTES;
            let v_stride = SWA_SLOT_RING_PAGES * KV_PAGE_V_BYTES;
            let ks_stride = SWA_SLOT_RING_PAGES * KV_PAGE_KS_BYTES;
            for s in 0..self.swa_kv.len() {
                let mut bk = vec![0u8; kb1 + kb2];
                let mut bv = vec![0u8; vb1 + vb2];
                let mut bks = vec![0u8; ksb1 + ksb2];
                let sk_base = slot_gpu.swa_k.device_ptr() + (s * k_stride) as u64;
                let sv_base = slot_gpu.swa_v.device_ptr() + (s * v_stride) as u64;
                let sks_base = slot_gpu.swa_ks.device_ptr() + (s * ks_stride) as u64;
                unsafe {
                    self.ctx.memcpy_dtoh_async(&self.stream, bk.as_mut_ptr(), sk_base + (rp32_0 * KV_PAGE_K_BYTES) as u64, kb1)?;
                    self.ctx.memcpy_dtoh_async(&self.stream, bv.as_mut_ptr(), sv_base + (rp32_0 * KV_PAGE_V_BYTES) as u64, vb1)?;
                    self.ctx.memcpy_dtoh_async(&self.stream, bks.as_mut_ptr(), sks_base + (rp32_0 * KV_PAGE_KS_BYTES) as u64, ksb1)?;
                    if n2 > 0 {
                        self.ctx.memcpy_dtoh_async(&self.stream, bk.as_mut_ptr().add(kb1), sk_base, kb2)?;
                        self.ctx.memcpy_dtoh_async(&self.stream, bv.as_mut_ptr().add(vb1), sv_base, vb2)?;
                        self.ctx.memcpy_dtoh_async(&self.stream, bks.as_mut_ptr().add(ksb1), sks_base, ksb2)?;
                    }
                }
                swa_k.push(bk);
                swa_v.push(bv);
                swa_ks.push(bks);
            }
        }
        let mut conv_bytes = vec![0u8; slot_gpu.conv_buf.byte_len()];
        unsafe {
            self.ctx.memcpy_dtoh_async(&self.stream, conv_bytes.as_mut_ptr(), slot_gpu.conv_buf.device_ptr(), conv_bytes.len())?;
        }
        self.stream.synchronize()?;
        let dflash = if let (Some(ref df), Some(ref df_slot)) = (&self.dflash2, &slot_gpu.dflash_kv) {
            let n_layers = 5usize;
            let num_tokens = df_slot.num_tokens;
            let win = df.kv_window();
            let tok_bytes = 8 * 128 * 2;
            let layer_cap_bytes = df_slot.k_buf.byte_len() / n_layers;
            let copy_bytes = num_tokens * tok_bytes;
            let r0 = df_slot.start_pos % win;
            let n1 = num_tokens.min(win - r0);
            let n2 = num_tokens - n1;
            let b1 = n1 * tok_bytes;
            let b2 = n2 * tok_bytes;
            let mut k_layers = Vec::with_capacity(n_layers);
            let mut v_layers = Vec::with_capacity(n_layers);
            for l in 0..n_layers {
                let mut kh = vec![0u8; copy_bytes];
                let mut vh = vec![0u8; copy_bytes];
                if copy_bytes > 0 {
                    let k_base = df_slot.k_buf.device_ptr() + (l * layer_cap_bytes) as u64;
                    let v_base = df_slot.v_buf.device_ptr() + (l * layer_cap_bytes) as u64;
                    unsafe {
                        self.ctx.memcpy_dtoh_async(
                            &self.stream,
                            kh.as_mut_ptr(),
                            k_base + (r0 * tok_bytes) as u64,
                            b1,
                        )?;
                        self.ctx.memcpy_dtoh_async(
                            &self.stream,
                            vh.as_mut_ptr(),
                            v_base + (r0 * tok_bytes) as u64,
                            b1,
                        )?;
                        if b2 > 0 {
                            self.ctx.memcpy_dtoh_async(
                                &self.stream,
                                kh.as_mut_ptr().add(b1),
                                k_base,
                                b2,
                            )?;
                            self.ctx.memcpy_dtoh_async(
                                &self.stream,
                                vh.as_mut_ptr().add(b1),
                                v_base,
                                b2,
                            )?;
                        }
                    }
                }
                k_layers.push(kh);
                v_layers.push(vh);
            }
            self.stream.synchronize()?;
            Some(crate::dflash2::DFlash2KvFrontier {
                ctx_len: df_slot.ctx_len,
                start_pos: df_slot.start_pos,
                num_tokens,
                k_layers,
                v_layers,
            })
        } else {
            None
        };
        Ok(FrontierCheckpoint {
            seq_len,
            swa_page_start,
            num_swa_pages,
            swa_k,
            swa_v,
            swa_ks,
            conv_bytes,
            dflash_kv: dflash,
        })
    }

    /// Restore exact FrontierCheckpoint for `fnode`: checks hot GPU-resident frontier FIRST (`~0.10 ms` DtoD!),
    /// falling back to Host DDR5 `frontiers` if evicted from GPU!
    fn restore_frontier_for_node(&mut self, fnode: usize) -> Result<()> {
        let gpu_pos = self
            .radix
            .as_ref()
            .unwrap()
            .gpu_frontiers
            .iter()
            .position(|(id, _)| *id == fnode);
        if let Some(pos) = gpu_pos {
            // Touch LRU (move to back) and restore via 1,500 GB/s GPU DtoD (~0.10 ms!)
            let entry = self.radix.as_mut().unwrap().gpu_frontiers.remove(pos);
            let res = self.load_working_from_gpu_slot(&entry.1);
            self.radix.as_mut().unwrap().gpu_frontiers.push(entry);
            return res;
        }
        let ckpt = self
            .radix
            .as_ref()
            .unwrap()
            .frontiers
            .get(&fnode)
            .cloned()
            .with_context(|| format!("missing FrontierCheckpoint for node {fnode}"))?;
        self.restore_frontier_host(&ckpt)
    }

    #[allow(dead_code)]
    fn capture_frontier_host(&self, seq_len: usize) -> Result<FrontierCheckpoint> {
        if seq_len % RADIX_PAGE_TOKENS != 0 {
            bail!("FrontierCheckpoint requires 64-tok boundary, got {seq_len}");
        }
        let p_end = seq_len / RADIX_PAGE_TOKENS;
        let num_swa_pages = p_end.min(SWA_WINDOW_PAGES);
        let swa_page_start = p_end.saturating_sub(num_swa_pages);
        let ring_pages = self.ring_cap / RADIX_PAGE_TOKENS; // 64

        let mut swa_k = Vec::with_capacity(40);
        let mut swa_v = Vec::with_capacity(40);
        let mut swa_ks = Vec::with_capacity(40);
        if num_swa_pages > 0 {
            let rp0 = swa_page_start % ring_pages;
            let n1 = num_swa_pages.min(ring_pages - rp0);
            let n2 = num_swa_pages - n1;
            let kb1 = n1 * KV_PAGE_K_BYTES;
            let kb2 = n2 * KV_PAGE_K_BYTES;
            let vb1 = n1 * KV_PAGE_V_BYTES;
            let vb2 = n2 * KV_PAGE_V_BYTES;
            let ksb1 = n1 * KV_PAGE_KS_BYTES;
            let ksb2 = n2 * KV_PAGE_KS_BYTES;
            for skv in &self.swa_kv {
                let mut kb = vec![0u8; num_swa_pages * KV_PAGE_K_BYTES];
                let mut vb = vec![0u8; num_swa_pages * KV_PAGE_V_BYTES];
                let mut ksb = vec![0u8; num_swa_pages * KV_PAGE_KS_BYTES];
                unsafe {
                    self.ctx.memcpy_dtoh_async(&self.stream, kb.as_mut_ptr(), skv.k_ring.device_ptr() + (rp0 * KV_PAGE_K_BYTES) as u64, kb1)?;
                    self.ctx.memcpy_dtoh_async(&self.stream, vb.as_mut_ptr(), skv.v_ring.device_ptr() + (rp0 * KV_PAGE_V_BYTES) as u64, vb1)?;
                    self.ctx.memcpy_dtoh_async(&self.stream, ksb.as_mut_ptr(), skv.k_scales.device_ptr() + (rp0 * KV_PAGE_KS_BYTES) as u64, ksb1)?;
                    if n2 > 0 {
                        self.ctx.memcpy_dtoh_async(&self.stream, kb.as_mut_ptr().add(kb1), skv.k_ring.device_ptr(), kb2)?;
                        self.ctx.memcpy_dtoh_async(&self.stream, vb.as_mut_ptr().add(vb1), skv.v_ring.device_ptr(), vb2)?;
                        self.ctx.memcpy_dtoh_async(&self.stream, ksb.as_mut_ptr().add(ksb1), skv.k_scales.device_ptr(), ksb2)?;
                    }
                }
                swa_k.push(kb);
                swa_v.push(vb);
                swa_ks.push(ksb);
            }
        }

        let conv_per_visit: usize = self.conv_states[0].k_hist.byte_len()
            + self.conv_states[0].v_hist.byte_len()
            + self.conv_states[0].attn_hist.byte_len()
            + self.conv_states[0].mlp_hist.byte_len();
        let mut conv_bytes = vec![0u8; 48 * conv_per_visit];
        let mut off = 0usize;
        for cs in &self.conv_states {
            for (ptr, len) in [
                (cs.k_hist.device_ptr(), cs.k_hist.byte_len()),
                (cs.v_hist.device_ptr(), cs.v_hist.byte_len()),
                (cs.attn_hist.device_ptr(), cs.attn_hist.byte_len()),
                (cs.mlp_hist.device_ptr(), cs.mlp_hist.byte_len()),
            ] {
                unsafe {
                    self.ctx.memcpy_dtoh_async(&self.stream, conv_bytes.as_mut_ptr().add(off), ptr, len)?;
                }
                off += len;
            }
        }
        self.stream.synchronize()?;

        let dflash_kv = if let Some(ref df) = self.dflash2 {
            Some(df.capture_kv_frontier(&self.ctx, &self.stream, seq_len)?)
        } else {
            None
        };

        Ok(FrontierCheckpoint {
            seq_len,
            swa_page_start,
            num_swa_pages,
            swa_k,
            swa_v,
            swa_ks,
            conv_bytes,
            dflash_kv,
        })
    }

    fn restore_frontier_host(&mut self, ckpt: &FrontierCheckpoint) -> Result<()> {
        let ring_pages = self.ring_cap / RADIX_PAGE_TOKENS;
        if ckpt.num_swa_pages > 0 {
            let rp0 = ckpt.swa_page_start % ring_pages;
            let n1 = ckpt.num_swa_pages.min(ring_pages - rp0);
            let n2 = ckpt.num_swa_pages - n1;
            let kb1 = n1 * KV_PAGE_K_BYTES;
            let kb2 = n2 * KV_PAGE_K_BYTES;
            let vb1 = n1 * KV_PAGE_V_BYTES;
            let vb2 = n2 * KV_PAGE_V_BYTES;
            let ksb1 = n1 * KV_PAGE_KS_BYTES;
            let ksb2 = n2 * KV_PAGE_KS_BYTES;
            for (s, skv) in self.swa_kv.iter().enumerate() {
                unsafe {
                    self.ctx.memcpy_htod_async(&self.stream, skv.k_ring.device_ptr() + (rp0 * KV_PAGE_K_BYTES) as u64, ckpt.swa_k[s].as_ptr(), kb1)?;
                    self.ctx.memcpy_htod_async(&self.stream, skv.v_ring.device_ptr() + (rp0 * KV_PAGE_V_BYTES) as u64, ckpt.swa_v[s].as_ptr(), vb1)?;
                    self.ctx.memcpy_htod_async(&self.stream, skv.k_scales.device_ptr() + (rp0 * KV_PAGE_KS_BYTES) as u64, ckpt.swa_ks[s].as_ptr(), ksb1)?;
                    if n2 > 0 {
                        self.ctx.memcpy_htod_async(&self.stream, skv.k_ring.device_ptr(), ckpt.swa_k[s].as_ptr().add(kb1), kb2)?;
                        self.ctx.memcpy_htod_async(&self.stream, skv.v_ring.device_ptr(), ckpt.swa_v[s].as_ptr().add(vb1), vb2)?;
                        self.ctx.memcpy_htod_async(&self.stream, skv.k_scales.device_ptr(), ckpt.swa_ks[s].as_ptr().add(ksb1), ksb2)?;
                    }
                }
            }
        }

        let mut off = 0usize;
        for cs in &self.conv_states {
            for (ptr, len) in [
                (cs.k_hist.device_ptr(), cs.k_hist.byte_len()),
                (cs.v_hist.device_ptr(), cs.v_hist.byte_len()),
                (cs.attn_hist.device_ptr(), cs.attn_hist.byte_len()),
                (cs.mlp_hist.device_ptr(), cs.mlp_hist.byte_len()),
            ] {
                unsafe {
                    self.ctx.memcpy_htod_async(&self.stream, ptr, ckpt.conv_bytes.as_ptr().add(off), len)?;
                }
                off += len;
            }
        }
        self.stream.synchronize()?;
        self.seq_len = ckpt.seq_len;

        if let (Some(ref mut df), Some(ref df_ckpt)) = (&mut self.dflash2, &ckpt.dflash_kv) {
            df.restore_kv_frontier(&self.ctx, &self.stream, df_ckpt)?;
        }
        Ok(())
    }

    /// Save live working SWA-1024 + 192 `sconv4` + optional DFlash 2 KV state to a GPU slot buffer (~0.10 ms DtoD!).
    /// Maps logical page `lp` from `engine.swa_kv` (`lp % 64`) -> `slot_gpu` (`lp % 32`), so `slot_gpu` is
    /// ALSO directly usable in-place as a `ring_cap = 2048` SWA ring during `C=2..8` batched verify!
    fn save_working_to_gpu_slot(&self, slot_gpu: &mut ActiveSlotGpuState, seq_len: usize, bank_id: usize) -> Result<()> {
        self.save_working_to_gpu_slot_with_conv(slot_gpu, seq_len, bank_id, None)
    }

    fn save_working_to_gpu_slot_with_conv(
        &self,
        slot_gpu: &mut ActiveSlotGpuState,
        seq_len: usize,
        bank_id: usize,
        override_conv_ptr: Option<u64>,
    ) -> Result<()> {
        let ring_pages = self.ring_cap / RADIX_PAGE_TOKENS; // 64
        let p_end = seq_len.div_ceil(RADIX_PAGE_TOKENS);
        let num_swa_pages = p_end.min(SWA_SLOT_BACKUP_PAGES);
        let swa_page_start = p_end.saturating_sub(num_swa_pages);
        slot_gpu.seq_len = seq_len;
        slot_gpu.bank_id = bank_id;
        slot_gpu.swa_page_start = swa_page_start;
        slot_gpu.num_swa_pages = num_swa_pages;

        if num_swa_pages > 0 {
            let k_stride = SWA_SLOT_RING_PAGES * KV_PAGE_K_BYTES;
            let v_stride = SWA_SLOT_RING_PAGES * KV_PAGE_V_BYTES;
            let ks_stride = SWA_SLOT_RING_PAGES * KV_PAGE_KS_BYTES;
            let mut rem = num_swa_pages;
            let mut cur_page = swa_page_start;
            while rem > 0 {
                let r_work = cur_page % ring_pages;
                let r_slot = cur_page % SWA_SLOT_RING_PAGES;
                let n = rem
                    .min(ring_pages - r_work)
                    .min(SWA_SLOT_RING_PAGES - r_slot);
                let kb = n * KV_PAGE_K_BYTES;
                let vb = n * KV_PAGE_V_BYTES;
                let ksb = n * KV_PAGE_KS_BYTES;
                for (s, skv) in self.swa_kv.iter().enumerate() {
                    let dk_base = slot_gpu.swa_k.device_ptr() + (s * k_stride) as u64;
                    let dv_base = slot_gpu.swa_v.device_ptr() + (s * v_stride) as u64;
                    let dks_base = slot_gpu.swa_ks.device_ptr() + (s * ks_stride) as u64;
                    self.ctx.memcpy_dtod_async(
                        &self.stream,
                        dk_base + (r_slot * KV_PAGE_K_BYTES) as u64,
                        skv.k_ring.device_ptr() + (r_work * KV_PAGE_K_BYTES) as u64,
                        kb,
                    )?;
                    self.ctx.memcpy_dtod_async(
                        &self.stream,
                        dv_base + (r_slot * KV_PAGE_V_BYTES) as u64,
                        skv.v_ring.device_ptr() + (r_work * KV_PAGE_V_BYTES) as u64,
                        vb,
                    )?;
                    self.ctx.memcpy_dtod_async(
                        &self.stream,
                        dks_base + (r_slot * KV_PAGE_KS_BYTES) as u64,
                        skv.k_scales.device_ptr() + (r_work * KV_PAGE_KS_BYTES) as u64,
                        ksb,
                    )?;
                }
                cur_page += n;
                rem -= n;
            }
        }

        let conv_base = slot_gpu.conv_buf.device_ptr();
        if let Some(src_conv) = override_conv_ptr {
            self.ctx
                .memcpy_dtod_async(&self.stream, conv_base, src_conv, slot_gpu.conv_buf.byte_len())?;
        } else {
            let mut off = 0u64;
            for cs in &self.conv_states {
                for (ptr, len) in [
                    (cs.k_hist.device_ptr(), cs.k_hist.byte_len()),
                    (cs.v_hist.device_ptr(), cs.v_hist.byte_len()),
                    (cs.attn_hist.device_ptr(), cs.attn_hist.byte_len()),
                    (cs.mlp_hist.device_ptr(), cs.mlp_hist.byte_len()),
                ] {
                    self.ctx.memcpy_dtod_async(&self.stream, conv_base + off, ptr, len)?;
                    off += len as u64;
                }
            }
        }

        if let (Some(ref df), Some(ref mut df_slot)) = (&self.dflash2, &mut slot_gpu.dflash_kv) {
            df.save_kv_to_gpu_slot(&self.ctx, &self.stream, seq_len, df_slot)?;
        }
        Ok(())
    }

    fn load_working_from_gpu_slot(&mut self, slot_gpu: &ActiveSlotGpuState) -> Result<()> {
        let ring_pages = self.ring_cap / RADIX_PAGE_TOKENS;
        let p_end = slot_gpu.seq_len.div_ceil(RADIX_PAGE_TOKENS);
        let num_swa_pages = p_end.min(SWA_SLOT_BACKUP_PAGES);
        let swa_page_start = p_end.saturating_sub(num_swa_pages);
        if num_swa_pages > 0 {
            let k_stride = SWA_SLOT_RING_PAGES * KV_PAGE_K_BYTES;
            let v_stride = SWA_SLOT_RING_PAGES * KV_PAGE_V_BYTES;
            let ks_stride = SWA_SLOT_RING_PAGES * KV_PAGE_KS_BYTES;
            let mut rem = num_swa_pages;
            let mut cur_page = swa_page_start;
            while rem > 0 {
                let r_work = cur_page % ring_pages;
                let r_slot = cur_page % SWA_SLOT_RING_PAGES;
                let n = rem
                    .min(ring_pages - r_work)
                    .min(SWA_SLOT_RING_PAGES - r_slot);
                let kb = n * KV_PAGE_K_BYTES;
                let vb = n * KV_PAGE_V_BYTES;
                let ksb = n * KV_PAGE_KS_BYTES;
                for (s, skv) in self.swa_kv.iter().enumerate() {
                    let sk_base = slot_gpu.swa_k.device_ptr() + (s * k_stride) as u64;
                    let sv_base = slot_gpu.swa_v.device_ptr() + (s * v_stride) as u64;
                    let sks_base = slot_gpu.swa_ks.device_ptr() + (s * ks_stride) as u64;
                    self.ctx.memcpy_dtod_async(
                        &self.stream,
                        skv.k_ring.device_ptr() + (r_work * KV_PAGE_K_BYTES) as u64,
                        sk_base + (r_slot * KV_PAGE_K_BYTES) as u64,
                        kb,
                    )?;
                    self.ctx.memcpy_dtod_async(
                        &self.stream,
                        skv.v_ring.device_ptr() + (r_work * KV_PAGE_V_BYTES) as u64,
                        sv_base + (r_slot * KV_PAGE_V_BYTES) as u64,
                        vb,
                    )?;
                    self.ctx.memcpy_dtod_async(
                        &self.stream,
                        skv.k_scales.device_ptr() + (r_work * KV_PAGE_KS_BYTES) as u64,
                        sks_base + (r_slot * KV_PAGE_KS_BYTES) as u64,
                        ksb,
                    )?;
                }
                cur_page += n;
                rem -= n;
            }
        }

        let mut off = 0u64;
        let conv_base = slot_gpu.conv_buf.device_ptr();
        for cs in &self.conv_states {
            for (ptr, len) in [
                (cs.k_hist.device_ptr(), cs.k_hist.byte_len()),
                (cs.v_hist.device_ptr(), cs.v_hist.byte_len()),
                (cs.attn_hist.device_ptr(), cs.attn_hist.byte_len()),
                (cs.mlp_hist.device_ptr(), cs.mlp_hist.byte_len()),
            ] {
                self.ctx.memcpy_dtod_async(&self.stream, ptr, conv_base + off, len)?;
                off += len as u64;
            }
        }
        self.seq_len = slot_gpu.seq_len;
        self.active_bank_id = slot_gpu.bank_id;

        if let (Some(ref mut df), Some(ref df_slot)) = (&mut self.dflash2, &slot_gpu.dflash_kv) {
            df.load_kv_from_gpu_slot(&self.ctx, &self.stream, df_slot)?;
        }
        Ok(())
    }

    /// Whether a DFlash 2 speculative drafter is attached.
    pub fn has_dflash2(&self) -> bool {
        self.dflash2.is_some()
    }

    /// Whether the Lazy Vision Encoder (`inkling2_vision`, 0.59 GiB BF16) has been loaded.
    pub fn is_vision_loaded(&self) -> bool {
        self.vision.is_some()
    }

    /// Lazily load `VisionEncoder` (`0.59 GiB` BF16) on first multimodal image request.
    /// Zero idle VRAM cost when text-only requests are served!
    pub fn ensure_vision_loaded(&mut self) -> Result<()> {
        if self.vision.is_some() {
            return Ok(());
        }
        let vcfg = self
            .cfg
            .vision_config
            .clone()
            .context("checkpoint config.json has no vision_config")?;
        let enc = VisionEncoder::load(&self.ctx, &self.model_dir, vcfg)?;
        self.engine_alloc_bytes += enc.vram_bytes;
        self.vision = Some(enc);
        Ok(())
    }

    /// Encode a single preprocessed image on GPU (lazily loading Vision if needed) and return
    /// `(host_bf16_bits [N_merged * 2304], N_merged)` for verification / inspection.
    pub fn encode_image_bf16(&mut self, img: &VisionImageInput) -> Result<(Vec<u16>, usize)> {
        self.ensure_vision_loaded()?;
        let (d_out, n_merged) = self
            .vision
            .as_ref()
            .unwrap()
            .encode_image(&self.ctx, &self.stream, &self.dense_k, img)?;
        let mut host = vec![0u16; n_merged * self.cfg.text_config.hidden_size];
        d_out.copy_to_host(&mut host)?;
        Ok((host, n_merged))
    }

    /// Open a multimodal sequence containing one or more images (`<|unused_200054|>` placeholders).
    /// Lazily loads `VisionEncoder`, encodes all images on GPU, expands each placeholder token
    /// into `N_merged_i` consecutive image tokens, injects projected vision embeddings during
    /// prefill, and returns `(seq_id, final_logits, expanded_prompt_len, stats)`.
    pub fn radix_open_sequence_multimodal(
        &mut self,
        prompt: &[u32],
        images: &[VisionImageInput],
        apply_embed_norm: bool,
    ) -> Result<(SeqId, Vec<f32>, usize, RadixPrefillStats)> {
        const IMG_PLACEHOLDER: u32 = 200_054;
        if images.is_empty() {
            let (sid, logits, st) = self.radix_open_sequence(prompt)?;
            return Ok((sid, logits, prompt.len(), st));
        }
        self.ensure_vision_loaded()?;
        let h = self.cfg.text_config.hidden_size;

        // 1. Encode all images and concatenate their `[N_merged_i, 2304]` BF16 embeddings
        let mut per_img_counts = Vec::with_capacity(images.len());
        let mut all_embeds_host: Vec<u16> = Vec::new();
        for img in images {
            let (d_emb, nm) = self
                .vision
                .as_ref()
                .unwrap()
                .encode_image(&self.ctx, &self.stream, &self.dense_k, img)?;
            let mut tmp = vec![0u16; nm * h];
            d_emb.copy_to_host(&mut tmp)?;
            all_embeds_host.extend_from_slice(&tmp);
            per_img_counts.push(nm);
        }

        // 2. Expand each IMG_PLACEHOLDER token in `prompt` into `nm` consecutive slots + build `slot_map`
        let mut expanded_prompt = Vec::with_capacity(prompt.len() + all_embeds_host.len() / h);
        let mut slot_map: Vec<i32> = Vec::with_capacity(prompt.len() + all_embeds_host.len() / h);
        let mut img_cursor = 0usize;
        let mut emb_row_cursor = 0i32;
        for &tok in prompt {
            if tok == IMG_PLACEHOLDER && img_cursor < per_img_counts.len() {
                let nm = per_img_counts[img_cursor];
                img_cursor += 1;
                for _ in 0..nm {
                    expanded_prompt.push(IMG_PLACEHOLDER);
                    slot_map.push(emb_row_cursor);
                    emb_row_cursor += 1;
                }
            } else {
                expanded_prompt.push(tok);
                slot_map.push(-1);
            }
        }
        if img_cursor != images.len() {
            bail!(
                "multimodal prompt placeholder mismatch: found {img_cursor} placeholders for {} images",
                images.len()
            );
        }

        // 3. Upload concatenated embeddings and prefill under a unique ephemeral multimodal namespace
        // so distinct images (which share token ID 200054) NEVER cross-contaminate text or other images!
        static MM_NS_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let d_all_embeds = self.ctx.alloc_from_slice(&all_embeds_host)?;
        self.park_resident_sequence()?;
        let mm_nonce = MM_NS_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mm_ns = self.active_radix_namespace() ^ (0x9E37_79B9_7F4A_7C15u64.wrapping_mul(mm_nonce));
        let bank_id = self.active_bank_id;
        let t_restore = Instant::now();
        let (seq_id, _pm, actions) = self
            .radix
            .as_mut()
            .context("Radix KV not enabled")?
            .mgr
            .open_sequence(mm_ns, bank_id, &expanded_prompt, false)
            .map_err(|e| anyhow::anyhow!(e))?;
        let mm_res: Result<(Vec<f32>, f64, f64)> = (|| {
            self.apply_radix_actions(actions)?;
            let pt = self
                .radix
                .as_ref()
                .unwrap()
                .mgr
                .slot(seq_id)
                .unwrap()
                .page_table
                .clone();
            self.upload_page_table_async(&pt)?;
            self.clear_working_frontier_for_cold_seq()?;
            let restore_ms = t_restore.elapsed().as_secs_f64() * 1000.0;

            self.pending_vision_embeds = Some((d_all_embeds, slot_map, apply_embed_norm));
            let t_prefill = Instant::now();
            let logits_res = self.prefill_prompt_logits(&expanded_prompt);
            self.pending_vision_embeds = None;
            let logits = logits_res?;
            let (_, acts2) = self
                .radix
                .as_mut()
                .unwrap()
                .mgr
                .commit_tokens_and_promote(seq_id, &expanded_prompt, false)
                .map_err(|e| anyhow::anyhow!(e))?;
            self.apply_radix_actions(acts2)?;
            let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
            Ok((logits, restore_ms, prefill_ms))
        })();
        let (logits, restore_ms, prefill_ms) = match mm_res {
            Ok(v) => v,
            Err(e) => {
                let _ = self.radix_close_sequence(seq_id);
                return Err(e);
            }
        };

        self.radix.as_mut().unwrap().resident_seq = Some(seq_id);
        let exp_len = expanded_prompt.len();
        Ok((
            seq_id,
            logits,
            exp_len,
            RadixPrefillStats {
                prompt_tokens: exp_len,
                prefix_hit_tokens: 0,
                suffix_tokens: exp_len,
                host_spill_reloads: 0,
                restore_ms,
                prefill_ms,
            },
        ))
    }

    /// Maximum sequence length configured for this engine instance (excluding +2 speculative page slack).
    pub fn max_seq_len(&self) -> usize {
        self.max_pages.saturating_sub(2).max(1) * 64
    }

    /// Ensure parked or resident sequence `seq_id` has KV page capacity for `extra_tokens`
    /// WITHOUT switching residency (used by `C >= 2` batched decode to handle per-stream
    /// reservation failures cleanly without aborting healthy co-batched streams).
    pub fn radix_ensure_decode_capacity(&mut self, seq_id: SeqId, extra_tokens: usize) -> Result<()> {
        let cur_len = {
            let r = self.radix.as_ref().context("Radix KV not enabled")?;
            if r.resident_seq == Some(seq_id) {
                self.seq_len
            } else {
                r.slot_gpu_states
                    .get(&seq_id)
                    .with_context(|| format!("seq_id {seq_id} not resident or parked"))?
                    .seq_len
            }
        };
        let target_len = cur_len + extra_tokens;
        let cap = self.max_pages * 64;
        if target_len > cap {
            bail!(
                "sequence {seq_id} target length {target_len} exceeds engine KV capacity {cap}"
            );
        }
        let acts = self
            .radix
            .as_mut()
            .unwrap()
            .mgr
            .ensure_sequence_capacity(seq_id, target_len)
            .map_err(|e| anyhow::anyhow!(e))?;
        self.apply_radix_actions(acts)?;
        Ok(())
    }

    /// Return `(cached_gpu_pages, host_spilled_pages)` if Radix KV is enabled.
    pub fn radix_cache_stats(&self) -> Option<(usize, usize)> {
        self.radix.as_ref().map(|r| {
            let st = r.mgr.stats();
            (st.cached_gpu_pages, st.host_spilled_pages)
        })
    }

    /// Flush any deferred post-TTFT DFlash-2 tap append, Radix Frontier checkpoint, and Leaf-Tail
    /// checkpoint captured during a single-pass final prefill chunk. Safe to call repeatedly (no-op if none).
    pub fn finalize_pending_prefill_checkpoints(&mut self) -> Result<()> {
        let Some(pending) = self.radix.as_mut().and_then(|r| r.pending_ckpt.take()) else {
            return Ok(());
        };
        let mut first_err: Option<anyhow::Error> = None;
        if let Some((sp, tap_t, bank_id)) = pending.dflash_tap {
            let tap_prefill_ptr = self
                .dflash_tap_prefill
                .as_ref()
                .map(|b| b.device_ptr())
                .unwrap_or(0);
            if tap_prefill_ptr != 0 {
                if let Some(ref mut df) = self.dflash2 {
                    if let Err(e) = df.append_target_taps(
                        &self.ctx,
                        &self.stream,
                        tap_prefill_ptr,
                        sp,
                        tap_t,
                        bank_id,
                    ) {
                        first_err.get_or_insert(e);
                    }
                }
            }
        }
        let snap_f_ptr = self
            .radix
            .as_ref()
            .and_then(|r| r.snap_conv_frontier.as_ref().map(|b| b.device_ptr()));
        let snap_l_ptr = self
            .radix
            .as_ref()
            .and_then(|r| r.snap_conv_leaf.as_ref().map(|b| b.device_ptr()));
        if let Some((fnode, f_seq, use_snap)) = pending.prev_frontier {
            if let Err(e) = self.capture_frontier_for_node_with_conv(
                fnode,
                f_seq,
                pending.bank_id,
                if use_snap { snap_f_ptr } else { None },
            ) {
                first_err.get_or_insert(e);
            }
        }
        if let Some((fnode, f_seq, use_snap)) = pending.frontier {
            if let Err(e) = self.capture_frontier_for_node_with_conv(
                fnode,
                f_seq,
                pending.bank_id,
                if use_snap { snap_f_ptr } else { None },
            ) {
                first_err.get_or_insert(e);
            }
        }
        if let Some((full_page_end, tokens_prefix, tail_phys)) = pending.leaf_tail {
            if let Err(e) = self.capture_leaf_tail_with_conv(
                pending.namespace,
                pending.bank_id,
                full_page_end,
                &tokens_prefix,
                tail_phys,
                snap_l_ptr,
            ) {
                first_err.get_or_insert(e);
            }
        }
        if let Some(e) = first_err {
            return Err(e);
        }
        Ok(())
    }

    fn ensure_prefill_conv_snaps(&mut self) -> Result<(u64, u64)> {
        let h = self.cfg.text_config.hidden_size;
        let elems = 48 * 3 * (1024 + 1024 + h + h);
        let r = self.radix.as_mut().context("Radix KV not enabled")?;
        if r.snap_conv_frontier.is_none() {
            let buf = self.ctx.alloc_zeroed::<u16>(elems)?;
            let b = buf.byte_len();
            r.allocated_slot_vram_bytes += b;
            self.engine_alloc_bytes += b;
            r.snap_conv_frontier = Some(buf);
        }
        if r.snap_conv_leaf.is_none() {
            let buf = self.ctx.alloc_zeroed::<u16>(elems)?;
            let b = buf.byte_len();
            r.allocated_slot_vram_bytes += b;
            self.engine_alloc_bytes += b;
            r.snap_conv_leaf = Some(buf);
        }
        Ok((
            r.snap_conv_frontier.as_ref().unwrap().device_ptr(),
            r.snap_conv_leaf.as_ref().unwrap().device_ptr(),
        ))
    }

    /// Park the currently resident active sequence (if any) into its GPU slot buffer (~0.10 ms DtoD!).
    pub fn park_resident_sequence(&mut self) -> Result<()> {
        if let Err(e) = self.finalize_pending_prefill_checkpoints() {
            tracing::warn!(error = %format!("{e:#}"), "deferred prefill checkpoint finalization failed");
        }
        let Some(cur_id) = self.radix.as_ref().and_then(|r| r.resident_seq) else {
            return Ok(());
        };
        let cur_seq_len = self.seq_len;
        // ALWAYS source bank_id from the immutable SequenceSlot — NEVER mutable `self.active_bank_id`!
        let cur_bank = self
            .radix
            .as_ref()
            .unwrap()
            .mgr
            .slot(cur_id)
            .with_context(|| format!("unknown resident seq_id {cur_id}"))?
            .bank_id;
        let h = self.cfg.text_config.hidden_size;
        let max_pages = self.max_pages;

        let mut slot_gpu = {
            let r = self.radix.as_mut().unwrap();
            if let Some(existing) = r.slot_gpu_states.remove(&cur_id) {
                existing
            } else if let Some(mut recycled) = r.free_gpu_slots.pop() {
                recycled.last_uploaded_pt.clear();
                recycled
            } else {
                let df_slot = if let Some(ref df) = self.dflash2 {
                    Some(df.alloc_kv_slot_gpu(&self.ctx)?)
                } else {
                    None
                };
                let (buf, bytes) = ActiveSlotGpuState::allocate(&self.ctx, h, max_pages, df_slot)?;
                r.allocated_slot_vram_bytes += bytes;
                self.engine_alloc_bytes += bytes;
                buf
            }
        };

        self.save_working_to_gpu_slot(&mut slot_gpu, cur_seq_len, cur_bank)?;
        let r = self.radix.as_mut().unwrap();
        r.slot_gpu_states.insert(cur_id, slot_gpu);
        r.resident_seq = None;
        Ok(())
    }

    pub fn prefill_prefix_no_logits(&mut self, tokens: &[u32]) -> Result<()> {
        let max_c = self.scratch.max_chunk;
        let empty = HashSet::new();
        let mut off = 0usize;
        while off < tokens.len() {
            let end = (off + max_c).min(tokens.len());
            self.forward_chunk_internal(&tokens[off..end], &empty, None)?;
            off = end;
        }
        Ok(())
    }

    /// Open a new sequence under the currently active attention bank's Radix namespace,
    /// reuse all matched Global-8 FP8 prefix pages (reloading from Host DDR5 spillover if needed!),
    /// restore the exact SWA-1024 + `sconv4` + DFlash2 Frontier Checkpoint, prefill ONLY the
    /// uncached suffix, promote completed 64-token pages + Frontier Checkpoints, and return
    /// `(seq_id, final_token_logits, stats)`!
    pub fn radix_open_sequence(&mut self, prompt: &[u32]) -> Result<(SeqId, Vec<f32>, RadixPrefillStats)> {
        let mut job = self.radix_prefill_begin(prompt)?;
        let step_chunk = self.scratch.max_chunk.max(64);
        let logits = loop {
            match self.radix_prefill_step(&mut job, step_chunk) {
                Ok(Some(l)) => break l,
                Ok(None) => continue,
                Err(e) => {
                    let _ = self.radix_close_sequence(job.seq_id);
                    return Err(e);
                }
            }
        };
        let total_len = prompt.len();
        Ok((
            job.seq_id,
            logits,
            RadixPrefillStats {
                prompt_tokens: total_len,
                prefix_hit_tokens: job.matched_tokens,
                suffix_tokens: total_len - job.matched_tokens,
                host_spill_reloads: job.host_spill_reloads,
                restore_ms: job.restore_ms,
                prefill_ms: job.prefill_ms,
            },
        ))
    }

    /// Switch the engine's active working buffers (SWA-1024 + 192 `sconv4` + DFlash2 + `page_table` + `bank_id`)
    /// to concurrent sequence `seq_id` (`~0.10 ms` GPU-to-GPU DtoD, `0.00 us` if already resident!).
    pub fn radix_switch_to_slot(&mut self, seq_id: SeqId) -> Result<()> {
        if let Err(e) = self.finalize_pending_prefill_checkpoints() {
            tracing::warn!(error = %format!("{e:#}"), "deferred prefill checkpoint finalization failed during switch");
        }
        let (cur, slot_bank) = {
            let r = self.radix.as_ref().context("Radix KV not enabled")?;
            let bank = r
                .mgr
                .slot(seq_id)
                .with_context(|| format!("unknown seq_id {seq_id}"))?
                .bank_id;
            (r.resident_seq, bank)
        };
        if cur == Some(seq_id) {
            self.set_active_adapter_bank(slot_bank)?;
            return Ok(());
        }
        self.park_resident_sequence()?;
        let slot_gpu = self
            .radix
            .as_mut()
            .unwrap()
            .slot_gpu_states
            .remove(&seq_id)
            .with_context(|| format!("seq_id {seq_id} has no parked GPU slot state"))?;
        let pt = self
            .radix
            .as_ref()
            .unwrap()
            .mgr
            .slot(seq_id)
            .with_context(|| format!("unknown seq_id {seq_id}"))?
            .page_table
            .clone();
        self.load_working_from_gpu_slot(&slot_gpu)?;
        self.set_active_adapter_bank(slot_bank)?;
        self.upload_page_table_async(&pt)?;
        let r = self.radix.as_mut().unwrap();
        r.free_gpu_slots.push(slot_gpu);
        r.resident_seq = Some(seq_id);
        Ok(())
    }

    /// Switch to `seq_id` and ensure its Global-8 page table has capacity for `extra_tokens`
    /// new decode / speculative verification tokens (allocating private CoW pages + uploading `page_table`).
    pub fn radix_prepare_for_decode(&mut self, seq_id: SeqId, extra_tokens: usize) -> Result<()> {
        self.radix_switch_to_slot(seq_id)?;
        let target_len = self.seq_len + extra_tokens;
        let acts = self
            .radix
            .as_mut()
            .unwrap()
            .mgr
            .ensure_sequence_capacity(seq_id, target_len)
            .map_err(|e| anyhow::anyhow!(e))?;
        self.apply_radix_actions(acts)?;
        let need_pt = self
            .radix
            .as_ref()
            .unwrap()
            .mgr
            .slot(seq_id)
            .unwrap()
            .page_table
            .as_slice()
            != self.last_uploaded_pt.as_slice();
        if need_pt {
            let pt = self
                .radix
                .as_ref()
                .unwrap()
                .mgr
                .slot(seq_id)
                .unwrap()
                .page_table
                .clone();
            self.upload_page_table_async(&pt)?;
        }
        Ok(())
    }

    /// Record `new_tokens` committed to `seq_id` (after `decode_step_*` or `commit_spec_accepted`),
    /// promoting any completed 64-token pages into the Radix trie + capturing an exact Frontier
    /// Checkpoint whenever `seq_len` lands cleanly on a 64-token boundary!
    pub fn radix_record_committed_tokens(&mut self, seq_id: SeqId, new_tokens: &[u32]) -> Result<()> {
        // Promote completed 64-token Global-8 pages into the Radix trie in O(1) without
        // triggering mid-decode GPU frontier eviction + synchronous Host-DDR5 spills!
        // (Exact Frontier Checkpoints + Leaf-Tails are captured cleanly at prefill boundaries.)
        let (_, acts) = self
            .radix
            .as_mut()
            .context("Radix KV not enabled")?
            .mgr
            .commit_tokens_and_promote(seq_id, new_tokens, false)
            .map_err(|e| anyhow::anyhow!(e))?;
        self.apply_radix_actions(acts)?;
        let need_pt = self
            .radix
            .as_ref()
            .unwrap()
            .mgr
            .slot(seq_id)
            .unwrap()
            .page_table
            .as_slice()
            != self.last_uploaded_pt.as_slice();
        if need_pt {
            let pt = self
                .radix
                .as_ref()
                .unwrap()
                .mgr
                .slot(seq_id)
                .unwrap()
                .page_table
                .clone();
            self.upload_page_table_async(&pt)?;
        }
        Ok(())
    }

    /// Close an active sequence slot: unpins all its Radix prefix pages (keeping them warm in
    /// the LRU cache for future turns!) and recycles its private tail page & GPU slot buffer.
    pub fn radix_close_sequence(&mut self, seq_id: SeqId) -> Result<()> {
        if self.radix.as_ref().and_then(|r| r.pending_ckpt.as_ref()).map(|p| p.seq_id) == Some(seq_id) {
            let _ = self.finalize_pending_prefill_checkpoints();
        }
        let r = self.radix.as_mut().context("Radix KV not enabled")?;
        if r.resident_seq == Some(seq_id) {
            r.resident_seq = None;
        }
        if let Some(slot_gpu) = r.slot_gpu_states.remove(&seq_id) {
            r.free_gpu_slots.push(slot_gpu);
        }
        r.mgr
            .close_sequence(seq_id)
            .map_err(|e| anyhow::anyhow!(e))?;
        Ok(())
    }

    // ========================================================================
    // Phase 4B: Preemptible Chunked Prefill (Voice-First Preemption <= 21 ms)
    //           + True C=2..8 Multi-Stream Batched TMA Speculative Verify!
    // ========================================================================

    /// Begin a preemptible Radix-cached prefill job under the currently active adapter bank.
    /// Does NOT run any prefill chunks yet — call `radix_prefill_step(&mut job, step_chunk)`
    /// in a loop, yielding to high-priority Voice requests between micro-chunks (`<= 18–25 ms`)!
    pub fn radix_prefill_begin(&mut self, prompt: &[u32]) -> Result<RadixPrefillJob> {
        if prompt.is_empty() {
            bail!("radix_prefill_begin requires at least 1 token");
        }
        if self.radix.is_none() {
            bail!("Radix KV is not enabled (call enable_radix_kv first)");
        }
        self.park_resident_sequence()?;

        let ns = self.active_radix_namespace();
        let bank_id = self.active_bank_id;
        let t_restore = Instant::now();
        let (seq_id, pm, actions) = self
            .radix
            .as_mut()
            .unwrap()
            .mgr
            .open_sequence(ns, bank_id, prompt, true)
            .map_err(|e| anyhow::anyhow!(e))?;
        let init_res: Result<usize> = (|| {
            self.apply_radix_actions(actions)?;

            let mut matched_tokens = pm.matched_tokens;
            let leaf_hit_pos = self.radix.as_ref().unwrap().leaf_tails.iter().position(|e| {
                e.namespace == ns
                    && e.bank_id == bank_id
                    && e.full_page_end == pm.matched_tokens
                    && e.tokens.len() < prompt.len()
                    && prompt[..e.tokens.len()] == e.tokens[..]
            });
            if let Some(pos) = leaf_hit_pos {
                let entry = self.radix.as_mut().unwrap().leaf_tails.remove(pos);
                let tail_slice = &prompt[pm.matched_tokens..entry.tokens.len()];
                let leaf_res: Result<()> = (|| {
                    let (_, acts_tail) = self
                        .radix
                        .as_mut()
                        .unwrap()
                        .mgr
                        .commit_tokens_and_promote(seq_id, tail_slice, false)
                        .map_err(|e| anyhow::anyhow!(e))?;
                    self.apply_radix_actions(acts_tail)?;
                    let pt = self.radix.as_ref().unwrap().mgr.slot(seq_id).unwrap().page_table.clone();
                    self.upload_page_table_async(&pt)?;
                    let tail_phys = pt[pm.matched_tokens / RADIX_PAGE_TOKENS] as usize;
                    for (g, gkv) in self.global_kv.iter().enumerate() {
                        self.ctx.memcpy_dtod_async(
                            &self.stream,
                            gkv.k_pages.device_ptr() + (tail_phys * KV_PAGE_K_BYTES) as u64,
                            entry.tail_k.device_ptr() + (g * KV_PAGE_K_BYTES) as u64,
                            KV_PAGE_K_BYTES,
                        )?;
                        self.ctx.memcpy_dtod_async(
                            &self.stream,
                            gkv.v_pages.device_ptr() + (tail_phys * KV_PAGE_V_BYTES) as u64,
                            entry.tail_v.device_ptr() + (g * KV_PAGE_V_BYTES) as u64,
                            KV_PAGE_V_BYTES,
                        )?;
                        self.ctx.memcpy_dtod_async(
                            &self.stream,
                            gkv.k_scales.device_ptr() + (tail_phys * KV_PAGE_KS_BYTES) as u64,
                            entry.tail_ks.device_ptr() + (g * KV_PAGE_KS_BYTES) as u64,
                            KV_PAGE_KS_BYTES,
                        )?;
                    }
                    self.load_working_from_gpu_slot(&entry.slot_gpu)?;
                    Ok(())
                })();
                matched_tokens = entry.tokens.len();
                self.radix.as_mut().unwrap().leaf_tails.push(entry);
                leaf_res?;
            } else {
                let pt = self.radix.as_ref().unwrap().mgr.slot(seq_id).unwrap().page_table.clone();
                self.upload_page_table_async(&pt)?;
                if let Some(fnode) = pm.frontier_node {
                    self.restore_frontier_for_node(fnode)?;
                } else {
                    self.clear_working_frontier_for_cold_seq()?;
                }
            }
            self.set_active_adapter_bank(bank_id)?;
            Ok(matched_tokens)
        })();
        let matched_tokens = match init_res {
            Ok(m) => m,
            Err(e) => {
                let _ = self.radix_close_sequence(seq_id);
                return Err(e);
            }
        };
        let restore_ms = t_restore.elapsed().as_secs_f64() * 1000.0;
        self.radix.as_mut().unwrap().resident_seq = Some(seq_id);

        Ok(RadixPrefillJob {
            seq_id,
            bank_id,
            prompt: prompt.to_vec(),
            matched_tokens,
            cursor: matched_tokens,
            host_spill_reloads: pm.host_spill_hits,
            restore_ms,
            prefill_ms: 0.0,
        })
    }

    /// Open a fresh parked empty Radix sequence slot (`seq_len = 0`) on `bank_id` with
    /// `reserve_tokens` Global-8 KV capacity pre-reserved — ready for lockstep multi-stream
    /// batched cold prefill via `verify_multi_stream_tma` + `commit_multi_stream_batch`!
    pub fn radix_open_empty_slot(
        &mut self,
        bank_id: usize,
        reserve_tokens: usize,
    ) -> Result<SeqId> {
        if self.radix.is_none() {
            bail!("Radix KV is not enabled (call enable_radix_kv first)");
        }
        self.park_resident_sequence()?;
        self.set_active_adapter_bank(bank_id)?;
        let ns = self.active_radix_namespace();

        let (seq_id, _, actions) = self
            .radix
            .as_mut()
            .unwrap()
            .mgr
            .open_sequence(ns, bank_id, &[], true)
            .map_err(|e| anyhow::anyhow!(e))?;
        let init_res: Result<()> = (|| {
            self.apply_radix_actions(actions)?;
            if reserve_tokens > 0 {
                let acts2 = self
                    .radix
                    .as_mut()
                    .unwrap()
                    .mgr
                    .ensure_sequence_capacity(seq_id, reserve_tokens)
                    .map_err(|e| anyhow::anyhow!(e))?;
                self.apply_radix_actions(acts2)?;
            }
            let h = self.cfg.text_config.hidden_size;
            let max_pages = self.max_pages;
            let mut slot_gpu = {
                let r = self.radix.as_mut().unwrap();
                if let Some(mut recycled) = r.free_gpu_slots.pop() {
                    recycled.last_uploaded_pt.clear();
                    recycled
                } else {
                    let df_slot = if let Some(ref df) = self.dflash2 {
                        Some(df.alloc_kv_slot_gpu(&self.ctx)?)
                    } else {
                        None
                    };
                    let (buf, bytes) =
                        ActiveSlotGpuState::allocate(&self.ctx, h, max_pages, df_slot)?;
                    r.allocated_slot_vram_bytes += bytes;
                    self.engine_alloc_bytes += bytes;
                    buf
                }
            };
            self.ctx.memset_zero_async(
                &self.stream,
                slot_gpu.conv_buf.device_ptr(),
                slot_gpu.conv_buf.byte_len(),
            )?;
            slot_gpu.seq_len = 0;
            slot_gpu.bank_id = bank_id;
            slot_gpu.last_uploaded_pt.clear();
            if let Some(ref mut df_slot) = slot_gpu.dflash_kv {
                df_slot.ctx_len = 0;
                df_slot.start_pos = 0;
                df_slot.num_tokens = 0;
            }
            self.radix
                .as_mut()
                .unwrap()
                .slot_gpu_states
                .insert(seq_id, slot_gpu);
            Ok(())
        })();
        if let Err(e) = init_res {
            let _ = self.radix_close_sequence(seq_id);
            return Err(e);
        }
        Ok(seq_id)
    }

    /// Execute ONE micro-chunk (at most `step_chunk` tokens, e.g. `512` or `1024`) of a
    /// preemptible `RadixPrefillJob`. Returns `Ok(None)` when more chunks remain (allowing
    /// immediate voice preemption!) or `Ok(Some(final_logits))` when prefill completes!
    pub fn radix_prefill_step(
        &mut self,
        job: &mut RadixPrefillJob,
        step_chunk: usize,
    ) -> Result<Option<Vec<f32>>> {
        let step_chunk = step_chunk.clamp(64, self.scratch.max_chunk);
        self.radix_switch_to_slot(job.seq_id)?;
        let total = job.prompt.len();
        if job.cursor >= total {
            bail!("radix_prefill_step called on already-completed job {}", job.seq_id);
        }

        let t0 = Instant::now();
        let rem = total - job.cursor;
        let last_full_end = (total / RADIX_PAGE_TOKENS) * RADIX_PAGE_TOKENS;

        if rem > step_chunk {
            // Intermediate micro-chunk: ALWAYS end cleanly on a 64-token page boundary (even if job.cursor was sub-page!)
            let aligned_step = (step_chunk / RADIX_PAGE_TOKENS).max(1) * RADIX_PAGE_TOKENS;
            let raw_end = (job.cursor + aligned_step).min(last_full_end);
            let next_end = (raw_end / RADIX_PAGE_TOKENS) * RADIX_PAGE_TOKENS;
            if next_end > job.cursor {
                let slice = &job.prompt[job.cursor..next_end];
                let empty = HashSet::new();
                // DFlash 2 uses a 2048-token sliding ring, and deferred page-aligned frontiers at
                // `total - 64` also need 2048 preceding tokens -> use `2048 + 64 = 2112` margin!
                self.skip_prefill_dflash_taps = (total - next_end) > 2112;
                let fwd_res = self.forward_chunk_internal(slice, &empty, None);
                self.skip_prefill_dflash_taps = false;
                fwd_res?;
                let (_, acts) = self
                    .radix
                    .as_mut()
                    .unwrap()
                    .mgr
                    .commit_tokens_and_promote(job.seq_id, slice, false)
                    .map_err(|e| anyhow::anyhow!(e))?;
                self.apply_radix_actions(acts)?;
                let pt_now = self.radix.as_ref().unwrap().mgr.slot(job.seq_id).unwrap().page_table.clone();
                self.upload_page_table_async(&pt_now)?;
                // Synchronize micro-chunk completion so the scheduler actually yields to incoming
                // interactive/voice requests instead of asynchronously queueing the entire prompt.
                self.stream.synchronize()?;
                job.cursor = next_end;
                job.prefill_ms += t0.elapsed().as_secs_f64() * 1000.0;
                return Ok(None);
            }
        }

        // Final micro-chunk: capture exact Frontier Checkpoint at `last_full_end` (+ sub-page Leaf-Tail
        // at `total - 1` for `<= 12 ms` warm TTFT!) and emit final logits!
        let bank_id = job.bank_id;
        let ns = self.radix_namespace_for_bank(bank_id);
        let tail_start = if last_full_end > job.cursor && last_full_end < total {
            let full_slice = &job.prompt[job.cursor..last_full_end];
            self.prefill_prefix_no_logits(full_slice)?;
            let (_, acts) = self
                .radix
                .as_mut()
                .unwrap()
                .mgr
                .commit_tokens_and_promote(job.seq_id, full_slice, false)
                .map_err(|e| anyhow::anyhow!(e))?;
            self.apply_radix_actions(acts)?;
            let f_opt = self
                .radix
                .as_ref()
                .unwrap()
                .mgr
                .slot_node_at_boundary(job.seq_id, last_full_end);
            if let Some(fnode) = f_opt {
                self.capture_frontier_for_node(fnode, last_full_end, bank_id)?;
            }
            let pt_now = self.radix.as_ref().unwrap().mgr.slot(job.seq_id).unwrap().page_table.clone();
            self.upload_page_table_async(&pt_now)?;
            last_full_end
        } else if last_full_end == total && last_full_end >= job.cursor + 2 * RADIX_PAGE_TOKENS {
            let prev_end = last_full_end - RADIX_PAGE_TOKENS;
            let pre = &job.prompt[job.cursor..prev_end];
            self.prefill_prefix_no_logits(pre)?;
            let (_, acts) = self
                .radix
                .as_mut()
                .unwrap()
                .mgr
                .commit_tokens_and_promote(job.seq_id, pre, false)
                .map_err(|e| anyhow::anyhow!(e))?;
            self.apply_radix_actions(acts)?;
            let f_opt = self
                .radix
                .as_ref()
                .unwrap()
                .mgr
                .slot_node_at_boundary(job.seq_id, prev_end);
            if let Some(fnode) = f_opt {
                self.capture_frontier_for_node(fnode, prev_end, bank_id)?;
            }
            let pt_now = self.radix.as_ref().unwrap().mgr.slot(job.seq_id).unwrap().page_table.clone();
            self.upload_page_table_async(&pt_now)?;
            prev_end
        } else {
            job.cursor
        };

        let tail = &job.prompt[tail_start..total];
        let ends_on_page = total % RADIX_PAGE_TOKENS == 0;
        let logits = if tail.len() == 1 {
            // Fast 1-token warm tail (~4.5-6.5 ms GPU time via W=1 fast decode + Split-K!)
            let l = self.decode_step_w1_logits(tail[0], true)?;
            let (_, acts) = self
                .radix
                .as_mut()
                .unwrap()
                .mgr
                .commit_tokens_and_promote(job.seq_id, tail, false)
                .map_err(|e| anyhow::anyhow!(e))?;
            self.apply_radix_actions(acts)?;
            let f_opt = if ends_on_page {
                self.radix
                    .as_ref()
                    .unwrap()
                    .mgr
                    .slot_node_at_boundary(job.seq_id, total)
            } else {
                None
            };
            if let Some(fnode) = f_opt {
                self.capture_frontier_for_node(fnode, total, bank_id)?;
            }
            if ends_on_page {
                let pt_now = self.radix.as_ref().unwrap().mgr.slot(job.seq_id).unwrap().page_table.clone();
                self.upload_page_table_async(&pt_now)?;
            }
            l
        } else if tail.len() >= 2
            && tail.len() <= RADIX_PAGE_TOKENS
            && total >= 256
            && (tail_start % RADIX_PAGE_TOKENS == 0)
        {
            // Evaluate `tail[..len-1]`, snapshot 2-entry GPU Leaf-Tail at `total - 1`, then finish last token via W=1!
            let pre_tail = &tail[..tail.len() - 1];
            self.prefill_prefix_no_logits(pre_tail)?;
            let (_, acts1) = self
                .radix
                .as_mut()
                .unwrap()
                .mgr
                .commit_tokens_and_promote(job.seq_id, pre_tail, false)
                .map_err(|e| anyhow::anyhow!(e))?;
            self.apply_radix_actions(acts1)?;
            let tail_phys = self.radix.as_ref().unwrap().mgr.slot(job.seq_id).unwrap().page_table
                [tail_start / RADIX_PAGE_TOKENS];
            self.capture_leaf_tail(ns, bank_id, tail_start, &job.prompt[..total - 1], tail_phys)?;
            let l = self.decode_step_w1_logits(tail[tail.len() - 1], true)?;
            let (_, acts2) = self
                .radix
                .as_mut()
                .unwrap()
                .mgr
                .commit_tokens_and_promote(job.seq_id, &tail[tail.len() - 1..], false)
                .map_err(|e| anyhow::anyhow!(e))?;
            self.apply_radix_actions(acts2)?;
            let f_opt = if ends_on_page {
                self.radix
                    .as_ref()
                    .unwrap()
                    .mgr
                    .slot_node_at_boundary(job.seq_id, total)
            } else {
                None
            };
            if let Some(fnode) = f_opt {
                self.capture_frontier_for_node(fnode, total, bank_id)?;
            }
            if ends_on_page {
                let pt_now = self.radix.as_ref().unwrap().mgr.slot(job.seq_id).unwrap().page_table.clone();
                self.upload_page_table_async(&pt_now)?;
            }
            l
        } else {
            let l = self.prefill_prompt_logits(tail)?;
            let (_, acts) = self
                .radix
                .as_mut()
                .unwrap()
                .mgr
                .commit_tokens_and_promote(job.seq_id, tail, false)
                .map_err(|e| anyhow::anyhow!(e))?;
            self.apply_radix_actions(acts)?;
            let f_opt = if ends_on_page {
                self.radix
                    .as_ref()
                    .unwrap()
                    .mgr
                    .slot_node_at_boundary(job.seq_id, total)
            } else {
                None
            };
            if let Some(fnode) = f_opt {
                self.capture_frontier_for_node(fnode, total, bank_id)?;
            }
            if ends_on_page {
                let pt_now = self.radix.as_ref().unwrap().mgr.slot(job.seq_id).unwrap().page_table.clone();
                self.upload_page_table_async(&pt_now)?;
            }
            l
        };

        job.cursor = total;
        job.prefill_ms += t0.elapsed().as_secs_f64() * 1000.0;
        Ok(Some(logits))
    }

    /// Ultra-low-TTFT Single-Pass Preemptible Prefill Step (Phase 6A-2):
    /// - Intermediate chunks (`rem > step_chunk`) yield identically at 64-token page boundaries for
    ///   10/10 Voice-First Preemption!
    /// - Final chunk (`rem <= step_chunk`, e.g., entire `4K` cold prompt in ONE 48-visit pass!) runs
    ///   ALL remaining tokens in ONE pass, captures inline `sconv4` 3-row snapshots (`~0.1 ms`), samples
    ///   the first token directly ON GPU (`4 bytes` D2H instead of `1.6 MB`), and defers DFlash-2 tap
    ///   appends + Frontier/Leaf-Tail GPU copies until `finalize_pending_prefill_checkpoints()` is called
    ///   AFTER token 0 is already streamed to the HTTP SSE client!
    pub fn radix_prefill_step_fast_token(
        &mut self,
        job: &mut RadixPrefillJob,
        step_chunk: usize,
        sample_cfg: SampleConfig,
    ) -> Result<Option<u32>> {
        let step_chunk = step_chunk.clamp(64, self.scratch.max_chunk);
        self.radix_switch_to_slot(job.seq_id)?;
        let total = job.prompt.len();
        if job.cursor >= total {
            bail!("radix_prefill_step_fast_token called on already-completed job {}", job.seq_id);
        }

        let t0 = Instant::now();
        let rem = total - job.cursor;
        let last_full_end = (total / RADIX_PAGE_TOKENS) * RADIX_PAGE_TOKENS;

        if rem > step_chunk {
            let aligned_step = (step_chunk / RADIX_PAGE_TOKENS).max(1) * RADIX_PAGE_TOKENS;
            let raw_end = (job.cursor + aligned_step).min(last_full_end);
            let next_end = (raw_end / RADIX_PAGE_TOKENS) * RADIX_PAGE_TOKENS;
            if next_end > job.cursor {
                let slice = &job.prompt[job.cursor..next_end];
                let empty = HashSet::new();
                // DFlash 2 sliding window (2048) + 1 page (64) margin for deferred `total - 64` frontiers!
                self.skip_prefill_dflash_taps = (total - next_end) > 2112;
                let fwd_res = self.forward_chunk_internal(slice, &empty, None);
                self.skip_prefill_dflash_taps = false;
                fwd_res?;
                let (_, acts) = self
                    .radix
                    .as_mut()
                    .unwrap()
                    .mgr
                    .commit_tokens_and_promote(job.seq_id, slice, false)
                    .map_err(|e| anyhow::anyhow!(e))?;
                self.apply_radix_actions(acts)?;
                let pt_now = self.radix.as_ref().unwrap().mgr.slot(job.seq_id).unwrap().page_table.clone();
                self.upload_page_table_async(&pt_now)?;
                // Synchronize micro-chunk completion so the scheduler actually yields to incoming
                // interactive/voice requests instead of asynchronously queueing the entire prompt.
                self.stream.synchronize()?;
                job.cursor = next_end;
                job.prefill_ms += t0.elapsed().as_secs_f64() * 1000.0;
                return Ok(None);
            }
        }

        let bank_id = job.bank_id;
        let ns = self.radix_namespace_for_bank(bank_id);
        let ends_on_page = total % RADIX_PAGE_TOKENS == 0;

        if rem == 1 {
            // Exact warm Leaf-Tail hit (`total - 1`): ultra-fast graphed W=1 GPU sample (`~7 ms` TTFT!)
            let tok = self.decode_step_w1_sampled(job.prompt[total - 1], sample_cfg, true)?;
            let (_, acts) = self
                .radix
                .as_mut()
                .unwrap()
                .mgr
                .commit_tokens_and_promote(job.seq_id, &job.prompt[total - 1..total], false)
                .map_err(|e| anyhow::anyhow!(e))?;
            self.apply_radix_actions(acts)?;
            if ends_on_page {
                let pt_now = self.radix.as_ref().unwrap().mgr.slot(job.seq_id).unwrap().page_table.clone();
                self.upload_page_table_async(&pt_now)?;
            }
            let f_opt = if ends_on_page {
                self.radix
                    .as_ref()
                    .unwrap()
                    .mgr
                    .slot_node_at_boundary(job.seq_id, total)
            } else {
                None
            };
            if let Some(fnode) = f_opt {
                self.radix.as_mut().unwrap().pending_ckpt = Some(PendingPrefillCheckpoints {
                    seq_id: job.seq_id,
                    bank_id,
                    namespace: ns,
                    dflash_tap: None,
                    prev_frontier: None,
                    frontier: Some((fnode, total, false)),
                    leaf_tail: None,
                });
            }
            job.cursor = total;
            job.prefill_ms += t0.elapsed().as_secs_f64() * 1000.0;
            return Ok(Some(tok));
        }

        // If an intermediate chunk stopped cleanly at `total - 64` (so `ends_on_page && rem == 64`),
        // ensure the `total - 64` node gets a Frontier Checkpoint right now while working state is at
        // `job.cursor = total - 64` so identical-repeat prompts (`strict_prefix = true`) hit Leaf-Tail!
        if ends_on_page && rem == RADIX_PAGE_TOKENS && job.cursor >= RADIX_PAGE_TOKENS {
            let prev_node_opt = {
                let mgr = &self.radix.as_ref().unwrap().mgr;
                mgr.slot_node_at_boundary(job.seq_id, job.cursor)
                    .filter(|&nid| !mgr.node_has_frontier(nid))
            };
            if let Some(prev_node) = prev_node_opt {
                self.capture_frontier_for_node(prev_node, job.cursor, bank_id)?;
            }
        }

        // Single-pass final chunk (`2 <= rem <= step_chunk`)!
        let (snap_f_ptr, snap_l_ptr) = self.ensure_prefill_conv_snaps()?;
        let slice = &job.prompt[job.cursor..total];
        let need_frontier = last_full_end > job.cursor;
        let use_snap_frontier = need_frontier && last_full_end < total;
        let need_prev_frontier = ends_on_page && total >= job.cursor + 2 * RADIX_PAGE_TOKENS;
        let leaf_full_page_end = if ends_on_page {
            total.saturating_sub(RADIX_PAGE_TOKENS)
        } else {
            last_full_end
        };
        let need_leaf = total >= 256 && (total - 1) > leaf_full_page_end && (total - 1) > job.cursor;

        self.prefill_conv_snaps.clear();
        if use_snap_frontier {
            self.prefill_conv_snaps.push((last_full_end - job.cursor, snap_f_ptr));
        } else if need_prev_frontier {
            // `last_full_end == total` leaves `snap_f_ptr` idle -> capture `total - 64` conv state
            // so page-aligned prompts (`total % 64 == 0`) keep their identical-repeat Leaf-Tail path!
            self.prefill_conv_snaps
                .push(((total - RADIX_PAGE_TOKENS) - job.cursor, snap_f_ptr));
        }
        if need_leaf {
            self.prefill_conv_snaps.push(((total - 1) - job.cursor, snap_l_ptr));
        }
        self.defer_dflash_tap_append = true;
        self.deferred_dflash_tap = None;

        let tok_res = self.forward_chunk_last_token_gpu(slice, sample_cfg);
        self.prefill_conv_snaps.clear();
        self.defer_dflash_tap_append = false;
        let deferred_tap = self.deferred_dflash_tap.take();
        let first_tok = tok_res?;

        let (_, acts) = self
            .radix
            .as_mut()
            .unwrap()
            .mgr
            .commit_tokens_and_promote(job.seq_id, slice, false)
            .map_err(|e| anyhow::anyhow!(e))?;
        self.apply_radix_actions(acts)?;
        let pt_now = self.radix.as_ref().unwrap().mgr.slot(job.seq_id).unwrap().page_table.clone();
        self.upload_page_table_async(&pt_now)?;

        let leaf_tail = if need_leaf {
            let page_idx = leaf_full_page_end / RADIX_PAGE_TOKENS;
            let tail_phys = pt_now.get(page_idx).copied().unwrap_or(-1);
            if tail_phys >= 0 {
                Some((leaf_full_page_end, job.prompt[..total - 1].to_vec(), tail_phys))
            } else {
                None
            }
        } else {
            None
        };
        let prev_frontier = if need_prev_frontier {
            let prev_end = total - RADIX_PAGE_TOKENS;
            self.radix
                .as_ref()
                .unwrap()
                .mgr
                .slot_node_at_boundary(job.seq_id, prev_end)
                .map(|fnode| (fnode, prev_end, true))
        } else {
            None
        };
        let frontier = if need_frontier {
            self.radix
                .as_ref()
                .unwrap()
                .mgr
                .slot_node_at_boundary(job.seq_id, last_full_end)
                .map(|fnode| (fnode, last_full_end, use_snap_frontier))
        } else {
            None
        };
        if deferred_tap.is_some()
            || prev_frontier.is_some()
            || frontier.is_some()
            || leaf_tail.is_some()
        {
            self.radix.as_mut().unwrap().pending_ckpt = Some(PendingPrefillCheckpoints {
                seq_id: job.seq_id,
                bank_id,
                namespace: ns,
                dflash_tap: deferred_tap,
                prev_frontier,
                frontier,
                leaf_tail,
            });
        }

        job.cursor = total;
        job.prefill_ms += t0.elapsed().as_secs_f64() * 1000.0;
        Ok(Some(first_tok))
    }

    /// Draft a DFlash 2 greedy block (`B=8`) for a parked OR resident active slot `seq_id`
    /// without disturbing the engine's SWA/conv working buffers!
    pub fn draft_dflash2_slot_greedy(
        &mut self,
        seq_id: SeqId,
        anchor_token: u32,
        block_size: usize,
    ) -> Result<Vec<u32>> {
        let is_res = self.radix.as_ref().and_then(|r| r.resident_seq) == Some(seq_id);
        let seq_len = if is_res {
            self.seq_len
        } else {
            let slot_gpu = self
                .radix
                .as_ref()
                .context("Radix KV not enabled")?
                .slot_gpu_states
                .get(&seq_id)
                .with_context(|| format!("seq_id {seq_id} not parked"))?;
            if let (Some(ref mut df), Some(ref df_slot)) = (&mut self.dflash2, &slot_gpu.dflash_kv) {
                df.load_kv_from_gpu_slot(&self.ctx, &self.stream, df_slot)?;
            }
            slot_gpu.seq_len
        };
        let (lm_q, lm_s) = self.dflash_target_lm_ptrs()?;
        let embed_ptr = self.weights.embed.device_ptr();
        let embed_norm_ptr = self.weights.embed_norm.device_ptr();
        let unpadded_vocab = self.cfg.text_config.unpadded_vocab_size;
        let df = self.dflash2.as_mut().context("DFlash 2 drafter not attached")?;
        df.draft_block_greedy(
            &self.ctx,
            &self.stream,
            &self.fast_k,
            embed_ptr,
            embed_norm_ptr,
            lm_q,
            lm_s,
            unpadded_vocab,
            anchor_token,
            seq_len,
            block_size,
        )
    }

    /// Draft a full DFlash 2 block (with candidate logits + `h_proj`) for a parked OR resident slot `seq_id`.
    pub fn draft_dflash2_slot_block(
        &mut self,
        seq_id: SeqId,
        anchor_token: u32,
        block_size: usize,
    ) -> Result<DraftBlockOutput> {
        let is_res = self.radix.as_ref().and_then(|r| r.resident_seq) == Some(seq_id);
        let seq_len = if is_res {
            self.seq_len
        } else {
            let slot_gpu = self
                .radix
                .as_ref()
                .context("Radix KV not enabled")?
                .slot_gpu_states
                .get(&seq_id)
                .with_context(|| format!("seq_id {seq_id} not parked"))?;
            if let (Some(ref mut df), Some(ref df_slot)) = (&mut self.dflash2, &slot_gpu.dflash_kv) {
                df.load_kv_from_gpu_slot(&self.ctx, &self.stream, df_slot)?;
            }
            slot_gpu.seq_len
        };
        let (lm_q, lm_s) = self.dflash_target_lm_ptrs()?;
        let embed_ptr = self.weights.embed.device_ptr();
        let embed_norm_ptr = self.weights.embed_norm.device_ptr();
        let unpadded_vocab = self.cfg.text_config.unpadded_vocab_size;
        let df = self.dflash2.as_mut().context("DFlash 2 drafter not attached")?;
        df.draft_block_sampled(
            &self.ctx,
            &self.stream,
            &self.fast_k,
            embed_ptr,
            embed_norm_ptr,
            lm_q,
            lm_s,
            unpadded_vocab,
            anchor_token,
            seq_len,
            block_size,
        )
    }

    /// Wave 8D-A: Batched Hop-2 Conditioned-Fork DFlash 2 pass for a slot (`3 x 5` or `2 x 5`,
    /// L2-hot CUDA-graphed, ZERO KV copies via TC Q-Pack shared-ring attention!).
    pub fn draft_dflash2_slot_conditioned_fork(
        &mut self,
        seq_id: SeqId,
        anchor_token: u32,
        branch_toks: &[u32],
        block_size: usize,
    ) -> Result<Vec<DraftBlockOutput>> {
        let is_res = self.radix.as_ref().and_then(|r| r.resident_seq) == Some(seq_id);
        let seq_len = if is_res {
            self.seq_len
        } else {
            let slot_gpu = self
                .radix
                .as_ref()
                .context("Radix KV not enabled")?
                .slot_gpu_states
                .get(&seq_id)
                .with_context(|| format!("seq_id {seq_id} not parked"))?;
            if let (Some(ref mut df), Some(ref df_slot)) = (&mut self.dflash2, &slot_gpu.dflash_kv) {
                df.load_kv_from_gpu_slot(&self.ctx, &self.stream, df_slot)?;
            }
            slot_gpu.seq_len
        };
        let (lm_q, lm_s) = self.dflash_target_lm_ptrs()?;
        let embed_ptr = self.weights.embed.device_ptr();
        let embed_norm_ptr = self.weights.embed_norm.device_ptr();
        let unpadded_vocab = self.cfg.text_config.unpadded_vocab_size;
        let df = self.dflash2.as_mut().context("DFlash 2 drafter not attached")?;
        df.draft_conditioned_fork(
            &self.ctx,
            &self.stream,
            &self.fast_k,
            embed_ptr,
            embed_norm_ptr,
            lm_q,
            lm_s,
            unpadded_vocab,
            anchor_token,
            branch_toks,
            seq_len,
            block_size,
        )
    }

    /// Batched `C = 2..4` CUDA-Graphed DFlash 2 greedy draft directly from parked GPU slots
    /// (reads DFlash 2 weights ONCE for all C streams, ZERO `load_kv_from_gpu_slot` DtoD copies!).
    pub fn draft_dflash2_multi_slot_greedy(
        &mut self,
        items: &[(SeqId, u32)],
        block_size: usize,
    ) -> Result<Vec<Vec<u32>>> {
        let mut descs = Vec::with_capacity(items.len());
        let mut anchors = Vec::with_capacity(items.len());
        let r = self.radix.as_ref().context("Radix KV not enabled")?;
        for &(seq_id, anchor) in items {
            let slot_gpu = r
                .slot_gpu_states
                .get(&seq_id)
                .with_context(|| format!("seq_id {seq_id} not parked"))?;
            let df_kv = slot_gpu
                .dflash_kv
                .as_ref()
                .context("DFlash 2 GPU slot KV not allocated")?;
            if df_kv.ctx_len != slot_gpu.seq_len
                || df_kv.start_pos + df_kv.num_tokens != slot_gpu.seq_len
            {
                bail!(
                    "DFlash 2 KV window desynced for seq_id {}: df_kv(ctx_len={}, start_pos={}, num_tokens={}) != slot_gpu.seq_len={}",
                    seq_id,
                    df_kv.ctx_len,
                    df_kv.start_pos,
                    df_kv.num_tokens,
                    slot_gpu.seq_len
                );
            }
            descs.push(DFlash2MsSlotDesc {
                k_buf: df_kv.k_buf.device_ptr(),
                v_buf: df_kv.v_buf.device_ptr(),
                base_pos: slot_gpu.seq_len as i32,
                start_pos: df_kv.start_pos as i32,
                num_tokens: df_kv.num_tokens as i32,
                _pad: 0,
            });
            anchors.push(anchor);
        }
        let (lm_q, lm_s) = self.dflash_target_lm_ptrs()?;
        let embed_ptr = self.weights.embed.device_ptr();
        let embed_norm_ptr = self.weights.embed_norm.device_ptr();
        let unpadded_vocab = self.cfg.text_config.unpadded_vocab_size;
        let df = self.dflash2.as_mut().context("DFlash 2 drafter not attached")?;
        df.draft_blocks_ms_greedy(
            &self.ctx, &self.stream, &self.fast_k,
            embed_ptr, embed_norm_ptr, lm_q, lm_s, unpadded_vocab,
            &descs, &anchors, block_size,
        )
    }

    /// Batched `C = 2..4` CUDA-Graphed full DFlash 2 draft directly from parked GPU slots
    /// (for sampled multi-stream Coupled Gumbel-Max CRN, ZERO `load_kv_from_gpu_slot` DtoD copies!).
    pub fn draft_dflash2_multi_slot_block(
        &mut self,
        items: &[(SeqId, u32)],
        block_size: usize,
    ) -> Result<Vec<DraftBlockOutput>> {
        let mut descs = Vec::with_capacity(items.len());
        let mut anchors = Vec::with_capacity(items.len());
        let r = self.radix.as_ref().context("Radix KV not enabled")?;
        for &(seq_id, anchor) in items {
            let slot_gpu = r
                .slot_gpu_states
                .get(&seq_id)
                .with_context(|| format!("seq_id {seq_id} not parked"))?;
            let df_kv = slot_gpu
                .dflash_kv
                .as_ref()
                .context("DFlash 2 GPU slot KV not allocated")?;
            if df_kv.ctx_len != slot_gpu.seq_len
                || df_kv.start_pos + df_kv.num_tokens != slot_gpu.seq_len
            {
                bail!(
                    "DFlash 2 KV window desynced for seq_id {}: df_kv(ctx_len={}, start_pos={}, num_tokens={}) != slot_gpu.seq_len={}",
                    seq_id,
                    df_kv.ctx_len,
                    df_kv.start_pos,
                    df_kv.num_tokens,
                    slot_gpu.seq_len
                );
            }
            descs.push(DFlash2MsSlotDesc {
                k_buf: df_kv.k_buf.device_ptr(),
                v_buf: df_kv.v_buf.device_ptr(),
                base_pos: slot_gpu.seq_len as i32,
                start_pos: df_kv.start_pos as i32,
                num_tokens: df_kv.num_tokens as i32,
                _pad: 0,
            });
            anchors.push(anchor);
        }
        let (lm_q, lm_s) = self.dflash_target_lm_ptrs()?;
        let embed_ptr = self.weights.embed.device_ptr();
        let embed_norm_ptr = self.weights.embed_norm.device_ptr();
        let unpadded_vocab = self.cfg.text_config.unpadded_vocab_size;
        let df = self.dflash2.as_mut().context("DFlash 2 drafter not attached")?;
        df.draft_blocks_ms(
            &self.ctx, &self.stream, &self.fast_k,
            embed_ptr, embed_norm_ptr, lm_q, lm_s, unpadded_vocab,
            &descs, &anchors, block_size,
        )
    }

    /// True `C = 2..=8` Multi-Stream Batched TMA Speculative Verification!
    /// Runs ALL 48 visits of dense (`Q/K/V/O/gate/rel/sinks`), `attn_res`, `controllers`, `router`,
    /// **TMA Grouped MoE (NVFP4 & MXFP8)**, and streamed 64-row LM head **ONCE across all `T = sum(B_c) <= 64`
    /// tokens** (`C = 4 × B = 8 = 32` tokens in ONE single weight read!), while executing per-stream
    /// Emit ONE complete 48-visit + LM-Head (+ optional Argmax) Multi-Stream Continuous-Batching
    /// forward pass (`1 <= t <= 32`, `C <= 8`) using zero per-stream CPU loops — 100% statically
    /// CUDA-Graphable via device-side `MsStreamDesc[8]` + `MsTokenMeta[32]`!
    #[allow(clippy::too_many_arguments)]
    fn emit_multi_stream_fast_w32(
        &self,
        stream: &CudaStream,
        t: usize,
        c_cap: usize,
        sub_tiles: usize,
        g_splits: usize,
        tap_dflash: bool,
        sample_mode: u8,
    ) -> Result<()> {
        let tc = &self.cfg.text_config;
        let h = tc.hidden_size; // 2304
        let inter = tc.intermediate_size; // 1152
        let unpadded_vocab = tc.unpadded_vocab_size;
        let eps = tc.rms_norm_eps as f32;
        let num_passes = tc.loop_config.num_passes;
        let tok_bytes_f32 = t * h * 4;
        let h_ptr = self.scratch.h.device_ptr();
        let bs_ptr = self.scratch.block_states.device_ptr();
        let d_anc_ptr = self.scratch.ancestors.device_ptr();
        let ms_streams_ptr = self.fast.ms_streams.device_ptr();
        let ms_tokens_ptr = self.fast.ms_tokens.device_ptr();
        let use_qpack_ms = {
            static MS_SCALAR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            !*MS_SCALAR.get_or_init(|| std::env::var("GENESIS_MS_SCALAR_ATTN").as_deref() == Ok("1"))
        };

        self.elem_k.embed_norm_lookup(
            stream,
            self.scratch.tok_ids.device_ptr(),
            self.weights.embed.device_ptr(),
            self.weights.embed_norm.device_ptr(),
            h_ptr,
            t,
            h,
            eps,
        )?;

        let mut num_blocks = 0usize;
        let mut visit_idx = 0usize;

        let run_visit = |layer_idx: usize,
                         v_idx: usize,
                         has_messages: bool,
                         num_blocks: &mut usize|
         -> Result<()> {
            let lw = &self.weights.layers[layer_idx];
            let (bwq, bwk, bwv, bwo) = self.attn_mats(layer_idx);
            let (
                DenseMatrix::RowFp8 { q_e4m3: wqq, row_scales: wqs, .. },
                DenseMatrix::RowFp8 { q_e4m3: wkq, row_scales: wks, .. },
                DenseMatrix::RowFp8 { q_e4m3: wvq, row_scales: wvs, .. },
                DenseMatrix::RowFp8 { q_e4m3: woq, row_scales: wos, .. },
                DenseMatrix::RowFp8 { q_e4m3: wgq, row_scales: wgs, .. },
            ) = (bwq, bwk, bwv, bwo, &lw.gate_attn)
            else {
                bail!("emit_multi_stream_fast_w32 requires RowFP8 dense matrices");
            };

            // A. AttnRes + Controllers + Norm -> unscaled FP16 (mode=3)
            let (xq_ptr, xk_ptr, xv_ptr) = if !has_messages {
                if layer_idx == 0 {
                    let AttnNormWeights::Shared(nw) = &lw.attn_norm else { unreachable!() };
                    self.fast_k.rmsnorm_multi_576_f32_to_out(
                        stream, h_ptr, [nw.device_ptr(), 0, 0],
                        [self.scratch.xq.device_ptr(), 0, 0], 3, t, h, 1, eps,
                    )?;
                    let p = self.scratch.xq.device_ptr();
                    (p, p, p)
                } else {
                    match &lw.attn_norm {
                        AttnNormWeights::Shared(nw) => {
                            self.fast_k.fused_attn_res_rmsnorm_mode(
                                stream, bs_ptr, h_ptr,
                                self.weights.attn_queries[layer_idx - 1].device_ptr(),
                                [nw.device_ptr(), 0, 0], 0,
                                [self.scratch.xq.device_ptr(), 0, 0], 0,
                                3, t, h, *num_blocks, 1, eps,
                            )?;
                            let p = self.scratch.xq.device_ptr();
                            (p, p, p)
                        }
                        AttnNormWeights::Separate { q, k, v } => {
                            self.fast_k.fused_attn_res_rmsnorm_mode(
                                stream, bs_ptr, h_ptr,
                                self.weights.attn_queries[layer_idx - 1].device_ptr(),
                                [q.device_ptr(), k.device_ptr(), v.device_ptr()], 0,
                                [self.scratch.xq.device_ptr(), self.scratch.xk, self.scratch.xv], 0,
                                3, t, h, *num_blocks, 3, eps,
                            )?;
                            (self.scratch.xq.device_ptr(), self.scratch.xk, self.scratch.xv)
                        }
                    }
                }
            } else {
                let nq = if lw.is_global { 3 } else { 1 };
                let ll = layer_idx - 6;
                let ctrl = lw.controllers.as_ref().unwrap();
                let nws = match &lw.attn_norm {
                    AttnNormWeights::Shared(nw) => { let p = nw.device_ptr(); [p, p, p] }
                    AttnNormWeights::Separate { q, k, v } => [q.device_ptr(), k.device_ptr(), v.device_ptr()],
                };
                let mg_concat_ptr = if ctrl.attn.rowfp8.is_some() { self.fast.mg_concat.device_ptr() } else { 0 };
                self.fast_k.fused_cross_pass_and_attn_res(
                    stream,
                    self.scratch.prev_block.device_ptr(), self.scratch.prev_h.device_ptr(),
                    self.weights.cross_pass_queries[ll].device_ptr(), self.scratch.msgs.device_ptr(),
                    bs_ptr, h_ptr, self.weights.attn_queries[layer_idx - 1].device_ptr(),
                    self.scratch.attn_res_out, mg_concat_ptr, t, h, *num_blocks, nq, eps,
                )?;
                let base = self.scratch.attn_res_out;
                let (hq_in, hk_in, hv_in) = if lw.is_global {
                    (base, base + tok_bytes_f32 as u64, base + (2 * tok_bytes_f32) as u64)
                } else {
                    (base, base, base)
                };
                let msg_base = self.scratch.msgs.device_ptr();
                let out_base = self.scratch.mg_tmp;
                if let (Some(ca), Some(ck), Some(cv)) = (&ctrl.attn.rowfp8, &ctrl.k.rowfp8, &ctrl.v.rowfp8) {
                    self.fast_k.mg_weight_reused_rowfp8_batch(
                        stream, [hq_in, hk_in, hv_in], msg_base,
                        self.fast.mg_concat.device_ptr(), self.fast.mg_z3.device_ptr(),
                        [ca.down_q.device_ptr(), ck.down_q.device_ptr(), cv.down_q.device_ptr()],
                        [ca.down_s.device_ptr(), ck.down_s.device_ptr(), cv.down_s.device_ptr()],
                        [ca.forget_q.device_ptr(), ck.forget_q.device_ptr(), cv.forget_q.device_ptr()],
                        [ca.forget_s.device_ptr(), ck.forget_s.device_ptr(), cv.forget_s.device_ptr()],
                        [ca.gain_q.device_ptr(), ck.gain_q.device_ptr(), cv.gain_q.device_ptr()],
                        [ca.gain_s.device_ptr(), ck.gain_s.device_ptr(), cv.gain_s.device_ptr()],
                        out_base, 0, t, 3,
                    )?;
                } else {
                    self.fast_k.message_gate_multi_fast(
                        stream, [hq_in, hk_in, hv_in], msg_base,
                        [ctrl.attn.down.device_ptr(), ctrl.k.down.device_ptr(), ctrl.v.down.device_ptr()],
                        [ctrl.attn.forget.device_ptr(), ctrl.k.forget.device_ptr(), ctrl.v.forget.device_ptr()],
                        [ctrl.attn.gain.device_ptr(), ctrl.k.gain.device_ptr(), ctrl.v.gain.device_ptr()],
                        self.fast.mg_concat.device_ptr(), self.fast.mg_z3.device_ptr(),
                        out_base, t, h, tc.loop_config.gate_rank, 3, eps,
                    )?;
                }
                self.fast_k.rmsnorm_multi_576_f32_to_out(
                    stream, out_base, nws,
                    [self.scratch.xq.device_ptr(), self.scratch.xk, self.scratch.xv],
                    3, t, h, 3, eps,
                )?;
                (self.scratch.xq.device_ptr(), self.scratch.xk, self.scratch.xv)
            };

            // B. 8-Way Fused Attention Projections (1 weight read for ALL T <= 32 tokens!)
            let (k_proj_ptr, v_proj_ptr, k_sw_ptr, v_sw_ptr) = match &lw.kv_sconv {
                KvSConvWeights::Static { k_w, v_w } => (0u64, 0u64, k_w.device_ptr(), v_w.device_ptr()),
                KvSConvWeights::Dynamic { k_proj, v_proj, k_static, v_static } => (
                    k_proj.device_ptr(), v_proj.device_ptr(), k_static.device_ptr(), v_static.device_ptr(),
                ),
            };
            let (wr_q_ptr, wr_s_ptr) = match &lw.wr_rowfp8 {
                Some((q, s, _)) => (q.device_ptr(), s.device_ptr()),
                None => (lw.wr.device_ptr(), 0u64),
            };
            self.fast_k.fused_attn_proj_rowfp8_h2_batch(
                stream, xq_ptr, xk_ptr, xv_ptr,
                wqq.device_ptr(), wqs.device_ptr(), wkq.device_ptr(), wks.device_ptr(),
                wvq.device_ptr(), wvs.device_ptr(), wgq.device_ptr(), wgs.device_ptr(),
                wr_q_ptr, wr_s_ptr, lw.sink_proj.device_ptr(), k_proj_ptr, v_proj_ptr,
                self.scratch.q, self.scratch.k_raw, self.scratch.v_raw,
                self.scratch.gate_attn, self.scratch.r, self.scratch.sinks,
                self.scratch.dyn_w, self.scratch.dyn_w_v, t,
            )?;

            // C + D. SINGLE-LAUNCH Q/R clip + K/V sconv4 + tape_{k,v} + KV append + Multi-Stream Attention!
            if let Some(g_idx) = self.visit_to_global[v_idx] {
                let gkv = &self.global_kv[g_idx];
                self.ms_k.qkvr_sconv_clip_kv_append(
                    stream,
                    self.scratch.q, lw.q_clip_scale.device_ptr(),
                    self.scratch.r, lw.rel_clip_scale.device_ptr(),
                    self.scratch.k_raw, k_sw_ptr, self.scratch.dyn_w,
                    self.scratch.v_raw, v_sw_ptr, self.scratch.dyn_w_v,
                    d_anc_ptr,
                    gkv.k_pages.device_ptr(), gkv.k_scales.device_ptr(), gkv.v_pages.device_ptr(),
                    ms_streams_ptr, ms_tokens_ptr,
                    t, v_idx, true, 0, SWA_SLOT_RING_PAGES,
                    tc.qk_l2_clip_threshold as f32, tc.rel_l2_clip_threshold as f32,
                    tc.log_scaling_alpha as f32, tc.log_scaling_n_floor as f32, eps,
                )?;
                if use_qpack_ms {
                    let ns = g_splits.max(1);
                    self.ms_k.flash_decode_qpack_global(
                        stream,
                        self.scratch.q, self.scratch.r, lw.rel_proj_t.device_ptr(), self.scratch.sinks,
                        gkv.k_pages.device_ptr(), gkv.k_scales.device_ptr(), gkv.v_pages.device_ptr(),
                        ms_streams_ptr,
                        self.scratch.splitk_m, self.scratch.splitk_l, self.scratch.splitk_o,
                        self.scratch.gate_attn,
                        if ns == 1 { self.scratch.attn_out } else { 0 },
                        t, c_cap, sub_tiles, ns, tc.rel_extent, 1.0,
                    )?;
                    if ns > 1 {
                        self.fast_k.flash_decode_splitk_reduce(
                            stream,
                            self.scratch.splitk_m, self.scratch.splitk_l, self.scratch.splitk_o,
                            self.scratch.gate_attn, self.scratch.attn_out,
                            t, 24, ns, 1.0,
                        )?;
                    }
                } else if g_splits <= 1 {
                    self.ms_k.flash_decode_short_global(
                        stream,
                        self.scratch.q, self.scratch.r, lw.rel_proj_t.device_ptr(), self.scratch.sinks,
                        gkv.k_pages.device_ptr(), gkv.k_scales.device_ptr(), gkv.v_pages.device_ptr(),
                        ms_streams_ptr, ms_tokens_ptr,
                        self.scratch.gate_attn, self.scratch.attn_out,
                        t, tc.rel_extent, 1.0,
                    )?;
                } else {
                    self.ms_k.flash_decode_splitk_global(
                        stream,
                        self.scratch.q, self.scratch.r, lw.rel_proj_t.device_ptr(), self.scratch.sinks,
                        gkv.k_pages.device_ptr(), gkv.k_scales.device_ptr(), gkv.v_pages.device_ptr(),
                        ms_streams_ptr, ms_tokens_ptr,
                        self.scratch.splitk_m, self.scratch.splitk_l, self.scratch.splitk_o,
                        t, g_splits, tc.rel_extent,
                    )?;
                    self.fast_k.flash_decode_splitk_reduce(
                        stream,
                        self.scratch.splitk_m, self.scratch.splitk_l, self.scratch.splitk_o,
                        self.scratch.gate_attn, self.scratch.attn_out,
                        t, 24, g_splits, 1.0,
                    )?;
                }
            } else {
                let s_idx = self.visit_to_swa[v_idx].unwrap();
                self.ms_k.qkvr_sconv_clip_kv_append(
                    stream,
                    self.scratch.q, lw.q_clip_scale.device_ptr(),
                    self.scratch.r, lw.rel_clip_scale.device_ptr(),
                    self.scratch.k_raw, k_sw_ptr, 0,
                    self.scratch.v_raw, v_sw_ptr, 0,
                    d_anc_ptr,
                    0, 0, 0,
                    ms_streams_ptr, ms_tokens_ptr,
                    t, v_idx, false, s_idx, SWA_SLOT_RING_PAGES,
                    tc.qk_l2_clip_threshold as f32, tc.rel_l2_clip_threshold as f32,
                    tc.log_scaling_alpha as f32, tc.log_scaling_n_floor as f32, eps,
                )?;
                if use_qpack_ms {
                    self.ms_k.flash_decode_qpack_swa(
                        stream,
                        self.scratch.q, self.scratch.r, lw.rel_proj_t.device_ptr(), self.scratch.sinks,
                        ms_streams_ptr,
                        self.scratch.splitk_m, self.scratch.splitk_l, self.scratch.splitk_o,
                        self.scratch.gate_attn, self.scratch.attn_out,
                        t, c_cap, sub_tiles, 1, s_idx, tc.sliding_window_size, SWA_SLOT_RING_PAGES,
                        tc.rel_extent, 1.0,
                    )?;
                } else {
                    self.ms_k.flash_decode_short_swa(
                        stream,
                        self.scratch.q, self.scratch.r, lw.rel_proj_t.device_ptr(), self.scratch.sinks,
                        ms_streams_ptr, ms_tokens_ptr,
                        self.scratch.gate_attn, self.scratch.attn_out,
                        t, s_idx, tc.sliding_window_size, SWA_SLOT_RING_PAGES, tc.rel_extent, 1.0,
                    )?;
                }
            }

            // E + F. FP16-TC RowFP8 Wo (1 weight read!) + SINGLE-LAUNCH Post-Attn sconv4 + Boundary + tape_a!
            self.fast_k.wo_rowfp8_h2_batch_bf16(
                stream,
                self.scratch.attn_out,
                woq.device_ptr(),
                wos.device_ptr(),
                self.scratch.wo_out,
                t,
                h,
                3072,
            )?;
            let blk_dst = if lw.is_boundary {
                let dst = bs_ptr + (*num_blocks * tok_bytes_f32) as u64;
                *num_blocks += 1;
                dst
            } else {
                0
            };
            self.ms_k.post_attn_sconv4_resid_tape(
                stream,
                self.scratch.wo_out,
                lw.attn_sconv.device_ptr(),
                d_anc_ptr,
                h_ptr,
                blk_dst,
                self.scratch.residual.device_ptr(),
                ms_streams_ptr,
                ms_tokens_ptr,
                t,
                c_cap,
                v_idx,
                h,
            )?;

            // G + H. MLP AttnRes + Controllers + Zero-Atomic RMSNorm + Router + 1,508 GB/s Union MoE + SINGLE-LAUNCH Scatter/sconv4/Tap!
            if !has_messages {
                self.fast_k.fused_attn_res_rmsnorm_mode(
                    stream, bs_ptr, self.scratch.residual.device_ptr(),
                    self.weights.mlp_queries[layer_idx].device_ptr(),
                    [lw.mlp_norm.device_ptr(), 0, 0], 0,
                    [self.scratch.xq.device_ptr(), 0, 0], 0,
                    2, t, h, *num_blocks, 1, eps,
                )?;
            } else {
                let ctrl = lw.controllers.as_ref().unwrap();
                let mg_concat_mlp = if ctrl.mlp.rowfp8.is_some() {
                    self.fast.mg_concat.device_ptr() + (3 * t * 2 * h * 2) as u64
                } else {
                    0
                };
                self.fast_k.fused_attn_res_rmsnorm(
                    stream, bs_ptr, self.scratch.residual.device_ptr(),
                    self.weights.mlp_queries[layer_idx].device_ptr(),
                    [0, 0, 0], self.scratch.attn_res_out, [0, 0, 0], mg_concat_mlp,
                    false, t, h, *num_blocks, 1, eps,
                )?;
                let mlp_msg = self.scratch.msgs.device_ptr() + (3 * tok_bytes_f32) as u64;
                if let Some(cm) = &ctrl.mlp.rowfp8 {
                    // Pass 0 for `mg_sum_sq` and run exact deterministic `rmsnorm_multi_576_f32_to_out`
                    // (0 FP32 atomics, matching single-stream W=1..16!).
                    self.fast_k.mg_weight_reused_rowfp8_batch(
                        stream, [self.scratch.attn_res_out, 0, 0], mlp_msg,
                        mg_concat_mlp, self.fast.mg_z3.device_ptr(),
                        [cm.down_q.device_ptr(), 0, 0], [cm.down_s.device_ptr(), 0, 0],
                        [cm.forget_q.device_ptr(), 0, 0], [cm.forget_s.device_ptr(), 0, 0],
                        [cm.gain_q.device_ptr(), 0, 0], [cm.gain_s.device_ptr(), 0, 0],
                        self.scratch.mg_tmp, 0, t, 1,
                    )?;
                    self.fast_k.rmsnorm_multi_576_f32_to_out(
                        stream, self.scratch.mg_tmp, [lw.mlp_norm.device_ptr(), 0, 0],
                        [self.scratch.xq.device_ptr(), 0, 0], 2, t, h, 1, eps,
                    )?;
                } else {
                    self.fast_k.message_gate_multi_fast(
                        stream, [self.scratch.attn_res_out, 0, 0], mlp_msg,
                        [ctrl.mlp.down.device_ptr(), 0, 0], [ctrl.mlp.forget.device_ptr(), 0, 0],
                        [ctrl.mlp.gain.device_ptr(), 0, 0],
                        self.fast.mg_concat.device_ptr(), self.fast.mg_z3.device_ptr(),
                        self.scratch.mg_tmp, t, h, tc.loop_config.gate_rank, 1, eps,
                    )?;
                    self.fast_k.rmsnorm_multi_576_f32_to_out(
                        stream, self.scratch.mg_tmp, [lw.mlp_norm.device_ptr(), 0, 0],
                        [self.scratch.xq.device_ptr(), 0, 0], 2, t, h, 1, eps,
                    )?;
                }
            }
            self.fast_k.moe_router_and_group_batch(
                stream, self.scratch.xq.device_ptr(), true, 0, 0, 0, 0, eps,
                lw.router_w.device_ptr(), lw.router_bias.device_ptr(),
                self.fast.router_logits.device_ptr(),
                self.scratch.topk_idx.device_ptr(), self.scratch.topk_w.device_ptr(),
                self.fast.moe_ue.device_ptr(), self.fast.moe_eo.device_ptr(),
                self.fast.moe_st.device_ptr(), self.fast.moe_ss.device_ptr(),
                self.fast.moe_t2s.device_ptr(), self.fast.moe_nu.device_ptr(),
                t, tc.route_scale as f32,
            )?;
            match &lw.experts {
                ExpertWeights::Nvfp4 { w13_q, w13_bases, w13_offs, w13_gs, w2_q, w2_bases, w2_offs, w2_gs, .. } => {
                    self.fast_k.union_nvfp4_4bit_w13_h2(
                        stream, self.scratch.xq.device_ptr(),
                        self.fast.moe_ue.device_ptr(), self.fast.moe_eo.device_ptr(),
                        self.fast.moe_st.device_ptr(), self.fast.moe_ss.device_ptr(),
                        self.fast.moe_nu.device_ptr(),
                        w13_q.device_ptr(), w13_bases.device_ptr(), w13_offs.device_ptr(), w13_gs.device_ptr(),
                        self.scratch.moe_mid, t, h, inter,
                    )?;
                    self.fast_k.union_nvfp4_4bit_w2_h2(
                        stream, self.scratch.moe_mid,
                        self.fast.moe_ue.device_ptr(), self.fast.moe_eo.device_ptr(),
                        self.fast.moe_st.device_ptr(), self.fast.moe_ss.device_ptr(),
                        self.fast.moe_nu.device_ptr(),
                        w2_q.device_ptr(), w2_bases.device_ptr(), w2_offs.device_ptr(), w2_gs.device_ptr(),
                        self.scratch.grp_f32, t, h, inter,
                    )?;
                }
                ExpertWeights::Mxfp8 { w13_q, w13_s, w2_q, w2_s, .. } => {
                    self.fast_k.union_mxfp8_w13_h2(
                        stream, self.scratch.xq.device_ptr(),
                        self.fast.moe_ue.device_ptr(), self.fast.moe_eo.device_ptr(),
                        self.fast.moe_st.device_ptr(), self.fast.moe_ss.device_ptr(),
                        self.fast.moe_nu.device_ptr(),
                        w13_q.device_ptr(), w13_s.device_ptr(),
                        self.scratch.moe_mid, t, h, inter,
                    )?;
                    self.fast_k.union_mxfp8_w2_h2(
                        stream, self.scratch.moe_mid,
                        self.fast.moe_ue.device_ptr(), self.fast.moe_eo.device_ptr(),
                        self.fast.moe_st.device_ptr(), self.fast.moe_ss.device_ptr(),
                        self.fast.moe_nu.device_ptr(),
                        w2_q.device_ptr(), w2_s.device_ptr(),
                        self.scratch.grp_f32, t, h, inter,
                    )?;
                }
            }
            let tap_slot_i32 = if tap_dflash {
                match v_idx { 4 => 0, 22 => 1, 40 => 2, _ => -1 }
            } else {
                -1
            };
            self.ms_k.moe_scatter_sconv4_resid_tap(
                stream,
                self.scratch.grp_f32,
                self.fast.moe_t2s.device_ptr(),
                self.scratch.topk_w.device_ptr(),
                lw.mlp_sconv.device_ptr(),
                d_anc_ptr,
                self.scratch.residual.device_ptr(),
                h_ptr,
                ms_streams_ptr,
                ms_tokens_ptr,
                t,
                v_idx,
                tap_slot_i32,
                h,
            )?;
            Ok(())
        };

        // Prelude (0..6), 3-Pass Core (6..18), Postlude (18..24)
        for l in 0..6 {
            run_visit(l, visit_idx, false, &mut num_blocks)?;
            visit_idx += 1;
        }
        self.ctx.memcpy_dtod_async(stream, self.scratch.pre_loop_h.device_ptr(), h_ptr, tok_bytes_f32)?;
        let pre_loop_num_blocks = num_blocks;
        for pass in 0..num_passes {
            if pass > 0 {
                let prev_blk_src = bs_ptr + ((pre_loop_num_blocks + 1) * tok_bytes_f32) as u64;
                self.fast_k.pass_reset_copy_3x(
                    stream,
                    self.scratch.prev_block.device_ptr(),
                    prev_blk_src,
                    self.scratch.prev_h.device_ptr(),
                    h_ptr,
                    self.scratch.pre_loop_h.device_ptr(),
                    t,
                )?;
                num_blocks = pre_loop_num_blocks;
            }
            for l in 6..18 {
                run_visit(l, visit_idx, pass > 0, &mut num_blocks)?;
                visit_idx += 1;
            }
        }
        for l in 18..24 {
            run_visit(l, visit_idx, false, &mut num_blocks)?;
            visit_idx += 1;
        }

        // Final Output AttnRes + RMSNorm + DFlash 2 final tap + Fast FP8/NVFP4 LM Head + optional Argmax!
        if sample_mode == 3 {
            if tap_dflash {
                self.loop_k.launch_block_attn_res_rmsnorm_bf16(
                    stream, bs_ptr, h_ptr,
                    self.weights.output_query.device_ptr(),
                    self.weights.final_norm.device_ptr(),
                    self.scratch.xq.device_ptr(),
                    t, h, num_blocks, eps,
                )?;
                self.ms_k.copy_final_dflash_tap(
                    stream,
                    self.scratch.xq.device_ptr(),
                    ms_streams_ptr,
                    ms_tokens_ptr,
                    t,
                    h,
                )?;
            }
            return Ok(());
        }
        let softcap = tc.final_logit_softcapping as f32;
        let wc = self.wide_copy.as_ref().unwrap();
        let strip_logits_ptr = wc.strip64_logits.device_ptr();
        if sample_mode == 0 && matches!(self.weights.unembed, UnembedWeights::RowFp8 { .. } | UnembedWeights::Nvfp4 { .. }) {
            let final_ar_out = if tap_dflash { self.scratch.attn_res_out } else { 0 };
            let out_mode = if matches!(self.weights.unembed, UnembedWeights::Nvfp4 { .. }) { 2 } else { 3 };
            self.fast_k.fused_attn_res_rmsnorm_mode(
                stream, bs_ptr, h_ptr,
                self.weights.output_query.device_ptr(),
                [self.weights.final_norm.device_ptr(), 0, 0],
                final_ar_out,
                [self.scratch.xq.device_ptr(), 0, 0],
                0, out_mode, t, h, num_blocks, 1, eps,
            )?;
            if tap_dflash {
                self.loop_k.launch_rmsnorm_f32_to_bf16(
                    stream, self.scratch.attn_res_out, self.weights.final_norm.device_ptr(),
                    self.scratch.mg_norm_tmp, t, h, eps,
                )?;
                self.ms_k.copy_final_dflash_tap(
                    stream, self.scratch.mg_norm_tmp, ms_streams_ptr, ms_tokens_ptr, t, h,
                )?;
            }
            let softcap = tc.final_logit_softcapping as f32;
            match &self.weights.unembed {
                UnembedWeights::RowFp8 { q_e4m3, row_scales } => {
                    self.fast_k.lm_head_rowfp8_argmax_batch(
                        stream, self.scratch.xq.device_ptr(), q_e4m3.device_ptr(), row_scales.device_ptr(),
                        softcap, strip_logits_ptr, wc.strip64_out.device_ptr(), t, unpadded_vocab, h,
                    )?;
                }
                UnembedWeights::Nvfp4 { packed_q, bases, offsets_u32, global_scale } => {
                    self.fast_k.lm_head_nvfp4_argmax_batch(
                        stream, self.scratch.xq.device_ptr(), packed_q.device_ptr(), bases.device_ptr(),
                        offsets_u32.device_ptr(), *global_scale, softcap, strip_logits_ptr, wc.strip64_out.device_ptr(),
                        t, unpadded_vocab, h,
                    )?;
                }
                _ => unreachable!(),
            }
            return Ok(());
        }
        match &self.weights.unembed {
            UnembedWeights::Nvfp4 { packed_q, bases, offsets_u32, global_scale } => {
                let final_ar_out = if tap_dflash { self.scratch.attn_res_out } else { 0 };
                self.fast_k.fused_attn_res_rmsnorm_mode(
                    stream,
                    bs_ptr,
                    h_ptr,
                    self.weights.output_query.device_ptr(),
                    [self.weights.final_norm.device_ptr(), 0, 0],
                    final_ar_out,
                    [self.scratch.xq.device_ptr(), 0, 0],
                    0,
                    2, // __half * 1/64 for SM120a NVFP4 Tensor Core LM head!
                    t,
                    h,
                    num_blocks,
                    1,
                    eps,
                )?;
                if tap_dflash {
                    self.loop_k.launch_rmsnorm_f32_to_bf16(
                        stream,
                        self.scratch.attn_res_out,
                        self.weights.final_norm.device_ptr(),
                        self.scratch.mg_norm_tmp,
                        t,
                        h,
                        eps,
                    )?;
                    self.ms_k.copy_final_dflash_tap(
                        stream,
                        self.scratch.mg_norm_tmp,
                        ms_streams_ptr,
                        ms_tokens_ptr,
                        t,
                        h,
                    )?;
                }
                self.fast_k.lm_head_nvfp4_h2_batch(
                    stream,
                    self.scratch.xq.device_ptr(),
                    packed_q.device_ptr(),
                    bases.device_ptr(),
                    offsets_u32.device_ptr(),
                    *global_scale,
                    softcap,
                    strip_logits_ptr,
                    t,
                    unpadded_vocab,
                    h,
                )?;
            }
            UnembedWeights::RowFp8 { q_e4m3, row_scales } => {
                self.loop_k.launch_block_attn_res_rmsnorm_bf16(
                    stream, bs_ptr, h_ptr,
                    self.weights.output_query.device_ptr(),
                    self.weights.final_norm.device_ptr(),
                    self.scratch.xq.device_ptr(),
                    t, h, num_blocks, eps,
                )?;
                if tap_dflash {
                    self.ms_k.copy_final_dflash_tap(
                        stream,
                        self.scratch.xq.device_ptr(),
                        ms_streams_ptr,
                        ms_tokens_ptr,
                        t,
                        h,
                    )?;
                }
                self.dflash_k.lm_head_rowfp8_strip64_bf16(
                    stream,
                    self.scratch.xq.device_ptr(),
                    q_e4m3.device_ptr(),
                    row_scales.device_ptr(),
                    softcap,
                    strip_logits_ptr,
                    t,
                    unpadded_vocab,
                    h,
                )?;
            }
            _ => {
                self.loop_k.launch_block_attn_res_rmsnorm_bf16(
                    stream, bs_ptr, h_ptr,
                    self.weights.output_query.device_ptr(),
                    self.weights.final_norm.device_ptr(),
                    self.scratch.xq.device_ptr(),
                    t, h, num_blocks, eps,
                )?;
                if tap_dflash {
                    self.ms_k.copy_final_dflash_tap(
                        stream,
                        self.scratch.xq.device_ptr(),
                        ms_streams_ptr,
                        ms_tokens_ptr,
                        t,
                        h,
                    )?;
                }
                self.lm_head_f32_softcap(stream, self.scratch.xq.device_ptr(), strip_logits_ptr, t)?;
            }
        }
        if sample_mode == 0 {
            self.dflash_k.batch_argmax(
                stream,
                strip_logits_ptr,
                wc.strip64_pv.device_ptr(),
                wc.strip64_pi.device_ptr(),
                wc.strip64_out.device_ptr(),
                t,
                unpadded_vocab,
            )?;
        } else if sample_mode == 1 {
            self.dflash_k.batch_gumbel_topp_fast_ms(
                stream,
                strip_logits_ptr,
                self.fast.sample_part_max.device_ptr(),
                self.fast.sample_part_arg.device_ptr(),
                self.fast.sample_part_z.device_ptr(),
                self.fast.sample_part_cm.device_ptr(),
                self.fast.sample_row_cnt.device_ptr(),
                self.fast.sample_cand_l.device_ptr(),
                self.fast.sample_cand_id.device_ptr(),
                self.scratch.pos_ids.device_ptr(),
                self.fast.ms_scfg.device_ptr(),
                self.fast.ms_stream_ids.device_ptr(),
                wc.strip64_out.device_ptr(),
                t,
                unpadded_vocab,
            )?;
        } else {
            self.dflash_k.batch_leviathan_topp_fast_ms(
                stream,
                strip_logits_ptr,
                self.fast.sample_part_max.device_ptr(),
                self.fast.sample_part_arg.device_ptr(),
                self.fast.sample_part_z.device_ptr(),
                self.fast.sample_part_cm.device_ptr(),
                self.fast.sample_row_cnt.device_ptr(),
                self.fast.sample_cand_l.device_ptr(),
                self.fast.sample_cand_id.device_ptr(),
                self.scratch.pos_ids.device_ptr(),
                self.fast.ms_scfg.device_ptr(),
                self.fast.ms_stream_ids.device_ptr(),
                self.fast.leviathan_descs.device_ptr(),
                wc.strip64_out.device_ptr(),
                t,
                unpadded_vocab,
            )?;
        }
        Ok(())
    }

    /// Emit ONE complete 48-visit + Stripped LM-Head + 2-Stage Sampler Multi-Stream TMA forward pass
    /// (`1 <= t <= 128`, `C <= 32`) using ZERO per-stream CPU loops — 100% statically CUDA-Graphable
    /// via device-side `MsStreamDesc[32]` + `MsTokenMeta[128]`!
    /// Uses TMA FP8 Dense (967 TFLOP/s) + TMA Grouped MoE (1,934 TFLOP/s NVFP4 / 967 TFLOP/s MXFP8)
    /// to saturate Blackwell Tensor Cores at `C = 8 / 16 / 32` (`T = 33..128`).
    #[allow(clippy::too_many_arguments)]
    fn emit_multi_stream_tma_fast(
        &self,
        stream: &CudaStream,
        t: usize,
        c_cap: usize,
        sub_tiles: usize,
        g_splits: usize,
        tap_dflash: bool,
        sample_mode: u8,
        profile: bool,
    ) -> Result<()> {
        let tc = &self.cfg.text_config;
        let h = tc.hidden_size; // 2304
        let inter = tc.intermediate_size; // 1152
        let unpadded_vocab = tc.unpadded_vocab_size;
        let eps = tc.rms_norm_eps as f32;
        let num_passes = tc.loop_config.num_passes;
        let tok_bytes_f32 = t * h * 4;
        let h_ptr = self.scratch.h.device_ptr();
        let bs_ptr = self.scratch.block_states.device_ptr();
        let d_anc_ptr = self.scratch.ancestors.device_ptr();
        let ms_streams_ptr = self.fast.ms_streams.device_ptr();
        let ms_tokens_ptr = self.fast.ms_tokens.device_ptr();
        let use_qpack_ms = {
            static MS_SCALAR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            !*MS_SCALAR.get_or_init(|| std::env::var("GENESIS_MS_SCALAR_ATTN").as_deref() == Ok("1"))
        };
        let use_fused_rowfp8 = t <= 512
            && matches!(
                self.attn_mats(0),
                (
                    DenseMatrix::RowFp8 { .. },
                    DenseMatrix::RowFp8 { .. },
                    DenseMatrix::RowFp8 { .. },
                    DenseMatrix::RowFp8 { .. },
                )
            )
            && self.weights.layers[0].wr_rowfp8.is_some();
        let use_small_m_mxfp8 = use_fused_rowfp8 && t >= 64 && self.scratch.max_chunk >= 3 * t;
        let attn_norm_mode: i32 = if use_small_m_mxfp8 { 0 } else { 3 };
        let use_f16_msgs = !use_fused_rowfp8 && t > 16 && tc.loop_config.gate_rank == 64;
        let msg_stride = t * h * if use_f16_msgs { 2 } else { 4 };
        let msg_bytes_needed = 4 * msg_stride;
        if msg_bytes_needed > self.scratch.msgs.byte_len() {
            bail!(
                "emit_multi_stream_tma_fast msgs buffer overflow: need {msg_bytes_needed} B for t={t} (f16={use_f16_msgs}), cap={} B",
                self.scratch.msgs.byte_len()
            );
        }

        // Optional 1-shot GPU timer (zero overhead when `profile == false` during graph capture)
        let mut t_ar_ctrl = 0.0f64;
        let mut t_dense_qkv = 0.0f64;
        let mut t_attn = 0.0f64;
        let mut t_wo_post = 0.0f64;
        let mut t_mlp_prep = 0.0f64;
        let mut t_moe = 0.0f64;
        let mut t_post_mlp = 0.0f64;
        let mut t_lm_head = 0.0f64;
        let mut t_sampler = 0.0f64;
        let mark = || -> Result<Instant> {
            if profile {
                stream.synchronize()?;
            }
            Ok(Instant::now())
        };
        let accum = |acc: &mut f64, t0: Instant| -> Result<()> {
            if profile {
                stream.synchronize()?;
                *acc += t0.elapsed().as_secs_f64() * 1000.0;
            }
            Ok(())
        };

        self.elem_k.embed_norm_lookup(
            stream,
            self.scratch.tok_ids.device_ptr(),
            self.weights.embed.device_ptr(),
            self.weights.embed_norm.device_ptr(),
            h_ptr,
            t,
            h,
            eps,
        )?;

        let mut num_blocks = 0usize;
        let mut visit_idx = 0usize;

        let mut run_visit = |layer_idx: usize,
                             v_idx: usize,
                             has_messages: bool,
                             num_blocks: &mut usize|
         -> Result<()> {
            let lw = &self.weights.layers[layer_idx];
            let (bwq, bwk, bwv, bwo) = self.attn_mats(layer_idx);

            // A. AttnRes + Controllers + RMSNorm
            let ts0 = mark()?;
            let (xq_ptr, xk_ptr, xv_ptr) = if use_fused_rowfp8 {
                if !has_messages {
                    if layer_idx == 0 {
                        let AttnNormWeights::Shared(nw) = &lw.attn_norm else { unreachable!() };
                        self.fast_k.rmsnorm_multi_576_f32_to_out(
                            stream, h_ptr, [nw.device_ptr(), 0, 0],
                            [self.scratch.xq.device_ptr(), 0, 0], attn_norm_mode, t, h, 1, eps,
                        )?;
                        let p = self.scratch.xq.device_ptr();
                        (p, p, p)
                    } else {
                        match &lw.attn_norm {
                            AttnNormWeights::Shared(nw) => {
                                self.fast_k.fused_attn_res_rmsnorm_mode(
                                    stream, bs_ptr, h_ptr,
                                    self.weights.attn_queries[layer_idx - 1].device_ptr(),
                                    [nw.device_ptr(), 0, 0], 0,
                                    [self.scratch.xq.device_ptr(), 0, 0], 0,
                                    attn_norm_mode, t, h, *num_blocks, 1, eps,
                                )?;
                                let p = self.scratch.xq.device_ptr();
                                (p, p, p)
                            }
                            AttnNormWeights::Separate { q, k, v } => {
                                self.fast_k.fused_attn_res_rmsnorm_mode(
                                    stream, bs_ptr, h_ptr,
                                    self.weights.attn_queries[layer_idx - 1].device_ptr(),
                                    [q.device_ptr(), k.device_ptr(), v.device_ptr()], 0,
                                    [self.scratch.xq.device_ptr(), self.scratch.xk, self.scratch.xv], 0,
                                    attn_norm_mode, t, h, *num_blocks, 3, eps,
                                )?;
                                (self.scratch.xq.device_ptr(), self.scratch.xk, self.scratch.xv)
                            }
                        }
                    }
                } else {
                    let nq = if lw.is_global { 3 } else { 1 };
                    let ll = layer_idx - 6;
                    let ctrl = lw.controllers.as_ref().unwrap();
                    let nws = match &lw.attn_norm {
                        AttnNormWeights::Shared(nw) => { let p = nw.device_ptr(); [p, p, p] }
                        AttnNormWeights::Separate { q, k, v } => [q.device_ptr(), k.device_ptr(), v.device_ptr()],
                    };
                    let mg_concat_ptr = if ctrl.attn.rowfp8.is_some() { self.fast.mg_concat.device_ptr() } else { 0 };
                    self.fast_k.fused_cross_pass_and_attn_res(
                        stream,
                        self.scratch.prev_block.device_ptr(), self.scratch.prev_h.device_ptr(),
                        self.weights.cross_pass_queries[ll].device_ptr(), self.scratch.msgs.device_ptr(),
                        bs_ptr, h_ptr, self.weights.attn_queries[layer_idx - 1].device_ptr(),
                        self.scratch.attn_res_out, mg_concat_ptr, t, h, *num_blocks, nq, eps,
                    )?;
                    let base = self.scratch.attn_res_out;
                    let (hq_in, hk_in, hv_in) = if lw.is_global {
                        (base, base + tok_bytes_f32 as u64, base + (2 * tok_bytes_f32) as u64)
                    } else {
                        (base, base, base)
                    };
                    let msg_base = self.scratch.msgs.device_ptr();
                    let out_base = self.scratch.mg_tmp_prefill;
                    if let (Some(ca), Some(ck), Some(cv)) = (&ctrl.attn.rowfp8, &ctrl.k.rowfp8, &ctrl.v.rowfp8) {
                        self.fast_k.mg_weight_reused_rowfp8_batch(
                            stream, [hq_in, hk_in, hv_in], msg_base,
                            self.fast.mg_concat.device_ptr(), self.fast.mg_z3.device_ptr(),
                            [ca.down_q.device_ptr(), ck.down_q.device_ptr(), cv.down_q.device_ptr()],
                            [ca.down_s.device_ptr(), ck.down_s.device_ptr(), cv.down_s.device_ptr()],
                            [ca.forget_q.device_ptr(), ck.forget_q.device_ptr(), cv.forget_q.device_ptr()],
                            [ca.forget_s.device_ptr(), ck.forget_s.device_ptr(), cv.forget_s.device_ptr()],
                            [ca.gain_q.device_ptr(), ck.gain_q.device_ptr(), cv.gain_q.device_ptr()],
                            [ca.gain_s.device_ptr(), ck.gain_s.device_ptr(), cv.gain_s.device_ptr()],
                            out_base, 0, t, 3,
                        )?;
                    } else {
                        self.fast_k.message_gate_multi_fast(
                            stream, [hq_in, hk_in, hv_in], msg_base,
                            [ctrl.attn.down.device_ptr(), ctrl.k.down.device_ptr(), ctrl.v.down.device_ptr()],
                            [ctrl.attn.forget.device_ptr(), ctrl.k.forget.device_ptr(), ctrl.v.forget.device_ptr()],
                            [ctrl.attn.gain.device_ptr(), ctrl.k.gain.device_ptr(), ctrl.v.gain.device_ptr()],
                            self.fast.mg_concat.device_ptr(), self.fast.mg_z3.device_ptr(),
                            out_base, t, h, tc.loop_config.gate_rank, 3, eps,
                        )?;
                    }
                    self.fast_k.rmsnorm_multi_576_f32_to_out(
                        stream, out_base, nws,
                        [self.scratch.xq.device_ptr(), self.scratch.xk, self.scratch.xv],
                        attn_norm_mode, t, h, 3, eps,
                    )?;
                    (self.scratch.xq.device_ptr(), self.scratch.xk, self.scratch.xv)
                }
            } else if !has_messages && layer_idx > 0 && !lw.is_global {
                let nw = match &lw.attn_norm {
                    AttnNormWeights::Shared(nw) => nw.device_ptr(),
                    AttnNormWeights::Separate { q, .. } => q.device_ptr(),
                };
                self.loop_k.launch_block_attn_res_rmsnorm_bf16(
                    stream,
                    bs_ptr,
                    h_ptr,
                    self.weights.attn_queries[layer_idx - 1].device_ptr(),
                    nw,
                    self.scratch.xq.device_ptr(),
                    t,
                    h,
                    *num_blocks,
                    eps,
                )?;
                let p = self.scratch.xq.device_ptr();
                (p, p, p)
            } else {
                let use_f16_ar = has_messages && t > 16 && tc.loop_config.gate_rank == 64;
                let ar_stride = if use_f16_ar { t * h * 2 } else { tok_bytes_f32 };
                let (hq_ptr, hk_ptr, hv_ptr) = if layer_idx == 0 {
                    (h_ptr, h_ptr, h_ptr)
                } else {
                    let nq = if lw.is_global { 3 } else { 1 };
                    if use_f16_ar {
                        self.loop_k.launch_block_attn_res_f16(
                            stream,
                            bs_ptr,
                            h_ptr,
                            self.weights.attn_queries[layer_idx - 1].device_ptr(),
                            self.scratch.attn_res_out,
                            t,
                            h,
                            *num_blocks,
                            nq,
                            eps,
                        )?;
                    } else {
                        self.loop_k.launch_block_attn_res(
                            stream,
                            bs_ptr,
                            h_ptr,
                            self.weights.attn_queries[layer_idx - 1].device_ptr(),
                            self.scratch.attn_res_out,
                            t,
                            h,
                            *num_blocks,
                            nq,
                            eps,
                        )?;
                    }
                    let base = self.scratch.attn_res_out;
                    if lw.is_global {
                        (base, base + ar_stride as u64, base + (2 * ar_stride) as u64)
                    } else {
                        (base, base, base)
                    }
                };
                if has_messages {
                    let ctrl = lw.controllers.as_ref().unwrap();
                    let msg_base = self.scratch.msgs.device_ptr();
                    let (nq_w, nk_w, nv_w) = match &lw.attn_norm {
                        AttnNormWeights::Shared(nw) => (nw.device_ptr(), nw.device_ptr(), nw.device_ptr()),
                        AttnNormWeights::Separate { q, k, v } => (q.device_ptr(), k.device_ptr(), v.device_ptr()),
                    };
                    self.run_message_gate_qkv_rmsnorm_prefill_on(
                        stream,
                        hq_ptr,
                        hk_ptr,
                        hv_ptr,
                        msg_base,
                        msg_stride,
                        ctrl,
                        nq_w,
                        nk_w,
                        nv_w,
                        self.scratch.xq.device_ptr(),
                        self.scratch.xk,
                        self.scratch.xv,
                        t,
                        h,
                        tc.loop_config.gate_rank,
                        eps,
                        use_f16_ar,
                    )?;
                    (self.scratch.xq.device_ptr(), self.scratch.xk, self.scratch.xv)
                } else {
                    match &lw.attn_norm {
                        AttnNormWeights::Shared(nw) => {
                            self.loop_k.launch_rmsnorm_f32_to_bf16(
                                stream,
                                hq_ptr,
                                nw.device_ptr(),
                                self.scratch.xq.device_ptr(),
                                t,
                                h,
                                eps,
                            )?;
                            let p = self.scratch.xq.device_ptr();
                            (p, p, p)
                        }
                        AttnNormWeights::Separate { q, k, v } => {
                            self.loop_k.launch_rmsnorm_f32_to_bf16(
                                stream,
                                hq_ptr,
                                q.device_ptr(),
                                self.scratch.xq.device_ptr(),
                                t,
                                h,
                                eps,
                            )?;
                            self.loop_k.launch_rmsnorm_f32_to_bf16(
                                stream,
                                hk_ptr,
                                k.device_ptr(),
                                self.scratch.xk,
                                t,
                                h,
                                eps,
                            )?;
                            self.loop_k.launch_rmsnorm_f32_to_bf16(
                                stream,
                                hv_ptr,
                                v.device_ptr(),
                                self.scratch.xv,
                                t,
                                h,
                                eps,
                            )?;
                            (self.scratch.xq.device_ptr(), self.scratch.xk, self.scratch.xv)
                        }
                    }
                }
            };

            accum(&mut t_ar_ctrl, ts0)?;
            let ts1 = mark()?;
            // B. High-Occupancy 8-Way Fused RowFP8 Attention Projections (279 x ceil(T/32) CTAs, L2-resident weights!)
            let (k_sw_ptr, v_sw_ptr) = if use_fused_rowfp8 {
                let (
                    DenseMatrix::RowFp8 { q_e4m3: wqq, row_scales: wqs, .. },
                    DenseMatrix::RowFp8 { q_e4m3: wkq, row_scales: wks, .. },
                    DenseMatrix::RowFp8 { q_e4m3: wvq, row_scales: wvs, .. },
                    DenseMatrix::RowFp8 { q_e4m3: wgq, row_scales: wgs, .. },
                ) = (bwq, bwk, bwv, &lw.gate_attn)
                else {
                    unreachable!()
                };
                let (k_proj_ptr, v_proj_ptr, ks_p, vs_p) = match &lw.kv_sconv {
                    KvSConvWeights::Static { k_w, v_w } => (0u64, 0u64, k_w.device_ptr(), v_w.device_ptr()),
                    KvSConvWeights::Dynamic { k_proj, v_proj, k_static, v_static } => (
                        k_proj.device_ptr(), v_proj.device_ptr(), k_static.device_ptr(), v_static.device_ptr(),
                    ),
                };
                let (wr_q_ptr, wr_s_ptr) = match &lw.wr_rowfp8 {
                    Some((q, s, _)) => (q.device_ptr(), s.device_ptr()),
                    None => (lw.wr.device_ptr(), 0u64),
                };
                if use_small_m_mxfp8 {
                    let aq_q = self.scratch.dense_aq;
                    let aq_s = self.scratch.dense_as;
                    self.dense_tma_k.quantize_bf16_to_mxfp8_fast(stream, xq_ptr, aq_q, aq_s, t, h)?;
                    let (ak_q, ak_s, av_q, av_s) = if xk_ptr == xq_ptr && xv_ptr == xq_ptr {
                        (aq_q, aq_s, aq_q, aq_s)
                    } else {
                        let q_stride = (t * h) as u64;
                        let s_stride = (t * (h / 32)) as u64;
                        let akq = aq_q + q_stride;
                        let aks = aq_s + s_stride;
                        let avq = aq_q + 2 * q_stride;
                        let avs = aq_s + 2 * s_stride;
                        self.dense_tma_k.quantize_bf16_to_mxfp8_fast(stream, xk_ptr, akq, aks, t, h)?;
                        self.dense_tma_k.quantize_bf16_to_mxfp8_fast(stream, xv_ptr, avq, avs, t, h)?;
                        (akq, aks, avq, avs)
                    };
                    self.dense_tma_k.fused_attn_proj_mxfp8_small_m(
                        stream,
                        aq_q, aq_s, ak_q, ak_s, av_q, av_s,
                        xq_ptr, xk_ptr, xv_ptr,
                        wqq.device_ptr(), wqs.device_ptr(), wkq.device_ptr(), wks.device_ptr(),
                        wvq.device_ptr(), wvs.device_ptr(), wgq.device_ptr(), wgs.device_ptr(),
                        wr_q_ptr, wr_s_ptr, lw.sink_proj.device_ptr(), k_proj_ptr, v_proj_ptr,
                        self.scratch.q, self.scratch.k_raw, self.scratch.v_raw,
                        self.scratch.gate_attn, self.scratch.r, self.scratch.sinks,
                        self.scratch.dyn_w, self.scratch.dyn_w_v, t,
                    )?;
                } else {
                    self.fast_k.fused_attn_proj_rowfp8_h2_batch(
                        stream, xq_ptr, xk_ptr, xv_ptr,
                        wqq.device_ptr(), wqs.device_ptr(), wkq.device_ptr(), wks.device_ptr(),
                        wvq.device_ptr(), wvs.device_ptr(), wgq.device_ptr(), wgs.device_ptr(),
                        wr_q_ptr, wr_s_ptr, lw.sink_proj.device_ptr(), k_proj_ptr, v_proj_ptr,
                        self.scratch.q, self.scratch.k_raw, self.scratch.v_raw,
                        self.scratch.gate_attn, self.scratch.r, self.scratch.sinks,
                        self.scratch.dyn_w, self.scratch.dyn_w_v, t,
                    )?;
                }
                (ks_p, vs_p)
            } else {
                let use_tma_fp8 = t > 16 && matches!(bwq, DenseMatrix::RowFp8 { .. } | DenseMatrix::Mxfp8 { .. });
                if use_tma_fp8 {
                    self.dense_quantize_a(stream, xq_ptr, t, h)?;
                    self.dense_proj_prequant_bf16(stream, xq_ptr, bwq, self.scratch.q, t, 3072, h)?;
                    self.dense_proj_prequant_bf16(stream, xq_ptr, &lw.gate_attn, self.scratch.gate_attn, t, 3072, h)?;
                    self.dense_k.matmul_bf16(stream, xq_ptr, lw.wr.device_ptr(), self.scratch.r, t, 384, h)?;
                    if xk_ptr == xq_ptr && xv_ptr == xq_ptr {
                        self.dense_proj_prequant_bf16(stream, xk_ptr, bwk, self.scratch.k_raw, t, 1024, h)?;
                        self.dense_proj_prequant_bf16(stream, xv_ptr, bwv, self.scratch.v_raw, t, 1024, h)?;
                    } else {
                        self.dense_proj_bf16(stream, xk_ptr, bwk, self.scratch.k_raw, t, 1024, h)?;
                        self.dense_proj_bf16(stream, xv_ptr, bwv, self.scratch.v_raw, t, 1024, h)?;
                    }
                } else {
                    self.dense_proj_bf16(stream, xq_ptr, bwq, self.scratch.q, t, 3072, h)?;
                    self.dense_proj_bf16(stream, xq_ptr, &lw.gate_attn, self.scratch.gate_attn, t, 3072, h)?;
                    self.dense_k.matmul_bf16(stream, xq_ptr, lw.wr.device_ptr(), self.scratch.r, t, 384, h)?;
                    self.dense_proj_bf16(stream, xk_ptr, bwk, self.scratch.k_raw, t, 1024, h)?;
                    self.dense_proj_bf16(stream, xv_ptr, bwv, self.scratch.v_raw, t, 1024, h)?;
                }
                self.dense_k.matmul_bf16_to_f32(stream, xq_ptr, lw.sink_proj.device_ptr(), self.scratch.sinks, t, 24, h)?;
                match &lw.kv_sconv {
                    KvSConvWeights::Static { k_w, v_w } => (k_w.device_ptr(), v_w.device_ptr()),
                    KvSConvWeights::Dynamic { k_proj, v_proj, k_static, v_static } => {
                        self.dense_k.matmul_bf16_to_f32(stream, xk_ptr, k_proj.device_ptr(), self.scratch.dyn_w, t, 32, h)?;
                        self.dense_k.matmul_bf16_to_f32(stream, xv_ptr, v_proj.device_ptr(), self.scratch.dyn_w_v, t, 32, h)?;
                        (k_static.device_ptr(), v_static.device_ptr())
                    }
                }
            };

            accum(&mut t_dense_qkv, ts1)?;
            let ts2 = mark()?;
            // C + D. SINGLE-LAUNCH Q/R clip + K/V sconv4 + tape_{k,v} + KV append + Multi-Stream Attention!
            let attn_gate_ptr = if use_fused_rowfp8 && !use_small_m_mxfp8 { self.scratch.gate_attn } else { 0u64 };
            let attn_h16_scale = if use_fused_rowfp8 && !use_small_m_mxfp8 { 1.0f32 } else { 0.0f32 };
            if let Some(g_idx) = self.visit_to_global[v_idx] {
                let gkv = &self.global_kv[g_idx];
                self.ms_k.qkvr_sconv_clip_kv_append(
                    stream,
                    self.scratch.q, lw.q_clip_scale.device_ptr(),
                    self.scratch.r, lw.rel_clip_scale.device_ptr(),
                    self.scratch.k_raw, k_sw_ptr, self.scratch.dyn_w,
                    self.scratch.v_raw, v_sw_ptr, self.scratch.dyn_w_v,
                    d_anc_ptr,
                    gkv.k_pages.device_ptr(), gkv.k_scales.device_ptr(), gkv.v_pages.device_ptr(),
                    ms_streams_ptr, ms_tokens_ptr,
                    t, v_idx, true, 0, SWA_SLOT_RING_PAGES,
                    tc.qk_l2_clip_threshold as f32, tc.rel_l2_clip_threshold as f32,
                    tc.log_scaling_alpha as f32, tc.log_scaling_n_floor as f32, eps,
                )?;
                if use_qpack_ms {
                    let ns = g_splits.max(1);
                    self.ms_k.flash_decode_qpack_global(
                        stream,
                        self.scratch.q, self.scratch.r, lw.rel_proj_t.device_ptr(), self.scratch.sinks,
                        gkv.k_pages.device_ptr(), gkv.k_scales.device_ptr(), gkv.v_pages.device_ptr(),
                        ms_streams_ptr,
                        self.scratch.splitk_m, self.scratch.splitk_l, self.scratch.splitk_o,
                        attn_gate_ptr,
                        if ns == 1 { self.scratch.attn_out } else { 0 },
                        t, c_cap, sub_tiles, ns, tc.rel_extent, attn_h16_scale,
                    )?;
                    if ns > 1 {
                        self.fast_k.flash_decode_splitk_reduce(
                            stream,
                            self.scratch.splitk_m, self.scratch.splitk_l, self.scratch.splitk_o,
                            attn_gate_ptr, self.scratch.attn_out,
                            t, 24, ns, attn_h16_scale,
                        )?;
                    }
                } else if g_splits <= 1 {
                    self.ms_k.flash_decode_short_global(
                        stream,
                        self.scratch.q, self.scratch.r, lw.rel_proj_t.device_ptr(), self.scratch.sinks,
                        gkv.k_pages.device_ptr(), gkv.k_scales.device_ptr(), gkv.v_pages.device_ptr(),
                        ms_streams_ptr, ms_tokens_ptr,
                        attn_gate_ptr, self.scratch.attn_out,
                        t, tc.rel_extent, attn_h16_scale,
                    )?;
                } else {
                    self.ms_k.flash_decode_splitk_global(
                        stream,
                        self.scratch.q, self.scratch.r, lw.rel_proj_t.device_ptr(), self.scratch.sinks,
                        gkv.k_pages.device_ptr(), gkv.k_scales.device_ptr(), gkv.v_pages.device_ptr(),
                        ms_streams_ptr, ms_tokens_ptr,
                        self.scratch.splitk_m, self.scratch.splitk_l, self.scratch.splitk_o,
                        t, g_splits, tc.rel_extent,
                    )?;
                    self.fast_k.flash_decode_splitk_reduce(
                        stream,
                        self.scratch.splitk_m, self.scratch.splitk_l, self.scratch.splitk_o,
                        attn_gate_ptr, self.scratch.attn_out,
                        t, 24, g_splits, attn_h16_scale,
                    )?;
                }
            } else {
                let s_idx = self.visit_to_swa[v_idx].unwrap();
                self.ms_k.qkvr_sconv_clip_kv_append(
                    stream,
                    self.scratch.q, lw.q_clip_scale.device_ptr(),
                    self.scratch.r, lw.rel_clip_scale.device_ptr(),
                    self.scratch.k_raw, k_sw_ptr, 0,
                    self.scratch.v_raw, v_sw_ptr, 0,
                    d_anc_ptr,
                    0, 0, 0,
                    ms_streams_ptr, ms_tokens_ptr,
                    t, v_idx, false, s_idx, SWA_SLOT_RING_PAGES,
                    tc.qk_l2_clip_threshold as f32, tc.rel_l2_clip_threshold as f32,
                    tc.log_scaling_alpha as f32, tc.log_scaling_n_floor as f32, eps,
                )?;
                if use_qpack_ms {
                    self.ms_k.flash_decode_qpack_swa(
                        stream,
                        self.scratch.q, self.scratch.r, lw.rel_proj_t.device_ptr(), self.scratch.sinks,
                        ms_streams_ptr,
                        self.scratch.splitk_m, self.scratch.splitk_l, self.scratch.splitk_o,
                        attn_gate_ptr, self.scratch.attn_out,
                        t, c_cap, sub_tiles, 1, s_idx, tc.sliding_window_size, SWA_SLOT_RING_PAGES,
                        tc.rel_extent, attn_h16_scale,
                    )?;
                } else {
                    self.ms_k.flash_decode_short_swa(
                        stream,
                        self.scratch.q, self.scratch.r, lw.rel_proj_t.device_ptr(), self.scratch.sinks,
                        ms_streams_ptr, ms_tokens_ptr,
                        attn_gate_ptr, self.scratch.attn_out,
                        t, s_idx, tc.sliding_window_size, SWA_SLOT_RING_PAGES, tc.rel_extent, attn_h16_scale,
                    )?;
                }
            }

            accum(&mut t_attn, ts2)?;
            let ts3 = mark()?;
            // E + F. High-Occupancy MXFP8/FP16-TC RowFP8 Wo + Stream-Parallel Post-Attn sconv4 + Boundary + tape_a!
            if use_small_m_mxfp8 {
                let DenseMatrix::RowFp8 { q_e4m3: woq, row_scales: wos, .. } = bwo else { unreachable!() };
                self.dense_tma_k.gated_attn_mul_quantize_mxfp8(
                    stream, self.scratch.attn_out, self.scratch.gate_attn,
                    self.scratch.dense_aq, self.scratch.dense_as, t, 3072,
                )?;
                self.dense_tma_k.dense_small_m_rowfp8_bf16(
                    stream,
                    self.scratch.dense_aq,
                    self.scratch.dense_as,
                    woq.device_ptr(),
                    wos.device_ptr(),
                    self.scratch.wo_out,
                    t,
                    h,
                    3072,
                )?;
            } else if use_fused_rowfp8 {
                let DenseMatrix::RowFp8 { q_e4m3: woq, row_scales: wos, .. } = bwo else { unreachable!() };
                self.fast_k.wo_rowfp8_h2_batch_bf16(
                    stream,
                    self.scratch.attn_out,
                    woq.device_ptr(),
                    wos.device_ptr(),
                    self.scratch.wo_out,
                    t,
                    h,
                    3072,
                )?;
            } else {
                let use_tma_wo = t > 16 && matches!(bwo, DenseMatrix::RowFp8 { .. } | DenseMatrix::Mxfp8 { .. });
                if use_tma_wo {
                    self.dense_tma_k.gated_attn_mul_quantize_mxfp8(
                        stream, self.scratch.attn_out, self.scratch.gate_attn,
                        self.scratch.dense_aq, self.scratch.dense_as, t, 3072,
                    )?;
                    self.dense_proj_prequant_bf16(stream, self.scratch.attn_out, bwo, self.scratch.wo_out, t, h, 3072)?;
                } else {
                    self.elem_k.gated_attn_mul_bf16(stream, self.scratch.attn_out, self.scratch.gate_attn, self.scratch.attn_out, t * 3072)?;
                    self.dense_proj_bf16(stream, self.scratch.attn_out, bwo, self.scratch.wo_out, t, h, 3072)?;
                }
            }
            let blk_dst = if lw.is_boundary {
                let dst = bs_ptr + (*num_blocks * tok_bytes_f32) as u64;
                *num_blocks += 1;
                dst
            } else {
                0
            };
            self.ms_k.post_attn_sconv4_resid_tape(
                stream,
                self.scratch.wo_out,
                lw.attn_sconv.device_ptr(),
                d_anc_ptr,
                h_ptr,
                blk_dst,
                self.scratch.residual.device_ptr(),
                ms_streams_ptr,
                ms_tokens_ptr,
                t,
                c_cap,
                v_idx,
                h,
            )?;

            accum(&mut t_wo_post, ts3)?;
            let ts4 = mark()?;
            // G + H. MLP AttnRes + Controllers + Router + TMA Grouped MoE + Stream-Parallel post_mlp_sconv4_resid_tap!
            if use_fused_rowfp8 {
                if !has_messages {
                    self.fast_k.fused_attn_res_rmsnorm_mode(
                        stream, bs_ptr, self.scratch.residual.device_ptr(),
                        self.weights.mlp_queries[layer_idx].device_ptr(),
                        [lw.mlp_norm.device_ptr(), 0, 0], 0,
                        [self.scratch.xq.device_ptr(), 0, 0], 0,
                        0, t, h, *num_blocks, 1, eps,
                    )?;
                } else {
                    let ctrl = lw.controllers.as_ref().unwrap();
                    let mg_concat_mlp = if ctrl.mlp.rowfp8.is_some() {
                        self.fast.mg_concat.device_ptr() + (3 * t * 2 * h * 2) as u64
                    } else {
                        0
                    };
                    self.fast_k.fused_attn_res_rmsnorm(
                        stream, bs_ptr, self.scratch.residual.device_ptr(),
                        self.weights.mlp_queries[layer_idx].device_ptr(),
                        [0, 0, 0], self.scratch.attn_res_out, [0, 0, 0], mg_concat_mlp,
                        false, t, h, *num_blocks, 1, eps,
                    )?;
                    let mlp_msg = self.scratch.msgs.device_ptr() + (3 * tok_bytes_f32) as u64;
                    if let Some(cm) = &ctrl.mlp.rowfp8 {
                        self.fast_k.mg_weight_reused_rowfp8_batch(
                            stream, [self.scratch.attn_res_out, 0, 0], mlp_msg,
                            mg_concat_mlp, self.fast.mg_z3.device_ptr(),
                            [cm.down_q.device_ptr(), 0, 0], [cm.down_s.device_ptr(), 0, 0],
                            [cm.forget_q.device_ptr(), 0, 0], [cm.forget_s.device_ptr(), 0, 0],
                            [cm.gain_q.device_ptr(), 0, 0], [cm.gain_s.device_ptr(), 0, 0],
                            self.scratch.mg_tmp_prefill, 0, t, 1,
                        )?;
                        self.fast_k.rmsnorm_multi_576_f32_to_bf16(
                            stream, self.scratch.mg_tmp_prefill, [lw.mlp_norm.device_ptr(), 0, 0],
                            [self.scratch.xq.device_ptr(), 0, 0], t, h, 1, eps,
                        )?;
                    } else {
                        self.fast_k.message_gate_multi_fast(
                            stream, [self.scratch.attn_res_out, 0, 0], mlp_msg,
                            [ctrl.mlp.down.device_ptr(), 0, 0],
                            [ctrl.mlp.forget.device_ptr(), 0, 0],
                            [ctrl.mlp.gain.device_ptr(), 0, 0],
                            mg_concat_mlp, self.fast.mg_z3.device_ptr(),
                            self.scratch.mg_tmp_prefill, t, h, tc.loop_config.gate_rank, 1, eps,
                        )?;
                        self.fast_k.rmsnorm_multi_576_f32_to_bf16(
                            stream, self.scratch.mg_tmp_prefill, [lw.mlp_norm.device_ptr(), 0, 0],
                            [self.scratch.xq.device_ptr(), 0, 0], t, h, 1, eps,
                        )?;
                    }
                }
            } else if !has_messages {
                self.loop_k.launch_block_attn_res_rmsnorm_bf16(
                    stream,
                    bs_ptr,
                    self.scratch.residual.device_ptr(),
                    self.weights.mlp_queries[layer_idx].device_ptr(),
                    lw.mlp_norm.device_ptr(),
                    self.scratch.xq.device_ptr(),
                    t,
                    h,
                    *num_blocks,
                    eps,
                )?;
            } else {
                let use_f16_ar = t > 16 && tc.loop_config.gate_rank == 64;
                if use_f16_ar {
                    self.loop_k.launch_block_attn_res_f16(
                        stream,
                        bs_ptr,
                        self.scratch.residual.device_ptr(),
                        self.weights.mlp_queries[layer_idx].device_ptr(),
                        self.scratch.attn_res_out,
                        t,
                        h,
                        *num_blocks,
                        1,
                        eps,
                    )?;
                } else {
                    self.loop_k.launch_block_attn_res(
                        stream,
                        bs_ptr,
                        self.scratch.residual.device_ptr(),
                        self.weights.mlp_queries[layer_idx].device_ptr(),
                        self.scratch.attn_res_out,
                        t,
                        h,
                        *num_blocks,
                        1,
                        eps,
                    )?;
                }
                let ctrl = lw.controllers.as_ref().unwrap();
                let mlp_msg = self.scratch.msgs.device_ptr() + (3 * msg_stride) as u64;
                self.run_message_gate_rmsnorm_prefill_on(
                    stream,
                    self.scratch.attn_res_out,
                    mlp_msg,
                    ctrl.mlp.down_h.as_ref().unwrap().device_ptr(),
                    &ctrl.mlp,
                    lw.mlp_norm.device_ptr(),
                    self.scratch.xq.device_ptr(),
                    t,
                    h,
                    tc.loop_config.gate_rank,
                    eps,
                    use_f16_ar,
                )?;
            }
            self.run_router_prefill_on(stream, self.scratch.xq.device_ptr(), lw, t, h, tc.route_scale as f32)?;
            accum(&mut t_mlp_prep, ts4)?;
            let ts5 = mark()?;
            self.run_moe_tma_prefill_on(stream, lw, self.scratch.xq.device_ptr(), t, h, inter)?;
            accum(&mut t_moe, ts5)?;
            let ts6 = mark()?;
            let tap_slot_i32 = if tap_dflash {
                match v_idx { 4 => 0, 22 => 1, 40 => 2, _ => -1 }
            } else {
                -1
            };
            self.ms_k.post_mlp_sconv4_resid_tap(
                stream,
                self.scratch.moe_out,
                lw.mlp_sconv.device_ptr(),
                d_anc_ptr,
                self.scratch.residual.device_ptr(),
                h_ptr,
                ms_streams_ptr,
                ms_tokens_ptr,
                t,
                c_cap,
                v_idx,
                tap_slot_i32,
                h,
            )?;
            accum(&mut t_post_mlp, ts6)?;
            Ok(())
        };

        // Prelude (0..6), 3-Pass Core (6..18), Postlude (18..24)
        for l in 0..6 {
            run_visit(l, visit_idx, false, &mut num_blocks)?;
            visit_idx += 1;
        }
        self.ctx.memcpy_dtod_async(stream, self.scratch.pre_loop_h.device_ptr(), h_ptr, tok_bytes_f32)?;
        let pre_loop_num_blocks = num_blocks;
        for pass in 0..num_passes {
            if pass > 0 {
                let prev_blk_src = bs_ptr + ((pre_loop_num_blocks + 1) * tok_bytes_f32) as u64;
                self.ctx.memcpy_dtod_async(stream, self.scratch.prev_block.device_ptr(), prev_blk_src, tok_bytes_f32)?;
                self.ctx.memcpy_dtod_async(stream, self.scratch.prev_h.device_ptr(), h_ptr, tok_bytes_f32)?;
                self.ctx.memcpy_dtod_async(stream, h_ptr, self.scratch.pre_loop_h.device_ptr(), tok_bytes_f32)?;
                num_blocks = pre_loop_num_blocks;
            }
            for l in 6..18 {
                if pass > 0 && !use_fused_rowfp8 {
                    if use_f16_msgs {
                        self.loop_k.launch_block_attn_res_f16(
                            stream,
                            self.scratch.prev_block.device_ptr(),
                            self.scratch.prev_h.device_ptr(),
                            self.weights.cross_pass_queries[l - 6].device_ptr(),
                            self.scratch.msgs.device_ptr(),
                            t,
                            h,
                            1,
                            4,
                            eps,
                        )?;
                    } else {
                        self.loop_k.launch_block_attn_res(
                            stream,
                            self.scratch.prev_block.device_ptr(),
                            self.scratch.prev_h.device_ptr(),
                            self.weights.cross_pass_queries[l - 6].device_ptr(),
                            self.scratch.msgs.device_ptr(),
                            t,
                            h,
                            1,
                            4,
                            eps,
                        )?;
                    }
                }
                run_visit(l, visit_idx, pass > 0, &mut num_blocks)?;
                visit_idx += 1;
            }
        }
        for l in 18..24 {
            run_visit(l, visit_idx, false, &mut num_blocks)?;
            visit_idx += 1;
        }

        // Final Output AttnRes + RMSNorm + DFlash 2 final tap + Stripped LM Head & 2-Stage Sampler!
        if sample_mode == 3 {
            if tap_dflash {
                self.loop_k.launch_block_attn_res_rmsnorm_bf16(
                    stream, bs_ptr, h_ptr,
                    self.weights.output_query.device_ptr(),
                    self.weights.final_norm.device_ptr(),
                    self.scratch.xq.device_ptr(),
                    t, h, num_blocks, eps,
                )?;
                self.ms_k.copy_final_dflash_tap(
                    stream,
                    self.scratch.xq.device_ptr(),
                    ms_streams_ptr,
                    ms_tokens_ptr,
                    t,
                    h,
                )?;
            }
            return Ok(());
        }
        let softcap = tc.final_logit_softcapping as f32;
        let wc = self.wide_copy.as_ref().unwrap();
        let strip_logits_ptr = wc.strip64_logits.device_ptr();
        if sample_mode == 0 && matches!(self.weights.unembed, UnembedWeights::RowFp8 { .. } | UnembedWeights::Nvfp4 { .. }) {
            let use_mxfp8_argmax = matches!(self.weights.unembed, UnembedWeights::RowFp8 { .. })
                && t >= 64
                && {
                    static ENABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    *ENABLE.get_or_init(|| {
                        std::env::var("GENESIS_LM_HEAD_MXFP8_ARGMAX")
                            .map(|v| v != "0")
                            .unwrap_or(true)
                    })
                }
                && {
                    let num_slots = unpadded_vocab.div_ceil(64) * 2;
                    let pv_bytes = ((t * num_slots * 4) + 255) & !255;
                    pv_bytes + t * num_slots * 4 <= wc.strip64_logits.byte_len()
                };
            if use_mxfp8_argmax {
                if let UnembedWeights::RowFp8 { q_e4m3, row_scales } = &self.weights.unembed {
                    self.loop_k.launch_block_attn_res_rmsnorm_bf16(
                        stream,
                        bs_ptr,
                        h_ptr,
                        self.weights.output_query.device_ptr(),
                        self.weights.final_norm.device_ptr(),
                        self.scratch.xq.device_ptr(),
                        t,
                        h,
                        num_blocks,
                        eps,
                    )?;
                    if tap_dflash {
                        self.ms_k.copy_final_dflash_tap(
                            stream,
                            self.scratch.xq.device_ptr(),
                            ms_streams_ptr,
                            ms_tokens_ptr,
                            t,
                            h,
                        )?;
                    }
                    let tlm = mark()?;
                    self.dense_tma_k.quantize_bf16_to_mxfp8_fast(
                        stream,
                        self.scratch.xq.device_ptr(),
                        self.scratch.dense_aq,
                        self.scratch.dense_as,
                        t,
                        h,
                    )?;
                    self.dense_tma_k.lm_head_rowfp8_mxfp8_argmax(
                        stream,
                        self.scratch.dense_aq,
                        self.scratch.dense_as,
                        self.scratch.xq.device_ptr(),
                        q_e4m3.device_ptr(),
                        row_scales.device_ptr(),
                        softcap,
                        strip_logits_ptr,
                        wc.strip64_out.device_ptr(),
                        t,
                        unpadded_vocab,
                        h,
                    )?;
                    accum(&mut t_lm_head, tlm)?;
                    if profile {
                        let sum = t_ar_ctrl + t_dense_qkv + t_attn + t_wo_post + t_mlp_prep + t_moe + t_post_mlp + t_lm_head + t_sampler;
                        eprintln!(
                            "[GENESIS_PROFILE_MS T={t} g_splits={g_splits} sm={sample_mode}] total={sum:.2}ms | ar_ctrl={t_ar_ctrl:.2} dense_qkv={t_dense_qkv:.2} attn={t_attn:.2} wo_post={t_wo_post:.2} mlp_prep={t_mlp_prep:.2} moe={t_moe:.2} post_mlp={t_post_mlp:.2} lm_head={t_lm_head:.2} sampler={t_sampler:.2}"
                        );
                    }
                    return Ok(());
                }
            }
            let final_ar_out = if tap_dflash { self.scratch.attn_res_out } else { 0 };
            let out_mode = if matches!(self.weights.unembed, UnembedWeights::Nvfp4 { .. }) { 2 } else { 3 };
            self.fast_k.fused_attn_res_rmsnorm_mode(
                stream, bs_ptr, h_ptr,
                self.weights.output_query.device_ptr(),
                [self.weights.final_norm.device_ptr(), 0, 0],
                final_ar_out,
                [self.scratch.xq.device_ptr(), 0, 0],
                0, out_mode, t, h, num_blocks, 1, eps,
            )?;
            if tap_dflash {
                self.loop_k.launch_rmsnorm_f32_to_bf16(
                    stream, self.scratch.attn_res_out, self.weights.final_norm.device_ptr(),
                    self.scratch.mg_norm_tmp, t, h, eps,
                )?;
                self.ms_k.copy_final_dflash_tap(
                    stream, self.scratch.mg_norm_tmp, ms_streams_ptr, ms_tokens_ptr, t, h,
                )?;
            }
            let softcap = tc.final_logit_softcapping as f32;
            match &self.weights.unembed {
                UnembedWeights::RowFp8 { q_e4m3, row_scales } => {
                    let mut off = 0usize;
                    while off < t {
                        let strip = (t - off).min(128);
                        let tlm = mark()?;
                        self.fast_k.lm_head_rowfp8_argmax_batch(
                            stream,
                            self.scratch.xq.device_ptr() + (off * h * 2) as u64,
                            q_e4m3.device_ptr(),
                            row_scales.device_ptr(),
                            softcap,
                            strip_logits_ptr,
                            wc.strip64_out.device_ptr() + (off * 4) as u64,
                            strip,
                            unpadded_vocab,
                            h,
                        )?;
                        accum(&mut t_lm_head, tlm)?;
                        off += strip;
                    }
                }
                UnembedWeights::Nvfp4 { packed_q, bases, offsets_u32, global_scale } => {
                    let mut off = 0usize;
                    while off < t {
                        let strip = (t - off).min(64);
                        let tlm = mark()?;
                        self.fast_k.lm_head_nvfp4_argmax_batch(
                            stream,
                            self.scratch.xq.device_ptr() + (off * h * 2) as u64,
                            packed_q.device_ptr(),
                            bases.device_ptr(),
                            offsets_u32.device_ptr(),
                            *global_scale,
                            softcap,
                            strip_logits_ptr,
                            wc.strip64_out.device_ptr() + (off * 4) as u64,
                            strip,
                            unpadded_vocab,
                            h,
                        )?;
                        accum(&mut t_lm_head, tlm)?;
                        off += strip;
                    }
                }
                _ => unreachable!(),
            }
            if profile {
                let sum = t_ar_ctrl + t_dense_qkv + t_attn + t_wo_post + t_mlp_prep + t_moe + t_post_mlp + t_lm_head + t_sampler;
                eprintln!(
                    "[GENESIS_PROFILE_MS T={t} g_splits={g_splits} sm={sample_mode}] total={sum:.2}ms | ar_ctrl={t_ar_ctrl:.2} dense_qkv={t_dense_qkv:.2} attn={t_attn:.2} wo_post={t_wo_post:.2} mlp_prep={t_mlp_prep:.2} moe={t_moe:.2} post_mlp={t_post_mlp:.2} lm_head={t_lm_head:.2} sampler={t_sampler:.2}"
                );
            }
            return Ok(());
        }

        let sample_strip = |strip_off: usize, strip_len: usize| -> Result<()> {
            let out_s = wc.strip64_out.device_ptr() + (strip_off * 4) as u64;
            if sample_mode == 0 {
                self.dflash_k.batch_argmax(
                    stream,
                    strip_logits_ptr,
                    wc.strip64_pv.device_ptr(),
                    wc.strip64_pi.device_ptr(),
                    out_s,
                    strip_len,
                    unpadded_vocab,
                )?;
            } else if sample_mode == 1 {
                self.dflash_k.batch_gumbel_topp_fast_ms(
                    stream,
                    strip_logits_ptr,
                    self.fast.sample_part_max.device_ptr(),
                    self.fast.sample_part_arg.device_ptr(),
                    self.fast.sample_part_z.device_ptr(),
                    self.fast.sample_part_cm.device_ptr(),
                    self.fast.sample_row_cnt.device_ptr(),
                    self.fast.sample_cand_l.device_ptr(),
                    self.fast.sample_cand_id.device_ptr(),
                    self.scratch.pos_ids.device_ptr() + (strip_off * 4) as u64,
                    self.fast.ms_scfg.device_ptr(),
                    self.fast.ms_stream_ids.device_ptr() + (strip_off * 4) as u64,
                    out_s,
                    strip_len,
                    unpadded_vocab,
                )?;
            } else {
                self.dflash_k.batch_leviathan_topp_fast_ms(
                    stream,
                    strip_logits_ptr,
                    self.fast.sample_part_max.device_ptr(),
                    self.fast.sample_part_arg.device_ptr(),
                    self.fast.sample_part_z.device_ptr(),
                    self.fast.sample_part_cm.device_ptr(),
                    self.fast.sample_row_cnt.device_ptr(),
                    self.fast.sample_cand_l.device_ptr(),
                    self.fast.sample_cand_id.device_ptr(),
                    self.scratch.pos_ids.device_ptr() + (strip_off * 4) as u64,
                    self.fast.ms_scfg.device_ptr(),
                    self.fast.ms_stream_ids.device_ptr() + (strip_off * 4) as u64,
                    self.fast.leviathan_descs.device_ptr()
                        + (strip_off * std::mem::size_of::<LeviathanRowDesc>()) as u64,
                    out_s,
                    strip_len,
                    unpadded_vocab,
                )?;
            }
            Ok(())
        };

        match &self.weights.unembed {
            UnembedWeights::Nvfp4 { packed_q, bases, offsets_u32, global_scale } => {
                let final_ar_out = if tap_dflash { self.scratch.attn_res_out } else { 0 };
                self.fast_k.fused_attn_res_rmsnorm_mode(
                    stream,
                    bs_ptr,
                    h_ptr,
                    self.weights.output_query.device_ptr(),
                    [self.weights.final_norm.device_ptr(), 0, 0],
                    final_ar_out,
                    [self.scratch.xq.device_ptr(), 0, 0],
                    0,
                    2, // __half * 1/64 for SM120a NVFP4 Tensor Core LM head!
                    t,
                    h,
                    num_blocks,
                    1,
                    eps,
                )?;
                if tap_dflash {
                    self.loop_k.launch_rmsnorm_f32_to_bf16(
                        stream,
                        self.scratch.attn_res_out,
                        self.weights.final_norm.device_ptr(),
                        self.scratch.mg_norm_tmp,
                        t,
                        h,
                        eps,
                    )?;
                    self.ms_k.copy_final_dflash_tap(
                        stream,
                        self.scratch.mg_norm_tmp,
                        ms_streams_ptr,
                        ms_tokens_ptr,
                        t,
                        h,
                    )?;
                }
                let mut off = 0usize;
                while off < t {
                    let strip = (t - off).min(64);
                    let tlm = mark()?;
                    self.fast_k.lm_head_nvfp4_h2_batch(
                        stream,
                        self.scratch.xq.device_ptr() + (off * h * 2) as u64,
                        packed_q.device_ptr(),
                        bases.device_ptr(),
                        offsets_u32.device_ptr(),
                        *global_scale,
                        softcap,
                        strip_logits_ptr,
                        strip,
                        unpadded_vocab,
                        h,
                    )?;
                    accum(&mut t_lm_head, tlm)?;
                    let tsp = mark()?;
                    sample_strip(off, strip)?;
                    accum(&mut t_sampler, tsp)?;
                    off += strip;
                }
            }
            UnembedWeights::RowFp8 { q_e4m3, row_scales } => {
                self.loop_k.launch_block_attn_res_rmsnorm_bf16(
                    stream,
                    bs_ptr,
                    h_ptr,
                    self.weights.output_query.device_ptr(),
                    self.weights.final_norm.device_ptr(),
                    self.scratch.xq.device_ptr(),
                    t,
                    h,
                    num_blocks,
                    eps,
                )?;
                if tap_dflash {
                    self.ms_k.copy_final_dflash_tap(
                        stream,
                        self.scratch.xq.device_ptr(),
                        ms_streams_ptr,
                        ms_tokens_ptr,
                        t,
                        h,
                    )?;
                }
                let mut off = 0usize;
                while off < t {
                    let strip = (t - off).min(64);
                    let tlm = mark()?;
                    self.dflash_k.lm_head_rowfp8_strip64_bf16(
                        stream,
                        self.scratch.xq.device_ptr() + (off * h * 2) as u64,
                        q_e4m3.device_ptr(),
                        row_scales.device_ptr(),
                        softcap,
                        strip_logits_ptr,
                        strip,
                        unpadded_vocab,
                        h,
                    )?;
                    accum(&mut t_lm_head, tlm)?;
                    let tsp = mark()?;
                    sample_strip(off, strip)?;
                    accum(&mut t_sampler, tsp)?;
                    off += strip;
                }
            }
            _ => {
                self.loop_k.launch_block_attn_res_rmsnorm_bf16(
                    stream,
                    bs_ptr,
                    h_ptr,
                    self.weights.output_query.device_ptr(),
                    self.weights.final_norm.device_ptr(),
                    self.scratch.xq.device_ptr(),
                    t,
                    h,
                    num_blocks,
                    eps,
                )?;
                if tap_dflash {
                    self.ms_k.copy_final_dflash_tap(
                        stream,
                        self.scratch.xq.device_ptr(),
                        ms_streams_ptr,
                        ms_tokens_ptr,
                        t,
                        h,
                    )?;
                }
                let mut off = 0usize;
                while off < t {
                    let strip = (t - off).min(64);
                    let tlm = mark()?;
                    self.lm_head_f32_softcap(
                        stream,
                        self.scratch.xq.device_ptr() + (off * h * 2) as u64,
                        strip_logits_ptr,
                        strip,
                    )?;
                    accum(&mut t_lm_head, tlm)?;
                    let tsp = mark()?;
                    sample_strip(off, strip)?;
                    accum(&mut t_sampler, tsp)?;
                    off += strip;
                }
            }
        }
        if profile {
            let sum = t_ar_ctrl + t_dense_qkv + t_attn + t_wo_post + t_mlp_prep + t_moe + t_post_mlp + t_lm_head + t_sampler;
            eprintln!(
                "[GENESIS_PROFILE_MS T={t} g_splits={g_splits} sm={sample_mode}] total={sum:.2}ms | ar_ctrl={t_ar_ctrl:.2} dense_qkv={t_dense_qkv:.2} attn={t_attn:.2} wo_post={t_wo_post:.2} mlp_prep={t_mlp_prep:.2} moe={t_moe:.2} post_mlp={t_post_mlp:.2} lm_head={t_lm_head:.2} sampler={t_sampler:.2}"
            );
        }
        Ok(())
    }

    /// transactional `sconv4` + Global-8 / SWA-1152 attention directly on each slot's GPU buffers!
    ///
    /// Returns per-stream predicted token IDs `Vec<Vec<u32>>` (greedy `batch_argmax` if `sample_cfgs`
    /// is `None`, or exact GPU Nucleus + Gumbel-Max CRN if `sample_cfgs` is `Some`!).
    pub fn verify_multi_stream_tma(
        &mut self,
        items: &[(SeqId, &[u32])],
        sample_cfgs: Option<&[SampleConfig]>,
    ) -> Result<Vec<Vec<u32>>> {
        self.verify_multi_stream_tma_impl(items, sample_cfgs, None, false)
    }

    /// Non-terminal batched short prefill step: runs all 48 visits + KV append + DFlash 2 taps
    /// while skipping the dead LM head & sampler completely!
    pub fn verify_multi_stream_tma_prefill_only(
        &mut self,
        items: &[(SeqId, &[u32])],
    ) -> Result<()> {
        let _ = self.verify_multi_stream_tma_impl(items, None, None, true)?;
        Ok(())
    }

    /// Multi-stream `C = 2..32` Optimal-Coupling Exact Leviathan Rejection Verification!
    /// Returns per-stream packed `(choice << 30) | tok` words (`choice == 1` accepts next draft token,
    /// `choice == 0` emits exact residual/bonus token `tok`).
    pub fn verify_multi_stream_tma_leviathan(
        &mut self,
        items: &[(SeqId, &[u32])],
        sample_cfgs: &[SampleConfig],
        descs: &[LeviathanRowDesc],
    ) -> Result<Vec<Vec<u32>>> {
        self.verify_multi_stream_tma_impl(items, Some(sample_cfgs), Some(descs), false)
    }

    fn verify_multi_stream_tma_impl(
        &mut self,
        items: &[(SeqId, &[u32])],
        sample_cfgs: Option<&[SampleConfig]>,
        leviathan_descs: Option<&[LeviathanRowDesc]>,
        skip_lm_head: bool,
    ) -> Result<Vec<Vec<u32>>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let total_t: usize = items.iter().map(|(_, toks)| toks.len()).sum();
        if total_t == 0 || total_t > 512 {
            bail!("verify_multi_stream_tma requires 1 <= total_t <= 512, got {total_t}");
        }
        if items.len() > 64 {
            bail!("verify_multi_stream_tma supports C <= 64 concurrent streams, got {}", items.len());
        }
        if total_t > self.scratch.max_chunk {
            bail!(
                "verify_multi_stream_tma total_t={total_t} exceeds engine max_chunk={}",
                self.scratch.max_chunk
            );
        }
        if let Some(cfgs) = sample_cfgs {
            if cfgs.len() != items.len() {
                bail!(
                    "verify_multi_stream_tma sample_cfgs len {} != items len {}",
                    cfgs.len(),
                    items.len()
                );
            }
        }

        // 1. Park resident sequence so ALL C streams live uniformly in `slot_gpu_states`!
        self.park_resident_sequence()?;

        // Ensure WideCopyScratch (`strip64_logits` + argmax buffers) is allocated
        let unpadded_vocab = self.cfg.text_config.unpadded_vocab_size;
        if self.wide_copy.is_none() {
            let wc = WideCopyScratch::new(&self.ctx, unpadded_vocab)?;
            self.engine_alloc_bytes += wc.sconv_ckpt_slab.byte_len()
                + wc.strip64_logits.byte_len()
                + wc.strip64_pv.byte_len()
                + wc.strip64_pi.byte_len()
                + wc.strip64_out.byte_len();
            self.wide_copy = Some(wc);
        }

        // 2. Validate same bank, ensure page capacity, sync each slot's `page_table` device buffer,
        //    and collect raw device pointer tuples so we avoid borrow conflicts inside the 48-visit loop!
        struct StreamSliceInfo {
            off: usize,
            len: usize,
            seq_len: usize,
            pt_ptr: u64,
            conv_base: u64,
            tape_base: u64,
            tap_base: u64,
            swa_k_base: u64,
            swa_v_base: u64,
            swa_ks_base: u64,
        }

        let bank0 = self
            .radix
            .as_ref()
            .context("Radix KV not enabled")?
            .mgr
            .slot(items[0].0)
            .with_context(|| format!("unknown seq_id {}", items[0].0))?
            .bank_id;
        self.set_active_adapter_bank(bank0)?;

        let mut slices = Vec::with_capacity(items.len());
        let mut seen_seq_ids = HashSet::with_capacity(items.len());
        let mut all_toks = Vec::with_capacity(total_t);
        let mut all_pos = Vec::with_capacity(total_t);
        let mut all_anc = Vec::with_capacity(total_t * 3);
        let vocab_lim = self.cfg.text_config.vocab_size as u32;

        let mut cur_off = 0usize;
        for &(seq_id, toks) in items {
            if !seen_seq_ids.insert(seq_id) {
                bail!("verify_multi_stream_tma duplicate seq_id {seq_id} in batch");
            }
            let b_c = toks.len();
            if !(1..=16).contains(&b_c) {
                bail!("per-stream B_c must be in 1..=16, got {b_c}");
            }
            for &tok in toks {
                if tok >= vocab_lim {
                    bail!("verify_multi_stream_tma out-of-range token id {tok} >= {vocab_lim}");
                }
            }
            let slot_bank = self
                .radix
                .as_ref()
                .unwrap()
                .mgr
                .slot(seq_id)
                .with_context(|| format!("unknown seq_id {seq_id}"))?
                .bank_id;
            if slot_bank != bank0 {
                bail!(
                    "verify_multi_stream_tma bank mismatch: seq {seq_id} belongs to bank {slot_bank}, expected bank {bank0}"
                );
            }
            let cur_len = self
                .radix
                .as_ref()
                .unwrap()
                .slot_gpu_states
                .get(&seq_id)
                .with_context(|| format!("seq_id {seq_id} not in slot_gpu_states"))?
                .seq_len;
            let acts = self
                .radix
                .as_mut()
                .unwrap()
                .mgr
                .ensure_sequence_capacity(seq_id, cur_len + b_c)
                .map_err(|e| anyhow::anyhow!(e))?;
            self.apply_radix_actions(acts)?;

            let pt_host = self
                .radix
                .as_ref()
                .unwrap()
                .mgr
                .slot(seq_id)
                .unwrap()
                .page_table
                .clone();
            let slot_gpu = self
                .radix
                .as_mut()
                .unwrap()
                .slot_gpu_states
                .get_mut(&seq_id)
                .unwrap();
            if slot_gpu.bank_id != bank0 {
                bail!(
                    "verify_multi_stream_tma GPU slot bank mismatch for seq {seq_id}: slot_gpu.bank_id={}, expected {bank0}",
                    slot_gpu.bank_id
                );
            }
            if slot_gpu.last_uploaded_pt != pt_host {
                slot_gpu.last_uploaded_pt.clear();
                slot_gpu.last_uploaded_pt.extend_from_slice(&pt_host);
                // SAFETY: `slot_gpu.last_uploaded_pt` stays alive on `slot_gpu` until stream sync below.
                unsafe {
                    slot_gpu
                        .page_table
                        .copy_from_host_async(&self.stream, &slot_gpu.last_uploaded_pt)?;
                }
            }

            slices.push(StreamSliceInfo {
                off: cur_off,
                len: b_c,
                seq_len: cur_len,
                pt_ptr: slot_gpu.page_table.device_ptr(),
                conv_base: slot_gpu.conv_buf.device_ptr(),
                tape_base: slot_gpu.sconv_tape.device_ptr(),
                tap_base: slot_gpu.dflash_tap.device_ptr(),
                swa_k_base: slot_gpu.swa_k.device_ptr(),
                swa_v_base: slot_gpu.swa_v.device_ptr(),
                swa_ks_base: slot_gpu.swa_ks.device_ptr(),
            });

            all_toks.extend_from_slice(toks);
            for u in 0..b_c {
                all_pos.push((cur_len + u) as i32);
            }
            all_anc.extend_from_slice(&build_linear_ancestors(b_c, cur_len));
            cur_off += b_c;
        }

        // 3. Bucket `t_cap` into a small power-of-2 / mid-step grid so draining streams (`C=32 -> 2`)
        //    NEVER trigger ~30 mid-batch 48-visit CUDA graph captures (~1.0 s wasted per batch!).
        //    Padded tokens `t..t_cap` carry `stream_idx = -1` (skipped by KV/conv/tape/tap kernels,
        //    zero-initialized outputs for `initcheck` cleanliness, valid `tok_id = 0` & `stream_id = 0`).
        let t = total_t;
        let t_cap = {
            const BUCKETS: [usize; 13] = [4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384];
            let mut b = 512usize;
            for &cand in &BUCKETS {
                if t <= cand {
                    b = cand;
                    break;
                }
            }
            if b <= self.scratch.max_chunk { b } else { t }
        };
        let tap_dflash = self.dflash2.is_some();

        // E7: Validate ALL multi-stream batch tokens & Leviathan descriptors BEFORE queuing ANY async H2D DMA!
        let vocab_u32 = self.cfg.text_config.vocab_size as u32;
        for (i, &tok) in all_toks.iter().enumerate() {
            if tok >= vocab_u32 {
                bail!("verify_multi_stream_tma token[{i}]={tok} >= vocab_size={vocab_u32}");
            }
        }
        if let Some(descs) = leviathan_descs {
            if descs.len() != t {
                bail!("verify_multi_stream_tma_leviathan descs len {} != total_t {}", descs.len(), t);
            }
            for (i, d) in descs.iter().enumerate() {
                if d.n_q > 16 || d.num_children > 4 {
                    bail!(
                        "verify_multi_stream_tma_leviathan descs[{i}] out of bounds (n_q={}, num_children={})",
                        d.n_q,
                        d.num_children
                    );
                }
            }
        }

        self.fast.pinned_ms_toks.as_mut_slice()[..t].copy_from_slice(&all_toks);
        self.fast.pinned_ms_toks.as_mut_slice()[t..t_cap].fill(0u32);
        self.fast.pinned_ms_pos.as_mut_slice()[..t].copy_from_slice(&all_pos);
        self.fast.pinned_ms_pos.as_mut_slice()[t..t_cap].fill(0i32);
        self.fast.pinned_ms_anc.as_mut_slice()[..t * 3].copy_from_slice(&all_anc);
        self.fast.pinned_ms_anc.as_mut_slice()[t * 3..t_cap * 3].fill(-1i32);
        // SAFETY: `self.fast.pinned_ms_{toks,pos,anc}` are persistent pinned buffers synced before return.
        unsafe {
            self.scratch
                .tok_ids
                .copy_from_host_prefix_async(&self.stream, &self.fast.pinned_ms_toks.as_slice()[..t_cap])?;
            self.scratch
                .pos_ids
                .copy_from_host_prefix_async(&self.stream, &self.fast.pinned_ms_pos.as_slice()[..t_cap])?;
            self.scratch
                .ancestors
                .copy_from_host_prefix_async(&self.stream, &self.fast.pinned_ms_anc.as_slice()[..t_cap * 3])?;
        }

        // UNIFIED PHASE 6D/7B CUDA-GRAPHED MULTI-STREAM PATH (`C <= 32`, `1 <= T <= 256`)!
        // - `t_cap <= 32` + RowFP8 Dense -> `emit_multi_stream_fast_w32` (1,508 GB/s BF16-act Union MoE + Fused Dense)
        // - `33 <= t_cap <= 256` (or BF16 Dense) -> `emit_multi_stream_tma_fast`
        // Both paths execute with ZERO per-stream CPU launch loops via `multi_stream.cu` + bucketed CUDA Graphs!
        let fast_w32_max = {
            static MAX_W: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            *MAX_W.get_or_init(|| {
                std::env::var("GENESIS_MS_FAST_W32_MAX")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(32)
                    .min(32)
            })
        };
        let use_fast_w32 = t_cap <= fast_w32_max
            && matches!(
                self.attn_mats(0),
                (
                    DenseMatrix::RowFp8 { .. },
                    DenseMatrix::RowFp8 { .. },
                    DenseMatrix::RowFp8 { .. },
                    DenseMatrix::RowFp8 { .. },
                )
            );
        let mut h_streams = Vec::with_capacity(slices.len());
        let mut h_tokens = Vec::with_capacity(t_cap);
        let mut h_stream_ids = Vec::with_capacity(t_cap);
        let mut max_seq_len = 0usize;
        for (si, sl) in slices.iter().enumerate() {
            max_seq_len = max_seq_len.max(sl.seq_len);
            h_streams.push(MsStreamDesc {
                page_table: sl.pt_ptr,
                conv_base: sl.conv_base,
                tape_base: sl.tape_base,
                tap_base: if tap_dflash { sl.tap_base } else { 0 },
                swa_k_base: sl.swa_k_base,
                swa_v_base: sl.swa_v_base,
                swa_ks_base: sl.swa_ks_base,
                seq_len: sl.seq_len as i32,
                tok_off: sl.off as i32,
                tok_len: sl.len as i32,
                _pad: 0,
            });
            for u in 0..sl.len {
                h_tokens.push(MsTokenMeta {
                    stream_idx: si as i32,
                    local_idx: u as i32,
                    abs_pos: (sl.seq_len + u) as i32,
                    _pad: 0,
                });
                h_stream_ids.push(si as i32);
            }
        }
        let dummy_scfg_idx = slices.len() as i32;
        for _ in t..t_cap {
            h_tokens.push(MsTokenMeta {
                stream_idx: -1,
                local_idx: 0,
                abs_pos: 0,
                _pad: 0,
            });
            // Point padded tail rows (whose zeroed hidden states produce all-0.0 logits) to
            // a dedicated greedy SampleControlBlock at `cfgs.len()` so the top-p sampler skips
            // the 32-pass tied-logit overflow bisection (saves ~23 ms/step at C=64!).
            h_stream_ids.push(dummy_scfg_idx);
        }
        let empty_stream = MsStreamDesc {
            page_table: 0,
            conv_base: 0,
            tape_base: 0,
            tap_base: 0,
            swa_k_base: 0,
            swa_v_base: 0,
            swa_ks_base: 0,
            seq_len: 0,
            tok_off: 0,
            tok_len: 0,
            _pad: 0,
        };
        let c_actual = slices.len();
        let c_cap = if c_actual <= 2 {
            2usize
        } else if c_actual <= 4 {
            4
        } else if c_actual <= 8 {
            8
        } else if c_actual <= 12 {
            12
        } else if c_actual <= 16 {
            16
        } else if c_actual <= 24 {
            24
        } else if c_actual <= 32 {
            32
        } else if c_actual <= 48 {
            48
        } else {
            64
        };
        let pms = self.fast.pinned_ms_streams.as_mut_slice();
        pms[..h_streams.len()].copy_from_slice(&h_streams);
        for slot in &mut pms[h_streams.len()..c_cap] {
            *slot = empty_stream;
        }
        // Entry `c_cap` tells stream-parallel post_attn / post_mlp / qpack kernels to zero padded tail [t..t_cap).
        pms[c_cap] = MsStreamDesc {
            tok_off: t as i32,
            tok_len: (t_cap - t) as i32,
            ..empty_stream
        };
        self.fast.pinned_ms_tokens.as_mut_slice()[..t_cap].copy_from_slice(&h_tokens);
        // SAFETY: All `pinned_ms_*` buffers live on `self.fast` until `self.stream.synchronize()?` below!
        unsafe {
            self.fast.ms_streams.copy_from_host_prefix_async(
                &self.stream,
                &self.fast.pinned_ms_streams.as_slice()[..c_cap + 1],
            )?;
            self.fast.ms_tokens.copy_from_host_prefix_async(
                &self.stream,
                &self.fast.pinned_ms_tokens.as_slice()[..t_cap],
            )?;
        }
        if let Some(cfgs) = sample_cfgs {
            if cfgs.len() != slices.len() {
                bail!(
                    "verify_multi_stream_tma sample_cfgs len {} != slices len {}",
                    cfgs.len(),
                    slices.len()
                );
            }
            let sc_dst = self.fast.pinned_ms_scfg.as_mut_slice();
            for (i, c) in cfgs.iter().enumerate() {
                sc_dst[i] = SampleControlBlock {
                    seed: c.seed,
                    temperature: c.temperature,
                    top_p: c.top_p,
                };
            }
            // Dedicated greedy dummy slot at index `cfgs.len()` for padded rows `[t..t_cap)`.
            sc_dst[cfgs.len()] = SampleControlBlock {
                seed: 0,
                temperature: 0.0,
                top_p: 1.0,
            };
            self.fast.pinned_ms_stream_ids.as_mut_slice()[..t_cap]
                .copy_from_slice(&h_stream_ids);
            // SAFETY: Persistent pinned host staging buffers outlive DMA + sync below.
            unsafe {
                self.fast.ms_scfg.copy_from_host_prefix_async(
                    &self.stream,
                    &self.fast.pinned_ms_scfg.as_slice()[..cfgs.len() + 1],
                )?;
                self.fast.ms_stream_ids.copy_from_host_prefix_async(
                    &self.stream,
                    &self.fast.pinned_ms_stream_ids.as_slice()[..t_cap],
                )?;
            }
        }

        if let Some(descs) = leviathan_descs {
            if descs.len() != t {
                bail!("verify_multi_stream_tma_leviathan descs len {} != total_t {}", descs.len(), t);
            }
            self.fast.pinned_leviathan_descs.as_mut_slice()[..t].copy_from_slice(descs);
            self.fast.pinned_leviathan_descs.as_mut_slice()[t..t_cap]
                .fill(LeviathanRowDesc::leaf());
            // SAFETY: Persistent pinned host staging buffer outlives DMA + sync below.
            unsafe {
                self.fast.leviathan_descs.copy_from_host_prefix_async(
                    &self.stream,
                    &self.fast.pinned_leviathan_descs.as_slice()[..t_cap],
                )?;
            }
        }

        // Keep `t_cap * g_splits <= 1024` so Split-K partials fit inside existing `splitk_{m,l,o}` with 0 extra VRAM!
        let g_splits = if max_seq_len <= 512 {
            1
        } else if t_cap <= 32 {
            16
        } else if t_cap <= 64 {
            8
        } else if t_cap <= 256 {
            4
        } else {
            2
        };
        let max_stream_b = slices.iter().map(|s| s.len).max().unwrap_or(1);
        let sub_tiles = if max_stream_b <= 8 { 1usize } else { 2usize };
        let sample_mode: u8 = if skip_lm_head {
            3
        } else if sample_cfgs.is_none() {
            0
        } else if leviathan_descs.is_some() {
            2
        } else {
            1
        };

        let do_profile_once = !use_fast_w32 && !skip_lm_head && {
            static PROF_ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            static PROF_MASK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if *PROF_ENABLED.get_or_init(|| std::env::var("GENESIS_PROFILE_MS").ok().as_deref() == Some("1")) {
                let base_bit = match t_cap {
                    48 => 0u32,
                    64 => 1u32,
                    96 => 2u32,
                    128 => 3u32,
                    192 => 4u32,
                    256 => 5u32,
                    _ => 6u32,
                };
                let bit = 1u64 << (base_bit + (sample_mode as u32) * 8);
                (PROF_MASK.fetch_or(bit, std::sync::atomic::Ordering::Relaxed) & bit) == 0
            } else {
                false
            }
        };

        let exec_res: Result<()> = (|| {
            if do_profile_once {
                self.emit_multi_stream_tma_fast(&self.stream, t_cap, c_cap, sub_tiles, g_splits, tap_dflash, sample_mode, true)?;
            } else {
                let key = (t_cap, c_cap, sub_tiles, bank0, g_splits, tap_dflash, sample_mode, self.bf16_moe_act);
                if !self.fast.ms_graphs.contains_key(&key) {
                    if self.fast.ms_graphs.len() >= 96 {
                        self.stream.synchronize()?;
                        if let Some(evict_key) = self.fast.ms_graph_lru.pop_front() {
                            self.fast.ms_graphs.remove(&evict_key);
                        }
                    }
                    let cap_stream = self.create_capture_stream()?;
                    let graph = GuardedStepGraph::capture_plain(&self.ctx, &cap_stream, |s| {
                        let res = if use_fast_w32 {
                            self.emit_multi_stream_fast_w32(s, t_cap, c_cap, sub_tiles, g_splits, tap_dflash, sample_mode)
                        } else {
                            self.emit_multi_stream_tma_fast(s, t_cap, c_cap, sub_tiles, g_splits, tap_dflash, sample_mode, false)
                        };
                        res.map_err(|e| crate::ffi::CudaError::InvalidArgument(e.to_string()))
                    })?;
                    self.fast.ms_graphs.insert(key, graph);
                    self.fast.ms_graph_lru.push_back(key);
                } else if let Some(pos) = self.fast.ms_graph_lru.iter().position(|k| *k == key) {
                    self.fast.ms_graph_lru.remove(pos);
                    self.fast.ms_graph_lru.push_back(key);
                }
                self.fast.ms_graphs.get(&key).unwrap().launch(&self.stream)?;
            }
            Ok(())
        })();
        if let Err(e) = exec_res {
            let _ = self.stream.synchronize();
            return Err(e);
        }

        if skip_lm_head {
            // Synchronize before returning so persistent pinned staging buffers are safe for reuse!
            self.stream.synchronize()?;
            return Ok(Vec::new());
        }

        let out_ptr = self.wide_copy.as_ref().unwrap().strip64_out.device_ptr();
        unsafe {
            self.ctx.memcpy_dtoh_async(
                &self.stream,
                self.fast.pinned_out_u32.as_mut_ptr() as *mut u8,
                out_ptr,
                t * 4,
            )?;
        }
        self.stream.synchronize()?;
        let all_out = &self.fast.pinned_out_u32.as_slice()[..t];
        for (i, &w) in all_out.iter().enumerate() {
            let tok = if sample_mode == 2 { w & 0x3FFF_FFFF } else { w };
            if (tok as usize) >= unpadded_vocab {
                bail!("verify_multi_stream_tma: GPU sampler produced out-of-range token {tok} >= {unpadded_vocab} at slot {i}");
            }
        }
        let mut results = Vec::with_capacity(slices.len());
        for sl in &slices {
            results.push(all_out[sl.off..sl.off + sl.len].to_vec());
        }
        Ok(results)
    }

    /// Commit `accepted_tokens` (`1..=16`) for a parked slot after `verify_multi_stream_tma`:
    /// stitches all 192 `sconv4` histories in `~8 us`, updates DFlash 2's per-slot KV ring
    /// IN-PLACE (zero 40 MiB load/save D2D copies!), advances `slot_gpu.seq_len`, and promotes
    /// any completed 64-token Global-8 pages to the Radix trie!
    pub fn commit_multi_stream_slot(
        &mut self,
        seq_id: SeqId,
        accepted_tokens: &[u32],
        update_dflash_taps: bool,
    ) -> Result<()> {
        self.commit_multi_stream_batch(&[(seq_id, accepted_tokens)], update_dflash_taps)
    }

    /// Zero-copy batched `C=2..4` commit after `verify_multi_stream_tma`:
    /// - Stitches all 192 `sconv4` histories per stream in-place on `slot_gpu.conv_buf` (~8 us/stream).
    /// - Updates ALL `C` streams' DFlash 2 per-slot KV rings in ONE single weight read with
    ///   ZERO `load_kv_from_gpu_slot` / `save_kv_to_gpu_slot` D2D copies (saves 320 MiB/step @ C=4!).
    /// - Advances `slot_gpu.seq_len` and promotes completed 64-token Global-8 pages into the Radix trie!
    pub fn commit_multi_stream_batch(
        &mut self,
        items: &[(SeqId, &[u32])],
        update_dflash_taps: bool,
    ) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        // Static [0, 1, ..., 15] identity slot indices uploaded ONCE for all linear commits!
        let h_acc: [i32; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        unsafe {
            self.fast.accepted_slots.copy_from_host_async(&self.stream, &h_acc)?;
        }

        let mut tap_items: Vec<(u64, usize, usize, u64, u64)> = Vec::with_capacity(items.len());
        let mut seen_seq_ids = HashSet::with_capacity(items.len());
        let mut bank_id_0 = 0usize;

        for (i_idx, &(seq_id, accepted_tokens)) in items.iter().enumerate() {
            if !seen_seq_ids.insert(seq_id) {
                bail!("commit_multi_stream_batch duplicate seq_id {seq_id} in batch");
            }
            let k = accepted_tokens.len();
            if !(1..=16).contains(&k) {
                bail!("commit_multi_stream_accepted requires k in 1..=16, got {k}");
            }
            let (prev_seq, bank_id, hptrs, tape_ptr, tap_ptr, df_ptrs) = {
                let r = self.radix.as_ref().context("Radix KV not enabled")?;
                let slot_bank = r
                    .mgr
                    .slot(seq_id)
                    .with_context(|| format!("unknown seq_id {seq_id}"))?
                    .bank_id;
                let slot_gpu = r
                    .slot_gpu_states
                    .get(&seq_id)
                    .with_context(|| format!("seq_id {seq_id} not parked"))?;
                let df_ptrs = slot_gpu
                    .dflash_kv
                    .as_ref()
                    .map(|df| (df.k_buf.device_ptr(), df.v_buf.device_ptr()));
                (
                    slot_gpu.seq_len,
                    slot_bank,
                    slot_gpu.hist_ptrs.device_ptr(),
                    slot_gpu.sconv_tape.device_ptr(),
                    slot_gpu.dflash_tap.device_ptr(),
                    df_ptrs,
                )
            };
            if i_idx == 0 {
                bank_id_0 = bank_id;
            } else if bank_id != bank_id_0 {
                bail!(
                    "commit_multi_stream_batch bank mismatch: seq {seq_id} belongs to bank {bank_id}, expected bank {bank_id_0}"
                );
            }
            self.sconv_k.tape_commit_all(
                &self.stream,
                hptrs,
                tape_ptr,
                self.fast.accepted_slots.device_ptr(),
                k,
                prev_seq,
            )?;
            if update_dflash_taps {
                if let Some((kb, vb)) = df_ptrs {
                    tap_items.push((tap_ptr, prev_seq, k, kb, vb));
                }
            }
        }

        if update_dflash_taps && !tap_items.is_empty() {
            if let Some(ref mut df) = self.dflash2 {
                df.append_target_taps_multi_slot(&self.ctx, &self.stream, &tap_items, bank_id_0)?;
                let win = df.kv_window();
                for &(seq_id, accepted_tokens) in items {
                    let slot_gpu = self
                        .radix
                        .as_mut()
                        .unwrap()
                        .slot_gpu_states
                        .get_mut(&seq_id)
                        .unwrap();
                    let new_seq = slot_gpu.seq_len + accepted_tokens.len();
                    if let Some(ref mut df_slot) = slot_gpu.dflash_kv {
                        let num_tokens = new_seq.min(win);
                        df_slot.ctx_len = new_seq;
                        df_slot.num_tokens = num_tokens;
                        df_slot.start_pos = new_seq.saturating_sub(num_tokens);
                    }
                }
            }
        }

        for &(seq_id, accepted_tokens) in items {
            {
                let slot_gpu = self
                    .radix
                    .as_mut()
                    .unwrap()
                    .slot_gpu_states
                    .get_mut(&seq_id)
                    .unwrap();
                slot_gpu.seq_len += accepted_tokens.len();
            }
            let (_, acts) = self
                .radix
                .as_mut()
                .unwrap()
                .mgr
                .commit_tokens_and_promote(seq_id, accepted_tokens, false)
                .map_err(|e| anyhow::anyhow!(e))?;
            self.apply_radix_actions(acts)?;
        }
        Ok(())
    }

    /// Profile exact per-component GPU time (in ms, summed across all 48 visits) for a W=1 decode step!
    pub fn profile_decode_w1(&mut self, ctx_len: usize, g_splits: usize, s_splits: usize) -> Result<()> {
        self.reset_state()?;
        self.seed_synthetic_context(ctx_len)?;
        self.prepare_decode_ctrl(&[220], 4)?;

        let api = self.ctx.driver_api();
        let make_ev = || -> Result<crate::ffi::CUevent> {
            let mut ev: crate::ffi::CUevent = std::ptr::null_mut();
            unsafe { api.check("cuEventCreate", (api.cuEventCreate)(&mut ev, 0))?; }
            Ok(ev)
        };
        let ev0 = make_ev()?;
        let ev1 = make_ev()?;

        // TRUE ZERO-SYNC Event Timeline: record events without cuStreamSynchronize between ops!
        let mut op_events: Vec<(&'static str, crate::ffi::CUevent, crate::ffi::CUevent)> = Vec::with_capacity(600);
        let mut time_op = |label: &'static str, stream: &CudaStream, f: &mut dyn FnMut() -> Result<()>| -> Result<()> {
            let e_s = make_ev()?;
            let e_e = make_ev()?;
            unsafe { api.check("cuEventRecord", (api.cuEventRecord)(e_s, stream.raw()))?; }
            f()?;
            unsafe { api.check("cuEventRecord", (api.cuEventRecord)(e_e, stream.raw()))?; }
            op_events.push((label, e_s, e_e));
            Ok(())
        };

        // Warmup 1 step first
        self.emit_decode_step_fast(&self.stream, 1, g_splits, s_splits, false)?;
        self.stream.synchronize()?;

        let tc = &self.cfg.text_config;
        let h = tc.hidden_size;
        let inter = tc.intermediate_size;
        let eps = tc.rms_norm_eps as f32;
        let w = 1usize;
        let tok_bytes_f32 = w * h * 4;
        let d_toks = self.scratch.tok_ids.device_ptr();
        let d_pos = self.scratch.pos_ids.device_ptr();
        let d_anc = self.scratch.ancestors.device_ptr();
        let d_ctrl = self.fast.ctrl.device_ptr();
        let stream = &self.stream;

        time_op("01_unpack_embed", stream, &mut || {
            self.fast_k.step_unpack_slots(stream, self.fast.slots.device_ptr(), d_toks, d_pos, d_anc, w)?;
            self.elem_k.embed_norm_lookup(stream, d_toks, self.weights.embed.device_ptr(), self.weights.embed_norm.device_ptr(), self.scratch.h.device_ptr(), w, h, eps)?;
            Ok(())
        })?;

        let mut num_blocks = 0usize;
        let visit_schedule: Vec<(usize, usize, bool)> = {
            let mut v = Vec::with_capacity(48);
            for l in 0..6 { v.push((l, l, false)); }
            for l in 6..18 { v.push((l, l, false)); }
            for pass in 1..3 {
                for ll in 0..12 { v.push((6 + ll, 6 + pass * 12 + ll, true)); }
            }
            for l in 18..24 { v.push((l, 42 + (l - 18), false)); }
            v
        };

        for (idx, &(layer_idx, visit_idx, has_messages)) in visit_schedule.iter().enumerate() {
            if idx == 6 {
                self.ctx.memcpy_dtod_async(stream, self.scratch.pre_loop_h.device_ptr(), self.scratch.h.device_ptr(), tok_bytes_f32)?;
            }
            if idx == 18 || idx == 30 {
                let prev_blk_src = self.scratch.block_states.device_ptr() + (2 * tok_bytes_f32) as u64;
                self.ctx.memcpy_dtod_async(stream, self.scratch.prev_block.device_ptr(), prev_blk_src, tok_bytes_f32)?;
                self.ctx.memcpy_dtod_async(stream, self.scratch.prev_h.device_ptr(), self.scratch.h.device_ptr(), tok_bytes_f32)?;
                self.ctx.memcpy_dtod_async(stream, self.scratch.h.device_ptr(), self.scratch.pre_loop_h.device_ptr(), tok_bytes_f32)?;
                num_blocks = 1;
            }
            let lw = &self.weights.layers[layer_idx];
            let cs = &self.conv_states[visit_idx];

            let mut inline_attn_norm_nws: Option<[u64; 3]> = None;
            let mut xqkv_is_prescaled_h16 = false;
            let is_w1_rowfp8_dense = matches!(lw.wq, DenseMatrix::RowFp8 { .. });
            let (xq_ptr, xk_ptr, xv_ptr) = if !has_messages {
                if layer_idx == 0 {
                    let AttnNormWeights::Shared(nw) = &lw.attn_norm else { unreachable!() };
                    time_op("02b_attn_res_norm", stream, &mut || {
                        self.loop_k.launch_rmsnorm_f32_to_bf16(stream, self.scratch.h.device_ptr(), nw.device_ptr(), self.scratch.xq.device_ptr(), w, h, eps)?;
                        Ok(())
                    })?;
                    let p = self.scratch.xq.device_ptr();
                    (p, p, p)
                } else {
                    xqkv_is_prescaled_h16 = is_w1_rowfp8_dense;
                    match &lw.attn_norm {
                        AttnNormWeights::Shared(nw) => {
                            time_op("02b_attn_res_norm", stream, &mut || {
                                self.fast_k.fused_attn_res_rmsnorm(stream, self.scratch.block_states.device_ptr(), self.scratch.h.device_ptr(), self.weights.attn_queries[layer_idx - 1].device_ptr(), [nw.device_ptr(), 0, 0], 0, [self.scratch.xq.device_ptr(), 0, 0], 0, xqkv_is_prescaled_h16, w, h, num_blocks, 1, eps)?;
                                Ok(())
                            })?;
                            let p = self.scratch.xq.device_ptr();
                            (p, p, p)
                        }
                        AttnNormWeights::Separate { q, k, v } => {
                            time_op("02b_attn_res_norm", stream, &mut || {
                                self.fast_k.fused_attn_res_rmsnorm(stream, self.scratch.block_states.device_ptr(), self.scratch.h.device_ptr(), self.weights.attn_queries[layer_idx - 1].device_ptr(), [q.device_ptr(), k.device_ptr(), v.device_ptr()], 0, [self.scratch.xq.device_ptr(), self.scratch.xk, self.scratch.xv], 0, xqkv_is_prescaled_h16, w, h, num_blocks, 3, eps)?;
                                Ok(())
                            })?;
                            (self.scratch.xq.device_ptr(), self.scratch.xk, self.scratch.xv)
                        }
                    }
                }
            } else {
                let nq = if lw.is_global { 3 } else { 1 };
                let ll = layer_idx - 6;
                let ctrl = lw.controllers.as_ref().unwrap();
                let nws = match &lw.attn_norm {
                    AttnNormWeights::Shared(nw) => { let p = nw.device_ptr(); [p, p, p] }
                    AttnNormWeights::Separate { q, k, v } => [q.device_ptr(), k.device_ptr(), v.device_ptr()],
                };
                let use_rowfp8 = ctrl.attn.rowfp8.is_some();
                let mg_concat_ptr = if use_rowfp8 { self.fast.mg_concat.device_ptr() } else { 0 };
                time_op("02a_cp_and_attnres", stream, &mut || {
                    self.fast_k.fused_cross_pass_and_attn_res(stream, self.scratch.prev_block.device_ptr(), self.scratch.prev_h.device_ptr(), self.weights.cross_pass_queries[ll].device_ptr(), self.scratch.msgs.device_ptr(), self.scratch.block_states.device_ptr(), self.scratch.h.device_ptr(), self.weights.attn_queries[layer_idx - 1].device_ptr(), self.scratch.attn_res_out, mg_concat_ptr, w, h, num_blocks, nq, eps)?;
                    Ok(())
                })?;
                let base = self.scratch.attn_res_out;
                let (hq_in, hk_in, hv_in) = if lw.is_global {
                    (base, base + tok_bytes_f32 as u64, base + (2 * tok_bytes_f32) as u64)
                } else {
                    (base, base, base)
                };
                let msg_base = self.scratch.msgs.device_ptr();
                let out_base = self.scratch.mg_tmp;
                let inline_qkv_norm = use_rowfp8 && matches!(lw.wq, DenseMatrix::RowFp8 { .. });
                if let (Some(ca), Some(ck), Some(cv)) = (&ctrl.attn.rowfp8, &ctrl.k.rowfp8, &ctrl.v.rowfp8) {
                    time_op("03_controllers_rowfp8", stream, &mut || {
                        self.fast_k.message_gate_multi_rowfp8(stream, [hq_in, hk_in, hv_in], msg_base,
                            [ca.down_q.device_ptr(), ck.down_q.device_ptr(), cv.down_q.device_ptr()],
                            [ca.down_s.device_ptr(), ck.down_s.device_ptr(), cv.down_s.device_ptr()],
                            [ca.forget_q.device_ptr(), ck.forget_q.device_ptr(), cv.forget_q.device_ptr()],
                            [ca.forget_s.device_ptr(), ck.forget_s.device_ptr(), cv.forget_s.device_ptr()],
                            [ca.gain_q.device_ptr(), ck.gain_q.device_ptr(), cv.gain_q.device_ptr()],
                            [ca.gain_s.device_ptr(), ck.gain_s.device_ptr(), cv.gain_s.device_ptr()],
                            self.fast.mg_concat.device_ptr(), self.fast.mg_z3.device_ptr(), out_base,
                            if inline_qkv_norm { self.fast.mg_sum_sq.device_ptr() } else { 0 },
                            true, w, h, tc.loop_config.gate_rank, 3, eps)?;
                        Ok(())
                    })?;
                } else {
                    time_op("03_controllers", stream, &mut || {
                        self.fast_k.message_gate_multi_fast(stream, [hq_in, hk_in, hv_in], msg_base,
                            [ctrl.attn.down.device_ptr(), ctrl.k.down.device_ptr(), ctrl.v.down.device_ptr()],
                            [ctrl.attn.forget.device_ptr(), ctrl.k.forget.device_ptr(), ctrl.v.forget.device_ptr()],
                            [ctrl.attn.gain.device_ptr(), ctrl.k.gain.device_ptr(), ctrl.v.gain.device_ptr()],
                            self.fast.mg_concat.device_ptr(), self.fast.mg_z3.device_ptr(), out_base, w, h, tc.loop_config.gate_rank, 3, eps)?;
                        Ok(())
                    })?;
                }
                if inline_qkv_norm {
                    inline_attn_norm_nws = Some(nws);
                } else {
                    time_op("04_ctrl_rmsnorm", stream, &mut || {
                        self.fast_k.rmsnorm_multi_576_f32_to_bf16(stream, out_base, nws, [self.scratch.xq.device_ptr(), self.scratch.xk, self.scratch.xv], w, h, 3, eps)?;
                        Ok(())
                    })?;
                }
                (self.scratch.xq.device_ptr(), self.scratch.xk, self.scratch.xv)
            };

            let (k_proj_ptr, v_proj_ptr) = match &lw.kv_sconv {
                KvSConvWeights::Static { .. } => (0u64, 0u64),
                KvSConvWeights::Dynamic { k_proj, v_proj, .. } => (k_proj.device_ptr(), v_proj.device_ptr()),
            };
            let (wr_q_ptr, wr_s_ptr) = match &lw.wr_rowfp8 {
                Some((q, s, _)) => (q.device_ptr(), s.device_ptr()),
                None => (lw.wr.device_ptr(), 0u64),
            };
            let mut dyn_kv_fused = false;
            time_op("05_dense_qkvgrs", stream, &mut || {
                if let (
                    DenseMatrix::RowFp8 { q_e4m3: wqq, row_scales: wqs, .. },
                    DenseMatrix::RowFp8 { q_e4m3: wkq, row_scales: wks, .. },
                    DenseMatrix::RowFp8 { q_e4m3: wvq, row_scales: wvs, .. },
                    DenseMatrix::RowFp8 { q_e4m3: wgq, row_scales: wgs, .. },
                ) = (&lw.wq, &lw.wk, &lw.wv, &lw.gate_attn) {
                    let (f32_q, mss, nwq, nwk, nwv) = match inline_attn_norm_nws {
                        Some(nws) => (self.scratch.mg_tmp, self.fast.mg_sum_sq.device_ptr(), nws[0], nws[1], nws[2]),
                        None => (0, 0, 0, 0, 0),
                    };
                    self.fast_k.fused_attn_proj_rowfp8_h2_w1(stream, xq_ptr, xk_ptr, xv_ptr, xqkv_is_prescaled_h16, f32_q, mss, nwq, nwk, nwv, eps, wqq.device_ptr(), wqs.device_ptr(), wkq.device_ptr(), wks.device_ptr(), wvq.device_ptr(), wvs.device_ptr(), wgq.device_ptr(), wgs.device_ptr(), wr_q_ptr, wr_s_ptr, lw.sink_proj.device_ptr(), k_proj_ptr, v_proj_ptr, self.scratch.q, self.scratch.k_raw, self.scratch.v_raw, self.scratch.gate_attn, self.scratch.r, self.scratch.sinks, self.scratch.dyn_w, self.scratch.dyn_w_v)?;
                    dyn_kv_fused = true;
                } else {
                    self.dense_proj_bf16(stream, xq_ptr, &lw.wq, self.scratch.q, w, 3072, h)?;
                    self.dense_proj_bf16(stream, xk_ptr, &lw.wk, self.scratch.k_raw, w, 1024, h)?;
                    self.dense_proj_bf16(stream, xv_ptr, &lw.wv, self.scratch.v_raw, w, 1024, h)?;
                    self.dense_proj_bf16(stream, xq_ptr, &lw.gate_attn, self.scratch.gate_attn, w, 3072, h)?;
                    self.fast_k.gemv_bf16_fast_to_bf16(stream, xq_ptr, lw.wr.device_ptr(), self.scratch.r, w, 384, h)?;
                    self.fast_k.gemv_bf16_fast_to_f32(stream, xq_ptr, lw.sink_proj.device_ptr(), self.scratch.sinks, w, 24, h)?;
                }
                Ok(())
            })?;

            let (k_sw_ptr, v_sw_ptr) = match &lw.kv_sconv {
                KvSConvWeights::Static { k_w, v_w } => (k_w.device_ptr(), v_w.device_ptr()),
                KvSConvWeights::Dynamic { k_static, k_proj, v_static, v_proj } => {
                    if !dyn_kv_fused {
                        time_op("06_fused_qkvr_kv", stream, &mut || {
                            self.fast_k.gemv_bf16_fast_to_f32(stream, xk_ptr, k_proj.device_ptr(), self.scratch.dyn_w, w, 32, h)?;
                            self.fast_k.gemv_bf16_fast_to_f32(stream, xv_ptr, v_proj.device_ptr(), self.scratch.dyn_w_v, w, 32, h)?;
                            Ok(())
                        })?;
                    }
                    (k_static.device_ptr(), v_static.device_ptr())
                }
            };
            let attn_out_h16_scale: f32 = if matches!(lw.wo, DenseMatrix::RowFp8 { .. }) { 1.0 / 128.0 } else { 0.0 };

            let wo_is_rowfp8 = matches!(lw.wo, DenseMatrix::RowFp8 { .. });
            let mut deferred_kv_hist = false;
            if let Some(g_idx) = self.visit_to_global[visit_idx] {
                let gkv = &self.global_kv[g_idx];
                if g_splits == 1 && wo_is_rowfp8 {
                    time_op("07a_attn_global_fused", stream, &mut || {
                        self.fast_k.flash_decode_short_fused_qkvr_global(stream, self.scratch.q, lw.q_clip_scale.device_ptr(), self.scratch.r, lw.rel_clip_scale.device_ptr(), self.scratch.k_raw, cs.k_hist.device_ptr(), k_sw_ptr, self.scratch.dyn_w, self.scratch.v_raw, cs.v_hist.device_ptr(), v_sw_ptr, self.scratch.dyn_w_v, lw.rel_proj_t.device_ptr(), self.scratch.sinks, gkv.k_pages.device_ptr(), gkv.k_scales.device_ptr(), gkv.v_pages.device_ptr(), gkv.v_scales.device_ptr(), self.page_table.device_ptr(), d_pos, d_anc, self.scratch.gate_attn, self.scratch.attn_out, tc.rel_extent, tc.qk_l2_clip_threshold as f32, tc.rel_l2_clip_threshold as f32, tc.log_scaling_alpha as f32, tc.log_scaling_n_floor as f32, eps, attn_out_h16_scale)?;
                        Ok(())
                    })?;
                    deferred_kv_hist = true;
                } else {
                    time_op("06_fused_qkvr_kv", stream, &mut || {
                        self.fast_k.fused_qkvr_sconv_clip_kv_append(stream, self.scratch.q, lw.q_clip_scale.device_ptr(), self.scratch.r, lw.rel_clip_scale.device_ptr(), self.scratch.k_raw, cs.k_hist.device_ptr(), k_sw_ptr, self.scratch.dyn_w, self.scratch.v_raw, cs.v_hist.device_ptr(), v_sw_ptr, self.scratch.dyn_w_v, d_pos, d_anc, gkv.k_pages.device_ptr(), gkv.k_scales.device_ptr(), gkv.v_pages.device_ptr(), gkv.v_scales.device_ptr(), self.page_table.device_ptr(), d_ctrl, w, true, self.ring_cap, tc.qk_l2_clip_threshold as f32, tc.rel_l2_clip_threshold as f32, tc.log_scaling_alpha as f32, tc.log_scaling_n_floor as f32, eps)?;
                        Ok(())
                    })?;
                    time_op("07a_attn_global", stream, &mut || {
                        self.fast_k.flash_decode_splitk_global(stream, self.scratch.q, self.scratch.r, lw.rel_proj_t.device_ptr(), self.scratch.sinks, gkv.k_pages.device_ptr(), gkv.k_scales.device_ptr(), gkv.v_pages.device_ptr(), gkv.v_scales.device_ptr(), self.page_table.device_ptr(), d_pos, self.scratch.splitk_m, self.scratch.splitk_l, self.scratch.splitk_o, self.scratch.gate_attn, self.scratch.attn_out, w, 24, 8, g_splits, tc.rel_extent, attn_out_h16_scale)?;
                        Ok(())
                    })?;
                }
            } else {
                let s_idx = self.visit_to_swa[visit_idx].unwrap();
                let skv = &self.swa_kv[s_idx];
                if s_splits == 1 && wo_is_rowfp8 {
                    time_op("07b_attn_swa_fused", stream, &mut || {
                        self.fast_k.flash_decode_short_fused_qkvr_swa(stream, self.scratch.q, lw.q_clip_scale.device_ptr(), self.scratch.r, lw.rel_clip_scale.device_ptr(), self.scratch.k_raw, cs.k_hist.device_ptr(), k_sw_ptr, self.scratch.v_raw, cs.v_hist.device_ptr(), v_sw_ptr, lw.rel_proj_t.device_ptr(), self.scratch.sinks, skv.k_ring.device_ptr(), skv.k_scales.device_ptr(), skv.v_ring.device_ptr(), skv.v_scales.device_ptr(), d_pos, d_anc, self.scratch.gate_attn, self.scratch.attn_out, tc.sliding_window_size, self.ring_cap, tc.rel_extent, tc.qk_l2_clip_threshold as f32, tc.rel_l2_clip_threshold as f32, eps, attn_out_h16_scale)?;
                        Ok(())
                    })?;
                    deferred_kv_hist = true;
                } else {
                    time_op("06_fused_qkvr_kv", stream, &mut || {
                        self.fast_k.fused_qkvr_sconv_clip_kv_append(stream, self.scratch.q, lw.q_clip_scale.device_ptr(), self.scratch.r, lw.rel_clip_scale.device_ptr(), self.scratch.k_raw, cs.k_hist.device_ptr(), k_sw_ptr, 0, self.scratch.v_raw, cs.v_hist.device_ptr(), v_sw_ptr, 0, d_pos, d_anc, skv.k_ring.device_ptr(), skv.k_scales.device_ptr(), skv.v_ring.device_ptr(), skv.v_scales.device_ptr(), 0, d_ctrl, w, false, self.ring_cap, tc.qk_l2_clip_threshold as f32, tc.rel_l2_clip_threshold as f32, tc.log_scaling_alpha as f32, tc.log_scaling_n_floor as f32, eps)?;
                        Ok(())
                    })?;
                    time_op("07b_attn_swa", stream, &mut || {
                        self.fast_k.flash_decode_splitk_swa(stream, self.scratch.q, self.scratch.r, lw.rel_proj_t.device_ptr(), self.scratch.sinks, skv.k_ring.device_ptr(), skv.k_scales.device_ptr(), skv.v_ring.device_ptr(), skv.v_scales.device_ptr(), d_pos, self.scratch.splitk_m, self.scratch.splitk_l, self.scratch.splitk_o, self.scratch.gate_attn, self.scratch.attn_out, w, 24, 8, s_splits, tc.sliding_window_size, self.ring_cap, tc.rel_extent, attn_out_h16_scale)?;
                        Ok(())
                    })?;
                }
            }

            let blk_dst = if lw.is_boundary {
                let d = self.scratch.block_states.device_ptr() + (num_blocks * tok_bytes_f32) as u64;
                num_blocks += 1;
                d
            } else {
                0
            };
            if let DenseMatrix::RowFp8 { q_e4m3, row_scales, .. } = &lw.wo {
                let (kr, kh, vr, vh) = if deferred_kv_hist {
                    (self.scratch.k_raw, cs.k_hist.device_ptr(), self.scratch.v_raw, cs.v_hist.device_ptr())
                } else {
                    (0, 0, 0, 0)
                };
                time_op("08_wo_sconv_fused", stream, &mut || {
                    self.fast_k.gemv_rowfp8_h2_w1_sconv_resid(stream, self.scratch.attn_out, q_e4m3.device_ptr(), row_scales.device_ptr(), cs.attn_hist.device_ptr(), lw.attn_sconv.device_ptr(), d_anc, self.scratch.h.device_ptr(), blk_dst, self.scratch.residual.device_ptr(), d_ctrl, 0, kr, kh, vr, vh, 0, h, 3072)?;
                    Ok(())
                })?;
            } else {
                time_op("08_dense_wo", stream, &mut || {
                    self.dense_proj_bf16(stream, self.scratch.attn_out, &lw.wo, self.scratch.wo_out, w, h, 3072)?;
                    Ok(())
                })?;
                time_op("09_post_attn_sconv", stream, &mut || {
                    self.fast_k.fused_sconv4_resid_boundary(stream, self.scratch.wo_out, cs.attn_hist.device_ptr(), lw.attn_sconv.device_ptr(), d_anc, self.scratch.h.device_ptr(), blk_dst, self.scratch.residual.device_ptr(), d_ctrl, w, h)?;
                    Ok(())
                })?;
            }

            if !has_messages {
                time_op("02b_attn_res_norm", stream, &mut || {
                    self.fast_k.fused_attn_res_rmsnorm(stream, self.scratch.block_states.device_ptr(), self.scratch.residual.device_ptr(), self.weights.mlp_queries[layer_idx].device_ptr(), [lw.mlp_norm.device_ptr(), 0, 0], 0, [self.scratch.xq.device_ptr(), 0, 0], 0, false, w, h, num_blocks, 1, eps)?;
                    Ok(())
                })?;
                time_op("10_router_matvec", stream, &mut || {
                    self.fast_k.router_matvec_w1(stream, self.scratch.xq.device_ptr(), 0, 0, 0, 0, eps, lw.router_w.device_ptr(), self.fast.router_logits.device_ptr())?;
                    Ok(())
                })?;
            } else if let Some(cm) = &lw.controllers.as_ref().unwrap().mlp.rowfp8 {
                let mlp_msg = self.scratch.msgs.device_ptr() + (3 * tok_bytes_f32) as u64;
                let mg_concat_mlp = self.fast.mg_concat.device_ptr() + (3 * 2 * h * 2) as u64;
                time_op("02b_attn_res_norm", stream, &mut || {
                    self.fast_k.fused_attn_res_rmsnorm(stream, self.scratch.block_states.device_ptr(), self.scratch.residual.device_ptr(), self.weights.mlp_queries[layer_idx].device_ptr(), [0, 0, 0], self.scratch.attn_res_out, [0, 0, 0], mg_concat_mlp, false, w, h, num_blocks, 1, eps)?;
                    Ok(())
                })?;
                time_op("03_controllers_rowfp8", stream, &mut || {
                    self.fast_k.message_gate_multi_rowfp8(stream, [self.scratch.attn_res_out, 0, 0], mlp_msg, [cm.down_q.device_ptr(), 0, 0], [cm.down_s.device_ptr(), 0, 0], [cm.forget_q.device_ptr(), 0, 0], [cm.forget_s.device_ptr(), 0, 0], [cm.gain_q.device_ptr(), 0, 0], [cm.gain_s.device_ptr(), 0, 0], mg_concat_mlp, self.fast.mg_z3.device_ptr(), self.scratch.mg_tmp, self.fast.mg_sum_sq.device_ptr(), true, w, h, tc.loop_config.gate_rank, 1, eps)?;
                    Ok(())
                })?;
                time_op("10_router_matvec", stream, &mut || {
                    self.fast_k.router_matvec_w1(stream, 0, self.scratch.mg_tmp, self.fast.mg_sum_sq.device_ptr(), lw.mlp_norm.device_ptr(), self.scratch.xq.device_ptr(), eps, lw.router_w.device_ptr(), self.fast.router_logits.device_ptr())?;
                    Ok(())
                })?;
            } else {
                time_op("02b_attn_res_norm", stream, &mut || {
                    self.fast_k.fused_attn_res_rmsnorm(stream, self.scratch.block_states.device_ptr(), self.scratch.residual.device_ptr(), self.weights.mlp_queries[layer_idx].device_ptr(), [0, 0, 0], self.scratch.attn_res_out, [0, 0, 0], 0, false, w, h, num_blocks, 1, eps)?;
                    Ok(())
                })?;
                let ctrl = lw.controllers.as_ref().unwrap();
                let mlp_msg = self.scratch.msgs.device_ptr() + (3 * tok_bytes_f32) as u64;
                time_op("03_controllers", stream, &mut || {
                    self.fast_k.message_gate_multi_fast(stream, [self.scratch.attn_res_out, 0, 0], mlp_msg, [ctrl.mlp.down.device_ptr(), 0, 0], [ctrl.mlp.forget.device_ptr(), 0, 0], [ctrl.mlp.gain.device_ptr(), 0, 0], self.fast.mg_concat.device_ptr(), self.fast.mg_z3.device_ptr(), self.scratch.mg_tmp, w, h, tc.loop_config.gate_rank, 1, eps)?;
                    Ok(())
                })?;
                time_op("04_ctrl_rmsnorm", stream, &mut || {
                    self.fast_k.rmsnorm_multi_576_f32_to_bf16(stream, self.scratch.mg_tmp, [lw.mlp_norm.device_ptr(), 0, 0], [self.scratch.xq.device_ptr(), 0, 0], w, h, 1, eps)?;
                    Ok(())
                })?;
                time_op("10_router_matvec", stream, &mut || {
                    self.fast_k.router_matvec_w1(stream, self.scratch.xq.device_ptr(), 0, 0, 0, 0, eps, lw.router_w.device_ptr(), self.fast.router_logits.device_ptr())?;
                    Ok(())
                })?;
            }
            match &lw.experts {
                ExpertWeights::Nvfp4 { w13_q, w13_bases, w13_offs, w13_gs, w2_q, w2_bases, w2_offs, w2_gs, .. } => {
                    time_op("11a_moe_nvfp4_w13", stream, &mut || {
                        self.fast_k.decode1_nvfp4_4bit_w13_direct(stream, self.scratch.xq.device_ptr(), self.scratch.topk_idx.device_ptr(), self.fast.router_logits.device_ptr(), lw.router_bias.device_ptr(), self.scratch.topk_w.device_ptr(), tc.route_scale as f32, w13_q.device_ptr(), w13_bases.device_ptr(), w13_offs.device_ptr(), w13_gs.device_ptr(), self.scratch.moe_mid, h, inter)?;
                        Ok(())
                    })?;
                    time_op("11b_moe_nvfp4_w2", stream, &mut || {
                        self.fast_k.decode1_nvfp4_4bit_w2_flat(stream, self.scratch.moe_mid, self.scratch.topk_idx.device_ptr(), self.scratch.topk_w.device_ptr(), w2_q.device_ptr(), w2_bases.device_ptr(), w2_offs.device_ptr(), w2_gs.device_ptr(), cs.mlp_hist.device_ptr(), lw.mlp_sconv.device_ptr(), d_anc, self.scratch.residual.device_ptr(), self.scratch.h.device_ptr(), d_ctrl, h, inter)?;
                        Ok(())
                    })?;
                }
                ExpertWeights::Mxfp8 { w13_q, w13_s, w2_q, w2_s, .. } => {
                    time_op("11c_moe_mxfp8_fused", stream, &mut || {
                        self.fast_k.decode1_mxfp8_w13_direct(stream, self.scratch.xq.device_ptr(), self.scratch.topk_idx.device_ptr(), self.fast.router_logits.device_ptr(), lw.router_bias.device_ptr(), self.scratch.topk_w.device_ptr(), tc.route_scale as f32, w13_q.device_ptr(), w13_s.device_ptr(), self.scratch.moe_mid, h, inter)?;
                        self.fast_k.decode1_mxfp8_w2_flat(stream, self.scratch.moe_mid, self.scratch.topk_idx.device_ptr(), self.scratch.topk_w.device_ptr(), w2_q.device_ptr(), w2_s.device_ptr(), cs.mlp_hist.device_ptr(), lw.mlp_sconv.device_ptr(), d_anc, self.scratch.residual.device_ptr(), self.scratch.h.device_ptr(), d_ctrl, h, inter)?;
                        Ok(())
                    })?;
                }
            }
        }

        time_op("13_lm_head_argmax", stream, &mut || {
            self.fast_k.fused_attn_res_rmsnorm(stream, self.scratch.block_states.device_ptr(), self.scratch.h.device_ptr(), self.weights.output_query.device_ptr(), [self.weights.final_norm.device_ptr(), 0, 0], 0, [self.scratch.xq.device_ptr(), 0, 0], 0, false, w, h, num_blocks, 1, eps)?;
            self.lm_head_f32_softcap(stream, self.scratch.xq.device_ptr(), self.scratch.logits_f32, w)?;
            self.fast_k.argmax_and_advance(stream, self.scratch.logits_f32, self.fast.argmax_pv.device_ptr(), self.fast.argmax_pi.device_ptr(), d_ctrl, self.fast.slots.device_ptr(), tc.unpadded_vocab_size, w)?;
            Ok(())
        })?;

        // ONE single sync for the entire 48-visit zero-sync event timeline!
        self.stream.synchronize()?;
        let mut sums: HashMap<&'static str, f64> = HashMap::new();
        let mut counts: HashMap<&'static str, usize> = HashMap::new();
        let mut total_span_ms: f32 = 0.0;
        if let (Some(first), Some(last)) = (op_events.first(), op_events.last()) {
            unsafe {
                api.check("cuEventElapsedTime(span)", (api.cuEventElapsedTime)(&mut total_span_ms, first.1, last.2))?;
            }
        }
        for &(label, e_s, e_e) in &op_events {
            let mut ms: f32 = 0.0;
            unsafe {
                api.check("cuEventElapsedTime", (api.cuEventElapsedTime)(&mut ms, e_s, e_e))?;
                let _ = (api.cuEventDestroy_v2)(e_s);
                let _ = (api.cuEventDestroy_v2)(e_e);
            }
            *sums.entry(label).or_insert(0.0) += ms as f64;
            *counts.entry(label).or_insert(0) += 1;
        }

        if ctx_len == 128 {
            println!("\n--- Zero-Sync Cold-HBM Isolated Kernel Micro-Profile (rotated across 20-24 physical layers) ---");
            let bench_iso = |name: &str, bytes_per_call: f64, n_calls: usize, f: &mut dyn FnMut() -> Result<()>| -> Result<()> {
                f()?; // warmup
                self.stream.synchronize()?;
                unsafe { api.check("cuEventRecord", (api.cuEventRecord)(ev0, stream.raw()))?; }
                f()?;
                unsafe {
                    api.check("cuEventRecord", (api.cuEventRecord)(ev1, stream.raw()))?;
                    api.check("cuStreamSynchronize", (api.cuStreamSynchronize)(stream.raw()))?;
                    let mut ms: f32 = 0.0;
                    api.check("cuEventElapsedTime", (api.cuEventElapsedTime)(&mut ms, ev0, ev1))?;
                    let us = (ms as f64) * 1000.0 / (n_calls as f64);
                    let gbps = if bytes_per_call > 0.0 { bytes_per_call / (us * 1e3) } else { 0.0 };
                    println!("  {:<22} {:>6.2} us/call  ({:>6.1} GB/s)  [x48 = {:>5.3} ms]", name, us, gbps, us * 48.0 / 1000.0);
                }
                Ok(())
            };
            // 1. qkvgrs ZERO-SMEM pre-scaled H16 (24 layers x 4 = 96 calls, 19.88 MB/call!)
            bench_iso("qkvgrs_prescaled", 19.88e6, 96, &mut || {
                for _ in 0..4 {
                    for l in 0..24 {
                        let lw = &self.weights.layers[l];
                        let (wr_q_ptr, wr_s_ptr) = match &lw.wr_rowfp8 {
                            Some((q, s, _)) => (q.device_ptr(), s.device_ptr()),
                            None => (lw.wr.device_ptr(), 0u64),
                        };
                        if let (
                            DenseMatrix::RowFp8 { q_e4m3: wqq, row_scales: wqs, .. },
                            DenseMatrix::RowFp8 { q_e4m3: wkq, row_scales: wks, .. },
                            DenseMatrix::RowFp8 { q_e4m3: wvq, row_scales: wvs, .. },
                            DenseMatrix::RowFp8 { q_e4m3: wgq, row_scales: wgs, .. },
                        ) = (&lw.wq, &lw.wk, &lw.wv, &lw.gate_attn) {
                            self.fast_k.fused_attn_proj_rowfp8_h2_w1(stream, self.scratch.xq.device_ptr(), self.scratch.xq.device_ptr(), self.scratch.xq.device_ptr(), true, 0, 0, 0, 0, 0, eps, wqq.device_ptr(), wqs.device_ptr(), wkq.device_ptr(), wks.device_ptr(), wvq.device_ptr(), wvs.device_ptr(), wgq.device_ptr(), wgs.device_ptr(), wr_q_ptr, wr_s_ptr, lw.sink_proj.device_ptr(), 0, 0, self.scratch.q, self.scratch.k_raw, self.scratch.v_raw, self.scratch.gate_attn, self.scratch.r, self.scratch.sinks, 0, 0)?;
                        }
                    }
                }
                Ok(())
            })?;
            // 2. wo 1152-CTA x 64-thread (24 layers x 4 = 96 calls, 7.08 MB/call)
            bench_iso("wo_1152cta_sconv", 7.08e6, 96, &mut || {
                for _ in 0..4 {
                    for l in 0..24 {
                        let lw = &self.weights.layers[l];
                        let cs = &self.conv_states[l];
                        if let DenseMatrix::RowFp8 { q_e4m3, row_scales, .. } = &lw.wo {
                            self.fast_k.gemv_rowfp8_h2_w1_sconv_resid(stream, self.scratch.attn_out, q_e4m3.device_ptr(), row_scales.device_ptr(), cs.attn_hist.device_ptr(), lw.attn_sconv.device_ptr(), d_anc, self.scratch.h.device_ptr(), 0, self.scratch.residual.device_ptr(), d_ctrl, 0, self.scratch.k_raw, cs.k_hist.device_ptr(), self.scratch.v_raw, cs.v_hist.device_ptr(), 0, h, 3072)?;
                        }
                    }
                }
                Ok(())
            })?;
            // 3. NVFP4 MoE w13 576-CTA + fused warp-0 top-8 (20 layers x 4 = 80 calls, 22.56 MB/call)
            bench_iso("moe_nvfp4_w13_576", 22.56e6, 80, &mut || {
                for _ in 0..4 {
                    for l in 0..20 {
                        let lw = &self.weights.layers[l];
                        if let ExpertWeights::Nvfp4 { w13_q, w13_bases, w13_offs, w13_gs, .. } = &lw.experts {
                            self.fast_k.decode1_nvfp4_4bit_w13_direct(stream, self.scratch.xq.device_ptr(), self.scratch.topk_idx.device_ptr(), self.fast.router_logits.device_ptr(), lw.router_bias.device_ptr(), self.scratch.topk_w.device_ptr(), tc.route_scale as f32, w13_q.device_ptr(), w13_bases.device_ptr(), w13_offs.device_ptr(), w13_gs.device_ptr(), self.scratch.moe_mid, h, inter)?;
                        }
                    }
                }
                Ok(())
            })?;
            // 4. NVFP4 MoE w2 576-CTA (20 layers x 4 = 80 calls, 11.28 MB/call)
            bench_iso("moe_nvfp4_w2_576", 11.28e6, 80, &mut || {
                for _ in 0..4 {
                    for l in 0..20 {
                        let lw = &self.weights.layers[l];
                        let cs = &self.conv_states[l];
                        if let ExpertWeights::Nvfp4 { w2_q, w2_bases, w2_offs, w2_gs, .. } = &lw.experts {
                            self.fast_k.decode1_nvfp4_4bit_w2_flat(stream, self.scratch.moe_mid, self.scratch.topk_idx.device_ptr(), self.scratch.topk_w.device_ptr(), w2_q.device_ptr(), w2_bases.device_ptr(), w2_offs.device_ptr(), w2_gs.device_ptr(), cs.mlp_hist.device_ptr(), lw.mlp_sconv.device_ptr(), d_anc, self.scratch.residual.device_ptr(), self.scratch.h.device_ptr(), d_ctrl, h, inter)?;
                        }
                    }
                }
                Ok(())
            })?;
            // 5. Router MatVec 64-CTA ZERO-SMEM/ZERO-ATOMIC (24 layers x 8 = 192 calls, 0.59 MB/call)
            bench_iso("router_matvec_64cta", 0.59e6, 192, &mut || {
                for _ in 0..8 {
                    for l in 0..24 {
                        let lw = &self.weights.layers[l];
                        self.fast_k.router_matvec_w1(stream, self.scratch.xq.device_ptr(), 0, 0, 0, 0, eps, lw.router_w.device_ptr(), self.fast.router_logits.device_ptr())?;
                    }
                }
                Ok(())
            })?;
            // 5c. MessageGate 3x RowFP8 down+apply (12 core layers x 8 = 96 calls, 1.77 MB/call)
            bench_iso("mg_rowfp8_3x", 1.77e6, 96, &mut || {
                for _ in 0..8 {
                    for l in 6..18 {
                        let ctrl = self.weights.layers[l].controllers.as_ref().unwrap();
                        if let (Some(ca), Some(ck), Some(cv)) = (&ctrl.attn.rowfp8, &ctrl.k.rowfp8, &ctrl.v.rowfp8) {
                            self.fast_k.message_gate_multi_rowfp8(stream, [self.scratch.attn_res_out; 3], self.scratch.msgs.device_ptr(),
                                [ca.down_q.device_ptr(), ck.down_q.device_ptr(), cv.down_q.device_ptr()],
                                [ca.down_s.device_ptr(), ck.down_s.device_ptr(), cv.down_s.device_ptr()],
                                [ca.forget_q.device_ptr(), ck.forget_q.device_ptr(), cv.forget_q.device_ptr()],
                                [ca.forget_s.device_ptr(), ck.forget_s.device_ptr(), cv.forget_s.device_ptr()],
                                [ca.gain_q.device_ptr(), ck.gain_q.device_ptr(), cv.gain_q.device_ptr()],
                                [ca.gain_s.device_ptr(), ck.gain_s.device_ptr(), cv.gain_s.device_ptr()],
                                self.fast.mg_concat.device_ptr(), self.fast.mg_z3.device_ptr(), self.scratch.mg_tmp,
                                self.fast.mg_sum_sq.device_ptr(), true, 1, h, tc.loop_config.gate_rank, 3, eps)?;
                        }
                    }
                }
                Ok(())
            })?;
            // 5d. MessageGate 1x RowFP8 down+apply (12 core layers x 8 = 96 calls, 0.59 MB/call)
            bench_iso("mg_rowfp8_1x", 0.59e6, 96, &mut || {
                for _ in 0..8 {
                    for l in 6..18 {
                        let ctrl = self.weights.layers[l].controllers.as_ref().unwrap();
                        if let Some(cm) = &ctrl.mlp.rowfp8 {
                            self.fast_k.message_gate_multi_rowfp8(stream, [self.scratch.attn_res_out, 0, 0], self.scratch.msgs.device_ptr(),
                                [cm.down_q.device_ptr(), 0, 0], [cm.down_s.device_ptr(), 0, 0],
                                [cm.forget_q.device_ptr(), 0, 0], [cm.forget_s.device_ptr(), 0, 0],
                                [cm.gain_q.device_ptr(), 0, 0], [cm.gain_s.device_ptr(), 0, 0],
                                self.fast.mg_concat.device_ptr(), self.fast.mg_z3.device_ptr(), self.scratch.mg_tmp,
                                self.fast.mg_sum_sq.device_ptr(), true, 1, h, tc.loop_config.gate_rank, 1, eps)?;
                        }
                    }
                }
                Ok(())
            })?;
            // 5e. 02a_cp_and_attnres (96 calls)
            bench_iso("02a_cp_attnres", 0.05e6, 96, &mut || {
                for _ in 0..8 {
                    for ll in 0..12 {
                        self.fast_k.fused_cross_pass_and_attn_res(stream, self.scratch.prev_block.device_ptr(), self.scratch.prev_h.device_ptr(), self.weights.cross_pass_queries[ll].device_ptr(), self.scratch.msgs.device_ptr(), self.scratch.block_states.device_ptr(), self.scratch.h.device_ptr(), self.weights.attn_queries[5 + ll].device_ptr(), self.scratch.attn_res_out, self.fast.mg_concat.device_ptr(), 1, h, 3, 1, eps)?;
                    }
                }
                Ok(())
            })?;
            // 5f. 02b_attn_res_norm (96 calls)
            bench_iso("02b_attn_res_norm", 0.05e6, 96, &mut || {
                for _ in 0..4 {
                    for l in 1..24 {
                        let nw = match &self.weights.layers[l].attn_norm {
                            AttnNormWeights::Shared(w) => w.device_ptr(),
                            AttnNormWeights::Separate { q, .. } => q.device_ptr(),
                        };
                        self.fast_k.fused_attn_res_rmsnorm(stream, self.scratch.block_states.device_ptr(), self.scratch.h.device_ptr(), self.weights.attn_queries[l - 1].device_ptr(), [nw, 0, 0], 0, [self.scratch.xq.device_ptr(), 0, 0], 0, true, 1, h, 3, 1, eps)?;
                    }
                }
                Ok(())
            })?;
            // 5g. 06_fused_qkvr_kv (160 calls)
            bench_iso("06_fused_qkvr_kv", 0.05e6, 160, &mut || {
                for _ in 0..4 {
                    for s_idx in 0..40 {
                        let skv = &self.swa_kv[s_idx];
                        let lw = &self.weights.layers[0];
                        let cs = &self.conv_states[0];
                        let (k_sw, v_sw) = match &lw.kv_sconv {
                            KvSConvWeights::Static { k_w, v_w } => (k_w.device_ptr(), v_w.device_ptr()),
                            KvSConvWeights::Dynamic { k_static, v_static, .. } => (k_static.device_ptr(), v_static.device_ptr()),
                        };
                        self.fast_k.fused_qkvr_sconv_clip_kv_append(stream, self.scratch.q, lw.q_clip_scale.device_ptr(), self.scratch.r, lw.rel_clip_scale.device_ptr(), self.scratch.k_raw, cs.k_hist.device_ptr(), k_sw, 0, self.scratch.v_raw, cs.v_hist.device_ptr(), v_sw, 0, d_pos, d_anc, skv.k_ring.device_ptr(), skv.k_scales.device_ptr(), skv.v_ring.device_ptr(), skv.v_scales.device_ptr(), 0, d_ctrl, 1, false, self.ring_cap, tc.qk_l2_clip_threshold as f32, tc.rel_l2_clip_threshold as f32, tc.log_scaling_alpha as f32, tc.log_scaling_n_floor as f32, eps)?;
                    }
                }
                Ok(())
            })?;
            // 6. SWA fused qkvr + attn @ ctx=128 (40 visits x 4 = 160 calls)
            bench_iso("attn_swa_fused_128", 0.26e6, 160, &mut || {
                for _ in 0..4 {
                    for s_idx in 0..40 {
                        let skv = &self.swa_kv[s_idx];
                        let lw = &self.weights.layers[0];
                        let cs = &self.conv_states[0];
                        let (k_sw, v_sw) = match &lw.kv_sconv {
                            KvSConvWeights::Static { k_w, v_w } => (k_w.device_ptr(), v_w.device_ptr()),
                            KvSConvWeights::Dynamic { k_static, v_static, .. } => (k_static.device_ptr(), v_static.device_ptr()),
                        };
                        self.fast_k.flash_decode_short_fused_qkvr_swa(stream, self.scratch.q, lw.q_clip_scale.device_ptr(), self.scratch.r, lw.rel_clip_scale.device_ptr(), self.scratch.k_raw, cs.k_hist.device_ptr(), k_sw, self.scratch.v_raw, cs.v_hist.device_ptr(), v_sw, lw.rel_proj_t.device_ptr(), self.scratch.sinks, skv.k_ring.device_ptr(), skv.k_scales.device_ptr(), skv.v_ring.device_ptr(), skv.v_scales.device_ptr(), d_pos, d_anc, self.scratch.gate_attn, self.scratch.attn_out, tc.sliding_window_size, self.ring_cap, tc.rel_extent, tc.qk_l2_clip_threshold as f32, tc.rel_l2_clip_threshold as f32, eps, 1.0 / 128.0)?;
                    }
                }
                Ok(())
            })?;
            // 7. MXFP8 MoE w13 & w2 (4 layers x 8 = 32 calls)
            bench_iso("moe_mxfp8_w13", 43.79e6, 32, &mut || {
                for _ in 0..8 {
                    for l in 20..24 {
                        let lw = &self.weights.layers[l];
                        if let ExpertWeights::Mxfp8 { w13_q, w13_s, .. } = &lw.experts {
                            self.fast_k.decode1_mxfp8_w13_direct(stream, self.scratch.xq.device_ptr(), self.scratch.topk_idx.device_ptr(), self.fast.router_logits.device_ptr(), lw.router_bias.device_ptr(), self.scratch.topk_w.device_ptr(), tc.route_scale as f32, w13_q.device_ptr(), w13_s.device_ptr(), self.scratch.moe_mid, h, inter)?;
                        }
                    }
                }
                Ok(())
            })?;
            bench_iso("moe_mxfp8_w2", 21.90e6, 32, &mut || {
                for _ in 0..8 {
                    for l in 20..24 {
                        let lw = &self.weights.layers[l];
                        let cs = &self.conv_states[l];
                        if let ExpertWeights::Mxfp8 { w2_q, w2_s, .. } = &lw.experts {
                            self.fast_k.decode1_mxfp8_w2_flat(stream, self.scratch.moe_mid, self.scratch.topk_idx.device_ptr(), self.scratch.topk_w.device_ptr(), w2_q.device_ptr(), w2_s.device_ptr(), cs.mlp_hist.device_ptr(), lw.mlp_sconv.device_ptr(), d_anc, self.scratch.residual.device_ptr(), self.scratch.h.device_ptr(), d_ctrl, h, inter)?;
                        }
                    }
                }
                Ok(())
            })?;
            // 8. LM Head (16 calls)
            bench_iso("lm_head_only", 244.9e6, 16, &mut || {
                for _ in 0..16 {
                    self.lm_head_f32_softcap(stream, self.scratch.xq.device_ptr(), self.scratch.logits_f32, 1)?;
                }
                Ok(())
            })?;
        }

        unsafe {
            let _ = (api.cuEventDestroy_v2)(ev0);
            let _ = (api.cuEventDestroy_v2)(ev1);
        }

        let mut keys: Vec<&'static str> = sums.keys().copied().collect();
        keys.sort();
        let total: f64 = sums.values().sum();
        println!("\n--- TRUE ZERO-SYNC W=1 Timeline Breakdown (ctx={ctx_len}, G{g_splits}/S{s_splits}, total span={total_span_ms:.3} ms) ---");
        for k in keys {
            let ms = sums[k];
            let cnt = counts[k];
            println!("  {:<22} {:>7.3} ms ({:>5.1}%)  [{:>3} calls, {:>6.2} us/call]", k, ms, 100.0 * ms / total, cnt, ms * 1000.0 / cnt as f64);
        }
        println!("  {:<22} {:>7.3} ms (span={:.3} ms, gap={:+.3} ms) -> {:.1} tok/s", "SUM of ops", total, total_span_ms, total_span_ms as f64 - total, 1000.0 / total_span_ms as f64);
        Ok(())
    }

    /// Profile exact per-component GPU time (zero-sync cuEventRecord timeline) for batch W > 1 (W=8, 12, 16)
    /// on real tokens so `|union E|` matches production speculative verification!
    pub fn profile_decode_batch(&mut self, tokens: &[u32], ctx_len: usize, g_splits: usize, s_splits: usize) -> Result<()> {
        let w = tokens.len();
        assert!((2..=16).contains(&w));
        self.reset_state()?;
        self.seed_synthetic_context(ctx_len)?;
        self.prepare_decode_ctrl(tokens, 4)?;

        let api = self.ctx.driver_api();
        let make_ev = || -> Result<crate::ffi::CUevent> {
            let mut ev: crate::ffi::CUevent = std::ptr::null_mut();
            unsafe { api.check("cuEventCreate", (api.cuEventCreate)(&mut ev, 0))?; }
            Ok(ev)
        };
        let mut op_events: Vec<(&'static str, crate::ffi::CUevent, crate::ffi::CUevent)> = Vec::with_capacity(900);
        let mut time_op = |label: &'static str, stream: &CudaStream, f: &mut dyn FnMut() -> Result<()>| -> Result<()> {
            let e_s = make_ev()?;
            let e_e = make_ev()?;
            unsafe { api.check("cuEventRecord", (api.cuEventRecord)(e_s, stream.raw()))?; }
            f()?;
            unsafe { api.check("cuEventRecord", (api.cuEventRecord)(e_e, stream.raw()))?; }
            op_events.push((label, e_s, e_e));
            Ok(())
        };

        // Warmup 1 step first
        self.emit_decode_step_fast(&self.stream, w, g_splits, s_splits, false)?;
        self.stream.synchronize()?;

        let tc = &self.cfg.text_config;
        let h = tc.hidden_size;
        let inter = tc.intermediate_size;
        let eps = tc.rms_norm_eps as f32;
        let tok_bytes_f32 = w * h * 4;
        let d_toks = self.scratch.tok_ids.device_ptr();
        let d_pos = self.scratch.pos_ids.device_ptr();
        let d_anc = self.scratch.ancestors.device_ptr();
        let d_ctrl = self.fast.ctrl.device_ptr();
        let stream = &self.stream;

        time_op("01_unpack_embed", stream, &mut || {
            self.fast_k.step_unpack_slots(stream, self.fast.slots.device_ptr(), d_toks, d_pos, d_anc, w)?;
            self.elem_k.embed_norm_lookup(stream, d_toks, self.weights.embed.device_ptr(), self.weights.embed_norm.device_ptr(), self.scratch.h.device_ptr(), w, h, eps)?;
            Ok(())
        })?;

        let mut num_blocks = 0usize;
        let visit_schedule: Vec<(usize, usize, bool)> = {
            let mut v = Vec::with_capacity(48);
            for l in 0..6 { v.push((l, l, false)); }
            for l in 6..18 { v.push((l, l, false)); }
            for pass in 1..3 {
                for ll in 0..12 { v.push((6 + ll, 6 + pass * 12 + ll, true)); }
            }
            for l in 18..24 { v.push((l, 42 + (l - 18), false)); }
            v
        };

        for (idx, &(layer_idx, visit_idx, has_messages)) in visit_schedule.iter().enumerate() {
            if idx == 6 {
                self.ctx.memcpy_dtod_async(stream, self.scratch.pre_loop_h.device_ptr(), self.scratch.h.device_ptr(), tok_bytes_f32)?;
            }
            if idx == 18 || idx == 30 {
                let prev_blk_src = self.scratch.block_states.device_ptr() + (2 * tok_bytes_f32) as u64;
                self.ctx.memcpy_dtod_async(stream, self.scratch.prev_block.device_ptr(), prev_blk_src, tok_bytes_f32)?;
                self.ctx.memcpy_dtod_async(stream, self.scratch.prev_h.device_ptr(), self.scratch.h.device_ptr(), tok_bytes_f32)?;
                self.ctx.memcpy_dtod_async(stream, self.scratch.h.device_ptr(), self.scratch.pre_loop_h.device_ptr(), tok_bytes_f32)?;
                num_blocks = 1;
            }
            let lw = &self.weights.layers[layer_idx];
            let cs = &self.conv_states[visit_idx];

            let (bwq, _bwk, _bwv, _bwo) = self.attn_mats(layer_idx);
            let is_rowfp8_dense = matches!(bwq, DenseMatrix::RowFp8 { .. });
            let (xq_ptr, xk_ptr, xv_ptr) = if !has_messages {
                if layer_idx == 0 {
                    let AttnNormWeights::Shared(nw) = &lw.attn_norm else { unreachable!() };
                    let mode = if is_rowfp8_dense { 3 } else { 0 };
                    time_op("02b_attn_res_norm", stream, &mut || {
                        self.fast_k.rmsnorm_multi_576_f32_to_out(stream, self.scratch.h.device_ptr(), [nw.device_ptr(), 0, 0], [self.scratch.xq.device_ptr(), 0, 0], mode, w, h, 1, eps)?;
                        Ok(())
                    })?;
                    let p = self.scratch.xq.device_ptr();
                    (p, p, p)
                } else {
                    let mode = if is_rowfp8_dense { 3 } else { 0 };
                    match &lw.attn_norm {
                        AttnNormWeights::Shared(nw) => {
                            time_op("02b_attn_res_norm", stream, &mut || {
                                self.fast_k.fused_attn_res_rmsnorm_mode(stream, self.scratch.block_states.device_ptr(), self.scratch.h.device_ptr(), self.weights.attn_queries[layer_idx - 1].device_ptr(), [nw.device_ptr(), 0, 0], 0, [self.scratch.xq.device_ptr(), 0, 0], 0, mode, w, h, num_blocks, 1, eps)?;
                                Ok(())
                            })?;
                            let p = self.scratch.xq.device_ptr();
                            (p, p, p)
                        }
                        AttnNormWeights::Separate { q, k, v } => {
                            time_op("02b_attn_res_norm", stream, &mut || {
                                self.fast_k.fused_attn_res_rmsnorm_mode(stream, self.scratch.block_states.device_ptr(), self.scratch.h.device_ptr(), self.weights.attn_queries[layer_idx - 1].device_ptr(), [q.device_ptr(), k.device_ptr(), v.device_ptr()], 0, [self.scratch.xq.device_ptr(), self.scratch.xk, self.scratch.xv], 0, mode, w, h, num_blocks, 3, eps)?;
                                Ok(())
                            })?;
                            (self.scratch.xq.device_ptr(), self.scratch.xk, self.scratch.xv)
                        }
                    }
                }
            } else {
                let nq = if lw.is_global { 3 } else { 1 };
                let ll = layer_idx - 6;
                let ctrl = lw.controllers.as_ref().unwrap();
                let nws = match &lw.attn_norm {
                    AttnNormWeights::Shared(nw) => { let p = nw.device_ptr(); [p, p, p] }
                    AttnNormWeights::Separate { q, k, v } => [q.device_ptr(), k.device_ptr(), v.device_ptr()],
                };
                let mg_concat_ptr = if ctrl.attn.rowfp8.is_some() { self.fast.mg_concat.device_ptr() } else { 0 };
                time_op("02a_cp_and_attnres", stream, &mut || {
                    self.fast_k.fused_cross_pass_and_attn_res(stream, self.scratch.prev_block.device_ptr(), self.scratch.prev_h.device_ptr(), self.weights.cross_pass_queries[ll].device_ptr(), self.scratch.msgs.device_ptr(), self.scratch.block_states.device_ptr(), self.scratch.h.device_ptr(), self.weights.attn_queries[layer_idx - 1].device_ptr(), self.scratch.attn_res_out, mg_concat_ptr, w, h, num_blocks, nq, eps)?;
                    Ok(())
                })?;
                let base = self.scratch.attn_res_out;
                let (hq_in, hk_in, hv_in) = if lw.is_global {
                    (base, base + tok_bytes_f32 as u64, base + (2 * tok_bytes_f32) as u64)
                } else {
                    (base, base, base)
                };
                let msg_base = self.scratch.msgs.device_ptr();
                let out_base = self.scratch.mg_tmp;
                if let (Some(ca), Some(ck), Some(cv)) = (&ctrl.attn.rowfp8, &ctrl.k.rowfp8, &ctrl.v.rowfp8) {
                    let mode = if is_rowfp8_dense { 3 } else { 0 };
                    time_op("03_controllers", stream, &mut || {
                        self.fast_k.mg_weight_reused_rowfp8_batch(stream, [hq_in, hk_in, hv_in], msg_base,
                            self.fast.mg_concat.device_ptr(), self.fast.mg_z3.device_ptr(),
                            [ca.down_q.device_ptr(), ck.down_q.device_ptr(), cv.down_q.device_ptr()],
                            [ca.down_s.device_ptr(), ck.down_s.device_ptr(), cv.down_s.device_ptr()],
                            [ca.forget_q.device_ptr(), ck.forget_q.device_ptr(), cv.forget_q.device_ptr()],
                            [ca.forget_s.device_ptr(), ck.forget_s.device_ptr(), cv.forget_s.device_ptr()],
                            [ca.gain_q.device_ptr(), ck.gain_q.device_ptr(), cv.gain_q.device_ptr()],
                            [ca.gain_s.device_ptr(), ck.gain_s.device_ptr(), cv.gain_s.device_ptr()],
                            out_base, 0, w, 3)?;
                        Ok(())
                    })?;
                    time_op("04_ctrl_rmsnorm", stream, &mut || {
                        self.fast_k.rmsnorm_multi_576_f32_to_out(stream, out_base, nws, [self.scratch.xq.device_ptr(), self.scratch.xk, self.scratch.xv], mode, w, h, 3, eps)?;
                        Ok(())
                    })?;
                } else {
                    time_op("03_controllers", stream, &mut || {
                        self.fast_k.message_gate_multi_fast(stream, [hq_in, hk_in, hv_in], msg_base,
                            [ctrl.attn.down.device_ptr(), ctrl.k.down.device_ptr(), ctrl.v.down.device_ptr()],
                            [ctrl.attn.forget.device_ptr(), ctrl.k.forget.device_ptr(), ctrl.v.forget.device_ptr()],
                            [ctrl.attn.gain.device_ptr(), ctrl.k.gain.device_ptr(), ctrl.v.gain.device_ptr()],
                            self.fast.mg_concat.device_ptr(), self.fast.mg_z3.device_ptr(), out_base, w, h, tc.loop_config.gate_rank, 3, eps)?;
                        Ok(())
                    })?;
                    time_op("04_ctrl_rmsnorm", stream, &mut || {
                        self.fast_k.rmsnorm_multi_576_f32_to_out(stream, out_base, nws, [self.scratch.xq.device_ptr(), self.scratch.xk, self.scratch.xv], 0, w, h, 3, eps)?;
                        Ok(())
                    })?;
                }
                (self.scratch.xq.device_ptr(), self.scratch.xk, self.scratch.xv)
            };

            let (k_proj_ptr, v_proj_ptr) = match &lw.kv_sconv {
                KvSConvWeights::Static { .. } => (0u64, 0u64),
                KvSConvWeights::Dynamic { k_proj, v_proj, .. } => (k_proj.device_ptr(), v_proj.device_ptr()),
            };
            let (wr_q_ptr, wr_s_ptr) = match &lw.wr_rowfp8 {
                Some((q, s, _)) => (q.device_ptr(), s.device_ptr()),
                None => (lw.wr.device_ptr(), 0u64),
            };
            let mut dyn_kv_fused = false;
            time_op("05_dense_qkvgrs", stream, &mut || {
                if let (
                    DenseMatrix::RowFp8 { q_e4m3: wqq, row_scales: wqs, .. },
                    DenseMatrix::RowFp8 { q_e4m3: wkq, row_scales: wks, .. },
                    DenseMatrix::RowFp8 { q_e4m3: wvq, row_scales: wvs, .. },
                    DenseMatrix::RowFp8 { q_e4m3: wgq, row_scales: wgs, .. },
                ) = (&lw.wq, &lw.wk, &lw.wv, &lw.gate_attn) {
                    self.fast_k.fused_attn_proj_rowfp8_h2_batch(stream, xq_ptr, xk_ptr, xv_ptr, wqq.device_ptr(), wqs.device_ptr(), wkq.device_ptr(), wks.device_ptr(), wvq.device_ptr(), wvs.device_ptr(), wgq.device_ptr(), wgs.device_ptr(), wr_q_ptr, wr_s_ptr, lw.sink_proj.device_ptr(), k_proj_ptr, v_proj_ptr, self.scratch.q, self.scratch.k_raw, self.scratch.v_raw, self.scratch.gate_attn, self.scratch.r, self.scratch.sinks, self.scratch.dyn_w, self.scratch.dyn_w_v, w)?;
                    dyn_kv_fused = true;
                } else {
                    self.dense_proj_bf16(stream, xq_ptr, &lw.wq, self.scratch.q, w, 3072, h)?;
                    self.dense_proj_bf16(stream, xk_ptr, &lw.wk, self.scratch.k_raw, w, 1024, h)?;
                    self.dense_proj_bf16(stream, xv_ptr, &lw.wv, self.scratch.v_raw, w, 1024, h)?;
                    self.dense_proj_bf16(stream, xq_ptr, &lw.gate_attn, self.scratch.gate_attn, w, 3072, h)?;
                    self.fast_k.gemv_bf16_fast_to_bf16(stream, xq_ptr, lw.wr.device_ptr(), self.scratch.r, w, 384, h)?;
                    self.fast_k.gemv_bf16_fast_to_f32(stream, xq_ptr, lw.sink_proj.device_ptr(), self.scratch.sinks, w, 24, h)?;
                }
                Ok(())
            })?;

            let (k_sw_ptr, v_sw_ptr) = match &lw.kv_sconv {
                KvSConvWeights::Static { k_w, v_w } => (k_w.device_ptr(), v_w.device_ptr()),
                KvSConvWeights::Dynamic { k_static, k_proj, v_static, v_proj } => {
                    if !dyn_kv_fused {
                        time_op("05b_dyn_kv_proj", stream, &mut || {
                            self.fast_k.gemv_bf16_fast_to_f32(stream, xk_ptr, k_proj.device_ptr(), self.scratch.dyn_w, w, 32, h)?;
                            self.fast_k.gemv_bf16_fast_to_f32(stream, xv_ptr, v_proj.device_ptr(), self.scratch.dyn_w_v, w, 32, h)?;
                            Ok(())
                        })?;
                    }
                    (k_static.device_ptr(), v_static.device_ptr())
                }
            };
            let attn_out_h16_scale: f32 = if matches!(lw.wo, DenseMatrix::RowFp8 { .. }) { 1.0 } else { 0.0 };

            if let Some(g_idx) = self.visit_to_global[visit_idx] {
                let gkv = &self.global_kv[g_idx];
                time_op("06_fused_qkvr_kv", stream, &mut || {
                    self.fast_k.fused_qkvr_sconv_clip_kv_append(stream, self.scratch.q, lw.q_clip_scale.device_ptr(), self.scratch.r, lw.rel_clip_scale.device_ptr(), self.scratch.k_raw, cs.k_hist.device_ptr(), k_sw_ptr, self.scratch.dyn_w, self.scratch.v_raw, cs.v_hist.device_ptr(), v_sw_ptr, self.scratch.dyn_w_v, d_pos, d_anc, gkv.k_pages.device_ptr(), gkv.k_scales.device_ptr(), gkv.v_pages.device_ptr(), gkv.v_scales.device_ptr(), self.page_table.device_ptr(), d_ctrl, w, true, self.ring_cap, tc.qk_l2_clip_threshold as f32, tc.rel_l2_clip_threshold as f32, tc.log_scaling_alpha as f32, tc.log_scaling_n_floor as f32, eps)?;
                    Ok(())
                })?;
                time_op("07a_attn_global", stream, &mut || {
                    self.fast_k.flash_decode_splitk_global(stream, self.scratch.q, self.scratch.r, lw.rel_proj_t.device_ptr(), self.scratch.sinks, gkv.k_pages.device_ptr(), gkv.k_scales.device_ptr(), gkv.v_pages.device_ptr(), gkv.v_scales.device_ptr(), self.page_table.device_ptr(), d_pos, self.scratch.splitk_m, self.scratch.splitk_l, self.scratch.splitk_o, self.scratch.gate_attn, self.scratch.attn_out, w, 24, 8, g_splits, tc.rel_extent, attn_out_h16_scale)?;
                    Ok(())
                })?;
            } else {
                let s_idx = self.visit_to_swa[visit_idx].unwrap();
                let skv = &self.swa_kv[s_idx];
                time_op("06_fused_qkvr_kv", stream, &mut || {
                    self.fast_k.fused_qkvr_sconv_clip_kv_append(stream, self.scratch.q, lw.q_clip_scale.device_ptr(), self.scratch.r, lw.rel_clip_scale.device_ptr(), self.scratch.k_raw, cs.k_hist.device_ptr(), k_sw_ptr, 0, self.scratch.v_raw, cs.v_hist.device_ptr(), v_sw_ptr, 0, d_pos, d_anc, skv.k_ring.device_ptr(), skv.k_scales.device_ptr(), skv.v_ring.device_ptr(), skv.v_scales.device_ptr(), 0, d_ctrl, w, false, self.ring_cap, tc.qk_l2_clip_threshold as f32, tc.rel_l2_clip_threshold as f32, tc.log_scaling_alpha as f32, tc.log_scaling_n_floor as f32, eps)?;
                    Ok(())
                })?;
                time_op("07b_attn_swa", stream, &mut || {
                    self.fast_k.flash_decode_splitk_swa(stream, self.scratch.q, self.scratch.r, lw.rel_proj_t.device_ptr(), self.scratch.sinks, skv.k_ring.device_ptr(), skv.k_scales.device_ptr(), skv.v_ring.device_ptr(), skv.v_scales.device_ptr(), d_pos, self.scratch.splitk_m, self.scratch.splitk_l, self.scratch.splitk_o, self.scratch.gate_attn, self.scratch.attn_out, w, 24, 8, s_splits, tc.sliding_window_size, self.ring_cap, tc.rel_extent, attn_out_h16_scale)?;
                    Ok(())
                })?;
            }

            let blk_dst = if lw.is_boundary {
                let d = self.scratch.block_states.device_ptr() + (num_blocks * tok_bytes_f32) as u64;
                num_blocks += 1;
                d
            } else {
                0
            };
            if let DenseMatrix::RowFp8 { q_e4m3, row_scales, .. } = &lw.wo {
                time_op("08_wo_sconv_fused", stream, &mut || {
                    self.fast_k.wo_rowfp8_h2_batch_sconv_resid(stream, self.scratch.attn_out, q_e4m3.device_ptr(), row_scales.device_ptr(), cs.attn_hist.device_ptr(), lw.attn_sconv.device_ptr(), d_anc, self.scratch.h.device_ptr(), blk_dst, self.scratch.residual.device_ptr(), d_ctrl, self.scratch.k_raw, cs.k_hist.device_ptr(), self.scratch.v_raw, cs.v_hist.device_ptr(), w, h, 3072)?;
                    Ok(())
                })?;
            } else {
                time_op("08_dense_wo", stream, &mut || {
                    self.dense_proj_bf16(stream, self.scratch.attn_out, &lw.wo, self.scratch.wo_out, w, h, 3072)?;
                    Ok(())
                })?;
                time_op("09_post_attn_sconv", stream, &mut || {
                    self.fast_k.fused_sconv4_resid_boundary(stream, self.scratch.wo_out, cs.attn_hist.device_ptr(), lw.attn_sconv.device_ptr(), d_anc, self.scratch.h.device_ptr(), blk_dst, self.scratch.residual.device_ptr(), d_ctrl, w, h)?;
                    Ok(())
                })?;
            }

            let mut inline_mlp_norm = false;
            if !has_messages {
                time_op("02b_attn_res_norm", stream, &mut || {
                    self.fast_k.fused_attn_res_rmsnorm_mode(stream, self.scratch.block_states.device_ptr(), self.scratch.residual.device_ptr(), self.weights.mlp_queries[layer_idx].device_ptr(), [lw.mlp_norm.device_ptr(), 0, 0], 0, [self.scratch.xq.device_ptr(), 0, 0], 0, 2, w, h, num_blocks, 1, eps)?;
                    Ok(())
                })?;
            } else {
                let ctrl = lw.controllers.as_ref().unwrap();
                let mg_concat_mlp = if ctrl.mlp.rowfp8.is_some() { self.fast.mg_concat.device_ptr() + (3 * w * 2 * h * 2) as u64 } else { 0 };
                time_op("02b_attn_res_norm", stream, &mut || {
                    self.fast_k.fused_attn_res_rmsnorm(stream, self.scratch.block_states.device_ptr(), self.scratch.residual.device_ptr(), self.weights.mlp_queries[layer_idx].device_ptr(), [0, 0, 0], self.scratch.attn_res_out, [0, 0, 0], mg_concat_mlp, false, w, h, num_blocks, 1, eps)?;
                    Ok(())
                })?;
                let mlp_msg = self.scratch.msgs.device_ptr() + (3 * tok_bytes_f32) as u64;
                if let Some(cm) = &ctrl.mlp.rowfp8 {
                    time_op("03_controllers", stream, &mut || {
                        self.fast_k.mg_weight_reused_rowfp8_batch(stream, [self.scratch.attn_res_out, 0, 0], mlp_msg, mg_concat_mlp, self.fast.mg_z3.device_ptr(), [cm.down_q.device_ptr(), 0, 0], [cm.down_s.device_ptr(), 0, 0], [cm.forget_q.device_ptr(), 0, 0], [cm.forget_s.device_ptr(), 0, 0], [cm.gain_q.device_ptr(), 0, 0], [cm.gain_s.device_ptr(), 0, 0], self.scratch.mg_tmp, self.fast.mg_sum_sq.device_ptr(), w, 1)?;
                        Ok(())
                    })?;
                    inline_mlp_norm = true;
                } else {
                    time_op("03_controllers", stream, &mut || {
                        self.fast_k.message_gate_multi_fast(stream, [self.scratch.attn_res_out, 0, 0], mlp_msg, [ctrl.mlp.down.device_ptr(), 0, 0], [ctrl.mlp.forget.device_ptr(), 0, 0], [ctrl.mlp.gain.device_ptr(), 0, 0], self.fast.mg_concat.device_ptr(), self.fast.mg_z3.device_ptr(), self.scratch.mg_tmp, w, h, tc.loop_config.gate_rank, 1, eps)?;
                        Ok(())
                    })?;
                    time_op("04_ctrl_rmsnorm", stream, &mut || {
                        self.fast_k.rmsnorm_multi_576_f32_to_out(stream, self.scratch.mg_tmp, [lw.mlp_norm.device_ptr(), 0, 0], [self.scratch.xq.device_ptr(), 0, 0], 2, w, h, 1, eps)?;
                        Ok(())
                    })?;
                }
            }

            time_op("10_router_and_group", stream, &mut || {
                let (fs, mss, mn, xo) = if inline_mlp_norm {
                    (self.scratch.mg_tmp, self.fast.mg_sum_sq.device_ptr(), lw.mlp_norm.device_ptr(), self.scratch.xq.device_ptr())
                } else { (0, 0, 0, 0) };
                self.fast_k.moe_router_and_group_batch(stream, self.scratch.xq.device_ptr(), true, fs, mss, mn, xo, eps, lw.router_w.device_ptr(), lw.router_bias.device_ptr(), self.fast.router_logits.device_ptr(), self.scratch.topk_idx.device_ptr(), self.scratch.topk_w.device_ptr(), self.fast.moe_ue.device_ptr(), self.fast.moe_eo.device_ptr(), self.fast.moe_st.device_ptr(), self.fast.moe_ss.device_ptr(), self.fast.moe_t2s.device_ptr(), self.fast.moe_nu.device_ptr(), w, tc.route_scale as f32)?;
                Ok(())
            })?;

            match &lw.experts {
                ExpertWeights::Nvfp4 { w13_q, w13_bases, w13_offs, w13_gs, w2_q, w2_bases, w2_offs, w2_gs, .. } => {
                    time_op("11a_moe_nvfp4_w13", stream, &mut || {
                        self.fast_k.union_nvfp4_4bit_w13_h2(stream, self.scratch.xq.device_ptr(), self.fast.moe_ue.device_ptr(), self.fast.moe_eo.device_ptr(), self.fast.moe_st.device_ptr(), self.fast.moe_ss.device_ptr(), self.fast.moe_nu.device_ptr(), w13_q.device_ptr(), w13_bases.device_ptr(), w13_offs.device_ptr(), w13_gs.device_ptr(), self.scratch.moe_mid, w, h, inter)?;
                        Ok(())
                    })?;
                    time_op("11b_moe_nvfp4_w2", stream, &mut || {
                        self.fast_k.union_nvfp4_4bit_w2_h2(stream, self.scratch.moe_mid, self.fast.moe_ue.device_ptr(), self.fast.moe_eo.device_ptr(), self.fast.moe_st.device_ptr(), self.fast.moe_ss.device_ptr(), self.fast.moe_nu.device_ptr(), w2_q.device_ptr(), w2_bases.device_ptr(), w2_offs.device_ptr(), w2_gs.device_ptr(), self.scratch.grp_f32, w, h, inter)?;
                        Ok(())
                    })?;
                }
                ExpertWeights::Mxfp8 { w13_q, w13_s, w2_q, w2_s, .. } => {
                    time_op("11c_moe_mxfp8_w13", stream, &mut || {
                        self.fast_k.union_mxfp8_w13_h2(stream, self.scratch.xq.device_ptr(), self.fast.moe_ue.device_ptr(), self.fast.moe_eo.device_ptr(), self.fast.moe_st.device_ptr(), self.fast.moe_ss.device_ptr(), self.fast.moe_nu.device_ptr(), w13_q.device_ptr(), w13_s.device_ptr(), self.scratch.moe_mid, w, h, inter)?;
                        Ok(())
                    })?;
                    time_op("11d_moe_mxfp8_w2", stream, &mut || {
                        self.fast_k.union_mxfp8_w2_h2(stream, self.scratch.moe_mid, self.fast.moe_ue.device_ptr(), self.fast.moe_eo.device_ptr(), self.fast.moe_st.device_ptr(), self.fast.moe_ss.device_ptr(), self.fast.moe_nu.device_ptr(), w2_q.device_ptr(), w2_s.device_ptr(), self.scratch.grp_f32, w, h, inter)?;
                        Ok(())
                    })?;
                }
            }
            time_op("11e_scatter_sconv_fused", stream, &mut || {
                self.fast_k.moe_scatter_sconv4_resid_commit(stream, self.scratch.grp_f32, self.fast.moe_t2s.device_ptr(), self.scratch.topk_w.device_ptr(), cs.mlp_hist.device_ptr(), lw.mlp_sconv.device_ptr(), d_anc, self.scratch.residual.device_ptr(), self.scratch.h.device_ptr(), d_ctrl, w, h)?;
                Ok(())
            })?;
        }

        time_op("13_lm_head_argmax", stream, &mut || {
            let lm_mode = match &self.weights.unembed {
                UnembedWeights::RowFp8 { .. } => 3,
                UnembedWeights::Nvfp4 { .. } => 2,
                _ => 0,
            };
            self.fast_k.fused_attn_res_rmsnorm_mode(stream, self.scratch.block_states.device_ptr(), self.scratch.h.device_ptr(), self.weights.output_query.device_ptr(), [self.weights.final_norm.device_ptr(), 0, 0], 0, [self.scratch.xq.device_ptr(), 0, 0], 0, lm_mode, w, h, num_blocks, 1, eps)?;
            let softcap = tc.final_logit_softcapping as f32;
            match &self.weights.unembed {
                UnembedWeights::RowFp8 { q_e4m3, row_scales } => {
                    self.fast_k.lm_head_rowfp8_h2_batch(stream, self.scratch.xq.device_ptr(), q_e4m3.device_ptr(), row_scales.device_ptr(), softcap, self.scratch.logits_f32, w, tc.unpadded_vocab_size, h)?;
                }
                UnembedWeights::Nvfp4 { packed_q, bases, offsets_u32, global_scale } => {
                    self.fast_k.lm_head_nvfp4_h2_batch(stream, self.scratch.xq.device_ptr(), packed_q.device_ptr(), bases.device_ptr(), offsets_u32.device_ptr(), *global_scale, softcap, self.scratch.logits_f32, w, tc.unpadded_vocab_size, h)?;
                }
                _ => self.lm_head_f32_softcap(stream, self.scratch.xq.device_ptr(), self.scratch.logits_f32, w)?,
            }
            self.fast_k.argmax_and_advance(stream, self.scratch.logits_f32, self.fast.argmax_pv.device_ptr(), self.fast.argmax_pi.device_ptr(), d_ctrl, self.fast.slots.device_ptr(), tc.unpadded_vocab_size, w)?;
            Ok(())
        })?;

        self.stream.synchronize()?;
        let mut sums: HashMap<&'static str, f64> = HashMap::new();
        let mut counts: HashMap<&'static str, usize> = HashMap::new();
        let mut total_span_ms: f32 = 0.0;
        if let (Some(first), Some(last)) = (op_events.first(), op_events.last()) {
            unsafe {
                api.check("cuEventElapsedTime(span)", (api.cuEventElapsedTime)(&mut total_span_ms, first.1, last.2))?;
            }
        }
        for &(label, e_s, e_e) in &op_events {
            let mut ms: f32 = 0.0;
            unsafe {
                api.check("cuEventElapsedTime", (api.cuEventElapsedTime)(&mut ms, e_s, e_e))?;
                let _ = (api.cuEventDestroy_v2)(e_s);
                let _ = (api.cuEventDestroy_v2)(e_e);
            }
            *sums.entry(label).or_insert(0.0) += ms as f64;
            *counts.entry(label).or_insert(0) += 1;
        }
        let mut keys: Vec<&'static str> = sums.keys().copied().collect();
        keys.sort();
        let total: f64 = sums.values().sum();
        println!("\n--- TRUE ZERO-SYNC W={w} Timeline Breakdown (ctx={ctx_len}, G{g_splits}/S{s_splits}, total span={total_span_ms:.3} ms) ---");
        for k in keys {
            let ms = sums[k];
            let cnt = counts[k];
            println!("  {:<22} {:>7.3} ms ({:>5.1}%)  [{:>3} calls, {:>6.2} us/call]", k, ms, 100.0 * ms / total, cnt, ms * 1000.0 / cnt as f64);
        }
        println!("  {:<22} {:>7.3} ms (span={:.3} ms, gap={:+.3} ms) -> {:.1} tok/s", "SUM of ops", total, total_span_ms, total_span_ms as f64 - total, (w as f64) * 1000.0 / total_span_ms as f64);
        Ok(())
    }

    /// Run one fast step on real tokens `tokens[0..W]` and record the exact active expert union
    /// size `|union E|` at every one of the 48 logical visits!
    pub fn measure_active_expert_unions(&mut self, tokens: &[u32]) -> Result<Vec<usize>> {
        let w = tokens.len();
        assert!((1..=16).contains(&w));
        self.prepare_decode_ctrl(tokens, 1)?;

        let tc = &self.cfg.text_config;
        let h = tc.hidden_size;
        let eps = tc.rms_norm_eps as f32;
        let num_passes = tc.loop_config.num_passes;
        let tok_bytes_f32 = w * h * 4;
        let d_toks = self.scratch.tok_ids.device_ptr();
        let d_pos = self.scratch.pos_ids.device_ptr();
        let d_anc = self.scratch.ancestors.device_ptr();
        let d_ctrl = self.fast.ctrl.device_ptr();
        let global_splits = 8usize;
        let swa_splits = 4usize;

        self.fast_k.step_unpack_slots(&self.stream, self.fast.slots.device_ptr(), d_toks, d_pos, d_anc, w)?;
        self.elem_k.embed_norm_lookup(
            &self.stream, d_toks, self.weights.embed.device_ptr(),
            self.weights.embed_norm.device_ptr(), self.scratch.h.device_ptr(), w, h, eps,
        )?;

        let mut unions = Vec::with_capacity(48);
        let read_nu = |eng: &Self| -> Result<usize> {
            if w == 1 {
                return Ok(8);
            }
            eng.stream.synchronize()?;
            let mut nu = [0i32; 1];
            eng.fast.moe_nu.copy_to_host(&mut nu)?;
            Ok(nu[0] as usize)
        };

        let mut num_blocks = 0usize;
        let default_spec = SpecExecMode::default();
        for l in 0..6 {
            self.emit_layer_fast(&self.stream, l, l, w, &mut num_blocks, false, d_pos, d_anc, d_ctrl, global_splits, swa_splits, default_spec)?;
            unions.push(read_nu(self)?);
        }
        self.ctx.memcpy_dtod_async(&self.stream, self.scratch.pre_loop_h.device_ptr(), self.scratch.h.device_ptr(), tok_bytes_f32)?;
        let pre_loop_num_blocks = num_blocks;

        for l in 6..18 {
            self.emit_layer_fast(&self.stream, l, l, w, &mut num_blocks, false, d_pos, d_anc, d_ctrl, global_splits, swa_splits, default_spec)?;
            unions.push(read_nu(self)?);
        }
        for pass in 1..num_passes {
            let prev_blk_src = self.scratch.block_states.device_ptr() + ((pre_loop_num_blocks + 1) * tok_bytes_f32) as u64;
            self.ctx.memcpy_dtod_async(&self.stream, self.scratch.prev_block.device_ptr(), prev_blk_src, tok_bytes_f32)?;
            self.ctx.memcpy_dtod_async(&self.stream, self.scratch.prev_h.device_ptr(), self.scratch.h.device_ptr(), tok_bytes_f32)?;
            self.ctx.memcpy_dtod_async(&self.stream, self.scratch.h.device_ptr(), self.scratch.pre_loop_h.device_ptr(), tok_bytes_f32)?;
            num_blocks = pre_loop_num_blocks;
            for ll in 0..12 {
                let l = 6 + ll;
                let visit_idx = 6 + pass * 12 + ll;
                self.loop_k.launch_block_attn_res(
                    &self.stream, self.scratch.prev_block.device_ptr(), self.scratch.prev_h.device_ptr(),
                    self.weights.cross_pass_queries[ll].device_ptr(), self.scratch.msgs.device_ptr(),
                    w, h, 1, 4, eps,
                )?;
                self.emit_layer_fast(&self.stream, l, visit_idx, w, &mut num_blocks, true, d_pos, d_anc, d_ctrl, global_splits, swa_splits, default_spec)?;
                unions.push(read_nu(self)?);
            }
        }
        for l in 18..24 {
            let visit_idx = 42 + (l - 18);
            self.emit_layer_fast(&self.stream, l, visit_idx, w, &mut num_blocks, false, d_pos, d_anc, d_ctrl, global_splits, swa_splits, default_spec)?;
            unions.push(read_nu(self)?);
        }
        self.seq_len += w;
        Ok(unions)
    }

    // ========================================================================
    // Phase 3C High-Speed Prefill Engine (TMA Dense + TMA MoE + TMA FlashAttn)
    // Supports Layer-Major (8K subtiled/full, 16K) AND Coalesced M=4096 3-Pass Wavefront!
    // ========================================================================

    /// Split-down + hardware MUFU tanh + deterministic 1-pass pre-sum RMSNorm MessageGate!
    #[allow(clippy::too_many_arguments)]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn run_message_gate_rmsnorm_prefill(
        &self,
        h_ptr: u64,
        msg_ptr: u64,
        down_h_ptr: u64,
        ctrl: &ControllerWeights,
        norm_w_ptr: u64,
        out_bf16_ptr: u64,
        t: usize,
        h: usize,
        rank: usize,
        eps: f32,
        h_is_f16: bool,
    ) -> Result<()> {
        self.run_message_gate_rmsnorm_prefill_on(
            &self.stream,
            h_ptr,
            msg_ptr,
            down_h_ptr,
            ctrl,
            norm_w_ptr,
            out_bf16_ptr,
            t,
            h,
            rank,
            eps,
            h_is_f16,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_message_gate_rmsnorm_prefill_on(
        &self,
        stream: &CudaStream,
        h_ptr: u64,
        msg_ptr: u64,
        down_h_ptr: u64,
        ctrl: &ControllerWeights,
        norm_w_ptr: u64,
        out_bf16_ptr: u64,
        t: usize,
        h: usize,
        rank: usize,
        eps: f32,
        h_is_f16: bool,
    ) -> Result<()> {
        if t <= 16 || rank != 64 {
            self.loop_k.launch_message_gate(
                stream,
                h_ptr,
                msg_ptr,
                ctrl.down.device_ptr(),
                ctrl.forget.device_ptr(),
                ctrl.gain.device_ptr(),
                self.scratch.mg_z,
                self.scratch.mg_tmp_prefill,
                t,
                h,
                rank,
                eps,
            )?;
            self.loop_k.launch_rmsnorm_f32_to_bf16(
                stream,
                self.scratch.mg_tmp_prefill,
                norm_w_ptr,
                out_bf16_ptr,
                t,
                h,
                eps,
            )?;
        } else {
            let num_tiles_n = h.div_ceil(128);
            if h_is_f16 {
                self.loop_k.launch_rmsnorm_f16_to_bf16_unweighted(
                    stream, h_ptr, self.scratch.mg_norm_tmp, t, h, eps,
                )?;
            } else {
                self.loop_k.launch_rmsnorm_f32_to_bf16_unweighted(
                    stream, h_ptr, self.scratch.mg_norm_tmp, t, h, eps,
                )?;
            }
            self.dense_k.matmul_bf16_to_f32(
                stream, self.scratch.mg_norm_tmp, down_h_ptr, self.scratch.mg_z, t, rank, h,
            )?;
            self.loop_k.launch_rmsnorm_f16_to_bf16_unweighted(
                stream, msg_ptr, self.scratch.mg_norm_tmp, t, h, eps,
            )?;
            self.dense_k.matmul_bf16_to_f32_accum_strided(
                stream, self.scratch.mg_norm_tmp, ctrl.down_m.device_ptr(), self.scratch.mg_z, t, rank, h, rank, 0,
            )?;
            if h_is_f16 {
                self.dense_tma_k.message_gate_apply_tiled64_f16all(
                    stream, h_ptr, msg_ptr, self.scratch.mg_z, rank, 0,
                    ctrl.forget.device_ptr(), ctrl.gain.device_ptr(),
                    self.scratch.mg_tmp_prefill, self.scratch.mg_row_sq, t, h,
                )?;
            } else {
                self.dense_tma_k.message_gate_apply_tiled64_f16io(
                    stream, h_ptr, msg_ptr, self.scratch.mg_z, rank, 0,
                    ctrl.forget.device_ptr(), ctrl.gain.device_ptr(),
                    self.scratch.mg_tmp_prefill, self.scratch.mg_row_sq, t, h,
                )?;
            }
            self.loop_k.launch_rmsnorm_f16_to_bf16_presum(
                stream, self.scratch.mg_tmp_prefill, self.scratch.mg_row_sq,
                norm_w_ptr, out_bf16_ptr, t, h, num_tiles_n, eps,
            )?;
        }
        Ok(())
    }

    /// Batched Q/K/V MessageGate + RMSNorm: on SWA core layers (`hq == hk == hv`), norms `h` ONCE
    /// and runs ONE stacked `N=192` TC GEMM `z_qkv = h_norm @ attn_down_h_qkv^T`, eliminating 2x `h`
    /// reads, `[T, 4608]` concat traffic, and 2-pass post-MG RMSNorm reads!
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn run_message_gate_qkv_rmsnorm_prefill(
        &self,
        hq_ptr: u64,
        hk_ptr: u64,
        hv_ptr: u64,
        msg_base: u64,
        msg_stride: usize,
        ctrl: &CoreControllers,
        nq_w: u64,
        nk_w: u64,
        nv_w: u64,
        xq_dst: u64,
        xk_dst: u64,
        xv_dst: u64,
        t: usize,
        h: usize,
        rank: usize,
        eps: f32,
        h_is_f16: bool,
    ) -> Result<()> {
        self.run_message_gate_qkv_rmsnorm_prefill_on(
            &self.stream,
            hq_ptr, hk_ptr, hv_ptr, msg_base, msg_stride, ctrl,
            nq_w, nk_w, nv_w, xq_dst, xk_dst, xv_dst, t, h, rank, eps, h_is_f16,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn run_message_gate_qkv_rmsnorm_prefill_on(
        &self,
        stream: &CudaStream,
        hq_ptr: u64,
        hk_ptr: u64,
        hv_ptr: u64,
        msg_base: u64,
        msg_stride: usize,
        ctrl: &CoreControllers,
        nq_w: u64,
        nk_w: u64,
        nv_w: u64,
        xq_dst: u64,
        xk_dst: u64,
        xv_dst: u64,
        t: usize,
        h: usize,
        rank: usize,
        eps: f32,
        h_is_f16: bool,
    ) -> Result<()> {
        let dh_base = ctrl.attn_down_h_qkv.device_ptr();
        let dh_stride = (rank * h * 2) as u64;
        if hq_ptr == hk_ptr && hk_ptr == hv_ptr && t > 16 && rank == 64 {
            let num_tiles_n = h.div_ceil(128);
            if h_is_f16 {
                self.loop_k.launch_rmsnorm_f16_to_bf16_unweighted(
                    stream, hq_ptr, self.scratch.mg_norm_tmp, t, h, eps,
                )?;
            } else {
                self.loop_k.launch_rmsnorm_f32_to_bf16_unweighted(
                    stream, hq_ptr, self.scratch.mg_norm_tmp, t, h, eps,
                )?;
            }
            self.dense_k.matmul_bf16_to_f32(
                stream, self.scratch.mg_norm_tmp, dh_base, self.scratch.mg_z, t, 3 * rank, h,
            )?;
            let items = [
                (0usize, msg_base, &ctrl.attn, nq_w, xq_dst),
                (1usize, msg_base + msg_stride as u64, &ctrl.k, nk_w, xk_dst),
                (2usize, msg_base + (2 * msg_stride) as u64, &ctrl.v, nv_w, xv_dst),
            ];
            for (i, mp, c, nw, dst) in items {
                self.loop_k.launch_rmsnorm_f16_to_bf16_unweighted(
                    stream, mp, self.scratch.mg_norm_tmp, t, h, eps,
                )?;
                self.dense_k.matmul_bf16_to_f32_accum_strided(
                    stream, self.scratch.mg_norm_tmp, c.down_m.device_ptr(),
                    self.scratch.mg_z, t, rank, h, 3 * rank, i * rank,
                )?;
                if h_is_f16 {
                    self.dense_tma_k.message_gate_apply_tiled64_f16all(
                        stream, hq_ptr, mp, self.scratch.mg_z, 3 * rank, i * rank,
                        c.forget.device_ptr(), c.gain.device_ptr(),
                        self.scratch.mg_tmp_prefill, self.scratch.mg_row_sq, t, h,
                    )?;
                } else {
                    self.dense_tma_k.message_gate_apply_tiled64_f16io(
                        stream, hq_ptr, mp, self.scratch.mg_z, 3 * rank, i * rank,
                        c.forget.device_ptr(), c.gain.device_ptr(),
                        self.scratch.mg_tmp_prefill, self.scratch.mg_row_sq, t, h,
                    )?;
                }
                self.loop_k.launch_rmsnorm_f16_to_bf16_presum(
                    stream, self.scratch.mg_tmp_prefill, self.scratch.mg_row_sq,
                    nw, dst, t, h, num_tiles_n, eps,
                )?;
            }
        } else {
            self.run_message_gate_rmsnorm_prefill_on(stream, hq_ptr, msg_base, dh_base, &ctrl.attn, nq_w, xq_dst, t, h, rank, eps, h_is_f16)?;
            self.run_message_gate_rmsnorm_prefill_on(stream, hk_ptr, msg_base + msg_stride as u64, dh_base + dh_stride, &ctrl.k, nk_w, xk_dst, t, h, rank, eps, h_is_f16)?;
            self.run_message_gate_rmsnorm_prefill_on(stream, hv_ptr, msg_base + (2 * msg_stride) as u64, dh_base + 2 * dh_stride, &ctrl.v, nv_w, xv_dst, t, h, rank, eps, h_is_f16)?;
        }
        Ok(())
    }

    #[inline]
    fn run_router_prefill(
        &self,
        xq_ptr: u64,
        lw: &LayerWeights,
        t: usize,
        h: usize,
        route_scale: f32,
    ) -> Result<()> {
        self.run_router_prefill_on(&self.stream, xq_ptr, lw, t, h, route_scale)
    }

    #[inline]
    fn run_router_prefill_on(
        &self,
        stream: &CudaStream,
        xq_ptr: u64,
        lw: &LayerWeights,
        t: usize,
        h: usize,
        route_scale: f32,
    ) -> Result<()> {
        if t <= 16 {
            self.moe_k.router_topk8(
                stream,
                xq_ptr,
                lw.router_w.device_ptr(),
                lw.router_bias.device_ptr(),
                self.scratch.topk_idx.device_ptr(),
                self.scratch.topk_w.device_ptr(),
                t,
                h,
                route_scale,
            )?;
        } else {
            self.dense_k.matmul_bf16_to_f32(
                stream,
                xq_ptr,
                lw.router_w.device_ptr(),
                self.scratch.moe_router_logits,
                t,
                128,
                h,
            )?;
            self.dense_tma_k.router_select_topk8_from_logits(
                stream,
                self.scratch.moe_router_logits,
                lw.router_bias.device_ptr(),
                self.scratch.topk_idx.device_ptr(),
                self.scratch.topk_w.device_ptr(),
                t,
                route_scale,
            )?;
        }
        Ok(())
    }

    /// Zero-host-sync Phase 3A SM120a TMA Grouped MoE Prefill (auto full-128 or 4x32 subtiled).
    fn run_moe_tma_prefill(
        &self,
        lw: &LayerWeights,
        xq_ptr: u64,
        m_eff: usize,
        h: usize,
        inter: usize,
    ) -> Result<()> {
        self.run_moe_tma_prefill_on(&self.stream, lw, xq_ptr, m_eff, h, inter)
    }

    fn run_moe_tma_prefill_on(
        &self,
        stream: &CudaStream,
        lw: &LayerWeights,
        xq_ptr: u64,
        m_eff: usize,
        h: usize,
        inter: usize,
    ) -> Result<()> {
        if m_eff <= 8 || self.bf16_moe_act {
            match &lw.experts {
                ExpertWeights::Nvfp4 { w13_q, w13_bases, w13_offs, w13_gs, w2_q, w2_bases, w2_offs, w2_gs, .. } => {
                    self.moe_k.decode_nvfp4_4bit_w13_swiglu(
                        stream, xq_ptr, self.scratch.topk_idx.device_ptr(),
                        w13_q.device_ptr(), w13_bases.device_ptr(), w13_offs.device_ptr(), w13_gs.device_ptr(),
                        self.scratch.moe_mid, m_eff, h, inter,
                    )?;
                    self.moe_k.decode_nvfp4_4bit_w2_accum(
                        stream, self.scratch.moe_mid,
                        self.scratch.topk_idx.device_ptr(), self.scratch.topk_w.device_ptr(),
                        w2_q.device_ptr(), w2_bases.device_ptr(), w2_offs.device_ptr(), w2_gs.device_ptr(),
                        self.scratch.moe_out, m_eff, h, inter,
                    )?;
                }
                ExpertWeights::Mxfp8 { w13_q, w13_s, w2_q, w2_s, .. } => {
                    self.moe_k.decode_mxfp8_w13_swiglu(
                        stream, xq_ptr, self.scratch.topk_idx.device_ptr(),
                        w13_q.device_ptr(), w13_s.device_ptr(),
                        self.scratch.moe_mid, m_eff, h, inter,
                    )?;
                    self.moe_k.decode_mxfp8_w2_accum(
                        stream, self.scratch.moe_mid,
                        self.scratch.topk_idx.device_ptr(), self.scratch.topk_w.device_ptr(),
                        w2_q.device_ptr(), w2_s.device_ptr(),
                        self.scratch.moe_out, m_eff, h, inter,
                    )?;
                }
            }
            return Ok(());
        }

        let is_nvfp4 = matches!(lw.experts, ExpertWeights::Nvfp4 { .. });

        // Use full-128 when guaranteed to fit moe_m_cap (e.g. m_eff <= 4096 or moe_subtile_batches == 1);
        // otherwise stream 4 batches of 32 experts to keep MoE scratch lean!
        let max_full_rows = m_eff * 8 + 128 * 16 + 128;
        let n_batches = if self.moe_subtile_batches <= 1 || max_full_rows <= self.scratch.moe_m_cap {
            1
        } else {
            self.moe_subtile_batches
        };
        let batch_e = 128 / n_batches;
        let n_tiles_w13 = (2 * inter) / 128; // 18
        let n_tiles_w2 = if is_nvfp4 { h / 256 } else { h / 128 }; // 9 for NVFP4 (BN=256), 18 for MXFP8 (BN=128)
        let bm = if m_eff > 512 {
            128usize
        } else if m_eff <= 256 {
            16usize
        } else {
            32usize
        };
        // Wave 8C-2: Adaptive ~32 MiB L2-Striped NVFP4 W2 Gather (100% bit-exact!).
        // Keeps the intermediate W2 output stripe <= 33.5 MiB so both mid_q/mid_s AND the
        // stripe stay resident inside GB202's 96 MiB L2 cache (512-ch for M<=4096, 256-ch for M>4096).
        let use_w2_stripe = is_nvfp4 && n_batches == 1 && bm == 128;
        let w2_stripe_step: usize = if m_eff <= 4096 { 2 } else { 1 };
        let n_tiles_w2_plan = if use_w2_stripe { 1 } else { n_tiles_w2 };

        // Wave 8C-1: When single-batch (`n_batches == 1`, 100% of Wavefront M=4096, 8K single-pass,
        // and C=32..64 batched decode!), run `count_and_build_lpt_plan` FIRST and quantize-scatter
        // directly from `xq_ptr` into `moe_perm_{q,s,gs}` — eliminating `moe_x_{q,s,gs}` DRAM traffic
        // and the entire `permute_{nvfp4,mxfp8}` launch! Multi-batch subtiling keeps quantize-once + permute.
        let use_direct_quant = n_batches == 1;
        if !use_direct_quant {
            if is_nvfp4 {
                self.moe_tma_k.quantize_bf16_to_nvfp4_fast(
                    stream,
                    xq_ptr,
                    self.scratch.moe_x_q,
                    self.scratch.moe_x_s,
                    self.scratch.moe_x_gs,
                    m_eff,
                    h,
                )?;
            } else {
                self.dense_tma_k.quantize_bf16_to_mxfp8_fast(
                    stream,
                    xq_ptr,
                    self.scratch.moe_x_q,
                    self.scratch.moe_x_s,
                    m_eff,
                    h,
                )?;
            }
        }

        for b in 0..n_batches {
            let e_begin = b * batch_e;
            self.moe_tma_k.count_and_build_lpt_plan(
                &self.ctx,
                stream,
                self.scratch.topk_idx.device_ptr(),
                self.scratch.moe_counts,
                self.scratch.moe_offsets,
                self.scratch.moe_cursors,
                self.scratch.moe_ends,
                self.scratch.moe_w13_tiles,
                self.scratch.moe_w2_tiles,
                self.scratch.moe_meta,
                self.scratch.moe_st,
                self.scratch.moe_t2s,
                m_eff,
                e_begin,
                batch_e,
                bm,
                n_tiles_w13,
                n_tiles_w2_plan,
            )?;

            match &lw.experts {
                ExpertWeights::Nvfp4 {
                    w13_bases, w13_offs, w13_gs, w2_bases, w2_offs, w2_gs, tmap_w13, tmap_w2, ..
                } => {
                    if use_direct_quant {
                        self.moe_tma_k.quantize_scatter_nvfp4(
                            stream,
                            xq_ptr,
                            self.scratch.moe_t2s,
                            self.scratch.moe_perm_q,
                            self.scratch.moe_perm_s,
                            self.scratch.moe_perm_gs,
                            m_eff,
                            h,
                        )?;
                    } else {
                        self.moe_tma_k.permute_nvfp4(
                            stream,
                            self.scratch.moe_x_q,
                            self.scratch.moe_x_s,
                            self.scratch.moe_x_gs,
                            self.scratch.moe_t2s,
                            self.scratch.moe_perm_q,
                            self.scratch.moe_perm_s,
                            self.scratch.moe_perm_gs,
                            m_eff,
                            h / 2,
                            h / 16,
                        )?;
                    }
                    let (tmap_a13, tmap_a2) = match bm {
                        16 => (self.scratch.tmap_moe_perm_nvfp4_bm16, self.scratch.tmap_moe_mid_nvfp4_bm16),
                        32 => (self.scratch.tmap_moe_perm_nvfp4_bm32, self.scratch.tmap_moe_mid_nvfp4_bm32),
                        _ => (self.scratch.tmap_moe_perm_nvfp4, self.scratch.tmap_moe_mid_nvfp4),
                    };
                    self.moe_tma_k.launch_nvfp4_w13_swiglu_bm(
                        stream,
                        tmap_a13,
                        *tmap_w13,
                        self.scratch.moe_perm_s,
                        self.scratch.moe_perm_gs,
                        w13_bases.device_ptr(),
                        w13_offs.device_ptr(),
                        w13_gs.device_ptr(),
                        self.scratch.moe_offsets,
                        self.scratch.moe_ends,
                        self.scratch.moe_w13_tiles,
                        self.scratch.moe_meta,
                        self.scratch.moe_mid_q,
                        self.scratch.moe_mid_s,
                        e_begin,
                        2 * inter,
                        h,
                        bm,
                    )?;
                    if use_w2_stripe {
                        let mut nt_off = 0usize;
                        while nt_off < n_tiles_w2 {
                            let cnt = (n_tiles_w2 - nt_off).min(w2_stripe_step);
                            self.moe_tma_k.launch_nvfp4_w2_stripe(
                                stream,
                                tmap_a2,
                                *tmap_w2,
                                self.scratch.moe_mid_s,
                                w2_bases.device_ptr(),
                                w2_offs.device_ptr(),
                                w2_gs.device_ptr(),
                                self.scratch.moe_offsets,
                                self.scratch.moe_ends,
                                self.scratch.moe_w2_tiles,
                                self.scratch.moe_meta,
                                self.scratch.moe_w2_out,
                                e_begin,
                                h,
                                inter,
                                nt_off,
                                cnt,
                            )?;
                            self.moe_tma_k.scatter_bf16_stripe(
                                stream,
                                self.scratch.moe_w2_out,
                                self.scratch.moe_t2s,
                                self.scratch.topk_w.device_ptr(),
                                self.scratch.moe_out,
                                m_eff,
                                h,
                                nt_off * 256,
                                cnt * 256,
                            )?;
                            nt_off += cnt;
                        }
                    } else {
                        self.moe_tma_k.launch_nvfp4_w2_bm(
                            stream,
                            tmap_a2,
                            *tmap_w2,
                            self.scratch.moe_mid_s,
                            w2_bases.device_ptr(),
                            w2_offs.device_ptr(),
                            w2_gs.device_ptr(),
                            self.scratch.moe_offsets,
                            self.scratch.moe_ends,
                            self.scratch.moe_w2_tiles,
                            self.scratch.moe_meta,
                            self.scratch.moe_w2_out,
                            e_begin,
                            h,
                            inter,
                            bm,
                        )?;
                    }
                }
                ExpertWeights::Mxfp8 { w13_s, w2_s, tmap_w13, tmap_w2, .. } => {
                    if use_direct_quant {
                        self.moe_tma_k.quantize_scatter_mxfp8(
                            stream,
                            xq_ptr,
                            self.scratch.moe_t2s,
                            self.scratch.moe_perm_q,
                            self.scratch.moe_perm_s,
                            m_eff,
                            h,
                        )?;
                    } else {
                        self.moe_tma_k.permute_mxfp8(
                            stream,
                            self.scratch.moe_x_q,
                            self.scratch.moe_x_s,
                            self.scratch.moe_t2s,
                            self.scratch.moe_perm_q,
                            self.scratch.moe_perm_s,
                            m_eff,
                            h,
                            h / 32,
                        )?;
                    }
                    let (tmap_a13, tmap_a2) = match bm {
                        16 => (self.scratch.tmap_moe_perm_mxfp8_bm16, self.scratch.tmap_moe_mid_mxfp8_bm16),
                        32 => (self.scratch.tmap_moe_perm_mxfp8_bm32, self.scratch.tmap_moe_mid_mxfp8_bm32),
                        _ => (self.scratch.tmap_moe_perm_mxfp8, self.scratch.tmap_moe_mid_mxfp8),
                    };
                    self.moe_tma_k.launch_mxfp8_w13_swiglu_bm(
                        stream,
                        tmap_a13,
                        *tmap_w13,
                        self.scratch.moe_perm_s,
                        w13_s.device_ptr(),
                        self.scratch.moe_offsets,
                        self.scratch.moe_ends,
                        self.scratch.moe_w13_tiles,
                        self.scratch.moe_meta,
                        self.scratch.moe_mid_q,
                        self.scratch.moe_mid_s,
                        e_begin,
                        2 * inter,
                        h,
                        bm,
                    )?;
                    self.moe_tma_k.launch_mxfp8_w2_bm(
                        stream,
                        tmap_a2,
                        *tmap_w2,
                        self.scratch.moe_mid_s,
                        w2_s.device_ptr(),
                        self.scratch.moe_offsets,
                        self.scratch.moe_ends,
                        self.scratch.moe_w2_tiles,
                        self.scratch.moe_meta,
                        self.scratch.moe_w2_out,
                        e_begin,
                        h,
                        inter,
                        bm,
                    )?;
                }
            }

            if !use_w2_stripe {
                let mode = if n_batches == 1 {
                    0
                } else if b == 0 {
                    1
                } else if b + 1 == n_batches {
                    3
                } else {
                    2
                };
                self.moe_tma_k.scatter_bf16(
                    stream,
                    self.scratch.moe_w2_out,
                    self.scratch.moe_t2s,
                    self.scratch.topk_w.device_ptr(),
                    self.scratch.moe_out,
                    self.scratch.moe_accum_f32,
                    m_eff,
                    h,
                    mode,
                )?;
            }
        }
        Ok(())
    }

    /// Execute Hybrid Attention (Global or SWA, with shared transient `swa_work` when `t > ring_cap - 1024`).
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn run_hybrid_attn_prefill(
        &self,
        visit_idx: usize,
        lw: &LayerWeights,
        q_ptr: u64,
        r_ptr: u64,
        sinks_ptr: u64,
        k_conv_ptr: u64,
        v_conv_ptr: u64,
        pos_ids_ptr: u64,
        attn_out_ptr: u64,
        start_pos: usize,
        t: usize,
    ) -> Result<()> {
        self.run_hybrid_attn_prefill_ex(
            visit_idx, lw, q_ptr, r_ptr, sinks_ptr, k_conv_ptr, v_conv_ptr,
            pos_ids_ptr, attn_out_ptr, start_pos, t, false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_hybrid_attn_prefill_ex(
        &self,
        visit_idx: usize,
        lw: &LayerWeights,
        q_ptr: u64,
        r_ptr: u64,
        sinks_ptr: u64,
        k_conv_ptr: u64,
        v_conv_ptr: u64,
        pos_ids_ptr: u64,
        attn_out_ptr: u64,
        start_pos: usize,
        t: usize,
        force_single_pass: bool,
    ) -> Result<()> {
        let tc = &self.cfg.text_config;
        if let Some(g_idx) = self.visit_to_global[visit_idx] {
            let gkv = &self.global_kv[g_idx];
            let is_turbo = matches!(self.weights.unembed, UnembedWeights::Nvfp4 { .. });
            let strict_v29_apa = !is_turbo && visit_idx == 29;
            let colv_already_appended = k_conv_ptr == 0 && self.flash_attn_prefill.is_some();
            if !force_single_pass && (t <= 8 || (t <= 16 && strict_v29_apa)) && (start_pos >= 2048 || colv_already_appended) {
                // Fast Short Warm-Tail Split-K Global Attention (t <= 8, or t <= 16 on strict visit 29):
                // saturates 100% of 170 SMs (384 CTAs) with exact FP32 P*V!
                if k_conv_ptr != 0 {
                    self.flash_attn_k.append_global_fp8_colv(
                        &self.stream, k_conv_ptr, v_conv_ptr,
                        gkv.k_pages.device_ptr(), gkv.k_scales.device_ptr(),
                        gkv.v_pages.device_ptr(),
                        self.page_table.device_ptr(), start_pos, t, 8,
                    )?;
                }
                let mut off = 0usize;
                while off < t {
                    let wt = (t - off).min(32);
                    self.fast_k.flash_decode_splitk_global(
                        &self.stream,
                        q_ptr + (off * 3072 * 2) as u64,
                        r_ptr + (off * 384 * 2) as u64,
                        lw.rel_proj_t.device_ptr(),
                        sinks_ptr + (off * 24 * 4) as u64,
                        gkv.k_pages.device_ptr(),
                        gkv.k_scales.device_ptr(),
                        gkv.v_pages.device_ptr(),
                        gkv.v_scales.device_ptr(),
                        self.page_table.device_ptr(),
                        pos_ids_ptr + (off * 4) as u64,
                        self.scratch.splitk_m,
                        self.scratch.splitk_l,
                        self.scratch.splitk_o,
                        0,
                        attn_out_ptr + (off * 3072 * 2) as u64,
                        wt,
                        24,
                        8,
                        16,
                        tc.rel_extent,
                        0.0,
                    )?;
                    off += wt;
                }
            } else if !force_single_pass
                && t <= 256
                && start_pos >= 2048
                && self.flash_attn_prefill == Some(FlashAttnPrecision::Mxfp8)
                && !strict_v29_apa
            {
                // Split-K MXFP8 FlashAttention Global Prefill (9 <= t <= 256): 128 CTAs saturate all 170 SMs!
                // Note: Strict visit 29 bypasses pure MXFP8 Split-K so 17..=256 continuations consistently
                // execute Split-Band APA below (and 9..=16 use exact FP32 Split-K above).
                if k_conv_ptr != 0 {
                    self.flash_attn_k.append_global_fp8_colv(
                        &self.stream, k_conv_ptr, v_conv_ptr,
                        gkv.k_pages.device_ptr(), gkv.k_scales.device_ptr(),
                        gkv.v_pages.device_ptr(),
                        self.page_table.device_ptr(), start_pos, t, 8,
                    )?;
                }
                let num_splits = if t <= 64 { 16 } else if t <= 128 { 8 } else { 4 };
                self.flash_attn_k.flash_attn_global_splitk(
                    &self.stream, gkv.tmap_k, gkv.tmap_v_col,
                    q_ptr, r_ptr, lw.rel_proj_t.device_ptr(), sinks_ptr,
                    gkv.k_scales.device_ptr(), self.page_table.device_ptr(), pos_ids_ptr,
                    self.scratch.splitk_m, self.scratch.splitk_l, self.scratch.splitk_o,
                    attn_out_ptr, t, tc.rel_extent, num_splits,
                )?;
            } else if let Some(fa_prec) = self.flash_attn_prefill.filter(|_| t > 16 || colv_already_appended) {
                if k_conv_ptr != 0 {
                    self.flash_attn_k.append_global_fp8_colv(
                        &self.stream, k_conv_ptr, v_conv_ptr,
                        gkv.k_pages.device_ptr(), gkv.k_scales.device_ptr(),
                        gkv.v_pages.device_ptr(),
                        self.page_table.device_ptr(), start_pos, t, 8,
                    )?;
                }
                // Clamped-Bias Shift Invariance across ALL 8 Global visits for pos >= rel_extent (1024)
                // with chunk-invariant boundary split at 1024: eliminates far-bias SMEM loads + FMA across
                // 98.4%+ of 128K interior tiles, while preserving Split-Band APA FP16 P*V on strict visit 29!
                if fa_prec == FlashAttnPrecision::Mxfp8 {
                    let use_apa_tail = strict_v29_apa;
                    if use_apa_tail && start_pos + t > tc.rel_extent {
                        if start_pos < tc.rel_extent {
                            let split = tc.rel_extent - start_pos;
                            self.flash_attn_k.flash_attn_global_f16rel(
                                &self.stream, gkv.tmap_k, gkv.tmap_v_col,
                                q_ptr, r_ptr, lw.rel_proj_t_f16.device_ptr(), sinks_ptr,
                                gkv.k_scales.device_ptr(), self.page_table.device_ptr(), pos_ids_ptr,
                                attn_out_ptr, split, tc.rel_extent,
                            )?;
                            let tail = t - split;
                            self.flash_attn_k.flash_attn_global_f16rel_shifted(
                                &self.stream, gkv.tmap_k, gkv.tmap_v_col,
                                q_ptr + (split * 24 * 128 * 2) as u64,
                                r_ptr + (split * 24 * 16 * 2) as u64,
                                lw.rel_proj_t_f16.device_ptr(),
                                sinks_ptr + (split * 24 * 4) as u64,
                                gkv.k_scales.device_ptr(),
                                self.page_table.device_ptr(),
                                pos_ids_ptr + (split * 4) as u64,
                                attn_out_ptr + (split * 24 * 128 * 2) as u64,
                                tail, tc.rel_extent, use_apa_tail,
                            )?;
                        } else {
                            self.flash_attn_k.flash_attn_global_f16rel_shifted(
                                &self.stream, gkv.tmap_k, gkv.tmap_v_col,
                                q_ptr, r_ptr, lw.rel_proj_t_f16.device_ptr(), sinks_ptr,
                                gkv.k_scales.device_ptr(), self.page_table.device_ptr(), pos_ids_ptr,
                                attn_out_ptr, t, tc.rel_extent, use_apa_tail,
                            )?;
                        }
                    } else {
                        self.flash_attn_k.flash_attn_global_f16rel(
                            &self.stream, gkv.tmap_k, gkv.tmap_v_col,
                            q_ptr, r_ptr, lw.rel_proj_t_f16.device_ptr(), sinks_ptr,
                            gkv.k_scales.device_ptr(), self.page_table.device_ptr(), pos_ids_ptr,
                            attn_out_ptr, t, tc.rel_extent,
                        )?;
                    }
                } else {
                    self.flash_attn_k.flash_attn_global(
                        &self.stream, fa_prec, gkv.tmap_k, gkv.tmap_v_col,
                        q_ptr, r_ptr, lw.rel_proj_t.device_ptr(), sinks_ptr,
                        gkv.k_scales.device_ptr(), self.page_table.device_ptr(), pos_ids_ptr,
                        attn_out_ptr, t, tc.rel_extent,
                    )?;
                }
            } else {
                if k_conv_ptr != 0 {
                    self.attn_k.append_global_fp8_paged(
                        &self.stream, k_conv_ptr, v_conv_ptr,
                        gkv.k_pages.device_ptr(), gkv.k_scales.device_ptr(),
                        gkv.v_pages.device_ptr(), gkv.v_scales.device_ptr(),
                        self.page_table.device_ptr(), start_pos, t, 8,
                    )?;
                }
                self.attn_k.attn_global_fp8_paged(
                    &self.stream, q_ptr, r_ptr, lw.rel_proj_t.device_ptr(), sinks_ptr,
                    gkv.k_pages.device_ptr(), gkv.k_scales.device_ptr(),
                    gkv.v_pages.device_ptr(), gkv.v_scales.device_ptr(),
                    self.page_table.device_ptr(), pos_ids_ptr, attn_out_ptr,
                    t, 24, 8, tc.rel_extent,
                )?;
            }
        } else {
            let s_idx = self.visit_to_swa[visit_idx].unwrap();
            let skv = &self.swa_kv[s_idx];
            let ring_pages = self.ring_cap / 64;
            if let Some(fa_prec) = self.flash_attn_prefill.filter(|_| t > 16) {
                let swa_first_page = start_pos.saturating_sub(tc.sliding_window_size) / 64;
                let swa_last_page = (start_pos + t - 1) / 64;
                let swa_span_pages = swa_last_page - swa_first_page + 1;
                if swa_span_pages <= ring_pages {
                    // Fits directly inside persistent SWA ring with zero physical-page aliasing!
                    if k_conv_ptr != 0 {
                        self.flash_attn_k.append_swa_ring_fp8_colv(
                            &self.stream, k_conv_ptr, v_conv_ptr,
                            skv.k_ring.device_ptr(), skv.k_scales.device_ptr(),
                            skv.v_ring.device_ptr(),
                            start_pos, t, 8, ring_pages,
                        )?;
                    }
                    if fa_prec == FlashAttnPrecision::Mxfp8 {
                        self.flash_attn_k.flash_attn_swa_f16rel(
                            &self.stream, skv.tmap_k, skv.tmap_v_col,
                            q_ptr, r_ptr, lw.rel_proj_t_f16.device_ptr(), sinks_ptr,
                            skv.k_scales.device_ptr(), pos_ids_ptr, attn_out_ptr,
                            t, tc.sliding_window_size, ring_pages, tc.rel_extent,
                        )?;
                    } else {
                        self.flash_attn_k.flash_attn_swa(
                            &self.stream, fa_prec, skv.tmap_k, skv.tmap_v_col,
                            q_ptr, r_ptr, lw.rel_proj_t.device_ptr(), sinks_ptr,
                            skv.k_scales.device_ptr(), pos_ids_ptr, attn_out_ptr,
                            t, tc.sliding_window_size, ring_pages, tc.rel_extent,
                        )?;
                    }
                } else {
                    // Stream through shared transient Overlay-A `swa_work` buffer (< 3 us frontier copy!)
                    let work_pages = self.scratch.swa_work_pages;
                    if work_pages < swa_span_pages {
                        bail!(
                            "swa_work_pages ({work_pages}) too small for swa_span_pages={swa_span_pages} (start_pos={start_pos}, t={t}, W={})",
                            tc.sliding_window_size
                        );
                    }
                    if k_conv_ptr != 0 {
                        if start_pos > 0 {
                            let hist_start = start_pos.saturating_sub(tc.sliding_window_size);
                            let first_hp = hist_start / 64;
                            let last_hp = (start_pos - 1) / 64;
                            self.dense_tma_k.swa_copy_frontier_pages(
                                &self.stream,
                                skv.k_ring.device_ptr(), skv.k_scales.device_ptr(), skv.v_ring.device_ptr(),
                                self.scratch.swa_work_k, self.scratch.swa_work_ks, self.scratch.swa_work_v,
                                first_hp, last_hp - first_hp + 1, ring_pages, work_pages,
                            )?;
                        }
                        self.flash_attn_k.append_swa_ring_fp8_colv(
                            &self.stream, k_conv_ptr, v_conv_ptr,
                            self.scratch.swa_work_k, self.scratch.swa_work_ks,
                            self.scratch.swa_work_v,
                            start_pos, t, 8, work_pages,
                        )?;
                    }
                    if fa_prec == FlashAttnPrecision::Mxfp8 {
                        self.flash_attn_k.flash_attn_swa_f16rel(
                            &self.stream,
                            self.scratch.swa_work_tmap_k.unwrap(),
                            self.scratch.swa_work_tmap_v_col.unwrap(),
                            q_ptr, r_ptr, lw.rel_proj_t_f16.device_ptr(), sinks_ptr,
                            self.scratch.swa_work_ks, pos_ids_ptr, attn_out_ptr,
                            t, tc.sliding_window_size, work_pages, tc.rel_extent,
                        )?;
                    } else {
                        self.flash_attn_k.flash_attn_swa(
                            &self.stream, fa_prec,
                            self.scratch.swa_work_tmap_k.unwrap(),
                            self.scratch.swa_work_tmap_v_col.unwrap(),
                            q_ptr, r_ptr, lw.rel_proj_t.device_ptr(), sinks_ptr,
                            self.scratch.swa_work_ks, pos_ids_ptr, attn_out_ptr,
                            t, tc.sliding_window_size, work_pages, tc.rel_extent,
                        )?;
                    }
                    let end_pos = start_pos + t;
                    let tail_start = end_pos.saturating_sub(tc.sliding_window_size);
                    let first_tp = tail_start / 64;
                    let last_tp = (end_pos - 1) / 64;
                    self.dense_tma_k.swa_copy_frontier_pages(
                        &self.stream,
                        self.scratch.swa_work_k, self.scratch.swa_work_ks, self.scratch.swa_work_v,
                        skv.k_ring.device_ptr(), skv.k_scales.device_ptr(), skv.v_ring.device_ptr(),
                        first_tp, last_tp - first_tp + 1, work_pages, ring_pages,
                    )?;
                }
            } else {
                self.attn_k.append_swa_ring_fp8(
                    &self.stream, k_conv_ptr, v_conv_ptr,
                    skv.k_ring.device_ptr(), skv.k_scales.device_ptr(),
                    skv.v_ring.device_ptr(), skv.v_scales.device_ptr(),
                    start_pos, t, 8, self.ring_cap,
                )?;
                self.attn_k.attn_swa_fp8_ring(
                    &self.stream, q_ptr, r_ptr, lw.rel_proj_t.device_ptr(), sinks_ptr,
                    skv.k_ring.device_ptr(), skv.k_scales.device_ptr(),
                    skv.v_ring.device_ptr(), skv.v_scales.device_ptr(),
                    pos_ids_ptr, attn_out_ptr,
                    t, 24, 8, tc.sliding_window_size, self.ring_cap, tc.rel_extent,
                )?;
            }
        }
        Ok(())
    }

    #[inline]
    fn wf_slot_ptrs(&self, slot: usize) -> (u64, u64, u64, u64, u64, u64, u64, u64) {
        if slot == 0 {
            (
                self.scratch.h.device_ptr(),
                self.scratch.block_states.device_ptr(),
                self.scratch.pre_loop_h.device_ptr(),
                self.scratch.prev_block.device_ptr(),
                self.scratch.prev_h.device_ptr(),
                self.scratch.tok_ids.device_ptr(),
                self.scratch.pos_ids.device_ptr(),
                self.scratch.ancestors.device_ptr(),
            )
        } else {
            let s = &self.scratch.wf_extra.as_ref().expect("wavefront not enabled")[slot - 1];
            (
                s.h.device_ptr(),
                s.block_states.device_ptr(),
                s.pre_loop_h.device_ptr(),
                s.prev_block.device_ptr(),
                s.prev_h.device_ptr(),
                s.tok_ids.device_ptr(),
                s.pos_ids.device_ptr(),
                s.ancestors.device_ptr(),
            )
        }
    }

    /// Execute one chunk of `tokens` (`1 <= tokens.len() <= max_chunk`) through all 48 visits,
    /// returning `log_softmax` FP32 vectors for any positions in `sample_positions` that fall inside this chunk.
    pub fn forward_chunk_sampled(
        &mut self,
        tokens: &[u32],
        sample_positions: &HashSet<u32>,
    ) -> Result<HashMap<u32, Vec<f32>>> {
        self.forward_chunk_internal(tokens, sample_positions, None)
    }

    fn forward_chunk_internal(
        &mut self,
        tokens: &[u32],
        sample_positions: &HashSet<u32>,
        mut preempt_events: Option<&mut Vec<crate::ffi::CUevent>>,
    ) -> Result<HashMap<u32, Vec<f32>>> {
        let t = tokens.len();
        if t < 1 || t > self.scratch.max_chunk {
            bail!("forward_chunk_internal requires 1 <= t <= {}, got {t}", self.scratch.max_chunk);
        }
        let start_pos = self.seq_len;
        let end_pos = start_pos + t;
        if end_pos > self.max_pages * 64 {
            bail!("sequence length {end_pos} exceeds allocated max_seq_len {}", self.max_pages * 64);
        }

        let h = self.cfg.text_config.hidden_size; // 2304
        let eps = self.cfg.text_config.rms_norm_eps as f32;
        let num_passes = self.cfg.text_config.loop_config.num_passes;
        let unpadded_vocab = self.cfg.text_config.unpadded_vocab_size;
        let tok_bytes_f32 = t * h * 4;

        let pos_vec: Vec<i32> = (start_pos..end_pos).map(|p| p as i32).collect();
        let anc_vec = build_linear_ancestors(t, start_pos);
        let commit_slots = linear_commit_slots(t, start_pos);

        let vocab_lim = self.cfg.text_config.vocab_size as u32;
        for &tok in tokens {
            if tok >= vocab_lim {
                bail!("forward_chunk_internal out-of-range token id {tok} >= {vocab_lim}");
            }
        }
        unsafe {
            self.scratch.tok_ids.copy_from_host_prefix_async(&self.stream, tokens)?;
            self.scratch.pos_ids.copy_from_host_prefix_async(&self.stream, &pos_vec)?;
            self.scratch.ancestors.copy_from_host_prefix_async(&self.stream, &anc_vec)?;
        }
        let d_toks_ptr = self.scratch.tok_ids.device_ptr();
        let d_pos_ptr = self.scratch.pos_ids.device_ptr();
        let d_anc_ptr = self.scratch.ancestors.device_ptr();
        let h_ptr = self.scratch.h.device_ptr();
        let bs_ptr = self.scratch.block_states.device_ptr();

        let record_ev = |ctx: &CudaContext, stream: &CudaStream, evs: &mut Option<&mut Vec<crate::ffi::CUevent>>| -> Result<()> {
            if let Some(list) = evs.as_deref_mut() {
                let api = ctx.driver_api();
                let mut ev: crate::ffi::CUevent = std::ptr::null_mut();
                unsafe {
                    api.check("cuEventCreate", (api.cuEventCreate)(&mut ev, 0))?;
                    api.check("cuEventRecord", (api.cuEventRecord)(ev, stream.raw()))?;
                }
                list.push(ev);
            }
            Ok(())
        };

        record_ev(&self.ctx, &self.stream, &mut preempt_events)?;
        self.elem_k.embed_norm_lookup(
            &self.stream,
            d_toks_ptr,
            self.weights.embed.device_ptr(),
            self.weights.embed_norm.device_ptr(),
            h_ptr,
            t,
            h,
            eps,
        )?;
        if let (Some(ref vis), Some((ref d_img_emb, ref slot_map, apply_norm))) =
            (&self.vision, &self.pending_vision_embeds)
        {
            if end_pos <= slot_map.len() && slot_map[start_pos..end_pos].iter().any(|&s| s >= 0) {
                let d_map = self.ctx.alloc_from_slice(&slot_map[start_pos..end_pos])?;
                vis.kernels.inject_embeds_f32(
                    &self.stream,
                    h_ptr,
                    d_map.device_ptr(),
                    d_img_emb.device_ptr(),
                    self.weights.embed_norm.device_ptr(),
                    t,
                    h,
                    *apply_norm,
                    eps,
                )?;
                // Ensure kernel finishes reading transient `d_map` before drop!
                self.stream.synchronize()?;
            }
        }

        let mut num_blocks = 0usize;
        let tap_prefill_ptr = if self.skip_prefill_dflash_taps {
            0
        } else {
            self.dflash_tap_prefill.as_ref().map(|b| b.device_ptr()).unwrap_or(0)
        };
        let tap_cap = if self.defer_dflash_tap_append { 2112 } else { 2048 };
        let tap_t = t.min(tap_cap);
        let tap_skip = t - tap_t;
        let tap_h_ptr = h_ptr + (tap_skip * h * 4) as u64;
        let tap_mode = self.dflash_tap_mode;
        let tap_0based = tap_mode == 1 || tap_mode == 2;
        let tap_ar_pre = matches!(tap_mode, 5 | 6 | 7);
        let tap_out_ar = matches!(tap_mode, 2 | 3 | 7);
        let tap_final_norm = matches!(tap_mode, 4 | 5 | 6);
        let (v0_tap, v1_tap, v2_tap) = if tap_0based { (5usize, 23usize, 41usize) } else { (4usize, 22usize, 40usize) };

        let tap_ar_if_needed = |eng: &Inkling2Engine, l_idx: usize, v_idx: usize, nb: usize| -> Result<()> {
            if tap_prefill_ptr == 0 || !tap_ar_pre || l_idx == 0 {
                return Ok(());
            }
            let slot_opt = match tap_mode {
                5 | 7 => match v_idx { 5 => Some(0usize), 23 => Some(1), 41 => Some(2), _ => None },
                6 => match v_idx { 6 => Some(0usize), 24 => Some(1), 42 => Some(2), _ => None },
                _ => None,
            };
            if let Some(slot) = slot_opt {
                eng.loop_k.launch_block_attn_res(
                    &eng.stream,
                    bs_ptr,
                    h_ptr,
                    eng.weights.attn_queries[l_idx - 1].device_ptr(),
                    eng.scratch.attn_res_out,
                    t,
                    h,
                    nb,
                    1,
                    eps,
                )?;
                let src = eng.scratch.attn_res_out + (tap_skip * h * 4) as u64;
                eng.sconv_k.copy_f32_to_dflash_tap_bf16(&eng.stream, src, tap_prefill_ptr, slot, tap_t, h)?;
            }
            Ok(())
        };

        for l in 0..6 {
            tap_ar_if_needed(self, l, l, num_blocks)?;
            self.run_layer_on_ptrs(l, l, t, start_pos, &mut num_blocks, false, h_ptr, bs_ptr, d_pos_ptr, d_anc_ptr, commit_slots)?;
            if tap_prefill_ptr != 0 && !tap_ar_pre && l == v0_tap {
                self.sconv_k.copy_f32_to_dflash_tap_bf16(&self.stream, tap_h_ptr, tap_prefill_ptr, 0, tap_t, h)?;
            }
            record_ev(&self.ctx, &self.stream, &mut preempt_events)?;
        }

        self.ctx.memcpy_dtod_async(&self.stream, self.scratch.pre_loop_h.device_ptr(), h_ptr, tok_bytes_f32)?;
        let pre_loop_num_blocks = num_blocks;

        for l in 6..18 {
            tap_ar_if_needed(self, l, l, num_blocks)?;
            self.run_layer_on_ptrs(l, l, t, start_pos, &mut num_blocks, false, h_ptr, bs_ptr, d_pos_ptr, d_anc_ptr, commit_slots)?;
            record_ev(&self.ctx, &self.stream, &mut preempt_events)?;
        }

        for pass in 1..num_passes {
            let prev_blk_src = bs_ptr + ((pre_loop_num_blocks + 1) * tok_bytes_f32) as u64;
            self.ctx.memcpy_dtod_async(&self.stream, self.scratch.prev_block.device_ptr(), prev_blk_src, tok_bytes_f32)?;
            self.ctx.memcpy_dtod_async(&self.stream, self.scratch.prev_h.device_ptr(), h_ptr, tok_bytes_f32)?;
            self.ctx.memcpy_dtod_async(&self.stream, h_ptr, self.scratch.pre_loop_h.device_ptr(), tok_bytes_f32)?;
            num_blocks = pre_loop_num_blocks;

            for ll in 0..12 {
                let l = 6 + ll;
                let visit_idx = 6 + pass * 12 + ll;
                tap_ar_if_needed(self, l, visit_idx, num_blocks)?;
                if t > 16 {
                    self.loop_k.launch_block_attn_res_f16(
                        &self.stream,
                        self.scratch.prev_block.device_ptr(),
                        self.scratch.prev_h.device_ptr(),
                        self.weights.cross_pass_queries[ll].device_ptr(),
                        self.scratch.msgs.device_ptr(),
                        t,
                        h,
                        1,
                        4,
                        eps,
                    )?;
                } else {
                    self.loop_k.launch_block_attn_res(
                        &self.stream,
                        self.scratch.prev_block.device_ptr(),
                        self.scratch.prev_h.device_ptr(),
                        self.weights.cross_pass_queries[ll].device_ptr(),
                        self.scratch.msgs.device_ptr(),
                        t,
                        h,
                        1,
                        4,
                        eps,
                    )?;
                }
                self.run_layer_on_ptrs(l, visit_idx, t, start_pos, &mut num_blocks, true, h_ptr, bs_ptr, d_pos_ptr, d_anc_ptr, commit_slots)?;
                if tap_prefill_ptr != 0 && !tap_ar_pre {
                    if visit_idx == v1_tap {
                        self.sconv_k.copy_f32_to_dflash_tap_bf16(&self.stream, tap_h_ptr, tap_prefill_ptr, 1, tap_t, h)?;
                    } else if visit_idx == v2_tap {
                        self.sconv_k.copy_f32_to_dflash_tap_bf16(&self.stream, tap_h_ptr, tap_prefill_ptr, 2, tap_t, h)?;
                    }
                }
                record_ev(&self.ctx, &self.stream, &mut preempt_events)?;
            }
        }

        let need_final_ar = self.wide_ckpt_active
            || self.fast_last_sample_cfg.is_some()
            || (!sample_positions.is_empty() && (start_pos..end_pos).any(|p| sample_positions.contains(&(p as u32))))
            || (tap_prefill_ptr != 0 && (tap_out_ar || tap_final_norm));

        let dead_tail_enabled = self.dead_tail_l23_enabled;
        for l in 18..24 {
            let visit_idx = 42 + (l - 18);
            tap_ar_if_needed(self, l, visit_idx, num_blocks)?;
            let mut ran_dead_tail = false;
            if dead_tail_enabled && visit_idx == 47 {
                let tap_skip_opt = if tap_prefill_ptr != 0 { Some(tap_skip) } else { None };
                if let Some(k0) = self.compute_dead_tail_k0(
                    t,
                    start_pos,
                    sample_positions,
                    tap_skip_opt,
                    need_final_ar,
                    num_blocks,
                ) {
                    let need_h_out = need_final_ar || (tap_prefill_ptr != 0);
                    self.run_layer_visit47_dead_tail(
                        t,
                        start_pos,
                        k0,
                        need_h_out,
                        num_blocks,
                        h_ptr,
                        bs_ptr,
                        d_pos_ptr,
                        d_anc_ptr,
                        commit_slots,
                    )?;
                    ran_dead_tail = true;
                }
            }
            if !ran_dead_tail {
                self.run_layer_on_ptrs(l, visit_idx, t, start_pos, &mut num_blocks, false, h_ptr, bs_ptr, d_pos_ptr, d_anc_ptr, commit_slots)?;
            }
            if tap_prefill_ptr != 0 && visit_idx == 47 && !tap_out_ar && !tap_final_norm {
                self.sconv_k.copy_f32_to_dflash_tap_bf16(&self.stream, tap_h_ptr, tap_prefill_ptr, 3, tap_t, h)?;
            }
            record_ev(&self.ctx, &self.stream, &mut preempt_events)?;
        }

        let mut results = HashMap::new();
        if need_final_ar {
            self.loop_k.launch_block_attn_res(
                &self.stream,
                bs_ptr,
                h_ptr,
                self.weights.output_query.device_ptr(),
                self.scratch.attn_res_out,
                t,
                h,
                num_blocks,
                1,
                eps,
            )?;
            if tap_prefill_ptr != 0 && tap_out_ar {
                let tap_ar_ptr = self.scratch.attn_res_out + (tap_skip * h * 4) as u64;
                self.sconv_k.copy_f32_to_dflash_tap_bf16(&self.stream, tap_ar_ptr, tap_prefill_ptr, 3, tap_t, h)?;
            }
            let need_final_norm = self.wide_ckpt_active
                || self.fast_last_sample_cfg.is_some()
                || (!sample_positions.is_empty() && (start_pos..end_pos).any(|p| sample_positions.contains(&(p as u32))))
                || (tap_prefill_ptr != 0 && tap_final_norm);
            if need_final_norm {
                self.loop_k.launch_rmsnorm_f32_to_bf16(
                    &self.stream,
                    self.scratch.attn_res_out,
                    self.weights.final_norm.device_ptr(),
                    self.scratch.xq.device_ptr(),
                    t,
                    h,
                    eps,
                )?;
                if tap_prefill_ptr != 0 && tap_final_norm {
                    self.sconv_k.copy_bf16_to_dflash_tap_bf16(
                        &self.stream,
                        self.scratch.xq.device_ptr() + (tap_skip * h * 2) as u64,
                        tap_prefill_ptr,
                        3,
                        tap_t,
                        h,
                    )?;
                }
            }
            if let Some(scfg_in) = self.fast_last_sample_cfg {
                let row_ptr = self.scratch.xq.device_ptr() + ((t - 1) * h * 2) as u64;
                self.lm_head_f32_softcap(&self.stream, row_ptr, self.scratch.logits_f32, 1)?;
                if scfg_in.temperature <= 1e-6 {
                    self.dflash_k.batch_argmax(
                        &self.stream,
                        self.scratch.logits_f32,
                        self.fast.batch_argmax_pv.device_ptr(),
                        self.fast.batch_argmax_pi.device_ptr(),
                        self.fast.batch_argmax_out.device_ptr(),
                        1,
                        unpadded_vocab,
                    )?;
                } else {
                    let pos_i32 = [(end_pos - 1) as i32];
                    let sc = SampleControlBlock {
                        seed: scfg_in.seed,
                        temperature: scfg_in.temperature,
                        top_p: scfg_in.top_p,
                    };
                    unsafe {
                        self.fast.sample_pos_ids.copy_from_host_async(&self.stream, &pos_i32)?;
                        self.fast.sample_ctrl.copy_from_host_async(&self.stream, &[sc])?;
                    }
                    self.dflash_k.batch_gumbel_topp_fast_ms(
                        &self.stream,
                        self.scratch.logits_f32,
                        self.fast.sample_part_max.device_ptr(),
                        self.fast.sample_part_arg.device_ptr(),
                        self.fast.sample_part_z.device_ptr(),
                        self.fast.sample_part_cm.device_ptr(),
                        self.fast.sample_row_cnt.device_ptr(),
                        self.fast.sample_cand_l.device_ptr(),
                        self.fast.sample_cand_id.device_ptr(),
                        self.fast.sample_pos_ids.device_ptr(),
                        self.fast.sample_ctrl.device_ptr(),
                        0,
                        self.fast.batch_argmax_out.device_ptr(),
                        1,
                        unpadded_vocab,
                    )?;
                }
                unsafe {
                    self.ctx.memcpy_dtoh_async(
                        &self.stream,
                        self.fast.pinned_out_u32.as_mut_ptr() as *mut u8,
                        self.fast.batch_argmax_out.device_ptr(),
                        4,
                    )?;
                }
            }
            if !sample_positions.is_empty() && (start_pos..end_pos).any(|p| sample_positions.contains(&(p as u32))) {

                let mut logits_host = vec![0.0f32; unpadded_vocab];
                let api = self.ctx.driver_api();
                for local_i in 0..t {
                    let abs_pos = (start_pos + local_i) as u32;
                    if !sample_positions.contains(&abs_pos) {
                        continue;
                    }
                    let row_ptr = self.scratch.xq.device_ptr() + (local_i * h * 2) as u64;
                    self.lm_head_f32_softcap(&self.stream, row_ptr, self.scratch.logits_f32, 1)?;
                    self.stream.synchronize()?;
                    unsafe {
                        api.check(
                            "cuMemcpyDtoH_v2(logits)",
                            (api.cuMemcpyDtoH_v2)(
                                logits_host.as_mut_ptr() as *mut std::ffi::c_void,
                                self.scratch.logits_f32,
                                unpadded_vocab * 4,
                            ),
                        )?;
                    }
                    let lp = genesis_core::log_softmax_f32(&logits_host);
                    results.insert(abs_pos, lp);
                }
            }
        }

        if tap_prefill_ptr != 0 && !self.wide_ckpt_active {
            if self.defer_dflash_tap_append {
                self.deferred_dflash_tap = Some((start_pos + tap_skip, tap_t, self.active_bank_id));
            } else if let Some(ref mut df) = self.dflash2 {
                df.append_target_taps(
                    &self.ctx,
                    &self.stream,
                    tap_prefill_ptr,
                    start_pos + tap_skip,
                    tap_t,
                    self.active_bank_id,
                )?;
            }
        }

        if preempt_events.is_none() {
            self.stream.synchronize()?;
        }
        if self.fast_last_sample_cfg.is_some() {
            let tok = self.fast.pinned_out_u32.as_slice()[0];
            if (tok as usize) >= unpadded_vocab {
                bail!("GPU prefill first-token sampler produced out-of-range token {tok} (vocab={unpadded_vocab})");
            }
            self.fast_last_sample_tok = tok;
        }
        self.seq_len = end_pos;
        Ok(results)
    }

    fn forward_chunk_last_token_gpu(
        &mut self,
        tokens: &[u32],
        sample_cfg: SampleConfig,
    ) -> Result<u32> {
        let empty = HashSet::new();
        self.fast_last_sample_cfg = Some(sample_cfg);
        let res = self.forward_chunk_internal(tokens, &empty, None);
        self.fast_last_sample_cfg = None;
        res?;
        Ok(self.fast_last_sample_tok)
    }

    #[inline]
    fn snapshot_conv_if_needed(
        &self,
        visit_idx: usize,
        stream_idx: usize,
        raw_ptr: u64,
        old_hist_ptr: u64,
        dim: usize,
        hist_valid: usize,
    ) -> Result<()> {
        if self.prefill_conv_snaps.is_empty() {
            return Ok(());
        }
        let h = self.cfg.text_config.hidden_size;
        let k_bytes = (3 * 1024 * 2) as u64;
        let v_bytes = (3 * 1024 * 2) as u64;
        let a_bytes = (3 * h * 2) as u64;
        let m_bytes = (3 * h * 2) as u64;
        let visit_off = (visit_idx as u64) * (k_bytes + v_bytes + a_bytes + m_bytes);
        let stream_off = match stream_idx {
            0 => 0,
            1 => k_bytes,
            2 => k_bytes + v_bytes,
            _ => k_bytes + v_bytes + a_bytes,
        };
        for &(snap_t, dst_base) in &self.prefill_conv_snaps {
            let slots = linear_commit_slots(snap_t, hist_valid);
            self.sconv_k.launch_commit_history(
                &self.stream,
                raw_ptr,
                old_hist_ptr,
                dst_base + visit_off + stream_off,
                slots,
                dim,
            )?;
        }
        Ok(())
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn snapshot_conv_tail_if_needed(
        &self,
        visit_idx: usize,
        stream_idx: usize,
        raw_ptr: u64,
        old_hist_ptr: u64,
        dim: usize,
        start_pos: usize,
        k0: usize,
    ) -> Result<()> {
        if self.prefill_conv_snaps.is_empty() {
            return Ok(());
        }
        let h = self.cfg.text_config.hidden_size;
        let k_bytes = (3 * 1024 * 2) as u64;
        let v_bytes = (3 * 1024 * 2) as u64;
        let a_bytes = (3 * h * 2) as u64;
        let m_bytes = (3 * h * 2) as u64;
        let visit_off = (visit_idx as u64) * (k_bytes + v_bytes + a_bytes + m_bytes);
        let stream_off = match stream_idx {
            0 => 0,
            1 => k_bytes,
            2 => k_bytes + v_bytes,
            _ => k_bytes + v_bytes + a_bytes,
        };
        for &(snap_t, dst_base) in &self.prefill_conv_snaps {
            if snap_t < k0 + 3 {
                bail!("dead-tail k0={k0} invalid for snap_t={snap_t} (requires snap_t >= k0 + 3)");
            }
            let slots = linear_commit_slots(snap_t - k0, start_pos + k0);
            self.sconv_k.launch_commit_history(
                &self.stream,
                raw_ptr,
                old_hist_ptr,
                dst_base + visit_off + stream_off,
                slots,
                dim,
            )?;
        }
        Ok(())
    }

    /// Shared E1 Dead-Tail `L23` (`visit_idx == 47`) pruner planner used by BOTH Layer-Major and Wavefront.
    /// Guarantees `tail_t >= 17`, accounts for `sample_positions`, `prefill_conv_snaps`, DFlash taps,
    /// `fast_last_sample_cfg`, and `wide_ckpt_active`, and checks `self.scratch.msgs` tail capacity.
    /// Toggle bit-exact L23 Dead-Tail prefill pruning (default enabled unless `GENESIS_DISABLE_DEAD_TAIL_L23=1`).
    pub fn set_dead_tail_l23_enabled(&mut self, enabled: bool) {
        self.dead_tail_l23_enabled = enabled;
    }

    fn compute_dead_tail_k0(
        &self,
        t: usize,
        start_pos: usize,
        sample_positions: &HashSet<u32>,
        tap_skip_opt: Option<usize>,
        need_final_ar: bool,
        num_blocks: usize,
    ) -> Option<usize> {
        if self.wide_ckpt_active || t <= 38 || self.weights.layers[23].is_boundary {
            return None;
        }
        let end_pos = start_pos + t;
        let mut min_needed = if need_final_ar
            || self.fast_last_sample_cfg.is_some()
            || !self.prefill_conv_snaps.is_empty()
        {
            t.saturating_sub(3)
        } else {
            t
        };
        if let Some(tap_skip) = tap_skip_opt {
            min_needed = min_needed.min(tap_skip);
        }
        for &p in sample_positions {
            let pu = p as usize;
            if pu >= start_pos && pu < end_pos {
                min_needed = min_needed.min(pu - start_pos);
            }
        }
        for &(snap_t, _) in &self.prefill_conv_snaps {
            min_needed = min_needed.min(snap_t.saturating_sub(3));
        }
        let k0 = min_needed.saturating_sub(6).min(t.saturating_sub(17));
        let tail_t = t - k0;
        let h = self.cfg.text_config.hidden_size;
        if k0 >= 32 && num_blocks * tail_t * h * 4 <= self.scratch.msgs.byte_len() {
            Some(k0)
        } else {
            None
        }
    }

    /// Dead-Tail L23 Elimination (Wave 8D): Bit-Exact Final-Visit `L23` Global + MXFP8 MoE Pruner!
    ///
    /// Computes full `[0..t)` K/V projections, dynamic `k_sconv`/`v_sconv`, Global KV page append, and
    /// `k_hist`/`v_hist` commit, then skips `W_q`, `gate_attn`, `W_r`, `Global FlashAttn`, `W_o`,
    /// `attn_sconv`, `L23 MXFP8 MoE`, and `mlp_sconv` for all dead interior rows `[0..k0)`, executing
    /// ONLY the live tail `[k0..t)` (`tail_t >= 17` on non-final chunks -> 99.8% of L23 eliminated,
    /// `tail_t = 2118` on DFlash2 final chunks -> 50-74% eliminated)! 100.000000% bit-exact!
    #[allow(clippy::too_many_arguments)]
    fn run_layer_visit47_dead_tail(
        &mut self,
        t: usize,
        start_pos: usize,
        k0: usize,
        need_h_out: bool,
        num_blocks: usize,
        h_ptr: u64,
        bs_ptr: u64,
        pos_ids_ptr: u64,
        ancestors_ptr: u64,
        commit_slots: [i32; 3],
    ) -> Result<()> {
        let layer_idx = 23usize;
        let visit_idx = 47usize;
        let tc = &self.cfg.text_config;
        let h = tc.hidden_size;
        let inter = tc.intermediate_size;
        let eps = tc.rms_norm_eps as f32;
        let lw = &self.weights.layers[layer_idx];
        let tail_t = t - k0;
        let ar_stride = t * h * 4;

        // 1. Attention Input Block AttnRes (all `t` rows for K/V; Q RMSNorm ONLY on `tail_t` rows!)
        self.loop_k.launch_block_attn_res(
            &self.stream,
            bs_ptr,
            h_ptr,
            self.weights.attn_queries[layer_idx - 1].device_ptr(),
            self.scratch.attn_res_out,
            t,
            h,
            num_blocks,
            3,
            eps,
        )?;
        let hq_ptr = self.scratch.attn_res_out;
        let hk_ptr = hq_ptr + ar_stride as u64;
        let hv_ptr = hq_ptr + (2 * ar_stride) as u64;
        let (xq_tail_ptr, xk_ptr, xv_ptr) = match &lw.attn_norm {
            AttnNormWeights::Separate { q, k, v } => {
                self.loop_k.launch_rmsnorm_f32_to_bf16(
                    &self.stream,
                    hq_ptr + (k0 * h * 4) as u64,
                    q.device_ptr(),
                    self.scratch.xq.device_ptr(),
                    tail_t,
                    h,
                    eps,
                )?;
                self.loop_k.launch_rmsnorm_f32_to_bf16(
                    &self.stream,
                    hk_ptr,
                    k.device_ptr(),
                    self.scratch.xk,
                    t,
                    h,
                    eps,
                )?;
                self.loop_k.launch_rmsnorm_f32_to_bf16(
                    &self.stream,
                    hv_ptr,
                    v.device_ptr(),
                    self.scratch.xv,
                    t,
                    h,
                    eps,
                )?;
                (self.scratch.xq.device_ptr(), self.scratch.xk, self.scratch.xv)
            }
            AttnNormWeights::Shared(nw) => {
                self.loop_k.launch_rmsnorm_f32_to_bf16(
                    &self.stream,
                    hq_ptr,
                    nw.device_ptr(),
                    self.scratch.xk,
                    t,
                    h,
                    eps,
                )?;
                (self.scratch.xk + (k0 * h * 2) as u64, self.scratch.xk, self.scratch.xk)
            }
        };

        // 2. Full-Chunk K/V Projections + Dynamic sconv4 + Global KV Append + k_hist/v_hist Commit (`t` rows!)
        let (bwq, bwk, bwv, bwo) = self.attn_mats(layer_idx);
        self.dense_proj_bf16(&self.stream, xk_ptr, bwk, self.scratch.k_raw, t, 1024, h)?;
        self.dense_proj_bf16(&self.stream, xv_ptr, bwv, self.scratch.v_raw, t, 1024, h)?;

        let cs = &self.conv_states[visit_idx];
        let g_idx = self.visit_to_global[visit_idx].expect("visit 47 (L23) must be global");
        let use_fused_kv_colv = self.flash_attn_prefill.is_some() && t > 16;
        if use_fused_kv_colv {
            let (k_sw_ptr, v_sw_ptr, dk_ptr, dv_ptr) = match &lw.kv_sconv {
                KvSConvWeights::Static { k_w, v_w } => (k_w.device_ptr(), v_w.device_ptr(), 0u64, 0u64),
                KvSConvWeights::Dynamic { k_static, k_proj, v_static, v_proj } => {
                    self.dense_k.matmul_bf16_to_f32(&self.stream, xk_ptr, k_proj.device_ptr(), self.scratch.dyn_w, t, 32, h)?;
                    self.dense_k.matmul_bf16_to_f32(&self.stream, xv_ptr, v_proj.device_ptr(), self.scratch.dyn_w_v, t, 32, h)?;
                    (k_static.device_ptr(), v_static.device_ptr(), self.scratch.dyn_w, self.scratch.dyn_w_v)
                }
            };
            let gkv = &self.global_kv[g_idx];
            self.flash_attn_k.sconv_clip_append_global_fp8_colv(
                &self.stream,
                self.scratch.k_raw, cs.k_hist.device_ptr(), k_sw_ptr, dk_ptr,
                self.scratch.v_raw, cs.v_hist.device_ptr(), v_sw_ptr, dv_ptr,
                ancestors_ptr,
                gkv.k_pages.device_ptr(), gkv.k_scales.device_ptr(), gkv.v_pages.device_ptr(),
                self.page_table.device_ptr(),
                start_pos, t, 8,
                tc.qk_l2_clip_threshold as f32, eps,
            )?;
            self.snapshot_conv_if_needed(visit_idx, 0, self.scratch.k_raw, cs.k_hist.device_ptr(), 1024, start_pos)?;
            self.sconv_k.launch_commit_history_inplace(&self.stream, self.scratch.k_raw, cs.k_hist.device_ptr(), commit_slots, 1024)?;
            self.snapshot_conv_if_needed(visit_idx, 1, self.scratch.v_raw, cs.v_hist.device_ptr(), 1024, start_pos)?;
            self.sconv_k.launch_commit_history_inplace(&self.stream, self.scratch.v_raw, cs.v_hist.device_ptr(), commit_slots, 1024)?;
        } else {
            match &lw.kv_sconv {
                KvSConvWeights::Static { k_w, .. } => {
                    self.sconv_k.launch_static(&self.stream, self.scratch.k_raw, cs.k_hist.device_ptr(), k_w.device_ptr(), ancestors_ptr, self.scratch.k_conv, t, 1024)?;
                }
                KvSConvWeights::Dynamic { k_static, k_proj, .. } => {
                    self.dense_k.matmul_bf16_to_f32(&self.stream, xk_ptr, k_proj.device_ptr(), self.scratch.dyn_w, t, 32, h)?;
                    self.sconv_k.launch_dynamic(&self.stream, self.scratch.k_raw, cs.k_hist.device_ptr(), k_static.device_ptr(), self.scratch.dyn_w, ancestors_ptr, self.scratch.k_conv, t, 1024, 8, 128)?;
                }
            }
            self.snapshot_conv_if_needed(visit_idx, 0, self.scratch.k_raw, cs.k_hist.device_ptr(), 1024, start_pos)?;
            self.sconv_k.launch_commit_history_inplace(&self.stream, self.scratch.k_raw, cs.k_hist.device_ptr(), commit_slots, 1024)?;
            self.elem_k.l2_clip_bf16(&self.stream, self.scratch.k_conv, t, 8, 128, tc.qk_l2_clip_threshold as f32)?;

            match &lw.kv_sconv {
                KvSConvWeights::Static { v_w, .. } => {
                    self.sconv_k.launch_static(&self.stream, self.scratch.v_raw, cs.v_hist.device_ptr(), v_w.device_ptr(), ancestors_ptr, self.scratch.v_conv, t, 1024)?;
                }
                KvSConvWeights::Dynamic { v_static, v_proj, .. } => {
                    self.dense_k.matmul_bf16_to_f32(&self.stream, xv_ptr, v_proj.device_ptr(), self.scratch.dyn_w, t, 32, h)?;
                    self.sconv_k.launch_dynamic(&self.stream, self.scratch.v_raw, cs.v_hist.device_ptr(), v_static.device_ptr(), self.scratch.dyn_w, ancestors_ptr, self.scratch.v_conv, t, 1024, 8, 128)?;
                }
            }
            self.snapshot_conv_if_needed(visit_idx, 1, self.scratch.v_raw, cs.v_hist.device_ptr(), 1024, start_pos)?;
            self.sconv_k.launch_commit_history_inplace(&self.stream, self.scratch.v_raw, cs.v_hist.device_ptr(), commit_slots, 1024)?;
            self.elem_k.v_rmsnorm_no_gamma(&self.stream, self.scratch.v_conv, t, 8, 128, eps)?;

            let gkv = &self.global_kv[g_idx];
            if self.flash_attn_prefill.is_some() {
                self.flash_attn_k.append_global_fp8_colv(
                    &self.stream, self.scratch.k_conv, self.scratch.v_conv,
                    gkv.k_pages.device_ptr(), gkv.k_scales.device_ptr(), gkv.v_pages.device_ptr(),
                    self.page_table.device_ptr(), start_pos, t, 8,
                )?;
            } else {
                self.attn_k.append_global_fp8_paged(
                    &self.stream, self.scratch.k_conv, self.scratch.v_conv,
                    gkv.k_pages.device_ptr(), gkv.k_scales.device_ptr(),
                    gkv.v_pages.device_ptr(), gkv.v_scales.device_ptr(),
                    self.page_table.device_ptr(), start_pos, t, 8,
                )?;
            }
        }

        // 3. Tail-ONLY Q / Gate / R / Sinks + Global FlashAttn + Gated W_o (`tail_t` rows starting at `start_pos + k0`!)
        let pos_ids_tail = pos_ids_ptr + (k0 * 4) as u64;
        let use_tma_tail = tail_t > 16 && matches!(bwq, DenseMatrix::RowFp8 { .. } | DenseMatrix::Mxfp8 { .. });
        if use_tma_tail {
            self.dense_quantize_a(&self.stream, xq_tail_ptr, tail_t, h)?;
            self.dense_proj_prequant_bf16(&self.stream, xq_tail_ptr, bwq, self.scratch.q, tail_t, 3072, h)?;
            self.dense_proj_prequant_bf16(&self.stream, xq_tail_ptr, &lw.gate_attn, self.scratch.gate_attn, tail_t, 3072, h)?;
            self.dense_k.matmul_bf16(&self.stream, xq_tail_ptr, lw.wr.device_ptr(), self.scratch.r, tail_t, 384, h)?;
        } else {
            self.dense_proj_bf16(&self.stream, xq_tail_ptr, bwq, self.scratch.q, tail_t, 3072, h)?;
            self.dense_proj_bf16(&self.stream, xq_tail_ptr, &lw.gate_attn, self.scratch.gate_attn, tail_t, 3072, h)?;
            self.dense_k.matmul_bf16(&self.stream, xq_tail_ptr, lw.wr.device_ptr(), self.scratch.r, tail_t, 384, h)?;
        }
        self.elem_k.scaled_l2_clip_logscale(
            &self.stream, self.scratch.q, lw.q_clip_scale.device_ptr(), pos_ids_tail,
            tail_t, 24, 128, tc.qk_l2_clip_threshold as f32, true,
            tc.log_scaling_alpha as f32, tc.log_scaling_n_floor as f32,
        )?;
        self.elem_k.scaled_l2_clip_logscale(
            &self.stream, self.scratch.r, lw.rel_clip_scale.device_ptr(), pos_ids_tail,
            tail_t, 24, 16, tc.rel_l2_clip_threshold as f32, true,
            tc.log_scaling_alpha as f32, tc.log_scaling_n_floor as f32,
        )?;
        self.dense_k.matmul_bf16_to_f32(&self.stream, xq_tail_ptr, lw.sink_proj.device_ptr(), self.scratch.sinks, tail_t, 24, h)?;

        self.run_hybrid_attn_prefill_ex(
            visit_idx, lw,
            self.scratch.q, self.scratch.r, self.scratch.sinks,
            0, 0,
            pos_ids_tail, self.scratch.attn_out, start_pos + k0, tail_t,
            t > 256,
        )?;

        if use_tma_tail {
            self.dense_tma_k.gated_attn_mul_quantize_mxfp8(
                &self.stream, self.scratch.attn_out, self.scratch.gate_attn,
                self.scratch.dense_aq, self.scratch.dense_as, tail_t, 3072,
            )?;
            self.dense_proj_prequant_bf16(&self.stream, self.scratch.attn_out, bwo, self.scratch.wo_out, tail_t, h, 3072)?;
        } else {
            self.elem_k.gated_attn_mul_bf16(&self.stream, self.scratch.attn_out, self.scratch.gate_attn, self.scratch.attn_out, tail_t * 3072)?;
            self.dense_proj_bf16(&self.stream, self.scratch.attn_out, bwo, self.scratch.wo_out, tail_t, h, 3072)?;
        }

        // 4. Tail-ONLY post-attn sconv4 + residual + compact block_states + L23 MXFP8 MoE (`tail_t` rows!)
        // For every local row `j >= 3`, `ancestors_ptr` ALREADY holds `[j-1, j-2, j-3]` on GPU (zero H2D copy!);
        // rows `j < 3` are strictly `< min_needed - 3` and never observed by `mlp_sconv` or any hist/snap/output!
        let anc_tail_ptr = ancestors_ptr;
        let h_tail_ptr = h_ptr + (k0 * h * 4) as u64;
        if tail_t >= 16 {
            self.sconv_k.launch_static_resid_f32(
                &self.stream, self.scratch.wo_out, cs.attn_hist.device_ptr(),
                lw.attn_sconv.device_ptr(), anc_tail_ptr, h_tail_ptr, self.scratch.residual.device_ptr(), tail_t, h,
            )?;
        } else {
            self.sconv_k.launch_static(
                &self.stream, self.scratch.wo_out, cs.attn_hist.device_ptr(),
                lw.attn_sconv.device_ptr(), anc_tail_ptr, self.scratch.sc_out_attn, tail_t, h,
            )?;
            self.elem_k.add_f32_bf16(&self.stream, h_tail_ptr, self.scratch.sc_out_attn, self.scratch.residual.device_ptr(), tail_t * h)?;
        }
        let commit_tail = linear_commit_slots(tail_t, start_pos + k0);
        self.snapshot_conv_tail_if_needed(visit_idx, 2, self.scratch.wo_out, cs.attn_hist.device_ptr(), h, start_pos, k0)?;
        self.sconv_k.launch_commit_history_inplace(&self.stream, self.scratch.wo_out, cs.attn_hist.device_ptr(), commit_tail, h)?;

        // Pack the live tail `[num_blocks, tail_t, h]` of `block_states` into idle `self.scratch.msgs`!
        let bs_tail_ptr = self.scratch.msgs.device_ptr();
        let row_bytes_f32 = h * 4;
        let tail_blk_bytes = tail_t * row_bytes_f32;
        for b_idx in 0..num_blocks {
            let src = bs_ptr + (b_idx * ar_stride + k0 * row_bytes_f32) as u64;
            let dst = bs_tail_ptr + (b_idx * tail_blk_bytes) as u64;
            self.ctx.memcpy_dtod_async(&self.stream, dst, src, tail_blk_bytes)?;
        }

        if tail_t > 16 {
            self.loop_k.launch_block_attn_res_rmsnorm_bf16(
                &self.stream, bs_tail_ptr, self.scratch.residual.device_ptr(),
                self.weights.mlp_queries[layer_idx].device_ptr(),
                lw.mlp_norm.device_ptr(), self.scratch.xq.device_ptr(),
                tail_t, h, num_blocks, eps,
            )?;
        } else {
            self.loop_k.launch_block_attn_res(
                &self.stream, bs_tail_ptr, self.scratch.residual.device_ptr(),
                self.weights.mlp_queries[layer_idx].device_ptr(),
                self.scratch.attn_res_out, tail_t, h, num_blocks, 1, eps,
            )?;
            self.loop_k.launch_rmsnorm_f32_to_bf16(
                &self.stream, self.scratch.attn_res_out, lw.mlp_norm.device_ptr(),
                self.scratch.xq.device_ptr(), tail_t, h, eps,
            )?;
        }

        self.run_router_prefill(self.scratch.xq.device_ptr(), lw, tail_t, h, tc.route_scale as f32)?;
        self.run_moe_tma_prefill(lw, self.scratch.xq.device_ptr(), tail_t, h, inter)?;

        if need_h_out {
            if tail_t >= 16 {
                self.sconv_k.launch_static_resid_f32(
                    &self.stream, self.scratch.moe_out, cs.mlp_hist.device_ptr(),
                    lw.mlp_sconv.device_ptr(), anc_tail_ptr, self.scratch.residual.device_ptr(), h_tail_ptr, tail_t, h,
                )?;
            } else {
                self.sconv_k.launch_static(
                    &self.stream, self.scratch.moe_out, cs.mlp_hist.device_ptr(),
                    lw.mlp_sconv.device_ptr(), anc_tail_ptr, self.scratch.sc_out_moe, tail_t, h,
                )?;
                self.elem_k.add_f32_bf16(&self.stream, self.scratch.residual.device_ptr(), self.scratch.sc_out_moe, h_tail_ptr, tail_t * h)?;
            }
        }
        self.snapshot_conv_tail_if_needed(visit_idx, 3, self.scratch.moe_out, cs.mlp_hist.device_ptr(), h, start_pos, k0)?;
        self.sconv_k.launch_commit_history_inplace(&self.stream, self.scratch.moe_out, cs.mlp_hist.device_ptr(), commit_tail, h)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer_on_ptrs(
        &mut self,
        layer_idx: usize,
        visit_idx: usize,
        t: usize,
        start_pos: usize,
        num_blocks: &mut usize,
        has_messages: bool,
        h_ptr: u64,
        bs_ptr: u64,
        pos_ids_ptr: u64,
        ancestors_ptr: u64,
        commit_slots: [i32; 3],
    ) -> Result<()> {
        let tc = &self.cfg.text_config;
        let h = tc.hidden_size; // 2304
        let inter = tc.intermediate_size; // 1152
        let eps = tc.rms_norm_eps as f32;
        let tok_bytes_f32 = t * h * 4;
        let msg_stride = if t > 16 { t * h * 2 } else { tok_bytes_f32 };
        let lw = &self.weights.layers[layer_idx];

        // Compute xq, xk, xv (fused block_attn_res+rmsnorm when non-message SWA)
        let (xq_ptr, xk_ptr, xv_ptr) = if !has_messages && !lw.is_global && layer_idx > 0 && t > 16 {
            let nw = match &lw.attn_norm {
                AttnNormWeights::Shared(nw) => nw.device_ptr(),
                AttnNormWeights::Separate { q, .. } => q.device_ptr(),
            };
            self.loop_k.launch_block_attn_res_rmsnorm_bf16(
                &self.stream, bs_ptr, h_ptr,
                self.weights.attn_queries[layer_idx - 1].device_ptr(),
                nw, self.scratch.xq.device_ptr(), t, h, *num_blocks, eps,
            )?;
            let p = self.scratch.xq.device_ptr();
            (p, p, p)
        } else {
            let use_f16_ar = has_messages && t > 16 && tc.loop_config.gate_rank == 64;
            let ar_stride = if use_f16_ar { t * h * 2 } else { tok_bytes_f32 };
            let (hq_ptr, hk_ptr, hv_ptr) = if layer_idx == 0 {
                (h_ptr, h_ptr, h_ptr)
            } else {
                let nq = if lw.is_global { 3 } else { 1 };
                if use_f16_ar {
                    self.loop_k.launch_block_attn_res_f16(
                        &self.stream,
                        bs_ptr,
                        h_ptr,
                        self.weights.attn_queries[layer_idx - 1].device_ptr(),
                        self.scratch.attn_res_out,
                        t,
                        h,
                        *num_blocks,
                        nq,
                        eps,
                    )?;
                } else {
                    self.loop_k.launch_block_attn_res(
                        &self.stream,
                        bs_ptr,
                        h_ptr,
                        self.weights.attn_queries[layer_idx - 1].device_ptr(),
                        self.scratch.attn_res_out,
                        t,
                        h,
                        *num_blocks,
                        nq,
                        eps,
                    )?;
                }
                let base = self.scratch.attn_res_out;
                if lw.is_global {
                    (base, base + ar_stride as u64, base + (2 * ar_stride) as u64)
                } else {
                    (base, base, base)
                }
            };

            if has_messages {
                let ctrl = lw.controllers.as_ref().expect("core layer must have controllers");
                let msg_base = self.scratch.msgs.device_ptr();
                let (nq_w, nk_w, nv_w) = match &lw.attn_norm {
                    AttnNormWeights::Shared(nw) => (nw.device_ptr(), nw.device_ptr(), nw.device_ptr()),
                    AttnNormWeights::Separate { q, k, v } => (q.device_ptr(), k.device_ptr(), v.device_ptr()),
                };
                self.run_message_gate_qkv_rmsnorm_prefill(
                    hq_ptr, hk_ptr, hv_ptr, msg_base, msg_stride, ctrl,
                    nq_w, nk_w, nv_w, self.scratch.xq.device_ptr(), self.scratch.xk, self.scratch.xv,
                    t, h, tc.loop_config.gate_rank, eps, use_f16_ar,
                )?;
                (self.scratch.xq.device_ptr(), self.scratch.xk, self.scratch.xv)
            } else {
                match &lw.attn_norm {
                    AttnNormWeights::Shared(nw) => {
                        self.loop_k.launch_rmsnorm_f32_to_bf16(&self.stream, hq_ptr, nw.device_ptr(), self.scratch.xq.device_ptr(), t, h, eps)?;
                        let p = self.scratch.xq.device_ptr();
                        (p, p, p)
                    }
                    AttnNormWeights::Separate { q, k, v } => {
                        self.loop_k.launch_rmsnorm_f32_to_bf16(&self.stream, hq_ptr, q.device_ptr(), self.scratch.xq.device_ptr(), t, h, eps)?;
                        self.loop_k.launch_rmsnorm_f32_to_bf16(&self.stream, hk_ptr, k.device_ptr(), self.scratch.xk, t, h, eps)?;
                        self.loop_k.launch_rmsnorm_f32_to_bf16(&self.stream, hv_ptr, v.device_ptr(), self.scratch.xv, t, h, eps)?;
                        (self.scratch.xq.device_ptr(), self.scratch.xk, self.scratch.xv)
                    }
                }
            }
        };

        // Quantize xq ONCE and reuse across wq, gate_attn (and wk, wv when shared!);
        // keep tiny wr [384, 2304] (1.5% of dense FLOPs) in BF16 so relative softmax bias R stays crisp.
        let (bwq, bwk, bwv, bwo) = self.attn_mats(layer_idx);
        let use_tma_fp8 = t > 16 && matches!(bwq, DenseMatrix::RowFp8 { .. } | DenseMatrix::Mxfp8 { .. });
        if use_tma_fp8 {
            self.dense_quantize_a(&self.stream, xq_ptr, t, h)?;
            let shared_kv = xk_ptr == xq_ptr && xv_ptr == xq_ptr;
            if let (
                DenseMatrix::RowFp8 { row_scales: rsq, tmap_b: tmq, .. },
                DenseMatrix::RowFp8 { row_scales: rsg, tmap_b: tmg, .. },
                DenseMatrix::RowFp8 { row_scales: rsk, tmap_b: tmk, .. },
                DenseMatrix::RowFp8 { row_scales: rsv, tmap_b: tmv, .. },
            ) = (bwq, &lw.gate_attn, bwk, bwv)
            {
                self.dense_tma_k.dense_tma_rowfp8_qkvg_bf16(
                    &self.stream,
                    self.scratch.tmap_dense_a_2304,
                    *tmq, *tmg, *tmk, *tmv,
                    self.scratch.dense_as,
                    rsq.device_ptr(), rsg.device_ptr(), rsk.device_ptr(), rsv.device_ptr(),
                    self.scratch.q, self.scratch.gate_attn, self.scratch.k_raw, self.scratch.v_raw,
                    t, h, shared_kv,
                )?;
                self.dense_k.matmul_bf16(&self.stream, xq_ptr, lw.wr.device_ptr(), self.scratch.r, t, 384, h)?;
                if !shared_kv {
                    self.dense_proj_bf16(&self.stream, xk_ptr, bwk, self.scratch.k_raw, t, 1024, h)?;
                    self.dense_proj_bf16(&self.stream, xv_ptr, bwv, self.scratch.v_raw, t, 1024, h)?;
                }
            } else {
                self.dense_proj_prequant_bf16(&self.stream, xq_ptr, bwq, self.scratch.q, t, 3072, h)?;
                self.dense_proj_prequant_bf16(&self.stream, xq_ptr, &lw.gate_attn, self.scratch.gate_attn, t, 3072, h)?;
                self.dense_k.matmul_bf16(&self.stream, xq_ptr, lw.wr.device_ptr(), self.scratch.r, t, 384, h)?;
                if shared_kv {
                    self.dense_proj_prequant_bf16(&self.stream, xk_ptr, bwk, self.scratch.k_raw, t, 1024, h)?;
                    self.dense_proj_prequant_bf16(&self.stream, xv_ptr, bwv, self.scratch.v_raw, t, 1024, h)?;
                } else {
                    self.dense_proj_bf16(&self.stream, xk_ptr, bwk, self.scratch.k_raw, t, 1024, h)?;
                    self.dense_proj_bf16(&self.stream, xv_ptr, bwv, self.scratch.v_raw, t, 1024, h)?;
                }
            }
        } else {
            self.dense_proj_bf16(&self.stream, xq_ptr, bwq, self.scratch.q, t, 3072, h)?;
            self.dense_proj_bf16(&self.stream, xq_ptr, &lw.gate_attn, self.scratch.gate_attn, t, 3072, h)?;
            self.dense_k.matmul_bf16(&self.stream, xq_ptr, lw.wr.device_ptr(), self.scratch.r, t, 384, h)?;
            self.dense_proj_bf16(&self.stream, xk_ptr, bwk, self.scratch.k_raw, t, 1024, h)?;
            self.dense_proj_bf16(&self.stream, xv_ptr, bwv, self.scratch.v_raw, t, 1024, h)?;
        }

        self.elem_k.scaled_l2_clip_logscale(
            &self.stream, self.scratch.q, lw.q_clip_scale.device_ptr(), pos_ids_ptr,
            t, 24, 128, tc.qk_l2_clip_threshold as f32, lw.is_global,
            tc.log_scaling_alpha as f32, tc.log_scaling_n_floor as f32,
        )?;
        self.elem_k.scaled_l2_clip_logscale(
            &self.stream, self.scratch.r, lw.rel_clip_scale.device_ptr(), pos_ids_ptr,
            t, 24, 16, tc.rel_l2_clip_threshold as f32, lw.is_global,
            tc.log_scaling_alpha as f32, tc.log_scaling_n_floor as f32,
        )?;
        self.dense_k.matmul_bf16_to_f32(&self.stream, xq_ptr, lw.sink_proj.device_ptr(), self.scratch.sinks, t, 24, h)?;

        let cs = &self.conv_states[visit_idx];
        let use_fused_kv_colv = self.flash_attn_prefill.is_some() && t > 16;
        if use_fused_kv_colv {
            if let Some(g_idx) = self.visit_to_global[visit_idx] {
                let (k_sw_ptr, v_sw_ptr, dk_ptr, dv_ptr) = match &lw.kv_sconv {
                    KvSConvWeights::Static { k_w, v_w } => (k_w.device_ptr(), v_w.device_ptr(), 0u64, 0u64),
                    KvSConvWeights::Dynamic { k_static, k_proj, v_static, v_proj } => {
                        self.dense_k.matmul_bf16_to_f32(&self.stream, xk_ptr, k_proj.device_ptr(), self.scratch.dyn_w, t, 32, h)?;
                        self.dense_k.matmul_bf16_to_f32(&self.stream, xv_ptr, v_proj.device_ptr(), self.scratch.dyn_w_v, t, 32, h)?;
                        (k_static.device_ptr(), v_static.device_ptr(), self.scratch.dyn_w, self.scratch.dyn_w_v)
                    }
                };
                let gkv = &self.global_kv[g_idx];
                self.flash_attn_k.sconv_clip_append_global_fp8_colv(
                    &self.stream,
                    self.scratch.k_raw, cs.k_hist.device_ptr(), k_sw_ptr, dk_ptr,
                    self.scratch.v_raw, cs.v_hist.device_ptr(), v_sw_ptr, dv_ptr,
                    ancestors_ptr,
                    gkv.k_pages.device_ptr(), gkv.k_scales.device_ptr(), gkv.v_pages.device_ptr(),
                    self.page_table.device_ptr(),
                    start_pos, t, 8,
                    tc.qk_l2_clip_threshold as f32, eps,
                )?;
            } else {
                let s_idx = self.visit_to_swa[visit_idx].unwrap();
                let skv = &self.swa_kv[s_idx];
                let ring_pages = self.ring_cap / 64;
                let (k_sw_ptr, v_sw_ptr) = match &lw.kv_sconv {
                    KvSConvWeights::Static { k_w, v_w } => (k_w.device_ptr(), v_w.device_ptr()),
                    KvSConvWeights::Dynamic { .. } => unreachable!("SWA layers use static kv_sconv"),
                };
                let swa_first_page = start_pos.saturating_sub(tc.sliding_window_size) / 64;
                let swa_last_page = (start_pos + t - 1) / 64;
                let swa_span_pages = swa_last_page - swa_first_page + 1;
                if swa_span_pages <= ring_pages {
                    self.flash_attn_k.sconv_clip_append_swa_fp8_colv(
                        &self.stream,
                        self.scratch.k_raw, cs.k_hist.device_ptr(), k_sw_ptr,
                        self.scratch.v_raw, cs.v_hist.device_ptr(), v_sw_ptr,
                        ancestors_ptr,
                        skv.k_ring.device_ptr(), skv.k_scales.device_ptr(), skv.v_ring.device_ptr(),
                        start_pos, t, 8, ring_pages,
                        tc.qk_l2_clip_threshold as f32, eps,
                    )?;
                } else {
                    let work_pages = self.scratch.swa_work_pages;
                    if work_pages < swa_span_pages {
                        bail!(
                            "swa_work_pages ({work_pages}) too small for swa_span_pages={swa_span_pages} (start_pos={start_pos}, t={t}, W={})",
                            tc.sliding_window_size
                        );
                    }
                    if start_pos > 0 {
                        let hist_start = start_pos.saturating_sub(tc.sliding_window_size);
                        let first_hp = hist_start / 64;
                        let last_hp = (start_pos - 1) / 64;
                        self.dense_tma_k.swa_copy_frontier_pages(
                            &self.stream,
                            skv.k_ring.device_ptr(), skv.k_scales.device_ptr(), skv.v_ring.device_ptr(),
                            self.scratch.swa_work_k, self.scratch.swa_work_ks, self.scratch.swa_work_v,
                            first_hp, last_hp - first_hp + 1, ring_pages, work_pages,
                        )?;
                    }
                    self.flash_attn_k.sconv_clip_append_swa_fp8_colv(
                        &self.stream,
                        self.scratch.k_raw, cs.k_hist.device_ptr(), k_sw_ptr,
                        self.scratch.v_raw, cs.v_hist.device_ptr(), v_sw_ptr,
                        ancestors_ptr,
                        self.scratch.swa_work_k, self.scratch.swa_work_ks, self.scratch.swa_work_v,
                        start_pos, t, 8, work_pages,
                        tc.qk_l2_clip_threshold as f32, eps,
                    )?;
                }
            }
            self.snapshot_conv_if_needed(visit_idx, 0, self.scratch.k_raw, cs.k_hist.device_ptr(), 1024, start_pos)?;
            self.sconv_k.launch_commit_history_inplace(&self.stream, self.scratch.k_raw, cs.k_hist.device_ptr(), commit_slots, 1024)?;
            if self.wide_ckpt_active && t >= 64 {
                if let Some(ref wc) = self.wide_copy {
                    self.sconv_k.save_ckpt64(&self.stream, self.scratch.k_raw, wc.ckpt1_ptr(visit_idx, 1), t / 64, 1024)?;
                }
            }
            self.snapshot_conv_if_needed(visit_idx, 1, self.scratch.v_raw, cs.v_hist.device_ptr(), 1024, start_pos)?;
            self.sconv_k.launch_commit_history_inplace(&self.stream, self.scratch.v_raw, cs.v_hist.device_ptr(), commit_slots, 1024)?;
            if self.wide_ckpt_active && t >= 64 {
                if let Some(ref wc) = self.wide_copy {
                    self.sconv_k.save_ckpt64(&self.stream, self.scratch.v_raw, wc.ckpt1_ptr(visit_idx, 2), t / 64, 1024)?;
                }
            }
            // Hybrid FlashAttention (KV already fused-sconv-clipped-appended directly into Col-V pages!)
            self.run_hybrid_attn_prefill(
                visit_idx, lw,
                self.scratch.q, self.scratch.r, self.scratch.sinks,
                0, 0,
                pos_ids_ptr, self.scratch.attn_out, start_pos, t,
            )?;
        } else {
            match &lw.kv_sconv {
                KvSConvWeights::Static { k_w, .. } => {
                    self.sconv_k.launch_static(
                        &self.stream, self.scratch.k_raw, cs.k_hist.device_ptr(),
                        k_w.device_ptr(), ancestors_ptr, self.scratch.k_conv, t, 1024,
                    )?;
                }
                KvSConvWeights::Dynamic { k_static, k_proj, .. } => {
                    self.dense_k.matmul_bf16_to_f32(&self.stream, xk_ptr, k_proj.device_ptr(), self.scratch.dyn_w, t, 32, h)?;
                    self.sconv_k.launch_dynamic(
                        &self.stream, self.scratch.k_raw, cs.k_hist.device_ptr(),
                        k_static.device_ptr(), self.scratch.dyn_w, ancestors_ptr, self.scratch.k_conv,
                        t, 1024, 8, 128,
                    )?;
                }
            }
            self.snapshot_conv_if_needed(visit_idx, 0, self.scratch.k_raw, cs.k_hist.device_ptr(), 1024, start_pos)?;
            self.sconv_k.launch_commit_history_inplace(&self.stream, self.scratch.k_raw, cs.k_hist.device_ptr(), commit_slots, 1024)?;
            if self.wide_ckpt_active && t >= 64 {
                if let Some(ref wc) = self.wide_copy {
                    self.sconv_k.save_ckpt64(&self.stream, self.scratch.k_raw, wc.ckpt1_ptr(visit_idx, 1), t / 64, 1024)?;
                }
            }
            self.elem_k.l2_clip_bf16(&self.stream, self.scratch.k_conv, t, 8, 128, tc.qk_l2_clip_threshold as f32)?;

            match &lw.kv_sconv {
                KvSConvWeights::Static { v_w, .. } => {
                    self.sconv_k.launch_static(
                        &self.stream, self.scratch.v_raw, cs.v_hist.device_ptr(),
                        v_w.device_ptr(), ancestors_ptr, self.scratch.v_conv, t, 1024,
                    )?;
                }
                KvSConvWeights::Dynamic { v_static, v_proj, .. } => {
                    self.dense_k.matmul_bf16_to_f32(&self.stream, xv_ptr, v_proj.device_ptr(), self.scratch.dyn_w, t, 32, h)?;
                    self.sconv_k.launch_dynamic(
                        &self.stream, self.scratch.v_raw, cs.v_hist.device_ptr(),
                        v_static.device_ptr(), self.scratch.dyn_w, ancestors_ptr, self.scratch.v_conv,
                        t, 1024, 8, 128,
                    )?;
                }
            }
            self.snapshot_conv_if_needed(visit_idx, 1, self.scratch.v_raw, cs.v_hist.device_ptr(), 1024, start_pos)?;
            self.sconv_k.launch_commit_history_inplace(&self.stream, self.scratch.v_raw, cs.v_hist.device_ptr(), commit_slots, 1024)?;
            if self.wide_ckpt_active && t >= 64 {
                if let Some(ref wc) = self.wide_copy {
                    self.sconv_k.save_ckpt64(&self.stream, self.scratch.v_raw, wc.ckpt1_ptr(visit_idx, 2), t / 64, 1024)?;
                }
            }
            self.elem_k.v_rmsnorm_no_gamma(&self.stream, self.scratch.v_conv, t, 8, 128, eps)?;

            // Append KV + Hybrid FlashAttention
            self.run_hybrid_attn_prefill(
                visit_idx, lw,
                self.scratch.q, self.scratch.r, self.scratch.sinks,
                self.scratch.k_conv, self.scratch.v_conv,
                pos_ids_ptr, self.scratch.attn_out, start_pos, t,
            )?;
        }

        // Gated output projection + post-attention sconv4 + fused residual add/boundary!
        if use_tma_fp8 {
            self.dense_tma_k.gated_attn_mul_quantize_mxfp8(
                &self.stream, self.scratch.attn_out, self.scratch.gate_attn,
                self.scratch.dense_aq, self.scratch.dense_as, t, 3072,
            )?;
            self.dense_proj_prequant_bf16(&self.stream, self.scratch.attn_out, bwo, self.scratch.wo_out, t, h, 3072)?;
        } else {
            self.elem_k.gated_attn_mul_bf16(&self.stream, self.scratch.attn_out, self.scratch.gate_attn, self.scratch.attn_out, t * 3072)?;
            self.dense_proj_bf16(&self.stream, self.scratch.attn_out, bwo, self.scratch.wo_out, t, h, 3072)?;
        }

        if lw.is_boundary {
            let blk_dst = bs_ptr + (*num_blocks * tok_bytes_f32) as u64;
            self.ctx.memcpy_dtod_async(&self.stream, blk_dst, h_ptr, tok_bytes_f32)?;
            *num_blocks += 1;
        }
        if t >= 16 {
            let resid_in = if lw.is_boundary { 0 } else { h_ptr };
            self.sconv_k.launch_static_resid_f32(
                &self.stream, self.scratch.wo_out, cs.attn_hist.device_ptr(),
                lw.attn_sconv.device_ptr(), ancestors_ptr, resid_in, self.scratch.residual.device_ptr(), t, h,
            )?;
        } else {
            self.sconv_k.launch_static(&self.stream, self.scratch.wo_out, cs.attn_hist.device_ptr(), lw.attn_sconv.device_ptr(), ancestors_ptr, self.scratch.sc_out_attn, t, h)?;
            if lw.is_boundary {
                self.elem_k.bf16_to_f32(&self.stream, self.scratch.sc_out_attn, self.scratch.residual.device_ptr(), t * h)?;
            } else {
                self.elem_k.add_f32_bf16(&self.stream, h_ptr, self.scratch.sc_out_attn, self.scratch.residual.device_ptr(), t * h)?;
            }
        }
        self.snapshot_conv_if_needed(visit_idx, 2, self.scratch.wo_out, cs.attn_hist.device_ptr(), h, start_pos)?;
        self.sconv_k.launch_commit_history_inplace(&self.stream, self.scratch.wo_out, cs.attn_hist.device_ptr(), commit_slots, h)?;
        if self.wide_ckpt_active && t >= 64 {
            if let Some(ref wc) = self.wide_copy {
                self.sconv_k.save_ckpt64(&self.stream, self.scratch.wo_out, wc.ckpt1_ptr(visit_idx, 0), t / 64, h)?;
            }
        }

        // MoE MLP prep (uses Overlay A1 -> writes persistent scratch.xq)
        if !has_messages && t > 16 {
            self.loop_k.launch_block_attn_res_rmsnorm_bf16(
                &self.stream, bs_ptr, self.scratch.residual.device_ptr(),
                self.weights.mlp_queries[layer_idx].device_ptr(),
                lw.mlp_norm.device_ptr(), self.scratch.xq.device_ptr(),
                t, h, *num_blocks, eps,
            )?;
        } else {
            let use_f16_ar = has_messages && t > 16 && tc.loop_config.gate_rank == 64;
            if use_f16_ar {
                self.loop_k.launch_block_attn_res_f16(
                    &self.stream,
                    bs_ptr,
                    self.scratch.residual.device_ptr(),
                    self.weights.mlp_queries[layer_idx].device_ptr(),
                    self.scratch.attn_res_out,
                    t,
                    h,
                    *num_blocks,
                    1,
                    eps,
                )?;
            } else {
                self.loop_k.launch_block_attn_res(
                    &self.stream,
                    bs_ptr,
                    self.scratch.residual.device_ptr(),
                    self.weights.mlp_queries[layer_idx].device_ptr(),
                    self.scratch.attn_res_out,
                    t,
                    h,
                    *num_blocks,
                    1,
                    eps,
                )?;
            }
            if has_messages {
                let ctrl = lw.controllers.as_ref().unwrap();
                let mlp_msg = self.scratch.msgs.device_ptr() + (3 * msg_stride) as u64;
                self.run_message_gate_rmsnorm_prefill(
                    self.scratch.attn_res_out, mlp_msg, ctrl.mlp.down_h.as_ref().unwrap().device_ptr(),
                    &ctrl.mlp, lw.mlp_norm.device_ptr(),
                    self.scratch.xq.device_ptr(), t, h, tc.loop_config.gate_rank, eps, use_f16_ar,
                )?;
            } else {
                self.loop_k.launch_rmsnorm_f32_to_bf16(&self.stream, self.scratch.attn_res_out, lw.mlp_norm.device_ptr(), self.scratch.xq.device_ptr(), t, h, eps)?;
            }
        }

        // Overlay B: Router + SM120a TMA Grouped MoE (zero host syncs!)
        self.run_router_prefill(self.scratch.xq.device_ptr(), lw, t, h, tc.route_scale as f32)?;
        self.run_moe_tma_prefill(lw, self.scratch.xq.device_ptr(), t, h, inter)?;

        // Post-MLP sconv4 + fused final residual add -> h_ptr
        if t >= 16 {
            self.sconv_k.launch_static_resid_f32(
                &self.stream, self.scratch.moe_out, cs.mlp_hist.device_ptr(),
                lw.mlp_sconv.device_ptr(), ancestors_ptr, self.scratch.residual.device_ptr(), h_ptr, t, h,
            )?;
        } else {
            self.sconv_k.launch_static(&self.stream, self.scratch.moe_out, cs.mlp_hist.device_ptr(), lw.mlp_sconv.device_ptr(), ancestors_ptr, self.scratch.sc_out_moe, t, h)?;
            self.elem_k.add_f32_bf16(&self.stream, self.scratch.residual.device_ptr(), self.scratch.sc_out_moe, h_ptr, t * h)?;
        }
        self.snapshot_conv_if_needed(visit_idx, 3, self.scratch.moe_out, cs.mlp_hist.device_ptr(), h, start_pos)?;
        self.sconv_k.launch_commit_history_inplace(&self.stream, self.scratch.moe_out, cs.mlp_hist.device_ptr(), commit_slots, h)?;
        if self.wide_ckpt_active && t >= 64 {
            if let Some(ref wc) = self.wide_copy {
                self.sconv_k.save_ckpt64(&self.stream, self.scratch.moe_out, wc.ckpt1_ptr(visit_idx, 3), t / 64, h)?;
            }
        }
        Ok(())
    }

    /// Execute one physical core layer `l = 6 + ll` across 1..=3 active `M=4096` wavefront chunks
    /// simultaneously! Coalesces Dense (`wq/wk/wv/gate/wr/wo`) AND MoE (`128 NVFP4 experts`) into
    /// ONE `M_eff = 4096..12288` TMA execution — cutting core HBM weight reads by up to 3.0x!
    #[allow(clippy::too_many_arguments)]
    fn run_core_layer_wavefront(
        &mut self,
        layer_idx: usize,
        ll: usize,
        subs: &[(usize, usize, usize, usize, usize, [i32; 3])], // (slot, pass, visit_idx, start_pos, t, commit_slots)
        slot_num_blocks: &mut [usize; 3],
        mut preempt_events: Option<&mut Vec<crate::ffi::CUevent>>,
    ) -> Result<()> {
        let tc = &self.cfg.text_config;
        let h = tc.hidden_size; // 2304
        let inter = tc.intermediate_size; // 1152
        let eps = tc.rms_norm_eps as f32;
        let lw = &self.weights.layers[layer_idx];

        let mut row_offs = [0usize; 3];
        let mut m_eff = 0usize;
        for (i, &(_, _, _, _, t, _)) in subs.iter().enumerate() {
            row_offs[i] = m_eff;
            m_eff += t;
        }
        if m_eff > self.scratch.max_eff {
            bail!(
                "wavefront m_eff={m_eff} exceeds scratch.max_eff={}",
                self.scratch.max_eff
            );
        }

        let record_ev = |ctx: &CudaContext, stream: &CudaStream, evs: &mut Option<&mut Vec<crate::ffi::CUevent>>| -> Result<()> {
            if let Some(list) = evs.as_deref_mut() {
                let api = ctx.driver_api();
                let mut ev: crate::ffi::CUevent = std::ptr::null_mut();
                unsafe {
                    api.check("cuEventCreate", (api.cuEventCreate)(&mut ev, 0))?;
                    api.check("cuEventRecord", (api.cuEventRecord)(ev, stream.raw()))?;
                }
                list.push(ev);
            }
            Ok(())
        };

        // 1. Pre-Attention Prep per active chunk -> fills contiguous [m_eff, H] xq, xk, xv
        for (i, &(slot, pass, _, _, t, _)) in subs.iter().enumerate() {
            let (h_ptr, bs_ptr, _, prev_blk_ptr, prev_h_ptr, _, _, _) = self.wf_slot_ptrs(slot);
            let tok_bytes_f32 = t * h * 4;
            let msg_stride = if t > 16 { t * h * 2 } else { tok_bytes_f32 };
            let row_off = row_offs[i];

            let xq_dst = self.scratch.xq.device_ptr() + (row_off * h * 2) as u64;
            let xk_dst = self.scratch.xk + (row_off * h * 2) as u64;
            let xv_dst = self.scratch.xv + (row_off * h * 2) as u64;
            let (nq_w, nk_w, nv_w) = match &lw.attn_norm {
                AttnNormWeights::Shared(nw) => (nw.device_ptr(), nw.device_ptr(), nw.device_ptr()),
                AttnNormWeights::Separate { q, k, v } => (q.device_ptr(), k.device_ptr(), v.device_ptr()),
            };

            if pass == 0 && !lw.is_global && t > 16 {
                self.loop_k.launch_block_attn_res_rmsnorm_bf16(
                    &self.stream, bs_ptr, h_ptr,
                    self.weights.attn_queries[layer_idx - 1].device_ptr(),
                    nq_w, xq_dst, t, h, slot_num_blocks[slot], eps,
                )?;
                self.ctx.memcpy_dtod_async(&self.stream, xk_dst, xq_dst, t * h * 2)?;
                self.ctx.memcpy_dtod_async(&self.stream, xv_dst, xq_dst, t * h * 2)?;
            } else {
                let nq = if lw.is_global { 3 } else { 1 };
                let use_f16_ar = pass > 0 && t > 16 && tc.loop_config.gate_rank == 64;
                let ar_stride = if use_f16_ar { t * h * 2 } else { tok_bytes_f32 };
                if use_f16_ar {
                    self.loop_k.launch_block_attn_res_f16(
                        &self.stream,
                        bs_ptr,
                        h_ptr,
                        self.weights.attn_queries[layer_idx - 1].device_ptr(),
                        self.scratch.attn_res_out,
                        t,
                        h,
                        slot_num_blocks[slot],
                        nq,
                        eps,
                    )?;
                } else {
                    self.loop_k.launch_block_attn_res(
                        &self.stream,
                        bs_ptr,
                        h_ptr,
                        self.weights.attn_queries[layer_idx - 1].device_ptr(),
                        self.scratch.attn_res_out,
                        t,
                        h,
                        slot_num_blocks[slot],
                        nq,
                        eps,
                    )?;
                }
                let base = self.scratch.attn_res_out;
                let (hq_ptr, hk_ptr, hv_ptr) = if lw.is_global {
                    (base, base + ar_stride as u64, base + (2 * ar_stride) as u64)
                } else {
                    (base, base, base)
                };

                if pass > 0 {
                    if t > 16 {
                        self.loop_k.launch_block_attn_res_f16(
                            &self.stream, prev_blk_ptr, prev_h_ptr,
                            self.weights.cross_pass_queries[ll].device_ptr(),
                            self.scratch.msgs.device_ptr(), t, h, 1, 3, eps,
                        )?;
                    } else {
                        self.loop_k.launch_block_attn_res(
                            &self.stream, prev_blk_ptr, prev_h_ptr,
                            self.weights.cross_pass_queries[ll].device_ptr(),
                            self.scratch.msgs.device_ptr(), t, h, 1, 3, eps,
                        )?;
                    }
                    let ctrl = lw.controllers.as_ref().unwrap();
                    let msg_base = self.scratch.msgs.device_ptr();

                    self.run_message_gate_qkv_rmsnorm_prefill(
                        hq_ptr, hk_ptr, hv_ptr, msg_base, msg_stride, ctrl,
                        nq_w, nk_w, nv_w, xq_dst, xk_dst, xv_dst,
                        t, h, tc.loop_config.gate_rank, eps, use_f16_ar,
                    )?;
                } else {
                    self.loop_k.launch_rmsnorm_f32_to_bf16(&self.stream, hq_ptr, nq_w, xq_dst, t, h, eps)?;
                    if lw.is_global {
                        self.loop_k.launch_rmsnorm_f32_to_bf16(&self.stream, hk_ptr, nk_w, xk_dst, t, h, eps)?;
                        self.loop_k.launch_rmsnorm_f32_to_bf16(&self.stream, hv_ptr, nv_w, xv_dst, t, h, eps)?;
                    } else {
                        self.ctx.memcpy_dtod_async(&self.stream, xk_dst, xq_dst, t * h * 2)?;
                        self.ctx.memcpy_dtod_async(&self.stream, xv_dst, xq_dst, t * h * 2)?;
                    }
                }
            }
        }

        // 2. COALESCED Dense Projections over ALL m_eff rows (weights read ONCE for all 3 passes!)
        let xq_all = self.scratch.xq.device_ptr();
        let xk_all = self.scratch.xk;
        let xv_all = self.scratch.xv;
        let (bwq, bwk, bwv, bwo) = self.attn_mats(layer_idx);
        let use_tma_fp8 = m_eff > 16 && matches!(bwq, DenseMatrix::RowFp8 { .. } | DenseMatrix::Mxfp8 { .. });
        if use_tma_fp8 {
            self.dense_quantize_a(&self.stream, xq_all, m_eff, h)?;
            self.dense_proj_prequant_bf16(&self.stream, xq_all, bwq, self.scratch.q, m_eff, 3072, h)?;
            self.dense_proj_prequant_bf16(&self.stream, xq_all, &lw.gate_attn, self.scratch.gate_attn, m_eff, 3072, h)?;
            self.dense_k.matmul_bf16(&self.stream, xq_all, lw.wr.device_ptr(), self.scratch.r, m_eff, 384, h)?;
            self.dense_proj_bf16(&self.stream, xk_all, bwk, self.scratch.k_raw, m_eff, 1024, h)?;
            self.dense_proj_bf16(&self.stream, xv_all, bwv, self.scratch.v_raw, m_eff, 1024, h)?;
        } else {
            self.dense_proj_bf16(&self.stream, xq_all, bwq, self.scratch.q, m_eff, 3072, h)?;
            self.dense_proj_bf16(&self.stream, xq_all, &lw.gate_attn, self.scratch.gate_attn, m_eff, 3072, h)?;
            self.dense_k.matmul_bf16(&self.stream, xq_all, lw.wr.device_ptr(), self.scratch.r, m_eff, 384, h)?;
            self.dense_proj_bf16(&self.stream, xk_all, bwk, self.scratch.k_raw, m_eff, 1024, h)?;
            self.dense_proj_bf16(&self.stream, xv_all, bwv, self.scratch.v_raw, m_eff, 1024, h)?;
        }
        self.dense_k.matmul_bf16_to_f32(&self.stream, xq_all, lw.sink_proj.device_ptr(), self.scratch.sinks, m_eff, 24, h)?;
        if let KvSConvWeights::Dynamic { k_proj, v_proj, .. } = &lw.kv_sconv {
            self.dense_k.matmul_bf16_to_f32(&self.stream, xk_all, k_proj.device_ptr(), self.scratch.dyn_w, m_eff, 32, h)?;
            self.dense_k.matmul_bf16_to_f32(&self.stream, xv_all, v_proj.device_ptr(), self.scratch.dyn_w_v, m_eff, 32, h)?;
        }

        // 3. Per-Visit Causal Ops (clip/logscale, k/v sconv4 + commit, KV append, FlashAttention)
        for (i, &(slot, _, visit_idx, start_pos, t, commit_slots)) in subs.iter().enumerate() {
            let (_, _, _, _, _, _, pos_ptr, anc_ptr) = self.wf_slot_ptrs(slot);
            let row_off = row_offs[i];
            let q_s = self.scratch.q + (row_off * 3072 * 2) as u64;
            let r_s = self.scratch.r + (row_off * 384 * 2) as u64;
            let sinks_s = self.scratch.sinks + (row_off * 24 * 4) as u64;
            let kr_s = self.scratch.k_raw + (row_off * 1024 * 2) as u64;
            let kc_s = self.scratch.k_conv + (row_off * 1024 * 2) as u64;
            let vr_s = self.scratch.v_raw + (row_off * 1024 * 2) as u64;
            let vc_s = self.scratch.v_conv + (row_off * 1024 * 2) as u64;
            let dw_s = self.scratch.dyn_w + (row_off * 32 * 4) as u64;
            let dwv_s = self.scratch.dyn_w_v + (row_off * 32 * 4) as u64;
            let attn_s = self.scratch.attn_out + (row_off * 3072 * 2) as u64;

            self.elem_k.scaled_l2_clip_logscale(
                &self.stream, q_s, lw.q_clip_scale.device_ptr(), pos_ptr,
                t, 24, 128, tc.qk_l2_clip_threshold as f32, lw.is_global,
                tc.log_scaling_alpha as f32, tc.log_scaling_n_floor as f32,
            )?;
            self.elem_k.scaled_l2_clip_logscale(
                &self.stream, r_s, lw.rel_clip_scale.device_ptr(), pos_ptr,
                t, 24, 16, tc.rel_l2_clip_threshold as f32, lw.is_global,
                tc.log_scaling_alpha as f32, tc.log_scaling_n_floor as f32,
            )?;

            let cs = &self.conv_states[visit_idx];
            let use_fused_kv_colv = self.flash_attn_prefill.is_some() && t > 16;
            if use_fused_kv_colv {
                if let Some(g_idx) = self.visit_to_global[visit_idx] {
                    let (k_sw_ptr, v_sw_ptr, dk_ptr, dv_ptr) = match &lw.kv_sconv {
                        KvSConvWeights::Static { k_w, v_w } => (k_w.device_ptr(), v_w.device_ptr(), 0u64, 0u64),
                        KvSConvWeights::Dynamic { k_static, v_static, .. } => {
                            (k_static.device_ptr(), v_static.device_ptr(), dw_s, dwv_s)
                        }
                    };
                    let gkv = &self.global_kv[g_idx];
                    self.flash_attn_k.sconv_clip_append_global_fp8_colv(
                        &self.stream,
                        kr_s, cs.k_hist.device_ptr(), k_sw_ptr, dk_ptr,
                        vr_s, cs.v_hist.device_ptr(), v_sw_ptr, dv_ptr,
                        anc_ptr,
                        gkv.k_pages.device_ptr(), gkv.k_scales.device_ptr(), gkv.v_pages.device_ptr(),
                        self.page_table.device_ptr(),
                        start_pos, t, 8,
                        tc.qk_l2_clip_threshold as f32, eps,
                    )?;
                } else {
                    let s_idx = self.visit_to_swa[visit_idx].unwrap();
                    let skv = &self.swa_kv[s_idx];
                    let ring_pages = self.ring_cap / 64;
                    let (k_sw_ptr, v_sw_ptr) = match &lw.kv_sconv {
                        KvSConvWeights::Static { k_w, v_w } => (k_w.device_ptr(), v_w.device_ptr()),
                        KvSConvWeights::Dynamic { .. } => unreachable!("SWA layers use static kv_sconv"),
                    };
                    let swa_first_page = start_pos.saturating_sub(tc.sliding_window_size) / 64;
                    let swa_last_page = (start_pos + t - 1) / 64;
                    let swa_span_pages = swa_last_page - swa_first_page + 1;
                    if swa_span_pages <= ring_pages {
                        self.flash_attn_k.sconv_clip_append_swa_fp8_colv(
                            &self.stream,
                            kr_s, cs.k_hist.device_ptr(), k_sw_ptr,
                            vr_s, cs.v_hist.device_ptr(), v_sw_ptr,
                            anc_ptr,
                            skv.k_ring.device_ptr(), skv.k_scales.device_ptr(), skv.v_ring.device_ptr(),
                            start_pos, t, 8, ring_pages,
                            tc.qk_l2_clip_threshold as f32, eps,
                        )?;
                    } else {
                        let work_pages = self.scratch.swa_work_pages;
                        if work_pages < swa_span_pages {
                            bail!(
                                "swa_work_pages ({work_pages}) too small for swa_span_pages={swa_span_pages} (start_pos={start_pos}, t={t}, W={})",
                                tc.sliding_window_size
                            );
                        }
                        if start_pos > 0 {
                            let hist_start = start_pos.saturating_sub(tc.sliding_window_size);
                            let first_hp = hist_start / 64;
                            let last_hp = (start_pos - 1) / 64;
                            self.dense_tma_k.swa_copy_frontier_pages(
                                &self.stream,
                                skv.k_ring.device_ptr(), skv.k_scales.device_ptr(), skv.v_ring.device_ptr(),
                                self.scratch.swa_work_k, self.scratch.swa_work_ks, self.scratch.swa_work_v,
                                first_hp, last_hp - first_hp + 1, ring_pages, work_pages,
                            )?;
                        }
                        self.flash_attn_k.sconv_clip_append_swa_fp8_colv(
                            &self.stream,
                            kr_s, cs.k_hist.device_ptr(), k_sw_ptr,
                            vr_s, cs.v_hist.device_ptr(), v_sw_ptr,
                            anc_ptr,
                            self.scratch.swa_work_k, self.scratch.swa_work_ks, self.scratch.swa_work_v,
                            start_pos, t, 8, work_pages,
                            tc.qk_l2_clip_threshold as f32, eps,
                        )?;
                    }
                }
                self.sconv_k.launch_commit_history_inplace(&self.stream, kr_s, cs.k_hist.device_ptr(), commit_slots, 1024)?;
                self.sconv_k.launch_commit_history_inplace(&self.stream, vr_s, cs.v_hist.device_ptr(), commit_slots, 1024)?;
                self.run_hybrid_attn_prefill(visit_idx, lw, q_s, r_s, sinks_s, 0, 0, pos_ptr, attn_s, start_pos, t)?;
            } else {
                match &lw.kv_sconv {
                    KvSConvWeights::Static { k_w, v_w } => {
                        self.sconv_k.launch_static(&self.stream, kr_s, cs.k_hist.device_ptr(), k_w.device_ptr(), anc_ptr, kc_s, t, 1024)?;
                        self.sconv_k.launch_static(&self.stream, vr_s, cs.v_hist.device_ptr(), v_w.device_ptr(), anc_ptr, vc_s, t, 1024)?;
                    }
                    KvSConvWeights::Dynamic { k_static, v_static, .. } => {
                        self.sconv_k.launch_dynamic(&self.stream, kr_s, cs.k_hist.device_ptr(), k_static.device_ptr(), dw_s, anc_ptr, kc_s, t, 1024, 8, 128)?;
                        self.sconv_k.launch_dynamic(&self.stream, vr_s, cs.v_hist.device_ptr(), v_static.device_ptr(), dwv_s, anc_ptr, vc_s, t, 1024, 8, 128)?;
                    }
                }
                self.sconv_k.launch_commit_history_inplace(&self.stream, kr_s, cs.k_hist.device_ptr(), commit_slots, 1024)?;
                self.elem_k.l2_clip_bf16(&self.stream, kc_s, t, 8, 128, tc.qk_l2_clip_threshold as f32)?;

                self.sconv_k.launch_commit_history_inplace(&self.stream, vr_s, cs.v_hist.device_ptr(), commit_slots, 1024)?;
                self.elem_k.v_rmsnorm_no_gamma(&self.stream, vc_s, t, 8, 128, eps)?;

                self.run_hybrid_attn_prefill(visit_idx, lw, q_s, r_s, sinks_s, kc_s, vc_s, pos_ptr, attn_s, start_pos, t)?;
            }
            // Preemption check point after each global attention visit (keeps max latency <= 15 ms at 128K!)
            if lw.is_global {
                record_ev(&self.ctx, &self.stream, &mut preempt_events)?;
            }
        }

        // 4. COALESCED Gated Output Projection `wo` over ALL m_eff rows (read ONCE!)
        if use_tma_fp8 {
            self.dense_tma_k.gated_attn_mul_quantize_mxfp8(
                &self.stream, self.scratch.attn_out, self.scratch.gate_attn,
                self.scratch.dense_aq, self.scratch.dense_as, m_eff, 3072,
            )?;
            self.dense_proj_prequant_bf16(&self.stream, self.scratch.attn_out, bwo, self.scratch.wo_out, m_eff, h, 3072)?;
        } else {
            self.elem_k.gated_attn_mul_bf16(&self.stream, self.scratch.attn_out, self.scratch.gate_attn, self.scratch.attn_out, m_eff * 3072)?;
            self.dense_proj_bf16(&self.stream, self.scratch.attn_out, bwo, self.scratch.wo_out, m_eff, h, 3072)?;
        }

        // 5a. Per-Visit Post-Attn sconv4 + Boundary Commit (Overlay A2 only — finishes all wo_out reads!)
        for (i, &(slot, _, visit_idx, _, t, commit_slots)) in subs.iter().enumerate() {
            let (h_ptr, bs_ptr, _, _, _, _, _, anc_ptr) = self.wf_slot_ptrs(slot);
            let row_off = row_offs[i];
            let tok_bytes_f32 = t * h * 4;
            let wo_s = self.scratch.wo_out + (row_off * h * 2) as u64;
            let sc_s = self.scratch.sc_out_attn + (row_off * h * 2) as u64;
            let resid_s = self.scratch.residual.device_ptr() + (row_off * h * 4) as u64;

            let cs = &self.conv_states[visit_idx];
            if lw.is_boundary {
                let blk_dst = bs_ptr + (slot_num_blocks[slot] * tok_bytes_f32) as u64;
                self.ctx.memcpy_dtod_async(&self.stream, blk_dst, h_ptr, tok_bytes_f32)?;
                slot_num_blocks[slot] += 1;
            }
            if t >= 16 {
                let resid_in = if lw.is_boundary { 0 } else { h_ptr };
                self.sconv_k.launch_static_resid_f32(
                    &self.stream, wo_s, cs.attn_hist.device_ptr(),
                    lw.attn_sconv.device_ptr(), anc_ptr, resid_in, resid_s, t, h,
                )?;
            } else {
                self.sconv_k.launch_static(&self.stream, wo_s, cs.attn_hist.device_ptr(), lw.attn_sconv.device_ptr(), anc_ptr, sc_s, t, h)?;
                if lw.is_boundary {
                    self.elem_k.bf16_to_f32(&self.stream, sc_s, resid_s, t * h)?;
                } else {
                    self.elem_k.add_f32_bf16(&self.stream, h_ptr, sc_s, resid_s, t * h)?;
                }
            }
            self.sconv_k.launch_commit_history_inplace(&self.stream, wo_s, cs.attn_hist.device_ptr(), commit_slots, h)?;
        }

        // 5b. Per-Visit Pre-MLP AttnRes + MessageGate + Norm (Overlay A1 only -> writes persistent xq [m_eff, H])
        for (i, &(slot, pass, _, _, t, _)) in subs.iter().enumerate() {
            let (_, bs_ptr, _, prev_blk_ptr, prev_h_ptr, _, _, _) = self.wf_slot_ptrs(slot);
            let row_off = row_offs[i];
            let resid_s = self.scratch.residual.device_ptr() + (row_off * h * 4) as u64;
            let xq_dst = self.scratch.xq.device_ptr() + (row_off * h * 2) as u64;

            if pass == 0 && t > 16 {
                self.loop_k.launch_block_attn_res_rmsnorm_bf16(
                    &self.stream, bs_ptr, resid_s,
                    self.weights.mlp_queries[layer_idx].device_ptr(),
                    lw.mlp_norm.device_ptr(), xq_dst, t, h, slot_num_blocks[slot], eps,
                )?;
            } else {
                let use_f16_ar = pass > 0 && t > 16 && tc.loop_config.gate_rank == 64;
                if use_f16_ar {
                    self.loop_k.launch_block_attn_res_f16(
                        &self.stream,
                        bs_ptr,
                        resid_s,
                        self.weights.mlp_queries[layer_idx].device_ptr(),
                        self.scratch.attn_res_out,
                        t,
                        h,
                        slot_num_blocks[slot],
                        1,
                        eps,
                    )?;
                } else {
                    self.loop_k.launch_block_attn_res(
                        &self.stream,
                        bs_ptr,
                        resid_s,
                        self.weights.mlp_queries[layer_idx].device_ptr(),
                        self.scratch.attn_res_out,
                        t,
                        h,
                        slot_num_blocks[slot],
                        1,
                        eps,
                    )?;
                }
                if pass > 0 {
                    let q_mlp_ptr = self.weights.cross_pass_queries[ll].device_ptr() + (3 * h * 4) as u64;
                    if t > 16 {
                        self.loop_k.launch_block_attn_res_f16(
                            &self.stream, prev_blk_ptr, prev_h_ptr, q_mlp_ptr,
                            self.scratch.msgs.device_ptr(), t, h, 1, 1, eps,
                        )?;
                    } else {
                        self.loop_k.launch_block_attn_res(
                            &self.stream, prev_blk_ptr, prev_h_ptr, q_mlp_ptr,
                            self.scratch.msgs.device_ptr(), t, h, 1, 1, eps,
                        )?;
                    }
                    let ctrl = lw.controllers.as_ref().unwrap();
                    self.run_message_gate_rmsnorm_prefill(
                        self.scratch.attn_res_out, self.scratch.msgs.device_ptr(),
                        ctrl.mlp.down_h.as_ref().unwrap().device_ptr(), &ctrl.mlp,
                        lw.mlp_norm.device_ptr(), xq_dst, t, h, tc.loop_config.gate_rank, eps, use_f16_ar,
                    )?;
                } else {
                    self.loop_k.launch_rmsnorm_f32_to_bf16(&self.stream, self.scratch.attn_res_out, lw.mlp_norm.device_ptr(), xq_dst, t, h, eps)?;
                }
            }
        }

        // 6. COALESCED MoE Router + 128 NVFP4 Experts over ALL m_eff rows (3x fewer HBM weight reads!)
        self.run_router_prefill(xq_all, lw, m_eff, h, tc.route_scale as f32)?;
        self.run_moe_tma_prefill(lw, xq_all, m_eff, h, inter)?;

        // 7. Per-Visit Post-MLP sconv4 + Fused Final Residual Add -> wf_slot.h
        for (i, &(slot, _, visit_idx, _, t, commit_slots)) in subs.iter().enumerate() {
            let (h_ptr, _, _, _, _, _, _, anc_ptr) = self.wf_slot_ptrs(slot);
            let row_off = row_offs[i];
            let moe_s = self.scratch.moe_out + (row_off * h * 2) as u64;
            let sc_s = self.scratch.sc_out_moe + (row_off * h * 2) as u64;
            let resid_s = self.scratch.residual.device_ptr() + (row_off * h * 4) as u64;
            let cs = &self.conv_states[visit_idx];

            if t >= 16 {
                self.sconv_k.launch_static_resid_f32(
                    &self.stream, moe_s, cs.mlp_hist.device_ptr(),
                    lw.mlp_sconv.device_ptr(), anc_ptr, resid_s, h_ptr, t, h,
                )?;
            } else {
                self.sconv_k.launch_static(&self.stream, moe_s, cs.mlp_hist.device_ptr(), lw.mlp_sconv.device_ptr(), anc_ptr, sc_s, t, h)?;
                self.elem_k.add_f32_bf16(&self.stream, resid_s, sc_s, h_ptr, t * h)?;
            }
            self.sconv_k.launch_commit_history_inplace(&self.stream, moe_s, cs.mlp_hist.device_ptr(), commit_slots, h)?;
        }

        record_ev(&self.ctx, &self.stream, &mut preempt_events)?;
        Ok(())
    }

    /// Execute an arbitrary-length token sequence using the Coalesced `M = 4096` 3-Pass Core Wavefront!
    /// Mathematically 100% identical to Layer-Major; reads recurrent-core MoE & Dense weights ONCE across
    /// up to 3 active chunks (12,288 rows per core GEMM).
    pub fn forward_wavefront4096_sampled(
        &mut self,
        tokens: &[u32],
        sample_positions: &HashSet<u32>,
    ) -> Result<HashMap<u32, Vec<f32>>> {
        self.forward_wavefront_internal(tokens, sample_positions, None)
    }

    fn forward_wavefront_internal(
        &mut self,
        tokens: &[u32],
        sample_positions: &HashSet<u32>,
        mut preempt_events: Option<&mut Vec<crate::ffi::CUevent>>,
    ) -> Result<HashMap<u32, Vec<f32>>> {
        if self.scratch.wf_extra.is_none() {
            bail!("forward_wavefront4096 requires engine loaded with wavefront_enabled = true");
        }
        let m = self.scratch.max_chunk; // 4096
        let total = tokens.len();
        if total == 0 {
            return Ok(HashMap::new());
        }
        let base_pos = self.seq_len;
        if base_pos + total > self.max_pages * 64 {
            bail!("sequence length {} exceeds allocated max_seq_len {}", base_pos + total, self.max_pages * 64);
        }
        let vocab_u32 = self.cfg.text_config.vocab_size as u32;
        for (i, &tok) in tokens.iter().enumerate() {
            if tok >= vocab_u32 {
                bail!("forward_wavefront4096 token[{i}]={tok} >= vocab_size={vocab_u32}");
            }
        }

        let h = self.cfg.text_config.hidden_size;
        let eps = self.cfg.text_config.rms_norm_eps as f32;
        let unpadded_vocab = self.cfg.text_config.unpadded_vocab_size;
        let n_chunks = total.div_ceil(m);
        let chunk_span = |c: usize| -> (usize, usize) {
            let off = c * m;
            let len = (total - off).min(m);
            (base_pos + off, len)
        };

        let record_ev = |ctx: &CudaContext, stream: &CudaStream, evs: &mut Option<&mut Vec<crate::ffi::CUevent>>| -> Result<()> {
            if let Some(list) = evs.as_deref_mut() {
                let api = ctx.driver_api();
                let mut ev: crate::ffi::CUevent = std::ptr::null_mut();
                unsafe {
                    api.check("cuEventCreate", (api.cuEventCreate)(&mut ev, 0))?;
                    api.check("cuEventRecord", (api.cuEventRecord)(ev, stream.raw()))?;
                }
                list.push(ev);
            }
            Ok(())
        };

        let mut slot_num_blocks = [0usize; 3];
        let mut slot_pre_loop_nb = [0usize; 3];
        let mut slot_commit = [[-1i32; 3]; 3];
        let mut results = HashMap::new();
        let mut logits_host = if sample_positions.is_empty() { Vec::new() } else { vec![0.0f32; unpadded_vocab] };

        record_ev(&self.ctx, &self.stream, &mut preempt_events)?;

        for step in 0..(n_chunks + 2) {
            // A. Prelude (L0..5) for entering chunk `c_in = step`
            if step < n_chunks {
                let c_in = step;
                let slot = c_in % 3;
                let (c_start, t) = chunk_span(c_in);
                let pos_vec: Vec<i32> = (c_start..c_start + t).map(|p| p as i32).collect();
                let anc_vec = build_linear_ancestors(t, c_start);
                slot_commit[slot] = linear_commit_slots(t, c_start);

                if slot == 0 {
                    unsafe {
                        self.scratch.tok_ids.copy_from_host_prefix_async(&self.stream, &tokens[c_in * m..c_in * m + t])?;
                        self.scratch.pos_ids.copy_from_host_prefix_async(&self.stream, &pos_vec)?;
                        self.scratch.ancestors.copy_from_host_prefix_async(&self.stream, &anc_vec)?;
                    }
                } else {
                    let s = &mut self.scratch.wf_extra.as_mut().unwrap()[slot - 1];
                    unsafe {
                        s.tok_ids.copy_from_host_prefix_async(&self.stream, &tokens[c_in * m..c_in * m + t])?;
                        s.pos_ids.copy_from_host_prefix_async(&self.stream, &pos_vec)?;
                        s.ancestors.copy_from_host_prefix_async(&self.stream, &anc_vec)?;
                    }
                }

                let (h_ptr, bs_ptr, pre_h_ptr, _, _, tok_ptr, pos_ptr, anc_ptr) = self.wf_slot_ptrs(slot);
                self.elem_k.embed_norm_lookup(
                    &self.stream, tok_ptr, self.weights.embed.device_ptr(),
                    self.weights.embed_norm.device_ptr(), h_ptr, t, h, eps,
                )?;
                slot_num_blocks[slot] = 0;
                for l in 0..6 {
                    let mut nb = slot_num_blocks[slot];
                    self.run_layer_on_ptrs(l, l, t, c_start, &mut nb, false, h_ptr, bs_ptr, pos_ptr, anc_ptr, slot_commit[slot])?;
                    slot_num_blocks[slot] = nb;
                    record_ev(&self.ctx, &self.stream, &mut preempt_events)?;
                }
                self.ctx.memcpy_dtod_async(&self.stream, pre_h_ptr, h_ptr, t * h * 4)?;
                slot_pre_loop_nb[slot] = slot_num_blocks[slot];
            }

            // B. Cross-Pass State Transitions for chunks advancing Pass 1->2 and Pass 2->3
            for back in 1..=2 {
                if step >= back && step - back < n_chunks {
                    let c = step - back;
                    let slot = c % 3;
                    let (_, t) = chunk_span(c);
                    let tok_bytes_f32 = t * h * 4;
                    let (h_ptr, bs_ptr, pre_h_ptr, prev_blk_ptr, prev_h_ptr, _, _, _) = self.wf_slot_ptrs(slot);
                    let prev_blk_src = bs_ptr + ((slot_pre_loop_nb[slot] + 1) * tok_bytes_f32) as u64;
                    self.ctx.memcpy_dtod_async(&self.stream, prev_blk_ptr, prev_blk_src, tok_bytes_f32)?;
                    self.ctx.memcpy_dtod_async(&self.stream, prev_h_ptr, h_ptr, tok_bytes_f32)?;
                    self.ctx.memcpy_dtod_async(&self.stream, h_ptr, pre_h_ptr, tok_bytes_f32)?;
                    slot_num_blocks[slot] = slot_pre_loop_nb[slot];
                }
            }

            // C. Coalesced Recurrent Core (L6..17) across 1..=3 active chunks!
            for ll in 0..12 {
                let l = 6 + ll;
                let mut subs: Vec<(usize, usize, usize, usize, usize, [i32; 3])> = Vec::with_capacity(3);
                if step >= 2 && step - 2 < n_chunks {
                    let c = step - 2;
                    let slot = c % 3;
                    let (c_start, t) = chunk_span(c);
                    subs.push((slot, 2, 6 + 24 + ll, c_start, t, slot_commit[slot]));
                }
                if step >= 1 && step - 1 < n_chunks {
                    let c = step - 1;
                    let slot = c % 3;
                    let (c_start, t) = chunk_span(c);
                    subs.push((slot, 1, 6 + 12 + ll, c_start, t, slot_commit[slot]));
                }
                if step < n_chunks {
                    let c = step;
                    let slot = c % 3;
                    let (c_start, t) = chunk_span(c);
                    subs.push((slot, 0, 6 + ll, c_start, t, slot_commit[slot]));
                }

                if subs.len() == 1 {
                    let (slot, pass, visit_idx, c_start, t, cs_slots) = subs[0];
                    let (h_ptr, bs_ptr, _, prev_blk_ptr, prev_h_ptr, _, pos_ptr, anc_ptr) = self.wf_slot_ptrs(slot);
                    if pass > 0 {
                        if t > 16 {
                            self.loop_k.launch_block_attn_res_f16(
                                &self.stream, prev_blk_ptr, prev_h_ptr,
                                self.weights.cross_pass_queries[ll].device_ptr(),
                                self.scratch.msgs.device_ptr(), t, h, 1, 4, eps,
                            )?;
                        } else {
                            self.loop_k.launch_block_attn_res(
                                &self.stream, prev_blk_ptr, prev_h_ptr,
                                self.weights.cross_pass_queries[ll].device_ptr(),
                                self.scratch.msgs.device_ptr(), t, h, 1, 4, eps,
                            )?;
                        }
                    }
                    let mut nb = slot_num_blocks[slot];
                    self.run_layer_on_ptrs(l, visit_idx, t, c_start, &mut nb, pass > 0, h_ptr, bs_ptr, pos_ptr, anc_ptr, cs_slots)?;
                    slot_num_blocks[slot] = nb;
                    record_ev(&self.ctx, &self.stream, &mut preempt_events)?;
                } else {
                    self.run_core_layer_wavefront(l, ll, &subs, &mut slot_num_blocks, preempt_events.as_deref_mut())?;
                }
            }

            // D. Postlude (L18..23) + Sampling for exiting chunk `c_out = step - 2`
            if step >= 2 && step - 2 < n_chunks {
                let c_out = step - 2;
                let slot = c_out % 3;
                let (c_start, t) = chunk_span(c_out);
                let (h_ptr, bs_ptr, _, _, _, _, pos_ptr, anc_ptr) = self.wf_slot_ptrs(slot);
                let dead_tail_enabled = self.dead_tail_l23_enabled;
                for l in 18..24 {
                    let visit_idx = 42 + (l - 18);
                    let mut nb = slot_num_blocks[slot];
                    let mut ran_dead_tail = false;
                    if dead_tail_enabled && visit_idx == 47 {
                        let any_in_chunk = !sample_positions.is_empty()
                            && (c_start..c_start + t).any(|p| sample_positions.contains(&(p as u32)));
                        let need_h_out = any_in_chunk || self.fast_last_sample_cfg.is_some();
                        if let Some(k0) = self.compute_dead_tail_k0(
                            t,
                            c_start,
                            sample_positions,
                            None,
                            need_h_out,
                            nb,
                        ) {
                            self.run_layer_visit47_dead_tail(
                                t,
                                c_start,
                                k0,
                                need_h_out,
                                nb,
                                h_ptr,
                                bs_ptr,
                                pos_ptr,
                                anc_ptr,
                                slot_commit[slot],
                            )?;
                            ran_dead_tail = true;
                        }
                    }
                    if !ran_dead_tail {
                        self.run_layer_on_ptrs(l, visit_idx, t, c_start, &mut nb, false, h_ptr, bs_ptr, pos_ptr, anc_ptr, slot_commit[slot])?;
                    }
                    slot_num_blocks[slot] = nb;
                    record_ev(&self.ctx, &self.stream, &mut preempt_events)?;
                }

                if !sample_positions.is_empty() {
                    let any_in_chunk = (c_start..c_start + t).any(|p| sample_positions.contains(&(p as u32)));
                    if any_in_chunk {
                        self.loop_k.launch_block_attn_res(
                            &self.stream, bs_ptr, h_ptr,
                            self.weights.output_query.device_ptr(),
                            self.scratch.attn_res_out, t, h, slot_num_blocks[slot], 1, eps,
                        )?;
                        self.loop_k.launch_rmsnorm_f32_to_bf16(
                            &self.stream, self.scratch.attn_res_out,
                            self.weights.final_norm.device_ptr(),
                            self.scratch.xq.device_ptr(), t, h, eps,
                        )?;
                        let api = self.ctx.driver_api();
                        for local_i in 0..t {
                            let abs_pos = (c_start + local_i) as u32;
                            if !sample_positions.contains(&abs_pos) {
                                continue;
                            }
                            let row_ptr = self.scratch.xq.device_ptr() + (local_i * h * 2) as u64;
                            self.lm_head_f32_softcap(&self.stream, row_ptr, self.scratch.logits_f32, 1)?;
                            self.stream.synchronize()?;
                            unsafe {
                                api.check(
                                    "cuMemcpyDtoH_v2(logits)",
                                    (api.cuMemcpyDtoH_v2)(
                                        logits_host.as_mut_ptr() as *mut std::ffi::c_void,
                                        self.scratch.logits_f32,
                                        unpadded_vocab * 4,
                                    ),
                                )?;
                            }
                            results.insert(abs_pos, genesis_core::log_softmax_f32(&logits_host));
                        }
                    }
                }
            }
        }

        if preempt_events.is_none() {
            self.stream.synchronize()?;
        }
        self.seq_len = base_pos + total;
        Ok(results)
    }

    /// Benchmark an end-to-end prefill of `tokens` using `mode`, returning exact GPU wall-clock,
    /// throughput (`tok/s`), worst-case preemption-boundary latency (`max_preempt_ms`), and VRAM!
    pub fn benchmark_prefill(
        &mut self,
        tokens: &[u32],
        mode: PrefillPipelineMode,
    ) -> Result<PrefillBenchResult> {
        self.reset_state()?;
        let empty_samples = HashSet::new();
        let mut events: Vec<crate::ffi::CUevent> = Vec::with_capacity(1024);

        let t0 = Instant::now();
        if mode.is_wavefront() {
            self.forward_wavefront_internal(tokens, &empty_samples, Some(&mut events))?;
        } else {
            let csize = mode.chunk_size();
            let mut pos = 0usize;
            while pos < tokens.len() {
                let end = (pos + csize).min(tokens.len());
                self.forward_chunk_internal(&tokens[pos..end], &empty_samples, Some(&mut events))?;
                pos = end;
            }
        }
        self.stream.synchronize()?;
        let elapsed_s = t0.elapsed().as_secs_f64();

        let api = self.ctx.driver_api();
        let mut max_preempt_ms = 0.0f64;
        for w in events.windows(2) {
            let mut dt_ms = 0.0f32;
            unsafe {
                api.check("cuEventElapsedTime", (api.cuEventElapsedTime)(&mut dt_ms, w[0], w[1]))?;
            }
            if (dt_ms as f64) > max_preempt_ms {
                max_preempt_ms = dt_ms as f64;
            }
        }
        for ev in events {
            unsafe {
                let _ = (api.cuEventDestroy_v2)(ev);
            }
        }

        let (engine_vram_gib, device_used_gib, _) = self.vram_stats()?;
        Ok(PrefillBenchResult {
            mode,
            num_tokens: tokens.len(),
            elapsed_s,
            tok_per_s: tokens.len() as f64 / elapsed_s,
            max_preempt_ms,
            engine_vram_gib,
            device_used_gib,
        })
    }

    /// Detailed per-op CUDA event breakdown for a single prefill chunk of `tokens` (`<= max_chunk`).
    pub fn profile_prefill_chunk(&mut self, tokens: &[u32]) -> Result<()> {
        let t = tokens.len();
        self.reset_state()?;
        let tc = &self.cfg.text_config;
        let h = tc.hidden_size;
        let inter = tc.intermediate_size;
        let eps = tc.rms_norm_eps as f32;
        let tok_bytes_f32 = t * h * 4;
        let start_pos = 0usize;

        let pos_vec: Vec<i32> = (0..t).map(|p| p as i32).collect();
        let anc_vec = build_linear_ancestors(t, 0);
        let commit_slots = linear_commit_slots(t, 0);
        let vocab_lim = self.cfg.text_config.vocab_size as u32;
        for &tok in tokens {
            if tok >= vocab_lim {
                bail!("forward_chunk_internal out-of-range token id {tok} >= {vocab_lim}");
            }
        }
        unsafe {
            self.scratch.tok_ids.copy_from_host_prefix_async(&self.stream, tokens)?;
            self.scratch.pos_ids.copy_from_host_prefix_async(&self.stream, &pos_vec)?;
            self.scratch.ancestors.copy_from_host_prefix_async(&self.stream, &anc_vec)?;
        }
        let d_toks_ptr = self.scratch.tok_ids.device_ptr();
        let d_pos_ptr = self.scratch.pos_ids.device_ptr();
        let d_anc_ptr = self.scratch.ancestors.device_ptr();
        let h_ptr = self.scratch.h.device_ptr();
        let bs_ptr = self.scratch.block_states.device_ptr();

        let api = self.ctx.driver_api();
        let mut records: Vec<(&'static str, crate::ffi::CUevent, crate::ffi::CUevent)> = Vec::with_capacity(2048);
        macro_rules! timed {
            ($name:expr, $body:block) => {{
                let mut e0: crate::ffi::CUevent = std::ptr::null_mut();
                let mut e1: crate::ffi::CUevent = std::ptr::null_mut();
                unsafe {
                    api.check("cuEventCreate", (api.cuEventCreate)(&mut e0, 0))?;
                    api.check("cuEventCreate", (api.cuEventCreate)(&mut e1, 0))?;
                    api.check("cuEventRecord", (api.cuEventRecord)(e0, self.stream.raw()))?;
                }
                $body
                unsafe {
                    api.check("cuEventRecord", (api.cuEventRecord)(e1, self.stream.raw()))?;
                }
                records.push(($name, e0, e1));
            }};
        }

        timed!("00_embed_norm", {
            self.elem_k.embed_norm_lookup(
                &self.stream, d_toks_ptr, self.weights.embed.device_ptr(),
                self.weights.embed_norm.device_ptr(), h_ptr, t, h, eps,
            )?;
        });

        let mut num_blocks = 0usize;
        let mut pre_loop_num_blocks = 0usize;
        let mut visit_seq: Vec<(usize, usize, bool)> = Vec::with_capacity(48);
        for l in 0..6 { visit_seq.push((l, l, false)); }
        for l in 6..18 { visit_seq.push((l, l, false)); }
        for pass in 1..tc.loop_config.num_passes {
            for ll in 0..12 { visit_seq.push((6 + ll, 6 + pass * 12 + ll, true)); }
        }
        for l in 18..24 { visit_seq.push((l, 42 + (l - 18), false)); }

        for (step_i, &(layer_idx, visit_idx, has_messages)) in visit_seq.iter().enumerate() {
            if step_i == 6 {
                self.ctx.memcpy_dtod_async(&self.stream, self.scratch.pre_loop_h.device_ptr(), h_ptr, tok_bytes_f32)?;
                pre_loop_num_blocks = num_blocks;
            }
            if step_i == 18 || step_i == 30 {
                let prev_blk_src = bs_ptr + ((pre_loop_num_blocks + 1) * tok_bytes_f32) as u64;
                self.ctx.memcpy_dtod_async(&self.stream, self.scratch.prev_block.device_ptr(), prev_blk_src, tok_bytes_f32)?;
                self.ctx.memcpy_dtod_async(&self.stream, self.scratch.prev_h.device_ptr(), h_ptr, tok_bytes_f32)?;
                self.ctx.memcpy_dtod_async(&self.stream, h_ptr, self.scratch.pre_loop_h.device_ptr(), tok_bytes_f32)?;
                num_blocks = pre_loop_num_blocks;
            }
            if has_messages {
                let ll = layer_idx - 6;
                timed!("01_cross_pass_attnres", {
                    self.loop_k.launch_block_attn_res_f16(
                        &self.stream, self.scratch.prev_block.device_ptr(), self.scratch.prev_h.device_ptr(),
                        self.weights.cross_pass_queries[ll].device_ptr(), self.scratch.msgs.device_ptr(),
                        t, h, 1, 4, eps,
                    )?;
                });
            }

            let lw = &self.weights.layers[layer_idx];
            let msg_stride = t * h * 2;

            let (xq_ptr, xk_ptr, xv_ptr) = if !has_messages && !lw.is_global && layer_idx > 0 {
                let nw = match &lw.attn_norm {
                    AttnNormWeights::Shared(nw) => nw.device_ptr(),
                    AttnNormWeights::Separate { q, .. } => q.device_ptr(),
                };
                timed!("02b_fused_attnres_rmsnorm", {
                    self.loop_k.launch_block_attn_res_rmsnorm_bf16(
                        &self.stream, bs_ptr, h_ptr,
                        self.weights.attn_queries[layer_idx - 1].device_ptr(),
                        nw, self.scratch.xq.device_ptr(), t, h, num_blocks, eps,
                    )?;
                });
                let p = self.scratch.xq.device_ptr();
                (p, p, p)
            } else {
                let use_f16_ar = has_messages && t > 16 && tc.loop_config.gate_rank == 64;
                let ar_stride = if use_f16_ar { t * h * 2 } else { tok_bytes_f32 };
                let (hq_ptr, hk_ptr, hv_ptr) = if layer_idx == 0 {
                    (h_ptr, h_ptr, h_ptr)
                } else {
                    let nq = if lw.is_global { 3 } else { 1 };
                    timed!("02_block_attnres", {
                        if use_f16_ar {
                            self.loop_k.launch_block_attn_res_f16(
                                &self.stream, bs_ptr, h_ptr,
                                self.weights.attn_queries[layer_idx - 1].device_ptr(),
                                self.scratch.attn_res_out, t, h, num_blocks, nq, eps,
                            )?;
                        } else {
                            self.loop_k.launch_block_attn_res(
                                &self.stream, bs_ptr, h_ptr,
                                self.weights.attn_queries[layer_idx - 1].device_ptr(),
                                self.scratch.attn_res_out, t, h, num_blocks, nq, eps,
                            )?;
                        }
                    });
                    let base = self.scratch.attn_res_out;
                    if lw.is_global { (base, base + ar_stride as u64, base + (2 * ar_stride) as u64) } else { (base, base, base) }
                };

                if has_messages {
                    let ctrl = lw.controllers.as_ref().unwrap();
                    let msg_base = self.scratch.msgs.device_ptr();
                    let (nq_w, nk_w, nv_w) = match &lw.attn_norm {
                        AttnNormWeights::Shared(nw) => (nw.device_ptr(), nw.device_ptr(), nw.device_ptr()),
                        AttnNormWeights::Separate { q, k, v } => (q.device_ptr(), k.device_ptr(), v.device_ptr()),
                    };
                    timed!("03_message_gate_attn", {
                        self.run_message_gate_qkv_rmsnorm_prefill(
                            hq_ptr, hk_ptr, hv_ptr, msg_base, msg_stride, ctrl,
                            nq_w, nk_w, nv_w, self.scratch.xq.device_ptr(), self.scratch.xk, self.scratch.xv,
                            t, h, tc.loop_config.gate_rank, eps, use_f16_ar,
                        )?;
                    });
                    (self.scratch.xq.device_ptr(), self.scratch.xk, self.scratch.xv)
                } else {
                    timed!("04_attn_rmsnorm", {
                        match &lw.attn_norm {
                            AttnNormWeights::Shared(nw) => {
                                self.loop_k.launch_rmsnorm_f32_to_bf16(&self.stream, hq_ptr, nw.device_ptr(), self.scratch.xq.device_ptr(), t, h, eps)?;
                            }
                            AttnNormWeights::Separate { q, k, v } => {
                                self.loop_k.launch_rmsnorm_f32_to_bf16(&self.stream, hq_ptr, q.device_ptr(), self.scratch.xq.device_ptr(), t, h, eps)?;
                                self.loop_k.launch_rmsnorm_f32_to_bf16(&self.stream, hk_ptr, k.device_ptr(), self.scratch.xk, t, h, eps)?;
                                self.loop_k.launch_rmsnorm_f32_to_bf16(&self.stream, hv_ptr, v.device_ptr(), self.scratch.xv, t, h, eps)?;
                            }
                        }
                    });
                    match &lw.attn_norm {
                        AttnNormWeights::Shared(_) => { let p = self.scratch.xq.device_ptr(); (p, p, p) }
                        AttnNormWeights::Separate { .. } => (self.scratch.xq.device_ptr(), self.scratch.xk, self.scratch.xv),
                    }
                }
            };

            timed!("05a_dense_qkv_gate_tma", {
                self.dense_quantize_a(&self.stream, xq_ptr, t, h)?;
                let shared_kv = xk_ptr == xq_ptr && xv_ptr == xq_ptr;
                if let (
                    DenseMatrix::RowFp8 { row_scales: rsq, tmap_b: tmq, .. },
                    DenseMatrix::RowFp8 { row_scales: rsg, tmap_b: tmg, .. },
                    DenseMatrix::RowFp8 { row_scales: rsk, tmap_b: tmk, .. },
                    DenseMatrix::RowFp8 { row_scales: rsv, tmap_b: tmv, .. },
                ) = (&lw.wq, &lw.gate_attn, &lw.wk, &lw.wv)
                {
                    self.dense_tma_k.dense_tma_rowfp8_qkvg_bf16(
                        &self.stream,
                        self.scratch.tmap_dense_a_2304,
                        *tmq, *tmg, *tmk, *tmv,
                        self.scratch.dense_as,
                        rsq.device_ptr(), rsg.device_ptr(), rsk.device_ptr(), rsv.device_ptr(),
                        self.scratch.q, self.scratch.gate_attn, self.scratch.k_raw, self.scratch.v_raw,
                        t, h, shared_kv,
                    )?;
                    if !shared_kv {
                        self.dense_proj_bf16(&self.stream, xk_ptr, &lw.wk, self.scratch.k_raw, t, 1024, h)?;
                        self.dense_proj_bf16(&self.stream, xv_ptr, &lw.wv, self.scratch.v_raw, t, 1024, h)?;
                    }
                } else {
                    self.dense_proj_prequant_bf16(&self.stream, xq_ptr, &lw.wq, self.scratch.q, t, 3072, h)?;
                    self.dense_proj_prequant_bf16(&self.stream, xq_ptr, &lw.gate_attn, self.scratch.gate_attn, t, 3072, h)?;
                    if shared_kv {
                        self.dense_proj_prequant_bf16(&self.stream, xk_ptr, &lw.wk, self.scratch.k_raw, t, 1024, h)?;
                        self.dense_proj_prequant_bf16(&self.stream, xv_ptr, &lw.wv, self.scratch.v_raw, t, 1024, h)?;
                    } else {
                        self.dense_proj_bf16(&self.stream, xk_ptr, &lw.wk, self.scratch.k_raw, t, 1024, h)?;
                        self.dense_proj_bf16(&self.stream, xv_ptr, &lw.wv, self.scratch.v_raw, t, 1024, h)?;
                    }
                }
            });
            timed!("05b_dense_wr_sinks_bf16", {
                self.dense_k.matmul_bf16(&self.stream, xq_ptr, lw.wr.device_ptr(), self.scratch.r, t, 384, h)?;
                self.dense_k.matmul_bf16_to_f32(&self.stream, xq_ptr, lw.sink_proj.device_ptr(), self.scratch.sinks, t, 24, h)?;
            });
            timed!("06_sconv_kv_clip_norm", {
                self.elem_k.scaled_l2_clip_logscale(&self.stream, self.scratch.q, lw.q_clip_scale.device_ptr(), d_pos_ptr, t, 24, 128, tc.qk_l2_clip_threshold as f32, lw.is_global, tc.log_scaling_alpha as f32, tc.log_scaling_n_floor as f32)?;
                self.elem_k.scaled_l2_clip_logscale(&self.stream, self.scratch.r, lw.rel_clip_scale.device_ptr(), d_pos_ptr, t, 24, 16, tc.rel_l2_clip_threshold as f32, lw.is_global, tc.log_scaling_alpha as f32, tc.log_scaling_n_floor as f32)?;
                let cs = &self.conv_states[visit_idx];
                match &lw.kv_sconv {
                    KvSConvWeights::Static { k_w, v_w } => {
                        self.sconv_k.launch_static(&self.stream, self.scratch.k_raw, cs.k_hist.device_ptr(), k_w.device_ptr(), d_anc_ptr, self.scratch.k_conv, t, 1024)?;
                        self.sconv_k.launch_static(&self.stream, self.scratch.v_raw, cs.v_hist.device_ptr(), v_w.device_ptr(), d_anc_ptr, self.scratch.v_conv, t, 1024)?;
                    }
                    KvSConvWeights::Dynamic { k_static, k_proj, v_static, v_proj } => {
                        self.dense_k.matmul_bf16_to_f32(&self.stream, xk_ptr, k_proj.device_ptr(), self.scratch.dyn_w, t, 32, h)?;
                        self.sconv_k.launch_dynamic(&self.stream, self.scratch.k_raw, cs.k_hist.device_ptr(), k_static.device_ptr(), self.scratch.dyn_w, d_anc_ptr, self.scratch.k_conv, t, 1024, 8, 128)?;
                        self.dense_k.matmul_bf16_to_f32(&self.stream, xv_ptr, v_proj.device_ptr(), self.scratch.dyn_w, t, 32, h)?;
                        self.sconv_k.launch_dynamic(&self.stream, self.scratch.v_raw, cs.v_hist.device_ptr(), v_static.device_ptr(), self.scratch.dyn_w, d_anc_ptr, self.scratch.v_conv, t, 1024, 8, 128)?;
                    }
                }
                self.snapshot_conv_if_needed(visit_idx, 0, self.scratch.k_raw, cs.k_hist.device_ptr(), 1024, start_pos)?;
                self.sconv_k.launch_commit_history_inplace(&self.stream, self.scratch.k_raw, cs.k_hist.device_ptr(), commit_slots, 1024)?;
                self.elem_k.l2_clip_bf16(&self.stream, self.scratch.k_conv, t, 8, 128, tc.qk_l2_clip_threshold as f32)?;
                self.snapshot_conv_if_needed(visit_idx, 1, self.scratch.v_raw, cs.v_hist.device_ptr(), 1024, start_pos)?;
                self.sconv_k.launch_commit_history_inplace(&self.stream, self.scratch.v_raw, cs.v_hist.device_ptr(), commit_slots, 1024)?;
                self.elem_k.v_rmsnorm_no_gamma(&self.stream, self.scratch.v_conv, t, 8, 128, eps)?;
            });
            let attn_lbl = if lw.is_global { "07a_flash_attn_global" } else { "07b_flash_attn_swa" };
            timed!(attn_lbl, {
                self.run_hybrid_attn_prefill(
                    visit_idx, lw, self.scratch.q, self.scratch.r, self.scratch.sinks,
                    self.scratch.k_conv, self.scratch.v_conv, d_pos_ptr, self.scratch.attn_out, start_pos, t,
                )?;
            });
            timed!("08_gate_mul_and_wo_tma", {
                self.dense_tma_k.gated_attn_mul_quantize_mxfp8(
                    &self.stream, self.scratch.attn_out, self.scratch.gate_attn,
                    self.scratch.dense_aq, self.scratch.dense_as, t, 3072,
                )?;
                self.dense_proj_prequant_bf16(&self.stream, self.scratch.attn_out, &lw.wo, self.scratch.wo_out, t, h, 3072)?;
            });
            timed!("09_post_attn_sconv_resid", {
                let cs = &self.conv_states[visit_idx];
                if lw.is_boundary {
                    let blk_dst = bs_ptr + (num_blocks * tok_bytes_f32) as u64;
                    self.ctx.memcpy_dtod_async(&self.stream, blk_dst, h_ptr, tok_bytes_f32)?;
                    num_blocks += 1;
                }
                let resid_in = if lw.is_boundary { 0 } else { h_ptr };
                self.sconv_k.launch_static_resid_f32(
                    &self.stream, self.scratch.wo_out, cs.attn_hist.device_ptr(),
                    lw.attn_sconv.device_ptr(), d_anc_ptr, resid_in, self.scratch.residual.device_ptr(), t, h,
                )?;
                self.snapshot_conv_if_needed(visit_idx, 2, self.scratch.wo_out, cs.attn_hist.device_ptr(), h, start_pos)?;
                self.sconv_k.launch_commit_history_inplace(&self.stream, self.scratch.wo_out, cs.attn_hist.device_ptr(), commit_slots, h)?;
            });
            timed!("10_mlp_attnres_mg_norm", {
                if !has_messages {
                    self.loop_k.launch_block_attn_res_rmsnorm_bf16(
                        &self.stream, bs_ptr, self.scratch.residual.device_ptr(),
                        self.weights.mlp_queries[layer_idx].device_ptr(),
                        lw.mlp_norm.device_ptr(), self.scratch.xq.device_ptr(),
                        t, h, num_blocks, eps,
                    )?;
                } else {
                    let use_f16_ar = t > 16 && tc.loop_config.gate_rank == 64;
                    if use_f16_ar {
                        self.loop_k.launch_block_attn_res_f16(&self.stream, bs_ptr, self.scratch.residual.device_ptr(), self.weights.mlp_queries[layer_idx].device_ptr(), self.scratch.attn_res_out, t, h, num_blocks, 1, eps)?;
                    } else {
                        self.loop_k.launch_block_attn_res(&self.stream, bs_ptr, self.scratch.residual.device_ptr(), self.weights.mlp_queries[layer_idx].device_ptr(), self.scratch.attn_res_out, t, h, num_blocks, 1, eps)?;
                    }
                    let ctrl = lw.controllers.as_ref().unwrap();
                    let mlp_msg = self.scratch.msgs.device_ptr() + (3 * msg_stride) as u64;
                    self.run_message_gate_rmsnorm_prefill(
                        self.scratch.attn_res_out, mlp_msg,
                        ctrl.mlp.down_h.as_ref().unwrap().device_ptr(), &ctrl.mlp,
                        lw.mlp_norm.device_ptr(), self.scratch.xq.device_ptr(), t, h, tc.loop_config.gate_rank, eps, use_f16_ar,
                    )?;
                }
            });
            timed!("11_router_prefill", {
                self.run_router_prefill(self.scratch.xq.device_ptr(), lw, t, h, tc.route_scale as f32)?;
            });
            match &lw.experts {
                ExpertWeights::Nvfp4 { w13_bases, w13_offs, w13_gs, w2_bases, w2_offs, w2_gs, tmap_w13, tmap_w2, .. } => {
                    let stripe_step: usize = if t <= 4096 { 2 } else { 1 };
                    let n_tiles_w2 = h / 256;
                    timed!("12a2_moe_nvfp4_plan", {
                        self.moe_tma_k.count_and_build_lpt_plan(&self.ctx, &self.stream, self.scratch.topk_idx.device_ptr(), self.scratch.moe_counts, self.scratch.moe_offsets, self.scratch.moe_cursors, self.scratch.moe_ends, self.scratch.moe_w13_tiles, self.scratch.moe_w2_tiles, self.scratch.moe_meta, self.scratch.moe_st, self.scratch.moe_t2s, t, 0, 128, 128, (2 * inter) / 128, 1)?;
                    });
                    timed!("12a1_moe_nvfp4_qscat", {
                        self.moe_tma_k.quantize_scatter_nvfp4(&self.stream, self.scratch.xq.device_ptr(), self.scratch.moe_t2s, self.scratch.moe_perm_q, self.scratch.moe_perm_s, self.scratch.moe_perm_gs, t, h)?;
                    });
                    timed!("12a4_moe_nvfp4_w13", {
                        self.moe_tma_k.launch_nvfp4_w13_swiglu(&self.stream, self.scratch.tmap_moe_perm_nvfp4, *tmap_w13, self.scratch.moe_perm_s, self.scratch.moe_perm_gs, w13_bases.device_ptr(), w13_offs.device_ptr(), w13_gs.device_ptr(), self.scratch.moe_offsets, self.scratch.moe_ends, self.scratch.moe_w13_tiles, self.scratch.moe_meta, self.scratch.moe_mid_q, self.scratch.moe_mid_s, 0, 2 * inter, h)?;
                    });
                    timed!("12a5_moe_nvfp4_w2_striped", {
                        let mut nt_off = 0usize;
                        while nt_off < n_tiles_w2 {
                            let cnt = (n_tiles_w2 - nt_off).min(stripe_step);
                            self.moe_tma_k.launch_nvfp4_w2_stripe(&self.stream, self.scratch.tmap_moe_mid_nvfp4, *tmap_w2, self.scratch.moe_mid_s, w2_bases.device_ptr(), w2_offs.device_ptr(), w2_gs.device_ptr(), self.scratch.moe_offsets, self.scratch.moe_ends, self.scratch.moe_w2_tiles, self.scratch.moe_meta, self.scratch.moe_w2_out, 0, h, inter, nt_off, cnt)?;
                            self.moe_tma_k.scatter_bf16_stripe(&self.stream, self.scratch.moe_w2_out, self.scratch.moe_t2s, self.scratch.topk_w.device_ptr(), self.scratch.moe_out, t, h, nt_off * 256, cnt * 256)?;
                            nt_off += cnt;
                        }
                    });
                }
                ExpertWeights::Mxfp8 { .. } => {
                    timed!("12b_moe_tma_mxfp8", {
                        self.run_moe_tma_prefill(lw, self.scratch.xq.device_ptr(), t, h, inter)?;
                    });
                }
            }
            timed!("13_post_mlp_sconv_resid", {
                let cs = &self.conv_states[visit_idx];
                self.sconv_k.launch_static_resid_f32(
                    &self.stream, self.scratch.moe_out, cs.mlp_hist.device_ptr(),
                    lw.mlp_sconv.device_ptr(), d_anc_ptr, self.scratch.residual.device_ptr(), h_ptr, t, h,
                )?;
                self.snapshot_conv_if_needed(visit_idx, 3, self.scratch.moe_out, cs.mlp_hist.device_ptr(), h, start_pos)?;
                self.sconv_k.launch_commit_history_inplace(&self.stream, self.scratch.moe_out, cs.mlp_hist.device_ptr(), commit_slots, h)?;
            });
        }
        self.stream.synchronize()?;

        let mut sums: std::collections::BTreeMap<&'static str, (f64, usize)> = std::collections::BTreeMap::new();
        for (name, e0, e1) in records {
            let mut dt = 0.0f32;
            unsafe {
                api.check("cuEventElapsedTime", (api.cuEventElapsedTime)(&mut dt, e0, e1))?;
                let _ = (api.cuEventDestroy_v2)(e0);
                let _ = (api.cuEventDestroy_v2)(e1);
            }
            let e = sums.entry(name).or_insert((0.0, 0));
            e.0 += dt as f64;
            e.1 += 1;
        }
        let total: f64 = sums.values().map(|v| v.0).sum();
        println!("\n=== Prefill Component Profile (T={t}, subtile_batches={}, total={total:.2} ms -> {:.0} tok/s) ===", self.moe_subtile_batches, t as f64 / (total * 1e-3));
        for (name, (ms, cnt)) in sums {
            println!("  {:<26} | {:>4} calls | {:>7.2} ms | {:>5.1}%", name, cnt, ms, 100.0 * ms / total);
        }
        Ok(())
    }
}

impl Drop for Inkling2Engine {
    fn drop(&mut self) {
        if self.weights.l2_persist_window.is_some() {
            let _ = self.ctx.set_persisting_l2_cache_size(0);
        }
    }
}
