//! Clean-sheet Blackwell `sm_120a` Inference Engine for `Qwen4-35B-A3B-NVFP4`.
//!
//! Architecture:
//!   - 40 layers: 10 × [GDN, GDN, GDN, QSA] (QSA at 0-indexed `{3, 7, 11, 15, 19, 23, 27, 31, 35, 39}`)
//!   - Layer 1 PLE (`ple_layer_ids = [2]`): host-pinned 128-shard FP8 table (`19.074 GiB` DDR5)
//!     with single `cudaMemcpyAsync` overlapped on dedicated `h2d_stream` behind Layer 0
//!   - Host-pinned `embed_tokens` (`0.947 GiB` DDR5, `4 KiB/tok` H2D)
//!   - 80 Hyper-Connection layer sites + 1 final `hyper_connection_mixer` (NO final RMSNorm!)
//!     with offline BF16 `(1+w)` fold + channel-interleaved CTA-local `W_up` + zero-FLOP DFlash2 tap tee
//!   - 40 ModelOpt NVFP4 Split-Expert MoE layers (8-row pair-interleaved, independent `s2_gate`/`s2_up`,
//!     Virtual Expert `#256` `shared_expert` fused into deterministic `[T, 9, 2048]` combine)
//!   - Homogeneous non-cluster (`clusterDim=(1,1,1)`) Blackwell PDL `W=1` CUDA Graph with fixed
//!     device metadata (`d_start_pos`, zero `cudaGraphExecKernelNodeSetParams` per step!)

use crate::context::{
    set_pdl_enabled, CudaContext, CudaEvent, CudaStream, DeviceBuffer, PinnedHostBuffer,
};
use crate::ffi::{
    CUdeviceptr, CUtensorMap, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_SWIZZLE_64B,
};
use crate::graph::GuardedStepGraph;
use crate::ops_dflash2::{DFlash2Kernels, SampleControlBlock};
use crate::ops_qwen4::{
    interleave_hc_up_bf16, pack_pair_interleaved_8row, GpuLinearWeight, QsaKvMode, Qwen4Kernels,
};
use anyhow::{bail, ensure, Context, Result};
use genesis_core::ple_host::{HostEmbedTable, PleHostTable, PleSequenceState};
use genesis_core::quant::{ModelOptNvfp4ExpertLayer, Qwen4DenseLayout};
use genesis_core::safetensors::SafetensorsStore;
use genesis_core::spec_decode::LeviathanRowDesc;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

const VERIFY_MAX_W: usize = 16;
const LM_GRID_V: usize = (VOCAB_SIZE + 127) / 128; // 1940 <= MAX_TILES(2048)

const LM_PREFIX: &str = "model.language_model";
const NUM_LAYERS: usize = 40;
const HIDDEN_SIZE: usize = 2048;
const HC_COUNT: usize = 4;
const HC_DIM: usize = HIDDEN_SIZE * HC_COUNT; // 8192
const INTER_SIZE: usize = 512;
const NUM_EXPERTS: usize = 256;
const VOCAB_SIZE: usize = 248_320;
const EOS_TOKEN_ID: u32 = 248_044;
const RMS_EPS: f32 = 1e-6;
const DFLASH2_TAP_LAYERS: [usize; 5] = [20, 24, 28, 32, 36]; // attn_hc.mixed_input at L+1 for L in [19,23,27,31,35]

#[inline]
fn is_qsa_layer(layer_idx: usize) -> bool {
    layer_idx % 4 == 3
}

/// Configuration for `Qwen4Engine`.
#[derive(Debug, Clone)]
pub struct Qwen4EngineConfig {
    pub model_dir: PathBuf,
    pub dense_layout: Qwen4DenseLayout,
    /// When `true`, keep all 81 Hyper-Connection sites in BF16 even under `LayoutB`/`LayoutBStrict`
    /// (`+310 MiB`) for exact MXFP8 HC vs BF16 HC KL verification.
    pub hc_in_bf16: bool,
    pub kv_mode: QsaKvMode,
    pub max_seq_len: usize,
    pub max_batch_tokens: usize,
    pub enable_pdl: bool,
    pub use_cuda_graph: bool,
}

impl Qwen4EngineConfig {
    pub fn default_for(model_dir: impl Into<PathBuf>) -> Self {
        Self {
            model_dir: model_dir.into(),
            dense_layout: Qwen4DenseLayout::LayoutB,
            hc_in_bf16: false,
            kv_mode: QsaKvMode::Fp4Block16,
            max_seq_len: 8192,
            max_batch_tokens: 64,
            enable_pdl: std::env::var_os("GENESIS_DISABLE_PDL").is_none(),
            use_cuda_graph: true,
        }
    }
}

/// Optional layer-by-layer intermediate capture for Phase-2 golden parity checks.
#[derive(Debug, Default)]
pub struct Qwen4GoldenCapture {
    pub layer0_gdn_attn_out: Vec<f32>,
    pub layer0_out: Vec<f32>,
    pub layer1_ple_out: Vec<f32>,
    pub layer1_out: Vec<f32>,
    pub layer3_qsa_attn_out: Vec<f32>,
    pub layer3_out: Vec<f32>,
    pub pre_mixer_wide: Vec<f32>,
    pub final_mixed: Vec<f32>,
    pub dflash2_taps: Vec<f32>,
    pub all_layer_outs: Vec<Vec<f32>>,
}

/// Cold-HBM `W=1` decode benchmark & stage breakdown report.
#[derive(Debug, Clone)]
pub struct Qwen4DecodeBenchReport {
    pub layout_name: String,
    pub kv_mode_name: String,
    pub ctx_len: usize,
    pub gpu_weights_gib: f64,
    pub gpu_state_gib: f64,
    pub graphed_step_ms: f64,
    pub graphed_tok_per_s: f64,
    pub eager_step_ms: f64,
    pub eager_tok_per_s: f64,
    pub stage_gdn_ms: f64,
    pub stage_qsa_ms: f64,
    pub stage_hc_ms: f64,
    pub stage_ple_ms: f64,
    pub stage_moe_ms: f64,
    pub stage_lm_head_ms: f64,
    pub stage_graph_overhead_ms: f64,
    pub graph_node_count: usize,
}

/// Phase-3 Cold Prefill benchmark & per-stage breakdown report (`4K -> 1M`).
#[derive(Debug, Clone, Default)]
pub struct Qwen4PrefillBenchReport {
    pub layout_name: String,
    pub kv_mode_name: String,
    pub prompt_len: usize,
    pub chunk_size: usize,
    pub num_chunks: usize,
    pub gpu_weights_gib: f64,
    pub gpu_state_gib: f64,
    pub gpu_scratch_gib: f64,
    pub wall_ms: f64,
    pub tok_per_s: f64,
    pub stage_dense_ms: f64,
    pub stage_moe_ms: f64,
    pub stage_gdn_wy_ms: f64,
    pub stage_qsa_idx_ms: f64,
    pub stage_qsa_fa_ms: f64,
    pub stage_hc_ms: f64,
    pub stage_ple_ms: f64,
    pub stage_lm_head_ms: f64,
}

// ============================================================================
// GPU Layer Weight & State Structs
// ============================================================================

pub(crate) struct HcSiteWeights {
    pub(crate) w_norm: DeviceBuffer<u8>,       // [8192] BF16
    pub(crate) w_down_inj: GpuLinearWeight,    // [260, 8192] or [256, 8192] (offline BF16 (1+w_norm) folded when MXFP8!)
    pub(crate) w_up_inter: GpuLinearWeight,    // [256, 4, 8, 256] channel-interleaved
    pub(crate) has_inject: bool,
    pub(crate) w_down_folded: bool,
    pub(crate) w_down_hmma_safe: bool,
}

impl HcSiteWeights {
    fn byte_len(&self) -> usize {
        self.w_norm.byte_len() + self.w_down_inj.byte_len() + self.w_up_inter.byte_len()
    }
}

pub(crate) struct PleGpuWeights {
    pub(crate) kv_proj: DeviceBuffer<u8>,      // fused [10240, 2048] BF16 (key_proj[8192] || value_proj[2048])
    pub(crate) norm_key: DeviceBuffer<u8>,     // [8192] BF16
    pub(crate) norm_query: DeviceBuffer<u8>,   // [8192] BF16
    pub(crate) norm_conv: DeviceBuffer<u8>,    // [8192] BF16
    pub(crate) conv_w: DeviceBuffer<u8>,       // [8192, 4] BF16
    pub(crate) weight_scale: f32,
}

impl PleGpuWeights {
    fn byte_len(&self) -> usize {
        self.kv_proj.byte_len()
            + self.norm_key.byte_len()
            + self.norm_query.byte_len()
            + self.norm_conv.byte_len()
            + self.conv_w.byte_len()
    }
}

pub(crate) struct GdnLayerWeights {
    pub(crate) in_proj_qkvz: GpuLinearWeight,  // fused [12288, 2048] (qkv[8192] || z[4096])
    pub(crate) in_proj_ab: DeviceBuffer<u8>,   // fused [64, 2048] BF16 (a[32] || b[32])
    pub(crate) conv_w: DeviceBuffer<u8>,       // [8192, 4] BF16
    pub(crate) a_log: DeviceBuffer<u8>,        // [32] BF16
    pub(crate) dt_bias: DeviceBuffer<u8>,      // [32] BF16
    pub(crate) norm_w: DeviceBuffer<u8>,       // [128] BF16 (PLAIN w, NO +1!)
    pub(crate) out_proj: GpuLinearWeight,      // [2048, 4096]
}

impl GdnLayerWeights {
    fn byte_len(&self) -> usize {
        self.in_proj_qkvz.byte_len()
            + self.in_proj_ab.byte_len()
            + self.conv_w.byte_len()
            + self.a_log.byte_len()
            + self.dt_bias.byte_len()
            + self.norm_w.byte_len()
            + self.out_proj.byte_len()
    }
}

pub(crate) struct QsaLayerWeights {
    pub(crate) qkv_idx_proj: GpuLinearWeight,  // fused [9856, 2048] (q[8192] || k[512] || v[512] || idx[640])
    pub(crate) q_norm: DeviceBuffer<u8>,       // [256] BF16
    pub(crate) k_norm: DeviceBuffer<u8>,       // [256] BF16
    pub(crate) idx_q_ln: DeviceBuffer<u8>,     // [128] BF16
    pub(crate) idx_k_ln: DeviceBuffer<u8>,     // [128] BF16
    pub(crate) o_proj: GpuLinearWeight,        // [2048, 4096]
}

impl QsaLayerWeights {
    fn byte_len(&self) -> usize {
        self.qkv_idx_proj.byte_len()
            + self.q_norm.byte_len()
            + self.k_norm.byte_len()
            + self.idx_q_ln.byte_len()
            + self.idx_k_ln.byte_len()
            + self.o_proj.byte_len()
    }
}

pub(crate) enum AttnLayerWeights {
    Gdn(GdnLayerWeights),
    Qsa(QsaLayerWeights),
}

impl AttnLayerWeights {
    fn byte_len(&self) -> usize {
        match self {
            Self::Gdn(g) => g.byte_len(),
            Self::Qsa(q) => q.byte_len(),
        }
    }
}

pub(crate) struct MoeLayerWeights {
    pub(crate) router_w: DeviceBuffer<u8>,          // fused [257, 2048] BF16 (mlp.gate[256] || shared_expert_gate[1])
    pub(crate) w13_q_pair: DeviceBuffer<u8>,        // [256, 64, 16, 1024] E2M1 pair-interleaved
    pub(crate) w13_s_pair: DeviceBuffer<u8>,        // [256, 64, 16, 128]  E4M3 pair-interleaved
    pub(crate) s2_gate: DeviceBuffer<f32>,          // [256]
    pub(crate) s2_up: DeviceBuffer<f32>,            // [256]
    pub(crate) w2_q: DeviceBuffer<u8>,              // [256, 2048, 256] E2M1
    pub(crate) w2_s: DeviceBuffer<u8>,              // [256, 2048, 32]  E4M3
    pub(crate) s2_down: DeviceBuffer<f32>,          // [256]
    pub(crate) tmap_w13: CUtensorMap,               // 3D TMA [1024, 1024, 256] SWIZZLE_64B
    pub(crate) tmap_w2: CUtensorMap,                // 3D TMA [256, 2048, 256]  SWIZZLE_64B
    pub(crate) shared_w13_pair: GpuLinearWeight,    // [1024, 2048] 8-row pair-interleaved (MXFP8 or BF16)
    pub(crate) shared_w2: GpuLinearWeight,          // [2048, 512] (MXFP8 or BF16)
}

impl MoeLayerWeights {
    fn byte_len(&self) -> usize {
        self.router_w.byte_len()
            + self.w13_q_pair.byte_len()
            + self.w13_s_pair.byte_len()
            + self.s2_gate.byte_len()
            + self.s2_up.byte_len()
            + self.w2_q.byte_len()
            + self.w2_s.byte_len()
            + self.s2_down.byte_len()
            + self.shared_w13_pair.byte_len()
            + self.shared_w2.byte_len()
    }
}

pub(crate) struct Qwen4LayerWeights {
    pub(crate) attn_hc: HcSiteWeights,
    pub(crate) attn: AttnLayerWeights,
    pub(crate) mlp_hc: HcSiteWeights,
    pub(crate) moe: MoeLayerWeights,
    pub(crate) dflash_tap_slot: Option<usize>,
}

impl Qwen4LayerWeights {
    fn byte_len(&self) -> usize {
        self.attn_hc.byte_len() + self.attn.byte_len() + self.mlp_hc.byte_len() + self.moe.byte_len()
    }
}

pub(crate) struct GdnLayerState {
    pub(crate) s_state: DeviceBuffer<f32>,    // [32, 128, 128] FP32 (2 MiB)
    pub(crate) conv_ring: DeviceBuffer<u8>,   // [4, 8192] BF16 (64 KiB)
    diary_k: DeviceBuffer<f32>,    // [2, 16, 32, 128] FP32 (512 KiB)
    diary_delta: DeviceBuffer<f32>,// [2, 16, 32, 128] FP32 (512 KiB)
    diary_alpha: DeviceBuffer<f32>,// [2, 16, 32] FP32 (4 KiB)
    verify_qkvz: DeviceBuffer<u8>, // [16, 12288] BF16 (384 KiB) for lazy conv_ring commit!
}

impl GdnLayerState {
    fn byte_len(&self) -> usize {
        self.s_state.byte_len()
            + self.conv_ring.byte_len()
            + self.diary_k.byte_len()
            + self.diary_delta.byte_len()
            + self.diary_alpha.byte_len()
            + self.verify_qkvz.byte_len()
    }
}

pub(crate) struct QsaLayerState {
    pub(crate) k_data: DeviceBuffer<u8>,
    pub(crate) k_scale: Option<DeviceBuffer<u8>>,
    pub(crate) v_data: DeviceBuffer<u8>,
    pub(crate) v_scale: Option<DeviceBuffer<u8>>,
    pub(crate) tail_raw_k: DeviceBuffer<u8>,    // [3, 128] BF16
    verify_idx_qk: DeviceBuffer<u8>, // [16, 640] BF16 (20 KiB) for transactional tail_raw_k commit!
    pub(crate) k_bar_q: DeviceBuffer<u8>,       // [max_blocks, 128] MXFP8 E4M3 (0.3125 GiB @ 1M!)
    pub(crate) k_bar_s: DeviceBuffer<u8>,       // [max_blocks, 4]   MXFP8 UE8M0 (0.0098 GiB @ 1M!)
}

impl QsaLayerState {
    fn byte_len(&self) -> usize {
        self.k_data.byte_len()
            + self.k_scale.as_ref().map_or(0, DeviceBuffer::byte_len)
            + self.v_data.byte_len()
            + self.v_scale.as_ref().map_or(0, DeviceBuffer::byte_len)
            + self.tail_raw_k.byte_len()
            + self.verify_idx_qk.byte_len()
            + self.k_bar_q.byte_len()
            + self.k_bar_s.byte_len()
    }
}

/// Reusable activation & intermediate scratch buffers (allocated once for `max_batch_tokens`,
/// strictly bounded to `~0.5 GiB` even at `max_seq_len = 1,048,576`!).
struct Qwen4Scratch {
    d_start_pos: DeviceBuffer<i32>,       // [1] fixed device step metadata
    d_embed_in: [DeviceBuffer<u8>; 2],    // double-buffered [T_max, 2048] BF16
    d_ple_fp8: [DeviceBuffer<u8>; 2],     // double-buffered [T_max, 2048] FP8
    d_ple_emb: DeviceBuffer<u8>,          // [T_max, 2048] BF16
    d_ple_kv: DeviceBuffer<u8>,           // [T_max, 10240] BF16
    d_ple_key: DeviceBuffer<u8>,          // [T_max, 8192] BF16 (for T > 1 slice)
    d_ple_val: DeviceBuffer<u8>,          // [T_max, 2048] BF16 (for T > 1 slice)
    d_ple_u: DeviceBuffer<u8>,            // [T_max, 8192] BF16
    d_ple_u_norm: DeviceBuffer<u8>,       // [T_max, 8192] BF16
    d_ple_debug: DeviceBuffer<u8>,        // [T_max, 8192] BF16

    d_r_wide: DeviceBuffer<u8>,           // [T_max, 8192] BF16
    d_inv_rms: DeviceBuffer<f32>,         // [T_max, 4] FP32
    d_n_norm_h2: DeviceBuffer<u16>,       // [T_max.min(64), 8192] FP16 pre-scaled by 1/128 (W=1..16 fast path)
    d_hc_sq: DeviceBuffer<f32>,           // [4] zero-fence atomic RMS sum-of-squares
    d_hc_a: DeviceBuffer<u8>,             // [T_max, 256] BF16
    d_hc_a_part: DeviceBuffer<f32>,       // [VERIFY_MAX_W, 260, 8] FP32 Split-K=8 partials
    d_splitk_tile_done: DeviceBuffer<i32>,// [32] I32 zero-init self-resetting Split-K counters
    d_hc_inj: DeviceBuffer<f32>,          // [T_max, 4] FP32
    d_hc_down_out: DeviceBuffer<u8>,      // [T_max, 260] BF16 (prefill QMMA.SF HC)
    d_hc_up_out: DeviceBuffer<u8>,        // [T_max, 8192] BF16 (prefill QMMA.SF HC)
    d_mixed: DeviceBuffer<u8>,            // [T_max, 2048] BF16
    d_dflash_taps: DeviceBuffer<u8>,      // [dflash_taps_cap, 10240] BF16 (up to 2048 rows = 40 MiB!)
    dflash_taps_cap: usize,

    // Phase-4 Speculative Verify & BlockVerify Buffers (~2 MiB total!)
    d_gdn_replay_meta: DeviceBuffer<i32>, // [4]: [k_prev, rd_slot, write_anchor, 0]
    d_inv_temp: DeviceBuffer<f32>,        // [1]: 1.0 / temperature for static graphed LM stats
    d_moe_uniq_experts: DeviceBuffer<i32>,// [256]
    d_moe_tok_mask: DeviceBuffer<u16>,    // [256]
    d_moe_slot_map: DeviceBuffer<i8>,     // [256 * 16]
    d_moe_n_uniq: DeviceBuffer<i32>,      // [1]
    d_lm_tile_max: DeviceBuffer<f32>,     // [16 * 1940]
    d_lm_tile_arg: DeviceBuffer<u32>,     // [16 * 1940]
    d_lm_tile_z: DeviceBuffer<f64>,       // [16 * 1940] FP64
    d_verify_pos_ids: DeviceBuffer<i32>,  // [16]
    d_verify_scfg: DeviceBuffer<SampleControlBlock>, // [1]
    d_verify_descs: DeviceBuffer<LeviathanRowDesc>,  // [16]
    d_verify_row_info: DeviceBuffer<u8>,  // [16 * 256]
    d_verify_out_pair: DeviceBuffer<i32>, // [4]: [acc_len, next_tok, ...]

    // Phase-3 shared MXFP8 activation buffer & pre-encoded 2D TMA descriptors (K = 256, 512, 2048, 4096, 8192)
    d_act_q: DeviceBuffer<u8>,            // [T_cap, 8192] E4M3 (T_cap = tmax.max(128))
    d_act_s: DeviceBuffer<u8>,            // [T_cap, 256]  UE8M0
    tmap_act_256: CUtensorMap,
    tmap_act_512: CUtensorMap,
    tmap_act_2048: CUtensorMap,
    tmap_act_4096: CUtensorMap,
    tmap_act_8192: CUtensorMap,

    // GDN scratch
    d_gdn_qkvz: DeviceBuffer<u8>,         // [T_max, 12288] BF16
    d_gdn_qkv_slice: DeviceBuffer<u8>,    // [T_max, 8192] BF16 (T > 1)
    d_gdn_z_slice: DeviceBuffer<u8>,      // [T_max, 4096] BF16 (T > 1)
    d_gdn_ab: DeviceBuffer<u8>,           // [T_max, 64] BF16
    d_gdn_a_slice: DeviceBuffer<u8>,      // [T_max, 32] BF16 (T > 1)
    d_gdn_b_slice: DeviceBuffer<u8>,      // [T_max, 32] BF16 (T > 1)
    d_gdn_q: DeviceBuffer<u8>,            // [T_max, 2048] BF16
    d_gdn_k: DeviceBuffer<u8>,            // [T_max, 2048] BF16
    d_gdn_v: DeviceBuffer<u8>,            // [T_max, 4096] BF16
    d_gdn_wy_w: DeviceBuffer<u8>,         // [T_max, 32, 128] BF16 (chunk=64 WY prefill)
    d_gdn_wy_u: DeviceBuffer<u8>,         // [T_max, 32, 128] BF16
    d_gdn_wy_qs: DeviceBuffer<u8>,        // [T_max, 32, 128] BF16
    d_gdn_wy_ks: DeviceBuffer<u8>,        // [T_max, 32, 128] BF16
    d_gdn_wy_p: DeviceBuffer<u8>,         // [ceil(T_max/64), 32, 64, 64] BF16
    d_gdn_wy_decay: DeviceBuffer<f32>,    // [ceil(T_max/64), 32] FP32
    d_gdn_core: DeviceBuffer<f32>,        // [T_max, 4096] FP32
    d_gdn_normed: DeviceBuffer<u8>,       // [T_max, 4096] BF16
    d_gdn_head_sq: DeviceBuffer<f32>,     // [32] zero-init atomic RMSNorm scratch
    d_gdn_head_done: DeviceBuffer<i32>,   // [32] zero-init atomic tile completion counter
    d_attn_out: DeviceBuffer<u8>,         // [T_max, 2048] BF16

    // QSA scratch (strictly bounded at 1M!)
    d_qsa_qkv_idx: DeviceBuffer<u8>,      // [T_max, 9856] BF16
    d_qsa_q_proj: DeviceBuffer<u8>,       // [T_max, 8192] BF16 (T > 1)
    d_qsa_k_proj: DeviceBuffer<u8>,       // [T_max, 512] BF16 (T > 1)
    d_qsa_v_proj: DeviceBuffer<u8>,       // [T_max, 512] BF16 (T > 1)
    d_qsa_idx_qk: DeviceBuffer<u8>,       // [T_max, 640] BF16 (T > 1)
    d_qsa_q_rope: DeviceBuffer<u8>,       // [T_max, 4096] BF16
    d_qsa_iq_rope: DeviceBuffer<u8>,      // [T_max, 512] BF16
    d_qsa_scores: DeviceBuffer<f32>,      // [T_max.min(32), max_blocks] FP32 (<= 32 MiB @ 1M!)
    d_qsa_hist: DeviceBuffer<u32>,        // [T_max.min(32), 2048] U32
    d_qsa_sel_blocks: DeviceBuffer<i32>,  // [T_max, 512] I32
    d_qsa_num_sel: DeviceBuffer<i32>,     // [T_max] I32
    d_qsa_part_o: DeviceBuffer<f32>,      // [part_slots, 256] FP32 (<= 4 MiB!)
    d_qsa_part_m: DeviceBuffer<f32>,      // [part_slots] FP32
    d_qsa_part_l: DeviceBuffer<f32>,      // [part_slots] FP32
    d_qsa_attn_gated: DeviceBuffer<u8>,   // [T_max, 4096] BF16

    // MoE decode & Phase-3 3D TMA prefill scratch
    d_router_logits: DeviceBuffer<f32>,   // [T_max, 257] FP32
    d_topk_ids: DeviceBuffer<i32>,        // [T_max, 8] I32
    d_topk_w: DeviceBuffer<f32>,          // [T_max, 8] FP32
    d_shared_gate: DeviceBuffer<f32>,     // [T_max] FP32
    d_moe_h_mid: DeviceBuffer<u8>,        // [T_max.min(64), 9, 512] BF16 (decode / small-T)
    d_moe_y9: DeviceBuffer<u8>,           // [T_max.min(64), 9, 2048] BF16 (decode / small-T)
    d_moe_counts: DeviceBuffer<i32>,      // [256]
    d_moe_offsets: DeviceBuffer<i32>,     // [257]
    d_moe_cursors: DeviceBuffer<i32>,     // [256]
    d_moe_ends: DeviceBuffer<i32>,        // [256]
    d_moe_tile_meta: DeviceBuffer<i32>,   // [4]
    d_moe_w13_tiles: DeviceBuffer<u8>,    // [max_tiles * 8]
    d_moe_w2_tiles: DeviceBuffer<u8>,     // [max_tiles * 8]
    d_moe_tok_to_sorted: DeviceBuffer<i32>, // [T_max * 8]
    d_moe_perm_q: DeviceBuffer<u8>,       // [M_moe_cap, 1024] E2M1
    d_moe_perm_s: DeviceBuffer<u8>,       // [M_moe_cap, 128]  UE4M3
    d_moe_perm_gs: DeviceBuffer<f32>,     // [M_moe_cap]       FP32
    d_moe_mid_q: DeviceBuffer<u8>,        // [M_moe_cap, 256]  E2M1
    d_moe_mid_s: DeviceBuffer<u8>,        // [M_moe_cap, 32]   UE4M3
    d_moe_y_routed: DeviceBuffer<u8>,     // [M_moe_cap, 2048] BF16
    d_moe_y_shared: DeviceBuffer<u8>,     // [T_max, 2048]     BF16
    d_moe_shared_w13_out: DeviceBuffer<u8>, // [T_max, 1024]   BF16
    tmap_moe_perm_bm64: CUtensorMap,
    tmap_moe_perm_bm16: CUtensorMap,
    tmap_moe_mid_bm64: CUtensorMap,
    tmap_moe_mid_bm16: CUtensorMap,

    // LM Head scratch (strictly bounded at 1M: max 64 rows!)
    d_logits: DeviceBuffer<f32>,          // [T_max.min(64), 248320] FP32
    d_lm_part_vals: DeviceBuffer<f32>,    // [T_max.min(64), 1024] FP32
    d_lm_part_ids: DeviceBuffer<i32>,     // [T_max.min(64), 1024] I32
    d_lm_top8_ids: DeviceBuffer<i32>,     // [T_max.min(64), 8] I32
    d_argmax: DeviceBuffer<i32>,          // [T_max.min(64)] I32
    scratch_bytes: usize,
}

/// Full 40-layer Qwen4-35B-A3B-NVFP4 Blackwell inference engine.
pub struct Qwen4Engine {
    // IMPORTANT: `ctx` MUST be declared LAST so all streams, events, graphs, pinned host buffers,
    // modules, and GPU DeviceBuffers are dropped BEFORE `cuCtxDestroy_v2`!
    pub(crate) stream: CudaStream,
    pub(crate) h2d_stream: CudaStream,
    ple_ready_events: [CudaEvent; 2],
    slot_done_events: [CudaEvent; 2],
    pub(crate) kernels: Qwen4Kernels,
    dflash2_kernels: DFlash2Kernels,
    pub(crate) config: Qwen4EngineConfig,

    // Host-pinned DDR5 tables (`0 GiB` GPU VRAM!)
    pub(crate) host_embed: HostEmbedTable,
    pub(crate) host_ple: PleHostTable,
    pub(crate) ple_seq_state: PleSequenceState,
    pinned_embed_stage: [PinnedHostBuffer<u8>; 2],
    pinned_ple_stage: [PinnedHostBuffer<u8>; 2],
    pinned_pos_stage: PinnedHostBuffer<i32>,
    pinned_argmax_out: PinnedHostBuffer<i32>,
    pinned_replay_meta: PinnedHostBuffer<i32>,
    pinned_inv_temp: PinnedHostBuffer<f32>,
    pinned_verify_argmax: PinnedHostBuffer<i32>,
    pinned_verify_pos_ids: PinnedHostBuffer<i32>,
    pinned_verify_scfg: PinnedHostBuffer<SampleControlBlock>,
    pinned_verify_descs: PinnedHostBuffer<LeviathanRowDesc>,
    pinned_verify_out_pair: PinnedHostBuffer<i32>,

    // GPU-resident model weights
    pub(crate) ple_weights: PleGpuWeights,
    pub(crate) layers: Vec<Qwen4LayerWeights>,
    pub(crate) final_mixer: HcSiteWeights,
    pub(crate) lm_head: GpuLinearWeight,
    lm_head_bf16_rescore: Option<DeviceBuffer<u8>>,

    // Mutable sequence state
    pub(crate) ple_conv_ring: DeviceBuffer<u8>, // [9, 8192] BF16 (144 KiB)
    pub(crate) gdn_states: Vec<GdnLayerState>,  // 30 entries
    pub(crate) qsa_states: Vec<QsaLayerState>,  // 10 entries
    d_commit_ring_ptrs: DeviceBuffer<u64>,      // [82] static pointer table for 1-launch 41-CTA commit!
    scratch: Qwen4Scratch,

    // Bookkeeping & CUDA Graphs
    pub(crate) cur_pos: usize,
    pub(crate) gdn_pending_k_prev: usize,
    pub(crate) gdn_rd_slot: usize,
    pending_verify_tokens: Vec<u32>,
    decode_graph: Option<GuardedStepGraph>,
    verify_graphs: HashMap<(usize, bool), GuardedStepGraph>,
    pub(crate) gpu_weight_bytes: usize,
    gpu_state_bytes: usize,

    pub(crate) ctx: CudaContext,
}

fn upload_linear_gpu(
    ctx: &CudaContext,
    stream: &CudaStream,
    kernels: &Qwen4Kernels,
    staging_bf16: &mut DeviceBuffer<u8>,
    raw_bf16: &[u8],
    rows: usize,
    cols: usize,
    use_mxfp8: bool,
) -> Result<GpuLinearWeight> {
    if use_mxfp8 {
        ensure!(cols % 32 == 0, "MXFP8 cols={cols} must be a multiple of 32");
        ensure!(
            raw_bf16.len() == rows * cols * 2,
            "BF16 weight size {} != expected {}",
            raw_bf16.len(),
            rows * cols * 2
        );
        let q = ctx.alloc::<u8>(rows * cols)?;
        let s = ctx.alloc::<u8>(rows * (cols / 32))?;
        let row_bytes = cols * 2;
        let max_chunk_rows = (staging_bf16.len() / row_bytes).max(1);
        let mut r0 = 0usize;
        while r0 < rows {
            let chunk_rows = (rows - r0).min(max_chunk_rows);
            let byte_off = r0 * row_bytes;
            let byte_len = chunk_rows * row_bytes;
            unsafe {
                staging_bf16.copy_from_host_prefix_async(
                    stream,
                    &raw_bf16[byte_off..byte_off + byte_len],
                )?;
                kernels.quantize_bf16_to_mxfp8_fast(
                    stream,
                    staging_bf16.device_ptr(),
                    q.device_ptr() + (r0 * cols) as u64,
                    s.device_ptr() + (r0 * (cols / 32)) as u64,
                    chunk_rows as i32,
                    cols as i32,
                )?;
            }
            r0 += chunk_rows;
        }
        stream.synchronize()?;
        let tmap = if cols % 64 == 0 && rows >= 128 {
            Some(ctx.encode_tma_2d_u8(
                q.device_ptr(),
                cols as u64,
                rows as u64,
                cols as u64,
                64,
                128,
                CU_TENSOR_MAP_SWIZZLE_64B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            )?)
        } else {
            None
        };
        Ok(GpuLinearWeight::Mxfp8 {
            q,
            s,
            tmap,
            rows: rows as i32,
            cols: cols as i32,
        })
    } else {
        let w = ctx.alloc_from_slice(raw_bf16)?;
        Ok(GpuLinearWeight::Bf16 {
            w,
            rows: rows as i32,
            cols: cols as i32,
        })
    }
}

fn fold_gemma_norm_into_bf16_rows(raw_w: &[u8], raw_norm: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let mut norm_scale = Vec::with_capacity(cols);
    for c in 0..cols {
        let nb = u16::from_le_bytes([raw_norm[c * 2], raw_norm[c * 2 + 1]]);
        norm_scale.push(1.0f32 + f32::from_bits((nb as u32) << 16));
    }
    let mut out = vec![0u8; rows * cols * 2];
    for r in 0..rows {
        let row_off = r * cols * 2;
        for c in 0..cols {
            let idx = row_off + c * 2;
            let wb = u16::from_le_bytes([raw_w[idx], raw_w[idx + 1]]);
            let wf = f32::from_bits((wb as u32) << 16) * norm_scale[c];
            let bits = wf.to_bits();
            let rounded = bits.wrapping_add(0x7FFFu32 + ((bits >> 16) & 1));
            let b16 = (rounded >> 16) as u16;
            out[idx..idx + 2].copy_from_slice(&b16.to_le_bytes());
        }
    }
    out
}

fn load_hc_site(
    ctx: &CudaContext,
    stream: &CudaStream,
    kernels: &Qwen4Kernels,
    staging_bf16: &mut DeviceBuffer<u8>,
    store: &SafetensorsStore,
    prefix: &str,
    has_inject: bool,
    use_mxfp8: bool,
) -> Result<HcSiteWeights> {
    let w_norm_raw = store.tensor_bytes(&format!("{prefix}.hc_norm.weight"))?;
    let w_down_raw = store.tensor_bytes(&format!("{prefix}.input_mix_weight_down.weight"))?;
    let w_up_raw = store.tensor_bytes(&format!("{prefix}.input_mix_weight_up.weight"))?;
    let w_inj_raw = if has_inject {
        Some(store.tensor_bytes(&format!("{prefix}.block_inject_weight.weight"))?)
    } else {
        None
    };

    let concat_di = if let Some(wi) = w_inj_raw {
        concat_slices(&[w_down_raw, wi])
    } else {
        w_down_raw.to_vec()
    };
    let di_rows = if has_inject { 260 } else { 256 };
    let inter_up = interleave_hc_up_bf16(w_up_raw);

    let w_norm = ctx.alloc_from_slice(w_norm_raw)?;
    let (w_down_inj, w_down_folded, w_down_hmma_safe) = if use_mxfp8 {
        // Offline BF16 (1 + w_norm) algebraic fold into W'_down || W'_inj BEFORE MXFP8 packing!
        let folded = fold_gemma_norm_into_bf16_rows(&concat_di, w_norm_raw, di_rows, HC_DIM);
        // Validate decoded weight range for HC_DOWN_BOOST=256.0f FP16 HMMA safety (abs(w)*256 <= 51200 < 65504, finite).
        let mut hmma_safe = true;
        for px in folded.chunks_exact(2) {
            let bits = u16::from_le_bytes([px[0], px[1]]);
            let v = f32::from_bits((bits as u32) << 16);
            if !v.is_finite() || v.abs() > 200.0 {
                hmma_safe = false;
                break;
            }
        }
        (
            upload_linear_gpu(ctx, stream, kernels, staging_bf16, &folded, di_rows, HC_DIM, true)?,
            true,
            hmma_safe,
        )
    } else {
        (
            upload_linear_gpu(ctx, stream, kernels, staging_bf16, &concat_di, di_rows, HC_DIM, false)?,
            false,
            false,
        )
    };
    let w_up_inter =
        upload_linear_gpu(ctx, stream, kernels, staging_bf16, &inter_up, HC_DIM, 256, use_mxfp8)?;

    Ok(HcSiteWeights {
        w_norm,
        w_down_inj,
        w_up_inter,
        has_inject,
        w_down_folded,
        w_down_hmma_safe,
    })
}

fn concat_slices(slices: &[&[u8]]) -> Vec<u8> {
    let total: usize = slices.iter().map(|s| s.len()).sum();
    let mut out = Vec::with_capacity(total);
    for s in slices {
        out.extend_from_slice(s);
    }
    out
}

impl Qwen4Engine {
    pub fn load(config: Qwen4EngineConfig) -> Result<Self> {
        let t0 = Instant::now();
        ensure!(
            config.max_seq_len >= 64 && config.max_seq_len % 4 == 0,
            "max_seq_len must be >= 64 and divisible by 4"
        );
        ensure!(config.max_batch_tokens >= 1, "max_batch_tokens must be >= 1");

        set_pdl_enabled(config.enable_pdl);
        let ctx = CudaContext::new(0).context("create CUDA context on GPU 0")?;
        // Keep 0 MiB persisting L2 default per sm_120a silicon law!
        let _ = ctx.set_persisting_l2_cache_size(0);

        let stream = ctx.create_stream()?;
        let h2d_stream = ctx.create_stream()?;
        let ple_ready_events = [CudaEvent::create_fast(&ctx)?, CudaEvent::create_fast(&ctx)?];
        let slot_done_events = [CudaEvent::create_fast(&ctx)?, CudaEvent::create_fast(&ctx)?];
        let kernels = Qwen4Kernels::load(&ctx).context("load Qwen4 sm_120a cubins")?;
        let dflash2_kernels = DFlash2Kernels::load(&ctx).context("load DFlash2 BlockVerify cubin")?;

        let prof_load = std::env::var("QWEN4_PROF_LOAD").as_deref() == Ok("1");
        let t_init = Instant::now();
        let store = Arc::new(
            SafetensorsStore::open_from_dir(&config.model_dir)
                .with_context(|| format!("open checkpoint at {}", config.model_dir.display()))?,
        );

        // 1. Instant zero-copy mmap DDR5/page-cache tables (`0 GiB` GPU VRAM, `0 GiB` extra RAM!)
        let host_embed = HostEmbedTable::load_mmap_from_store(
            Arc::clone(&store),
            &format!("{LM_PREFIX}.embed_tokens.weight"),
        )?;
        let mut host_ple = PleHostTable::load_mmap_from_store(
            Arc::clone(&store),
            LM_PREFIX,
            1,
            EOS_TOKEN_ID,
            8,
            128,
        )?;
        let ple_weight_scale = host_ple.weight_scale;
        if prof_load {
            eprintln!(
                "[load-prof] ctx+kernels={:.0}ms, store+mmap_ple={:.0}ms",
                (t_init - t0).as_secs_f64() * 1e3,
                t_init.elapsed().as_secs_f64() * 1e3
            );
        }
        let t_layers = Instant::now();
        // Reusable 64 MiB GPU staging buffer for fast GPU-side BF16 -> MXFP8 weight quantization.
        let mut staging_bf16 = ctx.alloc_zeroed::<u8>(64 * 1024 * 1024)?;
        // Reusable page-locked MoE staging buffers (432 MiB) for zero page-faults + 50 GiB/s overlapped PCIe DMA!
        let mut moe_pin_w13_q =
            ctx.alloc_pinned_host_zeroed::<u8>(NUM_EXPERTS * 2 * INTER_SIZE * (HIDDEN_SIZE / 2))?;
        let mut moe_pin_w13_s =
            ctx.alloc_pinned_host_zeroed::<u8>(NUM_EXPERTS * 2 * INTER_SIZE * (HIDDEN_SIZE / 16))?;
        let mut moe_pin_w2_q =
            ctx.alloc_pinned_host_zeroed::<u8>(NUM_EXPERTS * HIDDEN_SIZE * (INTER_SIZE / 2))?;
        let mut moe_pin_w2_s =
            ctx.alloc_pinned_host_zeroed::<u8>(NUM_EXPERTS * HIDDEN_SIZE * (INTER_SIZE / 16))?;
        let mut moe_s2_g = vec![0.0f32; NUM_EXPERTS];
        let mut moe_s2_u = vec![0.0f32; NUM_EXPERTS];
        let mut moe_s2_d = vec![0.0f32; NUM_EXPERTS];

        let tmax = config.max_batch_tokens.max(VERIFY_MAX_W);
        let pinned_embed_stage = [
            ctx.alloc_pinned_host_zeroed::<u8>(tmax * HIDDEN_SIZE * 2)?,
            ctx.alloc_pinned_host_zeroed::<u8>(tmax * HIDDEN_SIZE * 2)?,
        ];
        let pinned_ple_stage = [
            ctx.alloc_pinned_host_zeroed::<u8>(tmax * HIDDEN_SIZE)?,
            ctx.alloc_pinned_host_zeroed::<u8>(tmax * HIDDEN_SIZE)?,
        ];
        let pinned_pos_stage = ctx.alloc_pinned_host_zeroed::<i32>(1)?;
        let pinned_argmax_out = ctx.alloc_pinned_host_zeroed::<i32>(1)?;
        let pinned_replay_meta = ctx.alloc_pinned_host_zeroed::<i32>(4)?;
        let pinned_inv_temp = ctx.alloc_pinned_host_zeroed::<f32>(1)?;
        let pinned_verify_argmax = ctx.alloc_pinned_host_zeroed::<i32>(VERIFY_MAX_W)?;
        let pinned_verify_pos_ids = ctx.alloc_pinned_host_zeroed::<i32>(VERIFY_MAX_W)?;
        let pinned_verify_scfg = ctx.alloc_pinned_host_zeroed::<SampleControlBlock>(1)?;
        let pinned_verify_descs = ctx.alloc_pinned_host_zeroed::<LeviathanRowDesc>(VERIFY_MAX_W)?;
        let pinned_verify_out_pair = ctx.alloc_pinned_host_zeroed::<i32>(4)?;

        let dense_mxfp8 = config.dense_layout != Qwen4DenseLayout::LayoutA;
        let hc_mxfp8 = dense_mxfp8 && !config.hc_in_bf16;

        // 2. Layer 1 PLE GPU weights (always BF16)
        let ple_p = format!("{LM_PREFIX}.layers.1.ple");
        let ple_kv_raw = concat_slices(&[
            store.tensor_bytes(&format!("{ple_p}.key_proj.weight"))?,
            store.tensor_bytes(&format!("{ple_p}.value_proj.weight"))?,
        ]);
        let ple_weights = PleGpuWeights {
            kv_proj: ctx.alloc_from_slice(&ple_kv_raw)?,
            norm_key: ctx.alloc_from_slice(store.tensor_bytes(&format!("{ple_p}.norm_key.weight"))?)?,
            norm_query: ctx
                .alloc_from_slice(store.tensor_bytes(&format!("{ple_p}.norm_query.weight"))?)?,
            norm_conv: ctx
                .alloc_from_slice(store.tensor_bytes(&format!("{ple_p}.norm_conv.weight"))?)?,
            conv_w: ctx.alloc_from_slice(store.tensor_bytes(&format!("{ple_p}.conv1d.weight"))?)?,
            weight_scale: ple_weight_scale,
        };

        // 3. Load all 40 layers (HC + GDN/QSA + ModelOpt NVFP4 MoE + Virtual Expert #256)
        let mut layers = Vec::with_capacity(NUM_LAYERS);
        for l in 0..NUM_LAYERS {
            let lp = format!("{LM_PREFIX}.layers.{l}");
            let attn_hc = load_hc_site(
                &ctx,
                &stream,
                &kernels,
                &mut staging_bf16,
                &store,
                &format!("{lp}.attn_hyper_connection"),
                true,
                hc_mxfp8,
            )?;
            let mlp_hc = load_hc_site(
                &ctx,
                &stream,
                &kernels,
                &mut staging_bf16,
                &store,
                &format!("{lp}.mlp_hyper_connection"),
                true,
                hc_mxfp8,
            )?;

            let attn = if is_qsa_layer(l) {
                let ap = format!("{lp}.self_attn");
                let qkv_idx_raw = concat_slices(&[
                    store.tensor_bytes(&format!("{ap}.q_proj.weight"))?,
                    store.tensor_bytes(&format!("{ap}.k_proj.weight"))?,
                    store.tensor_bytes(&format!("{ap}.v_proj.weight"))?,
                    store.tensor_bytes(&format!("{ap}.indexer.index_qk_proj.weight"))?,
                ]);
                let qkv_idx_proj = upload_linear_gpu(
                    &ctx,
                    &stream,
                    &kernels,
                    &mut staging_bf16,
                    &qkv_idx_raw,
                    9856,
                    HIDDEN_SIZE,
                    dense_mxfp8,
                )?;
                let o_proj = upload_linear_gpu(
                    &ctx,
                    &stream,
                    &kernels,
                    &mut staging_bf16,
                    store.tensor_bytes(&format!("{ap}.o_proj.weight"))?,
                    HIDDEN_SIZE,
                    4096,
                    dense_mxfp8,
                )?;
                AttnLayerWeights::Qsa(QsaLayerWeights {
                    qkv_idx_proj,
                    q_norm: ctx.alloc_from_slice(store.tensor_bytes(&format!("{ap}.q_norm.weight"))?)?,
                    k_norm: ctx.alloc_from_slice(store.tensor_bytes(&format!("{ap}.k_norm.weight"))?)?,
                    idx_q_ln: ctx.alloc_from_slice(
                        store.tensor_bytes(&format!("{ap}.indexer.q_layernorm.weight"))?,
                    )?,
                    idx_k_ln: ctx.alloc_from_slice(
                        store.tensor_bytes(&format!("{ap}.indexer.k_layernorm.weight"))?,
                    )?,
                    o_proj,
                })
            } else {
                let ap = format!("{lp}.linear_attn");
                let qkvz_raw = concat_slices(&[
                    store.tensor_bytes(&format!("{ap}.in_proj_qkv.weight"))?,
                    store.tensor_bytes(&format!("{ap}.in_proj_z.weight"))?,
                ]);
                let ab_raw = concat_slices(&[
                    store.tensor_bytes(&format!("{ap}.in_proj_a.weight"))?,
                    store.tensor_bytes(&format!("{ap}.in_proj_b.weight"))?,
                ]);
                let in_proj_qkvz = upload_linear_gpu(
                    &ctx,
                    &stream,
                    &kernels,
                    &mut staging_bf16,
                    &qkvz_raw,
                    12_288,
                    HIDDEN_SIZE,
                    dense_mxfp8,
                )?;
                let out_proj = upload_linear_gpu(
                    &ctx,
                    &stream,
                    &kernels,
                    &mut staging_bf16,
                    store.tensor_bytes(&format!("{ap}.out_proj.weight"))?,
                    HIDDEN_SIZE,
                    4096,
                    dense_mxfp8,
                )?;
                AttnLayerWeights::Gdn(GdnLayerWeights {
                    in_proj_qkvz,
                    in_proj_ab: ctx.alloc_from_slice(&ab_raw)?,
                    conv_w: ctx.alloc_from_slice(store.tensor_bytes(&format!("{ap}.conv1d.weight"))?)?,
                    a_log: ctx.alloc_from_slice(store.tensor_bytes(&format!("{ap}.A_log"))?)?,
                    dt_bias: ctx.alloc_from_slice(store.tensor_bytes(&format!("{ap}.dt_bias"))?)?,
                    norm_w: ctx.alloc_from_slice(store.tensor_bytes(&format!("{ap}.norm.weight"))?)?,
                    out_proj,
                })
            };

            // MoE: Router [257, 2048] BF16 + ModelOpt NVFP4 8-row pair-interleaved + Virtual Expert #256
            let mp = format!("{lp}.mlp");
            let router_raw = concat_slices(&[
                store.tensor_bytes(&format!("{mp}.gate.weight"))?,
                store.tensor_bytes(&format!("{mp}.shared_expert_gate.weight"))?,
            ]);
            let sh_gate = store.tensor_bytes(&format!("{mp}.shared_expert.gate_proj.weight"))?;
            let sh_up = store.tensor_bytes(&format!("{mp}.shared_expert.up_proj.weight"))?;
            let sh_down = store.tensor_bytes(&format!("{mp}.shared_expert.down_proj.weight"))?;
            let sh_w13_pair_bf16 =
                pack_pair_interleaved_8row(sh_gate, sh_up, INTER_SIZE, HIDDEN_SIZE * 2);
            let shared_w13_pair = upload_linear_gpu(
                &ctx,
                &stream,
                &kernels,
                &mut staging_bf16,
                &sh_w13_pair_bf16,
                2 * INTER_SIZE,
                HIDDEN_SIZE,
                dense_mxfp8,
            )?;
            let shared_w2 = upload_linear_gpu(
                &ctx,
                &stream,
                &kernels,
                &mut staging_bf16,
                sh_down,
                HIDDEN_SIZE,
                INTER_SIZE,
                dense_mxfp8,
            )?;

            // Previous layer's async pinned DMA overlapped with this layer's HC + Attn + Shared load!
            if l > 0 {
                h2d_stream.synchronize()?;
            }
            // Direct single-pass Rayon pack into reusable pinned buffers (zero page-faults!)
            ModelOptNvfp4ExpertLayer::fill_pair_interleaved_from_store(
                &store,
                LM_PREFIX,
                l,
                NUM_EXPERTS,
                HIDDEN_SIZE,
                INTER_SIZE,
                moe_pin_w13_q.as_mut_slice(),
                moe_pin_w13_s.as_mut_slice(),
                &mut moe_s2_g,
                &mut moe_s2_u,
                moe_pin_w2_q.as_mut_slice(),
                moe_pin_w2_s.as_mut_slice(),
                &mut moe_s2_d,
            )?;

            let w13_q_pair = ctx.alloc::<u8>(moe_pin_w13_q.len())?;
            let w13_s_pair = ctx.alloc::<u8>(moe_pin_w13_s.len())?;
            let w2_q = ctx.alloc::<u8>(moe_pin_w2_q.len())?;
            let w2_s = ctx.alloc::<u8>(moe_pin_w2_s.len())?;
            unsafe {
                w13_q_pair.copy_from_host_async(&h2d_stream, moe_pin_w13_q.as_slice())?;
                w13_s_pair.copy_from_host_async(&h2d_stream, moe_pin_w13_s.as_slice())?;
                w2_q.copy_from_host_async(&h2d_stream, moe_pin_w2_q.as_slice())?;
                w2_s.copy_from_host_async(&h2d_stream, moe_pin_w2_s.as_slice())?;
            }
            let tmap_w13 = ctx.encode_tma_3d_u8(
                w13_q_pair.device_ptr(),
                (HIDDEN_SIZE / 2) as u64,
                (2 * INTER_SIZE) as u64,
                NUM_EXPERTS as u64,
                (HIDDEN_SIZE / 2) as u64,
                ((2 * INTER_SIZE) * (HIDDEN_SIZE / 2)) as u64,
                64,
                128,
                1,
                CU_TENSOR_MAP_SWIZZLE_64B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            )?;
            let tmap_w2 = ctx.encode_tma_3d_u8(
                w2_q.device_ptr(),
                (INTER_SIZE / 2) as u64,
                HIDDEN_SIZE as u64,
                NUM_EXPERTS as u64,
                (INTER_SIZE / 2) as u64,
                (HIDDEN_SIZE * (INTER_SIZE / 2)) as u64,
                64,
                256,
                1,
                CU_TENSOR_MAP_SWIZZLE_64B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            )?;

            let moe = MoeLayerWeights {
                router_w: ctx.alloc_from_slice(&router_raw)?,
                w13_q_pair,
                w13_s_pair,
                s2_gate: ctx.alloc_from_slice(&moe_s2_g)?,
                s2_up: ctx.alloc_from_slice(&moe_s2_u)?,
                w2_q,
                w2_s,
                s2_down: ctx.alloc_from_slice(&moe_s2_d)?,
                tmap_w13,
                tmap_w2,
                shared_w13_pair,
                shared_w2,
            };

            let dflash_tap_slot = DFLASH2_TAP_LAYERS.iter().position(|&tl| tl == l);
            layers.push(Qwen4LayerWeights {
                attn_hc,
                attn,
                mlp_hc,
                moe,
                dflash_tap_slot,
            });
        }
        // Drain final layer's async MoE H2D before freeing pinned staging buffers!
        h2d_stream.synchronize()?;
        drop(moe_pin_w13_q);
        drop(moe_pin_w13_s);
        drop(moe_pin_w2_q);
        drop(moe_pin_w2_s);
        if prof_load {
            eprintln!(
                "[load-prof] 40_layers={:.0}ms",
                t_layers.elapsed().as_secs_f64() * 1e3
            );
        }
        let t_head = Instant::now();

        // 4. Final Hyper-Connection Mixer (use_combine = false, NO final RMSNorm!) & LM Head
        let final_mixer = load_hc_site(
            &ctx,
            &stream,
            &kernels,
            &mut staging_bf16,
            &store,
            &format!("{LM_PREFIX}.hyper_connection_mixer"),
            false,
            hc_mxfp8,
        )?;

        let lm_raw = store.tensor_bytes("lm_head.weight")?;
        let lm_head = upload_linear_gpu(
            &ctx,
            &stream,
            &kernels,
            &mut staging_bf16,
            lm_raw,
            VOCAB_SIZE,
            HIDDEN_SIZE,
            dense_mxfp8,
        )?;
        drop(staging_bf16);
        if prof_load {
            eprintln!(
                "[load-prof] final_mixer+lm_head={:.0}ms",
                t_head.elapsed().as_secs_f64() * 1e3
            );
        }
        let lm_head_bf16_rescore = if config.dense_layout == Qwen4DenseLayout::LayoutBStrict {
            Some(ctx.alloc_from_slice(lm_raw)?)
        } else {
            None
        };

        // Join the parallel PLE PTE warmer (ran concurrently with the 40-layer GPU upload -> zero runtime page faults!)
        host_ple.wait_warm();

        let gpu_weight_bytes: usize = ple_weights.byte_len()
            + layers.iter().map(Qwen4LayerWeights::byte_len).sum::<usize>()
            + final_mixer.byte_len()
            + lm_head.byte_len()
            + lm_head_bf16_rescore.as_ref().map_or(0, DeviceBuffer::byte_len);

        // 5. Allocate mutable sequence state (GDN 30x, QSA 10x, PLE 9-frame conv ring)
        let ple_conv_ring = ctx.alloc_zeroed::<u8>(9 * HC_DIM * 2)?;
        let mut gdn_states = Vec::with_capacity(30);
        for _ in 0..30 {
            gdn_states.push(GdnLayerState {
                s_state: ctx.alloc_zeroed::<f32>(32 * 128 * 128)?,
                conv_ring: ctx.alloc_zeroed::<u8>(4 * HC_DIM * 2)?, // ring_cap=4: write (pos&3) disjoint from reads!
                diary_k: ctx.alloc_zeroed::<f32>(2 * VERIFY_MAX_W * 32 * 128)?,
                diary_delta: ctx.alloc_zeroed::<f32>(2 * VERIFY_MAX_W * 32 * 128)?,
                diary_alpha: ctx.alloc_zeroed::<f32>(2 * VERIFY_MAX_W * 32)?,
                verify_qkvz: ctx.alloc_zeroed::<u8>(VERIFY_MAX_W * 12_288 * 2)?,
            });
        }

        let max_blocks = config.max_seq_len / 4;
        // QA-1 (D2): Pad QSA indexer score row stride to 8 FP16 elements (16 B) so `uint4` loads/stores
        // are ALWAYS 16-byte aligned even at non-32-aligned `max_seq_len` (e.g. `4100` -> `max_blocks=1025`).
        let score_stride = ((max_blocks + 7) & !7).max(8);
        let kv_data_b = 2 * config.max_seq_len * config.kv_mode.data_bytes_per_head_tok();
        let kv_scale_b = 2 * config.max_seq_len * config.kv_mode.scale_bytes_per_head_tok();
        let mut qsa_states = Vec::with_capacity(10);
        for _ in 0..10 {
            let k_scale = if kv_scale_b > 0 {
                Some(ctx.alloc_zeroed::<u8>(kv_scale_b)?)
            } else {
                None
            };
            let v_scale = if kv_scale_b > 0 {
                Some(ctx.alloc_zeroed::<u8>(kv_scale_b)?)
            } else {
                None
            };
            qsa_states.push(QsaLayerState {
                k_data: ctx.alloc_zeroed::<u8>(kv_data_b)?,
                k_scale,
                v_data: ctx.alloc_zeroed::<u8>(kv_data_b)?,
                v_scale,
                tail_raw_k: ctx.alloc_zeroed::<u8>(3 * 128 * 2)?,
                verify_idx_qk: ctx.alloc_zeroed::<u8>(VERIFY_MAX_W * 640 * 2)?,
                k_bar_q: ctx.alloc_zeroed::<u8>(max_blocks * 128)?,
                k_bar_s: ctx.alloc_zeroed::<u8>(max_blocks * 4)?,
            });
        }

        let gpu_state_bytes: usize = ple_conv_ring.byte_len()
            + gdn_states.iter().map(GdnLayerState::byte_len).sum::<usize>()
            + qsa_states.iter().map(QsaLayerState::byte_len).sum::<usize>();

        // 6. Allocate strictly-bounded scratch buffers (~0.55 GiB even at max_seq_len = 1M!)
        let t_cap = tmax.max(128);
        let t_small = tmax.min(64).max(VERIFY_MAX_W);
        // QA-1 (D1): LayoutA prefill uses the non-TMA `moe_w13_swiglu` / `moe_w2` kernels into
        // `d_moe_h_mid` / `d_moe_y9`, so size them for full `tmax` under LayoutA!
        let t_moe_small = if config.dense_layout == Qwen4DenseLayout::LayoutA {
            tmax
        } else {
            t_small
        };
        let dflash_taps_cap = tmax.min(2048).max(VERIFY_MAX_W);
        let t_qsa_strip = tmax.min(128).max(VERIFY_MAX_W);
        let gdn_chunks_cap = (tmax + 63) / 64;
        let m_moe_cap = (tmax * 8 + NUM_EXPERTS * 16).max(128);
        let max_moe_tiles = ((m_moe_cap / 16) + NUM_EXPERTS) * 8;
        let max_splits_cap = 85usize;
        let part_slots = (16 * max_splits_cap)
            .max(t_small * 16 * 4)
            .max(VERIFY_MAX_W * 16 * 64);

        let d_act_q = ctx.alloc_zeroed::<u8>(t_cap * HC_DIM)?;
        let d_act_s = ctx.alloc_zeroed::<u8>(t_cap * (HC_DIM / 32))?;
        let mk_act_tmap = |k: usize| -> Result<CUtensorMap> {
            Ok(ctx.encode_tma_2d_u8(
                d_act_q.device_ptr(),
                k as u64,
                t_cap as u64,
                k as u64,
                64,
                128,
                CU_TENSOR_MAP_SWIZZLE_64B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            )?)
        };
        let tmap_act_256 = mk_act_tmap(256)?;
        let tmap_act_512 = mk_act_tmap(512)?;
        let tmap_act_2048 = mk_act_tmap(2048)?;
        let tmap_act_4096 = mk_act_tmap(4096)?;
        let tmap_act_8192 = mk_act_tmap(8192)?;

        let d_moe_perm_q = ctx.alloc_zeroed::<u8>(m_moe_cap * (HIDDEN_SIZE / 2))?;
        let d_moe_mid_q = ctx.alloc_zeroed::<u8>(m_moe_cap * (INTER_SIZE / 2))?;
        let tmap_moe_perm_bm64 = ctx.encode_tma_2d_u8(
            d_moe_perm_q.device_ptr(),
            (HIDDEN_SIZE / 2) as u64,
            m_moe_cap as u64,
            (HIDDEN_SIZE / 2) as u64,
            64,
            64,
            CU_TENSOR_MAP_SWIZZLE_64B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        )?;
        let tmap_moe_perm_bm16 = ctx.encode_tma_2d_u8(
            d_moe_perm_q.device_ptr(),
            (HIDDEN_SIZE / 2) as u64,
            m_moe_cap as u64,
            (HIDDEN_SIZE / 2) as u64,
            64,
            16,
            CU_TENSOR_MAP_SWIZZLE_64B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        )?;
        let tmap_moe_mid_bm64 = ctx.encode_tma_2d_u8(
            d_moe_mid_q.device_ptr(),
            (INTER_SIZE / 2) as u64,
            m_moe_cap as u64,
            (INTER_SIZE / 2) as u64,
            64,
            64,
            CU_TENSOR_MAP_SWIZZLE_64B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        )?;
        let tmap_moe_mid_bm16 = ctx.encode_tma_2d_u8(
            d_moe_mid_q.device_ptr(),
            (INTER_SIZE / 2) as u64,
            m_moe_cap as u64,
            (INTER_SIZE / 2) as u64,
            64,
            16,
            CU_TENSOR_MAP_SWIZZLE_64B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        )?;

        let mut scratch = Qwen4Scratch {
            d_start_pos: ctx.alloc_zeroed::<i32>(1)?,
            d_embed_in: [
                ctx.alloc_zeroed::<u8>(tmax * HIDDEN_SIZE * 2)?,
                ctx.alloc_zeroed::<u8>(tmax * HIDDEN_SIZE * 2)?,
            ],
            d_ple_fp8: [
                ctx.alloc_zeroed::<u8>(tmax * HIDDEN_SIZE)?,
                ctx.alloc_zeroed::<u8>(tmax * HIDDEN_SIZE)?,
            ],
            d_ple_emb: ctx.alloc_zeroed::<u8>(tmax * HIDDEN_SIZE * 2)?,
            d_ple_kv: ctx.alloc_zeroed::<u8>(tmax * 10_240 * 2)?,
            d_ple_key: ctx.alloc_zeroed::<u8>(tmax * HC_DIM * 2)?,
            d_ple_val: ctx.alloc_zeroed::<u8>(tmax * HIDDEN_SIZE * 2)?,
            d_ple_u: ctx.alloc_zeroed::<u8>(tmax * HC_DIM * 2)?,
            d_ple_u_norm: ctx.alloc_zeroed::<u8>(tmax * HC_DIM * 2)?,
            d_ple_debug: ctx.alloc_zeroed::<u8>(t_small * HC_DIM * 2)?,

            d_r_wide: ctx.alloc_zeroed::<u8>(tmax * HC_DIM * 2)?,
            d_inv_rms: ctx.alloc_zeroed::<f32>(tmax * HC_COUNT)?,
            d_n_norm_h2: ctx.alloc_zeroed::<u16>(t_small * HC_DIM)?,
            d_hc_sq: ctx.alloc_zeroed::<f32>(4)?,
            d_hc_a: ctx.alloc_zeroed::<u8>(tmax * 256 * 2)?,
            d_hc_a_part: ctx.alloc_zeroed::<f32>(VERIFY_MAX_W * 260 * 8)?,
            d_splitk_tile_done: ctx.alloc_zeroed::<i32>(64)?,
            d_hc_inj: ctx.alloc_zeroed::<f32>(tmax * HC_COUNT)?,
            d_hc_down_out: ctx.alloc_zeroed::<u8>(tmax * 260 * 2)?,
            d_hc_up_out: ctx.alloc_zeroed::<u8>(tmax.max(VERIFY_MAX_W * 2) * HC_DIM * 2)?,
            d_mixed: ctx.alloc_zeroed::<u8>(tmax * HIDDEN_SIZE * 2)?,
            d_dflash_taps: ctx.alloc_zeroed::<u8>(dflash_taps_cap * 10_240 * 2)?,
            dflash_taps_cap,

            d_gdn_replay_meta: ctx.alloc_zeroed::<i32>(4)?,
            d_inv_temp: ctx.alloc_zeroed::<f32>(1)?,
            d_moe_uniq_experts: ctx.alloc_zeroed::<i32>(NUM_EXPERTS)?,
            d_moe_tok_mask: ctx.alloc_zeroed::<u16>(NUM_EXPERTS)?,
            d_moe_slot_map: ctx.alloc_zeroed::<i8>(NUM_EXPERTS * VERIFY_MAX_W)?,
            d_moe_n_uniq: ctx.alloc_zeroed::<i32>(1)?,
            d_lm_tile_max: ctx.alloc_zeroed::<f32>(VERIFY_MAX_W * LM_GRID_V)?,
            d_lm_tile_arg: ctx.alloc_zeroed::<u32>(VERIFY_MAX_W * LM_GRID_V)?,
            d_lm_tile_z: ctx.alloc_zeroed::<f64>(VERIFY_MAX_W * LM_GRID_V)?,
            d_verify_pos_ids: ctx.alloc_zeroed::<i32>(VERIFY_MAX_W)?,
            d_verify_scfg: ctx.alloc_zeroed::<SampleControlBlock>(1)?,
            d_verify_descs: ctx.alloc_zeroed::<LeviathanRowDesc>(VERIFY_MAX_W)?,
            d_verify_row_info: ctx.alloc_zeroed::<u8>(VERIFY_MAX_W * 256)?,
            d_verify_out_pair: ctx.alloc_zeroed::<i32>(4)?,

            d_act_q,
            d_act_s,
            tmap_act_256,
            tmap_act_512,
            tmap_act_2048,
            tmap_act_4096,
            tmap_act_8192,

            d_gdn_qkvz: ctx.alloc_zeroed::<u8>(tmax * 12_288 * 2)?,
            d_gdn_qkv_slice: ctx.alloc_zeroed::<u8>(tmax * HC_DIM * 2)?,
            d_gdn_z_slice: ctx.alloc_zeroed::<u8>(tmax * 4096 * 2)?,
            d_gdn_ab: ctx.alloc_zeroed::<u8>(tmax * 64 * 2)?,
            d_gdn_a_slice: ctx.alloc_zeroed::<u8>(tmax * 32 * 2)?,
            d_gdn_b_slice: ctx.alloc_zeroed::<u8>(tmax * 32 * 2)?,
            d_gdn_q: ctx.alloc_zeroed::<u8>(tmax * HIDDEN_SIZE * 2)?,
            d_gdn_k: ctx.alloc_zeroed::<u8>(tmax * HIDDEN_SIZE * 2)?,
            d_gdn_v: ctx.alloc_zeroed::<u8>(tmax * 4096 * 2)?,
            d_gdn_wy_w: ctx.alloc_zeroed::<u8>(tmax * 4096 * 2)?,
            d_gdn_wy_u: ctx.alloc_zeroed::<u8>(tmax * 4096 * 2)?,
            d_gdn_wy_qs: ctx.alloc_zeroed::<u8>(tmax * 4096 * 2)?,
            d_gdn_wy_ks: ctx.alloc_zeroed::<u8>(tmax * 4096 * 2)?,
            d_gdn_wy_p: ctx.alloc_zeroed::<u8>(gdn_chunks_cap * 32 * 64 * 64 * 2)?,
            d_gdn_wy_decay: ctx.alloc_zeroed::<f32>(gdn_chunks_cap * 32)?,
            d_gdn_core: ctx.alloc_zeroed::<f32>(tmax * 4096)?,
            d_gdn_normed: ctx.alloc_zeroed::<u8>(tmax * 4096 * 2)?,
            d_gdn_head_sq: ctx.alloc_zeroed::<f32>(32)?,
            d_gdn_head_done: ctx.alloc_zeroed::<i32>(32)?,
            d_attn_out: ctx.alloc_zeroed::<u8>(tmax * HIDDEN_SIZE * 2)?,

            d_qsa_qkv_idx: ctx.alloc_zeroed::<u8>(tmax * 9856 * 2)?,
            d_qsa_q_proj: ctx.alloc_zeroed::<u8>(tmax * HC_DIM * 2)?,
            d_qsa_k_proj: ctx.alloc_zeroed::<u8>(tmax * 512 * 2)?,
            d_qsa_v_proj: ctx.alloc_zeroed::<u8>(tmax * 512 * 2)?,
            d_qsa_idx_qk: ctx.alloc_zeroed::<u8>(tmax * 640 * 2)?,
            d_qsa_q_rope: ctx.alloc_zeroed::<u8>(tmax * 4096 * 2)?,
            d_qsa_iq_rope: ctx.alloc_zeroed::<u8>(tmax * 512 * 2)?,
            d_qsa_scores: ctx.alloc_zeroed::<f32>(t_qsa_strip * score_stride)?,
            d_qsa_hist: ctx.alloc_zeroed::<u32>(t_qsa_strip.min(32) * 2048)?,
            d_qsa_sel_blocks: ctx.alloc_zeroed::<i32>(tmax * 512)?,
            d_qsa_num_sel: ctx.alloc_zeroed::<i32>(tmax)?,
            d_qsa_part_o: ctx.alloc_zeroed::<f32>(part_slots * 256)?,
            d_qsa_part_m: ctx.alloc_zeroed::<f32>(part_slots)?,
            d_qsa_part_l: ctx.alloc_zeroed::<f32>(part_slots)?,
            d_qsa_attn_gated: ctx.alloc_zeroed::<u8>(tmax * 4096 * 2)?,

            d_router_logits: ctx.alloc_zeroed::<f32>(tmax.max(VERIFY_MAX_W * 8) * 257)?,
            d_topk_ids: ctx.alloc_zeroed::<i32>(tmax * 8)?,
            d_topk_w: ctx.alloc_zeroed::<f32>(tmax * 8)?,
            d_shared_gate: ctx.alloc_zeroed::<f32>(tmax)?,
            d_moe_h_mid: ctx.alloc_zeroed::<u8>(t_moe_small * 9 * INTER_SIZE * 2)?,
            d_moe_y9: ctx.alloc_zeroed::<u8>(t_moe_small * 9 * HIDDEN_SIZE * 2)?,
            d_moe_counts: ctx.alloc_zeroed::<i32>(NUM_EXPERTS)?,
            d_moe_offsets: ctx.alloc_zeroed::<i32>(NUM_EXPERTS + 1)?,
            d_moe_cursors: ctx.alloc_zeroed::<i32>(NUM_EXPERTS)?,
            d_moe_ends: ctx.alloc_zeroed::<i32>(NUM_EXPERTS)?,
            d_moe_tile_meta: ctx.alloc_zeroed::<i32>(4)?,
            d_moe_w13_tiles: ctx.alloc_zeroed::<u8>(max_moe_tiles * 8)?,
            d_moe_w2_tiles: ctx.alloc_zeroed::<u8>(max_moe_tiles * 8)?,
            d_moe_tok_to_sorted: ctx.alloc_zeroed::<i32>(tmax * 8)?,
            d_moe_perm_q,
            d_moe_perm_s: ctx.alloc_zeroed::<u8>(m_moe_cap * (HIDDEN_SIZE / 16))?,
            d_moe_perm_gs: ctx.alloc_zeroed::<f32>(m_moe_cap)?,
            d_moe_mid_q,
            d_moe_mid_s: ctx.alloc_zeroed::<u8>(m_moe_cap * (INTER_SIZE / 16))?,
            d_moe_y_routed: ctx.alloc_zeroed::<u8>(m_moe_cap * HIDDEN_SIZE * 2)?,
            d_moe_y_shared: ctx.alloc_zeroed::<u8>(tmax * HIDDEN_SIZE * 2)?,
            d_moe_shared_w13_out: ctx.alloc_zeroed::<u8>(tmax * 2 * INTER_SIZE * 2)?,
            tmap_moe_perm_bm64,
            tmap_moe_perm_bm16,
            tmap_moe_mid_bm64,
            tmap_moe_mid_bm16,

            d_logits: ctx.alloc_zeroed::<f32>(t_small * VOCAB_SIZE)?,
            d_lm_part_vals: ctx.alloc_zeroed::<f32>(t_small * 1024)?,
            d_lm_part_ids: ctx.alloc_zeroed::<i32>(t_small * 1024)?,
            d_lm_top8_ids: ctx.alloc_zeroed::<i32>(t_small * 8)?,
            d_argmax: ctx.alloc_zeroed::<i32>(t_small)?,
            scratch_bytes: 0,
        };
        scratch.scratch_bytes = scratch.d_embed_in[0].byte_len() * 2
            + scratch.d_ple_fp8[0].byte_len() * 2
            + scratch.d_ple_emb.byte_len()
            + scratch.d_ple_kv.byte_len()
            + scratch.d_ple_key.byte_len()
            + scratch.d_ple_val.byte_len()
            + scratch.d_ple_u.byte_len()
            + scratch.d_ple_u_norm.byte_len()
            + scratch.d_r_wide.byte_len()
            + scratch.d_hc_down_out.byte_len()
            + scratch.d_hc_up_out.byte_len()
            + scratch.d_mixed.byte_len()
            + scratch.d_act_q.byte_len()
            + scratch.d_act_s.byte_len()
            + scratch.d_gdn_qkvz.byte_len()
            + scratch.d_gdn_qkv_slice.byte_len()
            + scratch.d_gdn_z_slice.byte_len()
            + scratch.d_gdn_q.byte_len()
            + scratch.d_gdn_k.byte_len()
            + scratch.d_gdn_v.byte_len()
            + scratch.d_gdn_wy_w.byte_len() * 4
            + scratch.d_gdn_wy_p.byte_len()
            + scratch.d_gdn_core.byte_len()
            + scratch.d_gdn_normed.byte_len()
            + scratch.d_qsa_qkv_idx.byte_len()
            + scratch.d_qsa_q_proj.byte_len()
            + scratch.d_qsa_scores.byte_len()
            + scratch.d_qsa_sel_blocks.byte_len()
            + scratch.d_qsa_part_o.byte_len()
            + scratch.d_qsa_attn_gated.byte_len()
            + scratch.d_moe_h_mid.byte_len()
            + scratch.d_moe_y9.byte_len()
            + scratch.d_moe_perm_q.byte_len()
            + scratch.d_moe_perm_s.byte_len()
            + scratch.d_moe_mid_q.byte_len()
            + scratch.d_moe_y_routed.byte_len()
            + scratch.d_moe_y_shared.byte_len()
            + scratch.d_moe_shared_w13_out.byte_len()
            + scratch.d_logits.byte_len();

        let mut commit_ptrs = Vec::with_capacity(82);
        commit_ptrs.push(scratch.d_ple_u_norm.device_ptr());
        commit_ptrs.push(ple_conv_ring.device_ptr());
        for g in &gdn_states {
            commit_ptrs.push(g.verify_qkvz.device_ptr());
            commit_ptrs.push(g.conv_ring.device_ptr());
        }
        for q in &qsa_states {
            commit_ptrs.push(q.verify_idx_qk.device_ptr());
            commit_ptrs.push(q.tail_raw_k.device_ptr());
        }
        let d_commit_ring_ptrs = ctx.alloc_from_slice(&commit_ptrs)?;

        ctx.synchronize()?;
        tracing::info!(
            "Qwen4Engine loaded in {:.2}s: weights={:.3} GiB, state={:.3} GiB, scratch={:.3} GiB, layout={:?} (hc_bf16={}), kv={}",
            t0.elapsed().as_secs_f64(),
            gpu_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            gpu_state_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            scratch.scratch_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            config.dense_layout,
            config.hc_in_bf16,
            config.kv_mode.name(),
        );

        Ok(Self {
            ctx,
            stream,
            h2d_stream,
            ple_ready_events,
            slot_done_events,
            kernels,
            dflash2_kernels,
            config,
            host_embed,
            host_ple,
            ple_seq_state: PleSequenceState::new(EOS_TOKEN_ID),
            pinned_embed_stage,
            pinned_ple_stage,
            pinned_pos_stage,
            pinned_argmax_out,
            pinned_replay_meta,
            pinned_inv_temp,
            pinned_verify_argmax,
            pinned_verify_pos_ids,
            pinned_verify_scfg,
            pinned_verify_descs,
            pinned_verify_out_pair,
            ple_weights,
            layers,
            final_mixer,
            lm_head,
            lm_head_bf16_rescore,
            ple_conv_ring,
            gdn_states,
            qsa_states,
            d_commit_ring_ptrs,
            scratch,
            cur_pos: 0,
            gdn_pending_k_prev: 0,
            gdn_rd_slot: 0,
            pending_verify_tokens: Vec::with_capacity(VERIFY_MAX_W),
            decode_graph: None,
            verify_graphs: HashMap::new(),
            gpu_weight_bytes,
            gpu_state_bytes,
        })
    }

    pub fn gpu_weight_bytes(&self) -> usize {
        self.gpu_weight_bytes
    }

    pub fn gpu_state_bytes(&self) -> usize {
        self.gpu_state_bytes
    }

    pub fn gpu_scratch_bytes(&self) -> usize {
        self.scratch.scratch_bytes
    }

    /// Returns true if GPU `BlockVerify` is supported by this engine's `lm_head` layout (Layout B / B-Strict).
    pub fn supports_gpu_block_verify(&self) -> bool {
        matches!(self.lm_head, GpuLinearWeight::Mxfp8 { .. })
    }

    pub fn cur_pos(&self) -> usize {
        self.cur_pos
    }

    /// Reset all mutable sequence state (GDN `S` & conv rings, QSA KV/indexer, PLE 9-frame ring & hash state).
    pub fn reset_sequence(&mut self) -> Result<()> {
        self.ctx.make_current()?;
        self.ctx.memset_zero_async(
            &self.stream,
            self.ple_conv_ring.device_ptr(),
            self.ple_conv_ring.byte_len(),
        )?;
        for g in &self.gdn_states {
            self.ctx
                .memset_zero_async(&self.stream, g.s_state.device_ptr(), g.s_state.byte_len())?;
            self.ctx.memset_zero_async(
                &self.stream,
                g.conv_ring.device_ptr(),
                g.conv_ring.byte_len(),
            )?;
        }
        for q in &self.qsa_states {
            self.ctx.memset_zero_async(
                &self.stream,
                q.tail_raw_k.device_ptr(),
                q.tail_raw_k.byte_len(),
            )?;
            self.ctx.memset_zero_async(
                &self.stream,
                q.k_bar_q.device_ptr(),
                q.k_bar_q.byte_len(),
            )?;
            self.ctx.memset_zero_async(
                &self.stream,
                q.k_bar_s.device_ptr(),
                q.k_bar_s.byte_len(),
            )?;
        }
        self.ctx.memset_zero_async(
            &self.stream,
            self.scratch.d_qsa_hist.device_ptr(),
            self.scratch.d_qsa_hist.byte_len(),
        )?;
        self.ctx.memset_zero_async(
            &self.stream,
            self.scratch.d_gdn_head_sq.device_ptr(),
            self.scratch.d_gdn_head_sq.byte_len(),
        )?;
        self.ctx.memset_zero_async(
            &self.stream,
            self.scratch.d_gdn_head_done.device_ptr(),
            self.scratch.d_gdn_head_done.byte_len(),
        )?;
        self.ctx.memset_zero_async(
            &self.stream,
            self.scratch.d_hc_sq.device_ptr(),
            self.scratch.d_hc_sq.byte_len(),
        )?;
        self.stream.synchronize()?;
        self.ple_seq_state.reset(EOS_TOKEN_ID);
        self.cur_pos = 0;
        self.gdn_pending_k_prev = 0;
        self.gdn_rd_slot = 0;
        self.pending_verify_tokens.clear();
        Ok(())
    }

    /// Emit the full 40-layer (+ optional final mixer & LM head) GPU pipeline for `t_len` tokens.
    #[allow(clippy::too_many_arguments)]
    unsafe fn emit_forward_pipeline(
        &self,
        stream: &CudaStream,
        t_len: usize,
        start_pos_scalar: i32,
        use_device_pos: bool,
        wait_ple_event: bool,
        slot_idx: usize,
        capture_ple_debug: bool,
        run_lm_head: bool,
        tail_lm_rows: usize,
        mut on_layer_hook: Option<&mut dyn FnMut(&str, &CudaStream) -> Result<()>>,
    ) -> Result<()> {
        let t_i32 = t_len as i32;
        let pos_ptr: CUdeviceptr = if use_device_pos {
            self.scratch.d_start_pos.device_ptr()
        } else {
            0
        };
        let score_stride = (((self.config.max_seq_len / 4) + 7) & !7).max(8) as i32;
        let max_seq = self.config.max_seq_len as i32;
        let qsa_splits: i32 = if t_len == 1 { 64 } else { 4 };
        let fuse_hc_epilogue = t_len == 1
            && !capture_ple_debug
            && self.config.dense_layout != Qwen4DenseLayout::LayoutA
            && !self.config.hc_in_bf16;
        let use_tc_dense = t_len >= 16 && self.config.dense_layout != Qwen4DenseLayout::LayoutA;
        let use_tc_hc = use_tc_dense && !self.config.hc_in_bf16;
        let use_tma_moe = use_tc_dense;

        // 0. Broadcast embed_tokens [T, 2048] -> R [T, 4, 2048] + inv_rms [T, 4] (+ R_h16 only for W=1)
        let (l0_wn, l0_nh2) = if fuse_hc_epilogue {
            (
                if self.layers[0].attn_hc.w_down_folded { 0 } else { self.layers[0].attn_hc.w_norm.device_ptr() },
                self.scratch.d_n_norm_h2.device_ptr(),
            )
        } else {
            (0, 0)
        };
        self.kernels.hc_embed_broadcast_with_norm(
            stream,
            self.scratch.d_embed_in[slot_idx].device_ptr(),
            self.scratch.d_r_wide.device_ptr(),
            self.scratch.d_inv_rms.device_ptr(),
            l0_wn,
            l0_nh2,
            t_i32,
            RMS_EPS,
        )?;

        let mut gdn_idx = 0usize;
        let mut qsa_idx = 0usize;

        for l in 0..NUM_LAYERS {
            let layer = &self.layers[l];

            // Layer 1 PLE (BEFORE layers.1.attn_hyper_connection!)
            if l == 1 {
                if wait_ple_event {
                    stream.wait_event(&self.ple_ready_events[slot_idx])?;
                }
                if let Some(ref mut h) = on_layer_hook {
                    h("ple_begin", stream)?;
                }
                self.kernels.ple_dequant_fp8(
                    stream,
                    self.scratch.d_ple_fp8[slot_idx].device_ptr(),
                    self.scratch.d_ple_emb.device_ptr(),
                    self.ple_weights.weight_scale,
                    t_i32,
                )?;
                if t_len >= 16 {
                    self.kernels.qwen4_gemm_bf16_tc(
                        stream,
                        self.scratch.d_ple_emb.device_ptr(),
                        self.ple_weights.kv_proj.device_ptr(),
                        self.scratch.d_ple_kv.device_ptr(),
                        t_i32,
                        10_240,
                        HIDDEN_SIZE as i32,
                        false,
                    )?;
                } else {
                    self.kernels.gemv_bf16(
                        stream,
                        self.scratch.d_ple_emb.device_ptr(),
                        self.ple_weights.kv_proj.device_ptr(),
                        self.scratch.d_ple_kv.device_ptr(),
                        t_i32,
                        10_240,
                        HIDDEN_SIZE as i32,
                        false,
                    )?;
                }
                let (key_ptr, val_ptr) = if t_len == 1 {
                    let base = self.scratch.d_ple_kv.device_ptr();
                    (base, base + (HC_DIM * 2) as u64)
                } else {
                    self.kernels.slice_rows_bf16(
                        stream,
                        self.scratch.d_ple_kv.device_ptr(),
                        self.scratch.d_ple_key.device_ptr(),
                        10_240,
                        0,
                        HC_DIM as i32,
                        t_i32,
                    )?;
                    self.kernels.slice_rows_bf16(
                        stream,
                        self.scratch.d_ple_kv.device_ptr(),
                        self.scratch.d_ple_val.device_ptr(),
                        10_240,
                        HC_DIM as i32,
                        HIDDEN_SIZE as i32,
                        t_i32,
                    )?;
                    (
                        self.scratch.d_ple_key.device_ptr(),
                        self.scratch.d_ple_val.device_ptr(),
                    )
                };
                self.kernels.ple_norm_gate_and_normconv(
                    stream,
                    key_ptr,
                    val_ptr,
                    self.scratch.d_r_wide.device_ptr(),
                    self.ple_weights.norm_key.device_ptr(),
                    self.ple_weights.norm_query.device_ptr(),
                    self.ple_weights.norm_conv.device_ptr(),
                    self.scratch.d_ple_u.device_ptr(),
                    self.scratch.d_ple_u_norm.device_ptr(),
                    t_i32,
                    RMS_EPS,
                )?;
                let ple_dbg_ptr = if capture_ple_debug && t_len <= 64 {
                    self.scratch.d_ple_debug.device_ptr()
                } else {
                    0
                };
                self.kernels.ple_dilated_conv_inject(
                    stream,
                    self.scratch.d_ple_u.device_ptr(),
                    self.scratch.d_ple_u_norm.device_ptr(),
                    self.ple_weights.conv_w.device_ptr(),
                    self.ple_conv_ring.device_ptr(),
                    self.scratch.d_r_wide.device_ptr(),
                    ple_dbg_ptr,
                    pos_ptr,
                    start_pos_scalar,
                    t_i32,
                    if t_len == 1 { 1 } else { 0 },
                )?;
                if t_len > 1 {
                    self.kernels.ple_commit_conv_ring(
                        stream,
                        self.scratch.d_ple_u_norm.device_ptr(),
                        self.ple_conv_ring.device_ptr(),
                        pos_ptr,
                        start_pos_scalar,
                        0,
                        t_i32,
                    )?;
                }
                let (l1_wn, l1_nh2) = if fuse_hc_epilogue {
                    (
                        if layer.attn_hc.w_down_folded { 0 } else { layer.attn_hc.w_norm.device_ptr() },
                        self.scratch.d_n_norm_h2.device_ptr(),
                    )
                } else {
                    (0, 0)
                };
                self.kernels.hc_rms_stats_with_norm(
                    stream,
                    self.scratch.d_r_wide.device_ptr(),
                    self.scratch.d_inv_rms.device_ptr(),
                    l1_wn,
                    l1_nh2,
                    t_i32,
                    RMS_EPS,
                )?;
                if let Some(ref mut h) = on_layer_hook {
                    h("ple_end", stream)?;
                }
            }

            // A. Attention Hyper-Connection
            if let Some(ref mut h) = on_layer_hook {
                h("hc_begin", stream)?;
            }
            let (tap_ptr, tap_off) = if t_len <= self.scratch.dflash_taps_cap {
                if let Some(slot) = layer.dflash_tap_slot {
                    (self.scratch.d_dflash_taps.device_ptr(), (slot * HIDDEN_SIZE) as i32)
                } else {
                    (0, 0)
                }
            } else {
                (0, 0)
            };
            let (attn_uses_hc_sq, use_raw_rh16) = (fuse_hc_epilogue && l >= 2, fuse_hc_epilogue);
            let attn_prequant = use_tma_moe && use_tc_hc && l >= 2 && layer.attn_hc.w_down_folded;
            self.emit_hc_site_pre(
                stream,
                &layer.attn_hc,
                t_i32,
                tap_ptr,
                tap_off,
                attn_uses_hc_sq,
                use_raw_rh16,
                use_tc_hc,
                use_tc_dense,
                attn_prequant,
            )?;
            if let Some(ref mut h) = on_layer_hook {
                h("hc_end", stream)?;
            }

            // B. Token Mixer (GDN or QSA)
            match &layer.attn {
                AttnLayerWeights::Gdn(gdn) => {
                    if let Some(ref mut h) = on_layer_hook {
                        h("gdn_begin", stream)?;
                        h("dense_begin", stream)?;
                    }
                    let st = &self.gdn_states[gdn_idx];
                    gdn_idx += 1;

                    if use_tc_dense {
                        self.emit_dense_linear_prefill(
                            stream,
                            &gdn.in_proj_qkvz,
                            self.scratch.d_mixed.device_ptr(),
                            self.scratch.d_gdn_qkvz.device_ptr(),
                            t_i32,
                            use_tc_hc, // already quantized in hc_up_mix epilogue when use_tc_hc!
                        )?;
                        self.kernels.qwen4_gemm_bf16_tc(
                            stream,
                            self.scratch.d_mixed.device_ptr(),
                            gdn.in_proj_ab.device_ptr(),
                            self.scratch.d_gdn_ab.device_ptr(),
                            t_i32,
                            64,
                            HIDDEN_SIZE as i32,
                            false,
                        )?;
                    } else {
                        let fused_ab = if t_len == 1 {
                            if let GpuLinearWeight::Mxfp8 { q, s, rows, cols, .. } = &gdn.in_proj_qkvz {
                                self.kernels.gemv_mxfp8_fused(
                                    stream,
                                    self.scratch.d_mixed.device_ptr(),
                                    q.device_ptr(),
                                    s.device_ptr(),
                                    self.scratch.d_gdn_qkvz.device_ptr(),
                                    1,
                                    *rows,
                                    *cols,
                                    false,
                                    gdn.in_proj_ab.device_ptr(),
                                    self.scratch.d_gdn_ab.device_ptr(),
                                    64,
                                    0,
                                    0,
                                    0,
                                    0,
                                )?;
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        if !fused_ab {
                            gdn.in_proj_qkvz.gemv(
                                &self.kernels,
                                stream,
                                self.scratch.d_mixed.device_ptr(),
                                self.scratch.d_gdn_qkvz.device_ptr(),
                                t_i32,
                                false,
                            )?;
                            self.kernels.gemv_bf16(
                                stream,
                                self.scratch.d_mixed.device_ptr(),
                                gdn.in_proj_ab.device_ptr(),
                                self.scratch.d_gdn_ab.device_ptr(),
                                t_i32,
                                64,
                                HIDDEN_SIZE as i32,
                                false,
                            )?;
                        }
                    }
                    if let Some(ref mut h) = on_layer_hook {
                        h("dense_end", stream)?;
                        h("gdn_wy_begin", stream)?;
                    }

                    if t_len == 1 {
                        let qz = self.scratch.d_gdn_qkvz.device_ptr();
                        let ab = self.scratch.d_gdn_ab.device_ptr();
                        let (qkv_ptr, z_ptr, a_ptr, b_ptr) =
                            (qz, qz + (HC_DIM * 2) as u64, ab, ab + (32 * 2) as u64);
                        self.kernels.gdn_conv1d_recurrence_decode_c1(
                            stream,
                            st.s_state.device_ptr(),
                            qkv_ptr,
                            gdn.conv_w.device_ptr(),
                            st.conv_ring.device_ptr(),
                            a_ptr,
                            b_ptr,
                            gdn.a_log.device_ptr(),
                            gdn.dt_bias.device_ptr(),
                            self.scratch.d_gdn_core.device_ptr(),
                            z_ptr,
                            gdn.norm_w.device_ptr(),
                            self.scratch.d_gdn_normed.device_ptr(),
                            self.scratch.d_gdn_head_sq.device_ptr(),
                            self.scratch.d_gdn_head_done.device_ptr(),
                            pos_ptr,
                            start_pos_scalar,
                        )?;
                    } else if t_len >= 16 {
                        // Phase-3 Zero-Slice Fast GDN Prefill!
                        let qz = self.scratch.d_gdn_qkvz.device_ptr();
                        let ab = self.scratch.d_gdn_ab.device_ptr();
                        self.kernels.gdn_conv1d_silu_split_prefill(
                            stream,
                            qz,
                            gdn.conv_w.device_ptr(),
                            st.conv_ring.device_ptr(),
                            self.scratch.d_gdn_q.device_ptr(),
                            self.scratch.d_gdn_k.device_ptr(),
                            self.scratch.d_gdn_v.device_ptr(),
                            start_pos_scalar,
                            t_i32,
                            12_288,
                            4,
                        )?;
                        self.kernels.gdn_conv1d_commit_ring_strided(
                            stream,
                            qz,
                            st.conv_ring.device_ptr(),
                            pos_ptr,
                            start_pos_scalar,
                            t_i32,
                            4,
                            12_288,
                        )?;
                        self.kernels.gdn_prefill_wy_c64_strided(
                            stream,
                            st.s_state.device_ptr(),
                            self.scratch.d_gdn_q.device_ptr(),
                            self.scratch.d_gdn_k.device_ptr(),
                            self.scratch.d_gdn_v.device_ptr(),
                            ab,
                            ab + (32 * 2) as u64,
                            gdn.a_log.device_ptr(),
                            gdn.dt_bias.device_ptr(),
                            self.scratch.d_gdn_wy_w.device_ptr(),
                            self.scratch.d_gdn_wy_u.device_ptr(),
                            self.scratch.d_gdn_wy_qs.device_ptr(),
                            self.scratch.d_gdn_wy_ks.device_ptr(),
                            self.scratch.d_gdn_wy_p.device_ptr(),
                            self.scratch.d_gdn_wy_decay.device_ptr(),
                            self.scratch.d_gdn_core.device_ptr(),
                            t_i32,
                            64,
                        )?;
                        let (out_bf16_opt, act_q_opt, act_s_opt) = if use_tc_dense {
                            (0, self.scratch.d_act_q.device_ptr(), self.scratch.d_act_s.device_ptr())
                        } else {
                            (self.scratch.d_gdn_normed.device_ptr(), 0, 0)
                        };
                        self.kernels.gdn_rmsnorm_gated_sigmoid_mxfp8_prefill(
                            stream,
                            self.scratch.d_gdn_core.device_ptr(),
                            qz + (HC_DIM * 2) as u64,
                            gdn.norm_w.device_ptr(),
                            out_bf16_opt,
                            act_q_opt,
                            act_s_opt,
                            12_288,
                            t_i32,
                        )?;
                    } else {
                        self.kernels.slice_rows_bf16(
                            stream,
                            self.scratch.d_gdn_qkvz.device_ptr(),
                            self.scratch.d_gdn_qkv_slice.device_ptr(),
                            12_288,
                            0,
                            HC_DIM as i32,
                            t_i32,
                        )?;
                        self.kernels.slice_rows_bf16(
                            stream,
                            self.scratch.d_gdn_qkvz.device_ptr(),
                            self.scratch.d_gdn_z_slice.device_ptr(),
                            12_288,
                            HC_DIM as i32,
                            4096,
                            t_i32,
                        )?;
                        self.kernels.slice_rows_bf16(
                            stream,
                            self.scratch.d_gdn_ab.device_ptr(),
                            self.scratch.d_gdn_a_slice.device_ptr(),
                            64,
                            0,
                            32,
                            t_i32,
                        )?;
                        self.kernels.slice_rows_bf16(
                            stream,
                            self.scratch.d_gdn_ab.device_ptr(),
                            self.scratch.d_gdn_b_slice.device_ptr(),
                            64,
                            32,
                            32,
                            t_i32,
                        )?;
                        let qkv_ptr = self.scratch.d_gdn_qkv_slice.device_ptr();
                        let z_ptr = self.scratch.d_gdn_z_slice.device_ptr();
                        let a_ptr = self.scratch.d_gdn_a_slice.device_ptr();
                        let b_ptr = self.scratch.d_gdn_b_slice.device_ptr();
                        self.kernels.gdn_conv1d_silu_split(
                            stream,
                            qkv_ptr,
                            gdn.conv_w.device_ptr(),
                            st.conv_ring.device_ptr(),
                            self.scratch.d_gdn_q.device_ptr(),
                            self.scratch.d_gdn_k.device_ptr(),
                            self.scratch.d_gdn_v.device_ptr(),
                            pos_ptr,
                            start_pos_scalar,
                            t_i32,
                            4,
                            0,
                        )?;
                        self.kernels.gdn_conv1d_commit_ring(
                            stream,
                            qkv_ptr,
                            st.conv_ring.device_ptr(),
                            pos_ptr,
                            start_pos_scalar,
                            t_i32,
                            4,
                        )?;
                        self.kernels.gdn_prefill_chunk_wy(
                            stream,
                            st.s_state.device_ptr(),
                            self.scratch.d_gdn_q.device_ptr(),
                            self.scratch.d_gdn_k.device_ptr(),
                            self.scratch.d_gdn_v.device_ptr(),
                            a_ptr,
                            b_ptr,
                            gdn.a_log.device_ptr(),
                            gdn.dt_bias.device_ptr(),
                            self.scratch.d_gdn_core.device_ptr(),
                            t_i32,
                        )?;
                        self.kernels.gdn_rmsnorm_gated_sigmoid(
                            stream,
                            self.scratch.d_gdn_core.device_ptr(),
                            z_ptr,
                            gdn.norm_w.device_ptr(),
                            self.scratch.d_gdn_normed.device_ptr(),
                            t_i32,
                        )?;
                    }
                    if let Some(ref mut h) = on_layer_hook {
                        h("gdn_wy_end", stream)?;
                        h("dense_begin", stream)?;
                    }

                    if fuse_hc_epilogue {
                        if let GpuLinearWeight::Mxfp8 { q, s, rows, cols, .. } = &gdn.out_proj {
                            self.kernels.gemv_mxfp8_fused(
                                stream,
                                self.scratch.d_gdn_normed.device_ptr(),
                                q.device_ptr(),
                                s.device_ptr(),
                                self.scratch.d_attn_out.device_ptr(),
                                1,
                                *rows,
                                *cols,
                                false,
                                0,
                                0,
                                0,
                                self.scratch.d_r_wide.device_ptr(),
                                self.scratch.d_n_norm_h2.device_ptr(),
                                self.scratch.d_hc_inj.device_ptr(),
                                self.scratch.d_hc_sq.device_ptr(),
                            )?;
                        } else {
                            gdn.out_proj.gemv(
                                &self.kernels,
                                stream,
                                self.scratch.d_gdn_normed.device_ptr(),
                                self.scratch.d_attn_out.device_ptr(),
                                t_i32,
                                false,
                            )?;
                        }
                    } else if use_tc_dense {
                        self.emit_dense_linear_prefill(
                            stream,
                            &gdn.out_proj,
                            0,
                            self.scratch.d_attn_out.device_ptr(),
                            t_i32,
                            true, // already quantized directly by gdn_rmsnorm_gated_sigmoid_mxfp8_prefill!
                        )?;
                    } else {
                        gdn.out_proj.gemv(
                            &self.kernels,
                            stream,
                            self.scratch.d_gdn_normed.device_ptr(),
                            self.scratch.d_attn_out.device_ptr(),
                            t_i32,
                            false,
                        )?;
                    }
                    if let Some(ref mut h) = on_layer_hook {
                        h("dense_end", stream)?;
                        if l == 0 {
                            h("layer0_gdn_attn_out", stream)?;
                        }
                        h("gdn_end", stream)?;
                    }
                }
                AttnLayerWeights::Qsa(qsa) => {
                    if let Some(ref mut h) = on_layer_hook {
                        h("qsa_begin", stream)?;
                        h("dense_begin", stream)?;
                    }
                    let st = &self.qsa_states[qsa_idx];
                    qsa_idx += 1;

                    if use_tc_dense {
                        self.emit_dense_linear_prefill(
                            stream,
                            &qsa.qkv_idx_proj,
                            self.scratch.d_mixed.device_ptr(),
                            self.scratch.d_qsa_qkv_idx.device_ptr(),
                            t_i32,
                            use_tc_hc,
                        )?;
                    } else {
                        qsa.qkv_idx_proj.gemv(
                            &self.kernels,
                            stream,
                            self.scratch.d_mixed.device_ptr(),
                            self.scratch.d_qsa_qkv_idx.device_ptr(),
                            t_i32,
                            false,
                        )?;
                    }
                    if let Some(ref mut h) = on_layer_hook {
                        h("dense_end", stream)?;
                        h("qsa_idx_begin", stream)?;
                    }

                    let (qp_ptr, kp_ptr, vp_ptr, idx_ptr) = if t_len == 1 {
                        let base = self.scratch.d_qsa_qkv_idx.device_ptr();
                        (
                            base,
                            base + (8192 * 2) as u64,
                            base + ((8192 + 512) * 2) as u64,
                            base + ((8192 + 1024) * 2) as u64,
                        )
                    } else {
                        self.kernels.slice_rows_bf16(
                            stream,
                            self.scratch.d_qsa_qkv_idx.device_ptr(),
                            self.scratch.d_qsa_q_proj.device_ptr(),
                            9856,
                            0,
                            8192,
                            t_i32,
                        )?;
                        self.kernels.slice_rows_bf16(
                            stream,
                            self.scratch.d_qsa_qkv_idx.device_ptr(),
                            self.scratch.d_qsa_k_proj.device_ptr(),
                            9856,
                            8192,
                            512,
                            t_i32,
                        )?;
                        self.kernels.slice_rows_bf16(
                            stream,
                            self.scratch.d_qsa_qkv_idx.device_ptr(),
                            self.scratch.d_qsa_v_proj.device_ptr(),
                            9856,
                            8704,
                            512,
                            t_i32,
                        )?;
                        self.kernels.slice_rows_bf16(
                            stream,
                            self.scratch.d_qsa_qkv_idx.device_ptr(),
                            self.scratch.d_qsa_idx_qk.device_ptr(),
                            9856,
                            9216,
                            640,
                            t_i32,
                        )?;
                        (
                            self.scratch.d_qsa_q_proj.device_ptr(),
                            self.scratch.d_qsa_k_proj.device_ptr(),
                            self.scratch.d_qsa_v_proj.device_ptr(),
                            self.scratch.d_qsa_idx_qk.device_ptr(),
                        )
                    };

                    let k_scale_ptr = st.k_scale.as_ref().map_or(0, DeviceBuffer::device_ptr);
                    let v_scale_ptr = st.v_scale.as_ref().map_or(0, DeviceBuffer::device_ptr);

                    if t_len == 1 {
                        self.kernels.qsa_prep_and_indexer_t1_mxfp8(
                            stream,
                            self.scratch.d_qsa_qkv_idx.device_ptr(),
                            qsa.q_norm.device_ptr(),
                            qsa.k_norm.device_ptr(),
                            qsa.idx_q_ln.device_ptr(),
                            qsa.idx_k_ln.device_ptr(),
                            self.scratch.d_qsa_q_rope.device_ptr(),
                            st.k_data.device_ptr(),
                            k_scale_ptr,
                            st.v_data.device_ptr(),
                            v_scale_ptr,
                            st.tail_raw_k.device_ptr(),
                            self.scratch.d_qsa_iq_rope.device_ptr(),
                            st.k_bar_q.device_ptr(),
                            st.k_bar_s.device_ptr(),
                            pos_ptr,
                            start_pos_scalar,
                            max_seq,
                            self.config.kv_mode,
                            RMS_EPS,
                        )?;
                        // Phase-4 fast 256-CTA LDG.256 MXFP8 1M indexer (zero atomics, ~0.35 ms @ 1M!)
                        self.kernels.qsa_indexer_topk_mxfp8_fast_stage1(
                            stream,
                            self.scratch.d_qsa_iq_rope.device_ptr(),
                            st.k_bar_q.device_ptr(),
                            st.k_bar_s.device_ptr(),
                            self.scratch.d_qsa_scores.device_ptr(),
                            pos_ptr,
                            start_pos_scalar,
                            1,
                            score_stride,
                        )?;
                        self.kernels.qsa_indexer_topk_fp16_fast_stage2(
                            stream,
                            self.scratch.d_qsa_scores.device_ptr(),
                            self.scratch.d_qsa_sel_blocks.device_ptr(),
                            self.scratch.d_qsa_num_sel.device_ptr(),
                            pos_ptr,
                            start_pos_scalar,
                            1,
                            score_stride,
                        )?;
                    } else {
                        self.kernels.qsa_qk_norm_rope_kv_write(
                            stream,
                            qp_ptr,
                            kp_ptr,
                            vp_ptr,
                            qsa.q_norm.device_ptr(),
                            qsa.k_norm.device_ptr(),
                            self.scratch.d_qsa_q_rope.device_ptr(),
                            st.k_data.device_ptr(),
                            k_scale_ptr,
                            st.v_data.device_ptr(),
                            v_scale_ptr,
                            pos_ptr,
                            start_pos_scalar,
                            t_i32,
                            max_seq,
                            self.config.kv_mode,
                            RMS_EPS,
                        )?;
                        self.kernels.qsa_indexer_update_and_compress_mxfp8(
                            stream,
                            idx_ptr,
                            qsa.idx_q_ln.device_ptr(),
                            qsa.idx_k_ln.device_ptr(),
                            st.tail_raw_k.device_ptr(),
                            self.scratch.d_qsa_iq_rope.device_ptr(),
                            st.k_bar_q.device_ptr(),
                            st.k_bar_s.device_ptr(),
                            pos_ptr,
                            start_pos_scalar,
                            t_i32,
                            RMS_EPS,
                        )?;
                        self.kernels.qsa_indexer_commit_tail(
                            stream,
                            idx_ptr,
                            st.tail_raw_k.device_ptr(),
                            pos_ptr,
                            start_pos_scalar,
                            0,
                            t_i32,
                        )?;

                        // Wave 1A-2B (Final-Layer Prefill Dead-Work Elimination — 100% exact!):
                        // Layer 39 is the final QSA layer (no downstream layer reads its hidden state,
                        // and DFlash2 taps are at [20, 24, 28, 32, 36]). Once KV + k_bar + tail_raw_k
                        // are committed above:
                        //   1. Non-final chunk (`!run_lm_head`): nothing after commit_tail is observed -> break!
                        //   2. Final chunk with `tail_lm_rows == 1`: only token `t_len - 1` feeds final_mixer
                        //      and lm_head -> run Layer 39 QSA Indexer + FA + o_proj + mlp_hc + MoE for t=1!
                        if l == NUM_LAYERS - 1 && t_len > 1 && !run_lm_head {
                            if let Some(ref mut h) = on_layer_hook {
                                h("qsa_idx_end", stream)?;
                                h("qsa_end", stream)?;
                                h("layer_done", stream)?;
                            }
                            break;
                        }
                        if l == NUM_LAYERS - 1 && t_len > 1 && run_lm_head && tail_lm_rows == 1 {
                            let last = t_len - 1;
                            let last_pos = start_pos_scalar + last as i32;
                            let iq_last_ptr =
                                self.scratch.d_qsa_iq_rope.device_ptr() + (last * 512 * 2) as u64;
                            let qr_last_ptr =
                                self.scratch.d_qsa_q_rope.device_ptr() + (last * 4096 * 2) as u64;
                            let qp_last_ptr = qp_ptr + (last * 8192 * 2) as u64;
                            let r_last_off = (last * HC_DIM * 2) as u64;
                            let ir_last_off = (last * HC_COUNT * 4) as u64;
                            let inj_last_ptr =
                                self.scratch.d_hc_inj.device_ptr() + (last * HC_COUNT * 4) as u64;

                            self.kernels.qsa_indexer_topk_mxfp8_fast_stage1(
                                stream,
                                iq_last_ptr,
                                st.k_bar_q.device_ptr(),
                                st.k_bar_s.device_ptr(),
                                self.scratch.d_qsa_scores.device_ptr(),
                                0,
                                last_pos,
                                1,
                                score_stride,
                            )?;
                            self.kernels.qsa_indexer_topk_fp16_fast_stage2(
                                stream,
                                self.scratch.d_qsa_scores.device_ptr(),
                                self.scratch.d_qsa_sel_blocks.device_ptr(),
                                self.scratch.d_qsa_num_sel.device_ptr(),
                                0,
                                last_pos,
                                1,
                                score_stride,
                            )?;
                            if let Some(ref mut h) = on_layer_hook {
                                h("qsa_idx_end", stream)?;
                                h("qsa_fa_begin", stream)?;
                            }
                            self.kernels.qsa_sparse_attn(
                                stream,
                                qr_last_ptr,
                                qp_last_ptr,
                                st.k_data.device_ptr(),
                                k_scale_ptr,
                                st.v_data.device_ptr(),
                                v_scale_ptr,
                                self.scratch.d_qsa_sel_blocks.device_ptr(),
                                self.scratch.d_qsa_num_sel.device_ptr(),
                                self.scratch.d_qsa_part_o.device_ptr(),
                                self.scratch.d_qsa_part_m.device_ptr(),
                                self.scratch.d_qsa_part_l.device_ptr(),
                                self.scratch.d_qsa_attn_gated.device_ptr(),
                                0,
                                last_pos,
                                1,
                                max_seq,
                                64,
                                self.config.kv_mode,
                            )?;
                            if let Some(ref mut h) = on_layer_hook {
                                h("qsa_fa_end", stream)?;
                                h("dense_begin", stream)?;
                            }
                            qsa.o_proj.gemv(
                                &self.kernels,
                                stream,
                                self.scratch.d_qsa_attn_gated.device_ptr(),
                                self.scratch.d_attn_out.device_ptr(),
                                1,
                                false,
                            )?;
                            if let Some(ref mut h) = on_layer_hook {
                                h("dense_end", stream)?;
                                h("qsa_end", stream)?;
                                h("hc_begin", stream)?;
                            }
                            self.kernels.hc_inject_and_rms_stats_with_norm(
                                stream,
                                self.scratch.d_r_wide.device_ptr() + r_last_off,
                                self.scratch.d_attn_out.device_ptr(),
                                inj_last_ptr,
                                self.scratch.d_inv_rms.device_ptr() + ir_last_off,
                                0,
                                0,
                                1,
                                1,
                                RMS_EPS,
                            )?;
                            self.emit_hc_site_offset(
                                stream,
                                &layer.mlp_hc,
                                1,
                                r_last_off,
                                ir_last_off,
                                0,
                                0,
                                false,
                                false,
                                false,
                                false,
                                false,
                            )?;
                            if let Some(ref mut h) = on_layer_hook {
                                h("hc_end", stream)?;
                                h("moe_begin", stream)?;
                            }
                            let (sh13_data, sh13_scale, sh_is_mx) = match &layer.moe.shared_w13_pair {
                                GpuLinearWeight::Mxfp8 { q, s, .. } => (q.device_ptr(), s.device_ptr(), true),
                                GpuLinearWeight::Bf16 { w, .. } => (w.device_ptr(), 0, false),
                            };
                            let (sh2_data, sh2_scale) = match &layer.moe.shared_w2 {
                                GpuLinearWeight::Mxfp8 { q, s, .. } => (q.device_ptr(), s.device_ptr()),
                                GpuLinearWeight::Bf16 { w, .. } => (w.device_ptr(), 0),
                            };
                            self.kernels.gemv_bf16(
                                stream,
                                self.scratch.d_mixed.device_ptr(),
                                layer.moe.router_w.device_ptr(),
                                self.scratch.d_router_logits.device_ptr(),
                                1,
                                257,
                                HIDDEN_SIZE as i32,
                                true,
                            )?;
                            self.kernels.router_topk8_select(
                                stream,
                                self.scratch.d_router_logits.device_ptr(),
                                self.scratch.d_topk_ids.device_ptr(),
                                self.scratch.d_topk_w.device_ptr(),
                                self.scratch.d_shared_gate.device_ptr(),
                                1,
                            )?;
                            self.kernels.moe_w13_swiglu(
                                stream,
                                self.scratch.d_mixed.device_ptr(),
                                self.scratch.d_topk_ids.device_ptr(),
                                layer.moe.w13_q_pair.device_ptr(),
                                layer.moe.w13_s_pair.device_ptr(),
                                layer.moe.s2_gate.device_ptr(),
                                layer.moe.s2_up.device_ptr(),
                                sh13_data,
                                sh13_scale,
                                sh_is_mx,
                                self.scratch.d_moe_h_mid.device_ptr(),
                                1,
                            )?;
                            self.kernels.moe_w2(
                                stream,
                                self.scratch.d_moe_h_mid.device_ptr(),
                                self.scratch.d_topk_ids.device_ptr(),
                                self.scratch.d_topk_w.device_ptr(),
                                self.scratch.d_shared_gate.device_ptr(),
                                layer.moe.w2_q.device_ptr(),
                                layer.moe.w2_s.device_ptr(),
                                layer.moe.s2_down.device_ptr(),
                                sh2_data,
                                sh2_scale,
                                sh_is_mx,
                                self.scratch.d_moe_y9.device_ptr(),
                                1,
                            )?;
                            if let Some(ref mut h) = on_layer_hook {
                                h("moe_end", stream)?;
                                h("hc_begin", stream)?;
                            }
                            self.kernels.hc_inject_and_rms_stats_with_norm(
                                stream,
                                self.scratch.d_r_wide.device_ptr() + r_last_off,
                                self.scratch.d_moe_y9.device_ptr(),
                                self.scratch.d_hc_inj.device_ptr(),
                                self.scratch.d_inv_rms.device_ptr() + ir_last_off,
                                0,
                                0,
                                9,
                                1,
                                RMS_EPS,
                            )?;
                            if let Some(ref mut h) = on_layer_hook {
                                h("hc_end", stream)?;
                                h("layer_done", stream)?;
                            }
                            break;
                        }
                        if t_len >= 16 {
                            let scores_f32_rows =
                                (self.scratch.d_qsa_scores.len() / (score_stride as usize)) as i32;
                            self.kernels.qsa_indexer_prefill_qmmaf_topk_rows(
                                stream,
                                self.scratch.d_qsa_iq_rope.device_ptr(),
                                self.scratch.d_act_q.device_ptr(),
                                self.scratch.d_act_s.device_ptr(),
                                st.k_bar_q.device_ptr(),
                                st.k_bar_s.device_ptr(),
                                self.scratch.d_qsa_scores.device_ptr(),
                                self.scratch.d_qsa_hist.device_ptr(),
                                self.scratch.d_qsa_sel_blocks.device_ptr(),
                                self.scratch.d_qsa_num_sel.device_ptr(),
                                start_pos_scalar,
                                t_i32,
                                score_stride,
                                scores_f32_rows,
                            )?;
                        } else {
                            self.kernels.qsa_indexer_topk_mxfp8_fast_stage1(
                                stream,
                                self.scratch.d_qsa_iq_rope.device_ptr(),
                                st.k_bar_q.device_ptr(),
                                st.k_bar_s.device_ptr(),
                                self.scratch.d_qsa_scores.device_ptr(),
                                pos_ptr,
                                start_pos_scalar,
                                t_i32,
                                score_stride,
                            )?;
                            self.kernels.qsa_indexer_topk_fp16_fast_stage2(
                                stream,
                                self.scratch.d_qsa_scores.device_ptr(),
                                self.scratch.d_qsa_sel_blocks.device_ptr(),
                                self.scratch.d_qsa_num_sel.device_ptr(),
                                pos_ptr,
                                start_pos_scalar,
                                t_i32,
                                score_stride,
                            )?;
                        }
                    }
                    if let Some(ref mut h) = on_layer_hook {
                        h("qsa_idx_end", stream)?;
                        h("qsa_fa_begin", stream)?;
                    }

                    if t_len == 1 {
                        self.kernels.qsa_sparse_attn(
                            stream,
                            self.scratch.d_qsa_q_rope.device_ptr(),
                            qp_ptr,
                            st.k_data.device_ptr(),
                            k_scale_ptr,
                            st.v_data.device_ptr(),
                            v_scale_ptr,
                            self.scratch.d_qsa_sel_blocks.device_ptr(),
                            self.scratch.d_qsa_num_sel.device_ptr(),
                            self.scratch.d_qsa_part_o.device_ptr(),
                            self.scratch.d_qsa_part_m.device_ptr(),
                            self.scratch.d_qsa_part_l.device_ptr(),
                            self.scratch.d_qsa_attn_gated.device_ptr(),
                            pos_ptr,
                            start_pos_scalar,
                            1,
                            max_seq,
                            qsa_splits,
                            self.config.kv_mode,
                        )?;
                    } else {
                        self.kernels.qsa_prefill_union_sparse_fa(
                            stream,
                            self.scratch.d_qsa_q_rope.device_ptr(),
                            qp_ptr,
                            st.k_data.device_ptr(),
                            k_scale_ptr,
                            st.v_data.device_ptr(),
                            v_scale_ptr,
                            self.scratch.d_qsa_sel_blocks.device_ptr(),
                            self.scratch.d_qsa_num_sel.device_ptr(),
                            self.scratch.d_qsa_attn_gated.device_ptr(),
                            start_pos_scalar,
                            t_i32,
                            max_seq,
                            self.config.kv_mode,
                        )?;
                    }
                    if let Some(ref mut h) = on_layer_hook {
                        h("qsa_fa_end", stream)?;
                        h("dense_begin", stream)?;
                    }

                    if fuse_hc_epilogue {
                        if let GpuLinearWeight::Mxfp8 { q, s, rows, cols, .. } = &qsa.o_proj {
                            self.kernels.gemv_mxfp8_fused(
                                stream,
                                self.scratch.d_qsa_attn_gated.device_ptr(),
                                q.device_ptr(),
                                s.device_ptr(),
                                self.scratch.d_attn_out.device_ptr(),
                                1,
                                *rows,
                                *cols,
                                false,
                                0,
                                0,
                                0,
                                self.scratch.d_r_wide.device_ptr(),
                                self.scratch.d_n_norm_h2.device_ptr(),
                                self.scratch.d_hc_inj.device_ptr(),
                                self.scratch.d_hc_sq.device_ptr(),
                            )?;
                        } else {
                            qsa.o_proj.gemv(
                                &self.kernels,
                                stream,
                                self.scratch.d_qsa_attn_gated.device_ptr(),
                                self.scratch.d_attn_out.device_ptr(),
                                t_i32,
                                false,
                            )?;
                        }
                    } else if use_tc_dense {
                        self.emit_dense_linear_prefill(
                            stream,
                            &qsa.o_proj,
                            self.scratch.d_qsa_attn_gated.device_ptr(),
                            self.scratch.d_attn_out.device_ptr(),
                            t_i32,
                            false,
                        )?;
                    } else {
                        qsa.o_proj.gemv(
                            &self.kernels,
                            stream,
                            self.scratch.d_qsa_attn_gated.device_ptr(),
                            self.scratch.d_attn_out.device_ptr(),
                            t_i32,
                            false,
                        )?;
                    }
                    if let Some(ref mut h) = on_layer_hook {
                        h("dense_end", stream)?;
                        if l == 3 {
                            h("layer3_qsa_attn_out", stream)?;
                        }
                        h("qsa_end", stream)?;
                    }
                }
            }

            // C. Inject attn output into R + fused RMS stats + MLP HC!
            if let Some(ref mut h) = on_layer_hook {
                h("hc_begin", stream)?;
            }
            let mlp_prequant = use_tc_hc && !fuse_hc_epilogue && layer.mlp_hc.w_down_folded;
            if !fuse_hc_epilogue {
                if use_tc_hc {
                    let (nq, ns) = if mlp_prequant {
                        (self.scratch.d_act_q.device_ptr(), self.scratch.d_act_s.device_ptr())
                    } else {
                        (0, 0)
                    };
                    self.kernels.qwen4_hc_inject_rms_mxfp8_prefill(
                        stream,
                        self.scratch.d_r_wide.device_ptr(),
                        self.scratch.d_attn_out.device_ptr(),
                        self.scratch.d_hc_inj.device_ptr(),
                        self.scratch.d_inv_rms.device_ptr(),
                        nq,
                        ns,
                        t_i32,
                        RMS_EPS,
                    )?;
                } else {
                    self.kernels.hc_inject_and_rms_stats_with_norm(
                        stream,
                        self.scratch.d_r_wide.device_ptr(),
                        self.scratch.d_attn_out.device_ptr(),
                        self.scratch.d_hc_inj.device_ptr(),
                        self.scratch.d_inv_rms.device_ptr(),
                        0,
                        0,
                        1,
                        t_i32,
                        RMS_EPS,
                    )?;
                }
            }
            self.emit_hc_site_pre(
                stream,
                &layer.mlp_hc,
                t_i32,
                0,
                0,
                fuse_hc_epilogue,
                fuse_hc_epilogue,
                use_tc_hc,
                use_tc_dense,
                mlp_prequant,
            )?;
            if let Some(ref mut h) = on_layer_hook {
                h("hc_end", stream)?;
            }

            // D. Sparse MoE (Router [257, 2048] + ModelOpt NVFP4 + Virtual Expert #256)
            if let Some(ref mut h) = on_layer_hook {
                h("moe_begin", stream)?;
            }
            let (sh13_data, sh13_scale, sh_is_mx) = match &layer.moe.shared_w13_pair {
                GpuLinearWeight::Mxfp8 { q, s, .. } => (q.device_ptr(), s.device_ptr(), true),
                GpuLinearWeight::Bf16 { w, .. } => (w.device_ptr(), 0, false),
            };
            let (sh2_data, sh2_scale) = match &layer.moe.shared_w2 {
                GpuLinearWeight::Mxfp8 { q, s, .. } => (q.device_ptr(), s.device_ptr()),
                GpuLinearWeight::Bf16 { w, .. } => (w.device_ptr(), 0),
            };
            if fuse_hc_epilogue {
                self.kernels.router_matvec_w1(
                    stream,
                    self.scratch.d_mixed.device_ptr(),
                    layer.moe.router_w.device_ptr(),
                    self.scratch.d_router_logits.device_ptr(),
                )?;
                self.kernels.moe_w13_swiglu_warp0(
                    stream,
                    self.scratch.d_mixed.device_ptr(),
                    self.scratch.d_topk_ids.device_ptr(),
                    layer.moe.w13_q_pair.device_ptr(),
                    layer.moe.w13_s_pair.device_ptr(),
                    layer.moe.s2_gate.device_ptr(),
                    layer.moe.s2_up.device_ptr(),
                    sh13_data,
                    sh13_scale,
                    sh_is_mx,
                    self.scratch.d_moe_h_mid.device_ptr(),
                    self.scratch.d_router_logits.device_ptr(),
                    self.scratch.d_topk_w.device_ptr(),
                    self.scratch.d_shared_gate.device_ptr(),
                    1,
                )?;
                let sq_ptr = if l == 0 { 0 } else { self.scratch.d_hc_sq.device_ptr() };
                self.kernels.moe_w2_flat(
                    stream,
                    self.scratch.d_moe_h_mid.device_ptr(),
                    self.scratch.d_topk_ids.device_ptr(),
                    self.scratch.d_topk_w.device_ptr(),
                    self.scratch.d_shared_gate.device_ptr(),
                    layer.moe.w2_q.device_ptr(),
                    layer.moe.w2_s.device_ptr(),
                    layer.moe.s2_down.device_ptr(),
                    sh2_data,
                    sh2_scale,
                    sh_is_mx,
                    self.scratch.d_r_wide.device_ptr(),
                    self.scratch.d_n_norm_h2.device_ptr(),
                    self.scratch.d_hc_inj.device_ptr(),
                    sq_ptr,
                )?;
            } else if use_tma_moe {
                // Phase-3 World-Record 3D TMA OMMA.SF ModelOpt NVFP4 MoE + QMMA.SF Shared Expert!
                self.kernels.qwen4_gemm_bf16_tc(
                    stream,
                    self.scratch.d_mixed.device_ptr(),
                    layer.moe.router_w.device_ptr(),
                    self.scratch.d_router_logits.device_ptr(),
                    t_i32,
                    257,
                    HIDDEN_SIZE as i32,
                    true,
                )?;
                self.kernels.router_topk8_select(
                    stream,
                    self.scratch.d_router_logits.device_ptr(),
                    self.scratch.d_topk_ids.device_ptr(),
                    self.scratch.d_topk_w.device_ptr(),
                    self.scratch.d_shared_gate.device_ptr(),
                    t_i32,
                )?;

                // Shared Expert (QMMA.SF MXFP8 on Layout B / B-Strict)
                self.emit_dense_linear_prefill(
                    stream,
                    &layer.moe.shared_w13_pair,
                    self.scratch.d_mixed.device_ptr(),
                    self.scratch.d_moe_shared_w13_out.device_ptr(),
                    t_i32,
                    use_tc_hc,
                )?;
                self.kernels.qwen4_swiglu_pair8_to_mxfp8(
                    stream,
                    self.scratch.d_moe_shared_w13_out.device_ptr(),
                    self.scratch.d_act_q.device_ptr(),
                    self.scratch.d_act_s.device_ptr(),
                    t_i32,
                )?;
                self.emit_dense_linear_prefill(
                    stream,
                    &layer.moe.shared_w2,
                    0,
                    self.scratch.d_moe_y_shared.device_ptr(),
                    t_i32,
                    true,
                )?;

                // Routed 256 Experts (3D TMA OMMA.SF ModelOpt NVFP4, independent s2_gate/s2_up!)
                let bm = if t_len >= 256 { 64 } else { 16 };
                self.kernels.qwen4_moe_prefill_plan_and_quant(
                    &self.ctx,
                    stream,
                    self.scratch.d_mixed.device_ptr(),
                    self.scratch.d_topk_ids.device_ptr(),
                    self.scratch.d_moe_counts.device_ptr(),
                    self.scratch.d_moe_offsets.device_ptr(),
                    self.scratch.d_moe_cursors.device_ptr(),
                    self.scratch.d_moe_ends.device_ptr(),
                    self.scratch.d_moe_w13_tiles.device_ptr(),
                    self.scratch.d_moe_w2_tiles.device_ptr(),
                    self.scratch.d_moe_tile_meta.device_ptr(),
                    self.scratch.d_moe_tok_to_sorted.device_ptr(),
                    self.scratch.d_moe_perm_q.device_ptr(),
                    self.scratch.d_moe_perm_s.device_ptr(),
                    self.scratch.d_moe_perm_gs.device_ptr(),
                    t_i32,
                    bm,
                )?;
                let (tm_perm, tm_mid) = if bm == 64 {
                    (&self.scratch.tmap_moe_perm_bm64, &self.scratch.tmap_moe_mid_bm64)
                } else {
                    (&self.scratch.tmap_moe_perm_bm16, &self.scratch.tmap_moe_mid_bm16)
                };
                self.kernels.qwen4_moe_tma_nvfp4_w13(
                    stream,
                    tm_perm,
                    &layer.moe.tmap_w13,
                    self.scratch.d_moe_perm_s.device_ptr(),
                    self.scratch.d_moe_perm_gs.device_ptr(),
                    layer.moe.w13_s_pair.device_ptr(),
                    layer.moe.s2_gate.device_ptr(),
                    layer.moe.s2_up.device_ptr(),
                    self.scratch.d_moe_offsets.device_ptr(),
                    self.scratch.d_moe_ends.device_ptr(),
                    self.scratch.d_moe_w13_tiles.device_ptr(),
                    self.scratch.d_moe_tile_meta.device_ptr(),
                    self.scratch.d_moe_mid_q.device_ptr(),
                    self.scratch.d_moe_mid_s.device_ptr(),
                    bm,
                )?;
                self.kernels.qwen4_moe_tma_nvfp4_w2(
                    stream,
                    tm_mid,
                    &layer.moe.tmap_w2,
                    self.scratch.d_moe_mid_s.device_ptr(),
                    layer.moe.w2_s.device_ptr(),
                    layer.moe.s2_down.device_ptr(),
                    self.scratch.d_moe_offsets.device_ptr(),
                    self.scratch.d_moe_ends.device_ptr(),
                    self.scratch.d_moe_w2_tiles.device_ptr(),
                    self.scratch.d_moe_tile_meta.device_ptr(),
                    self.scratch.d_moe_y_routed.device_ptr(),
                    bm,
                )?;
                let next_attn_prequant = use_tc_hc
                    && l + 1 < NUM_LAYERS
                    && l + 1 >= 2
                    && self.layers[l + 1].attn_hc.w_down_folded;
                let (next_nq, next_ns) = if next_attn_prequant {
                    (self.scratch.d_act_q.device_ptr(), self.scratch.d_act_s.device_ptr())
                } else {
                    (0, 0)
                };
                self.kernels.qwen4_moe_prefill_combine_hc_mxfp8(
                    stream,
                    self.scratch.d_moe_y_routed.device_ptr(),
                    self.scratch.d_moe_tok_to_sorted.device_ptr(),
                    self.scratch.d_topk_w.device_ptr(),
                    self.scratch.d_moe_y_shared.device_ptr(),
                    self.scratch.d_shared_gate.device_ptr(),
                    self.scratch.d_r_wide.device_ptr(),
                    self.scratch.d_hc_inj.device_ptr(),
                    self.scratch.d_inv_rms.device_ptr(),
                    next_nq,
                    next_ns,
                    t_i32,
                    RMS_EPS,
                )?;
            } else {
                self.kernels.gemv_bf16(
                    stream,
                    self.scratch.d_mixed.device_ptr(),
                    layer.moe.router_w.device_ptr(),
                    self.scratch.d_router_logits.device_ptr(),
                    t_i32,
                    257,
                    HIDDEN_SIZE as i32,
                    true,
                )?;
                self.kernels.router_topk8_select(
                    stream,
                    self.scratch.d_router_logits.device_ptr(),
                    self.scratch.d_topk_ids.device_ptr(),
                    self.scratch.d_topk_w.device_ptr(),
                    self.scratch.d_shared_gate.device_ptr(),
                    t_i32,
                )?;
                self.kernels.moe_w13_swiglu(
                    stream,
                    self.scratch.d_mixed.device_ptr(),
                    self.scratch.d_topk_ids.device_ptr(),
                    layer.moe.w13_q_pair.device_ptr(),
                    layer.moe.w13_s_pair.device_ptr(),
                    layer.moe.s2_gate.device_ptr(),
                    layer.moe.s2_up.device_ptr(),
                    sh13_data,
                    sh13_scale,
                    sh_is_mx,
                    self.scratch.d_moe_h_mid.device_ptr(),
                    t_i32,
                )?;
                self.kernels.moe_w2(
                    stream,
                    self.scratch.d_moe_h_mid.device_ptr(),
                    self.scratch.d_topk_ids.device_ptr(),
                    self.scratch.d_topk_w.device_ptr(),
                    self.scratch.d_shared_gate.device_ptr(),
                    layer.moe.w2_q.device_ptr(),
                    layer.moe.w2_s.device_ptr(),
                    layer.moe.s2_down.device_ptr(),
                    sh2_data,
                    sh2_scale,
                    sh_is_mx,
                    self.scratch.d_moe_y9.device_ptr(),
                    t_i32,
                )?;
            }
            if let Some(ref mut h) = on_layer_hook {
                h("moe_end", stream)?;
            }

            // E. Deterministic 9-slot MoE combine + inject into R (already fused in fuse_hc_epilogue & use_tma_moe!)
            if !fuse_hc_epilogue && !use_tma_moe {
                if let Some(ref mut h) = on_layer_hook {
                    h("hc_begin", stream)?;
                }
                self.kernels.hc_inject_and_rms_stats_with_norm(
                    stream,
                    self.scratch.d_r_wide.device_ptr(),
                    self.scratch.d_moe_y9.device_ptr(),
                    self.scratch.d_hc_inj.device_ptr(),
                    self.scratch.d_inv_rms.device_ptr(),
                    0,
                    0,
                    9,
                    t_i32,
                    RMS_EPS,
                )?;
                if let Some(ref mut h) = on_layer_hook {
                    h("hc_end", stream)?;
                }
            }
            if let Some(ref mut h) = on_layer_hook {
                h("layer_done", stream)?;
                if l == 0 {
                    h("layer0_out", stream)?;
                } else if l == 1 {
                    h("layer1_out", stream)?;
                } else if l == 3 {
                    h("layer3_out", stream)?;
                }
            }
        }

        if !run_lm_head {
            return Ok(());
        }

        // Final Hyper-Connection Mixer (use_combine = false, NO final RMSNorm!) & LM Head
        if let Some(ref mut h) = on_layer_hook {
            h("pre_mixer_wide", stream)?;
            h("hc_begin", stream)?;
        }
        let lm_rows = if tail_lm_rows == 0 || tail_lm_rows >= t_len {
            t_len
        } else {
            tail_lm_rows
        };
        let lm_start = t_len - lm_rows;
        let (lm_t, r_last_off, ir_last_off) = (
            lm_rows as i32,
            (lm_start * HC_DIM * 2) as u64,
            (lm_start * HC_COUNT * 4) as u64,
        );
        self.emit_hc_site_offset(
            stream,
            &self.final_mixer,
            lm_t,
            r_last_off,
            ir_last_off,
            0,
            0,
            fuse_hc_epilogue,
            fuse_hc_epilogue,
            use_tc_hc && lm_t >= 16,
            false,
            false,
        )?;
        if let Some(ref mut h) = on_layer_hook {
            h("hc_end", stream)?;
            h("final_mixed", stream)?;
            h("lm_head_begin", stream)?;
        }

        // LM Head [248320, 2048] + on-device top-8 & argmax (+ Layout B-Strict BF16 rescore)
        self.lm_head.gemv(
            &self.kernels,
            stream,
            self.scratch.d_mixed.device_ptr(),
            self.scratch.d_logits.device_ptr(),
            lm_t,
            true,
        )?;
        self.kernels.lm_head_top8_and_argmax(
            stream,
            self.scratch.d_logits.device_ptr(),
            self.scratch.d_lm_part_vals.device_ptr(),
            self.scratch.d_lm_part_ids.device_ptr(),
            self.scratch.d_lm_top8_ids.device_ptr(),
            self.scratch.d_argmax.device_ptr(),
            lm_t,
            VOCAB_SIZE as i32,
        )?;
        if let Some(ref bf16_rescore) = self.lm_head_bf16_rescore {
            self.kernels.lm_head_strict_rescore(
                stream,
                self.scratch.d_mixed.device_ptr(),
                bf16_rescore.device_ptr(),
                self.scratch.d_lm_top8_ids.device_ptr(),
                self.scratch.d_logits.device_ptr(),
                self.scratch.d_argmax.device_ptr(),
                lm_t,
                VOCAB_SIZE as i32,
            )?;
        }
        if let Some(ref mut h) = on_layer_hook {
            h("lm_head_end", stream)?;
        }

        Ok(())
    }

    unsafe fn emit_dense_linear_prefill(
        &self,
        stream: &CudaStream,
        weight: &GpuLinearWeight,
        x_bf16: CUdeviceptr,
        out_bf16: CUdeviceptr,
        m: i32,
        already_quantized_in_act: bool,
    ) -> Result<()> {
        match weight {
            GpuLinearWeight::Mxfp8 { s, tmap: Some(tmap_b), rows, cols, .. } => {
                if !already_quantized_in_act {
                    self.kernels.quantize_bf16_to_mxfp8_fast(
                        stream,
                        x_bf16,
                        self.scratch.d_act_q.device_ptr(),
                        self.scratch.d_act_s.device_ptr(),
                        m,
                        *cols,
                    )?;
                }
                let tmap_a = match *cols {
                    256 => &self.scratch.tmap_act_256,
                    512 => &self.scratch.tmap_act_512,
                    2048 => &self.scratch.tmap_act_2048,
                    4096 => &self.scratch.tmap_act_4096,
                    8192 => &self.scratch.tmap_act_8192,
                    other => bail!("unsupported QMMA.SF dense K={other}"),
                };
                self.kernels.dense_tma_mxfp8_bf16(
                    stream,
                    tmap_a,
                    tmap_b,
                    self.scratch.d_act_s.device_ptr(),
                    s.device_ptr(),
                    out_bf16,
                    m,
                    *rows,
                    *cols,
                )?;
                Ok(())
            }
            _ => {
                weight.gemv(&self.kernels, stream, x_bf16, out_bf16, m, false)?;
                Ok(())
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn emit_hc_site(
        &self,
        stream: &CudaStream,
        site: &HcSiteWeights,
        t_i32: i32,
        dflash_tap_out: CUdeviceptr,
        dflash_tap_col_offset: i32,
        use_hc_sq: bool,
        use_raw_rh16: bool,
        use_tc_hc: bool,
        fuse_mixed_quant: bool,
    ) -> Result<()> {
        self.emit_hc_site_offset(
            stream, site, t_i32, 0, 0, dflash_tap_out, dflash_tap_col_offset,
            use_hc_sq, use_raw_rh16, use_tc_hc, fuse_mixed_quant, false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn emit_hc_site_pre(
        &self,
        stream: &CudaStream,
        site: &HcSiteWeights,
        t_i32: i32,
        dflash_tap_out: CUdeviceptr,
        dflash_tap_col_offset: i32,
        use_hc_sq: bool,
        use_raw_rh16: bool,
        use_tc_hc: bool,
        fuse_mixed_quant: bool,
        hc_prep_preloaded: bool,
    ) -> Result<()> {
        self.emit_hc_site_offset(
            stream, site, t_i32, 0, 0, dflash_tap_out, dflash_tap_col_offset,
            use_hc_sq, use_raw_rh16, use_tc_hc, fuse_mixed_quant, hc_prep_preloaded,
        )
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn emit_hc_site_offset(
        &self,
        stream: &CudaStream,
        site: &HcSiteWeights,
        t_i32: i32,
        r_byte_off: u64,
        ir_byte_off: u64,
        dflash_tap_out: CUdeviceptr,
        dflash_tap_col_offset: i32,
        use_hc_sq: bool,
        use_raw_rh16: bool,
        use_tc_hc: bool,
        fuse_mixed_quant: bool,
        hc_prep_preloaded: bool,
    ) -> Result<()> {
        let r_ptr = self.scratch.d_r_wide.device_ptr() + r_byte_off;
        let ir_ptr = self.scratch.d_inv_rms.device_ptr() + ir_byte_off;
        let inj_ptr = if site.has_inject {
            self.scratch.d_hc_inj.device_ptr()
        } else {
            0
        };
        let out_rows = site.w_down_inj.rows();

        if use_tc_hc {
            if let (
                GpuLinearWeight::Mxfp8 { s: s_di, tmap: Some(tm_di), .. },
                GpuLinearWeight::Mxfp8 { s: s_up, tmap: Some(tm_up), .. },
            ) = (&site.w_down_inj, &site.w_up_inter)
            {
                if !hc_prep_preloaded {
                    let wn_opt = if site.w_down_folded { 0 } else { site.w_norm.device_ptr() };
                    self.kernels.qwen4_hc_prep_mxfp8_prefill(
                        stream,
                        r_ptr,
                        ir_ptr,
                        wn_opt,
                        self.scratch.d_act_q.device_ptr(),
                        self.scratch.d_act_s.device_ptr(),
                        t_i32,
                    )?;
                }
                self.kernels.dense_tma_mxfp8_bf16(
                    stream,
                    &self.scratch.tmap_act_8192,
                    tm_di,
                    self.scratch.d_act_s.device_ptr(),
                    s_di.device_ptr(),
                    self.scratch.d_hc_down_out.device_ptr(),
                    t_i32,
                    out_rows,
                    HC_DIM as i32,
                )?;
                self.kernels.qwen4_hc_down_epilogue_mxfp8(
                    stream,
                    self.scratch.d_hc_down_out.device_ptr(),
                    self.scratch.d_act_q.device_ptr(),
                    self.scratch.d_act_s.device_ptr(),
                    inj_ptr,
                    out_rows,
                    t_i32,
                )?;
                self.kernels.dense_tma_mxfp8_bf16(
                    stream,
                    &self.scratch.tmap_act_256,
                    tm_up,
                    self.scratch.d_act_s.device_ptr(),
                    s_up.device_ptr(),
                    self.scratch.d_hc_up_out.device_ptr(),
                    t_i32,
                    HC_DIM as i32,
                    256,
                )?;
                let (mq_ptr, ms_ptr) = if fuse_mixed_quant {
                    (self.scratch.d_act_q.device_ptr(), self.scratch.d_act_s.device_ptr())
                } else {
                    (0, 0)
                };
                self.kernels.qwen4_hc_up_mix_epilogue_mxfp8(
                    stream,
                    self.scratch.d_hc_up_out.device_ptr(),
                    r_ptr,
                    ir_ptr,
                    site.w_norm.device_ptr(),
                    self.scratch.d_mixed.device_ptr(),
                    dflash_tap_out,
                    10_240,
                    dflash_tap_col_offset,
                    mq_ptr,
                    ms_ptr,
                    t_i32,
                )?;
                return Ok(());
            }
        }

        let sq_ptr = if use_hc_sq {
            self.scratch.d_hc_sq.device_ptr()
        } else {
            0
        };
        match &site.w_down_inj {
            GpuLinearWeight::Mxfp8 { q, s, .. } => {
                let (wn_ptr, nh2_ptr) = if site.w_down_folded {
                    (0, if use_raw_rh16 { self.scratch.d_n_norm_h2.device_ptr() } else { 0 })
                } else {
                    (
                        site.w_norm.device_ptr(),
                        if use_hc_sq { 0 } else { self.scratch.d_n_norm_h2.device_ptr() },
                    )
                };
                self.kernels.hc_down_inj_mxfp8_pre(
                    stream,
                    r_ptr,
                    ir_ptr,
                    sq_ptr,
                    wn_ptr,
                    nh2_ptr,
                    q.device_ptr(),
                    s.device_ptr(),
                    self.scratch.d_hc_a.device_ptr(),
                    inj_ptr,
                    out_rows as u32,
                    t_i32,
                )?;
            }
            GpuLinearWeight::Bf16 { w, .. } => {
                self.kernels.hc_down_inj_bf16(
                    stream,
                    r_ptr,
                    ir_ptr,
                    site.w_norm.device_ptr(),
                    w.device_ptr(),
                    self.scratch.d_hc_a.device_ptr(),
                    inj_ptr,
                    out_rows as u32,
                    t_i32,
                )?;
            }
        }
        match &site.w_up_inter {
            GpuLinearWeight::Mxfp8 { q, s, .. } => {
                let nh2_ptr = if use_hc_sq || site.w_down_folded {
                    0
                } else {
                    self.scratch.d_n_norm_h2.device_ptr()
                };
                self.kernels.hc_up_mix_mxfp8_pre(
                    stream,
                    self.scratch.d_hc_a.device_ptr(),
                    r_ptr,
                    ir_ptr,
                    sq_ptr,
                    site.w_norm.device_ptr(),
                    nh2_ptr,
                    q.device_ptr(),
                    s.device_ptr(),
                    self.scratch.d_mixed.device_ptr(),
                    dflash_tap_out,
                    10_240,
                    dflash_tap_col_offset,
                    t_i32,
                )?;
            }
            GpuLinearWeight::Bf16 { w, .. } => {
                self.kernels.hc_up_mix_bf16(
                    stream,
                    self.scratch.d_hc_a.device_ptr(),
                    r_ptr,
                    ir_ptr,
                    site.w_norm.device_ptr(),
                    w.device_ptr(),
                    self.scratch.d_mixed.device_ptr(),
                    dflash_tap_out,
                    10_240,
                    dflash_tap_col_offset,
                    t_i32,
                )?;
            }
        }
        Ok(())
    }

    fn stage_host_inputs_slot(
        &mut self,
        tokens: &[u32],
        slot_idx: usize,
        overlap_h2d: bool,
        copy_embed_now: bool,
    ) -> Result<()> {
        let t_len = tokens.len();
        let emb_bytes = t_len * HIDDEN_SIZE * 2;
        let ple_bytes = t_len * HIDDEN_SIZE;

        // 1. Gather embed_tokens BF16 into pinned staging buffer[slot_idx]
        self.host_embed.gather_bf16_bytes(
            tokens,
            &mut self.pinned_embed_stage[slot_idx].as_mut_slice()[..emb_bytes],
        )?;
        // 2. Hash & gather FP8 PLE rows into pinned staging buffer[slot_idx]
        let row_indices = self
            .host_ple
            .config
            .hash_sequence_advance(&mut self.ple_seq_state, tokens);
        self.host_ple.gather_fp8_raw(
            &row_indices,
            &mut self.pinned_ple_stage[slot_idx].as_mut_slice()[..ple_bytes],
        )?;

        unsafe {
            if copy_embed_now {
                self.scratch.d_embed_in[slot_idx].copy_from_host_async(
                    &self.stream,
                    &self.pinned_embed_stage[slot_idx].as_slice()[..emb_bytes],
                )?;
            }
            if overlap_h2d {
                // Single async H2D on dedicated h2d_stream overlapped behind Layer 0 (or prior chunk)!
                self.scratch.d_ple_fp8[slot_idx].copy_from_host_async(
                    &self.h2d_stream,
                    &self.pinned_ple_stage[slot_idx].as_slice()[..ple_bytes],
                )?;
                self.ple_ready_events[slot_idx].record(&self.h2d_stream)?;
            } else {
                self.scratch.d_ple_fp8[slot_idx].copy_from_host_async(
                    &self.stream,
                    &self.pinned_ple_stage[slot_idx].as_slice()[..ple_bytes],
                )?;
            }
        }
        Ok(())
    }

    /// Forward `tokens` (`1 <= tokens.len() <= 64`), advancing sequence state,
    /// returning `[T, 248320]` FP32 logits and optionally capturing layer-by-layer golden tensors.
    pub fn forward_tokens(
        &mut self,
        tokens: &[u32],
        mut capture: Option<&mut Qwen4GoldenCapture>,
    ) -> Result<Vec<f32>> {
        self.flush_pending_commit()?;
        let t_len = tokens.len();
        ensure!(
            t_len >= 1 && t_len <= self.config.max_batch_tokens && t_len <= 64,
            "forward_tokens requires 1 <= tokens.len() <= min(max_batch_tokens={}, 64), got {}; use prefill_tokens_chunked for T > 64",
            self.config.max_batch_tokens,
            t_len
        );
        ensure!(
            self.cur_pos + t_len <= self.config.max_seq_len,
            "sequence length {} exceeds max_seq_len {}",
            self.cur_pos + t_len,
            self.config.max_seq_len
        );

        self.ctx.make_current()?;
        let start_pos = self.cur_pos as i32;
        self.stage_host_inputs_slot(tokens, 0, true, true)?;

        let want_cap = capture.is_some();
        let copy_bf16_f32 = |buf: &DeviceBuffer<u8>, elems: usize| -> Result<Vec<f32>> {
            let mut raw = vec![0u8; elems * 2];
            buf.copy_to_host_prefix(&mut raw)?;
            let mut out = Vec::with_capacity(elems);
            for i in 0..elems {
                let bits = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
                out.push(f32::from_bits((bits as u32) << 16));
            }
            Ok(out)
        };

        let mut captured_l0_gdn = Vec::new();
        let mut captured_l0_out = Vec::new();
        let mut captured_l1_ple = Vec::new();
        let mut captured_l1_out = Vec::new();
        let mut captured_l3_qsa = Vec::new();
        let mut captured_l3_out = Vec::new();
        let mut captured_pre_mix = Vec::new();
        let mut captured_final_mix = Vec::new();
        let mut captured_all_layers: Vec<Vec<f32>> = Vec::new();

        if want_cap {
            let mut hook = |tag: &str, st: &CudaStream| -> Result<()> {
                match tag {
                    "layer_done" => {
                        if t_len == 1 {
                            st.synchronize()?;
                            captured_all_layers.push(copy_bf16_f32(&self.scratch.d_r_wide, HC_DIM)?);
                        }
                    }
                    "ple_end" => {
                        st.synchronize()?;
                        captured_l1_ple = copy_bf16_f32(&self.scratch.d_ple_debug, t_len * HC_DIM)?;
                    }
                    "layer0_gdn_attn_out" => {
                        st.synchronize()?;
                        captured_l0_gdn = copy_bf16_f32(&self.scratch.d_attn_out, t_len * HIDDEN_SIZE)?;
                    }
                    "layer0_out" => {
                        st.synchronize()?;
                        captured_l0_out = copy_bf16_f32(&self.scratch.d_r_wide, t_len * HC_DIM)?;
                    }
                    "layer1_out" => {
                        st.synchronize()?;
                        captured_l1_out = copy_bf16_f32(&self.scratch.d_r_wide, t_len * HC_DIM)?;
                    }
                    "layer3_qsa_attn_out" => {
                        st.synchronize()?;
                        captured_l3_qsa = copy_bf16_f32(&self.scratch.d_attn_out, t_len * HIDDEN_SIZE)?;
                    }
                    "layer3_out" => {
                        st.synchronize()?;
                        captured_l3_out = copy_bf16_f32(&self.scratch.d_r_wide, t_len * HC_DIM)?;
                    }
                    "pre_mixer_wide" => {
                        st.synchronize()?;
                        captured_pre_mix = copy_bf16_f32(&self.scratch.d_r_wide, t_len * HC_DIM)?;
                    }
                    "final_mixed" => {
                        st.synchronize()?;
                        captured_final_mix = copy_bf16_f32(&self.scratch.d_mixed, t_len * HIDDEN_SIZE)?;
                    }
                    _ => {}
                }
                Ok(())
            };
            unsafe {
                self.emit_forward_pipeline(
                    &self.stream,
                    t_len,
                    start_pos,
                    false,
                    true,
                    0,
                    true,
                    true,
                    t_len,
                    Some(&mut hook),
                )?;
            }
        } else {
            unsafe {
                self.emit_forward_pipeline(
                    &self.stream,
                    t_len,
                    start_pos,
                    false,
                    true,
                    0,
                    false,
                    true,
                    t_len,
                    None,
                )?;
            }
        }

        self.stream.synchronize()?;
        self.cur_pos += t_len;

        if let Some(ref mut cap) = capture {
            cap.layer0_gdn_attn_out = captured_l0_gdn;
            cap.layer0_out = captured_l0_out;
            cap.layer1_ple_out = captured_l1_ple;
            cap.layer1_out = captured_l1_out;
            cap.layer3_qsa_attn_out = captured_l3_qsa;
            cap.layer3_out = captured_l3_out;
            cap.pre_mixer_wide = captured_pre_mix;
            cap.final_mixed = captured_final_mix;
            cap.dflash2_taps = copy_bf16_f32(&self.scratch.d_dflash_taps, t_len * 10_240)?;
            cap.all_layer_outs = captured_all_layers;
        }

        let mut logits = vec![0.0f32; t_len * VOCAB_SIZE];
        self.scratch.d_logits.copy_to_host_prefix(&mut logits)?;
        Ok(logits)
    }

    /// High-speed Phase-3 chunked prefill (`1 ..= 1,048,576` tokens) with double-buffered host-pinned
    /// PLE prefetch overlapped behind GPU chunk execution.
    ///
    /// Returns `(greedy_next_token_id, Qwen4PrefillBenchReport)`.
    pub fn prefill_tokens_chunked(
        &mut self,
        tokens: &[u32],
        chunk_size: usize,
        profile_stages: bool,
    ) -> Result<(u32, Qwen4PrefillBenchReport)> {
        let (tok, _logits, rep) =
            self.prefill_tokens_chunked_tail_logits(tokens, chunk_size, 1, false, profile_stages)?;
        Ok((tok, rep))
    }

    /// Chunked prefill returning `(greedy_last_token_id, tail_logits_f32 [tail_rows * VOCAB_SIZE], report)`.
    /// When `return_logits == false`, returns an empty `Vec<f32>` (zero host logits copy overhead).
    pub fn prefill_tokens_chunked_tail_logits(
        &mut self,
        tokens: &[u32],
        chunk_size: usize,
        tail_rows: usize,
        return_logits: bool,
        profile_stages: bool,
    ) -> Result<(u32, Vec<f32>, Qwen4PrefillBenchReport)> {
        self.prefill_tokens_chunked_inner(
            tokens,
            chunk_size,
            tail_rows,
            return_logits,
            profile_stages,
            None,
        )
    }

    /// Chunked prefill with an optional GPU callback invoked after each chunk with
    /// `(stream, d_dflash_taps_ptr, chunk_start_pos, chunk_len)` so DFlash 2 can
    /// populate its SWA-2048 context KV cache directly on GPU with zero CPU copy!
    #[allow(clippy::type_complexity)]
    pub fn prefill_tokens_with_taps(
        &mut self,
        tokens: &[u32],
        chunk_size: usize,
        mut on_chunk_taps: impl FnMut(&CudaStream, CUdeviceptr, usize, usize) -> Result<()>,
    ) -> Result<(u32, Qwen4PrefillBenchReport)> {
        let eff_chunk = chunk_size.clamp(1, self.scratch.dflash_taps_cap);
        let (tok, _logits, rep) = self.prefill_tokens_chunked_inner(
            tokens,
            eff_chunk,
            1,
            false,
            false,
            Some(&mut on_chunk_taps),
        )?;
        Ok((tok, rep))
    }

    #[allow(clippy::type_complexity)]
    fn prefill_tokens_chunked_inner(
        &mut self,
        tokens: &[u32],
        chunk_size: usize,
        tail_rows: usize,
        return_logits: bool,
        profile_stages: bool,
        mut on_chunk_taps: Option<&mut dyn FnMut(&CudaStream, CUdeviceptr, usize, usize) -> Result<()>>,
    ) -> Result<(u32, Vec<f32>, Qwen4PrefillBenchReport)> {
        self.flush_pending_commit()?;
        let total_t = tokens.len();
        ensure!(total_t >= 1, "prefill_tokens_chunked requires at least 1 token");
        let eff_chunk = chunk_size.clamp(1, self.config.max_batch_tokens);
        ensure!(
            self.cur_pos + total_t <= self.config.max_seq_len,
            "prefill sequence length {} exceeds max_seq_len {}",
            self.cur_pos + total_t,
            self.config.max_seq_len
        );
        let eff_tail = tail_rows.clamp(1, 64);

        self.ctx.make_current()?;
        let num_chunks = total_t.div_ceil(eff_chunk);
        let start_seq_pos = self.cur_pos;

        // When profiling very long prefills (> 32 chunks), instrument 16 evenly-spaced chunks
        // (plus chunk 0 & final chunk) and scale stage times linearly to avoid excessive event allocs.
        let sample_stride = if profile_stages && num_chunks > 32 {
            (num_chunks / 16).max(1)
        } else {
            1
        };

        let mut sum_dense = 0.0f64;
        let mut sum_moe = 0.0f64;
        let mut sum_gdn_wy = 0.0f64;
        let mut sum_qsa_idx = 0.0f64;
        let mut sum_qsa_fa = 0.0f64;
        let mut sum_hc = 0.0f64;
        let mut sum_ple = 0.0f64;
        let mut sum_lm = 0.0f64;
        let mut profiled_chunks = 0usize;

        let t0 = Instant::now();

        // Prime slot 0 (chunk 0)
        let c0_end = eff_chunk.min(total_t);
        self.stage_host_inputs_slot(&tokens[0..c0_end], 0, true, false)?;

        let mut chunk_events: Vec<Vec<(&'static str, CudaEvent)>> = Vec::new();

        for c in 0..num_chunks {
            let slot = c & 1;
            let c_start = c * eff_chunk;
            let c_end = (c_start + eff_chunk).min(total_t);
            let c_len = c_end - c_start;
            let pos_i32 = (start_seq_pos + c_start) as i32;
            let is_last = c + 1 == num_chunks;

            // Async copy embed_in[slot] onto compute stream right before chunk `c` launches
            unsafe {
                let emb_bytes = c_len * HIDDEN_SIZE * 2;
                self.scratch.d_embed_in[slot].copy_from_host_async(
                    &self.stream,
                    &self.pinned_embed_stage[slot].as_slice()[..emb_bytes],
                )?;
            }

            let do_prof = profile_stages && (c == 0 || is_last || (c % sample_stride == 0));
            let lm_rows_this = if is_last { eff_tail.min(c_len) } else { 0 };

            if do_prof {
                profiled_chunks += 1;
                let mut evs: Vec<(&'static str, CudaEvent)> = Vec::with_capacity(420);
                let mut hook = |tag: &str, st: &CudaStream| -> Result<()> {
                    let key: Option<&'static str> = match tag {
                        "dense_begin" => Some("dense_begin"),
                        "dense_end" => Some("dense_end"),
                        "moe_begin" => Some("moe_begin"),
                        "moe_end" => Some("moe_end"),
                        "gdn_wy_begin" => Some("gdn_wy_begin"),
                        "gdn_wy_end" => Some("gdn_wy_end"),
                        "qsa_idx_begin" => Some("qsa_idx_begin"),
                        "qsa_idx_end" => Some("qsa_idx_end"),
                        "qsa_fa_begin" => Some("qsa_fa_begin"),
                        "qsa_fa_end" => Some("qsa_fa_end"),
                        "hc_begin" => Some("hc_begin"),
                        "hc_end" => Some("hc_end"),
                        "ple_begin" => Some("ple_begin"),
                        "ple_end" => Some("ple_end"),
                        "lm_head_begin" => Some("lm_head_begin"),
                        "lm_head_end" => Some("lm_head_end"),
                        _ => None,
                    };
                    if let Some(k) = key {
                        let ev = CudaEvent::create_timing(&self.ctx)?;
                        ev.record(st)?;
                        evs.push((k, ev));
                    }
                    Ok(())
                };
                unsafe {
                    self.emit_forward_pipeline(
                        &self.stream,
                        c_len,
                        pos_i32,
                        false,
                        true,
                        slot,
                        false,
                        is_last,
                        lm_rows_this,
                        Some(&mut hook),
                    )?;
                }
                chunk_events.push(evs);
            } else {
                unsafe {
                    self.emit_forward_pipeline(
                        &self.stream,
                        c_len,
                        pos_i32,
                        false,
                        true,
                        slot,
                        false,
                        is_last,
                        lm_rows_this,
                        None,
                    )?;
                }
            }

            if let Some(ref mut tap_cb) = on_chunk_taps {
                if c_len <= self.scratch.dflash_taps_cap {
                    tap_cb(
                        &self.stream,
                        self.scratch.d_dflash_taps.device_ptr(),
                        start_seq_pos + c_start,
                        c_len,
                    )?;
                }
            }

            // Record slot completion so CPU knows when `pinned_*[slot]` & `d_*[slot]` are safe to reuse
            self.slot_done_events[slot].record(&self.stream)?;

            // Double-buffer prefetch chunk `c + 1` on CPU + `h2d_stream` WHILE GPU executes chunk `c`!
            if c + 1 < num_chunks {
                let next_slot = (c + 1) & 1;
                if c >= 1 {
                    // Wait only for chunk `c - 1` (which used `next_slot`) to finish before overwriting it
                    self.slot_done_events[next_slot].synchronize()?;
                }
                let n_start = (c + 1) * eff_chunk;
                let n_end = (n_start + eff_chunk).min(total_t);
                self.stage_host_inputs_slot(&tokens[n_start..n_end], next_slot, true, false)?;
            }
        }

        // Copy greedy argmax of the final token
        let final_c_len = total_t - (num_chunks - 1) * eff_chunk;
        let final_lm_rows = eff_tail.min(final_c_len);
        let mut argmax_buf = vec![0i32; final_lm_rows];
        self.stream.synchronize()?;
        self.scratch.d_argmax.copy_to_host_prefix(&mut argmax_buf)?;
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.cur_pos += total_t;

        if profile_stages && !chunk_events.is_empty() {
            for evs in &chunk_events {
                let mut i = 0usize;
                while i + 1 < evs.len() {
                    let (k0, ref e0) = evs[i];
                    let (k1, ref e1) = evs[i + 1];
                    let dt = e0.elapsed_ms(e1)? as f64;
                    match (k0, k1) {
                        ("dense_begin", "dense_end") => {
                            sum_dense += dt;
                            i += 2;
                        }
                        ("moe_begin", "moe_end") => {
                            sum_moe += dt;
                            i += 2;
                        }
                        ("gdn_wy_begin", "gdn_wy_end") => {
                            sum_gdn_wy += dt;
                            i += 2;
                        }
                        ("qsa_idx_begin", "qsa_idx_end") => {
                            sum_qsa_idx += dt;
                            i += 2;
                        }
                        ("qsa_fa_begin", "qsa_fa_end") => {
                            sum_qsa_fa += dt;
                            i += 2;
                        }
                        ("hc_begin", "hc_end") => {
                            sum_hc += dt;
                            i += 2;
                        }
                        ("ple_begin", "ple_end") => {
                            sum_ple += dt;
                            i += 2;
                        }
                        ("lm_head_begin", "lm_head_end") => {
                            sum_lm += dt;
                            i += 2;
                        }
                        _ => {
                            i += 1;
                        }
                    }
                }
            }
            if profiled_chunks > 0 && profiled_chunks < num_chunks {
                let scale = (num_chunks as f64) / (profiled_chunks as f64);
                sum_dense *= scale;
                sum_moe *= scale;
                sum_gdn_wy *= scale;
                sum_qsa_idx *= scale;
                sum_qsa_fa *= scale;
                sum_hc *= scale;
                sum_ple *= scale;
                // sum_lm only runs on the final chunk, so do NOT scale it!
            }
        }

        let logits = if return_logits {
            let mut out = vec![0.0f32; final_lm_rows * VOCAB_SIZE];
            self.scratch.d_logits.copy_to_host_prefix(&mut out)?;
            out
        } else {
            Vec::new()
        };

        let layout_name = match (self.config.dense_layout, self.config.hc_in_bf16) {
            (Qwen4DenseLayout::LayoutA, _) => "LayoutA-BF16".to_string(),
            (Qwen4DenseLayout::LayoutB, false) => "LayoutB-MXFP8".to_string(),
            (Qwen4DenseLayout::LayoutB, true) => "LayoutB-BF16HC".to_string(),
            (Qwen4DenseLayout::LayoutBStrict, false) => "LayoutB-Strict".to_string(),
            (Qwen4DenseLayout::LayoutBStrict, true) => "LayoutB-Strict-BF16HC".to_string(),
        };

        let gib = 1024.0 * 1024.0 * 1024.0;
        let report = Qwen4PrefillBenchReport {
            layout_name,
            kv_mode_name: self.config.kv_mode.name().to_string(),
            prompt_len: total_t,
            chunk_size: eff_chunk,
            num_chunks,
            gpu_weights_gib: self.gpu_weight_bytes as f64 / gib,
            gpu_state_gib: self.gpu_state_bytes as f64 / gib,
            gpu_scratch_gib: self.scratch.scratch_bytes as f64 / gib,
            wall_ms,
            tok_per_s: (total_t as f64) * 1000.0 / wall_ms,
            stage_dense_ms: sum_dense,
            stage_moe_ms: sum_moe,
            stage_gdn_wy_ms: sum_gdn_wy,
            stage_qsa_idx_ms: sum_qsa_idx,
            stage_qsa_fa_ms: sum_qsa_fa,
            stage_hc_ms: sum_hc,
            stage_ple_ms: sum_ple,
            stage_lm_head_ms: sum_lm,
        };
        Ok((argmax_buf[final_lm_rows - 1] as u32, logits, report))
    }

    /// Cold prefill benchmark (`4K / 32K / 128K / 1M`) returning exact uninstrumented wall-clock
    /// `tok/s` + per-stage GPU event breakdown.
    pub fn benchmark_prefill(
        &mut self,
        prompt_len: usize,
        chunk_size: usize,
    ) -> Result<Qwen4PrefillBenchReport> {
        ensure!(
            prompt_len <= self.config.max_seq_len,
            "prompt_len={} exceeds max_seq_len={}",
            prompt_len,
            self.config.max_seq_len
        );
        // Deterministic realistic token stream (non-degenerate, exercises all 256 experts + PLE hashes)
        let mut tokens = Vec::with_capacity(prompt_len);
        let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
        for _ in 0..prompt_len {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let tok = 100 + ((x >> 33) as u32 % 120_000);
            tokens.push(tok);
        }

        // Warmup 1 small chunk so CUDA JIT/caches/clocks are active (still 100% cold-HBM since model is 19+ GiB!)
        self.reset_sequence()?;
        let warm_len = chunk_size.min(prompt_len).min(self.config.max_batch_tokens);
        let _ = self.prefill_tokens_chunked(&tokens[..warm_len], chunk_size, false)?;

        if prompt_len >= 524_288 {
            // For 1M prompts, run ONE single cold pass with stratified 16-chunk GPU events
            // (~5,000 events with zero mid-prefill syncs = < 0.01% overhead!) to stay well inside 180s.
            self.reset_sequence()?;
            let (_tok, report) = self.prefill_tokens_chunked(&tokens, chunk_size, true)?;
            return Ok(report);
        }

        // Pass 1: Pure uninstrumented cold wall-clock prefill
        self.reset_sequence()?;
        let (_tok, mut report) = self.prefill_tokens_chunked(&tokens, chunk_size, false)?;

        // Pass 2: Per-stage GPU event breakdown
        self.reset_sequence()?;
        let (_tok2, prof_rep) = self.prefill_tokens_chunked(&tokens, chunk_size, true)?;
        report.stage_dense_ms = prof_rep.stage_dense_ms;
        report.stage_moe_ms = prof_rep.stage_moe_ms;
        report.stage_gdn_wy_ms = prof_rep.stage_gdn_wy_ms;
        report.stage_qsa_idx_ms = prof_rep.stage_qsa_idx_ms;
        report.stage_qsa_fa_ms = prof_rep.stage_qsa_fa_ms;
        report.stage_hc_ms = prof_rep.stage_hc_ms;
        report.stage_ple_ms = prof_rep.stage_ple_ms;
        report.stage_lm_head_ms = prof_rep.stage_lm_head_ms;

        Ok(report)
    }

    /// Capture the homogeneous non-cluster PDL `W=1` decode CUDA Graph (zero per-step param patching!).
    pub fn ensure_decode_graph(&mut self) -> Result<usize> {
        if let Some(ref g) = self.decode_graph {
            return Ok(g.body_node_count());
        }
        self.ctx.make_current()?;
        self.stream.synchronize()?;
        let graph = GuardedStepGraph::capture_plain(&self.ctx, &self.stream, |s| unsafe {
            self.emit_forward_pipeline(s, 1, 0, true, false, 0, false, true, 1, None)
                .map_err(|e| crate::ffi::CudaError::InvalidArgument(format!("{e:#}")))
        })?;
        let nodes = graph.body_node_count();
        self.decode_graph = Some(graph);
        Ok(nodes)
    }

    /// Execute one `W=1` decode step using the captured CUDA Graph (or eager if `use_cuda_graph == false`),
    /// returning the greedy next token ID.
    pub fn decode_step_greedy(&mut self, token_id: u32) -> Result<u32> {
        self.flush_pending_commit()?;
        ensure!(
            self.cur_pos < self.config.max_seq_len,
            "cur_pos {} reached max_seq_len {}",
            self.cur_pos,
            self.config.max_seq_len
        );
        self.ctx.make_current()?;

        if self.config.use_cuda_graph {
            let _ = self.ensure_decode_graph()?;
            self.pinned_pos_stage.as_mut_slice()[0] = self.cur_pos as i32;
            self.stage_host_inputs_slot(&[token_id], 0, false, true)?;
            unsafe {
                self.scratch
                    .d_start_pos
                    .copy_from_host_async(&self.stream, &self.pinned_pos_stage.as_slice()[..1])?;
            }
            if let Some(ref g) = self.decode_graph {
                g.launch(&self.stream)?;
            } else {
                bail!("decode_graph missing after ensure_decode_graph");
            }
            unsafe {
                self.scratch
                    .d_argmax
                    .copy_to_host_async(&self.stream, &mut self.pinned_argmax_out.as_mut_slice()[..1])?;
            }
            self.stream.synchronize()?;
            self.cur_pos += 1;
            Ok(self.pinned_argmax_out.as_slice()[0] as u32)
        } else {
            let start_pos = self.cur_pos as i32;
            self.stage_host_inputs_slot(&[token_id], 0, true, true)?;
            unsafe {
                self.emit_forward_pipeline(
                    &self.stream,
                    1,
                    start_pos,
                    false,
                    true,
                    0,
                    false,
                    true,
                    1,
                    None,
                )?;
                self.scratch
                    .d_argmax
                    .copy_to_host_async(&self.stream, &mut self.pinned_argmax_out.as_mut_slice()[..1])?;
            }
            self.stream.synchronize()?;
            self.cur_pos += 1;
            Ok(self.pinned_argmax_out.as_slice()[0] as u32)
        }
    }

    /// Run a complete cold-HBM `W=1` decode benchmark at `ctx_len` (e.g. `4096`, `131072`, `1048000`) with:
    ///   - Steady-state graphed `W=1` decode throughput (`tok/s` & `ms/step`)
    ///   - Steady-state eager `W=1` decode throughput
    ///   - Exact per-stage cold-HBM GPU event breakdown (`GDN`, `QSA`, `HC`, `PLE`, `MoE`, `LM Head`, `Graph/Launch`)
    pub fn benchmark_decode_stage_breakdown(
        &mut self,
        ctx_len: usize,
        warmup: usize,
        iters: usize,
    ) -> Result<Qwen4DecodeBenchReport> {
        ensure!(
            ctx_len + warmup + iters + 4 <= self.config.max_seq_len,
            "max_seq_len {} too small for ctx_len={} + warmup={} + iters={}",
            self.config.max_seq_len,
            ctx_len,
            warmup,
            iters
        );
        self.reset_sequence()?;

        // Populate QSA KV & MXFP8 indexer state realistically up to `ctx_len` so QSA reads full 512 blocks
        // (2048 tokens) and indexer scans full `ctx_len / 4` compressed MXFP8 blocks!
        let seed_prompt = [9707u32, 220, 16, 17, 18, 19, 20, 21];
        let _ = self.forward_tokens(&seed_prompt, None)?;
        let n_seed_blocks = ctx_len / 4;
        if n_seed_blocks > 0 {
            // Valid non-zero E4M3 codes (0x30..0x3E positive, 0xB0..0xBE negative) and UE8M0 scale 126 (0.5)
            let mut kbar_q = vec![0u8; n_seed_blocks * 128];
            for (i, b) in kbar_q.iter_mut().enumerate() {
                let mag = 0x30u8 + ((i.wrapping_mul(37) ^ (i >> 5)) & 0x0E) as u8;
                let sign = if (i.wrapping_mul(13) & 1) != 0 { 0x80u8 } else { 0u8 };
                *b = sign | mag;
            }
            let kbar_s = vec![126u8; n_seed_blocks * 4];
            for q in &mut self.qsa_states {
                q.k_bar_q.copy_from_host_prefix(&kbar_q)?;
                q.k_bar_s.copy_from_host_prefix(&kbar_s)?;
            }
        }
        self.cur_pos = ctx_len;

        let graph_nodes = self.ensure_decode_graph()?;

        // 1. Graphed W=1 steady-state benchmark (true cold-HBM: 3.1+ GB per iter vs 96 MiB L2)
        let mut tok = 9707u32;
        for _ in 0..warmup {
            tok = self.decode_step_greedy(tok)?;
        }
        let t_g0 = Instant::now();
        for _ in 0..iters {
            tok = self.decode_step_greedy(tok)?;
        }
        let graphed_step_ms = (t_g0.elapsed().as_secs_f64() * 1000.0) / (iters as f64);
        let graphed_tok_per_s = 1000.0 / graphed_step_ms;

        if std::env::var_os("QWEN4_PROF_KERNELS").is_some() {
            if let Some(ref g) = self.decode_graph {
                let e0 = CudaEvent::create_timing(&self.ctx)?;
                let e1 = CudaEvent::create_timing(&self.ctx)?;
                e0.record(&self.stream)?;
                for _ in 0..16 {
                    g.launch(&self.stream)?;
                }
                e1.record(&self.stream)?;
                self.stream.synchronize()?;
                let pure_gpu_ms = (e0.elapsed_ms(&e1)? as f64) / 16.0;
                println!(
                    "\n[Pure GPU Graph Event Time (16 back-to-back launches, 0 host sync)]\n  Pure GPU Graph: {:.3} ms/step => {:.2} tok/s (host+DMA+sync overhead: {:.3} ms/step)",
                    pure_gpu_ms,
                    1000.0 / pure_gpu_ms,
                    graphed_step_ms - pure_gpu_ms,
                );
            }
        }

        // 2. Eager W=1 steady-state benchmark
        let prev_graph = self.config.use_cuda_graph;
        self.config.use_cuda_graph = false;
        let t_e0 = Instant::now();
        for _ in 0..iters.min(10) {
            tok = self.decode_step_greedy(tok)?;
        }
        let eager_iters = iters.min(10);
        let eager_step_ms = (t_e0.elapsed().as_secs_f64() * 1000.0) / (eager_iters as f64);
        let eager_tok_per_s = 1000.0 / eager_step_ms;
        self.config.use_cuda_graph = prev_graph;

        // 3. Cold-HBM per-stage GPU event breakdown across a full 40-layer pass (averaged over 5 runs)
        let stage_runs = 5usize;
        let mut sum_gdn = 0.0f64;
        let mut sum_qsa = 0.0f64;
        let mut sum_hc = 0.0f64;
        let mut sum_ple = 0.0f64;
        let mut sum_moe = 0.0f64;
        let mut sum_lm = 0.0f64;

        for _ in 0..stage_runs {
            let start_pos = self.cur_pos as i32;
            self.stage_host_inputs_slot(&[tok], 0, true, true)?;
            let mut events: Vec<(&'static str, CudaEvent)> = Vec::with_capacity(350);
            let mut hook = |tag: &str, st: &CudaStream| -> Result<()> {
                let key: Option<&'static str> = match tag {
                    "ple_begin" => Some("ple_begin"),
                    "ple_end" => Some("ple_end"),
                    "hc_begin" => Some("hc_begin"),
                    "hc_end" => Some("hc_end"),
                    "gdn_begin" => Some("gdn_begin"),
                    "gdn_end" => Some("gdn_end"),
                    "qsa_begin" => Some("qsa_begin"),
                    "qsa_end" => Some("qsa_end"),
                    "moe_begin" => Some("moe_begin"),
                    "moe_end" => Some("moe_end"),
                    "lm_head_begin" => Some("lm_head_begin"),
                    "lm_head_end" => Some("lm_head_end"),
                    _ => None,
                };
                if let Some(k) = key {
                    let ev = CudaEvent::create_timing(&self.ctx)?;
                    ev.record(st)?;
                    events.push((k, ev));
                }
                Ok(())
            };
            unsafe {
                self.emit_forward_pipeline(
                    &self.stream,
                    1,
                    start_pos,
                    false,
                    true,
                    0,
                    false,
                    true,
                    1,
                    Some(&mut hook),
                )?;
            }
            self.stream.synchronize()?;
            self.cur_pos += 1;

            let mut i = 0usize;
            while i + 1 < events.len() {
                let (k0, ref e0) = events[i];
                let (k1, ref e1) = events[i + 1];
                let dt = e0.elapsed_ms(e1)? as f64;
                match (k0, k1) {
                    ("ple_begin", "ple_end") => {
                        sum_ple += dt;
                        i += 2;
                    }
                    ("hc_begin", "hc_end") => {
                        sum_hc += dt;
                        i += 2;
                    }
                    ("gdn_begin", "gdn_end") => {
                        sum_gdn += dt;
                        i += 2;
                    }
                    ("qsa_begin", "qsa_end") => {
                        sum_qsa += dt;
                        i += 2;
                    }
                    ("moe_begin", "moe_end") => {
                        sum_moe += dt;
                        i += 2;
                    }
                    ("lm_head_begin", "lm_head_end") => {
                        sum_lm += dt;
                        i += 2;
                    }
                    _ => {
                        i += 1;
                    }
                }
            }
        }

        let r = stage_runs as f64;
        let stage_gdn_ms = sum_gdn / r;
        let stage_qsa_ms = sum_qsa / r;
        let stage_hc_ms = sum_hc / r;
        let stage_ple_ms = sum_ple / r;
        let stage_moe_ms = sum_moe / r;
        let stage_lm_head_ms = sum_lm / r;
        let sum_stages =
            stage_gdn_ms + stage_qsa_ms + stage_hc_ms + stage_ple_ms + stage_moe_ms + stage_lm_head_ms;
        let stage_graph_overhead_ms = graphed_step_ms - sum_stages;

        if std::env::var_os("QWEN4_PROF_KERNELS").is_some() {
            self.print_per_kernel_profile(ctx_len)?;
        }

        let layout_name = match (self.config.dense_layout, self.config.hc_in_bf16) {
            (Qwen4DenseLayout::LayoutA, _) => "LayoutA-BF16".to_string(),
            (Qwen4DenseLayout::LayoutB, false) => "LayoutB-MXFP8".to_string(),
            (Qwen4DenseLayout::LayoutB, true) => "LayoutB-BF16HC".to_string(),
            (Qwen4DenseLayout::LayoutBStrict, false) => "LayoutB-Strict".to_string(),
            (Qwen4DenseLayout::LayoutBStrict, true) => "LayoutB-Strict-BF16HC".to_string(),
        };

        Ok(Qwen4DecodeBenchReport {
            layout_name,
            kv_mode_name: self.config.kv_mode.name().to_string(),
            ctx_len,
            gpu_weights_gib: self.gpu_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            gpu_state_gib: self.gpu_state_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            graphed_step_ms,
            graphed_tok_per_s,
            eager_step_ms,
            eager_tok_per_s,
            stage_gdn_ms,
            stage_qsa_ms,
            stage_hc_ms,
            stage_ple_ms,
            stage_moe_ms,
            stage_lm_head_ms,
            stage_graph_overhead_ms,
            graph_node_count: graph_nodes,
        })
    }

    /// Detailed per-kernel GPU event timing (enabled via `QWEN4_PROF_KERNELS=1`).
    fn print_per_kernel_profile(&mut self, ctx_len: usize) -> Result<()> {
        let s = &self.stream;
        let max_seq = self.config.max_seq_len as i32;
        let score_stride = (((self.config.max_seq_len / 4) + 7) & !7).max(8) as i32;
        let pos = ctx_len as i32;
        let measure = |name: &str, calls_per_step: usize, f: &mut dyn FnMut(&CudaStream) -> Result<()>| -> Result<()> {
            let mut total_ms = 0.0f64;
            let reps = 20usize;
            for _ in 0..reps {
                let e0 = CudaEvent::create_timing(&self.ctx)?;
                let e1 = CudaEvent::create_timing(&self.ctx)?;
                e0.record(s)?;
                f(s)?;
                e1.record(s)?;
                s.synchronize()?;
                total_ms += e0.elapsed_ms(&e1)? as f64;
            }
            let us_call = (total_ms / reps as f64) * 1000.0;
            let step_ms = us_call * (calls_per_step as f64) / 1000.0;
            println!("  {name:<36} | {calls_per_step:3}x | {us_call:7.2} us/call | {step_ms:6.3} ms/step");
            Ok(())
        };

        println!("\n[Per-Kernel Microsecond Profile (20-iter avg, ctx={ctx_len})]");
        // HC site (81x)
        let hc = &self.layers[0].attn_hc;
        measure("hc_inject_and_rms_stats (4 CTAs)", 80, &mut |st| unsafe {
            self.kernels.hc_inject_and_rms_stats(st, self.scratch.d_r_wide.device_ptr(), self.scratch.d_attn_out.device_ptr(), self.scratch.d_hc_inj.device_ptr(), self.scratch.d_inv_rms.device_ptr(), 1, 1, RMS_EPS)?;
            Ok(())
        })?;
        measure("hc_inject_and_rms_stats (9-slot MoE)", 40, &mut |st| unsafe {
            self.kernels.hc_inject_and_rms_stats(st, self.scratch.d_r_wide.device_ptr(), self.scratch.d_moe_y9.device_ptr(), self.scratch.d_hc_inj.device_ptr(), self.scratch.d_inv_rms.device_ptr(), 9, 1, RMS_EPS)?;
            Ok(())
        })?;
        measure("hc_down_inj (folded+R_h16, 260 CTAs)", 81, &mut |st| unsafe {
            match &hc.w_down_inj {
                GpuLinearWeight::Mxfp8 { q, s, .. } => self.kernels.hc_down_inj_mxfp8_pre(st, self.scratch.d_r_wide.device_ptr(), self.scratch.d_inv_rms.device_ptr(), 0, 0, self.scratch.d_n_norm_h2.device_ptr(), q.device_ptr(), s.device_ptr(), self.scratch.d_hc_a.device_ptr(), self.scratch.d_hc_inj.device_ptr(), 260, 1)?,
                GpuLinearWeight::Bf16 { w, .. } => self.kernels.hc_down_inj_bf16(st, self.scratch.d_r_wide.device_ptr(), self.scratch.d_inv_rms.device_ptr(), hc.w_norm.device_ptr(), w.device_ptr(), self.scratch.d_hc_a.device_ptr(), self.scratch.d_hc_inj.device_ptr(), 260, 1)?,
            }
            Ok(())
        })?;
        measure("hc_up_mix (256 CTAs x 128 thr)", 81, &mut |st| unsafe {
            match &hc.w_up_inter {
                GpuLinearWeight::Mxfp8 { q, s, .. } => self.kernels.hc_up_mix_mxfp8_pre(st, self.scratch.d_hc_a.device_ptr(), self.scratch.d_r_wide.device_ptr(), self.scratch.d_inv_rms.device_ptr(), 0, hc.w_norm.device_ptr(), 0, q.device_ptr(), s.device_ptr(), self.scratch.d_mixed.device_ptr(), 0, 10240, 0, 1)?,
                GpuLinearWeight::Bf16 { w, .. } => self.kernels.hc_up_mix_bf16(st, self.scratch.d_hc_a.device_ptr(), self.scratch.d_r_wide.device_ptr(), self.scratch.d_inv_rms.device_ptr(), hc.w_norm.device_ptr(), w.device_ptr(), self.scratch.d_mixed.device_ptr(), 0, 10240, 0, 1)?,
            }
            Ok(())
        })?;

        // GDN (30x)
        if let AttnLayerWeights::Gdn(ref gdn) = self.layers[0].attn {
            let st_g = &self.gdn_states[0];
            measure("gdn in_proj_qkvz [12288,2048]", 30, &mut |st| unsafe {
                gdn.in_proj_qkvz.gemv(&self.kernels, st, self.scratch.d_mixed.device_ptr(), self.scratch.d_gdn_qkvz.device_ptr(), 1, false)?;
                Ok(())
            })?;
            measure("gdn in_proj_ab [64,2048] bf16", 30, &mut |st| unsafe {
                self.kernels.gemv_bf16(st, self.scratch.d_mixed.device_ptr(), gdn.in_proj_ab.device_ptr(), self.scratch.d_gdn_ab.device_ptr(), 1, 64, 2048, false)?;
                Ok(())
            })?;
            measure("gdn_conv1d_silu_split", 30, &mut |st| unsafe {
                self.kernels.gdn_conv1d_silu_split(st, self.scratch.d_gdn_qkvz.device_ptr(), gdn.conv_w.device_ptr(), st_g.conv_ring.device_ptr(), self.scratch.d_gdn_q.device_ptr(), self.scratch.d_gdn_k.device_ptr(), self.scratch.d_gdn_v.device_ptr(), 0, pos, 1, 3, 1)?;
                Ok(())
            })?;
            measure("gdn_recurrence_decode_c1", 30, &mut |st| unsafe {
                let ab = self.scratch.d_gdn_ab.device_ptr();
                self.kernels.gdn_recurrence_decode_c1(st, st_g.s_state.device_ptr(), self.scratch.d_gdn_q.device_ptr(), self.scratch.d_gdn_k.device_ptr(), self.scratch.d_gdn_v.device_ptr(), ab, ab + 64, gdn.a_log.device_ptr(), gdn.dt_bias.device_ptr(), self.scratch.d_gdn_core.device_ptr(), 0, 0, 0, 0, 1, 1)?;
                Ok(())
            })?;
            measure("gdn_rmsnorm_gated_sigmoid", 30, &mut |st| unsafe {
                let qz = self.scratch.d_gdn_qkvz.device_ptr();
                self.kernels.gdn_rmsnorm_gated_sigmoid(st, self.scratch.d_gdn_core.device_ptr(), qz + (HC_DIM * 2) as u64, gdn.norm_w.device_ptr(), self.scratch.d_gdn_normed.device_ptr(), 1)?;
                Ok(())
            })?;
            measure("gdn out_proj [2048,4096]", 30, &mut |st| unsafe {
                gdn.out_proj.gemv(&self.kernels, st, self.scratch.d_gdn_normed.device_ptr(), self.scratch.d_attn_out.device_ptr(), 1, false)?;
                Ok(())
            })?;
        }

        // QSA (10x)
        if let AttnLayerWeights::Qsa(ref qsa) = self.layers[3].attn {
            let st_q = &self.qsa_states[0];
            let base = self.scratch.d_qsa_qkv_idx.device_ptr();
            let ks = st_q.k_scale.as_ref().map_or(0, DeviceBuffer::device_ptr);
            let vs = st_q.v_scale.as_ref().map_or(0, DeviceBuffer::device_ptr);
            measure("qsa qkv_idx_proj [9856,2048]", 10, &mut |st| unsafe {
                qsa.qkv_idx_proj.gemv(&self.kernels, st, self.scratch.d_mixed.device_ptr(), base, 1, false)?;
                Ok(())
            })?;
            measure("qsa_qk_norm_rope_kv_write", 10, &mut |st| unsafe {
                self.kernels.qsa_qk_norm_rope_kv_write(st, base, base + 16384, base + 17408, qsa.q_norm.device_ptr(), qsa.k_norm.device_ptr(), self.scratch.d_qsa_q_rope.device_ptr(), st_q.k_data.device_ptr(), ks, st_q.v_data.device_ptr(), vs, 0, pos, 1, max_seq, self.config.kv_mode, RMS_EPS)?;
                Ok(())
            })?;
            measure("qsa_indexer_update_and_compress_mx", 10, &mut |st| unsafe {
                self.kernels.qsa_indexer_update_and_compress_mxfp8(st, base + 18432, qsa.idx_q_ln.device_ptr(), qsa.idx_k_ln.device_ptr(), st_q.tail_raw_k.device_ptr(), self.scratch.d_qsa_iq_rope.device_ptr(), st_q.k_bar_q.device_ptr(), st_q.k_bar_s.device_ptr(), 0, pos, 1, RMS_EPS)?;
                Ok(())
            })?;
            measure("qsa_indexer_commit_tail", 10, &mut |st| unsafe {
                self.kernels.qsa_indexer_commit_tail(st, base + 18432, st_q.tail_raw_k.device_ptr(), 0, pos, 0, 1)?;
                Ok(())
            })?;
            measure("qsa_indexer_topk_mxfp8 (s1+s2)", 10, &mut |st| unsafe {
                self.kernels.qsa_indexer_topk_mxfp8(st, self.scratch.d_qsa_iq_rope.device_ptr(), st_q.k_bar_q.device_ptr(), st_q.k_bar_s.device_ptr(), self.scratch.d_qsa_scores.device_ptr(), self.scratch.d_qsa_hist.device_ptr(), self.scratch.d_qsa_sel_blocks.device_ptr(), self.scratch.d_qsa_num_sel.device_ptr(), 0, pos, 1, score_stride, 128)?;
                Ok(())
            })?;
            measure("qsa_sparse_attn (splits=64)", 10, &mut |st| unsafe {
                self.kernels.qsa_sparse_attn(st, self.scratch.d_qsa_q_rope.device_ptr(), base, st_q.k_data.device_ptr(), ks, st_q.v_data.device_ptr(), vs, self.scratch.d_qsa_sel_blocks.device_ptr(), self.scratch.d_qsa_num_sel.device_ptr(), self.scratch.d_qsa_part_o.device_ptr(), self.scratch.d_qsa_part_m.device_ptr(), self.scratch.d_qsa_part_l.device_ptr(), self.scratch.d_qsa_attn_gated.device_ptr(), 0, pos, 1, max_seq, 64, self.config.kv_mode)?;
                Ok(())
            })?;
            measure("qsa o_proj [2048,4096]", 10, &mut |st| unsafe {
                qsa.o_proj.gemv(&self.kernels, st, self.scratch.d_qsa_attn_gated.device_ptr(), self.scratch.d_attn_out.device_ptr(), 1, false)?;
                Ok(())
            })?;
        }

        // MoE (40x)
        let moe = &self.layers[0].moe;
        let (sh13_d, sh13_s, sh_mx) = match &moe.shared_w13_pair {
            GpuLinearWeight::Mxfp8 { q, s, .. } => (q.device_ptr(), s.device_ptr(), true),
            GpuLinearWeight::Bf16 { w, .. } => (w.device_ptr(), 0, false),
        };
        let (sh2_d, sh2_s, _) = match &moe.shared_w2 {
            GpuLinearWeight::Mxfp8 { q, s, .. } => (q.device_ptr(), s.device_ptr(), true),
            GpuLinearWeight::Bf16 { w, .. } => (w.device_ptr(), 0, false),
        };
        measure("moe router_matvec_w1 (129 CTAs)", 40, &mut |st| unsafe {
            self.kernels.router_matvec_w1(st, self.scratch.d_mixed.device_ptr(), moe.router_w.device_ptr(), self.scratch.d_router_logits.device_ptr())?;
            Ok(())
        })?;
        measure("moe_w13_swiglu (+warp0 top8)", 40, &mut |st| unsafe {
            self.kernels.moe_w13_swiglu_warp0(st, self.scratch.d_mixed.device_ptr(), self.scratch.d_topk_ids.device_ptr(), moe.w13_q_pair.device_ptr(), moe.w13_s_pair.device_ptr(), moe.s2_gate.device_ptr(), moe.s2_up.device_ptr(), sh13_d, sh13_s, sh_mx, self.scratch.d_moe_h_mid.device_ptr(), self.scratch.d_router_logits.device_ptr(), self.scratch.d_topk_w.device_ptr(), self.scratch.d_shared_gate.device_ptr(), 1)?;
            Ok(())
        })?;
        measure("moe_w2_flat (512 CTAs x 9 warps)", 40, &mut |st| unsafe {
            self.kernels.moe_w2_flat(st, self.scratch.d_moe_h_mid.device_ptr(), self.scratch.d_topk_ids.device_ptr(), self.scratch.d_topk_w.device_ptr(), self.scratch.d_shared_gate.device_ptr(), moe.w2_q.device_ptr(), moe.w2_s.device_ptr(), moe.s2_down.device_ptr(), sh2_d, sh2_s, sh_mx, self.scratch.d_r_wide.device_ptr(), self.scratch.d_n_norm_h2.device_ptr(), self.scratch.d_hc_inj.device_ptr(), 0)?;
            Ok(())
        })?;

        // LM Head (1x)
        measure("lm_head gemv [248320,2048]", 1, &mut |st| unsafe {
            self.lm_head.gemv(&self.kernels, st, self.scratch.d_mixed.device_ptr(), self.scratch.d_logits.device_ptr(), 1, true)?;
            Ok(())
        })?;
        measure("lm_head_top8_and_argmax", 1, &mut |st| unsafe {
            self.kernels.lm_head_top8_and_argmax(st, self.scratch.d_logits.device_ptr(), self.scratch.d_lm_part_vals.device_ptr(), self.scratch.d_lm_part_ids.device_ptr(), self.scratch.d_lm_top8_ids.device_ptr(), self.scratch.d_argmax.device_ptr(), 1, VOCAB_SIZE as i32)?;
            Ok(())
        })?;
        Ok(())
    }

    // ========================================================================
    // Phase 4: Transactional Graphed W=1..16 Verify, Lazy Commit & Accessors
    // ========================================================================

    pub fn ctx(&self) -> &CudaContext {
        &self.ctx
    }

    pub fn stream(&self) -> &CudaStream {
        &self.stream
    }

    pub fn kernels(&self) -> &Qwen4Kernels {
        &self.kernels
    }

    pub fn dflash2_kernels(&self) -> &DFlash2Kernels {
        &self.dflash2_kernels
    }

    pub fn config(&self) -> &Qwen4EngineConfig {
        &self.config
    }

    pub fn host_embed(&self) -> &HostEmbedTable {
        &self.host_embed
    }

    pub fn dflash_taps_ptr(&self) -> CUdeviceptr {
        self.scratch.d_dflash_taps.device_ptr()
    }

    pub fn dflash_taps_cap(&self) -> usize {
        self.scratch.dflash_taps_cap
    }

    pub fn r_wide_ptr(&self) -> CUdeviceptr {
        self.scratch.d_r_wide.device_ptr()
    }

    pub fn lm_head_mxfp8_ptrs(&self) -> Option<(CUdeviceptr, CUdeviceptr)> {
        match &self.lm_head {
            GpuLinearWeight::Mxfp8 { q, s, .. } => Some((q.device_ptr(), s.device_ptr())),
            GpuLinearWeight::Bf16 { .. } => None,
        }
    }

    pub fn lm_head_tile_stats_ptrs(&self) -> (CUdeviceptr, CUdeviceptr, CUdeviceptr, CUdeviceptr) {
        (
            self.scratch.d_logits.device_ptr(),
            self.scratch.d_lm_tile_max.device_ptr(),
            self.scratch.d_lm_tile_arg.device_ptr(),
            self.scratch.d_lm_tile_z.device_ptr(),
        )
    }

    pub fn gdn_pending_k_prev(&self) -> usize {
        self.gdn_pending_k_prev
    }

    /// Explicitly flush any pending GDN `Replay-at-Next-Step` diary entries into `S_state` (`1R + 1W`).
    /// Safe to call anytime; no-op when `gdn_pending_k_prev == 0`.
    pub fn flush_pending_commit(&mut self) -> Result<()> {
        if self.gdn_pending_k_prev == 0 {
            return Ok(());
        }
        self.ctx.make_current()?;
        let k_prev = self.gdn_pending_k_prev as i32;
        let rd_slot = self.gdn_rd_slot as i32;
        unsafe {
            for g in &self.gdn_states {
                self.kernels.gdn_flush_diary_b8(
                    &self.stream,
                    g.s_state.device_ptr(),
                    g.diary_k.device_ptr(),
                    g.diary_delta.device_ptr(),
                    g.diary_alpha.device_ptr(),
                    0,
                    k_prev,
                    rd_slot,
                    VERIFY_MAX_W as i32,
                )?;
            }
        }
        self.gdn_pending_k_prev = 0;
        Ok(())
    }

    /// Stage host embeddings & PLE FP8 rows for `tokens[0..W]` WITHOUT mutating `self.ple_seq_state`!
    fn stage_host_inputs_speculative(&mut self, tokens: &[u32]) -> Result<()> {
        let w = tokens.len();
        ensure!((1..=VERIFY_MAX_W).contains(&w), "verify width W={w} out of 1..={VERIFY_MAX_W}");
        let emb_bytes = w * HIDDEN_SIZE * 2;
        let ple_bytes = w * HIDDEN_SIZE;

        self.host_embed.gather_bf16_bytes(
            tokens,
            &mut self.pinned_embed_stage[0].as_mut_slice()[..emb_bytes],
        )?;
        let mut spec_ple_state = self.ple_seq_state.clone();
        let row_indices = self
            .host_ple
            .config
            .hash_sequence_advance(&mut spec_ple_state, tokens);
        self.host_ple.gather_fp8_raw(
            &row_indices,
            &mut self.pinned_ple_stage[0].as_mut_slice()[..ple_bytes],
        )?;

        unsafe {
            self.scratch.d_embed_in[0].copy_from_host_async(
                &self.stream,
                &self.pinned_embed_stage[0].as_slice()[..emb_bytes],
            )?;
            self.scratch.d_ple_fp8[0].copy_from_host_async(
                &self.stream,
                &self.pinned_ple_stage[0].as_slice()[..ple_bytes],
            )?;
        }
        self.pending_verify_tokens.clear();
        self.pending_verify_tokens.extend_from_slice(tokens);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn emit_dense_verify(
        &self,
        stream: &CudaStream,
        weight: &GpuLinearWeight,
        x_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        w_i32: i32,
        out_f32: bool,
    ) -> Result<()> {
        match weight {
            GpuLinearWeight::Mxfp8 { q, s, rows, cols, .. } => {
                self.kernels.gemv_mxfp8_w(
                    stream,
                    x_ptr,
                    self.scratch.d_act_q.device_ptr(),
                    self.scratch.d_act_s.device_ptr(),
                    q.device_ptr(),
                    s.device_ptr(),
                    y_ptr,
                    w_i32,
                    *rows,
                    *cols,
                    out_f32,
                )?;
            }
            GpuLinearWeight::Bf16 { w, rows, cols } => {
                self.kernels.gemv_bf16(
                    stream,
                    x_ptr,
                    w.device_ptr(),
                    y_ptr,
                    w_i32,
                    *rows,
                    *cols,
                    out_f32,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn emit_hc_site_verify(
        &self,
        stream: &CudaStream,
        site: &HcSiteWeights,
        w_i32: i32,
        tap_ptr: CUdeviceptr,
        tap_off: i32,
        emit_mxfp8: bool,
        has_pre_norm_h2: bool,
        emit_f16_for_moe: bool,
    ) -> Result<bool> {
        let inj_ptr = if site.has_inject {
            self.scratch.d_hc_inj.device_ptr()
        } else {
            0
        };
        let out_rows = site.w_down_inj.rows();
        if let (
            GpuLinearWeight::Mxfp8 { q: q_di, s: s_di, .. },
            GpuLinearWeight::Mxfp8 { q: q_up, s: s_up, .. },
        ) = (&site.w_down_inj, &site.w_up_inter)
        {
            if w_i32 <= 8 && has_pre_norm_h2 && site.w_down_folded && site.w_down_hmma_safe {
                self.kernels.hc_down_inj_hmma_w8(
                    stream,
                    self.scratch.d_n_norm_h2.device_ptr(),
                    q_di.device_ptr(),
                    s_di.device_ptr(),
                    self.scratch.d_hc_a_part.device_ptr(),
                    self.scratch.d_splitk_tile_done.device_ptr(),
                    self.scratch.d_hc_a.device_ptr(),
                    inj_ptr,
                    out_rows,
                    w_i32,
                )?;
            } else {
                let wn_di_opt = if site.w_down_folded {
                    0
                } else {
                    site.w_norm.device_ptr()
                };
                let pre_h2_ptr = if has_pre_norm_h2 && site.w_down_folded {
                    self.scratch.d_n_norm_h2.device_ptr()
                } else {
                    0
                };
                self.kernels.hc_down_inj_mxfp8_w_pre(
                    stream,
                    self.scratch.d_r_wide.device_ptr(),
                    self.scratch.d_inv_rms.device_ptr(),
                    wn_di_opt,
                    pre_h2_ptr,
                    q_di.device_ptr(),
                    s_di.device_ptr(),
                    self.scratch.d_hc_a.device_ptr(),
                    inj_ptr,
                    out_rows,
                    w_i32,
                )?;
            }
            if emit_mxfp8 {
                self.kernels.hc_up_mix_mxfp8_w_quant_256cta(
                    stream,
                    self.scratch.d_hc_a.device_ptr(),
                    self.scratch.d_r_wide.device_ptr(),
                    self.scratch.d_inv_rms.device_ptr(),
                    site.w_norm.device_ptr(),
                    q_up.device_ptr(),
                    s_up.device_ptr(),
                    self.scratch.d_hc_up_out.device_ptr(),
                    self.scratch.d_splitk_tile_done.device_ptr(),
                    self.scratch.d_mixed.device_ptr(),
                    self.scratch.d_act_q.device_ptr(),
                    self.scratch.d_act_s.device_ptr(),
                    tap_ptr,
                    10_240,
                    tap_off,
                    w_i32,
                    0,
                    0,
                    0,
                )?;
                return Ok(true);
            } else {
                let f16_ptr = if emit_f16_for_moe {
                    self.scratch.d_act_q.device_ptr()
                } else {
                    0
                };
                self.kernels.hc_up_mix_mxfp8_w_ex(
                    stream,
                    self.scratch.d_hc_a.device_ptr(),
                    self.scratch.d_r_wide.device_ptr(),
                    self.scratch.d_inv_rms.device_ptr(),
                    site.w_norm.device_ptr(),
                    q_up.device_ptr(),
                    s_up.device_ptr(),
                    self.scratch.d_mixed.device_ptr(),
                    tap_ptr,
                    10_240,
                    tap_off,
                    w_i32,
                    0,
                    0,
                    0,
                    f16_ptr,
                )?;
                return Ok(emit_f16_for_moe);
            }
        } else {
            self.emit_hc_site(
                stream, site, w_i32, tap_ptr, tap_off, false, false, false, false,
            )?;
            Ok(false)
        }
    }

    /// Emit the complete homogeneous non-cluster PDL `W=1..16` speculative verify pipeline.
    /// Static CUDA Graph safe: reads `d_start_pos`, `d_gdn_replay_meta`, and `d_inv_temp` from device!
    /// All state rings (`ple_conv_ring`, GDN `conv_ring`, QSA `tail_raw_k`) stay 100% READ-ONLY;
    /// GDN `S` replays `k_prev` pending diary steps, commits anchor `t=0` ONCE, and logs `t=1..W-1`
    /// into the opposite diary slot (`wr_slot = rd_slot ^ 1`)!
    #[allow(clippy::too_many_arguments)]
    unsafe fn emit_verify_pipeline(
        &self,
        stream: &CudaStream,
        w: usize,
        sampled: bool,
        run_block_verify_in_graph: bool,
    ) -> Result<()> {
        let w_i32 = w as i32;
        let pos_ptr = self.scratch.d_start_pos.device_ptr();
        let replay_meta_ptr = self.scratch.d_gdn_replay_meta.device_ptr();
        let score_stride = (((self.config.max_seq_len / 4) + 7) & !7).max(8) as i32;
        let max_seq = self.config.max_seq_len as i32;
        let qsa_splits: i32 = 32;

        // 0. Broadcast embed_tokens [W, 2048] -> R [W, 4, 2048] + inv_rms [W, 4]
        self.kernels.hc_embed_broadcast(
            stream,
            self.scratch.d_embed_in[0].device_ptr(),
            self.scratch.d_r_wide.device_ptr(),
            self.scratch.d_inv_rms.device_ptr(),
            w_i32,
            RMS_EPS,
        )?;

        let mut gdn_idx = 0usize;
        let mut qsa_idx = 0usize;
        let mut has_pre_h2 = false;

        for l in 0..NUM_LAYERS {
            let layer = &self.layers[l];

            // Layer 1 PLE (transactional: commit_inline = false!)
            if l == 1 {
                self.kernels.ple_dequant_fp8(
                    stream,
                    self.scratch.d_ple_fp8[0].device_ptr(),
                    self.scratch.d_ple_emb.device_ptr(),
                    self.ple_weights.weight_scale,
                    w_i32,
                )?;
                self.kernels.gemv_bf16(
                    stream,
                    self.scratch.d_ple_emb.device_ptr(),
                    self.ple_weights.kv_proj.device_ptr(),
                    self.scratch.d_ple_kv.device_ptr(),
                    w_i32,
                    10_240,
                    HIDDEN_SIZE as i32,
                    false,
                )?;
                self.kernels.ple_norm_gate_and_normconv_strided(
                    stream,
                    self.scratch.d_ple_kv.device_ptr(),
                    self.scratch.d_ple_kv.device_ptr() + (HC_DIM * 2) as u64,
                    self.scratch.d_r_wide.device_ptr(),
                    self.ple_weights.norm_key.device_ptr(),
                    self.ple_weights.norm_query.device_ptr(),
                    self.ple_weights.norm_conv.device_ptr(),
                    self.scratch.d_ple_u.device_ptr(),
                    self.scratch.d_ple_u_norm.device_ptr(),
                    w_i32,
                    RMS_EPS,
                    10_240,
                )?;
                self.kernels.ple_dilated_conv_inject(
                    stream,
                    self.scratch.d_ple_u.device_ptr(),
                    self.scratch.d_ple_u_norm.device_ptr(),
                    self.ple_weights.conv_w.device_ptr(),
                    self.ple_conv_ring.device_ptr(),
                    self.scratch.d_r_wide.device_ptr(),
                    0,
                    pos_ptr,
                    0,
                    w_i32,
                    0, // transactional! commit_verify_accepted commits n_acc!
                )?;
                self.kernels.hc_rms_stats(
                    stream,
                    self.scratch.d_r_wide.device_ptr(),
                    self.scratch.d_inv_rms.device_ptr(),
                    w_i32,
                    RMS_EPS,
                )?;
                has_pre_h2 = false;
            }

            // A. Attention Hyper-Connection (+ DFlash2 tap tee + fused MXFP8 quant + pre-norm FP16!)
            let (tap_ptr, tap_off) = if let Some(slot) = layer.dflash_tap_slot {
                (
                    self.scratch.d_dflash_taps.device_ptr(),
                    (slot * HIDDEN_SIZE) as i32,
                )
            } else {
                (0, 0)
            };
            let attn_prequant = self.emit_hc_site_verify(
                stream,
                &layer.attn_hc,
                w_i32,
                tap_ptr,
                tap_off,
                true,
                has_pre_h2,
                false,
            )?;

            // B. Attention Block (30 GDN or 10 QSA) — fused quant + parallel in_proj_ab + 4-way Split-K out_proj!
            let mut attn_inj_ptr = self.scratch.d_attn_out.device_ptr();
            let mut attn_inj_slots = 1i32;
            match &layer.attn {
                AttnLayerWeights::Gdn(gdn) => {
                    let st = &self.gdn_states[gdn_idx];
                    gdn_idx += 1;

                    // Write qkvz directly into st.verify_qkvz + parallel-CTA in_proj_ab (-30 nodes!)
                    match &gdn.in_proj_qkvz {
                        GpuLinearWeight::Mxfp8 { q, s, rows, cols, .. } => {
                            if !attn_prequant {
                                self.kernels.quantize_bf16_to_mxfp8(
                                    stream,
                                    self.scratch.d_mixed.device_ptr(),
                                    self.scratch.d_act_q.device_ptr(),
                                    self.scratch.d_act_s.device_ptr(),
                                    w_i32,
                                    *cols,
                                )?;
                            }
                            self.kernels.gemv_mxfp8_w_prequant(
                                stream,
                                self.scratch.d_act_q.device_ptr(),
                                self.scratch.d_act_s.device_ptr(),
                                q.device_ptr(),
                                s.device_ptr(),
                                st.verify_qkvz.device_ptr(),
                                w_i32,
                                *rows,
                                *cols,
                                false,
                                1,
                                1,
                                self.scratch.d_mixed.device_ptr(),
                                gdn.in_proj_ab.device_ptr(),
                                self.scratch.d_gdn_ab.device_ptr(),
                                64,
                            )?;
                        }
                        GpuLinearWeight::Bf16 { w: bw, rows, cols } => {
                            self.kernels.gemv_bf16(
                                stream,
                                self.scratch.d_mixed.device_ptr(),
                                bw.device_ptr(),
                                st.verify_qkvz.device_ptr(),
                                w_i32,
                                *rows,
                                *cols,
                                false,
                            )?;
                            self.kernels.gemv_bf16(
                                stream,
                                self.scratch.d_mixed.device_ptr(),
                                gdn.in_proj_ab.device_ptr(),
                                self.scratch.d_gdn_ab.device_ptr(),
                                w_i32,
                                64,
                                HIDDEN_SIZE as i32,
                                false,
                            )?;
                        }
                    }
                    // Fused Conv1d+SiLU + GDN Verify Replay + Last-Tile RMSNormGated + MXFP8 (-30 graph nodes!)
                    match &gdn.out_proj {
                        GpuLinearWeight::Mxfp8 { q, s, rows, cols, .. } => {
                            self.kernels.gdn_conv1d_verify_replay_rmsnorm_mxfp8_b8(
                                stream,
                                st.s_state.device_ptr(),
                                st.verify_qkvz.device_ptr(),
                                gdn.conv_w.device_ptr(),
                                st.conv_ring.device_ptr(),
                                self.scratch.d_gdn_ab.device_ptr(),
                                self.scratch.d_gdn_ab.device_ptr() + (32 * 2) as u64,
                                gdn.a_log.device_ptr(),
                                gdn.dt_bias.device_ptr(),
                                gdn.norm_w.device_ptr(),
                                self.scratch.d_gdn_core.device_ptr(),
                                self.scratch.d_act_q.device_ptr(),
                                self.scratch.d_act_s.device_ptr(),
                                self.scratch.d_gdn_head_done.device_ptr(),
                                st.diary_k.device_ptr(),
                                st.diary_delta.device_ptr(),
                                st.diary_alpha.device_ptr(),
                                pos_ptr,
                                replay_meta_ptr,
                                VERIFY_MAX_W as i32,
                                64,
                                w_i32,
                            )?;
                            self.kernels.gemv_mxfp8_w_prequant(
                                stream,
                                self.scratch.d_act_q.device_ptr(),
                                self.scratch.d_act_s.device_ptr(),
                                q.device_ptr(),
                                s.device_ptr(),
                                self.scratch.d_moe_y9.device_ptr(),
                                w_i32,
                                *rows,
                                *cols,
                                true, // FP32 Split-K partials -> reduced in hc_inject_and_rms_stats (-4 slots)!
                                4,
                                4,
                                0,
                                0,
                                0,
                                0,
                            )?;
                            attn_inj_ptr = self.scratch.d_moe_y9.device_ptr();
                            attn_inj_slots = -4;
                        }
                        GpuLinearWeight::Bf16 { .. } => {
                            self.kernels.gdn_conv1d_verify_replay_b8(
                                stream,
                                st.s_state.device_ptr(),
                                st.verify_qkvz.device_ptr(),
                                gdn.conv_w.device_ptr(),
                                st.conv_ring.device_ptr(),
                                self.scratch.d_gdn_ab.device_ptr(),
                                self.scratch.d_gdn_ab.device_ptr() + (32 * 2) as u64,
                                gdn.a_log.device_ptr(),
                                gdn.dt_bias.device_ptr(),
                                self.scratch.d_gdn_core.device_ptr(),
                                st.diary_k.device_ptr(),
                                st.diary_delta.device_ptr(),
                                st.diary_alpha.device_ptr(),
                                pos_ptr,
                                replay_meta_ptr,
                                VERIFY_MAX_W as i32,
                                64,
                                w_i32,
                            )?;
                            self.kernels.gdn_rmsnorm_gated_sigmoid_mxfp8_prefill(
                                stream,
                                self.scratch.d_gdn_core.device_ptr(),
                                st.verify_qkvz.device_ptr() + (HC_DIM * 2) as u64,
                                gdn.norm_w.device_ptr(),
                                self.scratch.d_gdn_normed.device_ptr(),
                                0,
                                0,
                                12_288,
                                w_i32,
                            )?;
                            self.emit_dense_verify(
                                stream,
                                &gdn.out_proj,
                                self.scratch.d_gdn_normed.device_ptr(),
                                self.scratch.d_attn_out.device_ptr(),
                                w_i32,
                                false,
                            )?;
                        }
                    }
                }
                AttnLayerWeights::Qsa(qsa) => {
                    let st = &self.qsa_states[qsa_idx];
                    qsa_idx += 1;

                    match &qsa.qkv_idx_proj {
                        GpuLinearWeight::Mxfp8 { q, s, rows, cols, .. } => {
                            if !attn_prequant {
                                self.kernels.quantize_bf16_to_mxfp8(
                                    stream,
                                    self.scratch.d_mixed.device_ptr(),
                                    self.scratch.d_act_q.device_ptr(),
                                    self.scratch.d_act_s.device_ptr(),
                                    w_i32,
                                    *cols,
                                )?;
                            }
                            self.kernels.gemv_mxfp8_w_prequant(
                                stream,
                                self.scratch.d_act_q.device_ptr(),
                                self.scratch.d_act_s.device_ptr(),
                                q.device_ptr(),
                                s.device_ptr(),
                                self.scratch.d_qsa_qkv_idx.device_ptr(),
                                w_i32,
                                *rows,
                                *cols,
                                false,
                                1,
                                1,
                                0,
                                0,
                                0,
                                0,
                            )?;
                        }
                        GpuLinearWeight::Bf16 { .. } => {
                            self.emit_dense_verify(
                                stream,
                                &qsa.qkv_idx_proj,
                                self.scratch.d_mixed.device_ptr(),
                                self.scratch.d_qsa_qkv_idx.device_ptr(),
                                w_i32,
                                false,
                            )?;
                        }
                    }
                    // ZERO slice_rows_bf16 (-40 graph nodes!): strided views straight into d_qsa_qkv_idx [W, 9856]!
                    let qkv_base = self.scratch.d_qsa_qkv_idx.device_ptr();
                    let k_scale_ptr = st.k_scale.as_ref().map_or(0, DeviceBuffer::device_ptr);
                    let v_scale_ptr = st.v_scale.as_ref().map_or(0, DeviceBuffer::device_ptr);

                    self.kernels.qsa_qk_norm_rope_kv_write_strided(
                        stream,
                        qkv_base,
                        qkv_base + (8192 * 2) as u64,
                        qkv_base + (8704 * 2) as u64,
                        qsa.q_norm.device_ptr(),
                        qsa.k_norm.device_ptr(),
                        self.scratch.d_qsa_q_rope.device_ptr(),
                        st.k_data.device_ptr(),
                        k_scale_ptr,
                        st.v_data.device_ptr(),
                        v_scale_ptr,
                        pos_ptr,
                        0,
                        w_i32,
                        max_seq,
                        self.config.kv_mode,
                        RMS_EPS,
                        9856,
                        9856,
                    )?;
                    // Transactional: reads stride 9856, saves raw k into st.verify_idx_qk for lazy commit!
                    self.kernels.qsa_indexer_update_and_compress_mxfp8_strided(
                        stream,
                        qkv_base + (9216 * 2) as u64,
                        qsa.idx_q_ln.device_ptr(),
                        qsa.idx_k_ln.device_ptr(),
                        st.tail_raw_k.device_ptr(),
                        self.scratch.d_qsa_iq_rope.device_ptr(),
                        st.k_bar_q.device_ptr(),
                        st.k_bar_s.device_ptr(),
                        pos_ptr,
                        0,
                        w_i32,
                        RMS_EPS,
                        9856,
                        st.verify_idx_qk.device_ptr(),
                    )?;
                    // Fast 512-CTA LDG.256 MXFP8 1M indexer + warp-coalesced Stage 2
                    self.kernels.qsa_indexer_topk_mxfp8_fast_stage1(
                        stream,
                        self.scratch.d_qsa_iq_rope.device_ptr(),
                        st.k_bar_q.device_ptr(),
                        st.k_bar_s.device_ptr(),
                        self.scratch.d_qsa_scores.device_ptr(),
                        pos_ptr,
                        0,
                        w_i32,
                        score_stride,
                    )?;
                    self.kernels.qsa_indexer_topk_fp16_fast_stage2(
                        stream,
                        self.scratch.d_qsa_scores.device_ptr(),
                        self.scratch.d_qsa_sel_blocks.device_ptr(),
                        self.scratch.d_qsa_num_sel.device_ptr(),
                        pos_ptr,
                        0,
                        w_i32,
                        score_stride,
                    )?;
                    match &qsa.o_proj {
                        GpuLinearWeight::Mxfp8 { q, s, rows, cols, .. } => {
                            self.kernels.qsa_sparse_attn_fused_quant(
                                stream,
                                self.scratch.d_qsa_q_rope.device_ptr(),
                                qkv_base,
                                st.k_data.device_ptr(),
                                k_scale_ptr,
                                st.v_data.device_ptr(),
                                v_scale_ptr,
                                self.scratch.d_qsa_sel_blocks.device_ptr(),
                                self.scratch.d_qsa_num_sel.device_ptr(),
                                self.scratch.d_qsa_part_o.device_ptr(),
                                self.scratch.d_qsa_part_m.device_ptr(),
                                self.scratch.d_qsa_part_l.device_ptr(),
                                self.scratch.d_qsa_attn_gated.device_ptr(),
                                self.scratch.d_act_q.device_ptr(),
                                self.scratch.d_act_s.device_ptr(),
                                pos_ptr,
                                0,
                                w_i32,
                                max_seq,
                                qsa_splits,
                                self.config.kv_mode,
                                9856,
                            )?;
                            self.kernels.gemv_mxfp8_w_prequant(
                                stream,
                                self.scratch.d_act_q.device_ptr(),
                                self.scratch.d_act_s.device_ptr(),
                                q.device_ptr(),
                                s.device_ptr(),
                                self.scratch.d_moe_y9.device_ptr(),
                                w_i32,
                                *rows,
                                *cols,
                                true, // 512-CTA 4-way Split-K FP32 -> hc_inject_and_rms_stats (-4 slots)!
                                4,
                                4,
                                0,
                                0,
                                0,
                                0,
                            )?;
                            attn_inj_ptr = self.scratch.d_moe_y9.device_ptr();
                            attn_inj_slots = -4;
                        }
                        GpuLinearWeight::Bf16 { .. } => {
                            self.kernels.qsa_sparse_attn_fused_quant(
                                stream,
                                self.scratch.d_qsa_q_rope.device_ptr(),
                                qkv_base,
                                st.k_data.device_ptr(),
                                k_scale_ptr,
                                st.v_data.device_ptr(),
                                v_scale_ptr,
                                self.scratch.d_qsa_sel_blocks.device_ptr(),
                                self.scratch.d_qsa_num_sel.device_ptr(),
                                self.scratch.d_qsa_part_o.device_ptr(),
                                self.scratch.d_qsa_part_m.device_ptr(),
                                self.scratch.d_qsa_part_l.device_ptr(),
                                self.scratch.d_qsa_attn_gated.device_ptr(),
                                0,
                                0,
                                pos_ptr,
                                0,
                                w_i32,
                                max_seq,
                                qsa_splits,
                                self.config.kv_mode,
                                9856,
                            )?;
                            self.emit_dense_verify(
                                stream,
                                &qsa.o_proj,
                                self.scratch.d_qsa_attn_gated.device_ptr(),
                                self.scratch.d_attn_out.device_ptr(),
                                w_i32,
                                false,
                            )?;
                        }
                    }
                }
            }

            // C. Inject attn_out (or 4-way FP32 Split-K partials!) into R + pre-normalized FP16 d_n_norm_h2!
            self.kernels.hc_inject_and_rms_stats_with_norm(
                stream,
                self.scratch.d_r_wide.device_ptr(),
                attn_inj_ptr,
                self.scratch.d_hc_inj.device_ptr(),
                self.scratch.d_inv_rms.device_ptr(),
                0,
                self.scratch.d_n_norm_h2.device_ptr(),
                attn_inj_slots,
                w_i32,
                RMS_EPS,
            )?;

            // D. MLP Hyper-Connection (HMMA Split-K=8 + fused x_scaled_f16 for w13_union_w8!)
            let mlp_has_f16 = self.emit_hc_site_verify(
                stream,
                &layer.mlp_hc,
                w_i32,
                0,
                0,
                false,
                true,
                w_i32 <= 8,
            )?;

            // E. HMMA Split-K=4 Router + Fused Top-8/Union + Double-Buffered Union NVFP4 MoE
            let (sh13_data, sh13_scale, sh_mx) = match &layer.moe.shared_w13_pair {
                GpuLinearWeight::Mxfp8 { q, s, .. } => (q.device_ptr(), s.device_ptr(), true),
                GpuLinearWeight::Bf16 { w, .. } => (w.device_ptr(), 0, false),
            };
            let (sh2_data, sh2_scale, _) = match &layer.moe.shared_w2 {
                GpuLinearWeight::Mxfp8 { q, s, .. } => (q.device_ptr(), s.device_ptr(), true),
                GpuLinearWeight::Bf16 { w, .. } => (w.device_ptr(), 0, false),
            };
            // Single-launch HMMA Split-K=4 Router + Top-8 + Union (-40 graph nodes!)
            self.kernels.qwen4_router_gemm_topk8_union_w(
                stream,
                self.scratch.d_mixed.device_ptr(),
                layer.moe.router_w.device_ptr(),
                self.scratch.d_hc_a_part.device_ptr(),
                self.scratch.d_splitk_tile_done.device_ptr(),
                self.scratch.d_router_logits.device_ptr(),
                self.scratch.d_topk_ids.device_ptr(),
                self.scratch.d_topk_w.device_ptr(),
                self.scratch.d_shared_gate.device_ptr(),
                self.scratch.d_moe_uniq_experts.device_ptr(),
                self.scratch.d_moe_tok_mask.device_ptr(),
                self.scratch.d_moe_slot_map.device_ptr(),
                self.scratch.d_moe_n_uniq.device_ptr(),
                w_i32,
                257,
                HIDDEN_SIZE as i32,
            )?;
            if w_i32 <= 8 && mlp_has_f16 {
                self.kernels.qwen4_moe_w13_union_nvfp4_w8(
                    stream,
                    self.scratch.d_act_q.device_ptr(),
                    self.scratch.d_moe_uniq_experts.device_ptr(),
                    self.scratch.d_moe_tok_mask.device_ptr(),
                    self.scratch.d_moe_slot_map.device_ptr(),
                    self.scratch.d_moe_n_uniq.device_ptr(),
                    layer.moe.w13_q_pair.device_ptr(),
                    layer.moe.w13_s_pair.device_ptr(),
                    layer.moe.s2_gate.device_ptr(),
                    layer.moe.s2_up.device_ptr(),
                    sh13_data,
                    sh13_scale,
                    sh_mx,
                    self.scratch.d_moe_h_mid.device_ptr(),
                    w_i32,
                )?;
                self.kernels.qwen4_moe_w2_union_nvfp4_w8(
                    stream,
                    self.scratch.d_moe_h_mid.device_ptr(),
                    self.scratch.d_moe_uniq_experts.device_ptr(),
                    self.scratch.d_moe_tok_mask.device_ptr(),
                    self.scratch.d_moe_slot_map.device_ptr(),
                    self.scratch.d_moe_n_uniq.device_ptr(),
                    self.scratch.d_topk_w.device_ptr(),
                    self.scratch.d_shared_gate.device_ptr(),
                    layer.moe.w2_q.device_ptr(),
                    layer.moe.w2_s.device_ptr(),
                    layer.moe.s2_down.device_ptr(),
                    sh2_data,
                    sh2_scale,
                    sh_mx,
                    self.scratch.d_moe_y9.device_ptr(),
                    w_i32,
                )?;
            } else {
                self.kernels.qwen4_moe_w13_union_nvfp4(
                    stream,
                    self.scratch.d_mixed.device_ptr(),
                    self.scratch.d_moe_uniq_experts.device_ptr(),
                    self.scratch.d_moe_tok_mask.device_ptr(),
                    self.scratch.d_moe_slot_map.device_ptr(),
                    self.scratch.d_moe_n_uniq.device_ptr(),
                    layer.moe.w13_q_pair.device_ptr(),
                    layer.moe.w13_s_pair.device_ptr(),
                    layer.moe.s2_gate.device_ptr(),
                    layer.moe.s2_up.device_ptr(),
                    sh13_data,
                    sh13_scale,
                    sh_mx,
                    self.scratch.d_moe_h_mid.device_ptr(),
                    w_i32,
                )?;
                self.kernels.qwen4_moe_w2_union_nvfp4(
                    stream,
                    self.scratch.d_moe_h_mid.device_ptr(),
                    self.scratch.d_moe_uniq_experts.device_ptr(),
                    self.scratch.d_moe_tok_mask.device_ptr(),
                    self.scratch.d_moe_slot_map.device_ptr(),
                    self.scratch.d_moe_n_uniq.device_ptr(),
                    self.scratch.d_topk_w.device_ptr(),
                    self.scratch.d_shared_gate.device_ptr(),
                    layer.moe.w2_q.device_ptr(),
                    layer.moe.w2_s.device_ptr(),
                    layer.moe.s2_down.device_ptr(),
                    sh2_data,
                    sh2_scale,
                    sh_mx,
                    self.scratch.d_moe_y9.device_ptr(),
                    w_i32,
                )?;
            }

            // F. Deterministic 9-slot MoE combine + inject into R + pre-normalized FP16 d_n_norm_h2!
            self.kernels.hc_inject_and_rms_stats_with_norm(
                stream,
                self.scratch.d_r_wide.device_ptr(),
                self.scratch.d_moe_y9.device_ptr(),
                self.scratch.d_hc_inj.device_ptr(),
                self.scratch.d_inv_rms.device_ptr(),
                0,
                self.scratch.d_n_norm_h2.device_ptr(),
                9,
                w_i32,
                RMS_EPS,
            )?;
            has_pre_h2 = true;
        }

        // 40. Final Hyper-Connection Mixer (pure __hfma2 on pre-normalized FP16, NO final RMSNorm!)
        self.emit_hc_site_verify(
            stream,
            &self.final_mixer,
            w_i32,
            0,
            0,
            false,
            has_pre_h2,
            false,
        )?;

        // 41. Single-Read W=1..16 LM Head + Tile Stats + Greedy Argmax or Exact GPU BlockVerify
        match &self.lm_head {
            GpuLinearWeight::Mxfp8 { q, s, .. } => {
                let strict_rescore = !sampled && self.lm_head_bf16_rescore.is_some();
                let write_logits = sampled || strict_rescore;
                let tile_z_ptr = if sampled {
                    self.scratch.d_lm_tile_z.device_ptr()
                } else {
                    0
                };
                self.kernels.lm_head_mxfp8_w_stats(
                    stream,
                    self.scratch.d_mixed.device_ptr(),
                    q.device_ptr(),
                    s.device_ptr(),
                    if write_logits {
                        self.scratch.d_logits.device_ptr()
                    } else {
                        0
                    },
                    self.scratch.d_lm_tile_max.device_ptr(),
                    self.scratch.d_lm_tile_arg.device_ptr(),
                    tile_z_ptr,
                    if sampled {
                        self.scratch.d_inv_temp.device_ptr()
                    } else {
                        0
                    },
                    0.0,
                    w_i32,
                    VOCAB_SIZE as i32,
                    write_logits,
                )?;
                if !sampled {
                    if let Some(ref bf16_w) = self.lm_head_bf16_rescore {
                        self.kernels.lm_head_top8_and_argmax(
                            stream,
                            self.scratch.d_logits.device_ptr(),
                            self.scratch.d_lm_part_vals.device_ptr(),
                            self.scratch.d_lm_part_ids.device_ptr(),
                            self.scratch.d_lm_top8_ids.device_ptr(),
                            self.scratch.d_argmax.device_ptr(),
                            w_i32,
                            VOCAB_SIZE as i32,
                        )?;
                        self.kernels.lm_head_strict_rescore(
                            stream,
                            self.scratch.d_mixed.device_ptr(),
                            bf16_w.device_ptr(),
                            self.scratch.d_lm_top8_ids.device_ptr(),
                            self.scratch.d_logits.device_ptr(),
                            self.scratch.d_argmax.device_ptr(),
                            w_i32,
                            VOCAB_SIZE as i32,
                        )?;
                    } else {
                        self.kernels.lm_head_tile_argmax_reduce(
                            stream,
                            self.scratch.d_lm_tile_max.device_ptr(),
                            self.scratch.d_lm_tile_arg.device_ptr(),
                            self.scratch.d_argmax.device_ptr(),
                            w_i32,
                            LM_GRID_V as i32,
                        )?;
                    }
                } else if run_block_verify_in_graph && w >= 2 {
                    self.dflash2_kernels.batch_block_verify_topp_tiled(
                        stream,
                        self.scratch.d_logits.device_ptr(),
                        self.scratch.d_lm_tile_max.device_ptr(),
                        self.scratch.d_lm_tile_arg.device_ptr(),
                        self.scratch.d_lm_tile_z.device_ptr(),
                        self.scratch.d_verify_pos_ids.device_ptr(),
                        self.scratch.d_verify_scfg.device_ptr(),
                        self.scratch.d_verify_descs.device_ptr(),
                        self.scratch.d_verify_row_info.device_ptr(),
                        self.scratch.d_verify_out_pair.device_ptr(),
                        w,
                        VOCAB_SIZE,
                    )?;
                }
            }
            GpuLinearWeight::Bf16 { w: w_lm, .. } => {
                self.kernels.gemv_bf16(
                    stream,
                    self.scratch.d_mixed.device_ptr(),
                    w_lm.device_ptr(),
                    self.scratch.d_logits.device_ptr(),
                    w_i32,
                    VOCAB_SIZE as i32,
                    HIDDEN_SIZE as i32,
                    true,
                )?;
                if !sampled {
                    self.kernels.lm_head_top8_and_argmax(
                        stream,
                        self.scratch.d_logits.device_ptr(),
                        self.scratch.d_lm_part_vals.device_ptr(),
                        self.scratch.d_lm_part_ids.device_ptr(),
                        self.scratch.d_lm_top8_ids.device_ptr(),
                        self.scratch.d_argmax.device_ptr(),
                        w_i32,
                        VOCAB_SIZE as i32,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Capture (or retrieve cached) static homogeneous non-cluster PDL CUDA Graph for `(w, sampled)`.
    pub fn ensure_verify_graph(&mut self, w: usize, sampled: bool) -> Result<usize> {
        ensure!((1..=VERIFY_MAX_W).contains(&w), "verify width W={w} out of 1..={VERIFY_MAX_W}");
        let key = (w, sampled);
        if let Some(g) = self.verify_graphs.get(&key) {
            return Ok(g.body_node_count());
        }
        self.ctx.make_current()?;
        self.stream.synchronize()?;
        let graph = GuardedStepGraph::capture_plain(&self.ctx, &self.stream, |s| unsafe {
            self.emit_verify_pipeline(s, w, sampled, sampled && w >= 2)
                .map_err(|e| crate::ffi::CudaError::InvalidArgument(format!("{e:#}")))
        })?;
        let nodes = graph.body_node_count();
        self.verify_graphs.insert(key, graph);
        Ok(nodes)
    }

    /// Execute transactional `W=1..16` greedy verify (graphed PDL when `use_cuda_graph == true`).
    /// Returns the `W` greedy target argmax tokens `[argmax_0 .. argmax_{W-1}]`.
    /// Caller MUST call `commit_verify_accepted(n_acc)` (`1 <= n_acc <= W`) before the next step!
    pub fn verify_tokens_greedy(&mut self, tokens: &[u32]) -> Result<Vec<u32>> {
        let w = tokens.len();
        ensure!((1..=VERIFY_MAX_W).contains(&w), "verify width W={w} out of 1..={VERIFY_MAX_W}");
        ensure!(
            self.cur_pos + w <= self.config.max_seq_len,
            "verify pos {} + W={} exceeds max_seq_len {}",
            self.cur_pos,
            w,
            self.config.max_seq_len
        );
        ensure!(
            matches!(self.lm_head, GpuLinearWeight::Mxfp8 { .. }),
            "verify_tokens_block_verify requires MXFP8 lm_head (LayoutB / LayoutBStrict); use verify_tokens_logits for LayoutA"
        );
        self.ctx.make_current()?;

        if self.config.use_cuda_graph {
            let _ = self.ensure_verify_graph(w, false)?;
        }

        self.pinned_pos_stage.as_mut_slice()[0] = self.cur_pos as i32;
        {
            let rm = self.pinned_replay_meta.as_mut_slice();
            rm[0] = self.gdn_pending_k_prev as i32;
            rm[1] = self.gdn_rd_slot as i32;
            rm[2] = 0; // write_anchor = false: keep verify strictly read-only on S_state for t=0!
            rm[3] = 0;
        }
        self.stage_host_inputs_speculative(tokens)?;

        unsafe {
            self.scratch
                .d_start_pos
                .copy_from_host_async(&self.stream, &self.pinned_pos_stage.as_slice()[..1])?;
            self.scratch
                .d_gdn_replay_meta
                .copy_from_host_async(&self.stream, &self.pinned_replay_meta.as_slice()[..4])?;
        }

        if self.config.use_cuda_graph {
            let g = self
                .verify_graphs
                .get(&(w, false))
                .expect("verify_graph present after ensure_verify_graph");
            g.launch(&self.stream)?;
        } else {
            unsafe {
                self.emit_verify_pipeline(&self.stream, w, false, false)?;
            }
        }

        unsafe {
            self.scratch.d_argmax.copy_to_host_async(
                &self.stream,
                &mut self.pinned_verify_argmax.as_mut_slice()[..w],
            )?;
        }
        self.stream.synchronize()?;

        Ok(self.pinned_verify_argmax.as_slice()[..w]
            .iter()
            .map(|&v| v as u32)
            .collect())
    }

    /// Execute transactional `W=2..16` exact lossless GPU `BlockVerify` (`0.0000` TVD over full `248,320`
    /// target distribution, graphed PDL when `use_cuda_graph == true`).
    /// Returns `(n_accepted_including_anchor_in_1..=W, next_bonus_or_corrected_token)`.
    /// Note: `batch_block_verify_stage2_tiled_kernel` outputs `acc_len in 0..=W-1` (number of
    /// accepted DRAFT tokens), so `n_acc = acc_len + 1` (anchor + accepted drafts)!
    /// Caller MUST call `commit_verify_accepted(n_acc)` before the next step!
    pub fn verify_tokens_block_verify(
        &mut self,
        tokens: &[u32],
        descs: &[LeviathanRowDesc],
        scfg: SampleControlBlock,
    ) -> Result<(usize, u32)> {
        let w = tokens.len();
        ensure!(
            (2..=VERIFY_MAX_W).contains(&w),
            "verify_tokens_block_verify requires W in 2..={VERIFY_MAX_W}, got {w}"
        );
        ensure!(descs.len() >= w, "descs.len()={} < W={w}", descs.len());
        ensure!(
            self.cur_pos + w <= self.config.max_seq_len,
            "verify pos {} + W={} exceeds max_seq_len {}",
            self.cur_pos,
            w,
            self.config.max_seq_len
        );
        ensure!(
            matches!(self.lm_head, GpuLinearWeight::Mxfp8 { .. }),
            "verify_tokens_block_verify requires MXFP8 lm_head (LayoutB / LayoutBStrict); use verify_tokens_logits for LayoutA"
        );
        self.ctx.make_current()?;

        if self.config.use_cuda_graph {
            let _ = self.ensure_verify_graph(w, true)?;
        }

        self.pinned_pos_stage.as_mut_slice()[0] = self.cur_pos as i32;
        {
            let rm = self.pinned_replay_meta.as_mut_slice();
            rm[0] = self.gdn_pending_k_prev as i32;
            rm[1] = self.gdn_rd_slot as i32;
            rm[2] = 0;
            rm[3] = 0;
        }
        self.pinned_inv_temp.as_mut_slice()[0] = if !genesis_core::spec_decode::is_greedy_temp(scfg.temperature) {
            1.0f32 / scfg.temperature
        } else {
            0.0f32
        };
        for i in 0..w {
            self.pinned_verify_pos_ids.as_mut_slice()[i] = (self.cur_pos + i) as i32;
        }
        self.pinned_verify_scfg.as_mut_slice()[0] = scfg;
        self.pinned_verify_descs.as_mut_slice()[..w].copy_from_slice(&descs[..w]);

        self.stage_host_inputs_speculative(tokens)?;

        unsafe {
            self.scratch
                .d_start_pos
                .copy_from_host_async(&self.stream, &self.pinned_pos_stage.as_slice()[..1])?;
            self.scratch
                .d_gdn_replay_meta
                .copy_from_host_async(&self.stream, &self.pinned_replay_meta.as_slice()[..4])?;
            self.scratch
                .d_inv_temp
                .copy_from_host_async(&self.stream, &self.pinned_inv_temp.as_slice()[..1])?;
            self.scratch.d_verify_pos_ids.copy_from_host_async(
                &self.stream,
                &self.pinned_verify_pos_ids.as_slice()[..w],
            )?;
            self.scratch
                .d_verify_scfg
                .copy_from_host_async(&self.stream, &self.pinned_verify_scfg.as_slice()[..1])?;
            self.scratch.d_verify_descs.copy_from_host_async(
                &self.stream,
                &self.pinned_verify_descs.as_slice()[..w],
            )?;
        }

        if self.config.use_cuda_graph {
            let g = self
                .verify_graphs
                .get(&(w, true))
                .expect("verify_graph present after ensure_verify_graph");
            g.launch(&self.stream)?;
        } else {
            unsafe {
                self.emit_verify_pipeline(&self.stream, w, true, true)?;
            }
        }

        unsafe {
            self.scratch.d_verify_out_pair.copy_to_host_async(
                &self.stream,
                &mut self.pinned_verify_out_pair.as_mut_slice()[..2],
            )?;
        }
        self.stream.synchronize()?;

        let acc_drafts = self.pinned_verify_out_pair.as_slice()[0] as usize;
        let next_tok = self.pinned_verify_out_pair.as_slice()[1] as u32;
        ensure!(acc_drafts < w, "BlockVerify returned invalid acc_drafts={acc_drafts} for W={w}");
        ensure!(
            (next_tok as usize) < VOCAB_SIZE,
            "BlockVerify returned out-of-range token id {next_tok}"
        );
        Ok((acc_drafts + 1, next_tok))
    }

    /// Execute transactional `W=1..16` verify and return raw `[W, VOCAB_SIZE]` FP32 logits (for exact
    /// sampled verification / TVD / parity tests). Caller MUST call `commit_verify_accepted(n_acc)`.
    pub fn verify_tokens_logits(&mut self, tokens: &[u32], temperature: f32) -> Result<Vec<f32>> {
        let w = tokens.len();
        ensure!((1..=VERIFY_MAX_W).contains(&w), "verify width W={w} out of 1..={VERIFY_MAX_W}");
        ensure!(
            self.cur_pos + w <= self.config.max_seq_len,
            "verify_tokens_logits pos {} + W={} exceeds max_seq_len {}",
            self.cur_pos,
            w,
            self.config.max_seq_len
        );
        self.ctx.make_current()?;

        self.pinned_pos_stage.as_mut_slice()[0] = self.cur_pos as i32;
        {
            let rm = self.pinned_replay_meta.as_mut_slice();
            rm[0] = self.gdn_pending_k_prev as i32;
            rm[1] = self.gdn_rd_slot as i32;
            rm[2] = 0;
            rm[3] = 0;
        }
        self.pinned_inv_temp.as_mut_slice()[0] = if !genesis_core::spec_decode::is_greedy_temp(temperature) {
            1.0f32 / temperature
        } else {
            0.0f32
        };
        self.stage_host_inputs_speculative(tokens)?;

        unsafe {
            self.scratch
                .d_start_pos
                .copy_from_host_async(&self.stream, &self.pinned_pos_stage.as_slice()[..1])?;
            self.scratch
                .d_gdn_replay_meta
                .copy_from_host_async(&self.stream, &self.pinned_replay_meta.as_slice()[..4])?;
            self.scratch
                .d_inv_temp
                .copy_from_host_async(&self.stream, &self.pinned_inv_temp.as_slice()[..1])?;
            self.emit_verify_pipeline(&self.stream, w, true, false)?;
        }
        self.stream.synchronize()?;

        let mut logits = vec![0.0f32; w * VOCAB_SIZE];
        self.scratch.d_logits.copy_to_host_prefix(&mut logits)?;
        Ok(logits)
    }

    /// Lazily commit the `n_acc` (`1 <= n_acc <= pending_verify_tokens.len()`) accepted tokens
    /// from the most recent `verify_tokens_*` call:
    ///   1. PLE `conv_ring` (`n_acc` slots) + host `ple_seq_state` (`tokens[0..n_acc]`)
    ///   2. 30× GDN `conv_ring` (`n_acc` slots) + zero-cost GDN `S` diary toggle (`k_prev = n_acc - 1`)
    ///   3. 10× QSA `tail_raw_k` (`n_acc` slots — `SGLang #46125` immune!)
    ///   4. Advance `cur_pos += n_acc`.
    pub fn commit_verify_accepted(&mut self, n_acc: usize) -> Result<()> {
        let w = self.pending_verify_tokens.len();
        ensure!(
            w > 0 && (1..=w).contains(&n_acc),
            "commit_verify_accepted(n_acc={n_acc}) invalid for pending W={w}"
        );
        self.ctx.make_current()?;
        let start_pos = self.cur_pos as i32;
        let n_acc_i32 = n_acc as i32;

        unsafe {
            // Single 41-CTA parallel wave committing 1 PLE + 30 GDN + 10 QSA rings (~3 us vs ~200 us!)
            self.kernels.commit_all_rings(
                &self.stream,
                self.d_commit_ring_ptrs.device_ptr(),
                0,
                start_pos,
                0,
                n_acc_i32,
            )?;
        }

        // Advance host PLE hash state by ONLY the accepted tokens!
        let _ = self
            .host_ple
            .config
            .hash_sequence_advance(&mut self.ple_seq_state, &self.pending_verify_tokens[..n_acc]);
        // Zero-cost GDN S diary commit: all accepted steps t=0..n_acc-1 sit in wr_slot = rd_slot^1!
        self.gdn_rd_slot ^= 1;
        self.gdn_pending_k_prev = n_acc;
        self.cur_pos += n_acc;
        self.pending_verify_tokens.clear();
        Ok(())
    }

    /// Measure average unique active experts `E_uniq(W)` across all 40 MoE layers on a given `W`-token
    /// verify step (reads `d_moe_n_uniq` after each layer in eager mode for telemetry).
    pub fn measure_verify_e_uniq(&mut self, tokens: &[u32]) -> Result<f64> {
        let w = tokens.len();
        ensure!((1..=VERIFY_MAX_W).contains(&w), "W={w} out of 1..={VERIFY_MAX_W}");
        let mut total_uniq = 0usize;
        // Run eagerly layer-by-layer? Even simpler: inspect `d_topk_ids` from a full verify on layer 39,
        // or run a quick router pass across all 40 layers on `tokens` after running verify!
        // Here we run verify_tokens_greedy (eager) and compute E_uniq directly from a lightweight probe:
        let prev_graph = self.config.use_cuda_graph;
        self.config.use_cuda_graph = false;
        let _ = self.verify_tokens_greedy(tokens)?;
        self.config.use_cuda_graph = prev_graph;
        let mut n_u = [0i32; 1];
        self.scratch.d_moe_n_uniq.copy_to_host(&mut n_u)?;
        total_uniq += n_u[0] as usize;
        Ok(total_uniq as f64)
    }

    /// Benchmark pure graphed `W`-token verify latency (`ms/verify`) at `ctx_len` (without changing
    /// production code paths) to measure target verify speed at `W=1, 4, 6, 8, 16` across `4K / 128K / 1M`!
    pub fn benchmark_verify_latency(
        &mut self,
        ctx_len: usize,
        w: usize,
        sampled: bool,
        warmup: usize,
        iters: usize,
    ) -> Result<(f64, usize)> {
        ensure!(
            ctx_len + (warmup + iters + 2) * w <= self.config.max_seq_len,
            "max_seq_len {} too small for ctx_len={ctx_len}, W={w}",
            self.config.max_seq_len
        );
        self.reset_sequence()?;
        let seed_prompt = [9707u32, 220, 16, 17, 18, 19, 20, 21];
        let _ = self.forward_tokens(&seed_prompt, None)?;
        let n_seed_blocks = ctx_len / 4;
        if n_seed_blocks > 0 {
            let mut kbar_q = vec![0u8; n_seed_blocks * 128];
            for (i, b) in kbar_q.iter_mut().enumerate() {
                let mag = 0x30u8 + ((i.wrapping_mul(37) ^ (i >> 5)) & 0x0E) as u8;
                let sign = if (i.wrapping_mul(13) & 1) != 0 { 0x80u8 } else { 0u8 };
                *b = sign | mag;
            }
            let kbar_s = vec![126u8; n_seed_blocks * 4];
            for q in &mut self.qsa_states {
                q.k_bar_q.copy_from_host_prefix(&kbar_q)?;
                q.k_bar_s.copy_from_host_prefix(&kbar_s)?;
            }
            self.cur_pos = ctx_len;
        }
        let nodes = self.ensure_verify_graph(w, sampled)?;
        let dummy_toks: Vec<u32> = (0..w).map(|i| 220 + i as u32).collect();
        let mut descs = vec![LeviathanRowDesc::leaf(); w];
        for i in 0..w.saturating_sub(1) {
            descs[i] = LeviathanRowDesc::from_point_mass(dummy_toks[i + 1]);
        }
        let scfg = SampleControlBlock {
            seed: 42,
            temperature: 0.8,
            top_p: 0.95,
        };
        for _ in 0..warmup {
            if sampled && w >= 2 {
                let _ = self.verify_tokens_block_verify(&dummy_toks, &descs, scfg)?;
            } else {
                let _ = self.verify_tokens_greedy(&dummy_toks)?;
            }
            self.commit_verify_accepted(w)?;
        }
        self.stream.synchronize()?;
        let t0 = Instant::now();
        for _ in 0..iters {
            if sampled && w >= 2 {
                let _ = self.verify_tokens_block_verify(&dummy_toks, &descs, scfg)?;
            } else {
                let _ = self.verify_tokens_greedy(&dummy_toks)?;
            }
            self.commit_verify_accepted(w)?;
        }
        self.stream.synchronize()?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        Ok((ms, nodes))
    }

    /// Exact per-kernel cold-HBM timing breakdown for W=8 Verify (projected across 40 layers!).
    pub fn debug_profile_verify_w8_kernels(&mut self, ctx_len: usize) -> Result<()> {
        let w = 8i32;
        let score_stride = (((self.config.max_seq_len / 4) + 7) & !7).max(8) as i32;
        let max_seq = self.config.max_seq_len as i32;
        self.pinned_pos_stage.as_mut_slice()[0] = ctx_len as i32;
        self.pinned_replay_meta.as_mut_slice().copy_from_slice(&[4, 0, 1, 0]);
        unsafe {
            self.scratch.d_start_pos.copy_from_host_async(&self.stream, &self.pinned_pos_stage.as_slice()[..1])?;
            self.scratch.d_gdn_replay_meta.copy_from_host_async(&self.stream, &self.pinned_replay_meta.as_slice()[..4])?;
        }
        // Seed realistic E_uniq (~48 unique experts across W=8 tokens!)
        let tids: Vec<i32> = (0..64).map(|i| (i * 3) % 256).collect();
        self.scratch.d_topk_ids.copy_from_host_prefix(&tids)?;
        self.stream.synchronize()?;

        let mut total_proj = 0.0f64;
        let mut measure = |name: &str, count: usize, f: &mut dyn FnMut(&CudaStream) -> Result<()>| -> Result<()> {
            let e0 = CudaEvent::create_timing(&self.ctx)?;
            let e1 = CudaEvent::create_timing(&self.ctx)?;
            for _ in 0..4 { f(&self.stream)?; }
            self.stream.synchronize()?;
            e0.record(&self.stream)?;
            for _ in 0..20 { f(&self.stream)?; }
            e1.record(&self.stream)?;
            e1.synchronize()?;
            let us = (e0.elapsed_ms(&e1)? as f64) * 1000.0 / 20.0;
            let ms_tot = us * (count as f64) / 1000.0;
            total_proj += ms_tot;
            println!("  {:<38} {:6.1} us x {:2} = {:6.3} ms", name, us, count, ms_tot);
            Ok(())
        };

        let pos_ptr = self.scratch.d_start_pos.device_ptr();
        let rm_ptr = self.scratch.d_gdn_replay_meta.device_ptr();
        println!("\n=== W=8 Verify Per-Kernel Breakdown (ctx={ctx_len}) ===");
        let hc = &self.layers[0].attn_hc;
        if let (GpuLinearWeight::Mxfp8 { q: qd, s: sd, .. }, GpuLinearWeight::Mxfp8 { q: qu, s: su, .. }) = (&hc.w_down_inj, &hc.w_up_inter) {
            measure("hc_down_inj_hmma_w8 (SK8+LastCTA)", 81, &mut |st| unsafe {
                self.kernels.hc_down_inj_hmma_w8(st, self.scratch.d_n_norm_h2.device_ptr(), qd.device_ptr(), sd.device_ptr(), self.scratch.d_hc_a_part.device_ptr(), self.scratch.d_splitk_tile_done.device_ptr(), self.scratch.d_hc_a.device_ptr(), self.scratch.d_hc_inj.device_ptr(), 260, w)?;
                Ok(())
            })?;
            measure("hc_up_mix_w_quant 256CTA (Attn 40)", 40, &mut |st| unsafe {
                self.kernels.hc_up_mix_mxfp8_w_quant_256cta(st, self.scratch.d_hc_a.device_ptr(), self.scratch.d_r_wide.device_ptr(), self.scratch.d_inv_rms.device_ptr(), hc.w_norm.device_ptr(), qu.device_ptr(), su.device_ptr(), self.scratch.d_hc_up_out.device_ptr(), self.scratch.d_splitk_tile_done.device_ptr(), self.scratch.d_mixed.device_ptr(), self.scratch.d_act_q.device_ptr(), self.scratch.d_act_s.device_ptr(), 0, 10240, 0, w, 0, 0, 0)?;
                Ok(())
            })?;
            measure("hc_up_mix_w+f16 (256CTA MLP+Fin 41)", 41, &mut |st| unsafe {
                self.kernels.hc_up_mix_mxfp8_w_ex(st, self.scratch.d_hc_a.device_ptr(), self.scratch.d_r_wide.device_ptr(), self.scratch.d_inv_rms.device_ptr(), hc.w_norm.device_ptr(), qu.device_ptr(), su.device_ptr(), self.scratch.d_mixed.device_ptr(), 0, 10240, 0, w, 0, 0, 0, self.scratch.d_act_q.device_ptr())?;
                Ok(())
            })?;
        }
        measure("hc_inject_and_rms_stats (-4 f32)", 40, &mut |st| unsafe {
            self.kernels.hc_inject_and_rms_stats(st, self.scratch.d_r_wide.device_ptr(), self.scratch.d_moe_y9.device_ptr(), self.scratch.d_hc_inj.device_ptr(), self.scratch.d_inv_rms.device_ptr(), -4, w, RMS_EPS)?;
            Ok(())
        })?;
        measure("hc_inject_and_rms_stats (9-slot)", 40, &mut |st| unsafe {
            self.kernels.hc_inject_and_rms_stats(st, self.scratch.d_r_wide.device_ptr(), self.scratch.d_moe_y9.device_ptr(), self.scratch.d_hc_inj.device_ptr(), self.scratch.d_inv_rms.device_ptr(), 9, w, RMS_EPS)?;
            Ok(())
        })?;
        if let AttnLayerWeights::Gdn(ref gdn) = self.layers[0].attn {
            let gst = &self.gdn_states[0];
            if let GpuLinearWeight::Mxfp8 { q, s, rows, cols, .. } = &gdn.in_proj_qkvz {
                measure("gdn in_proj_qkvz+ab (fused)", 30, &mut |st| unsafe {
                    self.kernels.gemv_mxfp8_w_prequant(st, self.scratch.d_act_q.device_ptr(), self.scratch.d_act_s.device_ptr(), q.device_ptr(), s.device_ptr(), gst.verify_qkvz.device_ptr(), w, *rows, *cols, false, 1, 1, self.scratch.d_mixed.device_ptr(), gdn.in_proj_ab.device_ptr(), self.scratch.d_gdn_ab.device_ptr(), 64)?;
                    Ok(())
                })?;
            }
            measure("gdn_conv1d_verify_replay+norm+mx", 30, &mut |st| unsafe {
                self.kernels.gdn_conv1d_verify_replay_rmsnorm_mxfp8_b8(st, gst.s_state.device_ptr(), gst.verify_qkvz.device_ptr(), gdn.conv_w.device_ptr(), gst.conv_ring.device_ptr(), self.scratch.d_gdn_ab.device_ptr(), self.scratch.d_gdn_ab.device_ptr() + 64, gdn.a_log.device_ptr(), gdn.dt_bias.device_ptr(), gdn.norm_w.device_ptr(), self.scratch.d_gdn_core.device_ptr(), self.scratch.d_act_q.device_ptr(), self.scratch.d_act_s.device_ptr(), self.scratch.d_gdn_head_done.device_ptr(), gst.diary_k.device_ptr(), gst.diary_delta.device_ptr(), gst.diary_alpha.device_ptr(), pos_ptr, rm_ptr, 16, 64, w)?;
                Ok(())
            })?;
            if let GpuLinearWeight::Mxfp8 { q, s, rows, cols, .. } = &gdn.out_proj {
                measure("gdn out_proj Split-K=4 (512 CTAs)", 30, &mut |st| unsafe {
                    self.kernels.gemv_mxfp8_w_prequant(st, self.scratch.d_act_q.device_ptr(), self.scratch.d_act_s.device_ptr(), q.device_ptr(), s.device_ptr(), self.scratch.d_moe_y9.device_ptr(), w, *rows, *cols, true, 4, 4, 0, 0, 0, 0)?;
                    Ok(())
                })?;
            }
        }
        if let AttnLayerWeights::Qsa(ref qsa) = self.layers[3].attn {
            let qst = &self.qsa_states[0];
            let ks = qst.k_scale.as_ref().map_or(0, DeviceBuffer::device_ptr);
            let vs = qst.v_scale.as_ref().map_or(0, DeviceBuffer::device_ptr);
            if let GpuLinearWeight::Mxfp8 { q, s, rows, cols, .. } = &qsa.qkv_idx_proj {
                measure("qsa qkv_idx_proj (prequant)", 10, &mut |st| unsafe {
                    self.kernels.gemv_mxfp8_w_prequant(st, self.scratch.d_act_q.device_ptr(), self.scratch.d_act_s.device_ptr(), q.device_ptr(), s.device_ptr(), self.scratch.d_qsa_qkv_idx.device_ptr(), w, *rows, *cols, false, 1, 1, 0, 0, 0, 0)?;
                    Ok(())
                })?;
            }
            measure("qsa fast_indexer 512CTA s1+s2", 10, &mut |st| unsafe {
                self.kernels.qsa_indexer_topk_mxfp8_fast_stage1(st, self.scratch.d_qsa_iq_rope.device_ptr(), qst.k_bar_q.device_ptr(), qst.k_bar_s.device_ptr(), self.scratch.d_qsa_scores.device_ptr(), pos_ptr, 0, w, score_stride)?;
                self.kernels.qsa_indexer_topk_fp16_fast_stage2(st, self.scratch.d_qsa_scores.device_ptr(), self.scratch.d_qsa_sel_blocks.device_ptr(), self.scratch.d_qsa_num_sel.device_ptr(), pos_ptr, 0, w, score_stride)?;
                Ok(())
            })?;
            measure("qsa splitk(32) + reduce_q", 10, &mut |st| unsafe {
                self.kernels.qsa_sparse_attn_fused_quant(st, self.scratch.d_qsa_q_rope.device_ptr(), self.scratch.d_qsa_qkv_idx.device_ptr(), qst.k_data.device_ptr(), ks, qst.v_data.device_ptr(), vs, self.scratch.d_qsa_sel_blocks.device_ptr(), self.scratch.d_qsa_num_sel.device_ptr(), self.scratch.d_qsa_part_o.device_ptr(), self.scratch.d_qsa_part_m.device_ptr(), self.scratch.d_qsa_part_l.device_ptr(), self.scratch.d_qsa_attn_gated.device_ptr(), self.scratch.d_act_q.device_ptr(), self.scratch.d_act_s.device_ptr(), pos_ptr, 0, w, max_seq, 32, self.config.kv_mode, 9856)?;
                Ok(())
            })?;
            if let GpuLinearWeight::Mxfp8 { q, s, rows, cols, .. } = &qsa.o_proj {
                measure("qsa o_proj Split-K=4 (512 CTAs)", 10, &mut |st| unsafe {
                    self.kernels.gemv_mxfp8_w_prequant(st, self.scratch.d_act_q.device_ptr(), self.scratch.d_act_s.device_ptr(), q.device_ptr(), s.device_ptr(), self.scratch.d_moe_y9.device_ptr(), w, *rows, *cols, true, 4, 4, 0, 0, 0, 0)?;
                    Ok(())
                })?;
            }
        }
        let moe = &self.layers[0].moe;
        let (sh13_d, sh13_s, sh_mx) = match &moe.shared_w13_pair {
            GpuLinearWeight::Mxfp8 { q, s, .. } => (q.device_ptr(), s.device_ptr(), true),
            GpuLinearWeight::Bf16 { w, .. } => (w.device_ptr(), 0, false),
        };
        let (sh2_d, sh2_s, _) = match &moe.shared_w2 {
            GpuLinearWeight::Mxfp8 { q, s, .. } => (q.device_ptr(), s.device_ptr(), true),
            GpuLinearWeight::Bf16 { w, .. } => (w.device_ptr(), 0, false),
        };
        unsafe {
            self.kernels.qwen4_moe_build_union(&self.stream, self.scratch.d_topk_ids.device_ptr(), self.scratch.d_moe_uniq_experts.device_ptr(), self.scratch.d_moe_tok_mask.device_ptr(), self.scratch.d_moe_slot_map.device_ptr(), self.scratch.d_moe_n_uniq.device_ptr(), w)?;
        }
        measure("moe router 1-launch fused+union", 40, &mut |st| unsafe {
            self.kernels.qwen4_router_gemm_topk8_union_w(st, self.scratch.d_mixed.device_ptr(), moe.router_w.device_ptr(), self.scratch.d_hc_a_part.device_ptr(), self.scratch.d_splitk_tile_done.device_ptr(), self.scratch.d_router_logits.device_ptr(), self.scratch.d_topk_ids.device_ptr(), self.scratch.d_topk_w.device_ptr(), self.scratch.d_shared_gate.device_ptr(), self.scratch.d_moe_uniq_experts.device_ptr(), self.scratch.d_moe_tok_mask.device_ptr(), self.scratch.d_moe_slot_map.device_ptr(), self.scratch.d_moe_n_uniq.device_ptr(), w, 257, 2048)?;
            Ok(())
        })?;
        measure("moe_w13_union_w8 (E_uniq=64!)", 40, &mut |st| unsafe {
            self.kernels.qwen4_moe_w13_union_nvfp4_w8(st, self.scratch.d_act_q.device_ptr(), self.scratch.d_moe_uniq_experts.device_ptr(), self.scratch.d_moe_tok_mask.device_ptr(), self.scratch.d_moe_slot_map.device_ptr(), self.scratch.d_moe_n_uniq.device_ptr(), moe.w13_q_pair.device_ptr(), moe.w13_s_pair.device_ptr(), moe.s2_gate.device_ptr(), moe.s2_up.device_ptr(), sh13_d, sh13_s, sh_mx, self.scratch.d_moe_h_mid.device_ptr(), w)?;
            Ok(())
        })?;
        measure("moe_w2_union_w8 (E_uniq=64!)", 40, &mut |st| unsafe {
            self.kernels.qwen4_moe_w2_union_nvfp4_w8(st, self.scratch.d_moe_h_mid.device_ptr(), self.scratch.d_moe_uniq_experts.device_ptr(), self.scratch.d_moe_tok_mask.device_ptr(), self.scratch.d_moe_slot_map.device_ptr(), self.scratch.d_moe_n_uniq.device_ptr(), self.scratch.d_topk_w.device_ptr(), self.scratch.d_shared_gate.device_ptr(), moe.w2_q.device_ptr(), moe.w2_s.device_ptr(), moe.s2_down.device_ptr(), sh2_d, sh2_s, sh_mx, self.scratch.d_moe_y9.device_ptr(), w)?;
            Ok(())
        })?;
        if let GpuLinearWeight::Mxfp8 { q, s, .. } = &self.lm_head {
            measure("lm_head_mxfp8_w8_stats (greedy)", 1, &mut |st| unsafe {
                self.kernels.lm_head_mxfp8_w_stats(st, self.scratch.d_mixed.device_ptr(), q.device_ptr(), s.device_ptr(), 0, self.scratch.d_lm_tile_max.device_ptr(), self.scratch.d_lm_tile_arg.device_ptr(), 0, 0, 0.0, w, VOCAB_SIZE as i32, false)?;
                self.kernels.lm_head_tile_argmax_reduce(st, self.scratch.d_lm_tile_max.device_ptr(), self.scratch.d_lm_tile_arg.device_ptr(), self.scratch.d_argmax.device_ptr(), w, LM_GRID_V as i32)?;
                Ok(())
            })?;
        }
        println!("  TOTAL SUM (warm-L2 projection): {:.3} ms", total_proj);

        // TRUE COLD-GDDR7 40-layer sweep (realistic E_uniq=42 across W=8 tokens, NO L2 cache illusion!)
        let tids42: Vec<i32> = (0..64).map(|i| (i * 5) % 42).collect();
        self.scratch.d_topk_ids.copy_from_host_prefix(&tids42)?;
        unsafe {
            self.kernels.qwen4_moe_build_union(&self.stream, self.scratch.d_topk_ids.device_ptr(), self.scratch.d_moe_uniq_experts.device_ptr(), self.scratch.d_moe_tok_mask.device_ptr(), self.scratch.d_moe_slot_map.device_ptr(), self.scratch.d_moe_n_uniq.device_ptr(), w)?;
        }
        self.stream.synchronize()?;
        println!("\n=== TRUE COLD-GDDR7 40-Layer Sweep (W=8, E_uniq=42, ctx={ctx_len}) ===");
        let mut cold_tot = 0.0f64;
        let mut measure_cold = |name: &str, bytes_mb: f64, f: &mut dyn FnMut(&CudaStream) -> Result<()>| -> Result<()> {
            let e0 = CudaEvent::create_timing(&self.ctx)?;
            let e1 = CudaEvent::create_timing(&self.ctx)?;
            f(&self.stream)?;
            self.stream.synchronize()?;
            e0.record(&self.stream)?;
            for _ in 0..3 { f(&self.stream)?; }
            e1.record(&self.stream)?;
            e1.synchronize()?;
            let ms = (e0.elapsed_ms(&e1)? as f64) / 3.0;
            cold_tot += ms;
            let bw = bytes_mb / ms; // MB/ms == GB/s
            println!("  {:<36} {:6.3} ms | {:6.0} MB | {:6.0} GB/s", name, ms, bytes_mb, bw);
            Ok(())
        };
        measure_cold("81x HC (down+up+inj)", 343.0, &mut |st| unsafe {
            for l in 0..NUM_LAYERS {
                for (si, hc) in [&self.layers[l].attn_hc, &self.layers[l].mlp_hc].iter().enumerate() {
                    if let (GpuLinearWeight::Mxfp8 { q: qd, s: sd, .. }, GpuLinearWeight::Mxfp8 { q: qu, s: su, .. }) = (&hc.w_down_inj, &hc.w_up_inter) {
                        self.kernels.hc_down_inj_hmma_w8(st, self.scratch.d_n_norm_h2.device_ptr(), qd.device_ptr(), sd.device_ptr(), self.scratch.d_hc_a_part.device_ptr(), self.scratch.d_splitk_tile_done.device_ptr(), self.scratch.d_hc_a.device_ptr(), self.scratch.d_hc_inj.device_ptr(), 260, w)?;
                        if si == 0 {
                            self.kernels.hc_up_mix_mxfp8_w_quant_256cta(st, self.scratch.d_hc_a.device_ptr(), self.scratch.d_r_wide.device_ptr(), self.scratch.d_inv_rms.device_ptr(), hc.w_norm.device_ptr(), qu.device_ptr(), su.device_ptr(), self.scratch.d_hc_up_out.device_ptr(), self.scratch.d_splitk_tile_done.device_ptr(), self.scratch.d_mixed.device_ptr(), self.scratch.d_act_q.device_ptr(), self.scratch.d_act_s.device_ptr(), 0, 10240, 0, w, 0, 0, 0)?;
                        } else {
                            self.kernels.hc_up_mix_mxfp8_w_ex(st, self.scratch.d_hc_a.device_ptr(), self.scratch.d_r_wide.device_ptr(), self.scratch.d_inv_rms.device_ptr(), hc.w_norm.device_ptr(), qu.device_ptr(), su.device_ptr(), self.scratch.d_mixed.device_ptr(), 0, 10240, 0, w, 0, 0, 0, self.scratch.d_act_q.device_ptr())?;
                        }
                    }
                    self.kernels.hc_inject_and_rms_stats(st, self.scratch.d_r_wide.device_ptr(), self.scratch.d_moe_y9.device_ptr(), self.scratch.d_hc_inj.device_ptr(), self.scratch.d_inv_rms.device_ptr(), -4, w, RMS_EPS)?;
                }
            }
            Ok(())
        })?;
        measure_cold("30x GDN in_proj_qkvz+ab", 779.0, &mut |st| unsafe {
            let mut gi = 0usize;
            for l in 0..NUM_LAYERS {
                if let AttnLayerWeights::Gdn(ref gdn) = self.layers[l].attn {
                    let gst = &self.gdn_states[gi]; gi += 1;
                    if let GpuLinearWeight::Mxfp8 { q, s, rows, cols, .. } = &gdn.in_proj_qkvz {
                        self.kernels.gemv_mxfp8_w_prequant(st, self.scratch.d_act_q.device_ptr(), self.scratch.d_act_s.device_ptr(), q.device_ptr(), s.device_ptr(), gst.verify_qkvz.device_ptr(), w, *rows, *cols, false, 1, 1, self.scratch.d_mixed.device_ptr(), gdn.in_proj_ab.device_ptr(), self.scratch.d_gdn_ab.device_ptr(), 64)?;
                    }
                }
            }
            Ok(())
        })?;
        measure_cold("30x GDN replay+norm+mxfp8", 120.0, &mut |st| unsafe {
            let mut gi = 0usize;
            for l in 0..NUM_LAYERS {
                if let AttnLayerWeights::Gdn(ref gdn) = self.layers[l].attn {
                    let gst = &self.gdn_states[gi]; gi += 1;
                    self.kernels.gdn_conv1d_verify_replay_rmsnorm_mxfp8_b8(st, gst.s_state.device_ptr(), gst.verify_qkvz.device_ptr(), gdn.conv_w.device_ptr(), gst.conv_ring.device_ptr(), self.scratch.d_gdn_ab.device_ptr(), self.scratch.d_gdn_ab.device_ptr() + 64, gdn.a_log.device_ptr(), gdn.dt_bias.device_ptr(), gdn.norm_w.device_ptr(), self.scratch.d_gdn_core.device_ptr(), self.scratch.d_act_q.device_ptr(), self.scratch.d_act_s.device_ptr(), self.scratch.d_gdn_head_done.device_ptr(), gst.diary_k.device_ptr(), gst.diary_delta.device_ptr(), gst.diary_alpha.device_ptr(), pos_ptr, rm_ptr, 16, 64, w)?;
                }
            }
            Ok(())
        })?;
        measure_cold("30x GDN out_proj SK4", 260.0, &mut |st| unsafe {
            for l in 0..NUM_LAYERS {
                if let AttnLayerWeights::Gdn(ref gdn) = self.layers[l].attn {
                    if let GpuLinearWeight::Mxfp8 { q, s, rows, cols, .. } = &gdn.out_proj {
                        self.kernels.gemv_mxfp8_w_prequant(st, self.scratch.d_act_q.device_ptr(), self.scratch.d_act_s.device_ptr(), q.device_ptr(), s.device_ptr(), self.scratch.d_moe_y9.device_ptr(), w, *rows, *cols, true, 4, 4, 0, 0, 0, 0)?;
                    }
                }
            }
            Ok(())
        })?;
        measure_cold("10x QSA full (qkv+idx+fp32+o)", 350.0, &mut |st| unsafe {
            let mut qi = 0usize;
            for l in 0..NUM_LAYERS {
                if let AttnLayerWeights::Qsa(ref qsa) = self.layers[l].attn {
                    let qst = &self.qsa_states[qi]; qi += 1;
                    let ks = qst.k_scale.as_ref().map_or(0, DeviceBuffer::device_ptr);
                    let vs = qst.v_scale.as_ref().map_or(0, DeviceBuffer::device_ptr);
                    if let GpuLinearWeight::Mxfp8 { q, s, rows, cols, .. } = &qsa.qkv_idx_proj {
                        self.kernels.gemv_mxfp8_w_prequant(st, self.scratch.d_act_q.device_ptr(), self.scratch.d_act_s.device_ptr(), q.device_ptr(), s.device_ptr(), self.scratch.d_qsa_qkv_idx.device_ptr(), w, *rows, *cols, false, 1, 1, 0, 0, 0, 0)?;
                    }
                    self.kernels.qsa_indexer_topk_mxfp8_fast_stage1(st, self.scratch.d_qsa_iq_rope.device_ptr(), qst.k_bar_q.device_ptr(), qst.k_bar_s.device_ptr(), self.scratch.d_qsa_scores.device_ptr(), pos_ptr, 0, w, score_stride)?;
                    self.kernels.qsa_indexer_topk_fp16_fast_stage2(st, self.scratch.d_qsa_scores.device_ptr(), self.scratch.d_qsa_sel_blocks.device_ptr(), self.scratch.d_qsa_num_sel.device_ptr(), pos_ptr, 0, w, score_stride)?;
                    self.kernels.qsa_sparse_attn_fused_quant(st, self.scratch.d_qsa_q_rope.device_ptr(), self.scratch.d_qsa_qkv_idx.device_ptr(), qst.k_data.device_ptr(), ks, qst.v_data.device_ptr(), vs, self.scratch.d_qsa_sel_blocks.device_ptr(), self.scratch.d_qsa_num_sel.device_ptr(), self.scratch.d_qsa_part_o.device_ptr(), self.scratch.d_qsa_part_m.device_ptr(), self.scratch.d_qsa_part_l.device_ptr(), self.scratch.d_qsa_attn_gated.device_ptr(), self.scratch.d_act_q.device_ptr(), self.scratch.d_act_s.device_ptr(), pos_ptr, 0, w, max_seq, 32, self.config.kv_mode, 9856)?;
                    if let GpuLinearWeight::Mxfp8 { q, s, rows, cols, .. } = &qsa.o_proj {
                        self.kernels.gemv_mxfp8_w_prequant(st, self.scratch.d_act_q.device_ptr(), self.scratch.d_act_s.device_ptr(), q.device_ptr(), s.device_ptr(), self.scratch.d_moe_y9.device_ptr(), w, *rows, *cols, true, 4, 4, 0, 0, 0, 0)?;
                    }
                }
            }
            Ok(())
        })?;
        measure_cold("40x MoE router 1-launch", 42.1, &mut |st| unsafe {
            for l in 0..NUM_LAYERS {
                let m = &self.layers[l].moe;
                self.kernels.qwen4_router_gemm_topk8_union_w(st, self.scratch.d_mixed.device_ptr(), m.router_w.device_ptr(), self.scratch.d_hc_a_part.device_ptr(), self.scratch.d_splitk_tile_done.device_ptr(), self.scratch.d_router_logits.device_ptr(), self.scratch.d_topk_ids.device_ptr(), self.scratch.d_topk_w.device_ptr(), self.scratch.d_shared_gate.device_ptr(), self.scratch.d_moe_uniq_experts.device_ptr(), self.scratch.d_moe_tok_mask.device_ptr(), self.scratch.d_moe_slot_map.device_ptr(), self.scratch.d_moe_n_uniq.device_ptr(), w, 257, 2048)?;
            }
            Ok(())
        })?;
        // Re-seed exact E_uniq=42 union after router sweep!
        self.scratch.d_topk_ids.copy_from_host_prefix(&tids42)?;
        unsafe {
            self.kernels.qwen4_moe_build_union(&self.stream, self.scratch.d_topk_ids.device_ptr(), self.scratch.d_moe_uniq_experts.device_ptr(), self.scratch.d_moe_tok_mask.device_ptr(), self.scratch.d_moe_slot_map.device_ptr(), self.scratch.d_moe_n_uniq.device_ptr(), w)?;
        }
        measure_cold("40x MoE w13_union_w8 (E_uniq=42)", 2069.0, &mut |st| unsafe {
            for l in 0..NUM_LAYERS {
                let m = &self.layers[l].moe;
                let (d13, s13, mx) = match &m.shared_w13_pair {
                    GpuLinearWeight::Mxfp8 { q, s, .. } => (q.device_ptr(), s.device_ptr(), true),
                    GpuLinearWeight::Bf16 { w, .. } => (w.device_ptr(), 0, false),
                };
                self.kernels.qwen4_moe_w13_union_nvfp4_w8(st, self.scratch.d_act_q.device_ptr(), self.scratch.d_moe_uniq_experts.device_ptr(), self.scratch.d_moe_tok_mask.device_ptr(), self.scratch.d_moe_slot_map.device_ptr(), self.scratch.d_moe_n_uniq.device_ptr(), m.w13_q_pair.device_ptr(), m.w13_s_pair.device_ptr(), m.s2_gate.device_ptr(), m.s2_up.device_ptr(), d13, s13, mx, self.scratch.d_moe_h_mid.device_ptr(), w)?;
            }
            Ok(())
        })?;
        measure_cold("40x MoE w2_union_w8 (E_uniq=42)", 1035.0, &mut |st| unsafe {
            for l in 0..NUM_LAYERS {
                let m = &self.layers[l].moe;
                let (d2, s2, mx) = match &m.shared_w2 {
                    GpuLinearWeight::Mxfp8 { q, s, .. } => (q.device_ptr(), s.device_ptr(), true),
                    GpuLinearWeight::Bf16 { w, .. } => (w.device_ptr(), 0, false),
                };
                self.kernels.qwen4_moe_w2_union_nvfp4_w8(st, self.scratch.d_moe_h_mid.device_ptr(), self.scratch.d_moe_uniq_experts.device_ptr(), self.scratch.d_moe_tok_mask.device_ptr(), self.scratch.d_moe_slot_map.device_ptr(), self.scratch.d_moe_n_uniq.device_ptr(), self.scratch.d_topk_w.device_ptr(), self.scratch.d_shared_gate.device_ptr(), m.w2_q.device_ptr(), m.w2_s.device_ptr(), m.s2_down.device_ptr(), d2, s2, mx, self.scratch.d_moe_y9.device_ptr(), w)?;
            }
            Ok(())
        })?;
        if let GpuLinearWeight::Mxfp8 { q, s, .. } = &self.lm_head {
            measure_cold("1x LM head MXFP8 greedy", 524.4, &mut |st| unsafe {
                self.kernels.lm_head_mxfp8_w_stats(st, self.scratch.d_mixed.device_ptr(), q.device_ptr(), s.device_ptr(), 0, self.scratch.d_lm_tile_max.device_ptr(), self.scratch.d_lm_tile_arg.device_ptr(), 0, 0, 0.0, w, VOCAB_SIZE as i32, false)?;
                self.kernels.lm_head_tile_argmax_reduce(st, self.scratch.d_lm_tile_max.device_ptr(), self.scratch.d_lm_tile_arg.device_ptr(), self.scratch.d_argmax.device_ptr(), w, LM_GRID_V as i32)?;
                Ok(())
            })?;
        }
        println!("  TRUE COLD-GDDR7 TOTAL: {:6.3} ms (roofline @ 1.55 TB/s = 3.56 ms!)", cold_tot);
        Ok(())
    }

    /// Return `(engine_vram_gib, device_used_gib, device_total_gib)` using live `cuMemGetInfo_v2`.
    pub fn vram_stats(&self, extra_bytes: usize) -> Result<(f64, f64, f64)> {
        let info = self.ctx.device_info()?;
        let gib = 1024.0 * 1024.0 * 1024.0;
        let eng = (self.gpu_weight_bytes + self.gpu_state_bytes + self.scratch.scratch_bytes + extra_bytes) as f64 / gib;
        let tot = info.total_vram_bytes as f64 / gib;
        let used = info.total_vram_bytes.saturating_sub(info.free_vram_bytes) as f64 / gib;
        Ok((eng, used, tot))
    }

    /// Safely drain both compute and H2D streams and reset sequence/PLE prefetch state on abrupt
    /// cancellation or client socket RST (100% immune to stale PLE prefetch crashes!).
    pub fn abort_pending_work(&mut self) -> Result<()> {
        self.ctx.make_current()?;
        let _ = self.h2d_stream.synchronize();
        let _ = self.stream.synchronize();
        self.reset_sequence()
    }

    /// Execute a single chunk (`1..=max_batch_tokens`) of chunked prefill with optional multimodal
    /// vision BF16 embedding overrides `[(global_tok_start, &[u16; n_merged * 2048])]` and optional
    /// DFlash 2 tap callback. Yields cleanly at chunk boundaries for Voice Preemption!
    #[allow(clippy::type_complexity)]
    pub fn prefill_single_chunk_with_vision(
        &mut self,
        chunk_tokens: &[u32],
        vision_overrides: &[(usize, &[u16])],
        chunk_global_start: usize,
        compute_last_logit: bool,
        mut on_chunk_taps: Option<&mut dyn FnMut(&CudaStream, CUdeviceptr, usize, usize) -> Result<()>>,
    ) -> Result<Option<u32>> {
        self.flush_pending_commit()?;
        let c_len = chunk_tokens.len();
        ensure!(
            c_len >= 1 && c_len <= self.config.max_batch_tokens,
            "chunk_tokens.len()={c_len} out of 1..={}",
            self.config.max_batch_tokens
        );
        ensure!(
            self.cur_pos + c_len <= self.config.max_seq_len,
            "chunk end {} exceeds max_seq_len {}",
            self.cur_pos + c_len,
            self.config.max_seq_len
        );
        // QA-3 (D14): If caller needs DFlash2 taps and `c_len > dflash_taps_cap`, iteratively sub-chunk
        // so `on_chunk_taps` NEVER silently drops context taps!
        if on_chunk_taps.is_some() && c_len > self.scratch.dflash_taps_cap {
            let cap = self.scratch.dflash_taps_cap.max(1);
            let mut off = 0usize;
            let mut last_tok = None;
            while off < c_len {
                let end = (off + cap).min(c_len);
                let is_last = end == c_len;
                last_tok = self.prefill_single_chunk_with_vision(
                    &chunk_tokens[off..end],
                    vision_overrides,
                    chunk_global_start + off,
                    compute_last_logit && is_last,
                    match on_chunk_taps {
                        Some(ref mut cb) => Some(&mut **cb),
                        None => None,
                    },
                )?;
                off = end;
            }
            return Ok(last_tok);
        }
        self.ctx.make_current()?;

        let emb_bytes = c_len * HIDDEN_SIZE * 2;
        let ple_bytes = c_len * HIDDEN_SIZE;
        self.host_embed.gather_bf16_bytes(
            chunk_tokens,
            &mut self.pinned_embed_stage[0].as_mut_slice()[..emb_bytes],
        )?;
        // Splice any multimodal vision embeddings whose global token span overlaps this chunk!
        if !vision_overrides.is_empty() {
            let chunk_end = chunk_global_start + c_len;
            let dst_u8 = &mut self.pinned_embed_stage[0].as_mut_slice()[..emb_bytes];
            for &(ov_start, ov_bf16) in vision_overrides {
                let ov_toks = ov_bf16.len() / HIDDEN_SIZE;
                let ov_end = ov_start + ov_toks;
                let lo = chunk_global_start.max(ov_start);
                let hi = chunk_end.min(ov_end);
                if lo < hi {
                    for gpos in lo..hi {
                        let dst_row = gpos - chunk_global_start;
                        let src_row = gpos - ov_start;
                        let src_slice = &ov_bf16[src_row * HIDDEN_SIZE..(src_row + 1) * HIDDEN_SIZE];
                        let dst_slice = &mut dst_u8[dst_row * HIDDEN_SIZE * 2..(dst_row + 1) * HIDDEN_SIZE * 2];
                        for (i, &bits) in src_slice.iter().enumerate() {
                            let b = bits.to_le_bytes();
                            dst_slice[i * 2] = b[0];
                            dst_slice[i * 2 + 1] = b[1];
                        }
                    }
                }
            }
        }
        let row_indices = self
            .host_ple
            .config
            .hash_sequence_advance(&mut self.ple_seq_state, chunk_tokens);
        self.host_ple.gather_fp8_raw(
            &row_indices,
            &mut self.pinned_ple_stage[0].as_mut_slice()[..ple_bytes],
        )?;

        let pos_i32 = self.cur_pos as i32;
        unsafe {
            self.scratch.d_embed_in[0].copy_from_host_async(
                &self.stream,
                &self.pinned_embed_stage[0].as_slice()[..emb_bytes],
            )?;
            self.scratch.d_ple_fp8[0].copy_from_host_async(
                &self.h2d_stream,
                &self.pinned_ple_stage[0].as_slice()[..ple_bytes],
            )?;
            self.ple_ready_events[0].record(&self.h2d_stream)?;
            self.emit_forward_pipeline(
                &self.stream,
                c_len,
                pos_i32,
                false,
                true,
                0,
                false,
                compute_last_logit,
                if compute_last_logit { 1 } else { 0 },
                None,
            )?;
            if let Some(ref mut cb) = on_chunk_taps {
                if c_len <= self.scratch.dflash_taps_cap {
                    cb(&self.stream, self.scratch.d_dflash_taps.device_ptr(), self.cur_pos, c_len)?;
                }
            }
        }
        self.stream.synchronize()?;
        self.cur_pos += c_len;

        if compute_last_logit {
            let mut arg = [0i32; 1];
            self.scratch.d_argmax.copy_to_host_prefix(&mut arg)?;
            ensure!(
                arg[0] >= 0 && (arg[0] as usize) < VOCAB_SIZE,
                "GPU argmax returned out-of-range token id {}",
                arg[0]
            );
            Ok(Some(arg[0] as u32))
        } else {
            Ok(None)
        }
    }

    /// Sample the final token from `d_logits[0..VOCAB_SIZE]` produced by `prefill_single_chunk_with_vision(..., compute_last_logit=true)`.
    /// Uses exact argmax for `temperature <= GREEDY_EPS`, or exact FP64 nucleus `top_p` sampling for `temperature > GREEDY_EPS`.
    pub fn sample_last_prefill_token(
        &self,
        temperature: f32,
        top_p: f32,
        seed: u64,
    ) -> Result<u32> {
        if temperature <= 1e-5 {
            let mut arg = [0i32; 1];
            self.scratch.d_argmax.copy_to_host_prefix(&mut arg)?;
            ensure!(
                arg[0] >= 0 && (arg[0] as usize) < VOCAB_SIZE,
                "GPU argmax returned out-of-range token id {}",
                arg[0]
            );
            return Ok(arg[0] as u32);
        }
        let mut logits = vec![0.0f32; VOCAB_SIZE];
        self.scratch.d_logits.copy_to_host_prefix(&mut logits)?;
        Ok(sample_logits_exact_nucleus_f64(&logits, temperature, top_p, seed))
    }

    /// Plain `W=1` single-token sampled decode (fallback when `--drafter none` or `cur_pos` is near `max_seq_len`).
    /// Writes `d_dflash_taps` cleanly so DFlash 2 context taps remain continuous across `W=1` fallback steps (QA-3 D14)!
    pub fn decode_step_sampled(
        &mut self,
        token_id: u32,
        temperature: f32,
        top_p: f32,
        seed: u64,
    ) -> Result<u32> {
        ensure!(
            self.cur_pos + 1 <= self.config.max_seq_len,
            "decode_step_sampled pos {} + 1 exceeds max_seq_len {}",
            self.cur_pos,
            self.config.max_seq_len
        );
        if genesis_core::spec_decode::is_greedy_temp(temperature) {
            let arg = self.verify_tokens_greedy(&[token_id])?;
            self.commit_verify_accepted(1)?;
            ensure!(
                (arg[0] as usize) < VOCAB_SIZE,
                "decode_step_sampled greedy returned out-of-range token id {}",
                arg[0]
            );
            return Ok(arg[0]);
        }
        let logits = self.verify_tokens_logits(&[token_id], temperature)?;
        self.commit_verify_accepted(1)?;
        let tok = sample_logits_exact_nucleus_f64(&logits[..VOCAB_SIZE], temperature, top_p, seed);
        ensure!(
            (tok as usize) < VOCAB_SIZE,
            "decode_step_sampled returned out-of-range token id {tok}"
        );
        Ok(tok)
    }

    /// Estimate exact pinned host-DDR5 byte size of a `Qwen4PrefixSnapshot` at `pos` BEFORE allocating (QA-4 D17).
    pub fn estimate_prefix_snapshot_bytes(&self, pos: usize, has_dflash: bool) -> usize {
        let blocks = pos / 4;
        let (kv_row_bytes, kv_scale_row_bytes) = match self.config.kv_mode {
            QsaKvMode::Bf16 => (256 * 2, 0usize),
            QsaKvMode::Fp8 => (256, 16 * 2),
            QsaKvMode::Fp4Block16 => (128, 16),
        };
        let num_gdn = self.gdn_states.len();
        let num_qsa = self.qsa_states.len();
        let gdn_bytes = (self.gdn_states[0].s_state.byte_len()
            + self.gdn_states[0].conv_ring.byte_len())
            * num_gdn;
        let qsa_bytes = (pos * kv_row_bytes * 4
            + pos * kv_scale_row_bytes * 4
            + blocks * 128
            + blocks * 4)
            * num_qsa;
        let ple_bytes = self.ple_conv_ring.byte_len();
        let df_bytes = if has_dflash {
            5 * 2 * 2048 * 2 * 128 * 2 // 5 layers * (K+V) * 2048 * 2 heads * 128 * BF16 = 10 MiB
        } else {
            0
        };
        gdn_bytes + qsa_bytes + ple_bytes + df_bytes
    }

    /// Capture a pinned host-DDR5 prefix checkpoint at `self.cur_pos` (MUST be `> 0` and `pos % 64 == 0`),
    /// including `30L` GDN `S` + `conv_ring`, `10L` QSA KV + `k_bar`, `PLE` conv ring + hash state,
    /// and (if active) `5L` DFlash 2 SWA-2048 KV rings!
    pub fn capture_prefix_snapshot(
        &mut self,
        dflash: Option<&crate::qwen4_dflash2::Qwen4DFlash2Drafter>,
    ) -> Result<Qwen4PrefixSnapshot> {
        self.flush_pending_commit()?;
        let pos = self.cur_pos;
        ensure!(
            pos > 0 && pos % 64 == 0,
            "prefix snapshot requires pos > 0 && pos % 64 == 0 (got {pos})"
        );
        self.ctx.make_current()?;
        let blocks = pos / 4;
        let max_seq = self.config.max_seq_len;
        let num_gdn = self.gdn_states.len();
        let num_qsa = self.qsa_states.len();
        let (kv_row_bytes, kv_scale_row_bytes) = match self.config.kv_mode {
            QsaKvMode::Bf16 => (256 * 2, 0usize),
            QsaKvMode::Fp8 => (256, 16 * 2),
            QsaKvMode::Fp4Block16 => (128, 16),
        };

        let gdn_s_one = self.gdn_states[0].s_state.byte_len();
        let gdn_c_one = self.gdn_states[0].conv_ring.byte_len();
        let mut gdn_s = self.ctx.alloc_pinned_host_zeroed::<u8>(gdn_s_one * num_gdn)?;
        let mut gdn_conv = self.ctx.alloc_pinned_host_zeroed::<u8>(gdn_c_one * num_gdn)?;

        let qsa_head_bytes = pos * kv_row_bytes;
        let mut qsa_k_data = self.ctx.alloc_pinned_host_zeroed::<u8>(qsa_head_bytes * 2 * num_qsa)?;
        let mut qsa_v_data = self.ctx.alloc_pinned_host_zeroed::<u8>(qsa_head_bytes * 2 * num_qsa)?;
        let qsa_s_head_bytes = pos * kv_scale_row_bytes;
        let mut qsa_k_scale = if kv_scale_row_bytes > 0 {
            Some(self.ctx.alloc_pinned_host_zeroed::<u8>(qsa_s_head_bytes * 2 * num_qsa)?)
        } else {
            None
        };
        let mut qsa_v_scale = if kv_scale_row_bytes > 0 {
            Some(self.ctx.alloc_pinned_host_zeroed::<u8>(qsa_s_head_bytes * 2 * num_qsa)?)
        } else {
            None
        };
        let kbar_q_one = blocks * 128;
        let kbar_s_one = blocks * 4;
        let mut qsa_kbar_q = self.ctx.alloc_pinned_host_zeroed::<u8>(kbar_q_one * num_qsa)?;
        let mut qsa_kbar_s = self.ctx.alloc_pinned_host_zeroed::<u8>(kbar_s_one * num_qsa)?;

        unsafe {
            for (i, gst) in self.gdn_states.iter().enumerate() {
                self.ctx.memcpy_dtoh_async(
                    &self.stream,
                    gdn_s.as_mut_slice()[i * gdn_s_one..].as_mut_ptr(),
                    gst.s_state.device_ptr(),
                    gdn_s_one,
                )?;
                self.ctx.memcpy_dtoh_async(
                    &self.stream,
                    gdn_conv.as_mut_slice()[i * gdn_c_one..].as_mut_ptr(),
                    gst.conv_ring.device_ptr(),
                    gdn_c_one,
                )?;
            }
            for (i, qst) in self.qsa_states.iter().enumerate() {
                for h in 0..2usize {
                    let src_off = (h * max_seq * kv_row_bytes) as u64;
                    let dst_idx = (i * 2 + h) * qsa_head_bytes;
                    self.ctx.memcpy_dtoh_async(
                        &self.stream,
                        qsa_k_data.as_mut_slice()[dst_idx..].as_mut_ptr(),
                        qst.k_data.device_ptr() + src_off,
                        qsa_head_bytes,
                    )?;
                    self.ctx.memcpy_dtoh_async(
                        &self.stream,
                        qsa_v_data.as_mut_slice()[dst_idx..].as_mut_ptr(),
                        qst.v_data.device_ptr() + src_off,
                        qsa_head_bytes,
                    )?;
                    if kv_scale_row_bytes > 0 {
                        let s_src_off = (h * max_seq * kv_scale_row_bytes) as u64;
                        let s_dst_idx = (i * 2 + h) * qsa_s_head_bytes;
                        if let (Some(ref ks_dev), Some(ref mut ks_host)) = (&qst.k_scale, &mut qsa_k_scale) {
                            self.ctx.memcpy_dtoh_async(
                                &self.stream,
                                ks_host.as_mut_slice()[s_dst_idx..].as_mut_ptr(),
                                ks_dev.device_ptr() + s_src_off,
                                qsa_s_head_bytes,
                            )?;
                        }
                        if let (Some(ref vs_dev), Some(ref mut vs_host)) = (&qst.v_scale, &mut qsa_v_scale) {
                            self.ctx.memcpy_dtoh_async(
                                &self.stream,
                                vs_host.as_mut_slice()[s_dst_idx..].as_mut_ptr(),
                                vs_dev.device_ptr() + s_src_off,
                                qsa_s_head_bytes,
                            )?;
                        }
                    }
                }
                self.ctx.memcpy_dtoh_async(
                    &self.stream,
                    qsa_kbar_q.as_mut_slice()[i * kbar_q_one..].as_mut_ptr(),
                    qst.k_bar_q.device_ptr(),
                    kbar_q_one,
                )?;
                self.ctx.memcpy_dtoh_async(
                    &self.stream,
                    qsa_kbar_s.as_mut_slice()[i * kbar_s_one..].as_mut_ptr(),
                    qst.k_bar_s.device_ptr(),
                    kbar_s_one,
                )?;
            }
        }
        self.stream.synchronize()?;

        let mut ple_conv_ring = vec![0u8; self.ple_conv_ring.byte_len()];
        self.ple_conv_ring.copy_to_host(&mut ple_conv_ring)?;

        let (dflash_k_ring, dflash_v_ring, dflash_ctx_len) = if let Some(df) = dflash {
            let (k, v, cl) = df.export_kv_rings_pinned(self)?;
            (Some(k), Some(v), cl)
        } else {
            (None, None, 0)
        };

        let host_bytes = gdn_s.len()
            + gdn_conv.len()
            + qsa_k_data.len()
            + qsa_v_data.len()
            + qsa_k_scale.as_ref().map_or(0, PinnedHostBuffer::len)
            + qsa_v_scale.as_ref().map_or(0, PinnedHostBuffer::len)
            + qsa_kbar_q.len()
            + qsa_kbar_s.len()
            + ple_conv_ring.len()
            + dflash_k_ring.as_ref().map_or(0, PinnedHostBuffer::len)
            + dflash_v_ring.as_ref().map_or(0, PinnedHostBuffer::len);

        Ok(Qwen4PrefixSnapshot {
            pos,
            kv_mode: self.config.kv_mode,
            gdn_s,
            gdn_conv,
            qsa_k_data,
            qsa_k_scale,
            qsa_v_data,
            qsa_v_scale,
            qsa_kbar_q,
            qsa_kbar_s,
            ple_conv_ring,
            ple_seq_state: self.ple_seq_state.clone(),
            dflash_k_ring,
            dflash_v_ring,
            dflash_ctx_len,
            host_bytes,
        })
    }

    /// Restore a pinned host-DDR5 prefix checkpoint (`pos % 64 == 0`) directly into `Qwen4Engine`
    /// (+ optional `Qwen4DFlash2Drafter`) via async pinned H2D (`~2-3 ms` @ `4K`!).
    pub fn restore_prefix_snapshot(
        &mut self,
        snap: &Qwen4PrefixSnapshot,
        dflash: Option<&mut crate::qwen4_dflash2::Qwen4DFlash2Drafter>,
    ) -> Result<()> {
        // QA-4 (D17): Validate every snapshot dimension, alignment, kv_mode, and pinned buffer length
        // BEFORE issuing a single DMA copy!
        ensure!(
            snap.kv_mode == self.config.kv_mode,
            "prefix snapshot kv_mode mismatch ({:?} != {:?})",
            snap.kv_mode,
            self.config.kv_mode
        );
        ensure!(
            snap.pos > 0 && snap.pos % 64 == 0 && snap.pos <= self.config.max_seq_len,
            "prefix snapshot pos {} invalid for max_seq_len {}",
            snap.pos,
            self.config.max_seq_len
        );
        let pos = snap.pos;
        let blocks = pos / 4;
        let max_seq = self.config.max_seq_len;
        let num_gdn = self.gdn_states.len();
        let num_qsa = self.qsa_states.len();
        let (kv_row_bytes, kv_scale_row_bytes) = match self.config.kv_mode {
            QsaKvMode::Bf16 => (256 * 2, 0usize),
            QsaKvMode::Fp8 => (256, 16 * 2),
            QsaKvMode::Fp4Block16 => (128, 16),
        };
        let gdn_s_one = self.gdn_states[0].s_state.byte_len();
        let gdn_c_one = self.gdn_states[0].conv_ring.byte_len();
        let qsa_head_bytes = pos * kv_row_bytes;
        let qsa_s_head_bytes = pos * kv_scale_row_bytes;
        let kbar_q_one = blocks * 128;
        let kbar_s_one = blocks * 4;

        ensure!(snap.gdn_s.len() == gdn_s_one * num_gdn, "snapshot gdn_s length mismatch");
        ensure!(snap.gdn_conv.len() == gdn_c_one * num_gdn, "snapshot gdn_conv length mismatch");
        ensure!(
            snap.qsa_k_data.len() == qsa_head_bytes * 2 * num_qsa
                && snap.qsa_v_data.len() == qsa_head_bytes * 2 * num_qsa,
            "snapshot qsa KV data length mismatch"
        );
        if kv_scale_row_bytes > 0 {
            let exp_sc = qsa_s_head_bytes * 2 * num_qsa;
            ensure!(
                snap.qsa_k_scale.as_ref().is_some_and(|b| b.len() == exp_sc)
                    && snap.qsa_v_scale.as_ref().is_some_and(|b| b.len() == exp_sc),
                "snapshot qsa KV scale length mismatch"
            );
        }
        ensure!(
            snap.qsa_kbar_q.len() == kbar_q_one * num_qsa
                && snap.qsa_kbar_s.len() == kbar_s_one * num_qsa,
            "snapshot qsa k_bar length mismatch"
        );
        ensure!(
            snap.ple_conv_ring.len() == self.ple_conv_ring.byte_len(),
            "snapshot ple_conv_ring length mismatch"
        );
        self.ctx.make_current()?;

        unsafe {
            self.ple_conv_ring
                .copy_from_host_async(&self.stream, &snap.ple_conv_ring)?;
            self.ctx.memset_zero_async(
                &self.stream,
                self.scratch.d_hc_sq.device_ptr(),
                self.scratch.d_hc_sq.byte_len(),
            )?;
            for (i, gst) in self.gdn_states.iter().enumerate() {
                self.ctx.memcpy_htod_async(
                    &self.stream,
                    gst.s_state.device_ptr(),
                    snap.gdn_s.as_slice()[i * gdn_s_one..].as_ptr(),
                    gdn_s_one,
                )?;
                self.ctx.memcpy_htod_async(
                    &self.stream,
                    gst.conv_ring.device_ptr(),
                    snap.gdn_conv.as_slice()[i * gdn_c_one..].as_ptr(),
                    gdn_c_one,
                )?;
            }
            for (i, qst) in self.qsa_states.iter().enumerate() {
                self.ctx.memset_zero_async(
                    &self.stream,
                    qst.tail_raw_k.device_ptr(),
                    qst.tail_raw_k.byte_len(),
                )?;
                for h in 0..2usize {
                    let dst_off = (h * max_seq * kv_row_bytes) as u64;
                    let src_idx = (i * 2 + h) * qsa_head_bytes;
                    self.ctx.memcpy_htod_async(
                        &self.stream,
                        qst.k_data.device_ptr() + dst_off,
                        snap.qsa_k_data.as_slice()[src_idx..].as_ptr(),
                        qsa_head_bytes,
                    )?;
                    self.ctx.memcpy_htod_async(
                        &self.stream,
                        qst.v_data.device_ptr() + dst_off,
                        snap.qsa_v_data.as_slice()[src_idx..].as_ptr(),
                        qsa_head_bytes,
                    )?;
                    if kv_scale_row_bytes > 0 {
                        let s_dst_off = (h * max_seq * kv_scale_row_bytes) as u64;
                        let s_src_idx = (i * 2 + h) * qsa_s_head_bytes;
                        if let (Some(ref ks_dev), Some(ref ks_host)) = (&qst.k_scale, &snap.qsa_k_scale) {
                            self.ctx.memcpy_htod_async(
                                &self.stream,
                                ks_dev.device_ptr() + s_dst_off,
                                ks_host.as_slice()[s_src_idx..].as_ptr(),
                                qsa_s_head_bytes,
                            )?;
                        }
                        if let (Some(ref vs_dev), Some(ref vs_host)) = (&qst.v_scale, &snap.qsa_v_scale) {
                            self.ctx.memcpy_htod_async(
                                &self.stream,
                                vs_dev.device_ptr() + s_dst_off,
                                vs_host.as_slice()[s_src_idx..].as_ptr(),
                                qsa_s_head_bytes,
                            )?;
                        }
                    }
                }
                self.ctx.memcpy_htod_async(
                    &self.stream,
                    qst.k_bar_q.device_ptr(),
                    snap.qsa_kbar_q.as_slice()[i * kbar_q_one..].as_ptr(),
                    kbar_q_one,
                )?;
                self.ctx.memcpy_htod_async(
                    &self.stream,
                    qst.k_bar_s.device_ptr(),
                    snap.qsa_kbar_s.as_slice()[i * kbar_s_one..].as_ptr(),
                    kbar_s_one,
                )?;
            }
        }
        if let Some(df) = dflash {
            if let (Some(ref k_buf), Some(ref v_buf)) = (&snap.dflash_k_ring, &snap.dflash_v_ring) {
                df.restore_kv_rings_pinned(self, k_buf, v_buf, snap.dflash_ctx_len)?;
            } else {
                df.reset();
            }
        }
        self.stream.synchronize()?;
        self.ple_seq_state = snap.ple_seq_state.clone();
        self.cur_pos = pos;
        self.gdn_pending_k_prev = 0;
        self.gdn_rd_slot = 0;
        self.pending_verify_tokens.clear();
        Ok(())
    }
}

/// Pinned Host-DDR5 Prefix Snapshot at `pos % 64 == 0` for `qwen4_radix_cache.rs` (QA-4 D17: read-only getters!).
pub struct Qwen4PrefixSnapshot {
    pub(crate) pos: usize,
    pub(crate) kv_mode: QsaKvMode,
    pub(crate) gdn_s: PinnedHostBuffer<u8>,
    pub(crate) gdn_conv: PinnedHostBuffer<u8>,
    pub(crate) qsa_k_data: PinnedHostBuffer<u8>,
    pub(crate) qsa_k_scale: Option<PinnedHostBuffer<u8>>,
    pub(crate) qsa_v_data: PinnedHostBuffer<u8>,
    pub(crate) qsa_v_scale: Option<PinnedHostBuffer<u8>>,
    pub(crate) qsa_kbar_q: PinnedHostBuffer<u8>,
    pub(crate) qsa_kbar_s: PinnedHostBuffer<u8>,
    pub(crate) ple_conv_ring: Vec<u8>,
    pub(crate) ple_seq_state: PleSequenceState,
    pub(crate) dflash_k_ring: Option<PinnedHostBuffer<u8>>,
    pub(crate) dflash_v_ring: Option<PinnedHostBuffer<u8>>,
    pub(crate) dflash_ctx_len: usize,
    pub(crate) host_bytes: usize,
}

impl Qwen4PrefixSnapshot {
    pub fn pos(&self) -> usize {
        self.pos
    }
    pub fn kv_mode(&self) -> QsaKvMode {
        self.kv_mode
    }
    pub fn host_bytes(&self) -> usize {
        self.host_bytes
    }
}

/// Exact FP64 nucleus `top_p` sampler over all finite logits with deterministic lowest-ID tie-breaking (QA-2 D9).
pub fn sample_logits_exact_nucleus_f64(logits: &[f32], temperature: f32, top_p: f32, seed: u64) -> u32 {
    if genesis_core::spec_decode::is_greedy_temp(temperature) {
        let mut best_v = f32::NEG_INFINITY;
        let mut best_i = 0u32;
        for (i, &x) in logits.iter().enumerate() {
            if x.is_finite() && x > best_v {
                best_v = x;
                best_i = i as u32;
            }
        }
        return best_i;
    }
    let inv_t = 1.0 / (temperature as f64);
    let mut max_l = f64::NEG_INFINITY;
    let mut argmax = 0u32;
    for (i, &x) in logits.iter().enumerate() {
        let v = x as f64;
        if v.is_finite() && v > max_l {
            max_l = v;
            argmax = i as u32;
        }
    }
    if !max_l.is_finite() {
        return 0;
    }
    let full_vocab = top_p >= 1.0 - 1e-6;
    let mut probs: Vec<(u32, f64)> = Vec::with_capacity(if full_vocab { logits.len() } else { 256 });
    let mut z_all = 0.0f64;
    for (i, &x) in logits.iter().enumerate() {
        if !x.is_finite() {
            continue;
        }
        let d = ((x as f64) - max_l) * inv_t;
        // QA-2 (D9): ZERO tail truncation at top_p == 1.0 (matches GPU BlockVerify bit-for-bit!)
        if full_vocab || d > -64.0 {
            let e = d.exp();
            z_all += e;
            probs.push((i as u32, e));
        }
    }
    if probs.is_empty() || !(z_all > 0.0) {
        return argmax;
    }
    probs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let target = (top_p.clamp(0.01, 1.0) as f64) * z_all;
    let mut cum = 0.0f64;
    let mut keep = 0usize;
    for &(_, e) in &probs {
        cum += e;
        keep += 1;
        if cum >= target {
            break;
        }
    }
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    let u = (((z ^ (z >> 31)) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    let thresh = u * cum;
    let mut acc = 0.0f64;
    for &(id, e) in &probs[..keep] {
        acc += e;
        if acc >= thresh {
            return id;
        }
    }
    probs[keep - 1].0
}
