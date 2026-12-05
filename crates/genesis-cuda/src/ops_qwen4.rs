//! Rust Driver API wrappers & weight-packing helpers for all 5 Qwen4 Blackwell `sm_120a` CUDA modules:
//!   - `gdn_deltanet.cu`    (30 Gated DeltaNet layers)
//!   - `qsa_sparse_attn.cu` (10 QSA layers + native `fp4_e4m3_block16` / FP8 / BF16 KV + Top-512 indexer)
//!   - `hyper_conn.cu`      (80 layer sites + 1 final mixer + offline `(1+w)` fold + DFlash2 tap tee)
//!   - `ple_ngram_mtp.cu`   (Layer 1 PLE + 9-frame dilated causal conv1d)
//!   - `qwen4_moe_dense.cu` (ModelOpt NVFP4 8-row pair-interleaved MoE + Virtual Expert #256 + LDG.256 dense/LM-head)

use crate::context::{pdl_enabled, CudaContext, CudaFunction, CudaModule, CudaStream, DeviceBuffer};
use crate::cubins::{
    DENSE_PREFILL_TMA_CUBIN, GDN_DELTANET_CUBIN, HYPER_CONN_CUBIN, PLE_NGRAM_MTP_CUBIN,
    QSA_SPARSE_ATTN_CUBIN, QWEN4_MOE_DENSE_CUBIN, QWEN4_MOE_PREFILL_TMA_CUBIN,
};
use crate::ffi::{CUdeviceptr, CUtensorMap, CudaResult};
use std::ffi::c_void;

/// QSA KV cache storage precision mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum QsaKvMode {
    /// Exact BF16 KV (`512 B/head/tok`, 0 quantization error vs PyTorch golden).
    Bf16 = 0,
    /// FP8 E4M3 data + per-16 BF16 scales (`288 B/head/tok`, near-lossless).
    Fp8 = 1,
    /// Native Qwen 4 `fp4_e4m3_block16` (`128 B nibbles + 16 B E4M3 scale = 144 B/head/tok`, `5.625 GiB @ 1M`).
    Fp4Block16 = 2,
}

impl QsaKvMode {
    pub fn as_i32(self) -> i32 {
        self as i32
    }

    pub fn data_bytes_per_head_tok(self) -> usize {
        match self {
            Self::Bf16 => 512,
            Self::Fp8 => 256,
            Self::Fp4Block16 => 128,
        }
    }

    pub fn scale_bytes_per_head_tok(self) -> usize {
        match self {
            Self::Bf16 => 0,
            Self::Fp8 => 32,
            Self::Fp4Block16 => 16,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8_block16",
            Self::Fp4Block16 => "fp4_e4m3_block16",
        }
    }
}

/// Loaded `sm_120a` CUDA modules & function handles for Qwen 4.
pub struct Qwen4Kernels {
    _mod_gdn: CudaModule,
    _mod_qsa: CudaModule,
    _mod_hc: CudaModule,
    _mod_ple: CudaModule,
    _mod_moe: CudaModule,
    _mod_dense_tma: CudaModule,
    _mod_moe_tma: CudaModule,

    // GDN
    fn_gdn_conv_silu_split: CudaFunction,
    fn_gdn_conv_commit_ring: CudaFunction,
    fn_gdn_decode_c1: CudaFunction,
    fn_gdn_conv_decode_c1: CudaFunction,
    fn_gdn_rmsnorm_gated: CudaFunction,
    fn_gdn_decode_c8_fused: CudaFunction,
    fn_gdn_prefill_wy: CudaFunction,
    fn_gdn_prefill_wy_prep_c64: CudaFunction,
    fn_gdn_prefill_wy_state_c64: CudaFunction,
    fn_gdn_conv_silu_split_prefill: CudaFunction,
    fn_gdn_rmsnorm_gated_mxfp8_pre: CudaFunction,
    fn_gdn_verify_replay_b8: CudaFunction,
    fn_gdn_conv1d_verify_replay_b8: CudaFunction,
    fn_gdn_conv1d_verify_replay_rmsnorm_mxfp8_b8: CudaFunction,
    fn_gdn_flush_diary_b8: CudaFunction,

    // QSA
    fn_qsa_qk_norm_rope_kv: CudaFunction,
    fn_qsa_idx_update_compress: CudaFunction,
    fn_qsa_idx_commit_tail: CudaFunction,
    fn_qsa_prep_idx_t1: CudaFunction,
    fn_qsa_idx_topk_s1: CudaFunction,
    fn_qsa_idx_topk_s2: CudaFunction,
    fn_qsa_idx_topk_s2_fp16: CudaFunction,
    fn_qsa_idx_topk_s2_fp16_tile: CudaFunction,
    fn_qsa_idx_topk_s3_merge: CudaFunction,
    fn_qsa_idx_prefill_qmmaf: CudaFunction,
    fn_qsa_attn_splitk: CudaFunction,
    fn_qsa_attn_reduce_gate: CudaFunction,
    fn_qsa_prefill_union_fa: CudaFunction,
    fn_qsa_idx_topk_fast_s1: CudaFunction,
    fn_qsa_idx_topk_fast_s2: CudaFunction,
    fn_qsa_build_union_blocks: CudaFunction,
    fn_qsa_verify_union_splitk: CudaFunction,

    // Hyper-Connections
    fn_hc_embed_broadcast: CudaFunction,
    fn_hc_rms_stats: CudaFunction,
    fn_hc_inject_rms: CudaFunction,
    fn_hc_down_inj_mxfp8: CudaFunction,
    fn_hc_down_inj_bf16: CudaFunction,
    fn_hc_up_mix_mxfp8: CudaFunction,
    fn_hc_up_mix_bf16: CudaFunction,
    fn_hc_down_inj_mxfp8_w: CudaFunction,
    fn_hc_down_inj_hmma_w8: CudaFunction,
    fn_hc_up_mix_mxfp8_w: CudaFunction,
    fn_hc_up_mix_mxfp8_w_64cta: CudaFunction,
    fn_hc_up_mix_mxfp8_w_quant: CudaFunction,
    fn_hc_up_mix_mxfp8_w_quant_256cta: CudaFunction,

    // PLE & MTP
    fn_ple_dequant_fp8: CudaFunction,
    fn_ple_norm_gate_conv: CudaFunction,
    fn_ple_dilated_conv_inject: CudaFunction,
    fn_ple_commit_conv_ring: CudaFunction,
    fn_commit_all_rings: CudaFunction,
    fn_mtp_pre_fc_norm: CudaFunction,
    fn_mtp_fuse_and_rms_stats: CudaFunction,

    // MoE + Dense + LM Head (Decode & Phase 4 W=2..16 Verify)
    fn_gemv_mxfp8: CudaFunction,
    fn_gemv_bf16: CudaFunction,
    fn_router_topk8: CudaFunction,
    fn_moe_w13_swiglu: CudaFunction,
    fn_moe_w2: CudaFunction,
    fn_router_matvec_w1: CudaFunction,
    fn_moe_w2_flat: CudaFunction,
    fn_lm_top8_s1: CudaFunction,
    fn_lm_top8_s2: CudaFunction,
    fn_lm_strict_rescore: CudaFunction,
    fn_slice_rows_bf16: CudaFunction,
    fn_quantize_bf16_mxfp8: CudaFunction,
    fn_gemv_mxfp8_w8: CudaFunction,
    fn_gemv_mxfp8_w16: CudaFunction,
    fn_router_gemm_bf16_w: CudaFunction,
    fn_router_topk8_and_union: CudaFunction,
    fn_moe_build_union: CudaFunction,
    fn_moe_w13_union_nvfp4: CudaFunction,
    fn_moe_w2_union_nvfp4: CudaFunction,
    fn_router_gemm_bf16_w_splitk: CudaFunction,
    fn_router_gemm_topk8_union_w: CudaFunction,
    fn_router_topk8_union_scale: CudaFunction,
    fn_moe_w13_union_nvfp4_w8: CudaFunction,
    fn_moe_w2_union_nvfp4_w8: CudaFunction,
    fn_lm_head_mxfp8_w8_stats: CudaFunction,
    fn_lm_head_mxfp8_w16_stats: CudaFunction,
    fn_lm_head_tile_argmax_reduce: CudaFunction,

    // Phase 3: QMMA.SF Dense Prefill + 3D TMA OMMA.SF MoE Prefill + HC/Shared Glue
    fn_quant_bf16_mxfp8: CudaFunction,
    fn_dense_tma_mxfp8: CudaFunction,
    fn_moe_pre_count: CudaFunction,
    fn_moe_pre_lpt: CudaFunction,
    fn_moe_pre_assign: CudaFunction,
    fn_moe_pre_qscatter: CudaFunction,
    fn_moe_tma_w13_bm64: CudaFunction,
    fn_moe_tma_w2_bm64: CudaFunction,
    fn_moe_tma_w13_bm16: CudaFunction,
    fn_moe_tma_w2_bm16: CudaFunction,
    fn_moe_pre_combine_hc: CudaFunction,
    fn_hc_inject_rms_mxfp8_pre: CudaFunction,
    fn_swiglu_pair8_mxfp8: CudaFunction,
    fn_hc_prep_mxfp8_pre: CudaFunction,
    fn_hc_down_epi_mxfp8: CudaFunction,
    fn_hc_up_epi_mxfp8: CudaFunction,
    fn_gemm_bf16_tc: CudaFunction,
}

impl Qwen4Kernels {
    pub fn load(ctx: &CudaContext) -> CudaResult<Self> {
        let mod_gdn = ctx.load_module(GDN_DELTANET_CUBIN)?;
        let mod_qsa = ctx.load_module(QSA_SPARSE_ATTN_CUBIN)?;
        let mod_hc = ctx.load_module(HYPER_CONN_CUBIN)?;
        let mod_ple = ctx.load_module(PLE_NGRAM_MTP_CUBIN)?;
        let mod_moe = ctx.load_module(QWEN4_MOE_DENSE_CUBIN)?;
        let mod_dense_tma = ctx.load_module(DENSE_PREFILL_TMA_CUBIN)?;
        let mod_moe_tma = ctx.load_module(QWEN4_MOE_PREFILL_TMA_CUBIN)?;

        let fn_gdn_prefill_wy_prep_c64 = mod_gdn.function("gdn_prefill_wy_prep_c64_kernel")?;
        fn_gdn_prefill_wy_prep_c64.set_max_dynamic_shared_memory_bytes(50_176)?;

        let fn_qsa_prefill_union_fa = mod_qsa.function("qsa_prefill_union_sparse_fa_kernel")?;
        fn_qsa_prefill_union_fa.set_max_dynamic_shared_memory_bytes(65_536)?;

        let fn_dense_tma_mxfp8 = mod_dense_tma.function("dense_tma_mxfp8_bf16_kernel")?;
        fn_dense_tma_mxfp8.set_max_dynamic_shared_memory_bytes(88_064)?;

        let fn_moe_tma_w13_bm64 = mod_moe_tma.function("qwen4_moe_tma_nvfp4_w13_bm64_kernel")?;
        fn_moe_tma_w13_bm64.set_max_dynamic_shared_memory_bytes(73_728)?;
        let fn_moe_tma_w2_bm64 = mod_moe_tma.function("qwen4_moe_tma_nvfp4_w2_bm64_kernel")?;
        fn_moe_tma_w2_bm64.set_max_dynamic_shared_memory_bytes(94_208)?;
        let fn_moe_tma_w13_bm16 = mod_moe_tma.function("qwen4_moe_tma_nvfp4_w13_bm16_kernel")?;
        fn_moe_tma_w13_bm16.set_max_dynamic_shared_memory_bytes(57_344)?;
        let fn_moe_tma_w2_bm16 = mod_moe_tma.function("qwen4_moe_tma_nvfp4_w2_bm16_kernel")?;
        fn_moe_tma_w2_bm16.set_max_dynamic_shared_memory_bytes(81_920)?;

        Ok(Self {
            fn_gdn_conv_silu_split: mod_gdn.function("gdn_conv1d_silu_split_kernel")?,
            fn_gdn_conv_commit_ring: mod_gdn.function("gdn_conv1d_commit_ring_kernel")?,
            fn_gdn_decode_c1: mod_gdn.function("gdn_recurrence_decode_c1_kernel")?,
            fn_gdn_conv_decode_c1: mod_gdn.function("gdn_conv1d_recurrence_decode_c1_kernel")?,
            fn_gdn_rmsnorm_gated: mod_gdn.function("gdn_rmsnorm_gated_sigmoid_kernel")?,
            fn_gdn_decode_c8_fused: mod_gdn.function("gdn_recurrence_decode_c8_fused_kernel")?,
            fn_gdn_prefill_wy: mod_gdn.function("gdn_prefill_chunk_wy_kernel")?,
            fn_gdn_prefill_wy_prep_c64,
            fn_gdn_prefill_wy_state_c64: mod_gdn.function("gdn_prefill_wy_state_c64_kernel")?,
            fn_gdn_conv_silu_split_prefill: mod_gdn.function("gdn_conv1d_silu_split_prefill_kernel")?,
            fn_gdn_rmsnorm_gated_mxfp8_pre: mod_gdn.function("gdn_rmsnorm_gated_sigmoid_mxfp8_prefill_kernel")?,
            fn_gdn_verify_replay_b8: mod_gdn.function("gdn_verify_replay_b8_kernel")?,
            fn_gdn_conv1d_verify_replay_b8: mod_gdn.function("gdn_conv1d_verify_replay_b8_kernel")?,
            fn_gdn_conv1d_verify_replay_rmsnorm_mxfp8_b8: mod_gdn
                .function("gdn_conv1d_verify_replay_rmsnorm_mxfp8_b8_kernel")?,
            fn_gdn_flush_diary_b8: mod_gdn.function("gdn_flush_diary_b8_kernel")?,

            fn_qsa_qk_norm_rope_kv: mod_qsa.function("qsa_qk_norm_rope_kv_write_kernel")?,
            fn_qsa_idx_update_compress: mod_qsa.function("qsa_indexer_update_and_compress_kernel")?,
            fn_qsa_idx_commit_tail: mod_qsa.function("qsa_indexer_commit_tail_kernel")?,
            fn_qsa_prep_idx_t1: mod_qsa.function("qsa_prep_and_indexer_t1_kernel")?,
            fn_qsa_idx_topk_s1: mod_qsa.function("qsa_indexer_topk_stage1_kernel")?,
            fn_qsa_idx_topk_s2: mod_qsa.function("qsa_indexer_topk_stage2_kernel")?,
            fn_qsa_idx_topk_s2_fp16: mod_qsa.function("qsa_indexer_topk_stage2_fp16_kernel")?,
            fn_qsa_idx_topk_s2_fp16_tile: mod_qsa.function("qsa_indexer_topk_stage2_fp16_tile_kernel")?,
            fn_qsa_idx_topk_s3_merge: mod_qsa.function("qsa_indexer_topk_stage3_merge_kernel")?,
            fn_qsa_idx_prefill_qmmaf: mod_qsa.function("qsa_indexer_prefill_qmmaf_scores_kernel")?,
            fn_qsa_attn_splitk: mod_qsa.function("qsa_sparse_attn_decode_splitk_kernel")?,
            fn_qsa_attn_reduce_gate: mod_qsa.function("qsa_sparse_attn_reduce_gate_kernel")?,
            fn_qsa_prefill_union_fa,
            fn_qsa_idx_topk_fast_s1: mod_qsa.function("qsa_indexer_topk_mxfp8_fast_stage1_kernel")?,
            fn_qsa_idx_topk_fast_s2: mod_qsa.function("qsa_indexer_topk_fp16_fast_stage2_kernel")?,
            fn_qsa_build_union_blocks: mod_qsa.function("qsa_build_union_blocks_kernel")?,
            fn_qsa_verify_union_splitk: mod_qsa.function("qsa_verify_union_sparse_attn_splitk_kernel")?,

            fn_hc_embed_broadcast: mod_hc.function("hc_embed_broadcast_kernel")?,
            fn_hc_rms_stats: mod_hc.function("hc_rms_stats_kernel")?,
            fn_hc_inject_rms: mod_hc.function("hc_inject_and_rms_stats_kernel")?,
            fn_hc_down_inj_mxfp8: mod_hc.function("hc_down_inj_mxfp8_kernel")?,
            fn_hc_down_inj_bf16: mod_hc.function("hc_down_inj_bf16_kernel")?,
            fn_hc_up_mix_mxfp8: mod_hc.function("hc_up_mix_mxfp8_kernel")?,
            fn_hc_up_mix_bf16: mod_hc.function("hc_up_mix_bf16_kernel")?,
            fn_hc_down_inj_mxfp8_w: mod_hc.function("hc_down_inj_mxfp8_w_kernel")?,
            fn_hc_down_inj_hmma_w8: mod_hc.function("hc_down_inj_hmma_w8_kernel")?,
            fn_hc_up_mix_mxfp8_w: mod_hc.function("hc_up_mix_mxfp8_w_kernel")?,
            fn_hc_up_mix_mxfp8_w_64cta: mod_hc.function("hc_up_mix_mxfp8_w_64cta_kernel")?,
            fn_hc_up_mix_mxfp8_w_quant: mod_hc.function("hc_up_mix_mxfp8_w_quant_kernel")?,
            fn_hc_up_mix_mxfp8_w_quant_256cta: mod_hc
                .function("hc_up_mix_mxfp8_w_quant_256cta_kernel")?,

            fn_ple_dequant_fp8: mod_ple.function("ple_dequant_fp8_kernel")?,
            fn_ple_norm_gate_conv: mod_ple.function("ple_norm_gate_and_normconv_kernel")?,
            fn_ple_dilated_conv_inject: mod_ple.function("ple_dilated_conv_inject_kernel")?,
            fn_ple_commit_conv_ring: mod_ple.function("ple_commit_conv_ring_kernel")?,
            fn_commit_all_rings: mod_ple.function("qwen4_commit_all_rings_kernel")?,
            fn_mtp_pre_fc_norm: mod_ple.function("mtp_pre_fc_norm_kernel")?,
            fn_mtp_fuse_and_rms_stats: mod_ple.function("mtp_fuse_and_rms_stats_kernel")?,

            fn_gemv_mxfp8: mod_moe.function("qwen4_gemv_mxfp8_kernel")?,
            fn_gemv_bf16: mod_moe.function("qwen4_gemv_bf16_kernel")?,
            fn_router_topk8: mod_moe.function("qwen4_router_topk8_select_kernel")?,
            fn_moe_w13_swiglu: mod_moe.function("qwen4_moe_w13_swiglu_kernel")?,
            fn_moe_w2: mod_moe.function("qwen4_moe_w2_kernel")?,
            fn_router_matvec_w1: mod_moe.function("qwen4_router_matvec_w1_kernel")?,
            fn_moe_w2_flat: mod_moe.function("qwen4_moe_w2_flat_kernel")?,
            fn_lm_top8_s1: mod_moe.function("qwen4_lm_head_top8_stage1_kernel")?,
            fn_lm_top8_s2: mod_moe.function("qwen4_lm_head_top8_stage2_kernel")?,
            fn_lm_strict_rescore: mod_moe.function("qwen4_lm_head_strict_rescore_kernel")?,
            fn_slice_rows_bf16: mod_moe.function("qwen4_slice_rows_bf16_kernel")?,
            fn_quantize_bf16_mxfp8: mod_moe.function("qwen4_quantize_bf16_to_mxfp8_kernel")?,
            fn_gemv_mxfp8_w8: mod_moe.function("gemv_mxfp8_w8_kernel")?,
            fn_gemv_mxfp8_w16: mod_moe.function("gemv_mxfp8_w16_kernel")?,
            fn_router_gemm_bf16_w: mod_moe.function("qwen4_router_gemm_bf16_w_kernel")?,
            fn_router_topk8_and_union: mod_moe.function("qwen4_router_topk8_and_union_kernel")?,
            fn_moe_build_union: mod_moe.function("qwen4_moe_build_union_kernel")?,
            fn_moe_w13_union_nvfp4: mod_moe.function("qwen4_moe_w13_union_nvfp4_kernel")?,
            fn_moe_w2_union_nvfp4: mod_moe.function("qwen4_moe_w2_union_nvfp4_kernel")?,
            fn_router_gemm_bf16_w_splitk: mod_moe.function("qwen4_router_gemm_bf16_w_splitk_kernel")?,
            fn_router_gemm_topk8_union_w: mod_moe
                .function("qwen4_router_gemm_topk8_union_w_kernel")?,
            fn_router_topk8_union_scale: mod_moe.function("qwen4_router_topk8_union_scale_kernel")?,
            fn_moe_w13_union_nvfp4_w8: mod_moe.function("qwen4_moe_w13_union_nvfp4_w8_kernel")?,
            fn_moe_w2_union_nvfp4_w8: mod_moe.function("qwen4_moe_w2_union_nvfp4_w8_kernel")?,
            fn_lm_head_mxfp8_w8_stats: mod_moe.function("lm_head_mxfp8_w8_stats_kernel")?,
            fn_lm_head_mxfp8_w16_stats: mod_moe.function("lm_head_mxfp8_w16_stats_kernel")?,
            fn_lm_head_tile_argmax_reduce: mod_moe.function("lm_head_tile_argmax_reduce_kernel")?,

            fn_quant_bf16_mxfp8: mod_dense_tma.function("quantize_bf16_to_mxfp8_fast_kernel")?,
            fn_dense_tma_mxfp8,
            fn_moe_pre_count: mod_moe_tma.function("qwen4_moe_prefill_count_experts_kernel")?,
            fn_moe_pre_lpt: mod_moe_tma.function("qwen4_moe_prefill_build_lpt_plan_kernel")?,
            fn_moe_pre_assign: mod_moe_tma.function("qwen4_moe_prefill_assign_slots_kernel")?,
            fn_moe_pre_qscatter: mod_moe_tma.function("qwen4_moe_prefill_quant_scatter_nvfp4_kernel")?,
            fn_moe_tma_w13_bm64,
            fn_moe_tma_w2_bm64,
            fn_moe_tma_w13_bm16,
            fn_moe_tma_w2_bm16,
            fn_moe_pre_combine_hc: mod_moe_tma.function("qwen4_moe_prefill_combine_hc_kernel")?,
            fn_hc_inject_rms_mxfp8_pre: mod_moe_tma.function("qwen4_hc_inject_rms_mxfp8_prefill_kernel")?,
            fn_swiglu_pair8_mxfp8: mod_moe_tma.function("qwen4_swiglu_pair8_to_mxfp8_kernel")?,
            fn_hc_prep_mxfp8_pre: mod_moe_tma.function("qwen4_hc_prep_mxfp8_prefill_kernel")?,
            fn_hc_down_epi_mxfp8: mod_moe_tma.function("qwen4_hc_down_epilogue_mxfp8_kernel")?,
            fn_hc_up_epi_mxfp8: mod_moe_tma.function("qwen4_hc_up_mix_epilogue_mxfp8_kernel")?,
            fn_gemm_bf16_tc: mod_moe_tma.function("qwen4_gemm_bf16_tc_kernel")?,

            _mod_gdn: mod_gdn,
            _mod_qsa: mod_qsa,
            _mod_hc: mod_hc,
            _mod_ple: mod_ple,
            _mod_moe: mod_moe,
            _mod_dense_tma: mod_dense_tma,
            _mod_moe_tma: mod_moe_tma,
        })
    }

    #[inline]
    fn use_pdl_i32() -> i32 {
        if pdl_enabled() { 1 } else { 0 }
    }

    // ------------------------------------------------------------------------
    // GDN Kernels
    // ------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_conv1d_silu_split(
        &self,
        stream: &CudaStream,
        qkv_in: CUdeviceptr,
        conv_w: CUdeviceptr,
        conv_ring: CUdeviceptr,
        q_out: CUdeviceptr,
        k_out: CUdeviceptr,
        v_out: CUdeviceptr,
        pos_base_ptr: CUdeviceptr,
        base_pos_arg: i32,
        t_len: i32,
        ring_cap: i32,
        write_ring: i32,
    ) -> CudaResult<()> {
        let mut a0 = qkv_in;
        let mut a1 = conv_w;
        let mut a2 = conv_ring;
        let mut a3 = q_out;
        let mut a4 = k_out;
        let mut a5 = v_out;
        let mut a6 = pos_base_ptr;
        let mut a7 = base_pos_arg;
        let mut a8 = t_len;
        let mut a9 = ring_cap;
        let mut a10 = write_ring;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
        ];
        self.fn_gdn_conv_silu_split
            .launch_pdl((32, t_len as u32, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_conv1d_commit_ring(
        &self,
        stream: &CudaStream,
        qkv_in: CUdeviceptr,
        conv_ring: CUdeviceptr,
        pos_base_ptr: CUdeviceptr,
        base_pos_arg: i32,
        n_acc: i32,
        ring_cap: i32,
    ) -> CudaResult<()> {
        self.gdn_conv1d_commit_ring_strided(
            stream, qkv_in, conv_ring, pos_base_ptr, base_pos_arg, n_acc, ring_cap, 8192,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_conv1d_commit_ring_strided(
        &self,
        stream: &CudaStream,
        qkv_in: CUdeviceptr,
        conv_ring: CUdeviceptr,
        pos_base_ptr: CUdeviceptr,
        base_pos_arg: i32,
        n_acc: i32,
        ring_cap: i32,
        in_stride: i32,
    ) -> CudaResult<()> {
        let mut a0 = qkv_in;
        let mut a1 = conv_ring;
        let mut a2 = pos_base_ptr;
        let mut a3 = base_pos_arg;
        let mut a4 = n_acc;
        let mut a5 = ring_cap;
        let mut a6 = in_stride;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
        ];
        self.fn_gdn_conv_commit_ring
            .launch_pdl((32, 1, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_conv1d_silu_split_prefill(
        &self,
        stream: &CudaStream,
        qkvz_in: CUdeviceptr,
        conv_w: CUdeviceptr,
        conv_ring: CUdeviceptr,
        q_out: CUdeviceptr,
        k_out: CUdeviceptr,
        v_out: CUdeviceptr,
        base_pos: i32,
        t_len: i32,
        in_stride: i32,
        ring_cap: i32,
    ) -> CudaResult<()> {
        self.gdn_conv1d_silu_split_prefill_pdl(
            stream, qkvz_in, conv_w, conv_ring, q_out, k_out, v_out, 0, base_pos, t_len,
            in_stride, ring_cap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_conv1d_silu_split_prefill_pdl(
        &self,
        stream: &CudaStream,
        qkvz_in: CUdeviceptr,
        conv_w: CUdeviceptr,
        conv_ring: CUdeviceptr,
        q_out: CUdeviceptr,
        k_out: CUdeviceptr,
        v_out: CUdeviceptr,
        pos_base_ptr: CUdeviceptr,
        base_pos_arg: i32,
        t_len: i32,
        in_stride: i32,
        ring_cap: i32,
    ) -> CudaResult<()> {
        let mut a0 = qkvz_in;
        let mut a1 = conv_w;
        let mut a2 = conv_ring;
        let mut a3 = q_out;
        let mut a4 = k_out;
        let mut a5 = v_out;
        let mut a6 = pos_base_ptr;
        let mut a7 = base_pos_arg;
        let mut a8 = t_len;
        let mut a9 = in_stride;
        let mut a10 = ring_cap;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
        ];
        let t_blks = ((t_len + 63) / 64) as u32;
        self.fn_gdn_conv_silu_split_prefill
            .launch_pdl((64, t_blks, 1), (128, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_rmsnorm_gated_sigmoid_mxfp8_prefill(
        &self,
        stream: &CudaStream,
        core_out: CUdeviceptr,
        z_base_in: CUdeviceptr,
        norm_w: CUdeviceptr,
        out_bf16_opt: CUdeviceptr,
        act_q_opt: CUdeviceptr,
        act_s_opt: CUdeviceptr,
        z_stride: i32,
        t_len: i32,
    ) -> CudaResult<()> {
        let mut a0 = core_out;
        let mut a1 = z_base_in;
        let mut a2 = norm_w;
        let mut a3 = out_bf16_opt;
        let mut a4 = act_q_opt;
        let mut a5 = act_s_opt;
        let mut a6 = z_stride;
        let mut a7 = t_len;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
        ];
        self.fn_gdn_rmsnorm_gated_mxfp8_pre
            .launch_pdl((8, t_len as u32, 1), (128, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_recurrence_decode_c1(
        &self,
        stream: &CudaStream,
        s_state: CUdeviceptr,
        q_in: CUdeviceptr,
        k_in: CUdeviceptr,
        v_in: CUdeviceptr,
        a_in: CUdeviceptr,
        b_in: CUdeviceptr,
        a_log: CUdeviceptr,
        dt_bias: CUdeviceptr,
        core_out: CUdeviceptr,
        diary_k: CUdeviceptr,
        diary_delta: CUdeviceptr,
        diary_alpha: CUdeviceptr,
        k_prev: i32,
        write_state: i32,
        batch: u32,
    ) -> CudaResult<()> {
        let mut a0 = s_state;
        let mut a1 = q_in;
        let mut a2 = k_in;
        let mut a3 = v_in;
        let mut a4 = a_in;
        let mut a5 = b_in;
        let mut a6 = a_log;
        let mut a7 = dt_bias;
        let mut a8 = core_out;
        let mut a9 = diary_k;
        let mut a10 = diary_delta;
        let mut a11 = diary_alpha;
        let mut a12 = k_prev;
        let mut a13 = write_state;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
            &mut a11 as *mut _ as *mut c_void,
            &mut a12 as *mut _ as *mut c_void,
            &mut a13 as *mut _ as *mut c_void,
        ];
        self.fn_gdn_decode_c1
            .launch_pdl((8, 32, batch), (128, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_conv1d_recurrence_decode_c1(
        &self,
        stream: &CudaStream,
        s_state: CUdeviceptr,
        qkv_in: CUdeviceptr,
        conv_w: CUdeviceptr,
        conv_ring: CUdeviceptr,
        a_in: CUdeviceptr,
        b_in: CUdeviceptr,
        a_log: CUdeviceptr,
        dt_bias: CUdeviceptr,
        core_out: CUdeviceptr,
        z_in_opt: CUdeviceptr,
        norm_w_opt: CUdeviceptr,
        normed_out_opt: CUdeviceptr,
        head_sq_opt: CUdeviceptr,
        head_done_opt: CUdeviceptr,
        pos_base_ptr: CUdeviceptr,
        base_pos_arg: i32,
    ) -> CudaResult<()> {
        let mut a0 = s_state;
        let mut a1 = qkv_in;
        let mut a2 = conv_w;
        let mut a3 = conv_ring;
        let mut a4 = a_in;
        let mut a5 = b_in;
        let mut a6 = a_log;
        let mut a7 = dt_bias;
        let mut a8 = core_out;
        let mut a9 = z_in_opt;
        let mut a10 = norm_w_opt;
        let mut a11 = normed_out_opt;
        let mut a12 = head_sq_opt;
        let mut a13 = head_done_opt;
        let mut a14 = pos_base_ptr;
        let mut a15 = base_pos_arg;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
            &mut a11 as *mut _ as *mut c_void,
            &mut a12 as *mut _ as *mut c_void,
            &mut a13 as *mut _ as *mut c_void,
            &mut a14 as *mut _ as *mut c_void,
            &mut a15 as *mut _ as *mut c_void,
        ];
        self.fn_gdn_conv_decode_c1
            .launch_pdl((8, 32, 1), (128, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_rmsnorm_gated_sigmoid(
        &self,
        stream: &CudaStream,
        core_out: CUdeviceptr,
        z_in: CUdeviceptr,
        norm_w: CUdeviceptr,
        out_bf16: CUdeviceptr,
        t_len: i32,
    ) -> CudaResult<()> {
        let mut a0 = core_out;
        let mut a1 = z_in;
        let mut a2 = norm_w;
        let mut a3 = out_bf16;
        let mut a4 = t_len;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
        ];
        self.fn_gdn_rmsnorm_gated
            .launch_pdl((32, t_len as u32, 1), (128, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_recurrence_decode_c8_fused(
        &self,
        stream: &CudaStream,
        s_state: CUdeviceptr,
        q_in: CUdeviceptr,
        k_in: CUdeviceptr,
        v_in: CUdeviceptr,
        z_in: CUdeviceptr,
        a_in: CUdeviceptr,
        b_in: CUdeviceptr,
        a_log: CUdeviceptr,
        dt_bias: CUdeviceptr,
        norm_w: CUdeviceptr,
        out_bf16: CUdeviceptr,
        write_state: i32,
        batch: u32,
    ) -> CudaResult<()> {
        let mut a0 = s_state;
        let mut a1 = q_in;
        let mut a2 = k_in;
        let mut a3 = v_in;
        let mut a4 = z_in;
        let mut a5 = a_in;
        let mut a6 = b_in;
        let mut a7 = a_log;
        let mut a8 = dt_bias;
        let mut a9 = norm_w;
        let mut a10 = out_bf16;
        let mut a11 = write_state;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
            &mut a11 as *mut _ as *mut c_void,
        ];
        self.fn_gdn_decode_c8_fused
            .launch_pdl((32, batch, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_prefill_chunk_wy(
        &self,
        stream: &CudaStream,
        s_state: CUdeviceptr,
        q_in: CUdeviceptr,
        k_in: CUdeviceptr,
        v_in: CUdeviceptr,
        a_in: CUdeviceptr,
        b_in: CUdeviceptr,
        a_log: CUdeviceptr,
        dt_bias: CUdeviceptr,
        core_out: CUdeviceptr,
        t_len: i32,
    ) -> CudaResult<()> {
        let mut a0 = s_state;
        let mut a1 = q_in;
        let mut a2 = k_in;
        let mut a3 = v_in;
        let mut a4 = a_in;
        let mut a5 = b_in;
        let mut a6 = a_log;
        let mut a7 = dt_bias;
        let mut a8 = core_out;
        let mut a9 = t_len;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
        ];
        self.fn_gdn_prefill_wy
            .launch_pdl((32, 1, 1), (128, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_prefill_wy_c64(
        &self,
        stream: &CudaStream,
        s_state: CUdeviceptr,
        q_in: CUdeviceptr,
        k_in: CUdeviceptr,
        v_in: CUdeviceptr,
        a_in: CUdeviceptr,
        b_in: CUdeviceptr,
        a_log: CUdeviceptr,
        dt_bias: CUdeviceptr,
        w_buf: CUdeviceptr,
        u_buf: CUdeviceptr,
        q_scaled_buf: CUdeviceptr,
        k_scaled_buf: CUdeviceptr,
        p_buf: CUdeviceptr,
        chunk_decay_buf: CUdeviceptr,
        core_out: CUdeviceptr,
        t_len: i32,
    ) -> CudaResult<()> {
        self.gdn_prefill_wy_c64_strided(
            stream,
            s_state,
            q_in,
            k_in,
            v_in,
            a_in,
            b_in,
            a_log,
            dt_bias,
            w_buf,
            u_buf,
            q_scaled_buf,
            k_scaled_buf,
            p_buf,
            chunk_decay_buf,
            core_out,
            t_len,
            32,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_prefill_wy_c64_strided(
        &self,
        stream: &CudaStream,
        s_state: CUdeviceptr,
        q_in: CUdeviceptr,
        k_in: CUdeviceptr,
        v_in: CUdeviceptr,
        a_in: CUdeviceptr,
        b_in: CUdeviceptr,
        a_log: CUdeviceptr,
        dt_bias: CUdeviceptr,
        w_buf: CUdeviceptr,
        u_buf: CUdeviceptr,
        q_scaled_buf: CUdeviceptr,
        k_scaled_buf: CUdeviceptr,
        p_buf: CUdeviceptr,
        chunk_decay_buf: CUdeviceptr,
        core_out: CUdeviceptr,
        t_len: i32,
        ab_stride: i32,
    ) -> CudaResult<()> {
        let num_chunks = ((t_len + 63) / 64) as u32;
        {
            let mut a0 = q_in;
            let mut a1 = k_in;
            let mut a2 = v_in;
            let mut a3 = a_in;
            let mut a4 = b_in;
            let mut a5 = a_log;
            let mut a6 = dt_bias;
            let mut a7 = w_buf;
            let mut a8 = u_buf;
            let mut a9 = q_scaled_buf;
            let mut a10 = k_scaled_buf;
            let mut a11 = p_buf;
            let mut a12 = chunk_decay_buf;
            let mut a13 = t_len;
            let mut a14 = ab_stride;
            let mut params = [
                &mut a0 as *mut _ as *mut c_void,
                &mut a1 as *mut _ as *mut c_void,
                &mut a2 as *mut _ as *mut c_void,
                &mut a3 as *mut _ as *mut c_void,
                &mut a4 as *mut _ as *mut c_void,
                &mut a5 as *mut _ as *mut c_void,
                &mut a6 as *mut _ as *mut c_void,
                &mut a7 as *mut _ as *mut c_void,
                &mut a8 as *mut _ as *mut c_void,
                &mut a9 as *mut _ as *mut c_void,
                &mut a10 as *mut _ as *mut c_void,
                &mut a11 as *mut _ as *mut c_void,
                &mut a12 as *mut _ as *mut c_void,
                &mut a13 as *mut _ as *mut c_void,
                &mut a14 as *mut _ as *mut c_void,
            ];
            self.fn_gdn_prefill_wy_prep_c64.launch(
                (num_chunks, 32, 1),
                (256, 1, 1),
                49_664,
                stream,
                &mut params,
            )?;
        }
        {
            let mut a0 = s_state;
            let mut a1 = w_buf;
            let mut a2 = u_buf;
            let mut a3 = q_scaled_buf;
            let mut a4 = k_scaled_buf;
            let mut a5 = p_buf;
            let mut a6 = chunk_decay_buf;
            let mut a7 = core_out;
            let mut a8 = t_len;
            let mut params = [
                &mut a0 as *mut _ as *mut c_void,
                &mut a1 as *mut _ as *mut c_void,
                &mut a2 as *mut _ as *mut c_void,
                &mut a3 as *mut _ as *mut c_void,
                &mut a4 as *mut _ as *mut c_void,
                &mut a5 as *mut _ as *mut c_void,
                &mut a6 as *mut _ as *mut c_void,
                &mut a7 as *mut _ as *mut c_void,
                &mut a8 as *mut _ as *mut c_void,
            ];
            self.fn_gdn_prefill_wy_state_c64.launch(
                (4, 32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    // ------------------------------------------------------------------------
    // QSA Kernels
    // ------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_qk_norm_rope_kv_write(
        &self,
        stream: &CudaStream,
        q_proj_buf: CUdeviceptr,
        k_proj_buf: CUdeviceptr,
        v_proj_buf: CUdeviceptr,
        q_norm_w: CUdeviceptr,
        k_norm_w: CUdeviceptr,
        q_out: CUdeviceptr,
        k_cache_data: CUdeviceptr,
        k_cache_scale: CUdeviceptr,
        v_cache_data: CUdeviceptr,
        v_cache_scale: CUdeviceptr,
        start_pos_ptr: CUdeviceptr,
        start_pos_scalar: i32,
        t_len: i32,
        max_seq: i32,
        kv_mode: QsaKvMode,
        eps: f32,
    ) -> CudaResult<()> {
        let mut a0 = q_proj_buf;
        let mut a1 = k_proj_buf;
        let mut a2 = v_proj_buf;
        let mut a3 = q_norm_w;
        let mut a4 = k_norm_w;
        let mut a5 = q_out;
        let mut a6 = k_cache_data;
        let mut a7 = k_cache_scale;
        let mut a8 = v_cache_data;
        let mut a9 = v_cache_scale;
        let mut a10 = start_pos_ptr;
        let mut a11 = start_pos_scalar;
        let mut a12 = max_seq;
        let mut a13 = kv_mode.as_i32();
        let mut a14 = eps;
        let mut a15 = Self::use_pdl_i32();
        let mut a16 = 0i32;
        let mut a17 = 0i32;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
            &mut a11 as *mut _ as *mut c_void,
            &mut a12 as *mut _ as *mut c_void,
            &mut a13 as *mut _ as *mut c_void,
            &mut a14 as *mut _ as *mut c_void,
            &mut a15 as *mut _ as *mut c_void,
            &mut a16 as *mut _ as *mut c_void,
            &mut a17 as *mut _ as *mut c_void,
        ];
        self.fn_qsa_qk_norm_rope_kv
            .launch_pdl((20, t_len as u32, 1), (128, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_qk_norm_rope_kv_write_strided(
        &self,
        stream: &CudaStream,
        q_proj_buf: CUdeviceptr,
        k_proj_buf: CUdeviceptr,
        v_proj_buf: CUdeviceptr,
        q_norm_w: CUdeviceptr,
        k_norm_w: CUdeviceptr,
        q_out: CUdeviceptr,
        k_cache_data: CUdeviceptr,
        k_cache_scale: CUdeviceptr,
        v_cache_data: CUdeviceptr,
        v_cache_scale: CUdeviceptr,
        start_pos_ptr: CUdeviceptr,
        start_pos_scalar: i32,
        t_len: i32,
        max_seq: i32,
        kv_mode: QsaKvMode,
        eps: f32,
        q_row_stride: i32,
        kv_row_stride: i32,
    ) -> CudaResult<()> {
        let mut a0 = q_proj_buf;
        let mut a1 = k_proj_buf;
        let mut a2 = v_proj_buf;
        let mut a3 = q_norm_w;
        let mut a4 = k_norm_w;
        let mut a5 = q_out;
        let mut a6 = k_cache_data;
        let mut a7 = k_cache_scale;
        let mut a8 = v_cache_data;
        let mut a9 = v_cache_scale;
        let mut a10 = start_pos_ptr;
        let mut a11 = start_pos_scalar;
        let mut a12 = max_seq;
        let mut a13 = kv_mode.as_i32();
        let mut a14 = eps;
        let mut a15 = Self::use_pdl_i32();
        let mut a16 = q_row_stride;
        let mut a17 = kv_row_stride;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
            &mut a11 as *mut _ as *mut c_void,
            &mut a12 as *mut _ as *mut c_void,
            &mut a13 as *mut _ as *mut c_void,
            &mut a14 as *mut _ as *mut c_void,
            &mut a15 as *mut _ as *mut c_void,
            &mut a16 as *mut _ as *mut c_void,
            &mut a17 as *mut _ as *mut c_void,
        ];
        self.fn_qsa_qk_norm_rope_kv
            .launch_pdl((20, t_len as u32, 1), (128, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_indexer_update_and_compress(
        &self,
        stream: &CudaStream,
        index_qk_buf: CUdeviceptr,
        q_ln_w: CUdeviceptr,
        k_ln_w: CUdeviceptr,
        tail_raw_k: CUdeviceptr,
        iq_out: CUdeviceptr,
        k_bar_cache: CUdeviceptr,
        start_pos_ptr: CUdeviceptr,
        start_pos_scalar: i32,
        t_len: i32,
        eps: f32,
    ) -> CudaResult<()> {
        self.qsa_indexer_update_and_compress_mxfp8(
            stream, index_qk_buf, q_ln_w, k_ln_w, tail_raw_k, iq_out, k_bar_cache, 0,
            start_pos_ptr, start_pos_scalar, t_len, eps,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_indexer_update_and_compress_mxfp8(
        &self,
        stream: &CudaStream,
        index_qk_buf: CUdeviceptr,
        q_ln_w: CUdeviceptr,
        k_ln_w: CUdeviceptr,
        tail_raw_k: CUdeviceptr,
        iq_out: CUdeviceptr,
        k_bar_cache: CUdeviceptr,
        k_bar_s: CUdeviceptr,
        start_pos_ptr: CUdeviceptr,
        start_pos_scalar: i32,
        t_len: i32,
        eps: f32,
    ) -> CudaResult<()> {
        let mut a0 = index_qk_buf;
        let mut a1 = q_ln_w;
        let mut a2 = k_ln_w;
        let mut a3 = tail_raw_k;
        let mut a4 = iq_out;
        let mut a5 = k_bar_cache;
        let mut a6 = k_bar_s;
        let mut a7 = start_pos_ptr;
        let mut a8 = start_pos_scalar;
        let mut a9 = t_len;
        let mut a10 = eps;
        let mut a11 = Self::use_pdl_i32();
        let mut a12 = 0i32;
        let mut a13: CUdeviceptr = 0;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
            &mut a11 as *mut _ as *mut c_void,
            &mut a12 as *mut _ as *mut c_void,
            &mut a13 as *mut _ as *mut c_void,
        ];
        let grid_x = (4 * t_len + (t_len + 3) / 4 + 1) as u32;
        self.fn_qsa_idx_update_compress
            .launch_pdl((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_indexer_update_and_compress_mxfp8_strided(
        &self,
        stream: &CudaStream,
        index_qk_buf: CUdeviceptr,
        q_ln_w: CUdeviceptr,
        k_ln_w: CUdeviceptr,
        tail_raw_k: CUdeviceptr,
        iq_out: CUdeviceptr,
        k_bar_cache: CUdeviceptr,
        k_bar_s: CUdeviceptr,
        start_pos_ptr: CUdeviceptr,
        start_pos_scalar: i32,
        t_len: i32,
        eps: f32,
        idx_row_stride: i32,
        save_idx_qk_opt: CUdeviceptr,
    ) -> CudaResult<()> {
        let mut a0 = index_qk_buf;
        let mut a1 = q_ln_w;
        let mut a2 = k_ln_w;
        let mut a3 = tail_raw_k;
        let mut a4 = iq_out;
        let mut a5 = k_bar_cache;
        let mut a6 = k_bar_s;
        let mut a7 = start_pos_ptr;
        let mut a8 = start_pos_scalar;
        let mut a9 = t_len;
        let mut a10 = eps;
        let mut a11 = Self::use_pdl_i32();
        let mut a12 = idx_row_stride;
        let mut a13 = save_idx_qk_opt;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
            &mut a11 as *mut _ as *mut c_void,
            &mut a12 as *mut _ as *mut c_void,
            &mut a13 as *mut _ as *mut c_void,
        ];
        let grid_x = (4 * t_len + (t_len + 3) / 4 + 1) as u32;
        self.fn_qsa_idx_update_compress
            .launch_pdl((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_indexer_commit_tail(
        &self,
        stream: &CudaStream,
        index_qk_buf: CUdeviceptr,
        tail_raw_k: CUdeviceptr,
        start_pos_ptr: CUdeviceptr,
        start_pos_scalar: i32,
        n_acc_ptr: CUdeviceptr,
        n_acc_scalar: i32,
    ) -> CudaResult<()> {
        let mut a0 = index_qk_buf;
        let mut a1 = tail_raw_k;
        let mut a2 = start_pos_ptr;
        let mut a3 = start_pos_scalar;
        let mut a4 = n_acc_ptr;
        let mut a5 = n_acc_scalar;
        let mut a6 = Self::use_pdl_i32();
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
        ];
        self.fn_qsa_idx_commit_tail
            .launch_pdl((1, 1, 1), (128, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_indexer_topk(
        &self,
        stream: &CudaStream,
        iq_buf: CUdeviceptr,
        k_bar_cache: CUdeviceptr,
        scores_scratch: CUdeviceptr,
        global_hist_scratch: CUdeviceptr,
        selected_blocks: CUdeviceptr,
        num_selected: CUdeviceptr,
        start_pos_ptr: CUdeviceptr,
        start_pos_scalar: i32,
        t_len: i32,
        scores_stride: i32,
        stage1_tiles: u32,
    ) -> CudaResult<()> {
        self.qsa_indexer_topk_mxfp8(
            stream, iq_buf, k_bar_cache, 0, scores_scratch, global_hist_scratch,
            selected_blocks, num_selected, start_pos_ptr, start_pos_scalar, t_len,
            scores_stride, stage1_tiles,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_indexer_topk_mxfp8(
        &self,
        stream: &CudaStream,
        iq_buf: CUdeviceptr,
        k_bar_cache: CUdeviceptr,
        k_bar_s: CUdeviceptr,
        scores_scratch: CUdeviceptr,
        global_hist_scratch: CUdeviceptr,
        selected_blocks: CUdeviceptr,
        num_selected: CUdeviceptr,
        start_pos_ptr: CUdeviceptr,
        start_pos_scalar: i32,
        t_len: i32,
        scores_stride: i32,
        stage1_tiles: u32,
    ) -> CudaResult<()> {
        let use_pdl = Self::use_pdl_i32();
        {
            let mut a0 = iq_buf;
            let mut a1 = k_bar_cache;
            let mut a2 = k_bar_s;
            let mut a3 = scores_scratch;
            let mut a4 = global_hist_scratch;
            let mut a5 = start_pos_ptr;
            let mut a6 = start_pos_scalar;
            let mut a7 = scores_stride;
            let mut a8 = use_pdl;
            let mut params = [
                &mut a0 as *mut _ as *mut c_void,
                &mut a1 as *mut _ as *mut c_void,
                &mut a2 as *mut _ as *mut c_void,
                &mut a3 as *mut _ as *mut c_void,
                &mut a4 as *mut _ as *mut c_void,
                &mut a5 as *mut _ as *mut c_void,
                &mut a6 as *mut _ as *mut c_void,
                &mut a7 as *mut _ as *mut c_void,
                &mut a8 as *mut _ as *mut c_void,
            ];
            self.fn_qsa_idx_topk_s1.launch_pdl(
                (stage1_tiles, t_len as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )?;
        }
        {
            let mut a0 = scores_scratch;
            let mut a1 = global_hist_scratch;
            let mut a2 = selected_blocks;
            let mut a3 = num_selected;
            let mut a4 = start_pos_ptr;
            let mut a5 = start_pos_scalar;
            let mut a6 = scores_stride;
            let mut a7 = use_pdl;
            let mut params = [
                &mut a0 as *mut _ as *mut c_void,
                &mut a1 as *mut _ as *mut c_void,
                &mut a2 as *mut _ as *mut c_void,
                &mut a3 as *mut _ as *mut c_void,
                &mut a4 as *mut _ as *mut c_void,
                &mut a5 as *mut _ as *mut c_void,
                &mut a6 as *mut _ as *mut c_void,
                &mut a7 as *mut _ as *mut c_void,
            ];
            self.fn_qsa_idx_topk_s2.launch_pdl(
                (1, t_len as u32, 1),
                (512, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    /// Tiled QMMA.SF Prefill QSA Indexer Top-512 (loops in strips of `Q_TILE = 32` tokens so
    /// score scratch stays <= 32 MiB even at 1M context!). Short-circuits cleanly when `n_comp_max <= 512`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_indexer_prefill_qmmaf_topk(
        &self,
        stream: &CudaStream,
        iq_bf16: CUdeviceptr,       // [T, 4, 128] BF16
        iq_q_scratch: CUdeviceptr,  // [T * 4, 128] E4M3
        iq_s_scratch: CUdeviceptr,  // [T * 4, 4]   UE8M0
        k_bar_q: CUdeviceptr,       // [max_blocks, 128] E4M3
        k_bar_s: CUdeviceptr,       // [max_blocks, 4]   UE8M0
        scores_strip: CUdeviceptr,  // [32, scores_stride] FP32
        hist_strip: CUdeviceptr,    // [32, 2048] U32 (zero-init)
        selected_blocks: CUdeviceptr, // [T, 512] I32
        num_selected: CUdeviceptr,    // [T] I32
        start_pos: i32,
        t_len: i32,
        scores_stride: i32,
    ) -> CudaResult<()> {
        self.qsa_indexer_prefill_qmmaf_topk_rows(
            stream,
            iq_bf16,
            iq_q_scratch,
            iq_s_scratch,
            k_bar_q,
            k_bar_s,
            scores_strip,
            hist_strip,
            selected_blocks,
            num_selected,
            start_pos,
            t_len,
            scores_stride,
            32,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_indexer_prefill_qmmaf_topk_rows(
        &self,
        stream: &CudaStream,
        iq_bf16: CUdeviceptr,       // [T, 4, 128] BF16
        iq_q_scratch: CUdeviceptr,  // [T * 4, 128] E4M3
        iq_s_scratch: CUdeviceptr,  // [T * 4, 4]   UE8M0
        k_bar_q: CUdeviceptr,       // [max_blocks, 128] E4M3
        k_bar_s: CUdeviceptr,       // [max_blocks, 4]   UE8M0
        scores_strip: CUdeviceptr,  // [scores_f32_rows, scores_stride] FP32 (= 2*rows FP16)
        hist_strip: CUdeviceptr,    // unused by stage2_fp16
        selected_blocks: CUdeviceptr, // [T, 512] I32
        num_selected: CUdeviceptr,    // [T] I32
        start_pos: i32,
        t_len: i32,
        scores_stride: i32,
        scores_f32_rows: i32,
    ) -> CudaResult<()> {
        let max_comp_all = (start_pos + t_len) >> 2;
        if max_comp_all <= 512 {
            // Dense regime: stage2 fills [0..n_comp) directly with zero scoring!
            let use_pdl = Self::use_pdl_i32();
            let mut a0 = scores_strip;
            let mut a1 = hist_strip;
            let mut a2 = selected_blocks;
            let mut a3 = num_selected;
            let mut a4: CUdeviceptr = 0;
            let mut a5 = start_pos;
            let mut a6 = scores_stride;
            let mut a7 = use_pdl;
            let mut params = [
                &mut a0 as *mut _ as *mut c_void,
                &mut a1 as *mut _ as *mut c_void,
                &mut a2 as *mut _ as *mut c_void,
                &mut a3 as *mut _ as *mut c_void,
                &mut a4 as *mut _ as *mut c_void,
                &mut a5 as *mut _ as *mut c_void,
                &mut a6 as *mut _ as *mut c_void,
                &mut a7 as *mut _ as *mut c_void,
            ];
            return self.fn_qsa_idx_topk_s2.launch(
                (1, t_len as u32, 1),
                (512, 1, 1),
                0,
                stream,
                &mut params,
            );
        }

        // Quantize all T * 4 indexer Q heads [T * 4, 128] BF16 -> MXFP8 once
        self.quantize_bf16_to_mxfp8_fast(stream, iq_bf16, iq_q_scratch, iq_s_scratch, t_len * 4, 128)?;
        let _ = hist_strip; // Unused: stage2_fp16 builds private 8 KiB SMEM histogram with ZERO global atomics!

        // Dynamic strip sizing inside `scores_f32_rows * max_blocks` FP32 (= 2*rows FP16) scratch:
        // At ctx=4K (n_comp<=1024), ALL 2048 tokens run in ONE strip!
        // At ctx=128K (n_comp=32K), 2048 tokens/strip!
        // At ctx=1M (n_comp=262K, scores_f32_rows=128), 256 tokens/strip -> 256 CTAs saturating all 170 SMs!
        if scores_stride < 8 || scores_stride % 8 != 0 {
            return Err(crate::ffi::CudaError::InvalidArgument(format!(
                "qsa_indexer_prefill_qmmaf_topk_rows requires 16B-aligned scores_stride % 8 == 0 (got {scores_stride})"
            )));
        }
        let buf_u16_cap = (scores_stride as usize) * ((scores_f32_rows.max(1) as usize) * 2);
        let buf_bytes = buf_u16_cap * 2;

        // Wave 2 Step 5B: L2-Resident K-Tiled Streaming QSA Indexer for long contexts (> 128K)!
        // Keeps both the [strip_len, 16384] FP16 tile (16 MiB) and [strip_len, num_tiles*512]
        // packed uint64_t candidates (<= 32 MiB) simultaneously inside the RTX 5090's 96 MiB L2!
        const K_TILE: i32 = 16_384;
        let max_tiles = (max_comp_all + K_TILE - 1) / K_TILE;
        let max_cands = max_tiles * 512;
        let tiled_row_bytes = (K_TILE as usize) * 2 + (max_cands as usize) * 8;
        let l2_budget = buf_bytes.saturating_sub(256).min(48 * 1024 * 1024);
        let tiled_max_strip = ((l2_budget / tiled_row_bytes).min(512) & !31) as i32;

        if max_comp_all > 32_768 && tiled_max_strip >= 32 {
            let mut q_off = 0i32;
            while q_off < t_len {
                let strip_len = (t_len - q_off).min(tiled_max_strip);
                let strip_start_pos = start_pos + q_off;
                let n_comp_max = (strip_start_pos + strip_len) >> 2;
                let sel_ptr = selected_blocks + (q_off as u64) * 512 * 4;
                let nsel_ptr = num_selected + (q_off as u64) * 4;

                let tile_scores_bytes = (((strip_len as usize) * (K_TILE as usize) * 2) + 255) & !255;
                let tile_scores_ptr = scores_strip;
                let cand_ptr = scores_strip + tile_scores_bytes as u64;
                let strip_tiles = ((n_comp_max + K_TILE - 1) / K_TILE).max(1);
                let total_cands = strip_tiles * 512;

                if n_comp_max > 512 {
                    let grid_y = ((strip_len + 31) / 32) as u32;
                    for tile_idx in 0..strip_tiles {
                        let k_base = tile_idx * K_TILE;
                        let tile_k_rem = (n_comp_max - k_base).min(K_TILE);
                        let grid_x = ((tile_k_rem + 127) / 128) as u32;
                        {
                            let mut a0 = iq_q_scratch + (q_off as u64) * 4 * 128;
                            let mut a1 = iq_s_scratch + (q_off as u64) * 4 * 4;
                            let mut a2 = k_bar_q;
                            let mut a3 = k_bar_s;
                            let mut a4 = tile_scores_ptr;
                            let mut a5 = strip_start_pos;
                            let mut a6 = strip_len;
                            let mut a7 = n_comp_max;
                            let mut a8 = K_TILE;
                            let mut a9 = k_base;
                            let mut params = [
                                &mut a0 as *mut _ as *mut c_void,
                                &mut a1 as *mut _ as *mut c_void,
                                &mut a2 as *mut _ as *mut c_void,
                                &mut a3 as *mut _ as *mut c_void,
                                &mut a4 as *mut _ as *mut c_void,
                                &mut a5 as *mut _ as *mut c_void,
                                &mut a6 as *mut _ as *mut c_void,
                                &mut a7 as *mut _ as *mut c_void,
                                &mut a8 as *mut _ as *mut c_void,
                                &mut a9 as *mut _ as *mut c_void,
                            ];
                            self.fn_qsa_idx_prefill_qmmaf.launch(
                                (grid_x, grid_y, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                &mut params,
                            )?;
                        }
                        {
                            let mut a0 = tile_scores_ptr;
                            let mut a1 = cand_ptr;
                            let mut a2 = strip_start_pos;
                            let mut a3 = K_TILE;
                            let mut a4 = k_base;
                            let mut a5 = K_TILE;
                            let mut a6 = tile_idx;
                            let mut a7 = max_cands;
                            let mut params = [
                                &mut a0 as *mut _ as *mut c_void,
                                &mut a1 as *mut _ as *mut c_void,
                                &mut a2 as *mut _ as *mut c_void,
                                &mut a3 as *mut _ as *mut c_void,
                                &mut a4 as *mut _ as *mut c_void,
                                &mut a5 as *mut _ as *mut c_void,
                                &mut a6 as *mut _ as *mut c_void,
                                &mut a7 as *mut _ as *mut c_void,
                            ];
                            self.fn_qsa_idx_topk_s2_fp16_tile.launch(
                                (strip_len as u32, 1, 1),
                                (512, 1, 1),
                                0,
                                stream,
                                &mut params,
                            )?;
                        }
                    }
                }

                {
                    let mut a0 = cand_ptr;
                    let mut a1 = sel_ptr;
                    let mut a2 = nsel_ptr;
                    let mut a3 = strip_start_pos;
                    let mut a4 = max_cands;
                    let mut a5 = total_cands;
                    let mut params = [
                        &mut a0 as *mut _ as *mut c_void,
                        &mut a1 as *mut _ as *mut c_void,
                        &mut a2 as *mut _ as *mut c_void,
                        &mut a3 as *mut _ as *mut c_void,
                        &mut a4 as *mut _ as *mut c_void,
                        &mut a5 as *mut _ as *mut c_void,
                    ];
                    self.fn_qsa_idx_topk_s3_merge.launch(
                        (strip_len as u32, 1, 1),
                        (512, 1, 1),
                        0,
                        stream,
                        &mut params,
                    )?;
                }

                q_off += strip_len;
            }
            return Ok(());
        }

        let mut q_off = 0i32;
        while q_off < t_len {
            let max_rem_n_comp = ((start_pos + t_len) >> 2).max(8);
            let dyn_stride = ((max_rem_n_comp + 7) & !7).min(scores_stride).max(8);
            let l2_u16_cap = buf_u16_cap.min(24 * 1024 * 1024); // <= 48 MiB L2-resident
            let max_strip = ((l2_u16_cap / (dyn_stride as usize)).clamp(1, 2048) & !31).max(32) as i32;
            let strip_len = (t_len - q_off).min(max_strip);
            let strip_start_pos = start_pos + q_off;
            let n_comp_max = (strip_start_pos + strip_len) >> 2;
            let sel_ptr = selected_blocks + (q_off as u64) * 512 * 4;
            let nsel_ptr = num_selected + (q_off as u64) * 4;

            if n_comp_max > 512 {
                let grid_x = ((n_comp_max + 127) / 128) as u32;
                let grid_y = ((strip_len + 31) / 32) as u32;
                let mut a0 = iq_q_scratch + (q_off as u64) * 4 * 128;
                let mut a1 = iq_s_scratch + (q_off as u64) * 4 * 4;
                let mut a2 = k_bar_q;
                let mut a3 = k_bar_s;
                let mut a4 = scores_strip;
                let mut a5 = strip_start_pos;
                let mut a6 = strip_len;
                let mut a7 = n_comp_max;
                let mut a8 = dyn_stride;
                let mut a9: i32 = 0;
                let mut params = [
                    &mut a0 as *mut _ as *mut c_void,
                    &mut a1 as *mut _ as *mut c_void,
                    &mut a2 as *mut _ as *mut c_void,
                    &mut a3 as *mut _ as *mut c_void,
                    &mut a4 as *mut _ as *mut c_void,
                    &mut a5 as *mut _ as *mut c_void,
                    &mut a6 as *mut _ as *mut c_void,
                    &mut a7 as *mut _ as *mut c_void,
                    &mut a8 as *mut _ as *mut c_void,
                    &mut a9 as *mut _ as *mut c_void,
                ];
                self.fn_qsa_idx_prefill_qmmaf.launch(
                    (grid_x, grid_y, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut params,
                )?;
            }

            {
                let mut a0 = scores_strip;
                let mut a1 = sel_ptr;
                let mut a2 = nsel_ptr;
                let mut a3 = strip_start_pos;
                let mut a4 = dyn_stride;
                let mut params = [
                    &mut a0 as *mut _ as *mut c_void,
                    &mut a1 as *mut _ as *mut c_void,
                    &mut a2 as *mut _ as *mut c_void,
                    &mut a3 as *mut _ as *mut c_void,
                    &mut a4 as *mut _ as *mut c_void,
                ];
                self.fn_qsa_idx_topk_s2_fp16.launch(
                    (strip_len as u32, 1, 1),
                    (512, 1, 1),
                    0,
                    stream,
                    &mut params,
                )?;
            }

            q_off += strip_len;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_prefill_union_sparse_fa(
        &self,
        stream: &CudaStream,
        q_buf: CUdeviceptr,
        q_proj_buf: CUdeviceptr,
        k_cache_data: CUdeviceptr,
        k_cache_scale: CUdeviceptr,
        v_cache_data: CUdeviceptr,
        v_cache_scale: CUdeviceptr,
        selected_blocks: CUdeviceptr,
        num_selected: CUdeviceptr,
        attn_out: CUdeviceptr,
        start_pos: i32,
        t_len: i32,
        max_seq: i32,
        kv_mode: QsaKvMode,
    ) -> CudaResult<()> {
        let mut a0 = q_buf;
        let mut a1 = q_proj_buf;
        let mut a2 = k_cache_data;
        let mut a3 = k_cache_scale;
        let mut a4 = v_cache_data;
        let mut a5 = v_cache_scale;
        let mut a6 = selected_blocks;
        let mut a7 = num_selected;
        let mut a8 = attn_out;
        let mut a9 = start_pos;
        let mut a10 = t_len;
        let mut a11 = max_seq;
        let mut a12 = kv_mode.as_i32();
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
            &mut a11 as *mut _ as *mut c_void,
            &mut a12 as *mut _ as *mut c_void,
        ];
        let grid_y = ((t_len + 1) / 2) as u32;
        self.fn_qsa_prefill_union_fa.launch(
            (2, grid_y, 1),
            (128, 1, 1),
            30_848,
            stream,
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_sparse_attn(
        &self,
        stream: &CudaStream,
        q_buf: CUdeviceptr,
        q_proj_buf: CUdeviceptr,
        k_cache_data: CUdeviceptr,
        k_cache_scale: CUdeviceptr,
        v_cache_data: CUdeviceptr,
        v_cache_scale: CUdeviceptr,
        selected_blocks: CUdeviceptr,
        num_selected: CUdeviceptr,
        part_o: CUdeviceptr,
        part_m: CUdeviceptr,
        part_l: CUdeviceptr,
        attn_out: CUdeviceptr,
        start_pos_ptr: CUdeviceptr,
        start_pos_scalar: i32,
        t_len: i32,
        max_seq: i32,
        num_splits: i32,
        kv_mode: QsaKvMode,
    ) -> CudaResult<()> {
        let use_pdl = Self::use_pdl_i32();
        {
            let mut a0 = q_buf;
            let mut a1 = k_cache_data;
            let mut a2 = k_cache_scale;
            let mut a3 = v_cache_data;
            let mut a4 = v_cache_scale;
            let mut a5 = selected_blocks;
            let mut a6 = num_selected;
            let mut a7 = part_o;
            let mut a8 = part_m;
            let mut a9 = part_l;
            let mut a10 = start_pos_ptr;
            let mut a11 = start_pos_scalar;
            let mut a12 = max_seq;
            let mut a13 = num_splits;
            let mut a14 = kv_mode.as_i32();
            let mut a15 = use_pdl;
            let mut params = [
                &mut a0 as *mut _ as *mut c_void,
                &mut a1 as *mut _ as *mut c_void,
                &mut a2 as *mut _ as *mut c_void,
                &mut a3 as *mut _ as *mut c_void,
                &mut a4 as *mut _ as *mut c_void,
                &mut a5 as *mut _ as *mut c_void,
                &mut a6 as *mut _ as *mut c_void,
                &mut a7 as *mut _ as *mut c_void,
                &mut a8 as *mut _ as *mut c_void,
                &mut a9 as *mut _ as *mut c_void,
                &mut a10 as *mut _ as *mut c_void,
                &mut a11 as *mut _ as *mut c_void,
                &mut a12 as *mut _ as *mut c_void,
                &mut a13 as *mut _ as *mut c_void,
                &mut a14 as *mut _ as *mut c_void,
                &mut a15 as *mut _ as *mut c_void,
            ];
            self.fn_qsa_attn_splitk.launch_pdl(
                ((2 * num_splits) as u32, t_len as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )?;
        }
        {
            let mut a0 = part_o;
            let mut a1 = part_m;
            let mut a2 = part_l;
            let mut a3 = q_proj_buf;
            let mut a4 = attn_out;
            let mut a5 = num_splits;
            let mut a6 = use_pdl;
            let mut a7 = 0i32;
            let mut a8: CUdeviceptr = 0;
            let mut a9: CUdeviceptr = 0;
            let mut params = [
                &mut a0 as *mut _ as *mut c_void,
                &mut a1 as *mut _ as *mut c_void,
                &mut a2 as *mut _ as *mut c_void,
                &mut a3 as *mut _ as *mut c_void,
                &mut a4 as *mut _ as *mut c_void,
                &mut a5 as *mut _ as *mut c_void,
                &mut a6 as *mut _ as *mut c_void,
                &mut a7 as *mut _ as *mut c_void,
                &mut a8 as *mut _ as *mut c_void,
                &mut a9 as *mut _ as *mut c_void,
            ];
            self.fn_qsa_attn_reduce_gate.launch_pdl(
                (64, t_len as u32, 1),
                (64, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_sparse_attn_fused_quant(
        &self,
        stream: &CudaStream,
        q_in: CUdeviceptr,
        q_proj_buf: CUdeviceptr,
        k_cache_data: CUdeviceptr,
        k_cache_scale: CUdeviceptr,
        v_cache_data: CUdeviceptr,
        v_cache_scale: CUdeviceptr,
        selected_blocks: CUdeviceptr,
        num_selected: CUdeviceptr,
        part_o: CUdeviceptr,
        part_m: CUdeviceptr,
        part_l: CUdeviceptr,
        attn_out: CUdeviceptr,
        act_q_out: CUdeviceptr,
        act_s_out: CUdeviceptr,
        start_pos_ptr: CUdeviceptr,
        start_pos_scalar: i32,
        t_len: i32,
        max_seq: i32,
        num_splits: i32,
        kv_mode: QsaKvMode,
        q_row_stride: i32,
    ) -> CudaResult<()> {
        let use_pdl = Self::use_pdl_i32();
        {
            let mut a0 = q_in;
            let mut a1 = k_cache_data;
            let mut a2 = k_cache_scale;
            let mut a3 = v_cache_data;
            let mut a4 = v_cache_scale;
            let mut a5 = selected_blocks;
            let mut a6 = num_selected;
            let mut a7 = part_o;
            let mut a8 = part_m;
            let mut a9 = part_l;
            let mut a10 = start_pos_ptr;
            let mut a11 = start_pos_scalar;
            let mut a12 = max_seq;
            let mut a13 = num_splits;
            let mut a14 = kv_mode.as_i32();
            let mut a15 = use_pdl;
            let mut params = [
                &mut a0 as *mut _ as *mut c_void,
                &mut a1 as *mut _ as *mut c_void,
                &mut a2 as *mut _ as *mut c_void,
                &mut a3 as *mut _ as *mut c_void,
                &mut a4 as *mut _ as *mut c_void,
                &mut a5 as *mut _ as *mut c_void,
                &mut a6 as *mut _ as *mut c_void,
                &mut a7 as *mut _ as *mut c_void,
                &mut a8 as *mut _ as *mut c_void,
                &mut a9 as *mut _ as *mut c_void,
                &mut a10 as *mut _ as *mut c_void,
                &mut a11 as *mut _ as *mut c_void,
                &mut a12 as *mut _ as *mut c_void,
                &mut a13 as *mut _ as *mut c_void,
                &mut a14 as *mut _ as *mut c_void,
                &mut a15 as *mut _ as *mut c_void,
            ];
            self.fn_qsa_attn_splitk.launch_pdl(
                ((2 * num_splits) as u32, t_len as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )?;
        }
        {
            let mut a0 = part_o;
            let mut a1 = part_m;
            let mut a2 = part_l;
            let mut a3 = q_proj_buf;
            let mut a4 = attn_out;
            let mut a5 = num_splits;
            let mut a6 = use_pdl;
            let mut a7 = q_row_stride;
            let mut a8 = act_q_out;
            let mut a9 = act_s_out;
            let mut params = [
                &mut a0 as *mut _ as *mut c_void,
                &mut a1 as *mut _ as *mut c_void,
                &mut a2 as *mut _ as *mut c_void,
                &mut a3 as *mut _ as *mut c_void,
                &mut a4 as *mut _ as *mut c_void,
                &mut a5 as *mut _ as *mut c_void,
                &mut a6 as *mut _ as *mut c_void,
                &mut a7 as *mut _ as *mut c_void,
                &mut a8 as *mut _ as *mut c_void,
                &mut a9 as *mut _ as *mut c_void,
            ];
            self.fn_qsa_attn_reduce_gate.launch_pdl(
                (64, t_len as u32, 1),
                (64, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_sparse_attn_reduce_gate(
        &self,
        stream: &CudaStream,
        part_o: CUdeviceptr,
        part_m: CUdeviceptr,
        part_l: CUdeviceptr,
        q_proj_buf: CUdeviceptr,
        attn_out: CUdeviceptr,
        t_len: i32,
        num_splits: i32,
    ) -> CudaResult<()> {
        let mut a0 = part_o;
        let mut a1 = part_m;
        let mut a2 = part_l;
        let mut a3 = q_proj_buf;
        let mut a4 = attn_out;
        let mut a5 = num_splits;
        let mut a6 = Self::use_pdl_i32();
        let mut a7 = 0i32;
        let mut a8: CUdeviceptr = 0;
        let mut a9: CUdeviceptr = 0;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
        ];
        self.fn_qsa_attn_reduce_gate.launch_pdl(
            (64, t_len as u32, 1),
            (64, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_prep_and_indexer_t1(
        &self,
        stream: &CudaStream,
        qkv_idx_buf: CUdeviceptr,
        q_norm_w: CUdeviceptr,
        k_norm_w: CUdeviceptr,
        idx_q_ln_w: CUdeviceptr,
        idx_k_ln_w: CUdeviceptr,
        q_out: CUdeviceptr,
        k_cache_data: CUdeviceptr,
        k_cache_scale: CUdeviceptr,
        v_cache_data: CUdeviceptr,
        v_cache_scale: CUdeviceptr,
        tail_raw_k: CUdeviceptr,
        iq_out: CUdeviceptr,
        k_bar_cache: CUdeviceptr,
        start_pos_ptr: CUdeviceptr,
        start_pos_scalar: i32,
        max_seq: i32,
        kv_mode: QsaKvMode,
        eps: f32,
    ) -> CudaResult<()> {
        self.qsa_prep_and_indexer_t1_mxfp8(
            stream, qkv_idx_buf, q_norm_w, k_norm_w, idx_q_ln_w, idx_k_ln_w, q_out,
            k_cache_data, k_cache_scale, v_cache_data, v_cache_scale, tail_raw_k, iq_out,
            k_bar_cache, 0, start_pos_ptr, start_pos_scalar, max_seq, kv_mode, eps,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_prep_and_indexer_t1_mxfp8(
        &self,
        stream: &CudaStream,
        qkv_idx_buf: CUdeviceptr,
        q_norm_w: CUdeviceptr,
        k_norm_w: CUdeviceptr,
        idx_q_ln_w: CUdeviceptr,
        idx_k_ln_w: CUdeviceptr,
        q_out: CUdeviceptr,
        k_cache_data: CUdeviceptr,
        k_cache_scale: CUdeviceptr,
        v_cache_data: CUdeviceptr,
        v_cache_scale: CUdeviceptr,
        tail_raw_k: CUdeviceptr,
        iq_out: CUdeviceptr,
        k_bar_cache: CUdeviceptr,
        k_bar_s: CUdeviceptr,
        start_pos_ptr: CUdeviceptr,
        start_pos_scalar: i32,
        max_seq: i32,
        kv_mode: QsaKvMode,
        eps: f32,
    ) -> CudaResult<()> {
        let mut a0 = qkv_idx_buf;
        let mut a1 = q_norm_w;
        let mut a2 = k_norm_w;
        let mut a3 = idx_q_ln_w;
        let mut a4 = idx_k_ln_w;
        let mut a5 = q_out;
        let mut a6 = k_cache_data;
        let mut a7 = k_cache_scale;
        let mut a8 = v_cache_data;
        let mut a9 = v_cache_scale;
        let mut a10 = tail_raw_k;
        let mut a11 = iq_out;
        let mut a12 = k_bar_cache;
        let mut a13 = k_bar_s;
        let mut a14 = start_pos_ptr;
        let mut a15 = start_pos_scalar;
        let mut a16 = max_seq;
        let mut a17 = kv_mode.as_i32();
        let mut a18 = eps;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
            &mut a11 as *mut _ as *mut c_void,
            &mut a12 as *mut _ as *mut c_void,
            &mut a13 as *mut _ as *mut c_void,
            &mut a14 as *mut _ as *mut c_void,
            &mut a15 as *mut _ as *mut c_void,
            &mut a16 as *mut _ as *mut c_void,
            &mut a17 as *mut _ as *mut c_void,
            &mut a18 as *mut _ as *mut c_void,
        ];
        self.fn_qsa_prep_idx_t1
            .launch_pdl((25, 1, 1), (128, 1, 1), 0, stream, &mut params)
    }

    // ------------------------------------------------------------------------
    // Hyper-Connection Kernels
    // ------------------------------------------------------------------------

    pub unsafe fn hc_embed_broadcast(
        &self,
        stream: &CudaStream,
        emb: CUdeviceptr,
        r_wide: CUdeviceptr,
        inv_rms_out: CUdeviceptr,
        t_len: i32,
        eps: f32,
    ) -> CudaResult<()> {
        self.hc_embed_broadcast_with_norm(stream, emb, r_wide, inv_rms_out, 0, 0, t_len, eps)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_embed_broadcast_with_norm(
        &self,
        stream: &CudaStream,
        emb: CUdeviceptr,
        r_wide: CUdeviceptr,
        inv_rms_out: CUdeviceptr,
        next_w_norm: CUdeviceptr,
        n_norm_h2_out: CUdeviceptr,
        t_len: i32,
        eps: f32,
    ) -> CudaResult<()> {
        let mut a0 = emb;
        let mut a1 = r_wide;
        let mut a2 = inv_rms_out;
        let mut a3 = next_w_norm;
        let mut a4 = n_norm_h2_out;
        let mut a5 = eps;
        let mut a6 = Self::use_pdl_i32();
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
        ];
        self.fn_hc_embed_broadcast
            .launch_pdl((1, t_len as u32, 1), (256, 1, 1), 0, stream, &mut params)
    }

    pub unsafe fn hc_rms_stats(
        &self,
        stream: &CudaStream,
        r_wide: CUdeviceptr,
        inv_rms_out: CUdeviceptr,
        t_len: i32,
        eps: f32,
    ) -> CudaResult<()> {
        self.hc_rms_stats_with_norm(stream, r_wide, inv_rms_out, 0, 0, t_len, eps)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_rms_stats_with_norm(
        &self,
        stream: &CudaStream,
        r_wide: CUdeviceptr,
        inv_rms_out: CUdeviceptr,
        next_w_norm: CUdeviceptr,
        n_norm_h2_out: CUdeviceptr,
        t_len: i32,
        eps: f32,
    ) -> CudaResult<()> {
        let mut a0 = r_wide;
        let mut a1 = inv_rms_out;
        let mut a2 = next_w_norm;
        let mut a3 = n_norm_h2_out;
        let mut a4 = eps;
        let mut a5 = Self::use_pdl_i32();
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
        ];
        self.fn_hc_rms_stats
            .launch_pdl((4, t_len as u32, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_inject_and_rms_stats(
        &self,
        stream: &CudaStream,
        r_wide: CUdeviceptr,
        y_in: CUdeviceptr,
        inj: CUdeviceptr,
        inv_rms_out: CUdeviceptr,
        num_slots: i32,
        t_len: i32,
        eps: f32,
    ) -> CudaResult<()> {
        self.hc_inject_and_rms_stats_with_norm(stream, r_wide, y_in, inj, inv_rms_out, 0, 0, num_slots, t_len, eps)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_inject_and_rms_stats_with_norm(
        &self,
        stream: &CudaStream,
        r_wide: CUdeviceptr,
        y_in: CUdeviceptr,
        inj: CUdeviceptr,
        inv_rms_out: CUdeviceptr,
        next_w_norm: CUdeviceptr,
        n_norm_h2_out: CUdeviceptr,
        num_slots: i32,
        t_len: i32,
        eps: f32,
    ) -> CudaResult<()> {
        let mut a0 = r_wide;
        let mut a1 = y_in;
        let mut a2 = inj;
        let mut a3 = inv_rms_out;
        let mut a4 = next_w_norm;
        let mut a5 = n_norm_h2_out;
        let mut a6 = num_slots;
        let mut a7 = eps;
        let mut a8 = Self::use_pdl_i32();
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
        ];
        self.fn_hc_inject_rms
            .launch_pdl((4, t_len as u32, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_down_inj_mxfp8(
        &self,
        stream: &CudaStream,
        r_wide: CUdeviceptr,
        inv_rms: CUdeviceptr,
        w_norm: CUdeviceptr,
        w_q: CUdeviceptr,
        w_s: CUdeviceptr,
        a_out: CUdeviceptr,
        inj_out: CUdeviceptr,
        out_rows: u32,
        t_len: i32,
    ) -> CudaResult<()> {
        self.hc_down_inj_mxfp8_pre(
            stream, r_wide, inv_rms, 0, w_norm, 0, w_q, w_s, a_out, inj_out, out_rows, t_len,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_down_inj_mxfp8_pre(
        &self,
        stream: &CudaStream,
        r_wide: CUdeviceptr,
        inv_rms: CUdeviceptr,
        hc_sq_in: CUdeviceptr,
        w_norm: CUdeviceptr,
        n_norm_h2_in: CUdeviceptr,
        w_q: CUdeviceptr,
        w_s: CUdeviceptr,
        a_out: CUdeviceptr,
        inj_out: CUdeviceptr,
        out_rows: u32,
        t_len: i32,
    ) -> CudaResult<()> {
        let mut a0 = r_wide;
        let mut a1 = inv_rms;
        let mut a2 = hc_sq_in;
        let mut a3 = w_norm;
        let mut a4 = n_norm_h2_in;
        let mut a5 = w_q;
        let mut a6 = w_s;
        let mut a7 = a_out;
        let mut a8 = inj_out;
        let mut a9 = out_rows as i32;
        let mut a10 = Self::use_pdl_i32();
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
        ];
        self.fn_hc_down_inj_mxfp8.launch_pdl(
            (out_rows, t_len as u32, 1),
            (256, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_down_inj_bf16(
        &self,
        stream: &CudaStream,
        r_wide: CUdeviceptr,
        inv_rms: CUdeviceptr,
        w_norm: CUdeviceptr,
        w_bf16: CUdeviceptr,
        a_out: CUdeviceptr,
        inj_out: CUdeviceptr,
        out_rows: u32,
        t_len: i32,
    ) -> CudaResult<()> {
        let mut a0 = r_wide;
        let mut a1 = inv_rms;
        let mut a2 = w_norm;
        let mut a3 = w_bf16;
        let mut a4 = a_out;
        let mut a5 = inj_out;
        let mut a6 = out_rows as i32;
        let mut a7 = Self::use_pdl_i32();
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
        ];
        self.fn_hc_down_inj_bf16.launch_pdl(
            ((out_rows + 1) / 2, t_len as u32, 1),
            (256, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_up_mix_mxfp8(
        &self,
        stream: &CudaStream,
        a_in: CUdeviceptr,
        r_wide: CUdeviceptr,
        inv_rms: CUdeviceptr,
        w_norm: CUdeviceptr,
        w_up_q: CUdeviceptr,
        w_up_s: CUdeviceptr,
        mixed_out: CUdeviceptr,
        dflash_tap_out: CUdeviceptr,
        dflash_tap_stride: i32,
        dflash_tap_col_offset: i32,
        t_len: i32,
    ) -> CudaResult<()> {
        self.hc_up_mix_mxfp8_pre(
            stream, a_in, r_wide, inv_rms, 0, w_norm, 0, w_up_q, w_up_s, mixed_out, dflash_tap_out,
            dflash_tap_stride, dflash_tap_col_offset, t_len,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_up_mix_mxfp8_pre(
        &self,
        stream: &CudaStream,
        a_in: CUdeviceptr,
        r_wide: CUdeviceptr,
        inv_rms: CUdeviceptr,
        hc_sq_zero_opt: CUdeviceptr,
        w_norm: CUdeviceptr,
        n_norm_h2_in: CUdeviceptr,
        w_up_q: CUdeviceptr,
        w_up_s: CUdeviceptr,
        mixed_out: CUdeviceptr,
        dflash_tap_out: CUdeviceptr,
        dflash_tap_stride: i32,
        dflash_tap_col_offset: i32,
        t_len: i32,
    ) -> CudaResult<()> {
        let mut a0 = a_in;
        let mut a1 = r_wide;
        let mut a2 = inv_rms;
        let mut a3 = hc_sq_zero_opt;
        let mut a4 = w_norm;
        let mut a5 = n_norm_h2_in;
        let mut a6 = w_up_q;
        let mut a7 = w_up_s;
        let mut a8 = mixed_out;
        let mut a9 = dflash_tap_out;
        let mut a10 = dflash_tap_stride;
        let mut a11 = dflash_tap_col_offset;
        let mut a12 = Self::use_pdl_i32();
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
            &mut a11 as *mut _ as *mut c_void,
            &mut a12 as *mut _ as *mut c_void,
        ];
        self.fn_hc_up_mix_mxfp8
            .launch_pdl((256, t_len as u32, 1), (128, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_up_mix_bf16(
        &self,
        stream: &CudaStream,
        a_in: CUdeviceptr,
        r_wide: CUdeviceptr,
        inv_rms: CUdeviceptr,
        w_norm: CUdeviceptr,
        w_up_bf16: CUdeviceptr,
        mixed_out: CUdeviceptr,
        dflash_tap_out: CUdeviceptr,
        dflash_tap_stride: i32,
        dflash_tap_col_offset: i32,
        t_len: i32,
    ) -> CudaResult<()> {
        let mut a0 = a_in;
        let mut a1 = r_wide;
        let mut a2 = inv_rms;
        let mut a3 = w_norm;
        let mut a4 = w_up_bf16;
        let mut a5 = mixed_out;
        let mut a6 = dflash_tap_out;
        let mut a7 = dflash_tap_stride;
        let mut a8 = dflash_tap_col_offset;
        let mut a9 = Self::use_pdl_i32();
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
        ];
        self.fn_hc_up_mix_bf16
            .launch_pdl((256, t_len as u32, 1), (128, 1, 1), 0, stream, &mut params)
    }

    // ------------------------------------------------------------------------
    // PLE Kernels
    // ------------------------------------------------------------------------

    pub unsafe fn ple_dequant_fp8(
        &self,
        stream: &CudaStream,
        ple_fp8: CUdeviceptr,
        ple_emb_out: CUdeviceptr,
        weight_scale: f32,
        t_len: i32,
    ) -> CudaResult<()> {
        let mut a0 = ple_fp8;
        let mut a1 = ple_emb_out;
        let mut a2 = weight_scale;
        let mut a3 = Self::use_pdl_i32();
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
        ];
        self.fn_ple_dequant_fp8
            .launch_pdl((8, t_len as u32, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ple_norm_gate_and_normconv(
        &self,
        stream: &CudaStream,
        key_raw: CUdeviceptr,
        val_raw: CUdeviceptr,
        r_wide: CUdeviceptr,
        w_norm_key: CUdeviceptr,
        w_norm_qry: CUdeviceptr,
        w_norm_conv: CUdeviceptr,
        u_out: CUdeviceptr,
        u_norm_out: CUdeviceptr,
        t_len: i32,
        eps: f32,
    ) -> CudaResult<()> {
        let mut a0 = key_raw;
        let mut a1 = val_raw;
        let mut a2 = r_wide;
        let mut a3 = w_norm_key;
        let mut a4 = w_norm_qry;
        let mut a5 = w_norm_conv;
        let mut a6 = u_out;
        let mut a7 = u_norm_out;
        let mut a8 = eps;
        let mut a9 = Self::use_pdl_i32();
        let mut a10 = 0i32;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
        ];
        self.fn_ple_norm_gate_conv
            .launch_pdl((4, t_len as u32, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ple_norm_gate_and_normconv_strided(
        &self,
        stream: &CudaStream,
        key_raw: CUdeviceptr,
        val_raw: CUdeviceptr,
        r_wide: CUdeviceptr,
        w_norm_key: CUdeviceptr,
        w_norm_qry: CUdeviceptr,
        w_norm_conv: CUdeviceptr,
        u_out: CUdeviceptr,
        u_norm_out: CUdeviceptr,
        t_len: i32,
        eps: f32,
        kv_row_stride: i32,
    ) -> CudaResult<()> {
        let mut a0 = key_raw;
        let mut a1 = val_raw;
        let mut a2 = r_wide;
        let mut a3 = w_norm_key;
        let mut a4 = w_norm_qry;
        let mut a5 = w_norm_conv;
        let mut a6 = u_out;
        let mut a7 = u_norm_out;
        let mut a8 = eps;
        let mut a9 = Self::use_pdl_i32();
        let mut a10 = kv_row_stride;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
        ];
        self.fn_ple_norm_gate_conv
            .launch_pdl((4, t_len as u32, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ple_dilated_conv_inject(
        &self,
        stream: &CudaStream,
        u_in: CUdeviceptr,
        u_norm_in: CUdeviceptr,
        conv_w: CUdeviceptr,
        conv_ring: CUdeviceptr,
        r_wide: CUdeviceptr,
        ple_out_opt: CUdeviceptr,
        start_pos_ptr: CUdeviceptr,
        start_pos_scalar: i32,
        t_len: i32,
        commit_inline: i32,
    ) -> CudaResult<()> {
        let mut a0 = u_in;
        let mut a1 = u_norm_in;
        let mut a2 = conv_w;
        let mut a3 = conv_ring;
        let mut a4 = r_wide;
        let mut a5 = ple_out_opt;
        let mut a6 = start_pos_ptr;
        let mut a7 = start_pos_scalar;
        let mut a8 = commit_inline;
        let mut a9 = Self::use_pdl_i32();
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
        ];
        self.fn_ple_dilated_conv_inject
            .launch_pdl((32, t_len as u32, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ple_commit_conv_ring(
        &self,
        stream: &CudaStream,
        u_norm_in: CUdeviceptr,
        conv_ring: CUdeviceptr,
        start_pos_ptr: CUdeviceptr,
        start_pos_scalar: i32,
        n_acc_ptr: CUdeviceptr,
        n_acc_scalar: i32,
    ) -> CudaResult<()> {
        let mut a0 = u_norm_in;
        let mut a1 = conv_ring;
        let mut a2 = start_pos_ptr;
        let mut a3 = start_pos_scalar;
        let mut a4 = n_acc_ptr;
        let mut a5 = n_acc_scalar;
        let mut a6 = Self::use_pdl_i32();
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
        ];
        self.fn_ple_commit_conv_ring
            .launch_pdl((32, 1, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn commit_all_rings(
        &self,
        stream: &CudaStream,
        ptr_table: CUdeviceptr,
        start_pos_ptr: CUdeviceptr,
        start_pos_scalar: i32,
        n_acc_ptr: CUdeviceptr,
        n_acc_scalar: i32,
    ) -> CudaResult<()> {
        let mut a0 = ptr_table;
        let mut a1 = start_pos_ptr;
        let mut a2 = start_pos_scalar;
        let mut a3 = n_acc_ptr;
        let mut a4 = n_acc_scalar;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
        ];
        self.fn_commit_all_rings
            .launch_pdl((41, 1, 1), (256, 1, 1), 0, stream, &mut params)
    }

    // ------------------------------------------------------------------------
    // Dense GEMV + MoE + LM-Head Kernels
    // ------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemv_mxfp8(
        &self,
        stream: &CudaStream,
        x: CUdeviceptr,
        w_q: CUdeviceptr,
        w_s: CUdeviceptr,
        out: CUdeviceptr,
        t_len: i32,
        n: i32,
        k: i32,
        out_f32: bool,
    ) -> CudaResult<()> {
        self.gemv_mxfp8_fused(stream, x, w_q, w_s, out, t_len, n, k, out_f32, 0, 0, 0, 0, 0, 0, 0)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemv_mxfp8_fused(
        &self,
        stream: &CudaStream,
        x: CUdeviceptr,
        w_q: CUdeviceptr,
        w_s: CUdeviceptr,
        out: CUdeviceptr,
        t_len: i32,
        n: i32,
        k: i32,
        out_f32: bool,
        extra_bf16_w: CUdeviceptr,
        extra_bf16_out: CUdeviceptr,
        extra_bf16_n: i32,
        hc_r_wide: CUdeviceptr,
        hc_r_h16: CUdeviceptr,
        hc_inj: CUdeviceptr,
        hc_sq_buf: CUdeviceptr,
    ) -> CudaResult<()> {
        let mut a0 = x;
        let mut a1 = w_q;
        let mut a2 = w_s;
        let mut a3 = out;
        let mut a4 = n;
        let mut a5 = k;
        let mut a6: i32 = if out_f32 { 1 } else { 0 };
        let mut a7 = extra_bf16_w;
        let mut a8 = extra_bf16_out;
        let mut a9 = extra_bf16_n;
        let mut a10 = hc_r_wide;
        let mut a11 = hc_r_h16;
        let mut a12 = hc_inj;
        let mut a13 = hc_sq_buf;
        let mut a14 = Self::use_pdl_i32();
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
            &mut a11 as *mut _ as *mut c_void,
            &mut a12 as *mut _ as *mut c_void,
            &mut a13 as *mut _ as *mut c_void,
            &mut a14 as *mut _ as *mut c_void,
        ];
        let grid_x = if n == 2048 && k == 4096 && extra_bf16_n == 0 {
            512u32
        } else {
            let main_ctas = (((n + 15) / 16) as u32).min(1020);
            let extra_ctas = if extra_bf16_n > 0 {
                ((extra_bf16_n + 15) / 16) as u32
            } else {
                0
            };
            main_ctas + extra_ctas
        };
        self.fn_gemv_mxfp8
            .launch_pdl((grid_x, t_len as u32, 1), (128, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemv_bf16(
        &self,
        stream: &CudaStream,
        x: CUdeviceptr,
        w: CUdeviceptr,
        out: CUdeviceptr,
        t_len: i32,
        n: i32,
        k: i32,
        out_f32: bool,
    ) -> CudaResult<()> {
        let mut a0 = x;
        let mut a1 = w;
        let mut a2 = out;
        let mut a3 = n;
        let mut a4 = k;
        let mut a5: i32 = if out_f32 { 1 } else { 0 };
        let mut a6 = Self::use_pdl_i32();
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
        ];
        let grid_x = if n <= 512 && k == 2048 {
            n as u32
        } else {
            (((n + 3) / 4) as u32).min(510)
        };
        self.fn_gemv_bf16
            .launch_pdl((grid_x, t_len as u32, 1), (128, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn router_topk8_select(
        &self,
        stream: &CudaStream,
        router_logits: CUdeviceptr,
        topk_ids: CUdeviceptr,
        topk_weights: CUdeviceptr,
        shared_gate_out: CUdeviceptr,
        t_len: i32,
    ) -> CudaResult<()> {
        let mut a0 = router_logits;
        let mut a1 = topk_ids;
        let mut a2 = topk_weights;
        let mut a3 = shared_gate_out;
        let mut a4 = Self::use_pdl_i32();
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
        ];
        self.fn_router_topk8
            .launch_pdl((1, t_len as u32, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_w13_swiglu(
        &self,
        stream: &CudaStream,
        x: CUdeviceptr,
        topk_ids: CUdeviceptr,
        w13_q_pair: CUdeviceptr,
        w13_s_pair: CUdeviceptr,
        s2_gate: CUdeviceptr,
        s2_up: CUdeviceptr,
        shared_w13_data: CUdeviceptr,
        shared_w13_scale: CUdeviceptr,
        shared_is_mxfp8: bool,
        h_mid: CUdeviceptr,
        t_len: i32,
    ) -> CudaResult<()> {
        self.moe_w13_swiglu_warp0(
            stream, x, topk_ids, w13_q_pair, w13_s_pair, s2_gate, s2_up, shared_w13_data,
            shared_w13_scale, shared_is_mxfp8, h_mid, 0, 0, 0, t_len,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_w13_swiglu_warp0(
        &self,
        stream: &CudaStream,
        x: CUdeviceptr,
        topk_ids: CUdeviceptr,
        w13_q_pair: CUdeviceptr,
        w13_s_pair: CUdeviceptr,
        s2_gate: CUdeviceptr,
        s2_up: CUdeviceptr,
        shared_w13_data: CUdeviceptr,
        shared_w13_scale: CUdeviceptr,
        shared_is_mxfp8: bool,
        h_mid: CUdeviceptr,
        router_logits_opt: CUdeviceptr,
        topk_weights_out_opt: CUdeviceptr,
        shared_gate_out_opt: CUdeviceptr,
        t_len: i32,
    ) -> CudaResult<()> {
        let mut a0 = x;
        let mut a1 = topk_ids;
        let mut a2 = w13_q_pair;
        let mut a3 = w13_s_pair;
        let mut a4 = s2_gate;
        let mut a5 = s2_up;
        let mut a6 = shared_w13_data;
        let mut a7 = shared_w13_scale;
        let mut a8: i32 = if shared_is_mxfp8 { 1 } else { 0 };
        let mut a9 = h_mid;
        let mut a10 = router_logits_opt;
        let mut a11 = topk_weights_out_opt;
        let mut a12 = shared_gate_out_opt;
        let mut a13 = t_len;
        let mut a14 = Self::use_pdl_i32();
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
            &mut a11 as *mut _ as *mut c_void,
            &mut a12 as *mut _ as *mut c_void,
            &mut a13 as *mut _ as *mut c_void,
            &mut a14 as *mut _ as *mut c_void,
        ];
        let grid_x = ((t_len as u32) * 576).min(680);
        self.fn_moe_w13_swiglu
            .launch_pdl((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_w2(
        &self,
        stream: &CudaStream,
        h_mid: CUdeviceptr,
        topk_ids: CUdeviceptr,
        topk_weights: CUdeviceptr,
        shared_gate: CUdeviceptr,
        w2_q: CUdeviceptr,
        w2_s: CUdeviceptr,
        s2_down: CUdeviceptr,
        shared_w2_data: CUdeviceptr,
        shared_w2_scale: CUdeviceptr,
        shared_is_mxfp8: bool,
        y_moe_9: CUdeviceptr,
        t_len: i32,
    ) -> CudaResult<()> {
        let mut a0 = h_mid;
        let mut a1 = topk_ids;
        let mut a2 = topk_weights;
        let mut a3 = shared_gate;
        let mut a4 = w2_q;
        let mut a5 = w2_s;
        let mut a6 = s2_down;
        let mut a7 = shared_w2_data;
        let mut a8 = shared_w2_scale;
        let mut a9: i32 = if shared_is_mxfp8 { 1 } else { 0 };
        let mut a10 = y_moe_9;
        let mut a11 = t_len;
        let mut a12 = Self::use_pdl_i32();
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
            &mut a11 as *mut _ as *mut c_void,
            &mut a12 as *mut _ as *mut c_void,
        ];
        let grid_x = ((t_len as u32) * 576).min(680);
        self.fn_moe_w2
            .launch_pdl((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
    }

    pub unsafe fn router_matvec_w1(
        &self,
        stream: &CudaStream,
        x: CUdeviceptr,
        router_w: CUdeviceptr,
        router_logits: CUdeviceptr,
    ) -> CudaResult<()> {
        let mut a0 = x;
        let mut a1 = router_w;
        let mut a2 = router_logits;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
        ];
        self.fn_router_matvec_w1
            .launch_pdl((129, 1, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_w2_flat(
        &self,
        stream: &CudaStream,
        h_mid_h16: CUdeviceptr,
        topk_ids: CUdeviceptr,
        topk_weights: CUdeviceptr,
        shared_gate: CUdeviceptr,
        w2_q: CUdeviceptr,
        w2_s: CUdeviceptr,
        s2_down: CUdeviceptr,
        shared_w2_data: CUdeviceptr,
        shared_w2_scale: CUdeviceptr,
        shared_is_mxfp8: bool,
        hc_r_wide: CUdeviceptr,
        hc_r_h16: CUdeviceptr,
        hc_inj: CUdeviceptr,
        hc_sq_buf: CUdeviceptr,
    ) -> CudaResult<()> {
        let mut a0 = h_mid_h16;
        let mut a1 = topk_ids;
        let mut a2 = topk_weights;
        let mut a3 = shared_gate;
        let mut a4 = w2_q;
        let mut a5 = w2_s;
        let mut a6 = s2_down;
        let mut a7 = shared_w2_data;
        let mut a8 = shared_w2_scale;
        let mut a9: i32 = if shared_is_mxfp8 { 1 } else { 0 };
        let mut a10 = hc_r_wide;
        let mut a11 = hc_r_h16;
        let mut a12 = hc_inj;
        let mut a13 = hc_sq_buf;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
            &mut a11 as *mut _ as *mut c_void,
            &mut a12 as *mut _ as *mut c_void,
            &mut a13 as *mut _ as *mut c_void,
        ];
        self.fn_moe_w2_flat
            .launch_pdl((512, 1, 1), (288, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lm_head_top8_and_argmax(
        &self,
        stream: &CudaStream,
        logits: CUdeviceptr,
        part_vals: CUdeviceptr,
        part_ids: CUdeviceptr,
        top8_ids: CUdeviceptr,
        argmax_out: CUdeviceptr,
        t_len: i32,
        vocab_size: i32,
    ) -> CudaResult<()> {
        let use_pdl = Self::use_pdl_i32();
        {
            let mut a0 = logits;
            let mut a1 = part_vals;
            let mut a2 = part_ids;
            let mut a3 = vocab_size;
            let mut a4 = use_pdl;
            let mut params = [
                &mut a0 as *mut _ as *mut c_void,
                &mut a1 as *mut _ as *mut c_void,
                &mut a2 as *mut _ as *mut c_void,
                &mut a3 as *mut _ as *mut c_void,
                &mut a4 as *mut _ as *mut c_void,
            ];
            self.fn_lm_top8_s1.launch_pdl(
                (128, t_len as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )?;
        }
        {
            let mut a0 = part_vals;
            let mut a1 = part_ids;
            let mut a2 = top8_ids;
            let mut a3 = argmax_out;
            let mut a4 = use_pdl;
            let mut params = [
                &mut a0 as *mut _ as *mut c_void,
                &mut a1 as *mut _ as *mut c_void,
                &mut a2 as *mut _ as *mut c_void,
                &mut a3 as *mut _ as *mut c_void,
                &mut a4 as *mut _ as *mut c_void,
            ];
            self.fn_lm_top8_s2.launch_pdl(
                (1, t_len as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lm_head_strict_rescore(
        &self,
        stream: &CudaStream,
        x: CUdeviceptr,
        w_bf16: CUdeviceptr,
        top8_ids: CUdeviceptr,
        logits: CUdeviceptr,
        argmax_out: CUdeviceptr,
        t_len: i32,
        vocab_size: i32,
    ) -> CudaResult<()> {
        let mut a0 = x;
        let mut a1 = w_bf16;
        let mut a2 = top8_ids;
        let mut a3 = logits;
        let mut a4 = argmax_out;
        let mut a5 = vocab_size;
        let mut a6 = Self::use_pdl_i32();
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
        ];
        self.fn_lm_strict_rescore
            .launch_pdl((1, t_len as u32, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn slice_rows_bf16(
        &self,
        stream: &CudaStream,
        src: CUdeviceptr,
        dst: CUdeviceptr,
        src_stride: i32,
        col_offset: i32,
        width: i32,
        t_len: i32,
    ) -> CudaResult<()> {
        let mut a0 = src;
        let mut a1 = dst;
        let mut a2 = src_stride;
        let mut a3 = col_offset;
        let mut a4 = width;
        let mut a5 = Self::use_pdl_i32();
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
        ];
        let grid_x = ((width + 255) / 256) as u32;
        self.fn_slice_rows_bf16
            .launch_pdl((grid_x, t_len as u32, 1), (256, 1, 1), 0, stream, &mut params)
    }

    // ------------------------------------------------------------------------
    // Phase 3: QMMA.SF Dense Prefill + 3D TMA OMMA.SF MoE Prefill + HC Glue
    // ------------------------------------------------------------------------

    pub unsafe fn quantize_bf16_to_mxfp8_fast(
        &self,
        stream: &CudaStream,
        x_bf16: CUdeviceptr,
        q_out: CUdeviceptr,
        s_out: CUdeviceptr,
        m: i32,
        k: i32,
    ) -> CudaResult<()> {
        let total_blocks = (m as u32) * ((k >> 5) as u32);
        let grid_x = (total_blocks + 63) / 64;
        let mut a0 = x_bf16;
        let mut a1 = q_out;
        let mut a2 = s_out;
        let mut a3 = m;
        let mut a4 = k;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
        ];
        self.fn_quant_bf16_mxfp8
            .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dense_tma_mxfp8_bf16(
        &self,
        stream: &CudaStream,
        tmap_a: &CUtensorMap,
        tmap_b: &CUtensorMap,
        a_s: CUdeviceptr,
        b_s: CUdeviceptr,
        out_bf16: CUdeviceptr,
        m: i32,
        n: i32,
        k: i32,
    ) -> CudaResult<()> {
        let mut tm_a = *tmap_a;
        let mut tm_b = *tmap_b;
        let mut a2 = a_s;
        let mut a3 = b_s;
        let mut a4 = out_bf16;
        let mut a5 = m;
        let mut a6 = n;
        let mut a7 = k;
        let mut params = [
            &mut tm_a as *mut CUtensorMap as *mut c_void,
            &mut tm_b as *mut CUtensorMap as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
        ];
        let total_tiles = (((m + 127) / 128) * ((n + 127) / 128)) as u32;
        let grid_x = total_tiles.clamp(1, 170);
        self.fn_dense_tma_mxfp8
            .launch((grid_x, 1, 1), (288, 1, 1), 84_608, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qwen4_moe_prefill_plan_and_quant(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        x_bf16: CUdeviceptr,
        topk_idx: CUdeviceptr,
        expert_counts: CUdeviceptr,
        expert_offsets: CUdeviceptr,
        expert_cursors: CUdeviceptr,
        expert_ends: CUdeviceptr,
        w13_tiles: CUdeviceptr,
        w2_tiles: CUdeviceptr,
        tile_meta: CUdeviceptr,
        tok_to_sorted: CUdeviceptr,
        perm_q: CUdeviceptr,
        perm_s: CUdeviceptr,
        perm_gs: CUdeviceptr,
        t_len: i32,
        bm: i32,
    ) -> CudaResult<()> {
        let total_entries = t_len * 8;
        ctx.memset_zero_async(stream, expert_counts, 256 * 4)?;
        {
            let mut a0 = topk_idx;
            let mut a1 = expert_counts;
            let mut a2 = total_entries;
            let mut params = [
                &mut a0 as *mut _ as *mut c_void,
                &mut a1 as *mut _ as *mut c_void,
                &mut a2 as *mut _ as *mut c_void,
            ];
            let gx = ((total_entries + 1023) / 1024).clamp(1, 64) as u32;
            self.fn_moe_pre_count
                .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut params)?;
        }
        {
            let mut a0 = expert_counts;
            let mut a1 = expert_offsets;
            let mut a2 = expert_cursors;
            let mut a3 = expert_ends;
            let mut a4 = w13_tiles;
            let mut a5 = w2_tiles;
            let mut a6 = tile_meta;
            let mut a7 = bm;
            let mut a8: i32 = 8; // w13 N=1024 / BN=128 = 8
            let mut a9: i32 = 8; // w2  N=2048 / BN=256 = 8
            let mut params = [
                &mut a0 as *mut _ as *mut c_void,
                &mut a1 as *mut _ as *mut c_void,
                &mut a2 as *mut _ as *mut c_void,
                &mut a3 as *mut _ as *mut c_void,
                &mut a4 as *mut _ as *mut c_void,
                &mut a5 as *mut _ as *mut c_void,
                &mut a6 as *mut _ as *mut c_void,
                &mut a7 as *mut _ as *mut c_void,
                &mut a8 as *mut _ as *mut c_void,
                &mut a9 as *mut _ as *mut c_void,
            ];
            self.fn_moe_pre_lpt
                .launch((1, 1, 1), (256, 1, 1), 0, stream, &mut params)?;
        }
        {
            let mut a0 = topk_idx;
            let mut a1 = expert_cursors;
            let mut a2 = tok_to_sorted;
            let mut a3 = total_entries;
            let mut params = [
                &mut a0 as *mut _ as *mut c_void,
                &mut a1 as *mut _ as *mut c_void,
                &mut a2 as *mut _ as *mut c_void,
                &mut a3 as *mut _ as *mut c_void,
            ];
            let gx = ((total_entries + 1023) / 1024).clamp(1, 64) as u32;
            self.fn_moe_pre_assign
                .launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut params)?;
        }
        {
            let mut a0 = x_bf16;
            let mut a1 = tok_to_sorted;
            let mut a2 = perm_q;
            let mut a3 = perm_s;
            let mut a4 = perm_gs;
            let mut a5 = t_len;
            let mut params = [
                &mut a0 as *mut _ as *mut c_void,
                &mut a1 as *mut _ as *mut c_void,
                &mut a2 as *mut _ as *mut c_void,
                &mut a3 as *mut _ as *mut c_void,
                &mut a4 as *mut _ as *mut c_void,
                &mut a5 as *mut _ as *mut c_void,
            ];
            self.fn_moe_pre_qscatter
                .launch((t_len as u32, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qwen4_moe_tma_nvfp4_w13(
        &self,
        stream: &CudaStream,
        tmap_a: &CUtensorMap,
        tmap_b: &CUtensorMap,
        a_s: CUdeviceptr,
        a_gs: CUdeviceptr,
        b_s: CUdeviceptr,
        s2_gate: CUdeviceptr,
        s2_up: CUdeviceptr,
        expert_offsets: CUdeviceptr,
        expert_ends: CUdeviceptr,
        tile_queue: CUdeviceptr,
        tile_meta: CUdeviceptr,
        mid_q: CUdeviceptr,
        mid_s: CUdeviceptr,
        bm: i32,
    ) -> CudaResult<()> {
        let mut tm_a = *tmap_a;
        let mut tm_b = *tmap_b;
        let mut a2 = a_s;
        let mut a3 = a_gs;
        let mut a4 = b_s;
        let mut a5 = s2_gate;
        let mut a6 = s2_up;
        let mut a7 = expert_offsets;
        let mut a8 = expert_ends;
        let mut a9 = tile_queue;
        let mut a10 = tile_meta;
        let mut a11 = mid_q;
        let mut a12 = mid_s;
        let mut a13: i32 = 1024;
        let mut a14: i32 = 2048;
        let mut params = [
            &mut tm_a as *mut CUtensorMap as *mut c_void,
            &mut tm_b as *mut CUtensorMap as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
            &mut a11 as *mut _ as *mut c_void,
            &mut a12 as *mut _ as *mut c_void,
            &mut a13 as *mut _ as *mut c_void,
            &mut a14 as *mut _ as *mut c_void,
        ];
        if bm == 64 {
            self.fn_moe_tma_w13_bm64
                .launch((170, 1, 1), (160, 1, 1), 69_248, stream, &mut params)
        } else {
            self.fn_moe_tma_w13_bm16
                .launch((170, 1, 1), (160, 1, 1), 52_096, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qwen4_moe_tma_nvfp4_w2(
        &self,
        stream: &CudaStream,
        tmap_a: &CUtensorMap,
        tmap_b: &CUtensorMap,
        a_s: CUdeviceptr,
        b_s: CUdeviceptr,
        s2_down: CUdeviceptr,
        expert_offsets: CUdeviceptr,
        expert_ends: CUdeviceptr,
        tile_queue: CUdeviceptr,
        tile_meta: CUdeviceptr,
        out_bf16: CUdeviceptr,
        bm: i32,
    ) -> CudaResult<()> {
        let mut tm_a = *tmap_a;
        let mut tm_b = *tmap_b;
        let mut a2 = a_s;
        let mut a3 = b_s;
        let mut a4 = s2_down;
        let mut a5 = expert_offsets;
        let mut a6 = expert_ends;
        let mut a7 = tile_queue;
        let mut a8 = tile_meta;
        let mut a9 = out_bf16;
        let mut a10: i32 = 2048;
        let mut a11: i32 = 512;
        let mut params = [
            &mut tm_a as *mut CUtensorMap as *mut c_void,
            &mut tm_b as *mut CUtensorMap as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
            &mut a11 as *mut _ as *mut c_void,
        ];
        if bm == 64 {
            self.fn_moe_tma_w2_bm64
                .launch((170, 1, 1), (160, 1, 1), 92_288, stream, &mut params)
        } else {
            self.fn_moe_tma_w2_bm16
                .launch((170, 1, 1), (160, 1, 1), 78_464, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qwen4_moe_prefill_combine_hc(
        &self,
        stream: &CudaStream,
        y_routed: CUdeviceptr,
        tok_to_sorted: CUdeviceptr,
        topk_weights: CUdeviceptr,
        y_shared: CUdeviceptr,
        shared_gate: CUdeviceptr,
        r_wide: CUdeviceptr,
        hc_inj: CUdeviceptr,
        inv_rms_out: CUdeviceptr,
        t_len: i32,
        eps: f32,
    ) -> CudaResult<()> {
        self.qwen4_moe_prefill_combine_hc_mxfp8(
            stream, y_routed, tok_to_sorted, topk_weights, y_shared, shared_gate,
            r_wide, hc_inj, inv_rms_out, 0, 0, t_len, eps,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qwen4_moe_prefill_combine_hc_mxfp8(
        &self,
        stream: &CudaStream,
        y_routed: CUdeviceptr,
        tok_to_sorted: CUdeviceptr,
        topk_weights: CUdeviceptr,
        y_shared: CUdeviceptr,
        shared_gate: CUdeviceptr,
        r_wide: CUdeviceptr,
        hc_inj: CUdeviceptr,
        inv_rms_out: CUdeviceptr,
        next_n_q_opt: CUdeviceptr,
        next_n_s_opt: CUdeviceptr,
        t_len: i32,
        eps: f32,
    ) -> CudaResult<()> {
        let mut a0 = y_routed;
        let mut a1 = tok_to_sorted;
        let mut a2 = topk_weights;
        let mut a3 = y_shared;
        let mut a4 = shared_gate;
        let mut a5 = r_wide;
        let mut a6 = hc_inj;
        let mut a7 = inv_rms_out;
        let mut a8 = next_n_q_opt;
        let mut a9 = next_n_s_opt;
        let mut a10 = eps;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
        ];
        self.fn_moe_pre_combine_hc
            .launch((t_len as u32, 1, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qwen4_hc_inject_rms_mxfp8_prefill(
        &self,
        stream: &CudaStream,
        r_wide: CUdeviceptr,
        y_in: CUdeviceptr,
        hc_inj: CUdeviceptr,
        inv_rms_out: CUdeviceptr,
        next_n_q_opt: CUdeviceptr,
        next_n_s_opt: CUdeviceptr,
        t_len: i32,
        eps: f32,
    ) -> CudaResult<()> {
        let mut a0 = r_wide;
        let mut a1 = y_in;
        let mut a2 = hc_inj;
        let mut a3 = inv_rms_out;
        let mut a4 = next_n_q_opt;
        let mut a5 = next_n_s_opt;
        let mut a6 = eps;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
        ];
        self.fn_hc_inject_rms_mxfp8_pre
            .launch((t_len as u32, 1, 1), (256, 1, 1), 0, stream, &mut params)
    }

    pub unsafe fn qwen4_swiglu_pair8_to_mxfp8(
        &self,
        stream: &CudaStream,
        w13_out: CUdeviceptr,
        mid_q: CUdeviceptr,
        mid_s: CUdeviceptr,
        t_len: i32,
    ) -> CudaResult<()> {
        let grid_x = (((t_len as u32) * 16) + 63) / 64;
        let mut a0 = w13_out;
        let mut a1 = mid_q;
        let mut a2 = mid_s;
        let mut a3 = t_len;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
        ];
        self.fn_swiglu_pair8_mxfp8
            .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qwen4_hc_prep_mxfp8_prefill(
        &self,
        stream: &CudaStream,
        r_wide: CUdeviceptr,
        inv_rms: CUdeviceptr,
        w_norm_opt: CUdeviceptr,
        n_q: CUdeviceptr,
        n_s: CUdeviceptr,
        t_len: i32,
    ) -> CudaResult<()> {
        let grid_x = (((t_len as u32) * 256) + 63) / 64;
        let mut a0 = r_wide;
        let mut a1 = inv_rms;
        let mut a2 = w_norm_opt;
        let mut a3 = n_q;
        let mut a4 = n_s;
        let mut a5 = t_len;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
        ];
        self.fn_hc_prep_mxfp8_pre
            .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qwen4_hc_down_epilogue_mxfp8(
        &self,
        stream: &CudaStream,
        down_out: CUdeviceptr,
        a_q: CUdeviceptr,
        a_s: CUdeviceptr,
        inj_out: CUdeviceptr,
        out_rows: i32,
        t_len: i32,
    ) -> CudaResult<()> {
        let mut a0 = down_out;
        let mut a1 = a_q;
        let mut a2 = a_s;
        let mut a3 = inj_out;
        let mut a4 = out_rows;
        let mut a5 = t_len;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
        ];
        self.fn_hc_down_epi_mxfp8
            .launch((t_len as u32, 1, 1), (32, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qwen4_hc_up_mix_epilogue_mxfp8(
        &self,
        stream: &CudaStream,
        up_out: CUdeviceptr,
        r_wide: CUdeviceptr,
        inv_rms: CUdeviceptr,
        w_norm: CUdeviceptr,
        mixed_out: CUdeviceptr,
        dflash_tap_opt: CUdeviceptr,
        tap_stride: i32,
        tap_col_offset: i32,
        mixed_q_opt: CUdeviceptr,
        mixed_s_opt: CUdeviceptr,
        t_len: i32,
    ) -> CudaResult<()> {
        let mut a0 = up_out;
        let mut a1 = r_wide;
        let mut a2 = inv_rms;
        let mut a3 = w_norm;
        let mut a4 = mixed_out;
        let mut a5 = dflash_tap_opt;
        let mut a6 = tap_stride;
        let mut a7 = tap_col_offset;
        let mut a8 = mixed_q_opt;
        let mut a9 = mixed_s_opt;
        let mut a10 = t_len;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
        ];
        self.fn_hc_up_epi_mxfp8
            .launch((t_len as u32, 1, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qwen4_gemm_bf16_tc(
        &self,
        stream: &CudaStream,
        a: CUdeviceptr,
        b: CUdeviceptr,
        c: CUdeviceptr,
        m: i32,
        n: i32,
        k: i32,
        out_f32: bool,
    ) -> CudaResult<()> {
        let mut a0 = a;
        let mut a1 = b;
        let mut a2 = c;
        let mut a3 = m;
        let mut a4 = n;
        let mut a5 = k;
        let mut a6 = if out_f32 { 1i32 } else { 0i32 };
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
        ];
        let gx = ((n + 63) / 64) as u32;
        let gy = ((m + 63) / 64) as u32;
        self.fn_gemm_bf16_tc
            .launch((gx, gy, 1), (128, 1, 1), 0, stream, &mut params)
    }

    // ========================================================================
    // Phase 4: Graphed W=1..16 Speculative Verify & Fast 1M Indexer Launchers
    // ========================================================================

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_verify_replay_b8(
        &self,
        stream: &CudaStream,
        s_state: CUdeviceptr,
        q_in: CUdeviceptr,
        k_in: CUdeviceptr,
        v_in: CUdeviceptr,
        a_in: CUdeviceptr,
        b_in: CUdeviceptr,
        a_log: CUdeviceptr,
        dt_bias: CUdeviceptr,
        core_out: CUdeviceptr,
        diary_k: CUdeviceptr,
        diary_delta: CUdeviceptr,
        diary_alpha: CUdeviceptr,
        replay_meta_ptr: CUdeviceptr,
        k_prev_scalar: i32,
        rd_slot_scalar: i32,
        write_anchor_scalar: i32,
        diary_cap: i32,
        ab_stride: i32,
        w: i32,
    ) -> CudaResult<()> {
        let mut a0 = s_state;
        let mut a1 = q_in;
        let mut a2 = k_in;
        let mut a3 = v_in;
        let mut a4 = a_in;
        let mut a5 = b_in;
        let mut a6 = a_log;
        let mut a7 = dt_bias;
        let mut a8 = core_out;
        let mut a9 = diary_k;
        let mut a10 = diary_delta;
        let mut a11 = diary_alpha;
        let mut a12 = replay_meta_ptr;
        let mut a13 = k_prev_scalar;
        let mut a14 = rd_slot_scalar;
        let mut a15 = write_anchor_scalar;
        let mut a16 = diary_cap;
        let mut a17 = ab_stride;
        let mut a18 = w;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
            &mut a11 as *mut _ as *mut c_void,
            &mut a12 as *mut _ as *mut c_void,
            &mut a13 as *mut _ as *mut c_void,
            &mut a14 as *mut _ as *mut c_void,
            &mut a15 as *mut _ as *mut c_void,
            &mut a16 as *mut _ as *mut c_void,
            &mut a17 as *mut _ as *mut c_void,
            &mut a18 as *mut _ as *mut c_void,
        ];
        self.fn_gdn_verify_replay_b8
            .launch_pdl((8, 32, 1), (128, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_conv1d_verify_replay_b8(
        &self,
        stream: &CudaStream,
        s_state: CUdeviceptr,
        qkvz_in: CUdeviceptr,
        conv_w: CUdeviceptr,
        conv_ring: CUdeviceptr,
        a_in: CUdeviceptr,
        b_in: CUdeviceptr,
        a_log: CUdeviceptr,
        dt_bias: CUdeviceptr,
        core_out: CUdeviceptr,
        diary_k: CUdeviceptr,
        diary_delta: CUdeviceptr,
        diary_alpha: CUdeviceptr,
        pos_base_ptr: CUdeviceptr,
        replay_meta_ptr: CUdeviceptr,
        diary_cap: i32,
        ab_stride: i32,
        w: i32,
    ) -> CudaResult<()> {
        let mut a0 = s_state;
        let mut a1 = qkvz_in;
        let mut a2 = conv_w;
        let mut a3 = conv_ring;
        let mut a4 = a_in;
        let mut a5 = b_in;
        let mut a6 = a_log;
        let mut a7 = dt_bias;
        let mut a8 = core_out;
        let mut a9 = diary_k;
        let mut a10 = diary_delta;
        let mut a11 = diary_alpha;
        let mut a12 = pos_base_ptr;
        let mut a13 = replay_meta_ptr;
        let mut a14 = diary_cap;
        let mut a15 = ab_stride;
        let mut a16 = w;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
            &mut a11 as *mut _ as *mut c_void,
            &mut a12 as *mut _ as *mut c_void,
            &mut a13 as *mut _ as *mut c_void,
            &mut a14 as *mut _ as *mut c_void,
            &mut a15 as *mut _ as *mut c_void,
            &mut a16 as *mut _ as *mut c_void,
        ];
        self.fn_gdn_conv1d_verify_replay_b8
            .launch_pdl((8, 32, 1), (128, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_conv1d_verify_replay_rmsnorm_mxfp8_b8(
        &self,
        stream: &CudaStream,
        s_state: CUdeviceptr,
        qkvz_in: CUdeviceptr,
        conv_w: CUdeviceptr,
        conv_ring: CUdeviceptr,
        a_in: CUdeviceptr,
        b_in: CUdeviceptr,
        a_log: CUdeviceptr,
        dt_bias: CUdeviceptr,
        norm_w: CUdeviceptr,
        core_out: CUdeviceptr,
        act_q_out: CUdeviceptr,
        act_s_out: CUdeviceptr,
        head_done: CUdeviceptr,
        diary_k: CUdeviceptr,
        diary_delta: CUdeviceptr,
        diary_alpha: CUdeviceptr,
        pos_base_ptr: CUdeviceptr,
        replay_meta_ptr: CUdeviceptr,
        diary_cap: i32,
        ab_stride: i32,
        w: i32,
    ) -> CudaResult<()> {
        let mut a0 = s_state;
        let mut a1 = qkvz_in;
        let mut a2 = conv_w;
        let mut a3 = conv_ring;
        let mut a4 = a_in;
        let mut a5 = b_in;
        let mut a6 = a_log;
        let mut a7 = dt_bias;
        let mut a8 = norm_w;
        let mut a9 = core_out;
        let mut a10 = act_q_out;
        let mut a11 = act_s_out;
        let mut a12 = head_done;
        let mut a13 = diary_k;
        let mut a14 = diary_delta;
        let mut a15 = diary_alpha;
        let mut a16 = pos_base_ptr;
        let mut a17 = replay_meta_ptr;
        let mut a18 = diary_cap;
        let mut a19 = ab_stride;
        let mut a20 = w;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
            &mut a11 as *mut _ as *mut c_void,
            &mut a12 as *mut _ as *mut c_void,
            &mut a13 as *mut _ as *mut c_void,
            &mut a14 as *mut _ as *mut c_void,
            &mut a15 as *mut _ as *mut c_void,
            &mut a16 as *mut _ as *mut c_void,
            &mut a17 as *mut _ as *mut c_void,
            &mut a18 as *mut _ as *mut c_void,
            &mut a19 as *mut _ as *mut c_void,
            &mut a20 as *mut _ as *mut c_void,
        ];
        self.fn_gdn_conv1d_verify_replay_rmsnorm_mxfp8_b8
            .launch_pdl((8, 32, 1), (128, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_flush_diary_b8(
        &self,
        stream: &CudaStream,
        s_state: CUdeviceptr,
        diary_k: CUdeviceptr,
        diary_delta: CUdeviceptr,
        diary_alpha: CUdeviceptr,
        replay_meta_ptr: CUdeviceptr,
        k_prev_scalar: i32,
        rd_slot_scalar: i32,
        diary_cap: i32,
    ) -> CudaResult<()> {
        let mut a0 = s_state;
        let mut a1 = diary_k;
        let mut a2 = diary_delta;
        let mut a3 = diary_alpha;
        let mut a4 = replay_meta_ptr;
        let mut a5 = k_prev_scalar;
        let mut a6 = rd_slot_scalar;
        let mut a7 = diary_cap;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
        ];
        self.fn_gdn_flush_diary_b8
            .launch_pdl((32, 32, 1), (128, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_indexer_topk_mxfp8_fast_stage1(
        &self,
        stream: &CudaStream,
        iq_buf: CUdeviceptr,
        k_bar_q: CUdeviceptr,
        k_bar_s: CUdeviceptr,
        scores_fp16_out: CUdeviceptr,
        start_pos_ptr: CUdeviceptr,
        start_pos_scalar: i32,
        w: i32,
        scores_stride: i32,
    ) -> CudaResult<()> {
        let mut a0 = iq_buf;
        let mut a1 = k_bar_q;
        let mut a2 = k_bar_s;
        let mut a3 = scores_fp16_out;
        let mut a4 = start_pos_ptr;
        let mut a5 = start_pos_scalar;
        let mut a6 = w;
        let mut a7 = scores_stride;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
        ];
        self.fn_qsa_idx_topk_fast_s1
            .launch_pdl((512, 1, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_indexer_topk_fp16_fast_stage2(
        &self,
        stream: &CudaStream,
        scores_fp16: CUdeviceptr,
        selected_blocks: CUdeviceptr,
        num_selected: CUdeviceptr,
        start_pos_ptr: CUdeviceptr,
        start_pos_scalar: i32,
        w: i32,
        scores_stride: i32,
    ) -> CudaResult<()> {
        let mut a0 = scores_fp16;
        let mut a1 = selected_blocks;
        let mut a2 = num_selected;
        let mut a3 = start_pos_ptr;
        let mut a4 = start_pos_scalar;
        let mut a5 = scores_stride;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
        ];
        self.fn_qsa_idx_topk_fast_s2
            .launch_pdl((1, w as u32, 1), (512, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_build_union_blocks(
        &self,
        stream: &CudaStream,
        selected_blocks: CUdeviceptr,
        num_selected: CUdeviceptr,
        union_blocks_out: CUdeviceptr,
        union_masks_out: CUdeviceptr,
        n_union_out: CUdeviceptr,
        start_pos_ptr: CUdeviceptr,
        start_pos_scalar: i32,
        w: i32,
    ) -> CudaResult<()> {
        let mut a0 = selected_blocks;
        let mut a1 = num_selected;
        let mut a2 = union_blocks_out;
        let mut a3 = union_masks_out;
        let mut a4 = n_union_out;
        let mut a5 = start_pos_ptr;
        let mut a6 = start_pos_scalar;
        let mut a7 = w;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
        ];
        self.fn_qsa_build_union_blocks
            .launch_pdl((1, 1, 1), (32, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qsa_verify_union_sparse_attn_splitk(
        &self,
        stream: &CudaStream,
        q_in: CUdeviceptr,
        k_cache_data: CUdeviceptr,
        k_cache_scale: CUdeviceptr,
        v_cache_data: CUdeviceptr,
        v_cache_scale: CUdeviceptr,
        union_blocks: CUdeviceptr,
        union_masks: CUdeviceptr,
        n_union_ptr: CUdeviceptr,
        part_o: CUdeviceptr,
        part_m: CUdeviceptr,
        part_l: CUdeviceptr,
        start_pos_ptr: CUdeviceptr,
        start_pos_scalar: i32,
        w: i32,
        max_seq: i32,
        kv_mode: QsaKvMode,
        num_splits: i32,
    ) -> CudaResult<()> {
        let mut a0 = q_in;
        let mut a1 = k_cache_data;
        let mut a2 = k_cache_scale;
        let mut a3 = v_cache_data;
        let mut a4 = v_cache_scale;
        let mut a5 = union_blocks;
        let mut a6 = union_masks;
        let mut a7 = n_union_ptr;
        let mut a8 = part_o;
        let mut a9 = part_m;
        let mut a10 = part_l;
        let mut a11 = start_pos_ptr;
        let mut a12 = start_pos_scalar;
        let mut a13 = w;
        let mut a14 = max_seq;
        let mut a15 = kv_mode.as_i32();
        let mut a16 = num_splits;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
            &mut a11 as *mut _ as *mut c_void,
            &mut a12 as *mut _ as *mut c_void,
            &mut a13 as *mut _ as *mut c_void,
            &mut a14 as *mut _ as *mut c_void,
            &mut a15 as *mut _ as *mut c_void,
            &mut a16 as *mut _ as *mut c_void,
        ];
        self.fn_qsa_verify_union_splitk.launch_pdl(
            (num_splits as u32, 2, 1),
            (256, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_down_inj_mxfp8_w(
        &self,
        stream: &CudaStream,
        r_wide: CUdeviceptr,
        inv_rms: CUdeviceptr,
        w_norm: CUdeviceptr,
        w_q: CUdeviceptr,
        w_s: CUdeviceptr,
        a_out: CUdeviceptr,
        inj_out: CUdeviceptr,
        out_rows: i32,
        w: i32,
    ) -> CudaResult<()> {
        self.hc_down_inj_mxfp8_w_pre(
            stream, r_wide, inv_rms, w_norm, 0, w_q, w_s, a_out, inj_out, out_rows, w,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_down_inj_mxfp8_w_pre(
        &self,
        stream: &CudaStream,
        r_wide: CUdeviceptr,
        inv_rms: CUdeviceptr,
        w_norm: CUdeviceptr,
        n_norm_h2_in: CUdeviceptr,
        w_q: CUdeviceptr,
        w_s: CUdeviceptr,
        a_out: CUdeviceptr,
        inj_out: CUdeviceptr,
        out_rows: i32,
        w: i32,
    ) -> CudaResult<()> {
        let mut a0 = r_wide;
        let mut a1 = inv_rms;
        let mut a2 = w_norm;
        let mut a3 = n_norm_h2_in;
        let mut a4 = w_q;
        let mut a5 = w_s;
        let mut a6 = a_out;
        let mut a7 = inj_out;
        let mut a8 = out_rows;
        let mut a9 = w;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
        ];
        let gx = ((out_rows + 1) / 2) as u32;
        self.fn_hc_down_inj_mxfp8_w.launch_pdl(
            (gx, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_down_inj_hmma_w8(
        &self,
        stream: &CudaStream,
        n_norm_h2_in: CUdeviceptr,
        w_q: CUdeviceptr,
        w_s: CUdeviceptr,
        part_a_out: CUdeviceptr,
        tile_done: CUdeviceptr,
        a_out: CUdeviceptr,
        inj_out: CUdeviceptr,
        out_rows: i32,
        w: i32,
    ) -> CudaResult<()> {
        let mut a0 = n_norm_h2_in;
        let mut a1 = w_q;
        let mut a2 = w_s;
        let mut a3 = part_a_out;
        let mut a4 = tile_done;
        let mut a5 = a_out;
        let mut a6 = inj_out;
        let mut a7 = out_rows;
        let mut a8 = w;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
        ];
        let gx = ((out_rows + 15) / 16) as u32;
        self.fn_hc_down_inj_hmma_w8
            .launch_pdl((gx, 8, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_up_mix_mxfp8_w(
        &self,
        stream: &CudaStream,
        a_in: CUdeviceptr,
        r_wide: CUdeviceptr,
        inv_rms: CUdeviceptr,
        w_norm: CUdeviceptr,
        w_up_q: CUdeviceptr,
        w_up_s: CUdeviceptr,
        mixed_out: CUdeviceptr,
        dflash_tap_out: CUdeviceptr,
        dflash_tap_stride: i32,
        dflash_tap_col_offset: i32,
        w: i32,
    ) -> CudaResult<()> {
        self.hc_up_mix_mxfp8_w_ex(
            stream,
            a_in,
            r_wide,
            inv_rms,
            w_norm,
            w_up_q,
            w_up_s,
            mixed_out,
            dflash_tap_out,
            dflash_tap_stride,
            dflash_tap_col_offset,
            w,
            0,
            0,
            0,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_up_mix_mxfp8_w_ex(
        &self,
        stream: &CudaStream,
        a_in: CUdeviceptr,
        r_wide: CUdeviceptr,
        inv_rms: CUdeviceptr,
        w_norm: CUdeviceptr,
        w_up_q: CUdeviceptr,
        w_up_s: CUdeviceptr,
        mixed_out: CUdeviceptr,
        dflash_tap_out: CUdeviceptr,
        dflash_tap_stride: i32,
        dflash_tap_col_offset: i32,
        w: i32,
        part_a_in: CUdeviceptr,
        inj_out: CUdeviceptr,
        part_row_stride: i32,
        mixed_f16_out: CUdeviceptr,
    ) -> CudaResult<()> {
        let mut a0 = a_in;
        let mut a1 = r_wide;
        let mut a2 = inv_rms;
        let mut a3 = w_norm;
        let mut a4 = w_up_q;
        let mut a5 = w_up_s;
        let mut a6 = mixed_out;
        let mut a7 = dflash_tap_out;
        let mut a8 = dflash_tap_stride;
        let mut a9 = dflash_tap_col_offset;
        let mut a10 = w;
        let mut a11 = part_a_in;
        let mut a12 = inj_out;
        let mut a13 = part_row_stride;
        let mut a14 = mixed_f16_out;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
            &mut a11 as *mut _ as *mut c_void,
            &mut a12 as *mut _ as *mut c_void,
            &mut a13 as *mut _ as *mut c_void,
            &mut a14 as *mut _ as *mut c_void,
        ];
        if part_a_in != 0 {
            self.fn_hc_up_mix_mxfp8_w_64cta
                .launch_pdl((64, 1, 1), (512, 1, 1), 0, stream, &mut params)
        } else {
            self.fn_hc_up_mix_mxfp8_w
                .launch_pdl((256, 1, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_up_mix_mxfp8_w_quant(
        &self,
        stream: &CudaStream,
        a_in: CUdeviceptr,
        r_wide: CUdeviceptr,
        inv_rms: CUdeviceptr,
        w_norm: CUdeviceptr,
        w_up_q: CUdeviceptr,
        w_up_s: CUdeviceptr,
        mixed_out: CUdeviceptr,
        mixed_q_out: CUdeviceptr,
        mixed_s_out: CUdeviceptr,
        dflash_tap_out: CUdeviceptr,
        dflash_tap_stride: i32,
        dflash_tap_col_offset: i32,
        w: i32,
    ) -> CudaResult<()> {
        self.hc_up_mix_mxfp8_w_quant_ex(
            stream,
            a_in,
            r_wide,
            inv_rms,
            w_norm,
            w_up_q,
            w_up_s,
            mixed_out,
            mixed_q_out,
            mixed_s_out,
            dflash_tap_out,
            dflash_tap_stride,
            dflash_tap_col_offset,
            w,
            0,
            0,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_up_mix_mxfp8_w_quant_ex(
        &self,
        stream: &CudaStream,
        a_in: CUdeviceptr,
        r_wide: CUdeviceptr,
        inv_rms: CUdeviceptr,
        w_norm: CUdeviceptr,
        w_up_q: CUdeviceptr,
        w_up_s: CUdeviceptr,
        mixed_out: CUdeviceptr,
        mixed_q_out: CUdeviceptr,
        mixed_s_out: CUdeviceptr,
        dflash_tap_out: CUdeviceptr,
        dflash_tap_stride: i32,
        dflash_tap_col_offset: i32,
        w: i32,
        part_a_in: CUdeviceptr,
        inj_out: CUdeviceptr,
        part_row_stride: i32,
    ) -> CudaResult<()> {
        let mut a0 = a_in;
        let mut a1 = r_wide;
        let mut a2 = inv_rms;
        let mut a3 = w_norm;
        let mut a4 = w_up_q;
        let mut a5 = w_up_s;
        let mut a6 = mixed_out;
        let mut a7 = mixed_q_out;
        let mut a8 = mixed_s_out;
        let mut a9 = dflash_tap_out;
        let mut a10 = dflash_tap_stride;
        let mut a11 = dflash_tap_col_offset;
        let mut a12 = w;
        let mut a13 = part_a_in;
        let mut a14 = inj_out;
        let mut a15 = part_row_stride;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
            &mut a11 as *mut _ as *mut c_void,
            &mut a12 as *mut _ as *mut c_void,
            &mut a13 as *mut _ as *mut c_void,
            &mut a14 as *mut _ as *mut c_void,
            &mut a15 as *mut _ as *mut c_void,
        ];
        self.fn_hc_up_mix_mxfp8_w_quant
            .launch_pdl((64, 1, 1), (512, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_up_mix_mxfp8_w_quant_256cta(
        &self,
        stream: &CudaStream,
        a_in: CUdeviceptr,
        r_wide: CUdeviceptr,
        inv_rms: CUdeviceptr,
        w_norm: CUdeviceptr,
        w_up_q: CUdeviceptr,
        w_up_s: CUdeviceptr,
        sval_scratch: CUdeviceptr,
        tile_done: CUdeviceptr,
        mixed_out: CUdeviceptr,
        mixed_q_out: CUdeviceptr,
        mixed_s_out: CUdeviceptr,
        dflash_tap_out: CUdeviceptr,
        dflash_tap_stride: i32,
        dflash_tap_col_offset: i32,
        w: i32,
        part_a_in: CUdeviceptr,
        inj_out: CUdeviceptr,
        part_row_stride: i32,
    ) -> CudaResult<()> {
        if part_a_in != 0 && inj_out != 0 && part_row_stride < 260 {
            return Err(crate::CudaError::InvalidArgument(format!(
                "hc_up_mix_mxfp8_w_quant_256cta requires part_row_stride >= 260 when inj_out is set (got {part_row_stride})"
            )));
        }
        let mut a0 = a_in;
        let mut a1 = r_wide;
        let mut a2 = inv_rms;
        let mut a3 = w_norm;
        let mut a4 = w_up_q;
        let mut a5 = w_up_s;
        let mut a6 = sval_scratch;
        let mut a7 = tile_done;
        let mut a8 = mixed_out;
        let mut a9 = mixed_q_out;
        let mut a10 = mixed_s_out;
        let mut a11 = dflash_tap_out;
        let mut a12 = dflash_tap_stride;
        let mut a13 = dflash_tap_col_offset;
        let mut a14 = w;
        let mut a15 = part_a_in;
        let mut a16 = inj_out;
        let mut a17 = part_row_stride;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
            &mut a11 as *mut _ as *mut c_void,
            &mut a12 as *mut _ as *mut c_void,
            &mut a13 as *mut _ as *mut c_void,
            &mut a14 as *mut _ as *mut c_void,
            &mut a15 as *mut _ as *mut c_void,
            &mut a16 as *mut _ as *mut c_void,
            &mut a17 as *mut _ as *mut c_void,
        ];
        self.fn_hc_up_mix_mxfp8_w_quant_256cta
            .launch_pdl((64, 4, 1), (128, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn quantize_bf16_to_mxfp8(
        &self,
        stream: &CudaStream,
        x_in: CUdeviceptr,
        x_q_out: CUdeviceptr,
        x_s_out: CUdeviceptr,
        w: i32,
        k: i32,
    ) -> CudaResult<()> {
        let mut a0 = x_in;
        let mut a1 = x_q_out;
        let mut a2 = x_s_out;
        let mut a3 = w;
        let mut a4 = k;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
        ];
        let w_pad8 = if w <= 8 { 8 } else { 16 };
        let total_blks = w_pad8 * (k / 32);
        let gx = ((total_blks + 7) / 8) as u32;
        self.fn_quantize_bf16_mxfp8
            .launch_pdl((gx, 1, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemv_mxfp8_w(
        &self,
        stream: &CudaStream,
        x_in: CUdeviceptr,
        x_q_scratch: CUdeviceptr,
        x_s_scratch: CUdeviceptr,
        w_q: CUdeviceptr,
        w_s: CUdeviceptr,
        y_out: CUdeviceptr,
        w: i32,
        n: i32,
        k: i32,
        out_f32: bool,
    ) -> CudaResult<()> {
        self.quantize_bf16_to_mxfp8(stream, x_in, x_q_scratch, x_s_scratch, w, k)?;
        self.gemv_mxfp8_w_prequant(
            stream, x_q_scratch, x_s_scratch, w_q, w_s, y_out, w, n, k, out_f32, 1, 1, 0, 0, 0, 0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemv_mxfp8_w_prequant(
        &self,
        stream: &CudaStream,
        x_q: CUdeviceptr,
        x_s: CUdeviceptr,
        w_q: CUdeviceptr,
        w_s: CUdeviceptr,
        y_out: CUdeviceptr,
        w: i32,
        n: i32,
        k: i32,
        out_f32: bool,
        k_splits: i32,
        y_slot_stride: i32,
        x_bf16: CUdeviceptr,
        extra_w: CUdeviceptr,
        extra_out: CUdeviceptr,
        extra_n: i32,
    ) -> CudaResult<()> {
        let mut a0 = x_q;
        let mut a1 = x_s;
        let mut a2 = w_q;
        let mut a3 = w_s;
        let mut a4 = y_out;
        let mut a5 = w;
        let mut a6 = n;
        let mut a7 = k;
        let mut a8 = if out_f32 { 1i32 } else { 0i32 };
        let mut a9 = k_splits;
        let mut a10 = y_slot_stride;
        let mut a11 = x_bf16;
        let mut a12 = extra_w;
        let mut a13 = extra_out;
        let mut a14 = extra_n;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
            &mut a11 as *mut _ as *mut c_void,
            &mut a12 as *mut _ as *mut c_void,
            &mut a13 as *mut _ as *mut c_void,
            &mut a14 as *mut _ as *mut c_void,
        ];
        let extra_ctas = if extra_n > 0 { (extra_n + 15) / 16 } else { 0 };
        let gx = ((n + 15) / 16 + extra_ctas) as u32;
        let gy = k_splits.max(1) as u32;
        if w <= 8 {
            self.fn_gemv_mxfp8_w8
                .launch_pdl((gx, gy, 1), (256, 1, 1), 0, stream, &mut params)
        } else {
            self.fn_gemv_mxfp8_w16
                .launch_pdl((gx, gy, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qwen4_router_gemm_bf16_w(
        &self,
        stream: &CudaStream,
        x_in: CUdeviceptr,
        w_bf16: CUdeviceptr,
        logits_out: CUdeviceptr,
        w: i32,
        n: i32,
        k: i32,
    ) -> CudaResult<()> {
        let mut a0 = x_in;
        let mut a1 = w_bf16;
        let mut a2 = logits_out;
        let mut a3 = w;
        let mut a4 = n;
        let mut a5 = k;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
        ];
        let gx = n as u32;
        self.fn_router_gemm_bf16_w
            .launch_pdl((gx, 1, 1), (128, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qwen4_router_topk8_and_union(
        &self,
        stream: &CudaStream,
        router_logits: CUdeviceptr,
        topk_ids: CUdeviceptr,
        topk_weights: CUdeviceptr,
        shared_gate_out: CUdeviceptr,
        unique_experts: CUdeviceptr,
        expert_tok_mask: CUdeviceptr,
        expert_slot_map: CUdeviceptr,
        n_uniq_out: CUdeviceptr,
        w: i32,
    ) -> CudaResult<()> {
        let mut a0 = router_logits;
        let mut a1 = topk_ids;
        let mut a2 = topk_weights;
        let mut a3 = shared_gate_out;
        let mut a4 = unique_experts;
        let mut a5 = expert_tok_mask;
        let mut a6 = expert_slot_map;
        let mut a7 = n_uniq_out;
        let mut a8 = w;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
        ];
        self.fn_router_topk8_and_union
            .launch_pdl((1, 1, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qwen4_moe_build_union(
        &self,
        stream: &CudaStream,
        topk_ids: CUdeviceptr,
        unique_experts: CUdeviceptr,
        expert_tok_mask: CUdeviceptr,
        expert_slot_map: CUdeviceptr,
        n_uniq_out: CUdeviceptr,
        w: i32,
    ) -> CudaResult<()> {
        let mut a0 = topk_ids;
        let mut a1 = unique_experts;
        let mut a2 = expert_tok_mask;
        let mut a3 = expert_slot_map;
        let mut a4 = n_uniq_out;
        let mut a5 = w;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
        ];
        self.fn_moe_build_union
            .launch_pdl((1, 1, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qwen4_moe_w13_union_nvfp4(
        &self,
        stream: &CudaStream,
        x_in: CUdeviceptr,
        unique_experts: CUdeviceptr,
        expert_tok_mask: CUdeviceptr,
        expert_slot_map: CUdeviceptr,
        n_uniq_ptr: CUdeviceptr,
        w13_q_pair: CUdeviceptr,
        w13_s_pair: CUdeviceptr,
        s2_gate: CUdeviceptr,
        s2_up: CUdeviceptr,
        shared_w13_data: CUdeviceptr,
        shared_w13_scale: CUdeviceptr,
        shared_is_mxfp8: bool,
        h_mid: CUdeviceptr,
        w: i32,
    ) -> CudaResult<()> {
        let mut a0 = x_in;
        let mut a1 = unique_experts;
        let mut a2 = expert_tok_mask;
        let mut a3 = expert_slot_map;
        let mut a4 = n_uniq_ptr;
        let mut a5 = w13_q_pair;
        let mut a6 = w13_s_pair;
        let mut a7 = s2_gate;
        let mut a8 = s2_up;
        let mut a9 = shared_w13_data;
        let mut a10 = shared_w13_scale;
        let mut a11 = if shared_is_mxfp8 { 1i32 } else { 0i32 };
        let mut a12 = h_mid;
        let mut a13 = w;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
            &mut a11 as *mut _ as *mut c_void,
            &mut a12 as *mut _ as *mut c_void,
            &mut a13 as *mut _ as *mut c_void,
        ];
        self.fn_moe_w13_union_nvfp4
            .launch_pdl((680, 1, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qwen4_moe_w2_union_nvfp4(
        &self,
        stream: &CudaStream,
        h_mid: CUdeviceptr,
        unique_experts: CUdeviceptr,
        expert_tok_mask: CUdeviceptr,
        expert_slot_map: CUdeviceptr,
        n_uniq_ptr: CUdeviceptr,
        topk_weights: CUdeviceptr,
        shared_gate: CUdeviceptr,
        w2_q: CUdeviceptr,
        w2_s: CUdeviceptr,
        s2_down: CUdeviceptr,
        shared_w2_data: CUdeviceptr,
        shared_w2_scale: CUdeviceptr,
        shared_is_mxfp8: bool,
        y9_out: CUdeviceptr,
        w: i32,
    ) -> CudaResult<()> {
        let mut a0 = h_mid;
        let mut a1 = unique_experts;
        let mut a2 = expert_tok_mask;
        let mut a3 = expert_slot_map;
        let mut a4 = n_uniq_ptr;
        let mut a5 = topk_weights;
        let mut a6 = shared_gate;
        let mut a7 = w2_q;
        let mut a8 = w2_s;
        let mut a9 = s2_down;
        let mut a10 = shared_w2_data;
        let mut a11 = shared_w2_scale;
        let mut a12 = if shared_is_mxfp8 { 1i32 } else { 0i32 };
        let mut a13 = y9_out;
        let mut a14 = w;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
            &mut a11 as *mut _ as *mut c_void,
            &mut a12 as *mut _ as *mut c_void,
            &mut a13 as *mut _ as *mut c_void,
            &mut a14 as *mut _ as *mut c_void,
        ];
        self.fn_moe_w2_union_nvfp4
            .launch_pdl((680, 1, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qwen4_router_gemm_bf16_w_splitk(
        &self,
        stream: &CudaStream,
        x_in: CUdeviceptr,
        w_bf16: CUdeviceptr,
        part_logits_out: CUdeviceptr,
        tile_done: CUdeviceptr,
        logits_out: CUdeviceptr,
        w: i32,
        n: i32,
        k: i32,
    ) -> CudaResult<()> {
        let mut a0 = x_in;
        let mut a1 = w_bf16;
        let mut a2 = part_logits_out;
        let mut a3 = tile_done;
        let mut a4 = logits_out;
        let mut a5 = w;
        let mut a6 = n;
        let mut a7 = k;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
        ];
        let gx = ((n + 15) / 16) as u32;
        self.fn_router_gemm_bf16_w_splitk
            .launch_pdl((gx, 4, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qwen4_router_gemm_topk8_union_w(
        &self,
        stream: &CudaStream,
        x_in: CUdeviceptr,
        w_bf16: CUdeviceptr,
        part_logits_out: CUdeviceptr,
        tile_done: CUdeviceptr,
        logits_out: CUdeviceptr,
        topk_ids: CUdeviceptr,
        topk_weights: CUdeviceptr,
        shared_gate_out: CUdeviceptr,
        unique_experts: CUdeviceptr,
        expert_tok_mask: CUdeviceptr,
        expert_slot_map: CUdeviceptr,
        n_uniq_out: CUdeviceptr,
        w: i32,
        n: i32,
        k: i32,
    ) -> CudaResult<()> {
        let mut a0 = x_in;
        let mut a1 = w_bf16;
        let mut a2 = part_logits_out;
        let mut a3 = tile_done;
        let mut a4 = logits_out;
        let mut a5 = topk_ids;
        let mut a6 = topk_weights;
        let mut a7 = shared_gate_out;
        let mut a8 = unique_experts;
        let mut a9 = expert_tok_mask;
        let mut a10 = expert_slot_map;
        let mut a11 = n_uniq_out;
        let mut a12 = w;
        let mut a13 = n;
        let mut a14 = k;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
            &mut a11 as *mut _ as *mut c_void,
            &mut a12 as *mut _ as *mut c_void,
            &mut a13 as *mut _ as *mut c_void,
            &mut a14 as *mut _ as *mut c_void,
        ];
        let gx = ((n + 15) / 16) as u32;
        self.fn_router_gemm_topk8_union_w
            .launch_pdl((gx, 4, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qwen4_router_topk8_union_scale(
        &self,
        stream: &CudaStream,
        part_logits: CUdeviceptr,
        x_in: CUdeviceptr,
        x_scaled_f16: CUdeviceptr,
        topk_ids: CUdeviceptr,
        topk_weights: CUdeviceptr,
        shared_gate_out: CUdeviceptr,
        unique_experts: CUdeviceptr,
        expert_tok_mask: CUdeviceptr,
        expert_slot_map: CUdeviceptr,
        n_uniq_out: CUdeviceptr,
        w: i32,
    ) -> CudaResult<()> {
        let mut a0 = part_logits;
        let mut a1 = x_in;
        let mut a2 = x_scaled_f16;
        let mut a3 = topk_ids;
        let mut a4 = topk_weights;
        let mut a5 = shared_gate_out;
        let mut a6 = unique_experts;
        let mut a7 = expert_tok_mask;
        let mut a8 = expert_slot_map;
        let mut a9 = n_uniq_out;
        let mut a10 = w;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
        ];
        self.fn_router_topk8_union_scale
            .launch_pdl((1, 1, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qwen4_moe_w13_union_nvfp4_w8(
        &self,
        stream: &CudaStream,
        x_f16: CUdeviceptr,
        unique_experts: CUdeviceptr,
        expert_tok_mask: CUdeviceptr,
        expert_slot_map: CUdeviceptr,
        n_uniq_ptr: CUdeviceptr,
        w13_q_pair: CUdeviceptr,
        w13_s_pair: CUdeviceptr,
        s2_gate: CUdeviceptr,
        s2_up: CUdeviceptr,
        shared_w13_data: CUdeviceptr,
        shared_w13_scale: CUdeviceptr,
        shared_is_mxfp8: bool,
        h_mid: CUdeviceptr,
        w: i32,
    ) -> CudaResult<()> {
        let mut a0 = x_f16;
        let mut a1 = unique_experts;
        let mut a2 = expert_tok_mask;
        let mut a3 = expert_slot_map;
        let mut a4 = n_uniq_ptr;
        let mut a5 = w13_q_pair;
        let mut a6 = w13_s_pair;
        let mut a7 = s2_gate;
        let mut a8 = s2_up;
        let mut a9 = shared_w13_data;
        let mut a10 = shared_w13_scale;
        let mut a11 = if shared_is_mxfp8 { 1i32 } else { 0i32 };
        let mut a12 = h_mid;
        let mut a13 = w;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
            &mut a11 as *mut _ as *mut c_void,
            &mut a12 as *mut _ as *mut c_void,
            &mut a13 as *mut _ as *mut c_void,
        ];
        self.fn_moe_w13_union_nvfp4_w8
            .launch_pdl((680, 1, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qwen4_moe_w2_union_nvfp4_w8(
        &self,
        stream: &CudaStream,
        h_mid: CUdeviceptr,
        unique_experts: CUdeviceptr,
        expert_tok_mask: CUdeviceptr,
        expert_slot_map: CUdeviceptr,
        n_uniq_ptr: CUdeviceptr,
        topk_weights: CUdeviceptr,
        shared_gate: CUdeviceptr,
        w2_q: CUdeviceptr,
        w2_s: CUdeviceptr,
        s2_down: CUdeviceptr,
        shared_w2_data: CUdeviceptr,
        shared_w2_scale: CUdeviceptr,
        shared_is_mxfp8: bool,
        y9_out: CUdeviceptr,
        w: i32,
    ) -> CudaResult<()> {
        let mut a0 = h_mid;
        let mut a1 = unique_experts;
        let mut a2 = expert_tok_mask;
        let mut a3 = expert_slot_map;
        let mut a4 = n_uniq_ptr;
        let mut a5 = topk_weights;
        let mut a6 = shared_gate;
        let mut a7 = w2_q;
        let mut a8 = w2_s;
        let mut a9 = s2_down;
        let mut a10 = shared_w2_data;
        let mut a11 = shared_w2_scale;
        let mut a12 = if shared_is_mxfp8 { 1i32 } else { 0i32 };
        let mut a13 = y9_out;
        let mut a14 = w;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
            &mut a11 as *mut _ as *mut c_void,
            &mut a12 as *mut _ as *mut c_void,
            &mut a13 as *mut _ as *mut c_void,
            &mut a14 as *mut _ as *mut c_void,
        ];
        self.fn_moe_w2_union_nvfp4_w8
            .launch_pdl((680, 1, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lm_head_mxfp8_w_stats(
        &self,
        stream: &CudaStream,
        x_in: CUdeviceptr,
        w_q: CUdeviceptr,
        w_s: CUdeviceptr,
        logits_out: CUdeviceptr,
        tile_max_out: CUdeviceptr,
        tile_arg_out: CUdeviceptr,
        tile_z_out: CUdeviceptr,
        inv_temp_ptr: CUdeviceptr,
        inv_temp_scalar: f32,
        w: i32,
        vocab: i32,
        write_logits: bool,
    ) -> CudaResult<()> {
        let mut a0 = x_in;
        let mut a1 = w_q;
        let mut a2 = w_s;
        let mut a3 = logits_out;
        let mut a4 = tile_max_out;
        let mut a5 = tile_arg_out;
        let mut a6 = tile_z_out;
        let mut a7 = inv_temp_ptr;
        let mut a8 = inv_temp_scalar;
        let mut a9 = w;
        let mut a10 = vocab;
        let mut a11 = if write_logits { 1i32 } else { 0i32 };
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
            &mut a9 as *mut _ as *mut c_void,
            &mut a10 as *mut _ as *mut c_void,
            &mut a11 as *mut _ as *mut c_void,
        ];
        let grid_v = ((vocab + 127) / 128) as u32;
        if w <= 8 {
            self.fn_lm_head_mxfp8_w8_stats.launch_pdl(
                (grid_v, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        } else {
            self.fn_lm_head_mxfp8_w16_stats.launch_pdl(
                (grid_v, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    pub unsafe fn lm_head_tile_argmax_reduce(
        &self,
        stream: &CudaStream,
        tile_max: CUdeviceptr,
        tile_arg: CUdeviceptr,
        argmax_out: CUdeviceptr,
        w: i32,
        grid_v: i32,
    ) -> CudaResult<()> {
        let mut a0 = tile_max;
        let mut a1 = tile_arg;
        let mut a2 = argmax_out;
        let mut a3 = grid_v;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
        ];
        self.fn_lm_head_tile_argmax_reduce.launch_pdl(
            (w as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mtp_pre_fc_norm(
        &self,
        stream: &CudaStream,
        next_emb: CUdeviceptr,
        r_39: CUdeviceptr,
        w_pne: CUdeviceptr,
        w_pnh: CUdeviceptr,
        emb_norm_out: CUdeviceptr,
        h_norm_out: CUdeviceptr,
        t_len: i32,
        eps: f32,
    ) -> CudaResult<()> {
        let mut a0 = next_emb;
        let mut a1 = r_39;
        let mut a2 = w_pne;
        let mut a3 = w_pnh;
        let mut a4 = emb_norm_out;
        let mut a5 = h_norm_out;
        let mut a6 = eps;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
        ];
        self.fn_mtp_pre_fc_norm
            .launch_pdl((2, t_len as u32, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mtp_fuse_and_rms_stats(
        &self,
        stream: &CudaStream,
        e_proj: CUdeviceptr,
        h_proj: CUdeviceptr,
        fused_out: CUdeviceptr,
        inv_rms_out: CUdeviceptr,
        t_len: i32,
        eps: f32,
    ) -> CudaResult<()> {
        let mut a0 = e_proj;
        let mut a1 = h_proj;
        let mut a2 = fused_out;
        let mut a3 = inv_rms_out;
        let mut a4 = eps;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
        ];
        self.fn_mtp_fuse_and_rms_stats
            .launch_pdl((4, t_len as u32, 1), (256, 1, 1), 0, stream, &mut params)
    }
}

// ============================================================================
// Offline Weight-Packing Helpers (Exact BF16 Algebraic Fold + Interleaving)
// ============================================================================

#[inline]
fn bf16_le_to_f32(lo: u8, hi: u8) -> f32 {
    let bits = u16::from_le_bytes([lo, hi]);
    f32::from_bits((bits as u32) << 16)
}

#[inline]
fn f32_to_bf16_le(v: f32) -> [u8; 2] {
    half::bf16::from_f32(v).to_bits().to_le_bytes()
}

/// Offline BF16 algebraic `(1 + w_norm)` fold into concatenated `[260, 8192]` `W'_down || W'_inj`
/// (or `[256, 8192]` for the final `hyper_connection_mixer` when `w_inj_bf16` is `None`).
pub fn fold_hc_down_inj_bf16(
    w_norm_bf16: &[u8],
    w_down_bf16: &[u8],
    w_inj_bf16: Option<&[u8]>,
) -> Vec<u8> {
    const COLS: usize = 8192;
    assert_eq!(w_norm_bf16.len(), COLS * 2);
    assert_eq!(w_down_bf16.len(), 256 * COLS * 2);
    let out_rows = if w_inj_bf16.is_some() { 260 } else { 256 };
    if let Some(wi) = w_inj_bf16 {
        assert_eq!(wi.len(), 4 * COLS * 2);
    }

    let mut scale = vec![0.0f32; COLS];
    for c in 0..COLS {
        scale[c] = 1.0f32 + bf16_le_to_f32(w_norm_bf16[c * 2], w_norm_bf16[c * 2 + 1]);
    }

    let mut out = vec![0u8; out_rows * COLS * 2];
    for r in 0..256 {
        let src_row = &w_down_bf16[r * COLS * 2..(r + 1) * COLS * 2];
        let dst_row = &mut out[r * COLS * 2..(r + 1) * COLS * 2];
        for c in 0..COLS {
            let v = bf16_le_to_f32(src_row[c * 2], src_row[c * 2 + 1]) * scale[c];
            let le = f32_to_bf16_le(v);
            dst_row[c * 2] = le[0];
            dst_row[c * 2 + 1] = le[1];
        }
    }
    if let Some(wi) = w_inj_bf16 {
        for r in 0..4 {
            let src_row = &wi[r * COLS * 2..(r + 1) * COLS * 2];
            let dst_row = &mut out[(256 + r) * COLS * 2..(257 + r) * COLS * 2];
            for c in 0..COLS {
                let v = bf16_le_to_f32(src_row[c * 2], src_row[c * 2 + 1]) * scale[c];
                let le = f32_to_bf16_le(v);
                dst_row[c * 2] = le[0];
                dst_row[c * 2 + 1] = le[1];
            }
        }
    }
    out
}

/// Reorders `W_up [8192, 256]` (conceptual `[4_streams, 2048_ch, 256_k]`) into channel-interleaved
/// `[256_blk, 4_streams, 8_lc, 256_k]` so `hc_up_mix_*` performs 100% CTA-local 4-stream reduction!
pub fn interleave_hc_up_bf16(w_up_bf16: &[u8]) -> Vec<u8> {
    const ROW_BYTES: usize = 256 * 2;
    assert_eq!(w_up_bf16.len(), 8192 * ROW_BYTES);
    let mut out = vec![0u8; 8192 * ROW_BYTES];
    for blk in 0..256 {
        for s in 0..4 {
            for lc in 0..8 {
                let src_row = s * 2048 + blk * 8 + lc;
                let dst_row = (blk * 4 + s) * 8 + lc;
                out[dst_row * ROW_BYTES..(dst_row + 1) * ROW_BYTES]
                    .copy_from_slice(&w_up_bf16[src_row * ROW_BYTES..(src_row + 1) * ROW_BYTES]);
            }
        }
    }
    out
}

/// Packs `gate [inter, row_bytes]` + `up [inter, row_bytes]` into 8-row pair-interleaved
/// `[inter/8, 16, row_bytes]` (`[g0..g7, u0..u7]`) bit-identically (zero double-quantization!).
pub fn pack_pair_interleaved_8row(
    gate_bytes: &[u8],
    up_bytes: &[u8],
    inter: usize,
    row_bytes: usize,
) -> Vec<u8> {
    assert_eq!(inter % 8, 0);
    assert_eq!(gate_bytes.len(), inter * row_bytes);
    assert_eq!(up_bytes.len(), inter * row_bytes);
    let groups = inter / 8;
    let grp_half = 8 * row_bytes;
    let mut out = vec![0u8; 2 * inter * row_bytes];
    for g in 0..groups {
        let dst_off = g * 2 * grp_half;
        out[dst_off..dst_off + grp_half]
            .copy_from_slice(&gate_bytes[g * grp_half..(g + 1) * grp_half]);
        out[dst_off + grp_half..dst_off + 2 * grp_half]
            .copy_from_slice(&up_bytes[g * grp_half..(g + 1) * grp_half]);
    }
    out
}

/// GPU weight wrapper supporting either MXFP8 (`LayoutB`) or BF16 (`LayoutA` / `LayoutB-BF16HC`).
pub enum GpuLinearWeight {
    Mxfp8 {
        q: DeviceBuffer<u8>,
        s: DeviceBuffer<u8>,
        tmap: Option<CUtensorMap>,
        rows: i32,
        cols: i32,
    },
    Bf16 {
        w: DeviceBuffer<u8>,
        rows: i32,
        cols: i32,
    },
}

impl GpuLinearWeight {
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Mxfp8 { q, s, .. } => q.byte_len() + s.byte_len(),
            Self::Bf16 { w, .. } => w.byte_len(),
        }
    }

    pub fn rows(&self) -> i32 {
        match self {
            Self::Mxfp8 { rows, .. } | Self::Bf16 { rows, .. } => *rows,
        }
    }

    pub fn cols(&self) -> i32 {
        match self {
            Self::Mxfp8 { cols, .. } | Self::Bf16 { cols, .. } => *cols,
        }
    }

    pub unsafe fn gemv(
        &self,
        kernels: &Qwen4Kernels,
        stream: &CudaStream,
        x: CUdeviceptr,
        out: CUdeviceptr,
        t_len: i32,
        out_f32: bool,
    ) -> CudaResult<()> {
        match self {
            Self::Mxfp8 { q, s, rows, cols, .. } => {
                kernels.gemv_mxfp8(stream, x, q.device_ptr(), s.device_ptr(), out, t_len, *rows, *cols, out_f32)
            }
            Self::Bf16 { w, rows, cols } => {
                kernels.gemv_bf16(stream, x, w.device_ptr(), out, t_len, *rows, *cols, out_f32)
            }
        }
    }
}
