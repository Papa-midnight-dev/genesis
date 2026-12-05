//! Clean-sheet Blackwell `sm_120a` Driver & Runtime for `RadixArk/Qwen4-35B-A3B-Dflash2`.
//!
//! Architecture (100% locked against `RadixArk/Qwen4-35B-A3B-Dflash2` `config.json` &
//! `scripts/qwen4_golden.py`):
//!   - 5 **CAUSAL** (`is_causal = true`) GQA layers (`H=2048, I=6144, 16Q/2KV, d=128`)
//!   - Plain RMSNorm (`use_gemma_norm = false`, weight `w` without `+1`), `eps = 1e-6`
//!   - Full 128-dim NeoX RoPE with FP64 range reduction (`theta = 1e7`) for `1M` context
//!   - Circular BF16 SWA-2048 KV cache (`10 MiB` total across all 5 layers)
//!   - 2-tap grouped dynamic causal conv (`k=2, g=16`) for `attention_conv` & `mlp_conv`
//!   - Lossless Hot-Vocab (`32K / 64K / 248K`) MXFP8 Draft `lm_head` -> Top-16
//!   - Pairwise `CandidateSelector` (`rank=256, top_k=16`): exact greedy walk & cool-`T_d`
//!     Markov proposal emitting `LeviathanRowDesc` for exact `0.0000`-TVD GPU `BlockVerify`!

use crate::context::{
    CudaContext, CudaFunction, CudaModule, CudaStream, DeviceBuffer, L2PersistWindowGuard,
    PinnedHostBuffer,
};
use crate::cubins::QWEN4_DFLASH2_CUBIN;
use crate::ffi::{CUdeviceptr, CudaResult};
use crate::graph::GuardedStepGraph;
use crate::ops_dflash2::SampleControlBlock;
use crate::qwen4_engine::Qwen4Engine;
use anyhow::{bail, ensure, Context, Result};
use genesis_core::quant::{
    quantize_bf16_bytes_to_mxfp8_parallel, quantize_bf16_bytes_to_nvfp4_4over6_parallel,
};
use genesis_core::safetensors::SafetensorsStore;
use genesis_core::spec_decode::{
    derive_domain_seed, is_greedy_temp, LeviathanRowDesc, RNG_DOMAIN_DRAFT_PROPOSAL,
    RNG_DOMAIN_TARGET_VERIFY,
};
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::path::PathBuf;
use std::time::Instant;

const DF_LAYERS: usize = 5;
const DF_H: usize = 2048;
const DF_I: usize = 6144;
const DF_B: usize = 8;
const DF_SWA: usize = 2048;
const DF_VOCAB: usize = 248_320;
const DF_MASK_TOKEN_ID: u32 = 248_077;
const DF_CTRL_START: u32 = 248_044;
const DF_EPS: f32 = 1e-6;
const DF_ATTN_SPLITS: i32 = 32;

/// Loaded `sm_120a` CUDA functions from `qwen4_dflash2.cu`.
pub struct Qwen4DFlash2Kernels {
    _module: CudaModule,
    fn_rmsnorm_plain: CudaFunction,
    fn_quantize_bf16_mxfp8: CudaFunction,
    fn_gemv_mxfp8_b8: CudaFunction,
    fn_swiglu_mxfp8_b8: CudaFunction,
    fn_gemv_bf16_b8: CudaFunction,
    fn_gemv_bf16_b8_hmma_sk4: CudaFunction,
    fn_grouped_dyn_conv: CudaFunction,
    fn_grouped_dyn_conv_resid_rmsnorm: CudaFunction,
    fn_ctx_kv_write: CudaFunction,
    fn_draft_qk_norm_rope: CudaFunction,
    #[allow(dead_code)]
    fn_causal_swa_attn_splitk: CudaFunction,
    fn_causal_swa_attn_hmma_splitk: CudaFunction,
    fn_causal_swa_attn_reduce: CudaFunction,
    fn_causal_swa_attn_fused: CudaFunction,
    fn_hot_lm_topk16_s1: CudaFunction,
    fn_hot_lm_nvfp4_topk16_s1: CudaFunction,
    fn_hot_lm_topk16_merge: CudaFunction,
    fn_candidate_selector: CudaFunction,
    fn_candidate_selector_parallel: CudaFunction,
    fn_gather_hot_mxfp8_rows: CudaFunction,
    fn_gather_hot_mxfp8_to_nvfp4: CudaFunction,
    fn_gemv_nvfp4_b8: CudaFunction,
    fn_gemv_nvfp4_b8_sk3: CudaFunction,
    fn_swiglu_nvfp4_b8: CudaFunction,
}

impl Qwen4DFlash2Kernels {
    pub fn load(ctx: &CudaContext) -> CudaResult<Self> {
        let module = ctx.load_module(QWEN4_DFLASH2_CUBIN)?;
        Ok(Self {
            fn_rmsnorm_plain: module.function("q4df_rmsnorm_plain_kernel")?,
            fn_quantize_bf16_mxfp8: module.function("q4df_quantize_bf16_to_mxfp8_kernel")?,
            fn_gemv_mxfp8_b8: module.function("q4df_gemv_mxfp8_b8_kernel")?,
            fn_swiglu_mxfp8_b8: module.function("q4df_swiglu_mxfp8_b8_kernel")?,
            fn_gemv_bf16_b8: module.function("q4df_gemv_bf16_b8_kernel")?,
            fn_gemv_bf16_b8_hmma_sk4: module.function("q4df_gemv_bf16_b8_hmma_sk4_kernel")?,
            fn_grouped_dyn_conv: module.function("q4df_grouped_dyn_conv_kernel")?,
            fn_grouped_dyn_conv_resid_rmsnorm: module
                .function("q4df_grouped_dyn_conv_resid_rmsnorm_kernel")?,
            fn_ctx_kv_write: module.function("q4df_ctx_kv_write_kernel")?,
            fn_draft_qk_norm_rope: module.function("q4df_draft_qk_norm_rope_kernel")?,
            fn_causal_swa_attn_splitk: module.function("q4df_causal_swa_attn_splitk_kernel")?,
            fn_causal_swa_attn_hmma_splitk: module
                .function("q4df_causal_swa_attn_hmma_splitk_kernel")?,
            fn_causal_swa_attn_reduce: module.function("q4df_causal_swa_attn_reduce_kernel")?,
            fn_causal_swa_attn_fused: module.function("q4df_causal_swa_attn_fused_kernel")?,
            fn_hot_lm_topk16_s1: module
                .function("q4df_hot_vocab_lm_head_topk16_stage1_kernel")?,
            fn_hot_lm_nvfp4_topk16_s1: module
                .function("q4df_hot_vocab_nvfp4_topk16_stage1_kernel")?,
            fn_hot_lm_topk16_merge: module.function("q4df_hot_vocab_topk16_merge_kernel")?,
            fn_candidate_selector: module.function("q4df_candidate_selector_kernel")?,
            fn_candidate_selector_parallel: module
                .function("q4df_candidate_selector_parallel_kernel")?,
            fn_gather_hot_mxfp8_rows: module.function("q4df_gather_hot_mxfp8_rows_kernel")?,
            fn_gather_hot_mxfp8_to_nvfp4: module
                .function("q4df_gather_hot_mxfp8_to_nvfp4_kernel")?,
            fn_gemv_nvfp4_b8: module.function("q4df_gemv_nvfp4_b8_kernel")?,
            fn_gemv_nvfp4_b8_sk3: module.function("q4df_gemv_nvfp4_b8_sk3_kernel")?,
            fn_swiglu_nvfp4_b8: module.function("q4df_swiglu_nvfp4_b8_kernel")?,
            _module: module,
        })
    }

    pub unsafe fn rmsnorm_plain(
        &self,
        stream: &CudaStream,
        x_in: CUdeviceptr,
        w_norm: CUdeviceptr,
        y_out: CUdeviceptr,
        t_len: i32,
        eps: f32,
    ) -> CudaResult<()> {
        let mut a0 = x_in;
        let mut a1 = w_norm;
        let mut a2 = y_out;
        let mut a3 = eps;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
        ];
        self.fn_rmsnorm_plain
            .launch_pdl((1, t_len as u32, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn quantize_bf16_to_mxfp8(
        &self,
        stream: &CudaStream,
        x_in: CUdeviceptr,
        x_q_out: CUdeviceptr,
        x_s_out: CUdeviceptr,
        t_len: i32,
        k: i32,
    ) -> CudaResult<()> {
        let mut a0 = x_in;
        let mut a1 = x_q_out;
        let mut a2 = x_s_out;
        let mut a3 = t_len;
        let mut a4 = k;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
        ];
        let t_pad8 = ((t_len + 7) / 8) * 8;
        let total_blks = t_pad8 * (k / 32);
        let gx = ((total_blks + 7) / 8) as u32;
        self.fn_quantize_bf16_mxfp8
            .launch_pdl((gx, 1, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemv_mxfp8_b8(
        &self,
        stream: &CudaStream,
        x_in: CUdeviceptr,
        x_q_scratch: CUdeviceptr,
        x_s_scratch: CUdeviceptr,
        w_q: CUdeviceptr,
        w_s: CUdeviceptr,
        y_out: CUdeviceptr,
        t_len: i32,
        n: i32,
        k: i32,
    ) -> CudaResult<()> {
        self.quantize_bf16_to_mxfp8(stream, x_in, x_q_scratch, x_s_scratch, t_len, k)?;
        let mut a0 = x_q_scratch;
        let mut a1 = x_s_scratch;
        let mut a2 = w_q;
        let mut a3 = w_s;
        let mut a4 = y_out;
        let mut a5 = t_len;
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
        let gy = ((t_len + 7) / 8) as u32;
        self.fn_gemv_mxfp8_b8
            .launch_pdl((gx, gy, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn swiglu_mxfp8_b8(
        &self,
        stream: &CudaStream,
        x_in: CUdeviceptr,
        x_q_scratch: CUdeviceptr,
        x_s_scratch: CUdeviceptr,
        wg_q: CUdeviceptr,
        wg_s: CUdeviceptr,
        wu_q: CUdeviceptr,
        wu_s: CUdeviceptr,
        y_out: CUdeviceptr,
        b: i32,
        inter: i32,
    ) -> CudaResult<()> {
        self.quantize_bf16_to_mxfp8(stream, x_in, x_q_scratch, x_s_scratch, b, DF_H as i32)?;
        let mut a0 = x_q_scratch;
        let mut a1 = x_s_scratch;
        let mut a2 = wg_q;
        let mut a3 = wg_s;
        let mut a4 = wu_q;
        let mut a5 = wu_s;
        let mut a6 = y_out;
        let mut a7 = b;
        let mut a8 = inter;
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
        let gx = ((inter + 15) / 16) as u32;
        self.fn_swiglu_mxfp8_b8
            .launch_pdl((gx, 1, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemv_bf16_b8(
        &self,
        stream: &CudaStream,
        x_in: CUdeviceptr,
        w_bf: CUdeviceptr,
        y_out: CUdeviceptr,
        b: i32,
        n: i32,
        k: i32,
        out_f32: bool,
    ) -> CudaResult<()> {
        let mut a0 = x_in;
        let mut a1 = w_bf;
        let mut a2 = y_out;
        let mut a3 = b;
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
        let gx = ((n + 3) / 4) as u32;
        self.fn_gemv_bf16_b8
            .launch_pdl((gx, 1, 1), (128, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemv_bf16_b8_hmma_sk4(
        &self,
        stream: &CudaStream,
        x_in: CUdeviceptr,
        w_bf: CUdeviceptr,
        part_buf: CUdeviceptr,
        tile_done: CUdeviceptr,
        y_out: CUdeviceptr,
        b: i32,
        n: i32,
        k: i32,
        out_f32: bool,
    ) -> CudaResult<()> {
        let mut a0 = x_in;
        let mut a1 = w_bf;
        let mut a2 = part_buf;
        let mut a3 = tile_done;
        let mut a4 = y_out;
        let mut a5 = b;
        let mut a6 = n;
        let mut a7 = k;
        let mut a8 = if out_f32 { 1i32 } else { 0i32 };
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
        let gx = ((n + 15) / 16) as u32;
        self.fn_gemv_bf16_b8_hmma_sk4
            .launch_pdl((gx, 4, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn grouped_dyn_conv(
        &self,
        stream: &CudaStream,
        x_in: CUdeviceptr,
        delta: CUdeviceptr,
        base_k: CUdeviceptr,
        resid_opt: CUdeviceptr,
        y_out: CUdeviceptr,
        b: i32,
        phase: i32,
        add_resid: bool,
    ) -> CudaResult<()> {
        let mut a0 = x_in;
        let mut a1 = delta;
        let mut a2 = base_k;
        let mut a3 = resid_opt;
        let mut a4 = y_out;
        let mut a5 = phase;
        let mut a6 = if add_resid { 1i32 } else { 0i32 };
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
        ];
        self.fn_grouped_dyn_conv
            .launch_pdl((8, b as u32, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn grouped_dyn_conv_resid_rmsnorm(
        &self,
        stream: &CudaStream,
        x_in: CUdeviceptr,
        delta: CUdeviceptr,
        base_k: CUdeviceptr,
        resid: CUdeviceptr,
        y_out: CUdeviceptr,
        ln_w: CUdeviceptr,
        norm_out: CUdeviceptr,
        b: i32,
        eps: f32,
    ) -> CudaResult<()> {
        let mut a0 = x_in;
        let mut a1 = delta;
        let mut a2 = base_k;
        let mut a3 = resid;
        let mut a4 = y_out;
        let mut a5 = ln_w;
        let mut a6 = norm_out;
        let mut a7 = eps;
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
        self.fn_grouped_dyn_conv_resid_rmsnorm
            .launch_pdl((b as u32, 1, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ctx_kv_write(
        &self,
        stream: &CudaStream,
        kv_raw: CUdeviceptr,
        k_norm: CUdeviceptr,
        k_ring: CUdeviceptr,
        v_ring: CUdeviceptr,
        start_pos_ptr: CUdeviceptr,
        start_pos_scalar: i32,
        t_len: i32,
        eps: f32,
    ) -> CudaResult<()> {
        let mut a0 = kv_raw;
        let mut a1 = k_norm;
        let mut a2 = k_ring;
        let mut a3 = v_ring;
        let mut a4 = start_pos_ptr;
        let mut a5 = start_pos_scalar;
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
        self.fn_ctx_kv_write
            .launch_pdl((2, t_len as u32, 1), (128, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn draft_qk_norm_rope(
        &self,
        stream: &CudaStream,
        qkv_buf: CUdeviceptr,
        q_norm: CUdeviceptr,
        k_norm: CUdeviceptr,
        q_rope_out: CUdeviceptr,
        k_draft_out: CUdeviceptr,
        v_draft_out: CUdeviceptr,
        df_meta_ptr: CUdeviceptr,
        blk_pos0_scalar: i32,
        b: i32,
        eps: f32,
    ) -> CudaResult<()> {
        let mut a0 = qkv_buf;
        let mut a1 = q_norm;
        let mut a2 = k_norm;
        let mut a3 = q_rope_out;
        let mut a4 = k_draft_out;
        let mut a5 = v_draft_out;
        let mut a6 = df_meta_ptr;
        let mut a7 = blk_pos0_scalar;
        let mut a8 = eps;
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
        self.fn_draft_qk_norm_rope
            .launch_pdl((18, b as u32, 1), (128, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn causal_swa_attn(
        &self,
        stream: &CudaStream,
        q_rope: CUdeviceptr,
        k_ring: CUdeviceptr,
        v_ring: CUdeviceptr,
        k_draft: CUdeviceptr,
        v_draft: CUdeviceptr,
        part_o: CUdeviceptr,
        part_m: CUdeviceptr,
        part_l: CUdeviceptr,
        attn_out: CUdeviceptr,
        df_meta_ptr: CUdeviceptr,
        ctx_len_scalar: i32,
        b: i32,
        num_splits: i32,
    ) -> CudaResult<()> {
        {
            let mut a0 = q_rope;
            let mut a1 = k_ring;
            let mut a2 = v_ring;
            let mut a3 = k_draft;
            let mut a4 = v_draft;
            let mut a5 = part_o;
            let mut a6 = part_m;
            let mut a7 = part_l;
            let mut a8 = df_meta_ptr;
            let mut a9 = ctx_len_scalar;
            let mut a10 = b;
            let mut a11 = num_splits;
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
            self.fn_causal_swa_attn_hmma_splitk.launch_pdl(
                (num_splits as u32, 2, ((b + 1) / 2) as u32),
                (128, 1, 1),
                0,
                stream,
                &mut params,
            )?;
        }
        {
            let mut a0 = part_o;
            let mut a1 = part_m;
            let mut a2 = part_l;
            let mut a3 = attn_out;
            let mut a4 = num_splits;
            let mut params = [
                &mut a0 as *mut _ as *mut c_void,
                &mut a1 as *mut _ as *mut c_void,
                &mut a2 as *mut _ as *mut c_void,
                &mut a3 as *mut _ as *mut c_void,
                &mut a4 as *mut _ as *mut c_void,
            ];
            self.fn_causal_swa_attn_reduce.launch_pdl(
                (16, b as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn causal_swa_attn_fused(
        &self,
        stream: &CudaStream,
        q_rope: CUdeviceptr,
        k_ring: CUdeviceptr,
        v_ring: CUdeviceptr,
        k_draft: CUdeviceptr,
        v_draft: CUdeviceptr,
        part_o: CUdeviceptr,
        part_m: CUdeviceptr,
        part_l: CUdeviceptr,
        tile_done: CUdeviceptr,
        attn_out: CUdeviceptr,
        df_meta_ptr: CUdeviceptr,
        ctx_len_scalar: i32,
        b: i32,
        num_splits: i32,
    ) -> CudaResult<()> {
        let mut a0 = q_rope;
        let mut a1 = k_ring;
        let mut a2 = v_ring;
        let mut a3 = k_draft;
        let mut a4 = v_draft;
        let mut a5 = part_o;
        let mut a6 = part_m;
        let mut a7 = part_l;
        let mut a8 = tile_done;
        let mut a9 = attn_out;
        let mut a10 = df_meta_ptr;
        let mut a11 = ctx_len_scalar;
        let mut a12 = b;
        let mut a13 = num_splits;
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
        self.fn_causal_swa_attn_fused.launch_pdl(
            (num_splits as u32, 2, ((b + 3) / 4) as u32),
            (256, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hot_vocab_lm_head_topk16(
        &self,
        stream: &CudaStream,
        h_final_slots: CUdeviceptr,
        h_q_scratch: CUdeviceptr,
        h_s_scratch: CUdeviceptr,
        w_q: CUdeviceptr,
        w_s: CUdeviceptr,
        hot_id_map: CUdeviceptr,
        tile_top_vals: CUdeviceptr,
        tile_top_ids: CUdeviceptr,
        cand_vals_out: CUdeviceptr,
        cand_ids_out: CUdeviceptr,
        v_hot: i32,
        num_slots: i32,
    ) -> CudaResult<()> {
        self.quantize_bf16_to_mxfp8(stream, h_final_slots, h_q_scratch, h_s_scratch, num_slots, DF_H as i32)?;
        let num_tiles = (v_hot + 255) / 256;
        {
            let mut a0 = h_q_scratch;
            let mut a1 = h_s_scratch;
            let mut a2 = w_q;
            let mut a3 = w_s;
            let mut a4 = hot_id_map;
            let mut a5 = tile_top_vals;
            let mut a6 = tile_top_ids;
            let mut a7 = v_hot;
            let mut a8 = num_slots;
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
            self.fn_hot_lm_topk16_s1.launch_pdl(
                (num_tiles as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )?;
        }
        {
            let mut a0 = tile_top_vals;
            let mut a1 = tile_top_ids;
            let mut a2 = cand_vals_out;
            let mut a3 = cand_ids_out;
            let mut a4 = num_tiles;
            let mut params = [
                &mut a0 as *mut _ as *mut c_void,
                &mut a1 as *mut _ as *mut c_void,
                &mut a2 as *mut _ as *mut c_void,
                &mut a3 as *mut _ as *mut c_void,
                &mut a4 as *mut _ as *mut c_void,
            ];
            self.fn_hot_lm_topk16_merge.launch_pdl(
                (num_slots as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn candidate_selector(
        &self,
        stream: &CudaStream,
        h_proj: CUdeviceptr,
        pred_cb: CUdeviceptr,
        succ_cb: CUdeviceptr,
        cand_vals: CUdeviceptr,
        cand_ids: CUdeviceptr,
        df_meta_ptr: CUdeviceptr,
        draft_tokens_out: CUdeviceptr,
        descs_out: CUdeviceptr,
        cum_conf_out: CUdeviceptr,
        draft_temp: f32,
        seed: u64,
        num_slots: i32,
    ) -> CudaResult<()> {
        let mut a0 = h_proj;
        let mut a1 = pred_cb;
        let mut a2 = succ_cb;
        let mut a3 = cand_vals;
        let mut a4 = cand_ids;
        let mut a5 = df_meta_ptr;
        let mut a6 = draft_tokens_out;
        let mut a7 = descs_out;
        let mut a8 = cum_conf_out;
        let mut a9 = draft_temp;
        let mut a10 = seed;
        let mut a11 = num_slots;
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
        self.fn_candidate_selector
            .launch_pdl((1, 1, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn candidate_selector_parallel(
        &self,
        stream: &CudaStream,
        h_proj: CUdeviceptr,
        pred_cb: CUdeviceptr,
        succ_cb: CUdeviceptr,
        cand_vals: CUdeviceptr,
        cand_ids: CUdeviceptr,
        df_meta_ptr: CUdeviceptr,
        pair_scores: CUdeviceptr,
        sel_done: CUdeviceptr,
        draft_tokens_out: CUdeviceptr,
        descs_out: CUdeviceptr,
        cum_conf_out: CUdeviceptr,
        draft_temp: f32,
        seed: u64,
        num_slots: i32,
    ) -> CudaResult<()> {
        let mut a0 = h_proj;
        let mut a1 = pred_cb;
        let mut a2 = succ_cb;
        let mut a3 = cand_vals;
        let mut a4 = cand_ids;
        let mut a5 = df_meta_ptr;
        let mut a6 = pair_scores;
        let mut a7 = sel_done;
        let mut a8 = draft_tokens_out;
        let mut a9 = descs_out;
        let mut a10 = cum_conf_out;
        let mut a11 = draft_temp;
        let mut a12 = seed;
        let mut a13 = num_slots;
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
        self.fn_candidate_selector_parallel.launch_pdl(
            (num_slots as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gather_hot_mxfp8_rows(
        &self,
        stream: &CudaStream,
        src_q: CUdeviceptr,
        src_s: CUdeviceptr,
        hot_id_map: CUdeviceptr,
        dst_q: CUdeviceptr,
        dst_s: CUdeviceptr,
        v_hot: i32,
    ) -> CudaResult<()> {
        let mut a0 = src_q;
        let mut a1 = src_s;
        let mut a2 = hot_id_map;
        let mut a3 = dst_q;
        let mut a4 = dst_s;
        let mut a5 = v_hot;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
        ];
        self.fn_gather_hot_mxfp8_rows.launch(
            (v_hot as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gather_hot_mxfp8_to_nvfp4(
        &self,
        stream: &CudaStream,
        src_q: CUdeviceptr,
        src_s: CUdeviceptr,
        hot_id_map: CUdeviceptr,
        dst_q: CUdeviceptr,
        dst_s: CUdeviceptr,
        dst_s2: CUdeviceptr,
        v_hot: i32,
    ) -> CudaResult<()> {
        let mut a0 = src_q;
        let mut a1 = src_s;
        let mut a2 = hot_id_map;
        let mut a3 = dst_q;
        let mut a4 = dst_s;
        let mut a5 = dst_s2;
        let mut a6 = v_hot;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
        ];
        let gx = ((v_hot + 7) / 8) as u32;
        self.fn_gather_hot_mxfp8_to_nvfp4.launch(
            (gx, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemv_nvfp4_b8(
        &self,
        stream: &CudaStream,
        x_in: CUdeviceptr,
        w_q: CUdeviceptr,
        w_s: CUdeviceptr,
        s2: f32,
        y_out: CUdeviceptr,
        t_len: i32,
        n: i32,
        k: i32,
    ) -> CudaResult<()> {
        let mut a0 = x_in;
        let mut a1 = w_q;
        let mut a2 = w_s;
        let mut a3 = s2;
        let mut a4 = y_out;
        let mut a5 = t_len;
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
        let gy = ((t_len + 7) / 8) as u32;
        self.fn_gemv_nvfp4_b8
            .launch_pdl((gx, gy, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemv_nvfp4_b8_sk3(
        &self,
        stream: &CudaStream,
        x_in: CUdeviceptr,
        w_q: CUdeviceptr,
        w_s: CUdeviceptr,
        s2: f32,
        part_buf: CUdeviceptr,
        tile_done: CUdeviceptr,
        y_out: CUdeviceptr,
        b: i32,
        n: i32,
        k: i32,
    ) -> CudaResult<()> {
        let mut a0 = x_in;
        let mut a1 = w_q;
        let mut a2 = w_s;
        let mut a3 = s2;
        let mut a4 = part_buf;
        let mut a5 = tile_done;
        let mut a6 = y_out;
        let mut a7 = b;
        let mut a8 = n;
        let mut a9 = k;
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
        let gx = ((n + 15) / 16) as u32;
        self.fn_gemv_nvfp4_b8_sk3
            .launch_pdl((gx, 3, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn swiglu_nvfp4_b8(
        &self,
        stream: &CudaStream,
        x_in: CUdeviceptr,
        wg_q: CUdeviceptr,
        wg_s: CUdeviceptr,
        s2_g: f32,
        wu_q: CUdeviceptr,
        wu_s: CUdeviceptr,
        s2_u: f32,
        y_out: CUdeviceptr,
        b: i32,
        inter: i32,
    ) -> CudaResult<()> {
        let mut a0 = x_in;
        let mut a1 = wg_q;
        let mut a2 = wg_s;
        let mut a3 = s2_g;
        let mut a4 = wu_q;
        let mut a5 = wu_s;
        let mut a6 = s2_u;
        let mut a7 = y_out;
        let mut a8 = b;
        let mut a9 = inter;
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
        let gx = ((inter + 15) / 16) as u32;
        self.fn_swiglu_nvfp4_b8
            .launch_pdl((gx, 1, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hot_vocab_nvfp4_topk16(
        &self,
        stream: &CudaStream,
        h_final_slots: CUdeviceptr,
        w_q: CUdeviceptr,
        w_s: CUdeviceptr,
        w_s2: CUdeviceptr,
        hot_id_map: CUdeviceptr,
        tile_top_vals: CUdeviceptr,
        tile_top_ids: CUdeviceptr,
        cand_vals_out: CUdeviceptr,
        cand_ids_out: CUdeviceptr,
        v_hot: i32,
        num_slots: i32,
    ) -> CudaResult<()> {
        let num_tiles = (v_hot + 127) / 128;
        {
            let mut a0 = h_final_slots;
            let mut a1 = w_q;
            let mut a2 = w_s;
            let mut a3 = w_s2;
            let mut a4 = hot_id_map;
            let mut a5 = tile_top_vals;
            let mut a6 = tile_top_ids;
            let mut a7 = v_hot;
            let mut a8 = num_slots;
            let mut a9 = num_tiles;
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
            self.fn_hot_lm_nvfp4_topk16_s1.launch_pdl(
                (num_tiles as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )?;
        }
        {
            let mut a0 = tile_top_vals;
            let mut a1 = tile_top_ids;
            let mut a2 = cand_vals_out;
            let mut a3 = cand_ids_out;
            let mut a4 = num_tiles;
            let mut params = [
                &mut a0 as *mut _ as *mut c_void,
                &mut a1 as *mut _ as *mut c_void,
                &mut a2 as *mut _ as *mut c_void,
                &mut a3 as *mut _ as *mut c_void,
                &mut a4 as *mut _ as *mut c_void,
            ];
            self.fn_hot_lm_topk16_merge.launch_pdl(
                (num_slots as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }
}

/// Configuration for `Qwen4DFlash2Drafter`.
#[derive(Debug, Clone)]
pub struct Qwen4DFlash2Config {
    pub dflash2_dir: PathBuf,
    /// Hot-Vocab draft `lm_head` size (`32768`, `49152`, `65536`, or `248320` for full vocab).
    /// Default `49152` (`~102 MiB` exact target-identical MXFP8 QMMA.SF + 512-slot dynamic supplement).
    /// Target `BlockVerify` ALWAYS verifies against the full `248,320` target vocab (`0.0000` TVD)!
    pub hot_vocab_size: usize,
    pub use_cuda_graph: bool,
    /// Cool draft temperature ratio `T_d / T` for sampled speculative decoding (default `0.60`).
    pub draft_temp_ratio: f32,
    /// Pre-draw adaptive lookahead width `W in {4, 6, 8}` in greedy mode (default `true`).
    pub adaptive_width: bool,
    /// Enable per-round adaptive Copy-Spec / prompt-lookup + DFlash 2 switching (`--drafter auto`,
    /// exact `0.0000`-TVD in both greedy and sampled modes!).
    pub auto_copy_spec: bool,
}

impl Qwen4DFlash2Config {
    pub fn default_for(dflash2_dir: impl Into<PathBuf>) -> Self {
        Self {
            dflash2_dir: dflash2_dir.into(),
            hot_vocab_size: 49_152,
            use_cuda_graph: true,
            draft_temp_ratio: 0.60,
            adaptive_width: true,
            auto_copy_spec: false,
        }
    }
}

/// Telemetry from a speculative generation run.
#[derive(Debug, Clone)]
pub struct Qwen4SpecGenReport {
    pub tokens: Vec<u32>,
    pub rounds: usize,
    pub mean_al: f64,
    pub wall_ms: f64,
    pub verify_ms: f64,
    pub draft_ms: f64,
    pub commit_ms: f64,
    pub tok_per_s: f64,
}

pub(crate) struct DfLayerWeights {
    pub(crate) in_ln: DeviceBuffer<u8>,       // [2048] BF16
    pub(crate) post_ln: DeviceBuffer<u8>,     // [2048] BF16
    pub(crate) ac_base: DeviceBuffer<u8>,     // [2, 2, 2048] BF16
    pub(crate) ac_proj: DeviceBuffer<u8>,     // [512, 2048] BF16
    pub(crate) mc_base: DeviceBuffer<u8>,     // [2, 2, 2048] BF16
    pub(crate) mc_proj: DeviceBuffer<u8>,     // [512, 2048] BF16
    pub(crate) qkv_q: DeviceBuffer<u8>,       // [2560, 1024] Four-Over-Six NVFP4 (q[2048] || k[256] || v[256])
    pub(crate) qkv_s: DeviceBuffer<u8>,       // [2560, 128]  E4M3 per-16
    pub(crate) qkv_s2: f32,
    pub(crate) o_q: DeviceBuffer<u8>,         // [2048, 1024] NVFP4
    pub(crate) o_s: DeviceBuffer<u8>,         // [2048, 128]  E4M3
    pub(crate) o_s2: f32,
    pub(crate) q_norm: DeviceBuffer<u8>,      // [128] BF16
    pub(crate) k_norm: DeviceBuffer<u8>,      // [128] BF16
    pub(crate) gate_q: DeviceBuffer<u8>,      // [6144, 1024] NVFP4
    pub(crate) gate_s: DeviceBuffer<u8>,      // [6144, 128]  E4M3
    pub(crate) gate_s2: f32,
    pub(crate) up_q: DeviceBuffer<u8>,        // [6144, 1024] NVFP4
    pub(crate) up_s: DeviceBuffer<u8>,        // [6144, 128]  E4M3
    pub(crate) up_s2: f32,
    pub(crate) down_q: DeviceBuffer<u8>,      // [2048, 3072] NVFP4
    pub(crate) down_s: DeviceBuffer<u8>,      // [2048, 384]  E4M3
    pub(crate) down_s2: f32,
}

impl DfLayerWeights {
    fn byte_len(&self) -> usize {
        self.in_ln.byte_len()
            + self.post_ln.byte_len()
            + self.ac_base.byte_len()
            + self.ac_proj.byte_len()
            + self.mc_base.byte_len()
            + self.mc_proj.byte_len()
            + self.qkv_q.byte_len()
            + self.qkv_s.byte_len()
            + self.o_q.byte_len()
            + self.o_s.byte_len()
            + self.q_norm.byte_len()
            + self.k_norm.byte_len()
            + self.gate_q.byte_len()
            + self.gate_s.byte_len()
            + self.up_q.byte_len()
            + self.up_s.byte_len()
            + self.down_q.byte_len()
            + self.down_s.byte_len()
    }
}

pub(crate) struct DfLayerKv {
    pub(crate) k_ring: DeviceBuffer<u8>, // [2048, 2, 128] BF16
    pub(crate) v_ring: DeviceBuffer<u8>, // [2048, 2, 128] BF16
}

/// Complete `Qwen4-35B-A3B-Dflash2` GPU drafter sharing the target `Qwen4Engine`'s CUDA context!
pub struct Qwen4DFlash2Drafter {
    pub(crate) kernels: Qwen4DFlash2Kernels,
    pub(crate) config: Qwen4DFlash2Config,

    // Weights
    pub(crate) fc_q: DeviceBuffer<u8>,        // [2048, 10240] MXFP8 (preserves cross-layer tap scales!)
    pub(crate) fc_s: DeviceBuffer<u8>,        // [2048, 320]   UE8M0
    pub(crate) hidden_norm: DeviceBuffer<u8>, // [2048] BF16
    pub(crate) final_norm: DeviceBuffer<u8>,  // [2048] BF16
    pub(crate) sel_hp: DeviceBuffer<u8>,      // [256, 2048] BF16
    pub(crate) sel_pred: DeviceBuffer<u8>,    // [248320, 256] BF16
    pub(crate) sel_succ: DeviceBuffer<u8>,    // [248320, 256] BF16
    pub(crate) layers: Vec<DfLayerWeights>,

    // Optional Hot-Vocab Four-Over-Six NVFP4 Draft LM Head (`None` when using full 248K MXFP8!)
    pub(crate) hot_v: usize,
    pub(crate) hot_id_map: Option<DeviceBuffer<u32>>,
    pub(crate) hot_lm_q: Option<DeviceBuffer<u8>>,
    pub(crate) hot_lm_s: Option<DeviceBuffer<u8>>,
    pub(crate) hot_lm_s2: Option<DeviceBuffer<f32>>,
    hot_vocab_present: Vec<bool>,
    hot_ids_vec: Vec<u32>,
    dyn_cursor: usize,
    copy_history: Vec<u32>,
    copy_8grams: HashMap<[u32; 8], usize>,
    pub(crate) target_lm_q_ptr: CUdeviceptr,
    pub(crate) target_lm_s_ptr: CUdeviceptr,

    // Mutable SWA-2048 KV rings
    pub(crate) kv_rings: Vec<DfLayerKv>,
    pub(crate) ctx_len: usize,
    /// Number of valid populated context entries in `kv_rings` (`<= DF_SWA`); tracked separately
    /// from absolute RoPE position `ctx_len` so `512 -> 2048` batch demotion never attends stale rows (QA-3 D14)!
    pub(crate) valid_ctx_len: usize,

    // Scratch & fixed device metadata
    d_df_meta: DeviceBuffer<i32>,         // [4]: [ctx_len, blk_pos0, anchor_tok, step_id]
    d_append_start_pos: DeviceBuffer<i32>, // [1]: start_pos for CUDA-graphed append_context_taps!
    d_draft_emb: DeviceBuffer<u8>,        // [8, 2048] BF16 (slots 1..7 pre-filled with mask_emb!)
    d_ctx_hidden: DeviceBuffer<u8>,       // [2048, 2048] BF16 (8 MiB, handles full prefill chunk!)
    d_ctx_kv_raw: DeviceBuffer<u8>,       // [2048, 512]  BF16 (2 MiB)
    d_h: DeviceBuffer<u8>,                // [8, 2048] BF16
    d_h_norm: DeviceBuffer<u8>,           // [8, 2048] BF16
    d_h_conv: DeviceBuffer<u8>,           // [8, 2048] BF16
    d_conv_delta: DeviceBuffer<u8>,       // [8, 512]  BF16
    d_qkv: DeviceBuffer<u8>,              // [8, 2560] BF16
    d_q_rope: DeviceBuffer<u8>,           // [8, 16, 128] BF16
    d_k_draft: DeviceBuffer<u8>,          // [8, 2, 128] BF16
    d_v_draft: DeviceBuffer<u8>,          // [8, 2, 128] BF16
    d_part_o: DeviceBuffer<f32>,          // [8, 16, DF_ATTN_SPLITS, 128]
    d_part_m: DeviceBuffer<f32>,          // [8, 16, DF_ATTN_SPLITS]
    d_part_l: DeviceBuffer<f32>,          // [8, 16, DF_ATTN_SPLITS]
    d_attn_out: DeviceBuffer<u8>,         // [8, 2048] BF16
    d_mlp_mid: DeviceBuffer<u8>,          // [8, 6144] BF16
    d_act_q: DeviceBuffer<u8>,            // [256, 10240] E4M3 pre-quantized activation scratch (2.5 MiB)
    d_act_s: DeviceBuffer<u8>,            // [256, 320]   UE8M0 pre-quantized scale scratch (80 KiB)
    d_h_final: DeviceBuffer<u8>,          // [8, 2048] BF16
    d_h_proj: DeviceBuffer<f32>,          // [7, 256] FP32
    d_tile_top_vals: DeviceBuffer<f32>,   // [7, max_tiles, 16]
    d_tile_top_ids: DeviceBuffer<u32>,    // [7, max_tiles, 16]
    d_cand_vals: DeviceBuffer<f32>,       // [7, 16]
    d_cand_ids: DeviceBuffer<u32>,        // [7, 16]
    d_draft_tokens: DeviceBuffer<u32>,    // [8]
    d_draft_descs: DeviceBuffer<LeviathanRowDesc>, // [8]
    d_cum_conf: DeviceBuffer<f32>,        // [7]
    d_sk_part: DeviceBuffer<f32>,         // [8 * 2048 * 4] FP32 Split-K scratch (bf16 sk4 & nvfp4 sk3)
    d_sk_done: DeviceBuffer<i32>,         // [128] self-resetting Split-K / attn / selector counter
    d_sel_pair_scores: DeviceBuffer<f32>, // [7 * 16 * 16] parallel CandidateSelector pairwise scores

    // Pinned host staging
    pinned_anchor_emb: PinnedHostBuffer<u8>,  // [2048 * 2]
    pinned_df_meta: PinnedHostBuffer<i32>,    // [4]
    pinned_append_start_pos: PinnedHostBuffer<i32>, // [2] double-buffered for W=16 split appends
    pinned_append_slot: usize,
    pinned_draft_tokens: PinnedHostBuffer<u32>, // [8]
    pinned_draft_descs: PinnedHostBuffer<LeviathanRowDesc>, // [8]
    pinned_cum_conf: PinnedHostBuffer<f32>,   // [7]

    // Cached static PDL CUDA Graphs
    graph_greedy: Option<GuardedStepGraph>,
    graph_sampled: Option<(u32, u64, GuardedStepGraph)>,
    append_graphs: [Option<(CUdeviceptr, GuardedStepGraph)>; DF_B],
    vram_bytes: usize,
    // Declared AFTER graphs and BEFORE `_l2_persist_slab` so Drop synchronizes the stream,
    // destroys CUDA graphs, resets the L2 access-policy window + reservation, and ONLY THEN frees the slab!
    _l2_window_guard: Option<L2PersistWindowGuard>,
    _l2_persist_slab: Option<DeviceBuffer<u8>>,
}

impl Drop for Qwen4DFlash2Drafter {
    fn drop(&mut self) {
        if let Some(ref g) = self._l2_window_guard {
            g.synchronize_stream();
        }
        self.graph_greedy = None;
        self.graph_sampled = None;
        for g in &mut self.append_graphs {
            *g = None;
        }
        self._l2_window_guard = None;
    }
}

fn concat_bytes(a: &[u8], b: &[u8]) -> Vec<u8> {
    let mut v = Vec::with_capacity(a.len() + b.len());
    v.extend_from_slice(a);
    v.extend_from_slice(b);
    v
}

fn upload_mxfp8(ctx: &CudaContext, raw_bf16: &[u8], rows: usize, cols: usize) -> Result<(DeviceBuffer<u8>, DeviceBuffer<u8>)> {
    let mx = quantize_bf16_bytes_to_mxfp8_parallel(raw_bf16, rows, cols);
    let q = ctx.alloc_from_slice(&mx.q_e4m3)?;
    let s = ctx.alloc_from_slice(&mx.s_ue8m0)?;
    Ok((q, s))
}

fn upload_nvfp4_4over6(
    ctx: &CudaContext,
    raw_bf16: &[u8],
    rows: usize,
    cols: usize,
) -> Result<(DeviceBuffer<u8>, DeviceBuffer<u8>, f32)> {
    let nv = quantize_bf16_bytes_to_nvfp4_4over6_parallel(raw_bf16, rows, cols);
    let q = ctx.alloc_from_slice(&nv.q_e2m1)?;
    let s = ctx.alloc_from_slice(&nv.s_e4m3)?;
    Ok((q, s, nv.s2))
}

impl Qwen4DFlash2Drafter {
    /// Load `RadixArk/Qwen4-35B-A3B-Dflash2` into `engine`'s active CUDA context!
    pub fn load(engine: &Qwen4Engine, config: Qwen4DFlash2Config) -> Result<Self> {
        let t0 = Instant::now();
        let ctx = engine.ctx();
        ctx.make_current()?;
        let kernels = Qwen4DFlash2Kernels::load(ctx).context("load qwen4_dflash2 cubin")?;

        let (target_lm_q_ptr, target_lm_s_ptr) = engine
            .lm_head_mxfp8_ptrs()
            .context("Qwen4DFlash2Drafter requires Layout B MXFP8 target lm_head")?;

        let store = SafetensorsStore::open_from_dir(&config.dflash2_dir).with_context(|| {
            format!(
                "open Qwen4 DFlash2 checkpoint at {}",
                config.dflash2_dir.display()
            )
        })?;

        let fc_raw = store.tensor_bytes("fc.weight")?;
        let (fc_q, fc_s) = upload_mxfp8(ctx, fc_raw, DF_H, DF_H * 5)?;
        let hidden_norm = ctx.alloc_from_slice(store.tensor_bytes("hidden_norm.weight")?)?;
        let final_norm = ctx.alloc_from_slice(store.tensor_bytes("norm.weight")?)?;
        let sel_hp = ctx.alloc_from_slice(
            store.tensor_bytes("candidate_selector.hidden_projection.weight")?,
        )?;
        let sel_pred = ctx.alloc_from_slice(
            store.tensor_bytes("candidate_selector.predecessor_codebook")?,
        )?;
        let sel_succ = ctx.alloc_from_slice(
            store.tensor_bytes("candidate_selector.successor_codebook")?,
        )?;

        let mut layers = Vec::with_capacity(DF_LAYERS);
        let mut kv_rings = Vec::with_capacity(DF_LAYERS);
        for l in 0..DF_LAYERS {
            let p = format!("layers.{l}");
            let in_ln = ctx.alloc_from_slice(store.tensor_bytes(&format!("{p}.input_layernorm.weight"))?)?;
            let post_ln = ctx.alloc_from_slice(
                store.tensor_bytes(&format!("{p}.post_attention_layernorm.weight"))?,
            )?;
            let ac_base = ctx.alloc_from_slice(store.tensor_bytes(&format!("{p}.attention_conv.base_kernel"))?)?;
            let ac_proj = ctx.alloc_from_slice(
                store.tensor_bytes(&format!("{p}.attention_conv.kernel_projection.weight"))?,
            )?;
            let mc_base = ctx.alloc_from_slice(store.tensor_bytes(&format!("{p}.mlp_conv.base_kernel"))?)?;
            let mc_proj = ctx.alloc_from_slice(
                store.tensor_bytes(&format!("{p}.mlp_conv.kernel_projection.weight"))?,
            )?;

            let wq = store.tensor_bytes(&format!("{p}.self_attn.q_proj.weight"))?;
            let wk = store.tensor_bytes(&format!("{p}.self_attn.k_proj.weight"))?;
            let wv = store.tensor_bytes(&format!("{p}.self_attn.v_proj.weight"))?;
            let qkv_bf16 = concat_bytes(&concat_bytes(wq, wk), wv);
            let (qkv_q, qkv_s, qkv_s2) = upload_nvfp4_4over6(ctx, &qkv_bf16, 2560, DF_H)?;

            let (o_q, o_s, o_s2) = upload_nvfp4_4over6(
                ctx,
                store.tensor_bytes(&format!("{p}.self_attn.o_proj.weight"))?,
                DF_H,
                DF_H,
            )?;
            let q_norm = ctx.alloc_from_slice(store.tensor_bytes(&format!("{p}.self_attn.q_norm.weight"))?)?;
            let k_norm = ctx.alloc_from_slice(store.tensor_bytes(&format!("{p}.self_attn.k_norm.weight"))?)?;

            let (gate_q, gate_s, gate_s2) = upload_nvfp4_4over6(
                ctx,
                store.tensor_bytes(&format!("{p}.mlp.gate_proj.weight"))?,
                DF_I,
                DF_H,
            )?;
            let (up_q, up_s, up_s2) = upload_nvfp4_4over6(
                ctx,
                store.tensor_bytes(&format!("{p}.mlp.up_proj.weight"))?,
                DF_I,
                DF_H,
            )?;
            let (down_q, down_s, down_s2) = upload_nvfp4_4over6(
                ctx,
                store.tensor_bytes(&format!("{p}.mlp.down_proj.weight"))?,
                DF_H,
                DF_I,
            )?;

            layers.push(DfLayerWeights {
                in_ln,
                post_ln,
                ac_base,
                ac_proj,
                mc_base,
                mc_proj,
                qkv_q,
                qkv_s,
                qkv_s2,
                o_q,
                o_s,
                o_s2,
                q_norm,
                k_norm,
                gate_q,
                gate_s,
                gate_s2,
                up_q,
                up_s,
                up_s2,
                down_q,
                down_s,
                down_s2,
            });
        }

        // Pre-populate slots 1..7 of d_draft_emb with mask_token_id (248077)!
        let mut init_emb = vec![0u8; DF_B * DF_H * 2];
        let mut mask_row = vec![0u8; DF_H * 2];
        engine
            .host_embed()
            .gather_bf16_bytes(&[DF_MASK_TOKEN_ID], &mut mask_row)?;
        for bi in 1..DF_B {
            init_emb[bi * DF_H * 2..(bi + 1) * DF_H * 2].copy_from_slice(&mask_row);
        }
        let d_draft_emb = ctx.alloc_from_slice(&init_emb)?;

        // Exact Target-Identical MXFP8 QMMA.SF Draft LM Head (ZERO NVFP4 logit distortion -> +0.35 AL!)
        // For hot_v == DF_VOCAB (248K): ZERO extra VRAM (shares target_lm_q/s directly!).
        let use_hot_subset = config.hot_vocab_size > 0 && config.hot_vocab_size < DF_VOCAB;
        let hot_v = if use_hot_subset {
            config.hot_vocab_size.div_ceil(256) * 256
        } else {
            DF_VOCAB
        };
        let max_tiles = hot_v.div_ceil(128);

        // Pin all 5 DFlash2 SWA-2048 KV rings (10 MiB) inside RTX 5090's Persisting L2 Cache window!
        let kv_ring_bytes = DF_SWA * 2 * 128 * 2; // 1 MiB per K or V ring -> 10 MiB total
        let slab_bytes = DF_LAYERS * 2 * kv_ring_bytes;
        let l2_slab = ctx.alloc_zeroed::<u8>(slab_bytes)?;
        let mut slab_off = 0usize;
        for _ in 0..DF_LAYERS {
            let k_ring = unsafe { ctx.sub_alloc_view::<u8>(&l2_slab, slab_off, kv_ring_bytes)? };
            slab_off += kv_ring_bytes;
            let v_ring = unsafe { ctx.sub_alloc_view::<u8>(&l2_slab, slab_off, kv_ring_bytes)? };
            slab_off += kv_ring_bytes;
            kv_rings.push(DfLayerKv { k_ring, v_ring });
        }

        let mut hot_vocab_present = vec![false; DF_VOCAB];
        let mut hot_ids_vec = Vec::new();
        let (hot_id_map, hot_lm_q, hot_lm_s, hot_lm_s2) = if use_hot_subset {
            let ids = build_hot_vocab_ids(hot_v, &[]);
            for &id in &ids {
                if (id as usize) < DF_VOCAB {
                    hot_vocab_present[id as usize] = true;
                }
            }
            hot_ids_vec = ids.clone();
            let d_ids = ctx.alloc_from_slice(&ids)?;
            let d_q = ctx.alloc_zeroed::<u8>(hot_v * DF_H)?;
            let d_s = ctx.alloc_zeroed::<u8>(hot_v * (DF_H / 32))?;
            unsafe {
                kernels.gather_hot_mxfp8_rows(
                    engine.stream(),
                    target_lm_q_ptr,
                    target_lm_s_ptr,
                    d_ids.device_ptr(),
                    d_q.device_ptr(),
                    d_s.device_ptr(),
                    hot_v as i32,
                )?;
            }
            engine.stream().synchronize()?;
            (Some(d_ids), Some(d_q), Some(d_s), None::<DeviceBuffer<f32>>)
        } else {
            (None, None, None, None)
        };

        let mut vram_bytes = fc_q.byte_len()
            + fc_s.byte_len()
            + hidden_norm.byte_len()
            + final_norm.byte_len()
            + sel_hp.byte_len()
            + sel_pred.byte_len()
            + sel_succ.byte_len()
            + layers.iter().map(DfLayerWeights::byte_len).sum::<usize>()
            + kv_rings
                .iter()
                .map(|kv| kv.k_ring.byte_len() + kv.v_ring.byte_len())
                .sum::<usize>();
        if let Some(ref q) = hot_lm_q {
            vram_bytes += q.byte_len();
        }
        if let Some(ref s) = hot_lm_s {
            vram_bytes += s.byte_len();
        }
        if let Some(ref s2) = hot_lm_s2 {
            vram_bytes += s2.byte_len();
        }

        tracing::info!(
            "Qwen4DFlash2Drafter (4/6-NVFP4) loaded in {:.2}s: vram={:.3} GiB, hot_vocab={} (full={}), causal=true, SWA=2048",
            t0.elapsed().as_secs_f64(),
            vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            hot_v,
            DF_VOCAB,
        );

        Ok(Self {
            kernels,
            config,
            fc_q,
            fc_s,
            hidden_norm,
            final_norm,
            sel_hp,
            sel_pred,
            sel_succ,
            layers,
            hot_v,
            hot_id_map,
            hot_lm_q,
            hot_lm_s,
            hot_lm_s2,
            hot_vocab_present,
            hot_ids_vec,
            dyn_cursor: 0,
            copy_history: Vec::new(),
            copy_8grams: HashMap::new(),
            target_lm_q_ptr,
            target_lm_s_ptr,
            kv_rings,
            ctx_len: 0,
            valid_ctx_len: 0,
            d_df_meta: ctx.alloc_zeroed::<i32>(4)?,
            d_append_start_pos: ctx.alloc_zeroed::<i32>(1)?,
            d_draft_emb,
            d_ctx_hidden: ctx.alloc_zeroed::<u8>(DF_SWA * DF_H * 2)?,
            d_ctx_kv_raw: ctx.alloc_zeroed::<u8>(DF_SWA * 512 * 2)?,
            d_h: ctx.alloc_zeroed::<u8>(DF_B * DF_H * 2)?,
            d_h_norm: ctx.alloc_zeroed::<u8>(DF_B * DF_H * 2)?,
            d_h_conv: ctx.alloc_zeroed::<u8>(DF_B * DF_H * 2)?,
            d_conv_delta: ctx.alloc_zeroed::<u8>(DF_B * 512 * 2)?,
            d_qkv: ctx.alloc_zeroed::<u8>(DF_B * 2560 * 2)?,
            d_q_rope: ctx.alloc_zeroed::<u8>(DF_B * 16 * 128 * 2)?,
            d_k_draft: ctx.alloc_zeroed::<u8>(DF_B * 2 * 128 * 2)?,
            d_v_draft: ctx.alloc_zeroed::<u8>(DF_B * 2 * 128 * 2)?,
            d_part_o: ctx.alloc_zeroed::<f32>(DF_B * 16 * (DF_ATTN_SPLITS as usize) * 128)?,
            d_part_m: ctx.alloc_zeroed::<f32>(DF_B * 16 * (DF_ATTN_SPLITS as usize))?,
            d_part_l: ctx.alloc_zeroed::<f32>(DF_B * 16 * (DF_ATTN_SPLITS as usize))?,
            d_attn_out: ctx.alloc_zeroed::<u8>(DF_B * DF_H * 2)?,
            d_mlp_mid: ctx.alloc_zeroed::<u8>(DF_B * DF_I * 2)?,
            d_act_q: ctx.alloc_zeroed::<u8>(256 * DF_H * 5)?,
            d_act_s: ctx.alloc_zeroed::<u8>(256 * (DF_H * 5 / 32))?,
            d_h_final: ctx.alloc_zeroed::<u8>(DF_B * DF_H * 2)?,
            d_h_proj: ctx.alloc_zeroed::<f32>(7 * 256)?,
            d_tile_top_vals: ctx.alloc_zeroed::<f32>(7 * max_tiles * 16)?,
            d_tile_top_ids: ctx.alloc_zeroed::<u32>(7 * max_tiles * 16)?,
            d_cand_vals: ctx.alloc_zeroed::<f32>(7 * 16)?,
            d_cand_ids: ctx.alloc_zeroed::<u32>(7 * 16)?,
            d_draft_tokens: ctx.alloc_zeroed::<u32>(DF_B)?,
            d_draft_descs: ctx.alloc_zeroed::<LeviathanRowDesc>(DF_B)?,
            d_cum_conf: ctx.alloc_zeroed::<f32>(7)?,
            d_sk_part: ctx.alloc_zeroed::<f32>(DF_B * DF_H * 4)?,
            d_sk_done: ctx.alloc_zeroed::<i32>(128)?,
            d_sel_pair_scores: ctx.alloc_zeroed::<f32>(7 * 16 * 16)?,
            pinned_anchor_emb: ctx.alloc_pinned_host_zeroed::<u8>(DF_H * 2)?,
            pinned_df_meta: ctx.alloc_pinned_host_zeroed::<i32>(4)?,
            pinned_append_start_pos: ctx.alloc_pinned_host_zeroed::<i32>(2)?,
            pinned_append_slot: 0,
            pinned_draft_tokens: ctx.alloc_pinned_host_zeroed::<u32>(DF_B)?,
            pinned_draft_descs: ctx.alloc_pinned_host_zeroed::<LeviathanRowDesc>(DF_B)?,
            pinned_cum_conf: ctx.alloc_pinned_host_zeroed::<f32>(7)?,
            graph_greedy: None,
            graph_sampled: None,
            append_graphs: [None, None, None, None, None, None, None, None],
            vram_bytes,
            // Activate Persisting L2 Cache window ONLY after all fallible allocations above succeed!
            _l2_window_guard: ctx
                .activate_l2_persist_window(engine.stream(), l2_slab.device_ptr(), slab_bytes, 1.0)
                .ok(),
            _l2_persist_slab: Some(l2_slab),
        })
    }

    pub fn config(&self) -> &Qwen4DFlash2Config {
        &self.config
    }

    pub fn vram_bytes(&self) -> usize {
        self.vram_bytes
    }

    pub fn hot_vocab_size(&self) -> usize {
        self.hot_v
    }

    pub fn ctx_len(&self) -> usize {
        self.ctx_len
    }

    pub fn reset(&mut self) {
        self.ctx_len = 0;
        self.valid_ctx_len = 0;
    }

    pub fn valid_ctx_len(&self) -> usize {
        self.valid_ctx_len
    }

    /// Export all 5 DFlash 2 SWA-2048 KV rings + `ctx_len` into pinned host DDR5 (`10 MiB` total)
    /// for `pos % 64` Radix prefix caching (prevents DFlash 2 SWA ring desync on prefix-cache hit!).
    pub fn export_kv_rings_pinned(
        &self,
        engine: &Qwen4Engine,
    ) -> Result<(PinnedHostBuffer<u8>, PinnedHostBuffer<u8>, usize)> {
        let ctx = engine.ctx();
        let stream = engine.stream();
        ctx.make_current()?;
        let layer_bytes = self.kv_rings[0].k_ring.byte_len();
        let total = layer_bytes * DF_LAYERS;
        let mut k_buf = ctx.alloc_pinned_host_zeroed::<u8>(total)?;
        let mut v_buf = ctx.alloc_pinned_host_zeroed::<u8>(total)?;
        unsafe {
            for (l, ring) in self.kv_rings.iter().enumerate() {
                let dst_k = &mut k_buf.as_mut_slice()[l * layer_bytes..(l + 1) * layer_bytes];
                let dst_v = &mut v_buf.as_mut_slice()[l * layer_bytes..(l + 1) * layer_bytes];
                ctx.memcpy_dtoh_async(stream, dst_k.as_mut_ptr(), ring.k_ring.device_ptr(), layer_bytes)?;
                ctx.memcpy_dtoh_async(stream, dst_v.as_mut_ptr(), ring.v_ring.device_ptr(), layer_bytes)?;
            }
        }
        stream.synchronize()?;
        Ok((k_buf, v_buf, self.ctx_len))
    }

    /// Restore all 5 DFlash 2 SWA-2048 KV rings + `ctx_len` from a pinned host DDR5 prefix snapshot.
    pub fn restore_kv_rings_pinned(
        &mut self,
        engine: &Qwen4Engine,
        k_buf: &PinnedHostBuffer<u8>,
        v_buf: &PinnedHostBuffer<u8>,
        ctx_len: usize,
    ) -> Result<()> {
        let ctx = engine.ctx();
        let stream = engine.stream();
        ctx.make_current()?;
        let layer_bytes = self.kv_rings[0].k_ring.byte_len();
        ensure!(
            k_buf.len() == layer_bytes * DF_LAYERS && v_buf.len() == layer_bytes * DF_LAYERS,
            "DFlash2 KV snapshot byte size mismatch"
        );
        unsafe {
            for (l, ring) in self.kv_rings.iter().enumerate() {
                let src_k = &k_buf.as_slice()[l * layer_bytes..(l + 1) * layer_bytes];
                let src_v = &v_buf.as_slice()[l * layer_bytes..(l + 1) * layer_bytes];
                ctx.memcpy_htod_async(stream, ring.k_ring.device_ptr(), src_k.as_ptr(), layer_bytes)?;
                ctx.memcpy_htod_async(stream, ring.v_ring.device_ptr(), src_v.as_ptr(), layer_bytes)?;
            }
        }
        self.ctx_len = ctx_len;
        self.valid_ctx_len = ctx_len.min(DF_SWA);
        Ok(())
    }

    /// Refresh the Hot-Vocab Four-Over-Six NVFP4 draft `lm_head` to include all unique tokens
    /// from the current prompt (runs in `< 0.14 ms` on GPU; no-op when `hot_vocab_size >= 248320`).
    pub fn update_hot_vocab_for_prompt(
        &mut self,
        stream: &CudaStream,
        prompt_tokens: &[u32],
    ) -> Result<()> {
        if self.hot_v >= DF_VOCAB {
            return Ok(());
        }
        if let (Some(ref mut d_ids), Some(ref d_q), Some(ref d_s)) = (
            &mut self.hot_id_map,
            &self.hot_lm_q,
            &self.hot_lm_s,
        ) {
            if prompt_tokens
                .iter()
                .all(|&t| (t as usize) >= DF_VOCAB || self.hot_vocab_present[t as usize])
            {
                return Ok(());
            }
            let ids = build_hot_vocab_ids(self.hot_v, prompt_tokens);
            self.hot_vocab_present.fill(false);
            for &id in &ids {
                if (id as usize) < DF_VOCAB {
                    self.hot_vocab_present[id as usize] = true;
                }
            }
            self.hot_ids_vec = ids.clone();
            self.dyn_cursor = 0;
            d_ids.copy_from_host(&ids)?;
            unsafe {
                if let Some(ref d_s2) = self.hot_lm_s2 {
                    self.kernels.gather_hot_mxfp8_to_nvfp4(
                        stream,
                        self.target_lm_q_ptr,
                        self.target_lm_s_ptr,
                        d_ids.device_ptr(),
                        d_q.device_ptr(),
                        d_s.device_ptr(),
                        d_s2.device_ptr(),
                        self.hot_v as i32,
                    )?;
                } else {
                    self.kernels.gather_hot_mxfp8_rows(
                        stream,
                        self.target_lm_q_ptr,
                        self.target_lm_s_ptr,
                        d_ids.device_ptr(),
                        d_q.device_ptr(),
                        d_s.device_ptr(),
                        self.hot_v as i32,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Incrementally patch newly generated out-of-vocab tokens into the 512-slot rolling cold tail
    /// `[hot_v - 512 .. hot_v)` in `< 10 us` on GPU so rare identifiers stay draftable at 32K L2 speed!
    pub fn patch_hot_vocab_tokens(&mut self, stream: &CudaStream, new_tokens: &[u32]) -> Result<()> {
        if self.hot_v <= 512 || self.hot_v >= DF_VOCAB {
            return Ok(());
        }
        let (Some(ref mut d_ids), Some(ref d_q), Some(ref d_s)) = (
            &mut self.hot_id_map,
            &self.hot_lm_q,
            &self.hot_lm_s,
        ) else {
            return Ok(());
        };
        let mut oov = Vec::new();
        for &tok in new_tokens {
            let ti = tok as usize;
            if ti < DF_VOCAB && !self.hot_vocab_present[ti] && !oov.contains(&tok) {
                oov.push(tok);
            }
        }
        if oov.is_empty() {
            return Ok(());
        }
        const DYN_TAIL: usize = 512;
        let tail_base = self.hot_v - DYN_TAIL;
        let mut idx = 0usize;
        while idx < oov.len() {
            let slot_in_tail = self.dyn_cursor % DYN_TAIL;
            let chunk = (oov.len() - idx).min(DYN_TAIL - slot_in_tail);
            let slot = tail_base + slot_in_tail;
            // Perform device ID upload & row gather BEFORE publishing host membership!
            // If gather fails after ID upload, restore old IDs on device so IDs & weights never disagree.
            d_ids.copy_from_host_at(slot, &oov[idx..idx + chunk])?;
            let gather_res = unsafe {
                if let Some(ref d_s2) = self.hot_lm_s2 {
                    self.kernels.gather_hot_mxfp8_to_nvfp4(
                        stream,
                        self.target_lm_q_ptr,
                        self.target_lm_s_ptr,
                        d_ids.device_ptr() + (slot * 4) as u64,
                        d_q.device_ptr() + (slot * (DF_H / 2)) as u64,
                        d_s.device_ptr() + (slot * (DF_H / 16)) as u64,
                        d_s2.device_ptr() + (slot * 4) as u64,
                        chunk as i32,
                    )
                } else {
                    self.kernels.gather_hot_mxfp8_rows(
                        stream,
                        self.target_lm_q_ptr,
                        self.target_lm_s_ptr,
                        d_ids.device_ptr() + (slot * 4) as u64,
                        d_q.device_ptr() + (slot * DF_H) as u64,
                        d_s.device_ptr() + (slot * (DF_H / 32)) as u64,
                        chunk as i32,
                    )
                }
            };
            if let Err(e) = gather_res {
                let _ = d_ids.copy_from_host_at(slot, &self.hot_ids_vec[slot..slot + chunk]);
                return Err(e.into());
            }
            for k in 0..chunk {
                let old_id = self.hot_ids_vec[slot + k] as usize;
                if old_id < DF_VOCAB {
                    self.hot_vocab_present[old_id] = false;
                }
                let new_id = oov[idx + k];
                self.hot_ids_vec[slot + k] = new_id;
                self.hot_vocab_present[new_id as usize] = true;
            }
            self.dyn_cursor = (self.dyn_cursor + chunk) % DYN_TAIL;
            idx += chunk;
        }
        Ok(())
    }

    fn seed_copy_history(&mut self, prompt: &[u32]) {
        self.copy_history.clear();
        self.copy_8grams.clear();
        let take_start = prompt.len().saturating_sub(16_384);
        let slice = &prompt[take_start..];
        self.copy_history.reserve(slice.len() + 2048);
        for &tok in slice {
            self.push_copy_token(tok);
        }
    }

    #[inline]
    fn push_copy_token(&mut self, tok: u32) {
        self.copy_history.push(tok);
        let n = self.copy_history.len();
        // Delay 8-gram indexing by 4 tokens so every indexed entry has >= 4 continuation tokens
        // ahead AND never overwrites an earlier occurrence with the current anchor at `n`!
        if n >= 12 {
            let pos = n - 4;
            let key8: [u32; 8] = [
                self.copy_history[pos - 8],
                self.copy_history[pos - 7],
                self.copy_history[pos - 6],
                self.copy_history[pos - 5],
                self.copy_history[pos - 4],
                self.copy_history[pos - 3],
                self.copy_history[pos - 2],
                self.copy_history[pos - 1],
            ];
            self.copy_8grams.insert(key8, pos);
        }
    }

    /// Lookup a prompt/history suffix match for `--drafter auto` Copy-Spec.
    /// Indexes full 8-gram verbatim suffix keys (`[u32; 8]`) directly so intervening 4-gram
    /// collisions can never shadow an earlier 8-gram match and common prose phrases never hijack
    /// our high-AL DFlash 2 drafter (`AL=3.3-5.6`), while genuine whole-file edits immediately
    /// unlock `W=16` (`1,370+ tok/s`)!
    fn lookup_copy_spec(&self, cur_tok: u32, max_w: usize, out: &mut [u32; 16]) -> Option<(usize, bool)> {
        let n = self.copy_history.len();
        if n < 8 || max_w < 5 {
            return None;
        }
        // `copy_history` already ends with `cur_tok` (`n - 1`)
        let key8: [u32; 8] = [
            self.copy_history[n - 8],
            self.copy_history[n - 7],
            self.copy_history[n - 6],
            self.copy_history[n - 5],
            self.copy_history[n - 4],
            self.copy_history[n - 3],
            self.copy_history[n - 2],
            cur_tok,
        ];
        let &pos = self.copy_8grams.get(&key8)?;
        if pos < 8 || pos >= n || pos + 4 > n {
            return None;
        }
        let avail = (n - pos).min(max_w - 1);
        if avail < 4 {
            return None;
        }
        let w = if avail >= 11 && max_w >= 16 {
            16.min(avail + 1)
        } else {
            8.min(avail + 1)
        };
        if w < 5 {
            return None;
        }
        out[0] = cur_tok;
        for j in 0..(w - 1) {
            out[j + 1] = self.copy_history[pos + j];
        }
        Some((w, true))
    }

    unsafe fn emit_append_chunk(
        &self,
        stream: &CudaStream,
        taps_chunk_ptr: CUdeviceptr,
        start_pos_ptr: CUdeviceptr,
        start_pos_scalar: i32,
        n_i32: i32,
    ) -> Result<()> {
        self.kernels.gemv_mxfp8_b8(
            stream,
            taps_chunk_ptr,
            self.d_act_q.device_ptr(),
            self.d_act_s.device_ptr(),
            self.fc_q.device_ptr(),
            self.fc_s.device_ptr(),
            self.d_ctx_hidden.device_ptr(),
            n_i32,
            DF_H as i32,
            (DF_H * 5) as i32,
        )?;
        self.kernels.rmsnorm_plain(
            stream,
            self.d_ctx_hidden.device_ptr(),
            self.hidden_norm.device_ptr(),
            self.d_ctx_hidden.device_ptr(),
            n_i32,
            DF_EPS,
        )?;
        for l in 0..DF_LAYERS {
            let ly = &self.layers[l];
            let kv = &self.kv_rings[l];
            let kv_q_ptr = ly.qkv_q.device_ptr() + (DF_H * (DF_H / 2)) as u64;
            let kv_s_ptr = ly.qkv_s.device_ptr() + (DF_H * (DF_H / 16)) as u64;
            self.kernels.gemv_nvfp4_b8(
                stream,
                self.d_ctx_hidden.device_ptr(),
                kv_q_ptr,
                kv_s_ptr,
                ly.qkv_s2,
                self.d_ctx_kv_raw.device_ptr(),
                n_i32,
                512,
                DF_H as i32,
            )?;
            self.kernels.ctx_kv_write(
                stream,
                self.d_ctx_kv_raw.device_ptr(),
                ly.k_norm.device_ptr(),
                kv.k_ring.device_ptr(),
                kv.v_ring.device_ptr(),
                start_pos_ptr,
                start_pos_scalar,
                n_i32,
                DF_EPS,
            )?;
        }
        Ok(())
    }

    /// Ingest `n_new` target hidden-state taps `[n_new, 10240]` BF16 on GPU starting at `start_pos`
    /// into the 5-layer SWA-2048 circular BF16 KV cache (zero host copy!).
    pub fn append_context_taps(
        &mut self,
        stream: &CudaStream,
        d_taps_ptr: CUdeviceptr,
        start_pos: usize,
        n_new: usize,
    ) -> Result<()> {
        if n_new == 0 {
            return Ok(());
        }
        ensure!(n_new <= DF_SWA, "append_context_taps n_new={n_new} > SWA={DF_SWA}");
        let mut done = 0usize;
        while done < n_new {
            let chunk = (n_new - done).min(256);
            let n_i32 = chunk as i32;
            let start_i32 = (start_pos + done) as i32;
            let taps_chunk_ptr = d_taps_ptr + (done * DF_H * 5 * 2) as u64;
            unsafe {
                self.emit_append_chunk(stream, taps_chunk_ptr, 0, start_i32, n_i32)?;
            }
            done += chunk;
        }
        self.ctx_len = start_pos + n_new;
        self.valid_ctx_len = (self.valid_ctx_len + n_new).min(DF_SWA).min(self.ctx_len);
        Ok(())
    }

    /// Static PDL CUDA-graphed `append_context_taps` for decode rounds (`n_new in 1..=8`),
    /// eliminating all 12 eager host launches per round!
    pub fn append_context_taps_graphed(
        &mut self,
        ctx: &CudaContext,
        stream: &CudaStream,
        d_taps_ptr: CUdeviceptr,
        start_pos: usize,
        n_new: usize,
    ) -> Result<()> {
        if n_new == 0 {
            return Ok(());
        }
        if !self.config.use_cuda_graph || n_new > DF_B {
            return self.append_context_taps(stream, d_taps_ptr, start_pos, n_new);
        }
        let slot = n_new - 1;
        let need_capture = match &self.append_graphs[slot] {
            Some((ptr, _)) => *ptr != d_taps_ptr,
            None => true,
        };
        if need_capture {
            stream.synchronize()?;
            let start_ptr = self.d_append_start_pos.device_ptr();
            let g = GuardedStepGraph::capture_plain(ctx, stream, |s| unsafe {
                self.emit_append_chunk(s, d_taps_ptr, start_ptr, 0, n_new as i32)
                    .map_err(|e| crate::ffi::CudaError::InvalidArgument(format!("{e:#}")))
            })?;
            self.append_graphs[slot] = Some((d_taps_ptr, g));
        }
        let p_slot = self.pinned_append_slot;
        self.pinned_append_slot ^= 1;
        self.pinned_append_start_pos.as_mut_slice()[p_slot] = start_pos as i32;
        unsafe {
            self.d_append_start_pos.copy_from_host_async(
                stream,
                &self.pinned_append_start_pos.as_slice()[p_slot..p_slot + 1],
            )?;
        }
        self.append_graphs[slot].as_ref().unwrap().1.launch(stream)?;
        self.ctx_len = start_pos + n_new;
        self.valid_ctx_len = (self.valid_ctx_len + n_new).min(DF_SWA).min(self.ctx_len);
        Ok(())
    }

    /// Emit the complete 5-layer CAUSAL DFlash 2 draft block (`B=8`) + Hot-Vocab LM Head Top-16
    /// + pairwise CandidateSelector (100% static PDL CUDA Graph safe!).
    unsafe fn emit_draft_block(&self, stream: &CudaStream, draft_temp: f32, seed: u64) -> Result<()> {
        let b_i32 = DF_B as i32;
        let meta_ptr = self.d_df_meta.device_ptr();

        // Layer 0 input_layernorm from d_draft_emb (layers 1..4 & final_norm are fused into previous conv+resid!)
        self.kernels.rmsnorm_plain(
            stream,
            self.d_draft_emb.device_ptr(),
            self.layers[0].in_ln.device_ptr(),
            self.d_h_norm.device_ptr(),
            b_i32,
            DF_EPS,
        )?;

        // Layer 0 reads from d_draft_emb (which stays intact across rounds because slots 1..7 hold mask_emb!)
        for l in 0..DF_LAYERS {
            let ly = &self.layers[l];
            let kv = &self.kv_rings[l];
            let h_in = if l == 0 {
                self.d_draft_emb.device_ptr()
            } else {
                self.d_h.device_ptr()
            };

            // 1. attention_conv phase 0 (HMMA Split-K=4 + pre-PDL weight prefetch!)
            self.kernels.gemv_bf16_b8_hmma_sk4(
                stream,
                self.d_h_norm.device_ptr(),
                ly.ac_proj.device_ptr(),
                self.d_sk_part.device_ptr(),
                self.d_sk_done.device_ptr(),
                self.d_conv_delta.device_ptr(),
                b_i32,
                512,
                DF_H as i32,
                false,
            )?;
            self.kernels.grouped_dyn_conv(
                stream,
                self.d_h_norm.device_ptr(),
                self.d_conv_delta.device_ptr(),
                ly.ac_base.device_ptr(),
                0,
                self.d_h_conv.device_ptr(),
                b_i32,
                0,
                false,
            )?;

            // 2. QKV Four-Over-Six NVFP4 HMMA (unquantized FP16 acts!) -> plain q_norm/k_norm + FP64 RoPE -> BF16 HMMA CAUSAL SWA-2048 GQA Attention
            self.kernels.gemv_nvfp4_b8(
                stream,
                self.d_h_conv.device_ptr(),
                ly.qkv_q.device_ptr(),
                ly.qkv_s.device_ptr(),
                ly.qkv_s2,
                self.d_qkv.device_ptr(),
                b_i32,
                2560,
                DF_H as i32,
            )?;
            self.kernels.draft_qk_norm_rope(
                stream,
                self.d_qkv.device_ptr(),
                ly.q_norm.device_ptr(),
                ly.k_norm.device_ptr(),
                self.d_q_rope.device_ptr(),
                self.d_k_draft.device_ptr(),
                self.d_v_draft.device_ptr(),
                meta_ptr,
                0,
                b_i32,
                DF_EPS,
            )?;
            self.kernels.causal_swa_attn(
                stream,
                self.d_q_rope.device_ptr(),
                kv.k_ring.device_ptr(),
                kv.v_ring.device_ptr(),
                self.d_k_draft.device_ptr(),
                self.d_v_draft.device_ptr(),
                self.d_part_o.device_ptr(),
                self.d_part_m.device_ptr(),
                self.d_part_l.device_ptr(),
                self.d_attn_out.device_ptr(),
                meta_ptr,
                0,
                b_i32,
                DF_ATTN_SPLITS,
            )?;
            self.kernels.gemv_nvfp4_b8(
                stream,
                self.d_attn_out.device_ptr(),
                ly.o_q.device_ptr(),
                ly.o_s.device_ptr(),
                ly.o_s2,
                self.d_h_conv.device_ptr(),
                b_i32,
                DF_H as i32,
                DF_H as i32,
            )?;
            // 3. Fused attention_conv phase 1 + residual -> d_h + post_attention_layernorm -> d_h_norm!
            self.kernels.grouped_dyn_conv_resid_rmsnorm(
                stream,
                self.d_h_conv.device_ptr(),
                self.d_conv_delta.device_ptr(),
                ly.ac_base.device_ptr(),
                h_in,
                self.d_h.device_ptr(),
                ly.post_ln.device_ptr(),
                self.d_h_norm.device_ptr(),
                b_i32,
                DF_EPS,
            )?;
            self.kernels.gemv_bf16_b8_hmma_sk4(
                stream,
                self.d_h_norm.device_ptr(),
                ly.mc_proj.device_ptr(),
                self.d_sk_part.device_ptr(),
                self.d_sk_done.device_ptr(),
                self.d_conv_delta.device_ptr(),
                b_i32,
                512,
                DF_H as i32,
                false,
            )?;
            self.kernels.grouped_dyn_conv(
                stream,
                self.d_h_norm.device_ptr(),
                self.d_conv_delta.device_ptr(),
                ly.mc_base.device_ptr(),
                0,
                self.d_h_conv.device_ptr(),
                b_i32,
                0,
                false,
            )?;
            self.kernels.swiglu_nvfp4_b8(
                stream,
                self.d_h_conv.device_ptr(),
                ly.gate_q.device_ptr(),
                ly.gate_s.device_ptr(),
                ly.gate_s2,
                ly.up_q.device_ptr(),
                ly.up_s.device_ptr(),
                ly.up_s2,
                self.d_mlp_mid.device_ptr(),
                b_i32,
                DF_I as i32,
            )?;
            self.kernels.gemv_nvfp4_b8(
                stream,
                self.d_mlp_mid.device_ptr(),
                ly.down_q.device_ptr(),
                ly.down_s.device_ptr(),
                ly.down_s2,
                self.d_h_conv.device_ptr(),
                b_i32,
                DF_H as i32,
                DF_I as i32,
            )?;
            // Fused mlp_conv phase 1 + residual -> d_h + next input_layernorm (or final_norm -> d_h_final)!
            let (next_ln, next_norm_out) = if l + 1 < DF_LAYERS {
                (self.layers[l + 1].in_ln.device_ptr(), self.d_h_norm.device_ptr())
            } else {
                (self.final_norm.device_ptr(), self.d_h_final.device_ptr())
            };
            self.kernels.grouped_dyn_conv_resid_rmsnorm(
                stream,
                self.d_h_conv.device_ptr(),
                self.d_conv_delta.device_ptr(),
                ly.mc_base.device_ptr(),
                self.d_h.device_ptr(),
                self.d_h.device_ptr(),
                next_ln,
                next_norm_out,
                b_i32,
                DF_EPS,
            )?;
        }

        // 4. Exact MXFP8 QMMA.SF (or optional NVFP4) Hot-Vocab Draft LM Head Top-16 on slots 1..7!
        let h_final_slots = self.d_h_final.device_ptr() + (DF_H * 2) as u64;
        if let (Some(ref q), Some(ref s), Some(ref s2), Some(ref m)) = (
            &self.hot_lm_q,
            &self.hot_lm_s,
            &self.hot_lm_s2,
            &self.hot_id_map,
        ) {
            self.kernels.hot_vocab_nvfp4_topk16(
                stream,
                h_final_slots,
                q.device_ptr(),
                s.device_ptr(),
                s2.device_ptr(),
                m.device_ptr(),
                self.d_tile_top_vals.device_ptr(),
                self.d_tile_top_ids.device_ptr(),
                self.d_cand_vals.device_ptr(),
                self.d_cand_ids.device_ptr(),
                self.hot_v as i32,
                7,
            )?;
        } else {
            let (lm_q, lm_s, lm_m) = match (&self.hot_lm_q, &self.hot_lm_s, &self.hot_id_map) {
                (Some(q), Some(s), Some(m)) => (q.device_ptr(), s.device_ptr(), m.device_ptr()),
                _ => (self.target_lm_q_ptr, self.target_lm_s_ptr, 0),
            };
            self.kernels.hot_vocab_lm_head_topk16(
                stream,
                h_final_slots,
                self.d_act_q.device_ptr(),
                self.d_act_s.device_ptr(),
                lm_q,
                lm_s,
                lm_m,
                self.d_tile_top_vals.device_ptr(),
                self.d_tile_top_ids.device_ptr(),
                self.d_cand_vals.device_ptr(),
                self.d_cand_ids.device_ptr(),
                self.hot_v as i32,
                7,
            )?;
        }

        // 5. Pairwise CandidateSelector (HMMA Split-K=4 sel_hp + 7-CTA parallel prefetch selector!)
        self.kernels.gemv_bf16_b8_hmma_sk4(
            stream,
            h_final_slots,
            self.sel_hp.device_ptr(),
            self.d_sk_part.device_ptr(),
            self.d_sk_done.device_ptr(),
            self.d_h_proj.device_ptr(),
            7,
            256,
            DF_H as i32,
            true,
        )?;
        let descs_ptr = self.d_draft_descs.device_ptr();
        self.kernels.candidate_selector_parallel(
            stream,
            self.d_h_proj.device_ptr(),
            self.sel_pred.device_ptr(),
            self.sel_succ.device_ptr(),
            self.d_cand_vals.device_ptr(),
            self.d_cand_ids.device_ptr(),
            meta_ptr,
            self.d_sel_pair_scores.device_ptr(),
            self.d_sk_done.device_ptr(),
            self.d_draft_tokens.device_ptr(),
            descs_ptr,
            self.d_cum_conf.device_ptr(),
            draft_temp,
            seed,
            7,
        )?;
        Ok(())
    }

    /// Run one DFlash 2 draft step (`B=8`: `[anchor_tok, d1..d7]`) using the captured static PDL
    /// CUDA Graph (or eager). Returns `(draft_tokens [8], descs [8], cum_conf [7])`.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_block(
        &mut self,
        engine: &Qwen4Engine,
        anchor_tok: u32,
        ctx_len: usize,
        blk_pos0: usize,
        draft_temp: f32,
        seed: u64,
        step_id: usize,
    ) -> Result<([u32; DF_B], [LeviathanRowDesc; DF_B], [f32; 7])> {
        let ctx = engine.ctx();
        let stream = engine.stream();
        ctx.make_current()?;

        // Stage only 4 KiB anchor embedding into slot 0 of d_draft_emb (slots 1..7 are fixed mask_emb!)
        engine
            .host_embed()
            .gather_bf16_bytes(&[anchor_tok], self.pinned_anchor_emb.as_mut_slice())?;
        // Clamp query positions strictly `< max_seq_len` (immune to vllm#71874 KV slot corruption!)
        // and pass `valid_ctx_len` in slot 0 separately from absolute RoPE `blk_pos0` in slot 1 (QA-3 D14)!
        let max_pos = engine.config().max_seq_len.saturating_sub(1);
        let safe_valid_ctx = self.valid_ctx_len.min(ctx_len).min(DF_SWA);
        let safe_blk_pos0 = blk_pos0.min(max_pos.saturating_sub(DF_B - 1));
        {
            let m = self.pinned_df_meta.as_mut_slice();
            m[0] = safe_valid_ctx as i32;
            m[1] = safe_blk_pos0 as i32;
            m[2] = anchor_tok as i32;
            m[3] = step_id as i32;
        }
        unsafe {
            self.d_draft_emb
                .copy_from_host_async(stream, self.pinned_anchor_emb.as_slice())?;
            self.d_df_meta
                .copy_from_host_async(stream, self.pinned_df_meta.as_slice())?;
        }

        if self.config.use_cuda_graph {
            if is_greedy_temp(draft_temp) {
                if self.graph_greedy.is_none() {
                    stream.synchronize()?;
                    let g = GuardedStepGraph::capture_plain(ctx, stream, |s| unsafe {
                        self.emit_draft_block(s, 0.0, 0)
                            .map_err(|e| crate::ffi::CudaError::InvalidArgument(format!("{e:#}")))
                    })?;
                    self.graph_greedy = Some(g);
                }
                self.graph_greedy.as_ref().unwrap().launch(stream)?;
            } else {
                let key = (draft_temp.to_bits(), seed);
                let need_recapture = match &self.graph_sampled {
                    Some((tb, sd, _)) => *tb != key.0 || *sd != key.1,
                    None => true,
                };
                if need_recapture {
                    stream.synchronize()?;
                    let g = GuardedStepGraph::capture_plain(ctx, stream, |s| unsafe {
                        self.emit_draft_block(s, draft_temp, seed)
                            .map_err(|e| crate::ffi::CudaError::InvalidArgument(format!("{e:#}")))
                    })?;
                    self.graph_sampled = Some((key.0, key.1, g));
                }
                self.graph_sampled.as_ref().unwrap().2.launch(stream)?;
            }
        } else {
            unsafe {
                self.emit_draft_block(stream, draft_temp, seed)?;
            }
        }

        unsafe {
            self.d_draft_tokens
                .copy_to_host_async(stream, self.pinned_draft_tokens.as_mut_slice())?;
            self.d_cum_conf
                .copy_to_host_async(stream, self.pinned_cum_conf.as_mut_slice())?;
            self.d_draft_descs
                .copy_to_host_async(stream, self.pinned_draft_descs.as_mut_slice())?;
        }
        stream.synchronize()?;

        let mut toks = [0u32; DF_B];
        toks.copy_from_slice(self.pinned_draft_tokens.as_slice());
        let mut descs = [LeviathanRowDesc::leaf(); DF_B];
        let mut conf = [1.0f32; 7];
        conf.copy_from_slice(self.pinned_cum_conf.as_slice());
        descs.copy_from_slice(self.pinned_draft_descs.as_slice());
        Ok((toks, descs, conf))
    }

    /// Inspect raw Top-16 candidate IDs and values from the most recent `draft_block` (for golden parity tests).
    pub fn read_last_top16(&self) -> Result<(Vec<u32>, Vec<f32>)> {
        let mut ids = vec![0u32; 7 * 16];
        let mut vals = vec![0.0f32; 7 * 16];
        self.d_cand_ids.copy_to_host(&mut ids)?;
        self.d_cand_vals.copy_to_host(&mut vals)?;
        Ok((ids, vals))
    }

    /// Per-kernel microsecond breakdown of a single `B=8` DFlash 2 draft round.
    pub fn debug_profile_draft_kernels(&self, engine: &Qwen4Engine) -> Result<()> {
        use crate::context::CudaEvent;
        let ctx = engine.ctx();
        let stream = engine.stream();
        ctx.make_current()?;
        let e0 = CudaEvent::create_timing(ctx)?;
        let e1 = CudaEvent::create_timing(ctx)?;
        let b_i32 = DF_B as i32;
        let meta_ptr = self.d_df_meta.device_ptr();
        let ly = &self.layers[0];
        let kv = &self.kv_rings[0];
        let h_final_slots = self.d_h_final.device_ptr() + (DF_H * 2) as u64;
        let iters = 40;

        let measure = |name: &str, mult: usize, mut f: Box<dyn FnMut() -> Result<()>>| -> Result<f64> {
            for _ in 0..8 {
                f()?;
            }
            stream.synchronize()?;
            e0.record(stream)?;
            for _ in 0..iters {
                f()?;
            }
            e1.record(stream)?;
            e1.synchronize()?;
            let us = (e0.elapsed_ms(&e1)? as f64) * 1000.0 / (iters as f64);
            let tot_ms = us * (mult as f64) / 1000.0;
            println!("  {name:<42} {us:6.1} us x {mult:>2} = {tot_ms:6.3} ms");
            Ok(tot_ms)
        };

        println!("=== DFlash2 B=8 Per-Kernel Breakdown (hot_v={}) ===", self.hot_v);
        let mut sum_ms = 0.0;
        sum_ms += measure("rmsnorm_plain (L0)", 1, Box::new(|| unsafe {
            Ok(self.kernels.rmsnorm_plain(stream, self.d_draft_emb.device_ptr(), ly.in_ln.device_ptr(), self.d_h_norm.device_ptr(), b_i32, DF_EPS)?)
        }))?;
        sum_ms += measure("gemv_bf16_hmma_sk4 (ac/mc 512x2048)", 10, Box::new(|| unsafe {
            Ok(self.kernels.gemv_bf16_b8_hmma_sk4(stream, self.d_h_norm.device_ptr(), ly.ac_proj.device_ptr(), self.d_sk_part.device_ptr(), self.d_sk_done.device_ptr(), self.d_conv_delta.device_ptr(), b_i32, 512, DF_H as i32, false)?)
        }))?;
        sum_ms += measure("grouped_dyn_conv (phase=0)", 10, Box::new(|| unsafe {
            Ok(self.kernels.grouped_dyn_conv(stream, self.d_h_norm.device_ptr(), self.d_conv_delta.device_ptr(), ly.ac_base.device_ptr(), 0, self.d_h_conv.device_ptr(), b_i32, 0, false)?)
        }))?;
        sum_ms += measure("gemv_nvfp4_b8 (qkv 2560x2048)", 5, Box::new(|| unsafe {
            Ok(self.kernels.gemv_nvfp4_b8(stream, self.d_h_conv.device_ptr(), ly.qkv_q.device_ptr(), ly.qkv_s.device_ptr(), ly.qkv_s2, self.d_qkv.device_ptr(), b_i32, 2560, DF_H as i32)?)
        }))?;
        sum_ms += measure("draft_qk_norm_rope", 5, Box::new(|| unsafe {
            Ok(self.kernels.draft_qk_norm_rope(stream, self.d_qkv.device_ptr(), ly.q_norm.device_ptr(), ly.k_norm.device_ptr(), self.d_q_rope.device_ptr(), self.d_k_draft.device_ptr(), self.d_v_draft.device_ptr(), meta_ptr, 0, b_i32, DF_EPS)?)
        }))?;
        sum_ms += measure("causal_swa_attn_hmma (32-split)", 5, Box::new(|| unsafe {
            Ok(self.kernels.causal_swa_attn(stream, self.d_q_rope.device_ptr(), kv.k_ring.device_ptr(), kv.v_ring.device_ptr(), self.d_k_draft.device_ptr(), self.d_v_draft.device_ptr(), self.d_part_o.device_ptr(), self.d_part_m.device_ptr(), self.d_part_l.device_ptr(), self.d_attn_out.device_ptr(), meta_ptr, 0, b_i32, DF_ATTN_SPLITS)?)
        }))?;
        sum_ms += measure("gemv_nvfp4_b8 (o_proj 2048x2048)", 5, Box::new(|| unsafe {
            Ok(self.kernels.gemv_nvfp4_b8(stream, self.d_attn_out.device_ptr(), ly.o_q.device_ptr(), ly.o_s.device_ptr(), ly.o_s2, self.d_h_conv.device_ptr(), b_i32, DF_H as i32, DF_H as i32)?)
        }))?;
        sum_ms += measure("grouped_dyn_conv_resid_rmsnorm", 10, Box::new(|| unsafe {
            Ok(self.kernels.grouped_dyn_conv_resid_rmsnorm(stream, self.d_h_conv.device_ptr(), self.d_conv_delta.device_ptr(), ly.ac_base.device_ptr(), self.d_h.device_ptr(), self.d_h.device_ptr(), ly.post_ln.device_ptr(), self.d_h_norm.device_ptr(), b_i32, DF_EPS)?)
        }))?;
        sum_ms += measure("swiglu_nvfp4_b8 (6144x2048)", 5, Box::new(|| unsafe {
            Ok(self.kernels.swiglu_nvfp4_b8(stream, self.d_h_conv.device_ptr(), ly.gate_q.device_ptr(), ly.gate_s.device_ptr(), ly.gate_s2, ly.up_q.device_ptr(), ly.up_s.device_ptr(), ly.up_s2, self.d_mlp_mid.device_ptr(), b_i32, DF_I as i32)?)
        }))?;
        sum_ms += measure("gemv_nvfp4_b8 (down 2048x6144)", 5, Box::new(|| unsafe {
            Ok(self.kernels.gemv_nvfp4_b8(stream, self.d_mlp_mid.device_ptr(), ly.down_q.device_ptr(), ly.down_s.device_ptr(), ly.down_s2, self.d_h_conv.device_ptr(), b_i32, DF_H as i32, DF_I as i32)?)
        }))?;
        if let (Some(ref q), Some(ref s), Some(ref s2), Some(ref m)) = (
            &self.hot_lm_q,
            &self.hot_lm_s,
            &self.hot_lm_s2,
            &self.hot_id_map,
        ) {
            sum_ms += measure("hot_vocab_nvfp4_topk16 (128r/CTA)", 1, Box::new(|| unsafe {
                Ok(self.kernels.hot_vocab_nvfp4_topk16(stream, h_final_slots, q.device_ptr(), s.device_ptr(), s2.device_ptr(), m.device_ptr(), self.d_tile_top_vals.device_ptr(), self.d_tile_top_ids.device_ptr(), self.d_cand_vals.device_ptr(), self.d_cand_ids.device_ptr(), self.hot_v as i32, 7)?)
            }))?;
        } else {
            let (lm_q, lm_s, lm_m) = match (&self.hot_lm_q, &self.hot_lm_s, &self.hot_id_map) {
                (Some(q), Some(s), Some(m)) => (q.device_ptr(), s.device_ptr(), m.device_ptr()),
                _ => (self.target_lm_q_ptr, self.target_lm_s_ptr, 0),
            };
            sum_ms += measure("hot_vocab_mxfp8_topk16 (QMMA.SF!)", 1, Box::new(move || unsafe {
                Ok(self.kernels.hot_vocab_lm_head_topk16(stream, h_final_slots, self.d_act_q.device_ptr(), self.d_act_s.device_ptr(), lm_q, lm_s, lm_m, self.d_tile_top_vals.device_ptr(), self.d_tile_top_ids.device_ptr(), self.d_cand_vals.device_ptr(), self.d_cand_ids.device_ptr(), self.hot_v as i32, 7)?)
            }))?;
        }
        sum_ms += measure("gemv_bf16_hmma_sk4 (sel_hp 256x2048)", 1, Box::new(|| unsafe {
            Ok(self.kernels.gemv_bf16_b8_hmma_sk4(stream, h_final_slots, self.sel_hp.device_ptr(), self.d_sk_part.device_ptr(), self.d_sk_done.device_ptr(), self.d_h_proj.device_ptr(), 7, 256, DF_H as i32, true)?)
        }))?;
        sum_ms += measure("candidate_selector_parallel (7 CTA)", 1, Box::new(|| unsafe {
            Ok(self.kernels.candidate_selector_parallel(stream, self.d_h_proj.device_ptr(), self.sel_pred.device_ptr(), self.sel_succ.device_ptr(), self.d_cand_vals.device_ptr(), self.d_cand_ids.device_ptr(), meta_ptr, self.d_sel_pair_scores.device_ptr(), self.d_sk_done.device_ptr(), self.d_draft_tokens.device_ptr(), self.d_draft_descs.device_ptr(), self.d_cum_conf.device_ptr(), 0.0, 0, 7)?)
        }))?;
        println!("  TOTAL SUM (warm-L2 projection): {sum_ms:.3} ms");
        Ok(())
    }

    /// Prefill `prompt` on `engine` AND populate this DFlash 2 drafter's SWA-2048 context KV cache
    /// with the last `min(prompt.len(), 2048)` tokens directly on GPU!
    /// Returns the first generated token (greedy if `scfg.temperature <= 0`, else sampled).
    pub fn prefill_and_prime(
        &mut self,
        engine: &mut Qwen4Engine,
        prompt: &[u32],
        chunk_size: usize,
    ) -> Result<u32> {
        ensure!(!prompt.is_empty(), "prompt cannot be empty");
        engine.reset_sequence()?;
        self.reset();
        self.update_hot_vocab_for_prompt(engine.stream(), prompt)?;
        self.seed_copy_history(prompt);

        let prompt_len = prompt.len();
        let swa_floor = prompt_len.saturating_sub(DF_SWA);
        let (first_tok, _rep) = engine.prefill_tokens_with_taps(
            prompt,
            chunk_size.min(DF_SWA),
            |stream, taps_ptr, c_start, c_len| {
                let c_end = c_start + c_len;
                if c_end > swa_floor {
                    let skip = swa_floor.saturating_sub(c_start);
                    let take = c_len - skip;
                    let ptr = taps_ptr + (skip * 10_240 * 2) as u64;
                    self.append_context_taps(stream, ptr, c_start + skip, take)?;
                }
                Ok(())
            },
        )?;
        Ok(first_tok)
    }

    /// Generate `max_new_tokens` using `RadixArk/Qwen4-35B-A3B-Dflash2` speculative decoding
    /// (`W=8` greedy or adaptive/fixed `W in {4, 6, 8}` exact `0.0000`-TVD GPU `BlockVerify`!).
    /// Assumes `prefill_and_prime` has ALREADY been run and `first_tok` is the first generated token!
    pub fn generate_from_primed(
        &mut self,
        engine: &mut Qwen4Engine,
        first_tok: u32,
        max_new_tokens: usize,
        scfg: Option<SampleControlBlock>,
        stop_eos: bool,
    ) -> Result<Qwen4SpecGenReport> {
        ensure!(max_new_tokens >= 1, "max_new_tokens must be >= 1");
        let sampled = scfg.map_or(false, |c| !is_greedy_temp(c.temperature));
        let draft_temp = if sampled {
            (scfg.unwrap().temperature * self.config.draft_temp_ratio).max(0.05)
        } else {
            0.0
        };
        let base_seed = scfg.map_or(0u64, |c| c.seed);

        let mut out_tokens = Vec::with_capacity(max_new_tokens);
        out_tokens.push(first_tok);
        let mut cur_tok = first_tok;
        if self.config.auto_copy_spec {
            self.push_copy_token(first_tok);
        }
        self.patch_hot_vocab_tokens(engine.stream(), &[first_tok])?;

        let t_wall = Instant::now();
        let mut verify_ms = 0.0f64;
        let mut draft_ms = 0.0f64;
        let mut commit_ms = 0.0f64;
        let mut rounds = 0usize;
        let mut total_accepted_in_rounds = 0usize;
        let mut copy_cooldown = 0usize;

        const EOS_ID: u32 = 248_044;
        const IM_END_ID: u32 = 248_046;

        while out_tokens.len() < max_new_tokens {
            if stop_eos && (cur_tok == EOS_ID || cur_tok == IM_END_ID) {
                break;
            }
            let remaining = max_new_tokens - out_tokens.len();
            let ctx_pos = engine.cur_pos();
            let max_rem_seq = engine.config().max_seq_len.saturating_sub(ctx_pos);
            if max_rem_seq == 0 {
                break;
            }
            if max_rem_seq == 1 || remaining == 1 {
                // Final available context position or final requested output token: emit one exact W=1 token before stopping.
                let next_tok = if sampled {
                    let c = scfg.unwrap();
                    let s = derive_domain_seed(base_seed, RNG_DOMAIN_TARGET_VERIFY, rounds as u64);
                    engine.decode_step_sampled(cur_tok, c.temperature, c.top_p, s)?
                } else {
                    engine.decode_step_greedy(cur_tok)?
                };
                let taps_ptr = engine.dflash_taps_ptr();
                self.append_context_taps_graphed(engine.ctx(), engine.stream(), taps_ptr, ctx_pos, 1)?;
                out_tokens.push(next_tok);
                if self.config.auto_copy_spec {
                    self.push_copy_token(next_tok);
                }
                self.patch_hot_vocab_tokens(engine.stream(), &[next_tok])?;
                rounds += 1;
                total_accepted_in_rounds += 1;
                break;
            }

            // 1. Auto Copy-Spec (zero-GPU-cost prompt/history lookup) OR DFlash 2 Draft B=8!
            let mut cand_toks = [0u32; 16];
            let mut cand_descs = [LeviathanRowDesc::leaf(); 16];
            let mut used_copy_spec = false;
            let w: usize;

            let td0 = Instant::now();
            // Cap verification width by both remaining KV capacity and remaining output token budget
            // so neither target nor drafter KV ever advances past `max_new_tokens`!
            let max_budget = max_rem_seq.min(remaining);
            let max_copy_w = 16usize.min(max_budget);
            let copy_hit = if self.config.auto_copy_spec && copy_cooldown == 0 {
                self.lookup_copy_spec(cur_tok, max_copy_w, &mut cand_toks)
            } else {
                None
            };

            if let Some((cw, _is8)) = copy_hit {
                used_copy_spec = true;
                w = cw;
                if sampled {
                    // Mathematically exact 0.0000-TVD one-hot Leviathan proposal (`q(tok) = 1.0`)!
                    for j in 0..(w - 1) {
                        let c = cand_toks[j + 1];
                        let mut d = LeviathanRowDesc::leaf();
                        d.num_children = 1;
                        d.n_q = 1;
                        d.child_tok[0] = c;
                        d.child_q[0] = 1.0;
                        d.q_ids[0] = c;
                        d.q_probs[0] = 1.0;
                        cand_descs[j] = d;
                    }
                    cand_descs[w - 1] = LeviathanRowDesc::leaf();
                }
            } else {
                if copy_cooldown > 0 {
                    copy_cooldown -= 1;
                }
                let draft_base_seed =
                    derive_domain_seed(base_seed, RNG_DOMAIN_DRAFT_PROPOSAL, 0);
                let (draft_toks, descs, cum_conf) = self.draft_block(
                    engine,
                    cur_tok,
                    ctx_pos,
                    ctx_pos,
                    draft_temp,
                    draft_base_seed,
                    rounds,
                )?;
                cand_toks[..DF_B].copy_from_slice(&draft_toks);
                cand_descs[..DF_B].copy_from_slice(&descs);
                let mut dw = DF_B;
                // Keep sampled verification width unconditional (exact 0.0000-TVD BlockVerify);
                // apply cum_conf-gated adaptive width only in deterministic greedy mode!
                if !sampled && self.config.adaptive_width {
                    if cum_conf[3] < 0.12 {
                        dw = 4;
                    } else if cum_conf[5] < 0.06 {
                        dw = 6;
                    }
                    cand_descs[dw - 1] = LeviathanRowDesc::leaf();
                }
                if dw > max_budget {
                    dw = max_budget;
                    cand_descs[dw - 1] = LeviathanRowDesc::leaf();
                }
                w = dw;
            }
            draft_ms += td0.elapsed().as_secs_f64() * 1000.0;

            // 2. Target Verify (graphed PDL W=4/6/8/16!)
            let tv0 = Instant::now();
            let (n_acc, next_tok) = if sampled {
                let mut vcfg = scfg.unwrap();
                vcfg.seed = derive_domain_seed(base_seed, RNG_DOMAIN_TARGET_VERIFY, rounds as u64);
                engine.verify_tokens_block_verify(&cand_toks[..w], &cand_descs[..w], vcfg)?
            } else {
                let target_argmax = engine.verify_tokens_greedy(&cand_toks[..w])?;
                let mut acc = 1usize;
                let mut nxt = target_argmax[0];
                for j in 0..(w - 1) {
                    if target_argmax[j] == cand_toks[j + 1] {
                        acc += 1;
                        nxt = target_argmax[j + 1];
                    } else {
                        nxt = target_argmax[j];
                        break;
                    }
                }
                (acc, nxt)
            };
            verify_ms += tv0.elapsed().as_secs_f64() * 1000.0;
            if used_copy_spec && n_acc < 4 {
                copy_cooldown = 4;
            }

            // 3. Determine exact accepted prefix (respecting `stop_eos` & `max_new_tokens`)
            //    BEFORE appending taps or advancing target state!
            let mut stopped = false;
            let mut emitted_round = [0u32; 17];
            let mut n_emit = 0usize;
            for &dt in &cand_toks[1..n_acc] {
                if out_tokens.len() < max_new_tokens {
                    out_tokens.push(dt);
                    emitted_round[n_emit] = dt;
                    n_emit += 1;
                    if stop_eos && (dt == EOS_ID || dt == IM_END_ID) {
                        stopped = true;
                        break;
                    }
                }
            }
            if !stopped && out_tokens.len() < max_new_tokens {
                out_tokens.push(next_tok);
                emitted_round[n_emit] = next_tok;
                n_emit += 1;
            }
            let commit_acc = n_emit.max(1).min(n_acc);

            // 4. Lazy Commit on Target + Graphed Append Accepted Context Taps on DFlash2!
            let tc0 = Instant::now();
            let taps_ptr = engine.dflash_taps_ptr();
            if commit_acc <= DF_B {
                self.append_context_taps_graphed(engine.ctx(), engine.stream(), taps_ptr, ctx_pos, commit_acc)?;
            } else {
                // Split W=16 acceptance (`commit_acc in 9..=16`) into two graphed chunks so DFlash2 KV stays exact!
                self.append_context_taps_graphed(engine.ctx(), engine.stream(), taps_ptr, ctx_pos, DF_B)?;
                let taps_ptr2 = taps_ptr + (DF_B * 10_240 * 2) as u64;
                self.append_context_taps_graphed(
                    engine.ctx(),
                    engine.stream(),
                    taps_ptr2,
                    ctx_pos + DF_B,
                    commit_acc - DF_B,
                )?;
            }
            engine.commit_verify_accepted(commit_acc)?;
            commit_ms += tc0.elapsed().as_secs_f64() * 1000.0;

            rounds += 1;
            total_accepted_in_rounds += commit_acc;

            if self.config.auto_copy_spec {
                for &t in &emitted_round[..n_emit] {
                    self.push_copy_token(t);
                }
            }
            self.patch_hot_vocab_tokens(engine.stream(), &emitted_round[..n_emit])?;
            cur_tok = emitted_round[n_emit - 1];
            if stopped || out_tokens.len() >= max_new_tokens {
                break;
            }
        }

        let wall_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
        let gen_in_rounds = out_tokens.len().saturating_sub(1);
        let mean_al = if rounds > 0 {
            total_accepted_in_rounds as f64 / rounds as f64
        } else {
            1.0
        };
        let tok_per_s = if wall_ms > 0.0 {
            gen_in_rounds as f64 / (wall_ms / 1000.0)
        } else {
            0.0
        };
        Ok(Qwen4SpecGenReport {
            tokens: out_tokens,
            rounds,
            mean_al,
            wall_ms,
            verify_ms,
            draft_ms,
            commit_ms,
            tok_per_s,
        })
    }
}

/// Build the `V_hot` Hot-Vocab token ID table:
///   `[protected prefix: 276 Qwen4 control tokens ∪ prompt tokens ∪ frequent BPE ranks]`
///   followed by `[replaceable 512-slot rolling tail (strictly non-control tokens)]`.
/// Always deterministic and strictly deduplicated (`hot_ids.len() == v_hot`), ensuring the
/// 512-slot rolling OOV supplement can NEVER evict EOS/IM_END or any control token!
fn build_hot_vocab_ids(v_hot: usize, prompt_tokens: &[u32]) -> Vec<u32> {
    let mut seen = HashSet::with_capacity(v_hot * 2);
    let mut ids = Vec::with_capacity(v_hot);

    // 1. All 276 Qwen4 control tokens (248044..248320) — permanently protected in prefix!
    for t in DF_CTRL_START..(DF_VOCAB as u32) {
        if ids.len() < v_hot && seen.insert(t) {
            ids.push(t);
        }
    }
    // 2. Unique session prompt tokens
    for &t in prompt_tokens {
        if (t as usize) < DF_VOCAB && ids.len() < v_hot && seen.insert(t) {
            ids.push(t);
        }
    }
    // 3. Most-frequent Qwen4 BPE ranks (tiktoken rank 0, 1, 2, ...)
    for t in 0..(DF_VOCAB as u32) {
        if ids.len() >= v_hot {
            break;
        }
        if seen.insert(t) {
            ids.push(t);
        }
    }
    // Partition into protected prefix [0..v_hot-512) (all control tokens + top hot tokens)
    // and replaceable tail [v_hot-512..v_hot) (strictly non-control high-rank BPE tokens).
    if v_hot > 512 {
        let split = v_hot - 512;
        ids[..split].sort_unstable();
        ids[split..].sort_unstable();
    } else {
        ids.sort_unstable();
    }
    ids
}

/// Helper to silence unused import lint when `bail!` isn't triggered directly.
#[allow(dead_code)]
fn _check_bail() -> Result<()> {
    if false {
        bail!("unreachable");
    }
    Ok(())
}
