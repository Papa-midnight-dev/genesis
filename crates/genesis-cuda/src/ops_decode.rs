use crate::context::{CudaContext, CudaFunction, CudaModule, CudaStream};
use crate::cubins;
use crate::ffi::CudaResult;
use std::ffi::c_void;

/// Unified Token-Slot Batch Descriptor (must match `decode_fast.cu` byte-for-byte).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct TokenSlotDesc {
    pub token_id: u32,
    pub position: i32,
    pub anc1: i32,
    pub anc2: i32,
    pub anc3: i32,
    pub stream_id: i32,
    pub parent_slot: i32,
    pub pass: i32,
}

/// Device-Resident Step Control Block (must match `decode_fast.cu` byte-for-byte).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct StepControlBlock {
    pub active: i32,
    pub seq_len: i32,
    pub batch_w: i32,
    pub eos_token_id: u32,
    pub last_token_id: u32,
    pub steps_done: i32,
    pub max_steps: i32,
    pub ring_cap: i32,
    pub cond_handle: u64,
}

pub struct DecodeFastKernels {
    _mod_decode: CudaModule,
    _mod_splitk: CudaModule,
    _mod_fused: CudaModule,
    _mod_batch: CudaModule,
    gemv_nvfp4_f32_fn: CudaFunction,
    gemv_nvfp4_bf16_fn: CudaFunction,
    gemv_mxfp8_bf16_fn: CudaFunction,
    gemv_mxfp8_f32_fn: CudaFunction,
    fused_attn_proj_mxfp8_fn: CudaFunction,
    gpu_group_routes_fn: CudaFunction,
    union_nvfp4_w13_fn: CudaFunction,
    dec1_nvfp4_w2_fn: CudaFunction,
    union_nvfp4_w2_fn: CudaFunction,
    union_mxfp8_w13_fn: CudaFunction,
    dec1_mxfp8_w2_fn: CudaFunction,
    union_mxfp8_w2_fn: CudaFunction,
    guard_eval_fn: CudaFunction,
    unpack_slots_fn: CudaFunction,
    sconv4_commit_ctrl_fn: CudaFunction,
    argmax_s1_fn: CudaFunction,
    argmax_s2_fn: CudaFunction,
    // Split-K FlashDecoding & ctrl-driven KV append
    kv_append_global_ctrl_fn: CudaFunction,
    kv_append_swa_ctrl_fn: CudaFunction,
    splitk_global_fn: CudaFunction,
    splitk_swa_fn: CudaFunction,
    qpack_global_fn: CudaFunction,
    qpack_swa_fn: CudaFunction,
    qpack_tree_global_fn: CudaFunction,
    qpack_tree_swa_fn: CudaFunction,
    splitk_reduce_fn: CudaFunction,
    short_global_fn: CudaFunction,
    short_global_wbatch_fn: CudaFunction,
    short_swa_fn: CudaFunction,
    short_swa_wbatch_fn: CudaFunction,
    short_fused_global_fn: CudaFunction,
    short_fused_swa_fn: CudaFunction,
    tree_global_fn: CudaFunction,
    tree_swa_fn: CudaFunction,
    kv_compact_tree_fn: CudaFunction,
    // Exact-FP32 Per-Row FP8, Fast BF16 GEMV, Multi-SM Router & MessageGate
    gemv_rowfp8_bf16_fn: CudaFunction,
    gemv_rowfp8_f32_fn: CudaFunction,
    fused_attn_proj_rowfp8_fn: CudaFunction,
    gemv_bf16_bf16_fn: CudaFunction,
    gemv_bf16_f32_fn: CudaFunction,
    router_select_fn: CudaFunction,
    mg_norm_concat_fn: CudaFunction,
    mg_down_multi_fn: CudaFunction,
    mg_apply_multi_fn: CudaFunction,
    // Mega-fused Phase 2 W=1/W=16 kernels (decode_fused.cu)
    fused_attn_res_rmsnorm_fn: CudaFunction,
    fused_attn_res_rmsnorm_q1_288_fn: CudaFunction,
    fused_cross_pass_and_attn_res_fn: CudaFunction,
    rmsnorm_multi_576_fn: CudaFunction,
    fused_qkvr_kv_append_fn: CudaFunction,
    fused_sconv4_resid_fn: CudaFunction,
    dec1_nvfp4_w13_direct_fn: CudaFunction,
    dec1_nvfp4_w2_flat_fn: CudaFunction,
    dec1_mxfp8_w13_direct_fn: CudaFunction,
    dec1_mxfp8_w2_flat_fn: CudaFunction,
    gemv_rowfp8_h2_w1_bf16_fn: CudaFunction,
    gemv_rowfp8_h2_w1_f32_fn: CudaFunction,
    gemv_nvfp4_h2_w1_f32_fn: CudaFunction,
    fused_attn_proj_rowfp8_h2_w1_fn: CudaFunction,
    router_matvec_w1_fn: CudaFunction,
    fused_router_w1_fn: CudaFunction,
    mg_norm_concat_576_fn: CudaFunction,
    mg_down_rowfp8_fn: CudaFunction,
    mg_apply_rowfp8_fn: CudaFunction,
    pass_reset_copy_3x_fn: CudaFunction,
    // Phase 2.5/5A High-BW Batch Decode kernels (decode_batch.cu, W = 2..32!)
    batch_attn_proj_rowfp8_w8_fn: CudaFunction,
    batch_attn_proj_rowfp8_w16_fn: CudaFunction,
    batch_attn_proj_rowfp8_w32_fn: CudaFunction,
    batch_wo_rowfp8_w8_sconv_fn: CudaFunction,
    batch_wo_rowfp8_w16_sconv_fn: CudaFunction,
    batch_wo_rowfp8_bf16_w16_fn: CudaFunction,
    batch_wo_rowfp8_bf16_w32_fn: CudaFunction,
    batch_lm_head_rowfp8_w8_fn: CudaFunction,
    batch_lm_head_rowfp8_w16_fn: CudaFunction,
    batch_lm_head_rowfp8_w32_fn: CudaFunction,
    batch_lm_head_nvfp4_w8_fn: CudaFunction,
    batch_lm_head_nvfp4_w16_fn: CudaFunction,
    batch_lm_head_nvfp4_w32_fn: CudaFunction,
    batch_lm_head_nvfp4_w64_fn: CudaFunction,
    batch_lm_head_rowfp8_sample_w8_fn: CudaFunction,
    batch_lm_head_rowfp8_sample_w16_fn: CudaFunction,
    batch_lm_head_rowfp8_sample_w32_fn: CudaFunction,
    batch_lm_head_nvfp4_sample_w8_fn: CudaFunction,
    batch_lm_head_nvfp4_sample_w16_fn: CudaFunction,
    batch_lm_head_nvfp4_sample_w32_fn: CudaFunction,
    batch_lm_head_rowfp8_argmax_w8_fn: CudaFunction,
    batch_lm_head_rowfp8_argmax_w16_fn: CudaFunction,
    batch_lm_head_rowfp8_argmax_w32_fn: CudaFunction,
    batch_lm_head_rowfp8_argmax_w64_fn: CudaFunction,
    batch_lm_head_rowfp8_argmax_w128_fn: CudaFunction,
    batch_lm_head_nvfp4_argmax_w8_fn: CudaFunction,
    batch_lm_head_nvfp4_argmax_w16_fn: CudaFunction,
    batch_lm_head_nvfp4_argmax_w32_fn: CudaFunction,
    batch_lm_head_nvfp4_argmax_w64_fn: CudaFunction,
    argmax_vreduce_fn: CudaFunction,
    batch_router_matvec_w8_fn: CudaFunction,
    batch_router_matvec_w16_fn: CudaFunction,
    batch_router_matvec_w32_fn: CudaFunction,
    batch_router_topk8_group_fn: CudaFunction,
    batch_union_nvfp4_w13_w8_fn: CudaFunction,
    batch_union_nvfp4_w13_w16_fn: CudaFunction,
    batch_union_nvfp4_w13_w32_fn: CudaFunction,
    batch_union_nvfp4_w2_w8_fn: CudaFunction,
    batch_union_nvfp4_w2_w16_fn: CudaFunction,
    batch_union_nvfp4_w2_w32_fn: CudaFunction,
    batch_union_mxfp8_w13_w8_fn: CudaFunction,
    batch_union_mxfp8_w13_w16_fn: CudaFunction,
    batch_union_mxfp8_w13_w32_fn: CudaFunction,
    batch_union_mxfp8_w2_w8_fn: CudaFunction,
    batch_union_mxfp8_w2_w16_fn: CudaFunction,
    batch_union_mxfp8_w2_w32_fn: CudaFunction,
    batch_moe_scatter_sconv_commit_fn: CudaFunction,
    batch_mg_down_w8_fn: CudaFunction,
    batch_mg_down_w16_fn: CudaFunction,
    batch_mg_down_w32_fn: CudaFunction,
    batch_mg_apply_w8_fn: CudaFunction,
    batch_mg_apply_w16_fn: CudaFunction,
    batch_mg_apply_w32_fn: CudaFunction,
    build_moe_sketch_u128_fn: CudaFunction,
}

impl DecodeFastKernels {
    pub fn load(ctx: &CudaContext) -> CudaResult<Self> {
        let mod_decode = ctx.load_module(cubins::DECODE_FAST_CUBIN)?;
        let mod_splitk = ctx.load_module(cubins::ATTENTION_SPLITK_CUBIN)?;
        let mod_fused = ctx.load_module(cubins::DECODE_FUSED_CUBIN)?;
        let mod_batch = ctx.load_module(cubins::DECODE_BATCH_CUBIN)?;
        Ok(Self {
            gemv_nvfp4_f32_fn: mod_decode.function("gemv_nvfp4_4bit_fast_f32_kernel")?,
            gemv_nvfp4_bf16_fn: mod_decode.function("gemv_nvfp4_4bit_fast_bf16_kernel")?,
            gemv_mxfp8_bf16_fn: mod_decode.function("gemv_mxfp8_fast_to_bf16_kernel")?,
            gemv_mxfp8_f32_fn: mod_decode.function("gemv_mxfp8_fast_to_f32_kernel")?,
            fused_attn_proj_mxfp8_fn: mod_decode.function("fused_attn_proj_mxfp8_kernel")?,
            gpu_group_routes_fn: mod_decode.function("moe_gpu_group_routes_small_w_kernel")?,
            union_nvfp4_w13_fn: mod_decode.function("moe_union_nvfp4_4bit_w13_swiglu_kernel")?,
            dec1_nvfp4_w2_fn: mod_decode.function("moe_decode1_nvfp4_4bit_w2_fast_kernel")?,
            union_nvfp4_w2_fn: mod_decode.function("moe_union_nvfp4_4bit_w2_fast_kernel")?,
            union_mxfp8_w13_fn: mod_decode.function("moe_union_mxfp8_w13_swiglu_kernel")?,
            dec1_mxfp8_w2_fn: mod_decode.function("moe_decode1_mxfp8_w2_fast_kernel")?,
            union_mxfp8_w2_fn: mod_decode.function("moe_union_mxfp8_w2_fast_kernel")?,
            guard_eval_fn: mod_decode.function("step_guard_eval_kernel")?,
            unpack_slots_fn: mod_decode.function("step_unpack_slots_kernel")?,
            sconv4_commit_ctrl_fn: mod_decode.function("sconv4_commit_linear_ctrl_kernel")?,
            argmax_s1_fn: mod_decode.function("argmax_stage1_kernel")?,
            argmax_s2_fn: mod_decode.function("argmax_stage2_advance_ctrl_kernel")?,
            kv_append_global_ctrl_fn: mod_splitk.function("kv_append_global_fp8_ctrl_kernel")?,
            kv_append_swa_ctrl_fn: mod_splitk.function("kv_append_swa_fp8_ctrl_kernel")?,
            splitk_global_fn: mod_splitk.function("flash_decode_splitk_global_fp8_kernel")?,
            splitk_swa_fn: mod_splitk.function("flash_decode_splitk_swa_fp8_kernel")?,
            qpack_global_fn: mod_splitk.function("flash_decode_qpack_global_fp8_kernel")?,
            qpack_swa_fn: mod_splitk.function("flash_decode_qpack_swa_fp8_kernel")?,
            qpack_tree_global_fn: mod_splitk.function("flash_decode_qpack_tree_global_fp8_kernel")?,
            qpack_tree_swa_fn: mod_splitk.function("flash_decode_qpack_tree_swa_fp8_kernel")?,
            splitk_reduce_fn: mod_splitk.function("flash_decode_splitk_reduce_kernel")?,
            short_global_fn: mod_splitk.function("flash_decode_short_global_fp8_kernel")?,
            short_global_wbatch_fn: mod_splitk.function("flash_decode_short_global_fp8_wbatch_kernel")?,
            short_swa_fn: mod_splitk.function("flash_decode_short_swa_fp8_kernel")?,
            short_swa_wbatch_fn: mod_splitk.function("flash_decode_short_swa_fp8_wbatch_kernel")?,
            short_fused_global_fn: mod_splitk.function("flash_decode_short_fused_qkvr_global_fp8_kernel")?,
            short_fused_swa_fn: mod_splitk.function("flash_decode_short_fused_qkvr_swa_fp8_kernel")?,
            tree_global_fn: mod_splitk.function("flash_decode_tree_global_fp8_kernel")?,
            tree_swa_fn: mod_splitk.function("flash_decode_tree_swa_fp8_kernel")?,
            kv_compact_tree_fn: mod_splitk.function("kv_compact_tree_kernel")?,
            gemv_rowfp8_bf16_fn: mod_decode.function("gemv_rowfp8_fast_to_bf16_kernel")?,
            gemv_rowfp8_f32_fn: mod_decode.function("gemv_rowfp8_fast_to_f32_kernel")?,
            fused_attn_proj_rowfp8_fn: mod_decode.function("fused_attn_proj_rowfp8_kernel")?,
            gemv_bf16_bf16_fn: mod_decode.function("gemv_bf16_fast_to_bf16_kernel")?,
            gemv_bf16_f32_fn: mod_decode.function("gemv_bf16_fast_to_f32_kernel")?,
            router_select_fn: mod_decode.function("moe_router_topk8_select_kernel")?,
            mg_norm_concat_fn: mod_decode.function("message_gate_norm_concat_fast_kernel")?,
            mg_down_multi_fn: mod_decode.function("message_gate_down_multi_fast_kernel")?,
            mg_apply_multi_fn: mod_decode.function("message_gate_apply_multi_fast_kernel")?,
            fused_attn_res_rmsnorm_fn: mod_fused.function("fused_attn_res_rmsnorm_kernel")?,
            fused_attn_res_rmsnorm_q1_288_fn: mod_fused.function("fused_attn_res_rmsnorm_q1_288_kernel")?,
            fused_cross_pass_and_attn_res_fn: mod_fused.function("fused_cross_pass_and_attn_res_kernel")?,
            rmsnorm_multi_576_fn: mod_fused.function("rmsnorm_multi_576_f32_to_bf16_kernel")?,
            fused_qkvr_kv_append_fn: mod_fused.function("fused_qkvr_sconv_clip_kv_append_kernel")?,
            fused_sconv4_resid_fn: mod_fused.function("fused_sconv4_resid_boundary_kernel")?,
            dec1_nvfp4_w13_direct_fn: mod_fused.function("moe_decode1_nvfp4_4bit_w13_direct_kernel")?,
            dec1_nvfp4_w2_flat_fn: mod_fused.function("moe_decode1_nvfp4_4bit_w2_flat_kernel")?,
            dec1_mxfp8_w13_direct_fn: mod_fused.function("moe_decode1_mxfp8_w13_direct_kernel")?,
            dec1_mxfp8_w2_flat_fn: mod_fused.function("moe_decode1_mxfp8_w2_flat_kernel")?,
            gemv_rowfp8_h2_w1_bf16_fn: mod_fused.function("gemv_rowfp8_h2_w1_bf16_kernel")?,
            gemv_rowfp8_h2_w1_f32_fn: mod_fused.function("gemv_rowfp8_h2_w1_f32_kernel")?,
            gemv_nvfp4_h2_w1_f32_fn: mod_fused.function("gemv_nvfp4_h2_w1_f32_kernel")?,
            fused_attn_proj_rowfp8_h2_w1_fn: mod_fused.function("fused_attn_proj_rowfp8_h2_w1_kernel")?,
            router_matvec_w1_fn: mod_fused.function("moe_router_matvec_w1_kernel")?,
            fused_router_w1_fn: mod_fused.function("fused_router_topk8_w1_kernel")?,
            mg_norm_concat_576_fn: mod_fused.function("message_gate_norm_concat_576_kernel")?,
            mg_down_rowfp8_fn: mod_fused.function("message_gate_down_rowfp8_multi_kernel")?,
            mg_apply_rowfp8_fn: mod_fused.function("message_gate_apply_rowfp8_multi_kernel")?,
            pass_reset_copy_3x_fn: mod_fused.function("pass_reset_copy_3x_kernel")?,
            batch_attn_proj_rowfp8_w8_fn: mod_batch.function("fused_attn_proj_rowfp8_h2_w8_kernel")?,
            batch_attn_proj_rowfp8_w16_fn: mod_batch.function("fused_attn_proj_rowfp8_h2_w16_kernel")?,
            batch_attn_proj_rowfp8_w32_fn: mod_batch.function("fused_attn_proj_rowfp8_h2_w32_kernel")?,
            batch_wo_rowfp8_w8_sconv_fn: mod_batch.function("wo_rowfp8_h2_w8_sconv_resid_kernel")?,
            batch_wo_rowfp8_w16_sconv_fn: mod_batch.function("wo_rowfp8_h2_w16_sconv_resid_kernel")?,
            batch_wo_rowfp8_bf16_w16_fn: mod_batch.function("wo_rowfp8_h2_bf16_w16_kernel")?,
            batch_wo_rowfp8_bf16_w32_fn: mod_batch.function("wo_rowfp8_h2_bf16_w32_kernel")?,
            batch_lm_head_rowfp8_w8_fn: mod_batch.function("lm_head_rowfp8_h2_w8_kernel")?,
            batch_lm_head_rowfp8_w16_fn: mod_batch.function("lm_head_rowfp8_h2_w16_kernel")?,
            batch_lm_head_rowfp8_w32_fn: mod_batch.function("lm_head_rowfp8_h2_w32_kernel")?,
            batch_lm_head_nvfp4_w8_fn: mod_batch.function("lm_head_nvfp4_h2_w8_kernel")?,
            batch_lm_head_nvfp4_w16_fn: mod_batch.function("lm_head_nvfp4_h2_w16_kernel")?,
            batch_lm_head_nvfp4_w32_fn: mod_batch.function("lm_head_nvfp4_h2_w32_kernel")?,
            batch_lm_head_nvfp4_w64_fn: mod_batch.function("lm_head_nvfp4_h2_w64_kernel")?,
            batch_lm_head_rowfp8_sample_w8_fn: mod_batch.function("lm_head_rowfp8_sample_w8_kernel")?,
            batch_lm_head_rowfp8_sample_w16_fn: mod_batch.function("lm_head_rowfp8_sample_w16_kernel")?,
            batch_lm_head_rowfp8_sample_w32_fn: mod_batch.function("lm_head_rowfp8_sample_w32_kernel")?,
            batch_lm_head_nvfp4_sample_w8_fn: mod_batch.function("lm_head_nvfp4_sample_w8_kernel")?,
            batch_lm_head_nvfp4_sample_w16_fn: mod_batch.function("lm_head_nvfp4_sample_w16_kernel")?,
            batch_lm_head_nvfp4_sample_w32_fn: mod_batch.function("lm_head_nvfp4_sample_w32_kernel")?,
            batch_lm_head_rowfp8_argmax_w8_fn: mod_batch.function("lm_head_rowfp8_argmax_w8_kernel")?,
            batch_lm_head_rowfp8_argmax_w16_fn: mod_batch.function("lm_head_rowfp8_argmax_w16_kernel")?,
            batch_lm_head_rowfp8_argmax_w32_fn: mod_batch.function("lm_head_rowfp8_argmax_w32_kernel")?,
            batch_lm_head_rowfp8_argmax_w64_fn: mod_batch.function("lm_head_rowfp8_argmax_w64_kernel")?,
            batch_lm_head_rowfp8_argmax_w128_fn: mod_batch.function("lm_head_rowfp8_argmax_w128_kernel")?,
            batch_lm_head_nvfp4_argmax_w8_fn: mod_batch.function("lm_head_nvfp4_argmax_w8_kernel")?,
            batch_lm_head_nvfp4_argmax_w16_fn: mod_batch.function("lm_head_nvfp4_argmax_w16_kernel")?,
            batch_lm_head_nvfp4_argmax_w32_fn: mod_batch.function("lm_head_nvfp4_argmax_w32_kernel")?,
            batch_lm_head_nvfp4_argmax_w64_fn: mod_batch.function("lm_head_nvfp4_argmax_w64_kernel")?,
            argmax_vreduce_fn: mod_batch.function("argmax_vreduce_kernel")?,
            batch_router_matvec_w8_fn: mod_batch.function("moe_router_matvec_w8_kernel")?,
            batch_router_matvec_w16_fn: mod_batch.function("moe_router_matvec_w16_kernel")?,
            batch_router_matvec_w32_fn: mod_batch.function("moe_router_matvec_w32_kernel")?,
            batch_router_topk8_group_fn: mod_batch.function("moe_router_topk8_and_group_batch_kernel")?,
            batch_union_nvfp4_w13_w8_fn: mod_batch.function("moe_union_nvfp4_4bit_w13_w8_kernel")?,
            batch_union_nvfp4_w13_w16_fn: mod_batch.function("moe_union_nvfp4_4bit_w13_w16_kernel")?,
            batch_union_nvfp4_w13_w32_fn: mod_batch.function("moe_union_nvfp4_4bit_w13_w32_kernel")?,
            batch_union_nvfp4_w2_w8_fn: mod_batch.function("moe_union_nvfp4_4bit_w2_w8_kernel")?,
            batch_union_nvfp4_w2_w16_fn: mod_batch.function("moe_union_nvfp4_4bit_w2_w16_kernel")?,
            batch_union_nvfp4_w2_w32_fn: mod_batch.function("moe_union_nvfp4_4bit_w2_w32_kernel")?,
            batch_union_mxfp8_w13_w8_fn: mod_batch.function("moe_union_mxfp8_w13_w8_kernel")?,
            batch_union_mxfp8_w13_w16_fn: mod_batch.function("moe_union_mxfp8_w13_w16_kernel")?,
            batch_union_mxfp8_w13_w32_fn: mod_batch.function("moe_union_mxfp8_w13_w32_kernel")?,
            batch_union_mxfp8_w2_w8_fn: mod_batch.function("moe_union_mxfp8_w2_w8_kernel")?,
            batch_union_mxfp8_w2_w16_fn: mod_batch.function("moe_union_mxfp8_w2_w16_kernel")?,
            batch_union_mxfp8_w2_w32_fn: mod_batch.function("moe_union_mxfp8_w2_w32_kernel")?,
            batch_moe_scatter_sconv_commit_fn: mod_batch.function("moe_scatter_sconv4_resid_commit_kernel")?,
            batch_mg_down_w8_fn: mod_batch.function("mg_down_rowfp8_w8_kernel")?,
            batch_mg_down_w16_fn: mod_batch.function("mg_down_rowfp8_w16_kernel")?,
            batch_mg_down_w32_fn: mod_batch.function("mg_down_rowfp8_w32_kernel")?,
            batch_mg_apply_w8_fn: mod_batch.function("mg_apply_rowfp8_w8_kernel")?,
            batch_mg_apply_w16_fn: mod_batch.function("mg_apply_rowfp8_w16_kernel")?,
            batch_mg_apply_w32_fn: mod_batch.function("mg_apply_rowfp8_w32_kernel")?,
            build_moe_sketch_u128_fn: mod_batch.function("build_moe_sketch_u128_kernel")?,
            _mod_decode: mod_decode,
            _mod_splitk: mod_splitk,
            _mod_fused: mod_fused,
            _mod_batch: mod_batch,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_nvfp4_4bit_f32(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        w_packed_ptr: u64,
        w_bases_ptr: u64,
        w_offs_ptr: u64,
        global_scale: f32,
        softcap: f32,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> CudaResult<()> {
        let mut x = x_ptr;
        let mut wp = w_packed_ptr;
        let mut wb = w_bases_ptr;
        let mut wo = w_offs_ptr;
        let mut gs = global_scale;
        let mut sc = softcap;
        let mut o = out_ptr;
        let mut mi = m as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 10] = [
            &mut x as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut wb as *mut _ as *mut c_void,
            &mut wo as *mut _ as *mut c_void,
            &mut gs as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        unsafe {
            self.gemv_nvfp4_f32_fn.launch_pdl(
                (n.div_ceil(16) as u32, m.div_ceil(16) as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_nvfp4_4bit_bf16(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        w_packed_ptr: u64,
        w_bases_ptr: u64,
        w_offs_ptr: u64,
        global_scale: f32,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> CudaResult<()> {
        let mut x = x_ptr;
        let mut wp = w_packed_ptr;
        let mut wb = w_bases_ptr;
        let mut wo = w_offs_ptr;
        let mut gs = global_scale;
        let mut o = out_ptr;
        let mut mi = m as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 9] = [
            &mut x as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut wb as *mut _ as *mut c_void,
            &mut wo as *mut _ as *mut c_void,
            &mut gs as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        unsafe {
            self.gemv_nvfp4_bf16_fn.launch_pdl(
                (n.div_ceil(16) as u32, m.div_ceil(16) as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_mxfp8_bf16(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        w_e4m3_ptr: u64,
        w_ue8m0_ptr: u64,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> CudaResult<()> {
        let mut x = x_ptr;
        let mut wq = w_e4m3_ptr;
        let mut ws = w_ue8m0_ptr;
        let mut o = out_ptr;
        let mut mi = m as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 7] = [
            &mut x as *mut _ as *mut c_void,
            &mut wq as *mut _ as *mut c_void,
            &mut ws as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        let max_tm = if k > 2304 { 4 } else { 8 };
        let tile_m = m.min(max_tm);
        let smem = (tile_m * (k / 32) * 17 * 4) as u32;
        unsafe {
            self.gemv_mxfp8_bf16_fn.launch_pdl(
                (n.div_ceil(4) as u32, m.div_ceil(max_tm) as u32, 1),
                (128, 1, 1),
                smem,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_mxfp8_f32(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        w_e4m3_ptr: u64,
        w_ue8m0_ptr: u64,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> CudaResult<()> {
        let mut x = x_ptr;
        let mut wq = w_e4m3_ptr;
        let mut ws = w_ue8m0_ptr;
        let mut o = out_ptr;
        let mut mi = m as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 7] = [
            &mut x as *mut _ as *mut c_void,
            &mut wq as *mut _ as *mut c_void,
            &mut ws as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        let max_tm = if k > 2304 { 4 } else { 8 };
        let tile_m = m.min(max_tm);
        let smem = (tile_m * (k / 32) * 17 * 4) as u32;
        unsafe {
            self.gemv_mxfp8_f32_fn.launch_pdl(
                (n.div_ceil(4) as u32, m.div_ceil(max_tm) as u32, 1),
                (128, 1, 1),
                smem,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_attn_proj_mxfp8(
        &self,
        stream: &CudaStream,
        xq_ptr: u64,
        wq_q: u64, wq_s: u64,
        wk_q: u64, wk_s: u64,
        wv_q: u64, wv_s: u64,
        wg_q: u64, wg_s: u64,
        wr_bf16: u64,
        ws_bf16: u64,
        out_q: u64,
        out_k: u64,
        out_v: u64,
        out_gate: u64,
        out_r: u64,
        out_sinks: u64,
        m: usize,
        mode: i32,
    ) -> CudaResult<()> {
        let mut xq = xq_ptr;
        let mut wqq = wq_q; let mut wqs = wq_s;
        let mut wkq = wk_q; let mut wks = wk_s;
        let mut wvq = wv_q; let mut wvs = wv_s;
        let mut wgq = wg_q; let mut wgs = wg_s;
        let mut wr = wr_bf16; let mut ws = ws_bf16;
        let mut oq = out_q; let mut ok = out_k; let mut ov = out_v;
        let mut og = out_gate; let mut or_ = out_r; let mut os = out_sinks;
        let mut mi = m as i32;
        let mut md = mode;
        let mut params: [*mut c_void; 19] = [
            &mut xq as *mut _ as *mut c_void,
            &mut wqq as *mut _ as *mut c_void, &mut wqs as *mut _ as *mut c_void,
            &mut wkq as *mut _ as *mut c_void, &mut wks as *mut _ as *mut c_void,
            &mut wvq as *mut _ as *mut c_void, &mut wvs as *mut _ as *mut c_void,
            &mut wgq as *mut _ as *mut c_void, &mut wgs as *mut _ as *mut c_void,
            &mut wr as *mut _ as *mut c_void,  &mut ws as *mut _ as *mut c_void,
            &mut oq as *mut _ as *mut c_void,  &mut ok as *mut _ as *mut c_void,
            &mut ov as *mut _ as *mut c_void,  &mut og as *mut _ as *mut c_void,
            &mut or_ as *mut _ as *mut c_void, &mut os as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,  &mut md as *mut _ as *mut c_void,
        ];
        let total_rows = if mode == 0 { 8600usize } else { 6552usize };
        let tile_m = m.min(8);
        let smem = (tile_m * 2304 * 2) as u32;
        unsafe {
            self.fused_attn_proj_mxfp8_fn.launch_pdl(
                (total_rows.div_ceil(4) as u32, m.div_ceil(8) as u32, 1),
                (128, 1, 1),
                smem,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gpu_group_routes_small_w(
        &self,
        stream: &CudaStream,
        topk_indices_ptr: u64,
        unique_experts_ptr: u64,
        expert_offsets_ptr: u64,
        sorted_tok_ptr: u64,
        sorted_slot_ptr: u64,
        tok_to_sorted_ptr: u64,
        num_unique_ptr: u64,
        w: usize,
    ) -> CudaResult<()> {
        let mut ti = topk_indices_ptr;
        let mut ue = unique_experts_ptr;
        let mut eo = expert_offsets_ptr;
        let mut st = sorted_tok_ptr;
        let mut ss = sorted_slot_ptr;
        let mut ts = tok_to_sorted_ptr;
        let mut nu = num_unique_ptr;
        let mut wi = w as i32;
        let mut params: [*mut c_void; 8] = [
            &mut ti as *mut _ as *mut c_void,
            &mut ue as *mut _ as *mut c_void,
            &mut eo as *mut _ as *mut c_void,
            &mut st as *mut _ as *mut c_void,
            &mut ss as *mut _ as *mut c_void,
            &mut ts as *mut _ as *mut c_void,
            &mut nu as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void,
        ];
        unsafe {
            self.gpu_group_routes_fn
                .launch_pdl((1, 1, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn union_nvfp4_4bit_w13_swiglu(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        unique_experts_ptr: u64,
        expert_offsets_ptr: u64,
        sorted_tok_ptr: u64,
        sorted_slot_ptr: u64,
        num_unique_ptr: u64,
        w13_packed: u64,
        w13_bases: u64,
        w13_offs: u64,
        w13_gs: u64,
        mid_out: u64,
        w: usize,
        hidden_size: usize,
        inter_size: usize,
    ) -> CudaResult<()> {
        let mut x = x_ptr;
        let mut ue = unique_experts_ptr;
        let mut eo = expert_offsets_ptr;
        let mut st = sorted_tok_ptr;
        let mut ss = sorted_slot_ptr;
        let mut nu = num_unique_ptr;
        let mut wp = w13_packed;
        let mut wb = w13_bases;
        let mut wo = w13_offs;
        let mut wg = w13_gs;
        let mut mo = mid_out;
        let mut hs = hidden_size as i32;
        let mut isz = inter_size as i32;
        let mut params: [*mut c_void; 13] = [
            &mut x as *mut _ as *mut c_void,
            &mut ue as *mut _ as *mut c_void,
            &mut eo as *mut _ as *mut c_void,
            &mut st as *mut _ as *mut c_void,
            &mut ss as *mut _ as *mut c_void,
            &mut nu as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut wb as *mut _ as *mut c_void,
            &mut wo as *mut _ as *mut c_void,
            &mut wg as *mut _ as *mut c_void,
            &mut mo as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
            &mut isz as *mut _ as *mut c_void,
        ];
        let max_unique = (w * 8).min(128) as u32;
        unsafe {
            self.union_nvfp4_w13_fn.launch_pdl(
                (inter_size.div_ceil(16) as u32, max_unique, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn decode1_nvfp4_4bit_w2_fast(
        &self,
        stream: &CudaStream,
        mid_ptr: u64,
        topk_indices_ptr: u64,
        topk_weights_ptr: u64,
        w2_packed: u64,
        w2_bases: u64,
        w2_offs: u64,
        w2_gs: u64,
        out_ptr: u64,
        hidden_size: usize,
        inter_size: usize,
    ) -> CudaResult<()> {
        let mut m = mid_ptr;
        let mut ti = topk_indices_ptr;
        let mut tw = topk_weights_ptr;
        let mut wp = w2_packed;
        let mut wb = w2_bases;
        let mut wo = w2_offs;
        let mut wg = w2_gs;
        let mut o = out_ptr;
        let mut hs = hidden_size as i32;
        let mut isz = inter_size as i32;
        let mut params: [*mut c_void; 10] = [
            &mut m as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut tw as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut wb as *mut _ as *mut c_void,
            &mut wo as *mut _ as *mut c_void,
            &mut wg as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
            &mut isz as *mut _ as *mut c_void,
        ];
        unsafe {
            self.dec1_nvfp4_w2_fn.launch_pdl(
                (hidden_size.div_ceil(4) as u32, 1, 1),
                (128, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn union_nvfp4_4bit_w2_fast(
        &self,
        stream: &CudaStream,
        mid_ptr: u64,
        unique_experts_ptr: u64,
        expert_offsets_ptr: u64,
        sorted_tok_ptr: u64,
        sorted_slot_ptr: u64,
        num_unique_ptr: u64,
        w2_packed: u64,
        w2_bases: u64,
        w2_offs: u64,
        w2_gs: u64,
        sorted_w2_out: u64,
        w: usize,
        hidden_size: usize,
        inter_size: usize,
    ) -> CudaResult<()> {
        let mut m = mid_ptr;
        let mut ue = unique_experts_ptr;
        let mut eo = expert_offsets_ptr;
        let mut st = sorted_tok_ptr;
        let mut ss = sorted_slot_ptr;
        let mut nu = num_unique_ptr;
        let mut wp = w2_packed;
        let mut wb = w2_bases;
        let mut wo = w2_offs;
        let mut wg = w2_gs;
        let mut so = sorted_w2_out;
        let mut hs = hidden_size as i32;
        let mut isz = inter_size as i32;
        let mut params: [*mut c_void; 13] = [
            &mut m as *mut _ as *mut c_void,
            &mut ue as *mut _ as *mut c_void,
            &mut eo as *mut _ as *mut c_void,
            &mut st as *mut _ as *mut c_void,
            &mut ss as *mut _ as *mut c_void,
            &mut nu as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut wb as *mut _ as *mut c_void,
            &mut wo as *mut _ as *mut c_void,
            &mut wg as *mut _ as *mut c_void,
            &mut so as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
            &mut isz as *mut _ as *mut c_void,
        ];
        let max_unique = (w * 8).min(128) as u32;
        unsafe {
            self.union_nvfp4_w2_fn.launch_pdl(
                (hidden_size.div_ceil(16) as u32, max_unique, 1),
                (128, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn union_mxfp8_w13_swiglu(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        unique_experts_ptr: u64,
        expert_offsets_ptr: u64,
        sorted_tok_ptr: u64,
        sorted_slot_ptr: u64,
        num_unique_ptr: u64,
        w13_e4m3: u64,
        w13_ue8m0: u64,
        mid_out: u64,
        w: usize,
        hidden_size: usize,
        inter_size: usize,
    ) -> CudaResult<()> {
        let mut x = x_ptr;
        let mut ue = unique_experts_ptr;
        let mut eo = expert_offsets_ptr;
        let mut st = sorted_tok_ptr;
        let mut ss = sorted_slot_ptr;
        let mut nu = num_unique_ptr;
        let mut wq = w13_e4m3;
        let mut ws = w13_ue8m0;
        let mut mo = mid_out;
        let mut hs = hidden_size as i32;
        let mut isz = inter_size as i32;
        let mut params: [*mut c_void; 11] = [
            &mut x as *mut _ as *mut c_void,
            &mut ue as *mut _ as *mut c_void,
            &mut eo as *mut _ as *mut c_void,
            &mut st as *mut _ as *mut c_void,
            &mut ss as *mut _ as *mut c_void,
            &mut nu as *mut _ as *mut c_void,
            &mut wq as *mut _ as *mut c_void,
            &mut ws as *mut _ as *mut c_void,
            &mut mo as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
            &mut isz as *mut _ as *mut c_void,
        ];
        let max_unique = (w * 8).min(128) as u32;
        let smem = (w.min(8) * (hidden_size / 32) * 17 * 4) as u32;
        unsafe {
            self.union_mxfp8_w13_fn.launch_pdl(
                (inter_size.div_ceil(4) as u32, max_unique, 1),
                (128, 1, 1),
                smem,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn decode1_mxfp8_w2_fast(
        &self,
        stream: &CudaStream,
        mid_ptr: u64,
        topk_indices_ptr: u64,
        topk_weights_ptr: u64,
        w2_e4m3: u64,
        w2_ue8m0: u64,
        out_ptr: u64,
        hidden_size: usize,
        inter_size: usize,
    ) -> CudaResult<()> {
        let mut m = mid_ptr;
        let mut ti = topk_indices_ptr;
        let mut tw = topk_weights_ptr;
        let mut wq = w2_e4m3;
        let mut ws = w2_ue8m0;
        let mut o = out_ptr;
        let mut hs = hidden_size as i32;
        let mut isz = inter_size as i32;
        let mut params: [*mut c_void; 8] = [
            &mut m as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut tw as *mut _ as *mut c_void,
            &mut wq as *mut _ as *mut c_void,
            &mut ws as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
            &mut isz as *mut _ as *mut c_void,
        ];
        unsafe {
            self.dec1_mxfp8_w2_fn.launch_pdl(
                (hidden_size.div_ceil(4) as u32, 1, 1),
                (128, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn union_mxfp8_w2_fast(
        &self,
        stream: &CudaStream,
        mid_ptr: u64,
        unique_experts_ptr: u64,
        expert_offsets_ptr: u64,
        sorted_tok_ptr: u64,
        sorted_slot_ptr: u64,
        num_unique_ptr: u64,
        w2_e4m3: u64,
        w2_ue8m0: u64,
        sorted_w2_out: u64,
        w: usize,
        hidden_size: usize,
        inter_size: usize,
    ) -> CudaResult<()> {
        let mut m = mid_ptr;
        let mut ue = unique_experts_ptr;
        let mut eo = expert_offsets_ptr;
        let mut st = sorted_tok_ptr;
        let mut ss = sorted_slot_ptr;
        let mut nu = num_unique_ptr;
        let mut wq = w2_e4m3;
        let mut ws = w2_ue8m0;
        let mut so = sorted_w2_out;
        let mut hs = hidden_size as i32;
        let mut isz = inter_size as i32;
        let mut params: [*mut c_void; 11] = [
            &mut m as *mut _ as *mut c_void,
            &mut ue as *mut _ as *mut c_void,
            &mut eo as *mut _ as *mut c_void,
            &mut st as *mut _ as *mut c_void,
            &mut ss as *mut _ as *mut c_void,
            &mut nu as *mut _ as *mut c_void,
            &mut wq as *mut _ as *mut c_void,
            &mut ws as *mut _ as *mut c_void,
            &mut so as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void,
            &mut isz as *mut _ as *mut c_void,
        ];
        let max_unique = (w * 8).min(128) as u32;
        let smem = (w.min(8) * (inter_size / 32) * 17 * 4) as u32;
        unsafe {
            self.union_mxfp8_w2_fn.launch_pdl(
                (hidden_size.div_ceil(4) as u32, max_unique, 1),
                (128, 1, 1),
                smem,
                stream,
                &mut params,
            )
        }
    }

    pub fn step_guard_eval(&self, stream: &CudaStream, ctrl_ptr: u64, cond_handle: u64) -> CudaResult<()> {
        let mut c = ctrl_ptr;
        let mut h = cond_handle;
        let mut params: [*mut c_void; 2] = [
            &mut c as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void,
        ];
        unsafe { self.guard_eval_fn.launch((1, 1, 1), (1, 1, 1), 0, stream, &mut params) }
    }

    pub fn step_unpack_slots(
        &self,
        stream: &CudaStream,
        slots_ptr: u64,
        tok_ids_ptr: u64,
        pos_ids_ptr: u64,
        ancestors_ptr: u64,
        w: usize,
    ) -> CudaResult<()> {
        let mut sl = slots_ptr;
        let mut ti = tok_ids_ptr;
        let mut pi = pos_ids_ptr;
        let mut an = ancestors_ptr;
        let mut wi = w as i32;
        let mut params: [*mut c_void; 5] = [
            &mut sl as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut pi as *mut _ as *mut c_void,
            &mut an as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void,
        ];
        unsafe {
            self.unpack_slots_fn
                .launch((1, 1, 1), (w.max(1) as u32, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn sconv4_commit_linear_ctrl(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        hist_ptr: u64,
        ctrl_ptr: u64,
        w: usize,
        channels: usize,
    ) -> CudaResult<()> {
        let mut x = x_ptr;
        let mut h = hist_ptr;
        let mut c = ctrl_ptr;
        let mut wi = w as i32;
        let mut ch = channels as i32;
        let mut params: [*mut c_void; 5] = [
            &mut x as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void,
            &mut ch as *mut _ as *mut c_void,
        ];
        unsafe {
            self.sconv4_commit_ctrl_fn.launch(
                (channels.div_ceil(256) as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn argmax_and_advance(
        &self,
        stream: &CudaStream,
        logits_ptr: u64,
        part_vals_ptr: u64,
        part_ids_ptr: u64,
        ctrl_ptr: u64,
        slots_ptr: u64,
        vocab_size: usize,
        w: usize,
    ) -> CudaResult<()> {
        let mut lg = logits_ptr;
        let mut pv = part_vals_ptr;
        let mut pi = part_ids_ptr;
        let mut vs = vocab_size as i32;
        let mut p1: [*mut c_void; 4] = [
            &mut lg as *mut _ as *mut c_void,
            &mut pv as *mut _ as *mut c_void,
            &mut pi as *mut _ as *mut c_void,
            &mut vs as *mut _ as *mut c_void,
        ];
        unsafe {
            self.argmax_s1_fn
                .launch_pdl((128, 1, 1), (256, 1, 1), 0, stream, &mut p1)?;
        }

        let mut ct = ctrl_ptr;
        let mut sl = slots_ptr;
        let mut wi = w as i32;
        let mut p2: [*mut c_void; 5] = [
            &mut pv as *mut _ as *mut c_void,
            &mut pi as *mut _ as *mut c_void,
            &mut ct as *mut _ as *mut c_void,
            &mut sl as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void,
        ];
        unsafe {
            self.argmax_s2_fn
                .launch_pdl((1, 1, 1), (128, 1, 1), 0, stream, &mut p2)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_append_global_ctrl(
        &self,
        stream: &CudaStream,
        k_in: u64, v_in: u64,
        k_pages: u64, k_scales: u64,
        v_pages: u64, v_scales: u64,
        page_table: u64,
        ctrl_ptr: u64,
        w: usize,
        num_kv_heads: usize,
    ) -> CudaResult<()> {
        let mut ki = k_in; let mut vi = v_in;
        let mut kp = k_pages; let mut ks = k_scales;
        let mut vp = v_pages; let mut vs = v_scales;
        let mut pt = page_table; let mut ct = ctrl_ptr;
        let mut wi = w as i32; let mut nk = num_kv_heads as i32;
        let mut params: [*mut c_void; 10] = [
            &mut ki as *mut _ as *mut c_void, &mut vi as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void, &mut ks as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void, &mut vs as *mut _ as *mut c_void,
            &mut pt as *mut _ as *mut c_void, &mut ct as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void, &mut nk as *mut _ as *mut c_void,
        ];
        unsafe {
            self.kv_append_global_ctrl_fn.launch_pdl(
                (num_kv_heads as u32, w as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_append_swa_ctrl(
        &self,
        stream: &CudaStream,
        k_in: u64, v_in: u64,
        k_ring: u64, k_scales: u64,
        v_ring: u64, v_scales: u64,
        ctrl_ptr: u64,
        w: usize,
        num_kv_heads: usize,
        ring_cap: usize,
    ) -> CudaResult<()> {
        let mut ki = k_in; let mut vi = v_in;
        let mut kr = k_ring; let mut ks = k_scales;
        let mut vr = v_ring; let mut vs = v_scales;
        let mut ct = ctrl_ptr;
        let mut wi = w as i32; let mut nk = num_kv_heads as i32; let mut rc = ring_cap as i32;
        let mut params: [*mut c_void; 10] = [
            &mut ki as *mut _ as *mut c_void, &mut vi as *mut _ as *mut c_void,
            &mut kr as *mut _ as *mut c_void, &mut ks as *mut _ as *mut c_void,
            &mut vr as *mut _ as *mut c_void, &mut vs as *mut _ as *mut c_void,
            &mut ct as *mut _ as *mut c_void, &mut wi as *mut _ as *mut c_void,
            &mut nk as *mut _ as *mut c_void, &mut rc as *mut _ as *mut c_void,
        ];
        unsafe {
            self.kv_append_swa_ctrl_fn.launch_pdl(
                (num_kv_heads as u32, w as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[inline]
    fn default_qpack_enabled() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| std::env::var("GENESIS_DISABLE_QPACK").as_deref() != Ok("1"))
    }

    #[inline]
    fn default_qpack_swa_enabled() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| std::env::var("GENESIS_QPACK_SWA").as_deref() == Ok("1"))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_decode_splitk_global(
        &self,
        stream: &CudaStream,
        q: u64, r: u64, rel_proj_t: u64, sinks: u64,
        k_pages: u64, k_scales: u64, v_pages: u64, v_scales: u64,
        page_table: u64, q_pos_ids: u64,
        part_m: u64, part_l: u64, part_o: u64,
        gate_attn: u64, out: u64,
        w: usize, num_q_heads: usize, num_kv_heads: usize, num_splits: usize, rel_extent: usize,
        out_h16_scale: f32,
    ) -> CudaResult<()> {
        self.flash_decode_splitk_global_with_qpack(
            stream, q, r, rel_proj_t, sinks,
            k_pages, k_scales, v_pages, v_scales,
            page_table, q_pos_ids,
            part_m, part_l, part_o,
            gate_attn, out,
            w, num_q_heads, num_kv_heads, num_splits, rel_extent,
            out_h16_scale, Self::default_qpack_enabled(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_decode_splitk_global_with_qpack(
        &self,
        stream: &CudaStream,
        q: u64, r: u64, rel_proj_t: u64, sinks: u64,
        k_pages: u64, k_scales: u64, v_pages: u64, v_scales: u64,
        page_table: u64, q_pos_ids: u64,
        part_m: u64, part_l: u64, part_o: u64,
        gate_attn: u64, out: u64,
        w: usize, num_q_heads: usize, num_kv_heads: usize, num_splits: usize, rel_extent: usize,
        out_h16_scale: f32,
        enable_qpack: bool,
    ) -> CudaResult<()> {
        let mut qp = q; let mut rp = r; let mut rpt = rel_proj_t; let mut sk = sinks;
        let mut kp = k_pages; let mut ks = k_scales; let mut vp = v_pages; let mut vs = v_scales;
        let mut pt = page_table; let mut qpos = q_pos_ids;
        let mut pm = part_m; let mut pl = part_l; let mut po = part_o;
        let mut ga = gate_attn; let mut o = out;
        let mut wi = w as i32; let mut nqh = num_q_heads as i32; let mut nkvh = num_kv_heads as i32;
        let mut ns = num_splits as i32; let mut re = rel_extent as i32;
        let mut ohs = out_h16_scale;
        if num_splits == 1 {
            let mut p_short: [*mut c_void; 17] = [
                &mut qp as *mut _ as *mut c_void, &mut rp as *mut _ as *mut c_void,
                &mut rpt as *mut _ as *mut c_void, &mut sk as *mut _ as *mut c_void,
                &mut kp as *mut _ as *mut c_void, &mut ks as *mut _ as *mut c_void,
                &mut vp as *mut _ as *mut c_void, &mut vs as *mut _ as *mut c_void,
                &mut pt as *mut _ as *mut c_void, &mut qpos as *mut _ as *mut c_void,
                &mut ga as *mut _ as *mut c_void, &mut o as *mut _ as *mut c_void,
                &mut wi as *mut _ as *mut c_void, &mut nqh as *mut _ as *mut c_void,
                &mut nkvh as *mut _ as *mut c_void, &mut re as *mut _ as *mut c_void,
                &mut ohs as *mut _ as *mut c_void,
            ];
            return unsafe {
                if w > 1 {
                    self.short_global_wbatch_fn.launch_pdl(
                        (num_kv_heads as u32, w as u32, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut p_short,
                    )
                } else {
                    self.short_global_fn.launch_pdl(
                        (num_q_heads as u32, w as u32, 1),
                        (1024, 1, 1),
                        0,
                        stream,
                        &mut p_short,
                    )
                }
            };
        }
        let use_qpack = w > 1 && enable_qpack;
        if use_qpack {
            let mut pq: [*mut c_void; 21] = [
                &mut qp as *mut _ as *mut c_void, &mut rp as *mut _ as *mut c_void,
                &mut rpt as *mut _ as *mut c_void, &mut sk as *mut _ as *mut c_void,
                &mut kp as *mut _ as *mut c_void, &mut ks as *mut _ as *mut c_void,
                &mut vp as *mut _ as *mut c_void, &mut vs as *mut _ as *mut c_void,
                &mut pt as *mut _ as *mut c_void, &mut qpos as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void, &mut pl as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void, &mut ga as *mut _ as *mut c_void,
                &mut o as *mut _ as *mut c_void,  &mut wi as *mut _ as *mut c_void,
                &mut nqh as *mut _ as *mut c_void, &mut nkvh as *mut _ as *mut c_void,
                &mut ns as *mut _ as *mut c_void, &mut re as *mut _ as *mut c_void,
                &mut ohs as *mut _ as *mut c_void,
            ];
            let w_tiles = w.div_ceil(8) as u32;
            unsafe {
                self.qpack_global_fn.launch_pdl(
                    (num_kv_heads as u32, num_splits as u32, w_tiles),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut pq,
                )?;
            }
        } else {
            let mut p1: [*mut c_void; 20] = [
                &mut qp as *mut _ as *mut c_void, &mut rp as *mut _ as *mut c_void,
                &mut rpt as *mut _ as *mut c_void, &mut sk as *mut _ as *mut c_void,
                &mut kp as *mut _ as *mut c_void, &mut ks as *mut _ as *mut c_void,
                &mut vp as *mut _ as *mut c_void, &mut vs as *mut _ as *mut c_void,
                &mut pt as *mut _ as *mut c_void, &mut qpos as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void, &mut pl as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void, &mut ga as *mut _ as *mut c_void,
                &mut o as *mut _ as *mut c_void,  &mut wi as *mut _ as *mut c_void,
                &mut nqh as *mut _ as *mut c_void, &mut nkvh as *mut _ as *mut c_void,
                &mut ns as *mut _ as *mut c_void, &mut re as *mut _ as *mut c_void,
            ];
            unsafe {
                // 64-slot page-tiled coalesced colv GQA-3 Split-K (768 threads = 3 Q-head groups x 8 warps)!
                self.splitk_global_fn.launch_pdl(
                    (num_kv_heads as u32, num_splits as u32, w as u32),
                    (768, 1, 1),
                    0,
                    stream,
                    &mut p1,
                )?;
            }
        }

        let mut p2: [*mut c_void; 9] = [
            &mut pm as *mut _ as *mut c_void, &mut pl as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void, &mut ga as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void, &mut wi as *mut _ as *mut c_void,
            &mut nqh as *mut _ as *mut c_void, &mut ns as *mut _ as *mut c_void,
            &mut ohs as *mut _ as *mut c_void,
        ];
        unsafe {
            self.splitk_reduce_fn.launch_pdl(
                (num_q_heads as u32, w as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut p2,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_decode_splitk_reduce(
        &self,
        stream: &CudaStream,
        part_m: u64,
        part_l: u64,
        part_o: u64,
        gate_attn: u64,
        out: u64,
        w: usize,
        num_q_heads: usize,
        num_splits: usize,
        out_h16_scale: f32,
    ) -> CudaResult<()> {
        let mut pm = part_m;
        let mut pl = part_l;
        let mut po = part_o;
        let mut ga = gate_attn;
        let mut o = out;
        let mut wi = w as i32;
        let mut nqh = num_q_heads as i32;
        let mut ns = num_splits as i32;
        let mut ohs = out_h16_scale;
        let mut p2: [*mut c_void; 9] = [
            &mut pm as *mut _ as *mut c_void,
            &mut pl as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
            &mut ga as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void,
            &mut nqh as *mut _ as *mut c_void,
            &mut ns as *mut _ as *mut c_void,
            &mut ohs as *mut _ as *mut c_void,
        ];
        unsafe {
            self.splitk_reduce_fn.launch_pdl(
                (num_q_heads as u32, w as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut p2,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_decode_splitk_swa(
        &self,
        stream: &CudaStream,
        q: u64, r: u64, rel_proj_t: u64, sinks: u64,
        k_ring: u64, k_scales: u64, v_ring: u64, v_scales: u64,
        q_pos_ids: u64,
        part_m: u64, part_l: u64, part_o: u64,
        gate_attn: u64, out: u64,
        w: usize, num_q_heads: usize, num_kv_heads: usize, num_splits: usize,
        window_size: usize, ring_cap: usize, rel_extent: usize,
        out_h16_scale: f32,
    ) -> CudaResult<()> {
        self.flash_decode_splitk_swa_with_qpack(
            stream, q, r, rel_proj_t, sinks,
            k_ring, k_scales, v_ring, v_scales,
            q_pos_ids,
            part_m, part_l, part_o,
            gate_attn, out,
            w, num_q_heads, num_kv_heads, num_splits,
            window_size, ring_cap, rel_extent,
            out_h16_scale, Self::default_qpack_enabled(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_decode_splitk_swa_with_qpack(
        &self,
        stream: &CudaStream,
        q: u64, r: u64, rel_proj_t: u64, sinks: u64,
        k_ring: u64, k_scales: u64, v_ring: u64, v_scales: u64,
        q_pos_ids: u64,
        part_m: u64, part_l: u64, part_o: u64,
        gate_attn: u64, out: u64,
        w: usize, num_q_heads: usize, num_kv_heads: usize, num_splits: usize,
        window_size: usize, ring_cap: usize, rel_extent: usize,
        out_h16_scale: f32,
        enable_qpack: bool,
    ) -> CudaResult<()> {
        if ring_cap < 64 || ring_cap % 64 != 0 {
            return Err(crate::ffi::CudaError::InvalidArgument(format!(
                "flash_decode_splitk_swa requires ring_cap >= 64 and divisible by 64, got {ring_cap}"
            )));
        }
        let mut qp = q; let mut rp = r; let mut rpt = rel_proj_t; let mut sk = sinks;
        let mut kr = k_ring; let mut ks = k_scales; let mut vr = v_ring; let mut vs = v_scales;
        let mut qpos = q_pos_ids;
        let mut pm = part_m; let mut pl = part_l; let mut po = part_o;
        let mut ga = gate_attn; let mut o = out;
        let mut wi = w as i32; let mut nqh = num_q_heads as i32; let mut nkvh = num_kv_heads as i32;
        let mut ns = num_splits as i32; let mut ws = window_size as i32;
        let mut rc = ring_cap as i32; let mut re = rel_extent as i32;
        let mut ohs = out_h16_scale;
        if num_splits == 1 {
            if w > 1 && enable_qpack && Self::default_qpack_swa_enabled() {
                let mut pq: [*mut c_void; 22] = [
                    &mut qp as *mut _ as *mut c_void, &mut rp as *mut _ as *mut c_void,
                    &mut rpt as *mut _ as *mut c_void, &mut sk as *mut _ as *mut c_void,
                    &mut kr as *mut _ as *mut c_void, &mut ks as *mut _ as *mut c_void,
                    &mut vr as *mut _ as *mut c_void, &mut vs as *mut _ as *mut c_void,
                    &mut qpos as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
                    &mut pl as *mut _ as *mut c_void, &mut po as *mut _ as *mut c_void,
                    &mut ga as *mut _ as *mut c_void, &mut o as *mut _ as *mut c_void,
                    &mut wi as *mut _ as *mut c_void, &mut nqh as *mut _ as *mut c_void,
                    &mut nkvh as *mut _ as *mut c_void, &mut ns as *mut _ as *mut c_void,
                    &mut ws as *mut _ as *mut c_void, &mut rc as *mut _ as *mut c_void,
                    &mut re as *mut _ as *mut c_void, &mut ohs as *mut _ as *mut c_void,
                ];
                let w_tiles = w.div_ceil(8) as u32;
                return unsafe {
                    self.qpack_swa_fn.launch_pdl(
                        (num_kv_heads as u32, 1, w_tiles),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut pq,
                    )
                };
            }
            if !ring_cap.is_power_of_two() {
                return Err(crate::ffi::CudaError::InvalidArgument(format!(
                    "short SWA decode kernel requires power-of-two ring_cap, got {ring_cap}"
                )));
            }
            let mut p_short: [*mut c_void; 18] = [
                &mut qp as *mut _ as *mut c_void, &mut rp as *mut _ as *mut c_void,
                &mut rpt as *mut _ as *mut c_void, &mut sk as *mut _ as *mut c_void,
                &mut kr as *mut _ as *mut c_void, &mut ks as *mut _ as *mut c_void,
                &mut vr as *mut _ as *mut c_void, &mut vs as *mut _ as *mut c_void,
                &mut qpos as *mut _ as *mut c_void, &mut ga as *mut _ as *mut c_void,
                &mut o as *mut _ as *mut c_void, &mut wi as *mut _ as *mut c_void,
                &mut nqh as *mut _ as *mut c_void, &mut nkvh as *mut _ as *mut c_void,
                &mut ws as *mut _ as *mut c_void, &mut rc as *mut _ as *mut c_void,
                &mut re as *mut _ as *mut c_void, &mut ohs as *mut _ as *mut c_void,
            ];
            return unsafe {
                if w > 1 {
                    self.short_swa_wbatch_fn.launch_pdl(
                        (num_kv_heads as u32, w as u32, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut p_short,
                    )
                } else {
                    self.short_swa_fn.launch_pdl(
                        (num_q_heads as u32, w as u32, 1),
                        (1024, 1, 1),
                        0,
                        stream,
                        &mut p_short,
                    )
                }
            };
        }
        let use_qpack = w > 1 && enable_qpack;
        if !use_qpack && !ring_cap.is_power_of_two() {
            return Err(crate::ffi::CudaError::InvalidArgument(format!(
                "non-QPack split-K SWA kernel requires power-of-two ring_cap, got {ring_cap}"
            )));
        }
        if use_qpack {
            let mut pq: [*mut c_void; 22] = [
                &mut qp as *mut _ as *mut c_void, &mut rp as *mut _ as *mut c_void,
                &mut rpt as *mut _ as *mut c_void, &mut sk as *mut _ as *mut c_void,
                &mut kr as *mut _ as *mut c_void, &mut ks as *mut _ as *mut c_void,
                &mut vr as *mut _ as *mut c_void, &mut vs as *mut _ as *mut c_void,
                &mut qpos as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
                &mut pl as *mut _ as *mut c_void, &mut po as *mut _ as *mut c_void,
                &mut ga as *mut _ as *mut c_void, &mut o as *mut _ as *mut c_void,
                &mut wi as *mut _ as *mut c_void, &mut nqh as *mut _ as *mut c_void,
                &mut nkvh as *mut _ as *mut c_void, &mut ns as *mut _ as *mut c_void,
                &mut ws as *mut _ as *mut c_void, &mut rc as *mut _ as *mut c_void,
                &mut re as *mut _ as *mut c_void, &mut ohs as *mut _ as *mut c_void,
            ];
            let w_tiles = w.div_ceil(8) as u32;
            unsafe {
                self.qpack_swa_fn.launch_pdl(
                    (num_kv_heads as u32, num_splits as u32, w_tiles),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut pq,
                )?;
            }
        } else {
            let mut p1: [*mut c_void; 21] = [
                &mut qp as *mut _ as *mut c_void, &mut rp as *mut _ as *mut c_void,
                &mut rpt as *mut _ as *mut c_void, &mut sk as *mut _ as *mut c_void,
                &mut kr as *mut _ as *mut c_void, &mut ks as *mut _ as *mut c_void,
                &mut vr as *mut _ as *mut c_void, &mut vs as *mut _ as *mut c_void,
                &mut qpos as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
                &mut pl as *mut _ as *mut c_void, &mut po as *mut _ as *mut c_void,
                &mut ga as *mut _ as *mut c_void, &mut o as *mut _ as *mut c_void,
                &mut wi as *mut _ as *mut c_void, &mut nqh as *mut _ as *mut c_void,
                &mut nkvh as *mut _ as *mut c_void, &mut ns as *mut _ as *mut c_void,
                &mut ws as *mut _ as *mut c_void, &mut rc as *mut _ as *mut c_void,
                &mut re as *mut _ as *mut c_void,
            ];
            unsafe {
                // 64-slot page-tiled coalesced colv GQA-3 Split-K (768 threads = 3 Q-head groups x 8 warps)!
                self.splitk_swa_fn.launch_pdl(
                    (num_kv_heads as u32, num_splits as u32, w as u32),
                    (768, 1, 1),
                    0,
                    stream,
                    &mut p1,
                )?;
            }
        }

        let mut p2: [*mut c_void; 9] = [
            &mut pm as *mut _ as *mut c_void, &mut pl as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void, &mut ga as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void, &mut wi as *mut _ as *mut c_void,
            &mut nqh as *mut _ as *mut c_void, &mut ns as *mut _ as *mut c_void,
            &mut ohs as *mut _ as *mut c_void,
        ];
        unsafe {
            self.splitk_reduce_fn.launch_pdl(
                (num_q_heads as u32, w as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut p2,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_rowfp8_bf16(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        w_e4m3_ptr: u64,
        row_scales_ptr: u64,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> CudaResult<()> {
        let mut x = x_ptr;
        let mut wq = w_e4m3_ptr;
        let mut rs = row_scales_ptr;
        let mut o = out_ptr;
        let mut mi = m as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 7] = [
            &mut x as *mut _ as *mut c_void,
            &mut wq as *mut _ as *mut c_void,
            &mut rs as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        unsafe {
            self.gemv_rowfp8_bf16_fn.launch_pdl(
                (n.div_ceil(16) as u32, m.div_ceil(16) as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_rowfp8_f32(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        w_e4m3_ptr: u64,
        row_scales_ptr: u64,
        softcap: f32,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> CudaResult<()> {
        let mut x = x_ptr;
        let mut wq = w_e4m3_ptr;
        let mut rs = row_scales_ptr;
        let mut sc = softcap;
        let mut o = out_ptr;
        let mut mi = m as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 8] = [
            &mut x as *mut _ as *mut c_void,
            &mut wq as *mut _ as *mut c_void,
            &mut rs as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        unsafe {
            self.gemv_rowfp8_f32_fn.launch_pdl(
                (n.div_ceil(16) as u32, m.div_ceil(16) as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_attn_proj_rowfp8(
        &self,
        stream: &CudaStream,
        xq_ptr: u64,
        xk_ptr: u64,
        xv_ptr: u64,
        wq_q: u64, wq_s: u64,
        wk_q: u64, wk_s: u64,
        wv_q: u64, wv_s: u64,
        wg_q: u64, wg_s: u64,
        wr_bf16: u64,
        ws_bf16: u64,
        out_q: u64,
        out_k: u64,
        out_v: u64,
        out_gate: u64,
        out_r: u64,
        out_sinks: u64,
        m: usize,
    ) -> CudaResult<()> {
        let mut xq = xq_ptr; let mut xk = xk_ptr; let mut xv = xv_ptr;
        let mut wqq = wq_q; let mut wqs = wq_s;
        let mut wkq = wk_q; let mut wks = wk_s;
        let mut wvq = wv_q; let mut wvs = wv_s;
        let mut wgq = wg_q; let mut wgs = wg_s;
        let mut wr = wr_bf16; let mut ws = ws_bf16;
        let mut oq = out_q; let mut ok = out_k; let mut ov = out_v;
        let mut og = out_gate; let mut or_ = out_r; let mut os = out_sinks;
        let mut mi = m as i32;
        let mut params: [*mut c_void; 20] = [
            &mut xq as *mut _ as *mut c_void,
            &mut xk as *mut _ as *mut c_void,
            &mut xv as *mut _ as *mut c_void,
            &mut wqq as *mut _ as *mut c_void, &mut wqs as *mut _ as *mut c_void,
            &mut wkq as *mut _ as *mut c_void, &mut wks as *mut _ as *mut c_void,
            &mut wvq as *mut _ as *mut c_void, &mut wvs as *mut _ as *mut c_void,
            &mut wgq as *mut _ as *mut c_void, &mut wgs as *mut _ as *mut c_void,
            &mut wr as *mut _ as *mut c_void,  &mut ws as *mut _ as *mut c_void,
            &mut oq as *mut _ as *mut c_void,  &mut ok as *mut _ as *mut c_void,
            &mut ov as *mut _ as *mut c_void,  &mut og as *mut _ as *mut c_void,
            &mut or_ as *mut _ as *mut c_void, &mut os as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fused_attn_proj_rowfp8_fn.launch_pdl(
                (8600usize.div_ceil(16) as u32, m.div_ceil(16) as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_bf16_fast_to_bf16(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        w_ptr: u64,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> CudaResult<()> {
        let mut x = x_ptr;
        let mut w = w_ptr;
        let mut o = out_ptr;
        let mut mi = m as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 6] = [
            &mut x as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        let max_tm = if k > 2304 { 4 } else { 8 };
        let tile_m = m.min(max_tm);
        let smem = (tile_m * k * 2) as u32;
        unsafe {
            self.gemv_bf16_bf16_fn.launch_pdl(
                (n.div_ceil(4) as u32, m.div_ceil(max_tm) as u32, 1),
                (128, 1, 1),
                smem,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_bf16_fast_to_f32(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        w_ptr: u64,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> CudaResult<()> {
        let mut x = x_ptr;
        let mut w = w_ptr;
        let mut o = out_ptr;
        let mut mi = m as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 6] = [
            &mut x as *mut _ as *mut c_void,
            &mut w as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        let max_tm = if k > 2304 { 4 } else { 8 };
        let tile_m = m.min(max_tm);
        let smem = (tile_m * k * 2) as u32;
        unsafe {
            self.gemv_bf16_f32_fn.launch_pdl(
                (n.div_ceil(4) as u32, m.div_ceil(max_tm) as u32, 1),
                (128, 1, 1),
                smem,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn router_topk8_fast(
        &self,
        stream: &CudaStream,
        x_ptr: u64,
        gate_w_ptr: u64,
        gate_bias_ptr: u64,
        logits_scratch_ptr: u64,
        topk_indices_ptr: u64,
        topk_weights_ptr: u64,
        w: usize,
        hidden_size: usize,
        route_scale: f32,
    ) -> CudaResult<()> {
        // Stage 1: 32 CTAs (128 warps = 1 warp/expert, uint4 coalesced!)
        self.gemv_bf16_fast_to_f32(stream, x_ptr, gate_w_ptr, logits_scratch_ptr, w, 128, hidden_size)?;
        // Stage 2: Exact top-8 selection + sigmoid + bias + route_scale
        let mut lg = logits_scratch_ptr;
        let mut gb = gate_bias_ptr;
        let mut ti = topk_indices_ptr;
        let mut tw = topk_weights_ptr;
        let mut wi = w as i32;
        let mut rs = route_scale;
        let mut params: [*mut c_void; 6] = [
            &mut lg as *mut _ as *mut c_void,
            &mut gb as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut tw as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void,
            &mut rs as *mut _ as *mut c_void,
        ];
        unsafe {
            self.router_select_fn
                .launch_pdl((w as u32, 1, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn message_gate_multi_fast(
        &self,
        stream: &CudaStream,
        h_ptrs: [u64; 3],
        msg_base: u64,
        down_ptrs: [u64; 3],
        forget_ptrs: [u64; 3],
        gain_ptrs: [u64; 3],
        concat_scratch: u64,
        z_scratch: u64,
        out_base: u64,
        w: usize,
        hidden_size: usize,
        rank: usize,
        num_ctrls: usize,
        eps: f32,
    ) -> CudaResult<()> {
        let mut h0 = h_ptrs[0]; let mut h1 = h_ptrs[1]; let mut h2 = h_ptrs[2];
        let mut mb = msg_base;
        let mut cc = concat_scratch;
        let mut wi = w as i32; let mut hs = hidden_size as i32;
        let mut nc = num_ctrls as i32; let mut ep = eps;
        let mut p1: [*mut c_void; 9] = [
            &mut h0 as *mut _ as *mut c_void, &mut h1 as *mut _ as *mut c_void, &mut h2 as *mut _ as *mut c_void,
            &mut mb as *mut _ as *mut c_void, &mut cc as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void, &mut hs as *mut _ as *mut c_void,
            &mut nc as *mut _ as *mut c_void, &mut ep as *mut _ as *mut c_void,
        ];
        unsafe {
            self.mg_norm_concat_fn.launch_pdl(
                (w as u32, num_ctrls as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut p1,
            )?;
        }

        let mut d0 = down_ptrs[0]; let mut d1 = down_ptrs[1]; let mut d2 = down_ptrs[2];
        let mut zs = z_scratch;
        let mut rk = rank as i32;
        let mut p2: [*mut c_void; 9] = [
            &mut cc as *mut _ as *mut c_void,
            &mut d0 as *mut _ as *mut c_void, &mut d1 as *mut _ as *mut c_void, &mut d2 as *mut _ as *mut c_void,
            &mut zs as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void, &mut hs as *mut _ as *mut c_void,
            &mut rk as *mut _ as *mut c_void, &mut nc as *mut _ as *mut c_void,
        ];
        unsafe {
            self.mg_down_multi_fn.launch_pdl(
                (rank.div_ceil(4) as u32, w as u32, num_ctrls as u32),
                (128, 1, 1),
                (2 * hidden_size * 2) as u32,
                stream,
                &mut p2,
            )?;
        }

        let mut f0 = forget_ptrs[0]; let mut f1 = forget_ptrs[1]; let mut f2 = forget_ptrs[2];
        let mut g0 = gain_ptrs[0]; let mut g1 = gain_ptrs[1]; let mut g2 = gain_ptrs[2];
        let mut ob = out_base;
        let mut p3: [*mut c_void; 16] = [
            &mut h0 as *mut _ as *mut c_void, &mut h1 as *mut _ as *mut c_void, &mut h2 as *mut _ as *mut c_void,
            &mut mb as *mut _ as *mut c_void, &mut zs as *mut _ as *mut c_void,
            &mut f0 as *mut _ as *mut c_void, &mut f1 as *mut _ as *mut c_void, &mut f2 as *mut _ as *mut c_void,
            &mut g0 as *mut _ as *mut c_void, &mut g1 as *mut _ as *mut c_void, &mut g2 as *mut _ as *mut c_void,
            &mut ob as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void, &mut hs as *mut _ as *mut c_void,
            &mut rk as *mut _ as *mut c_void, &mut nc as *mut _ as *mut c_void,
        ];
        unsafe {
            self.mg_apply_multi_fn.launch_pdl(
                (hidden_size.div_ceil(128) as u32, w as u32, num_ctrls as u32),
                (128, 1, 1),
                0,
                stream,
                &mut p3,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_attn_res_rmsnorm(
        &self,
        stream: &CudaStream,
        block_states: u64,
        partial_state: u64,
        queries: u64,
        nw: [u64; 3],
        out_f32: u64,
        out_bf: [u64; 3],
        out_h16_concat: u64,
        out_prescaled_h16: bool,
        w: usize,
        hidden_size: usize,
        num_blocks: usize,
        num_queries: usize,
        eps: f32,
    ) -> CudaResult<()> {
        self.fused_attn_res_rmsnorm_mode(
            stream, block_states, partial_state, queries, nw, out_f32, out_bf, out_h16_concat,
            if out_prescaled_h16 { 1 } else { 0 }, w, hidden_size, num_blocks, num_queries, eps,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_attn_res_rmsnorm_mode(
        &self,
        stream: &CudaStream,
        block_states: u64,
        partial_state: u64,
        queries: u64,
        nw: [u64; 3],
        out_f32: u64,
        out_bf: [u64; 3],
        out_h16_concat: u64,
        out_prescaled_mode: i32,
        w: usize,
        hidden_size: usize,
        num_blocks: usize,
        num_queries: usize,
        eps: f32,
    ) -> CudaResult<()> {
        let mut bs = block_states; let mut ps = partial_state; let mut q = queries;
        let mut nw0 = nw[0]; let mut nw1 = nw[1]; let mut nw2 = nw[2];
        let mut of = out_f32;
        let mut ob0 = out_bf[0]; let mut ob1 = out_bf[1]; let mut ob2 = out_bf[2];
        let mut ohc = out_h16_concat;
        let mut oph = out_prescaled_mode;
        let mut wi = w as i32; let mut hs = hidden_size as i32;
        let mut nb = num_blocks as i32; let mut nq = num_queries as i32; let mut ep = eps;
        let mut params: [*mut c_void; 17] = [
            &mut bs as *mut _ as *mut c_void, &mut ps as *mut _ as *mut c_void, &mut q as *mut _ as *mut c_void,
            &mut nw0 as *mut _ as *mut c_void, &mut nw1 as *mut _ as *mut c_void, &mut nw2 as *mut _ as *mut c_void,
            &mut of as *mut _ as *mut c_void,
            &mut ob0 as *mut _ as *mut c_void, &mut ob1 as *mut _ as *mut c_void, &mut ob2 as *mut _ as *mut c_void,
            &mut ohc as *mut _ as *mut c_void, &mut oph as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void, &mut hs as *mut _ as *mut c_void,
            &mut nb as *mut _ as *mut c_void, &mut nq as *mut _ as *mut c_void, &mut ep as *mut _ as *mut c_void,
        ];
        if num_queries == 1 && hidden_size == 2304 {
            let mut p288: [*mut c_void; 12] = [
                &mut bs as *mut _ as *mut c_void, &mut ps as *mut _ as *mut c_void, &mut q as *mut _ as *mut c_void,
                &mut nw0 as *mut _ as *mut c_void,
                &mut of as *mut _ as *mut c_void,
                &mut ob0 as *mut _ as *mut c_void,
                &mut ohc as *mut _ as *mut c_void, &mut oph as *mut _ as *mut c_void,
                &mut wi as *mut _ as *mut c_void, &mut hs as *mut _ as *mut c_void,
                &mut nb as *mut _ as *mut c_void, &mut ep as *mut _ as *mut c_void,
            ];
            return unsafe {
                self.fused_attn_res_rmsnorm_q1_288_fn.launch_pdl((w as u32, 1, 1), (288, 1, 1), 0, stream, &mut p288)
            };
        }
        unsafe {
            self.fused_attn_res_rmsnorm_fn.launch_pdl((w as u32, 1, 1), (576, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_cross_pass_and_attn_res(
        &self,
        stream: &CudaStream,
        prev_block: u64, prev_h: u64, cp_queries: u64, msgs_out: u64,
        block_states: u64, h_in: u64, attn_queries: u64, attn_res_out: u64,
        mg_concat: u64,
        w: usize, hidden_size: usize, num_blocks: usize, attn_nq: usize, eps: f32,
    ) -> CudaResult<()> {
        let mut pb = prev_block; let mut ph = prev_h; let mut cpq = cp_queries; let mut mo = msgs_out;
        let mut bs = block_states; let mut hi = h_in; let mut aq = attn_queries; let mut aro = attn_res_out;
        let mut mc = mg_concat;
        let mut wi = w as i32; let mut hs = hidden_size as i32;
        let mut nb = num_blocks as i32; let mut nq = attn_nq as i32; let mut ep = eps;
        let mut params: [*mut c_void; 14] = [
            &mut pb as *mut _ as *mut c_void, &mut ph as *mut _ as *mut c_void,
            &mut cpq as *mut _ as *mut c_void, &mut mo as *mut _ as *mut c_void,
            &mut bs as *mut _ as *mut c_void, &mut hi as *mut _ as *mut c_void,
            &mut aq as *mut _ as *mut c_void, &mut aro as *mut _ as *mut c_void,
            &mut mc as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void, &mut hs as *mut _ as *mut c_void,
            &mut nb as *mut _ as *mut c_void, &mut nq as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fused_cross_pass_and_attn_res_fn.launch_pdl((2, w as u32, 1), (288, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_multi_576_f32_to_bf16(
        &self,
        stream: &CudaStream,
        x_base: u64,
        nw: [u64; 3],
        out: [u64; 3],
        w: usize, hidden_size: usize, nc: usize, eps: f32,
    ) -> CudaResult<()> {
        self.rmsnorm_multi_576_f32_to_out(stream, x_base, nw, out, 0, w, hidden_size, nc, eps)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_multi_576_f32_to_out(
        &self,
        stream: &CudaStream,
        x_base: u64,
        nw: [u64; 3],
        out: [u64; 3],
        out_prescaled_mode: i32,
        w: usize, hidden_size: usize, nc: usize, eps: f32,
    ) -> CudaResult<()> {
        let mut xb = x_base;
        let mut nw0 = nw[0]; let mut nw1 = nw[1]; let mut nw2 = nw[2];
        let mut o0 = out[0]; let mut o1 = out[1]; let mut o2 = out[2];
        let mut oph = out_prescaled_mode;
        let mut wi = w as i32; let mut hs = hidden_size as i32; let mut nci = nc as i32; let mut ep = eps;
        let mut params: [*mut c_void; 12] = [
            &mut xb as *mut _ as *mut c_void,
            &mut nw0 as *mut _ as *mut c_void, &mut nw1 as *mut _ as *mut c_void, &mut nw2 as *mut _ as *mut c_void,
            &mut o0 as *mut _ as *mut c_void, &mut o1 as *mut _ as *mut c_void, &mut o2 as *mut _ as *mut c_void,
            &mut oph as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void, &mut hs as *mut _ as *mut c_void,
            &mut nci as *mut _ as *mut c_void, &mut ep as *mut _ as *mut c_void,
        ];
        unsafe {
            self.rmsnorm_multi_576_fn.launch_pdl((nc as u32, w as u32, 1), (288, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_qkvr_sconv_clip_kv_append(
        &self,
        stream: &CudaStream,
        q: u64, q_scale: u64,
        r: u64, r_scale: u64,
        k_raw: u64, k_hist: u64, k_sw: u64, k_dyn_w: u64,
        v_raw: u64, v_hist: u64, v_sw: u64, v_dyn_w: u64,
        pos_ids: u64, ancestors: u64,
        k_cache: u64, k_scales: u64,
        v_cache: u64, v_scales: u64,
        page_table: u64, ctrl: u64,
        w: usize, is_global: bool, ring_cap: usize,
        qk_thresh: f32, rel_thresh: f32, log_alpha: f32, log_n_floor: f32, eps: f32,
    ) -> CudaResult<()> {
        let mut qp = q; let mut qs = q_scale;
        let mut rp = r; let mut rs = r_scale;
        let mut kr = k_raw; let mut kh = k_hist; let mut ksw = k_sw; let mut kdw = k_dyn_w;
        let mut vr = v_raw; let mut vh = v_hist; let mut vsw = v_sw; let mut vdw = v_dyn_w;
        let mut pid = pos_ids; let mut anc = ancestors;
        let mut kc = k_cache; let mut ks = k_scales;
        let mut vc = v_cache; let mut vs = v_scales;
        let mut pt = page_table; let mut ct = ctrl;
        let mut wi = w as i32; let mut ig = if is_global { 1i32 } else { 0i32 }; let mut rc = ring_cap as i32;
        let mut qkt = qk_thresh; let mut rt = rel_thresh; let mut la = log_alpha; let mut lnf = log_n_floor; let mut ep = eps;
        let mut params: [*mut c_void; 28] = [
            &mut qp as *mut _ as *mut c_void, &mut qs as *mut _ as *mut c_void,
            &mut rp as *mut _ as *mut c_void, &mut rs as *mut _ as *mut c_void,
            &mut kr as *mut _ as *mut c_void, &mut kh as *mut _ as *mut c_void,
            &mut ksw as *mut _ as *mut c_void, &mut kdw as *mut _ as *mut c_void,
            &mut vr as *mut _ as *mut c_void, &mut vh as *mut _ as *mut c_void,
            &mut vsw as *mut _ as *mut c_void, &mut vdw as *mut _ as *mut c_void,
            &mut pid as *mut _ as *mut c_void, &mut anc as *mut _ as *mut c_void,
            &mut kc as *mut _ as *mut c_void, &mut ks as *mut _ as *mut c_void,
            &mut vc as *mut _ as *mut c_void, &mut vs as *mut _ as *mut c_void,
            &mut pt as *mut _ as *mut c_void, &mut ct as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void, &mut ig as *mut _ as *mut c_void, &mut rc as *mut _ as *mut c_void,
            &mut qkt as *mut _ as *mut c_void, &mut rt as *mut _ as *mut c_void,
            &mut la as *mut _ as *mut c_void, &mut lnf as *mut _ as *mut c_void, &mut ep as *mut _ as *mut c_void,
        ];
        let grid_x: u32 = if q == 0 { 16 } else { 40 };
        unsafe {
            self.fused_qkvr_kv_append_fn.launch_pdl((grid_x, w as u32, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_sconv4_resid_boundary(
        &self,
        stream: &CudaStream,
        x: u64, hist: u64, weight: u64, ancestors: u64,
        resid_in: u64, block_state_dst: u64, resid_out: u64, ctrl: u64,
        w: usize, hidden_size: usize,
    ) -> CudaResult<()> {
        let mut xp = x; let mut hp = hist; let mut wp = weight; let mut anc = ancestors;
        let mut ri = resid_in; let mut bsd = block_state_dst; let mut ro = resid_out; let mut ct = ctrl;
        let mut wi = w as i32; let mut hs = hidden_size as i32;
        let mut params: [*mut c_void; 10] = [
            &mut xp as *mut _ as *mut c_void, &mut hp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void, &mut anc as *mut _ as *mut c_void,
            &mut ri as *mut _ as *mut c_void, &mut bsd as *mut _ as *mut c_void,
            &mut ro as *mut _ as *mut c_void, &mut ct as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void, &mut hs as *mut _ as *mut c_void,
        ];
        unsafe {
            self.fused_sconv4_resid_fn.launch_pdl(
                (hidden_size.div_ceil(256) as u32, w as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn decode1_nvfp4_4bit_w13_direct(
        &self,
        stream: &CudaStream,
        x: u64, topk_indices: u64,
        logits_buf: u64, router_b: u64, topk_weights: u64, route_scale: f32,
        w13_packed: u64, w13_bases: u64, w13_offs: u64, w13_gs: u64,
        mid_out: u64,
        hidden_size: usize, inter_size: usize,
    ) -> CudaResult<()> {
        let mut xp = x; let mut ti = topk_indices;
        let mut lb = logits_buf; let mut rb = router_b; let mut tw = topk_weights; let mut rs = route_scale;
        let mut wp = w13_packed; let mut wb = w13_bases; let mut wo = w13_offs; let mut wg = w13_gs;
        let mut mo = mid_out; let mut hs = hidden_size as i32; let mut isz = inter_size as i32;
        let mut params: [*mut c_void; 13] = [
            &mut xp as *mut _ as *mut c_void, &mut ti as *mut _ as *mut c_void,
            &mut lb as *mut _ as *mut c_void, &mut rb as *mut _ as *mut c_void,
            &mut tw as *mut _ as *mut c_void, &mut rs as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void, &mut wb as *mut _ as *mut c_void,
            &mut wo as *mut _ as *mut c_void, &mut wg as *mut _ as *mut c_void,
            &mut mo as *mut _ as *mut c_void, &mut hs as *mut _ as *mut c_void, &mut isz as *mut _ as *mut c_void,
        ];
        unsafe {
            // 100%-active 72 x 8 = 576 CTAs x 128 threads (16 pairs/CTA, 4 lanes/row LDG.256 = 9 exact iters!)
            self.dec1_nvfp4_w13_direct_fn.launch_pdl(
                (inter_size.div_ceil(16) as u32, 8, 1),
                (128, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn decode1_nvfp4_4bit_w2_flat(
        &self,
        stream: &CudaStream,
        mid: u64, topk_indices: u64, topk_weights: u64,
        w2_packed: u64, w2_bases: u64, w2_offs: u64, w2_gs: u64,
        mlp_hist: u64, mlp_sconv: u64, ancestors: u64, resid_in: u64, h_out: u64, ctrl: u64,
        hidden_size: usize, inter_size: usize,
    ) -> CudaResult<()> {
        let mut mp = mid; let mut ti = topk_indices; let mut tw = topk_weights;
        let mut wp = w2_packed; let mut wb = w2_bases; let mut wo = w2_offs; let mut wg = w2_gs;
        let mut mh = mlp_hist; let mut ms = mlp_sconv; let mut anc = ancestors;
        let mut ri = resid_in; let mut ho = h_out; let mut ct = ctrl;
        let mut hs = hidden_size as i32; let mut isz = inter_size as i32;
        let mut params: [*mut c_void; 15] = [
            &mut mp as *mut _ as *mut c_void, &mut ti as *mut _ as *mut c_void, &mut tw as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void, &mut wb as *mut _ as *mut c_void,
            &mut wo as *mut _ as *mut c_void, &mut wg as *mut _ as *mut c_void,
            &mut mh as *mut _ as *mut c_void, &mut ms as *mut _ as *mut c_void, &mut anc as *mut _ as *mut c_void,
            &mut ri as *mut _ as *mut c_void, &mut ho as *mut _ as *mut c_void, &mut ct as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void, &mut isz as *mut _ as *mut c_void,
        ];
        unsafe {
            // 100%-active 576 CTAs (4 EXACT rows/CTA, 0% idle!)
            self.dec1_nvfp4_w2_flat_fn.launch_pdl(
                (hidden_size.div_ceil(4) as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn decode1_mxfp8_w13_direct(
        &self,
        stream: &CudaStream,
        x: u64, topk_indices: u64,
        logits_buf: u64, router_b: u64, topk_weights: u64, route_scale: f32,
        w13_e4m3: u64, w13_ue8m0: u64,
        mid_out: u64,
        hidden_size: usize, inter_size: usize,
    ) -> CudaResult<()> {
        let mut xp = x; let mut ti = topk_indices;
        let mut lb = logits_buf; let mut rb = router_b; let mut tw = topk_weights; let mut rs = route_scale;
        let mut wq = w13_e4m3; let mut ws = w13_ue8m0;
        let mut mo = mid_out; let mut hs = hidden_size as i32; let mut isz = inter_size as i32;
        let mut params: [*mut c_void; 11] = [
            &mut xp as *mut _ as *mut c_void, &mut ti as *mut _ as *mut c_void,
            &mut lb as *mut _ as *mut c_void, &mut rb as *mut _ as *mut c_void,
            &mut tw as *mut _ as *mut c_void, &mut rs as *mut _ as *mut c_void,
            &mut wq as *mut _ as *mut c_void, &mut ws as *mut _ as *mut c_void,
            &mut mo as *mut _ as *mut c_void, &mut hs as *mut _ as *mut c_void, &mut isz as *mut _ as *mut c_void,
        ];
        unsafe {
            self.dec1_mxfp8_w13_direct_fn.launch_pdl(
                (inter_size.div_ceil(16) as u32, 8, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn decode1_mxfp8_w2_flat(
        &self,
        stream: &CudaStream,
        mid: u64, topk_indices: u64, topk_weights: u64,
        w2_e4m3: u64, w2_ue8m0: u64,
        mlp_hist: u64, mlp_sconv: u64, ancestors: u64, resid_in: u64, h_out: u64, ctrl: u64,
        hidden_size: usize, inter_size: usize,
    ) -> CudaResult<()> {
        let mut mp = mid; let mut ti = topk_indices; let mut tw = topk_weights;
        let mut wq = w2_e4m3; let mut ws = w2_ue8m0;
        let mut mh = mlp_hist; let mut ms = mlp_sconv; let mut anc = ancestors;
        let mut ri = resid_in; let mut ho = h_out; let mut ct = ctrl;
        let mut hs = hidden_size as i32; let mut isz = inter_size as i32;
        let mut params: [*mut c_void; 13] = [
            &mut mp as *mut _ as *mut c_void, &mut ti as *mut _ as *mut c_void, &mut tw as *mut _ as *mut c_void,
            &mut wq as *mut _ as *mut c_void, &mut ws as *mut _ as *mut c_void,
            &mut mh as *mut _ as *mut c_void, &mut ms as *mut _ as *mut c_void, &mut anc as *mut _ as *mut c_void,
            &mut ri as *mut _ as *mut c_void, &mut ho as *mut _ as *mut c_void, &mut ct as *mut _ as *mut c_void,
            &mut hs as *mut _ as *mut c_void, &mut isz as *mut _ as *mut c_void,
        ];
        unsafe {
            self.dec1_mxfp8_w2_flat_fn.launch_pdl(
                (hidden_size.div_ceil(4) as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_rowfp8_h2_w1_bf16(
        &self,
        stream: &CudaStream,
        x: u64, w_e4m3: u64, row_scales: u64, out: u64,
        n: usize, k: usize,
    ) -> CudaResult<()> {
        self.gemv_rowfp8_h2_w1_sconv_resid(stream, x, w_e4m3, row_scales, 0, 0, 0, 0, 0, 0, 0, out, 0, 0, 0, 0, 0, n, k)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_rowfp8_h2_w1_sconv_resid(
        &self,
        stream: &CudaStream,
        x: u64, w_e4m3: u64, row_scales: u64,
        attn_hist: u64, attn_sconv: u64, ancestors: u64, resid_in: u64, block_state_dst: u64, resid_out: u64, ctrl: u64,
        out_bf16: u64,
        k_raw: u64, k_hist: u64, v_raw: u64, v_hist: u64,
        clear_sum_sq: u64,
        n: usize, k: usize,
    ) -> CudaResult<()> {
        let mut xp = x; let mut wq = w_e4m3; let mut rs = row_scales;
        let mut ah = attn_hist; let mut asc = attn_sconv; let mut anc = ancestors;
        let mut ri = resid_in; let mut bsd = block_state_dst; let mut ro = resid_out; let mut ct = ctrl;
        let mut ob = out_bf16;
        let mut kr = k_raw; let mut kh = k_hist; let mut vr = v_raw; let mut vh = v_hist;
        let mut cs = clear_sum_sq;
        let mut ni = n as i32; let mut ki = k as i32;
        let mut params: [*mut c_void; 18] = [
            &mut xp as *mut _ as *mut c_void, &mut wq as *mut _ as *mut c_void, &mut rs as *mut _ as *mut c_void,
            &mut ah as *mut _ as *mut c_void, &mut asc as *mut _ as *mut c_void, &mut anc as *mut _ as *mut c_void,
            &mut ri as *mut _ as *mut c_void, &mut bsd as *mut _ as *mut c_void, &mut ro as *mut _ as *mut c_void,
            &mut ct as *mut _ as *mut c_void, &mut ob as *mut _ as *mut c_void,
            &mut kr as *mut _ as *mut c_void, &mut kh as *mut _ as *mut c_void,
            &mut vr as *mut _ as *mut c_void, &mut vh as *mut _ as *mut c_void,
            &mut cs as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void, &mut ki as *mut _ as *mut c_void,
        ];
        unsafe {
            // ZERO-SMEM L1-resident, 1 warp/row, 4 rows/CTA -> 576 CTAs x 128 threads (3.39 waves on 170 SMs!)
            self.gemv_rowfp8_h2_w1_bf16_fn.launch_pdl(
                (n.div_ceil(4) as u32, 1, 1), (128, 1, 1), 0, stream, &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_rowfp8_h2_w1_f32(
        &self,
        stream: &CudaStream,
        x: u64, w_e4m3: u64, row_scales: u64, softcap: f32, out: u64,
        n: usize, k: usize,
    ) -> CudaResult<()> {
        let mut xp = x; let mut wq = w_e4m3; let mut rs = row_scales; let mut sc = softcap; let mut o = out;
        let mut ni = n as i32; let mut ki = k as i32;
        let mut params: [*mut c_void; 7] = [
            &mut xp as *mut _ as *mut c_void, &mut wq as *mut _ as *mut c_void,
            &mut rs as *mut _ as *mut c_void, &mut sc as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void, &mut ni as *mut _ as *mut c_void, &mut ki as *mut _ as *mut c_void,
        ];
        let smem = ((k / 16) * 9 * 4) as u32;
        unsafe {
            self.gemv_rowfp8_h2_w1_f32_fn.launch_pdl(
                (n.div_ceil(16) as u32, 1, 1), (128, 1, 1), smem, stream, &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_nvfp4_h2_w1_f32(
        &self,
        stream: &CudaStream,
        x: u64, w_packed: u64, w_bases: u64, w_offs: u64,
        global_scale: f32, softcap: f32, out: u64, n: usize, k: usize,
    ) -> CudaResult<()> {
        let mut xp = x; let mut wp = w_packed; let mut wb = w_bases; let mut wo = w_offs;
        let mut gs = global_scale; let mut sc = softcap; let mut o = out;
        let mut ni = n as i32; let mut ki = k as i32;
        let mut params: [*mut c_void; 9] = [
            &mut xp as *mut _ as *mut c_void, &mut wp as *mut _ as *mut c_void,
            &mut wb as *mut _ as *mut c_void, &mut wo as *mut _ as *mut c_void,
            &mut gs as *mut _ as *mut c_void, &mut sc as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void, &mut ni as *mut _ as *mut c_void, &mut ki as *mut _ as *mut c_void,
        ];
        unsafe {
            self.gemv_nvfp4_h2_w1_f32_fn.launch_pdl(
                (n.div_ceil(16) as u32, 1, 1), (128, 1, 1), 0, stream, &mut params,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_attn_proj_rowfp8_h2_w1(
        &self,
        stream: &CudaStream,
        xq: u64, xk: u64, xv: u64,
        x_is_prescaled_h16: bool,
        f32_q: u64, mg_sum_sq: u64, nw_q: u64, nw_k: u64, nw_v: u64, eps: f32,
        wq_q: u64, wq_s: u64, wk_q: u64, wk_s: u64, wv_q: u64, wv_s: u64, wg_q: u64, wg_s: u64,
        wr_q: u64, wr_s: u64, ws_bf16: u64,
        k_proj_bf16: u64, v_proj_bf16: u64,
        out_q: u64, out_k: u64, out_v: u64, out_gate: u64, out_r: u64, out_sinks: u64,
        out_dyn_k: u64, out_dyn_v: u64,
    ) -> CudaResult<()> {
        let mut xqp = xq; let mut xkp = xk; let mut xvp = xv;
        let mut xph = if x_is_prescaled_h16 { 1i32 } else { 0i32 };
        let mut f3q = f32_q; let mut mss = mg_sum_sq; let mut nwq = nw_q; let mut nwk = nw_k; let mut nwv = nw_v; let mut ep = eps;
        let mut wqq = wq_q; let mut wqs = wq_s; let mut wkq = wk_q; let mut wks = wk_s;
        let mut wvq = wv_q; let mut wvs = wv_s; let mut wgq = wg_q; let mut wgs = wg_s;
        let mut wrq = wr_q; let mut wrs = wr_s; let mut ws = ws_bf16;
        let mut kp = k_proj_bf16; let mut vp = v_proj_bf16;
        let mut oq = out_q; let mut ok = out_k; let mut ov = out_v;
        let mut og = out_gate; let mut or_ = out_r; let mut os = out_sinks;
        let mut odk = out_dyn_k; let mut odv = out_dyn_v;
        let mut params: [*mut c_void; 31] = [
            &mut xqp as *mut _ as *mut c_void, &mut xkp as *mut _ as *mut c_void, &mut xvp as *mut _ as *mut c_void,
            &mut xph as *mut _ as *mut c_void,
            &mut f3q as *mut _ as *mut c_void, &mut mss as *mut _ as *mut c_void,
            &mut nwq as *mut _ as *mut c_void, &mut nwk as *mut _ as *mut c_void, &mut nwv as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
            &mut wqq as *mut _ as *mut c_void, &mut wqs as *mut _ as *mut c_void,
            &mut wkq as *mut _ as *mut c_void, &mut wks as *mut _ as *mut c_void,
            &mut wvq as *mut _ as *mut c_void, &mut wvs as *mut _ as *mut c_void,
            &mut wgq as *mut _ as *mut c_void, &mut wgs as *mut _ as *mut c_void,
            &mut wrq as *mut _ as *mut c_void, &mut wrs as *mut _ as *mut c_void,
            &mut ws as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,  &mut vp as *mut _ as *mut c_void,
            &mut oq as *mut _ as *mut c_void,  &mut ok as *mut _ as *mut c_void,
            &mut ov as *mut _ as *mut c_void,  &mut og as *mut _ as *mut c_void,
            &mut or_ as *mut _ as *mut c_void, &mut os as *mut _ as *mut c_void,
            &mut odk as *mut _ as *mut c_void, &mut odv as *mut _ as *mut c_void,
        ];
        let grid_x: u32 = if k_proj_bf16 != 0 { 547 } else { 539 };
        unsafe {
            // 100%-active 539/547 CTAs x 128 threads (16 EXACT rows/CTA, 8 lanes/row LDG.256 -> 9 exact iters!)
            self.fused_attn_proj_rowfp8_h2_w1_fn.launch_pdl((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_decode_short_fused_qkvr_global(
        &self,
        stream: &CudaStream,
        q_raw: u64, q_clip_sc: u64, r_raw: u64, r_clip_sc: u64,
        k_raw: u64, k_hist: u64, k_sw: u64, k_dyn_w: u64,
        v_raw: u64, v_hist: u64, v_sw: u64, v_dyn_w: u64,
        rel_proj_t: u64, sinks: u64,
        k_pages: u64, k_scales: u64, v_pages: u64, v_scales: u64,
        page_table: u64, q_pos_ids: u64, ancestors: u64,
        gate_attn: u64, out: u64,
        rel_extent: usize, qk_thresh: f32, rel_thresh: f32, log_alpha: f32, log_n_floor: f32, eps: f32,
        out_h16_scale: f32,
    ) -> CudaResult<()> {
        let mut qr = q_raw; let mut qc = q_clip_sc; let mut rr = r_raw; let mut rc = r_clip_sc;
        let mut kr = k_raw; let mut kh = k_hist; let mut ksw = k_sw; let mut kdw = k_dyn_w;
        let mut vr = v_raw; let mut vh = v_hist; let mut vsw = v_sw; let mut vdw = v_dyn_w;
        let mut rpt = rel_proj_t; let mut sn = sinks;
        let mut kp = k_pages; let mut ks = k_scales; let mut vp = v_pages; let mut vs = v_scales;
        let mut pt = page_table; let mut qp = q_pos_ids; let mut anc = ancestors;
        let mut ga = gate_attn; let mut o = out;
        let mut re = rel_extent as i32;
        let mut qkt = qk_thresh; let mut rt = rel_thresh; let mut la = log_alpha; let mut lnf = log_n_floor; let mut ep = eps;
        let mut ohs = out_h16_scale;
        let mut params: [*mut c_void; 30] = [
            &mut qr as *mut _ as *mut c_void, &mut qc as *mut _ as *mut c_void,
            &mut rr as *mut _ as *mut c_void, &mut rc as *mut _ as *mut c_void,
            &mut kr as *mut _ as *mut c_void, &mut kh as *mut _ as *mut c_void,
            &mut ksw as *mut _ as *mut c_void, &mut kdw as *mut _ as *mut c_void,
            &mut vr as *mut _ as *mut c_void, &mut vh as *mut _ as *mut c_void,
            &mut vsw as *mut _ as *mut c_void, &mut vdw as *mut _ as *mut c_void,
            &mut rpt as *mut _ as *mut c_void, &mut sn as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void, &mut ks as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void, &mut vs as *mut _ as *mut c_void,
            &mut pt as *mut _ as *mut c_void, &mut qp as *mut _ as *mut c_void, &mut anc as *mut _ as *mut c_void,
            &mut ga as *mut _ as *mut c_void, &mut o as *mut _ as *mut c_void,
            &mut re as *mut _ as *mut c_void,
            &mut qkt as *mut _ as *mut c_void, &mut rt as *mut _ as *mut c_void,
            &mut la as *mut _ as *mut c_void, &mut lnf as *mut _ as *mut c_void, &mut ep as *mut _ as *mut c_void,
            &mut ohs as *mut _ as *mut c_void,
        ];
        unsafe {
            self.short_fused_global_fn.launch_pdl((24, 1, 1), (512, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_decode_short_fused_qkvr_swa(
        &self,
        stream: &CudaStream,
        q_raw: u64, q_clip_sc: u64, r_raw: u64, r_clip_sc: u64,
        k_raw: u64, k_hist: u64, k_sw: u64,
        v_raw: u64, v_hist: u64, v_sw: u64,
        rel_proj_t: u64, sinks: u64,
        k_ring: u64, k_scales: u64, v_ring: u64, v_scales: u64,
        q_pos_ids: u64, ancestors: u64,
        gate_attn: u64, out: u64,
        window_size: usize, ring_cap: usize, rel_extent: usize,
        qk_thresh: f32, rel_thresh: f32, eps: f32, out_h16_scale: f32,
    ) -> CudaResult<()> {
        let mut qr = q_raw; let mut qc = q_clip_sc; let mut rr = r_raw; let mut rc = r_clip_sc;
        let mut kr = k_raw; let mut kh = k_hist; let mut ksw = k_sw;
        let mut vr = v_raw; let mut vh = v_hist; let mut vsw = v_sw;
        let mut rpt = rel_proj_t; let mut sn = sinks;
        let mut kp = k_ring; let mut ks = k_scales; let mut vp = v_ring; let mut vs = v_scales;
        let mut qp = q_pos_ids; let mut anc = ancestors;
        let mut ga = gate_attn; let mut o = out;
        let mut ws = window_size as i32; let mut rcap = ring_cap as i32; let mut re = rel_extent as i32;
        let mut qkt = qk_thresh; let mut rt = rel_thresh; let mut ep = eps; let mut ohs = out_h16_scale;
        let mut params: [*mut c_void; 27] = [
            &mut qr as *mut _ as *mut c_void, &mut qc as *mut _ as *mut c_void,
            &mut rr as *mut _ as *mut c_void, &mut rc as *mut _ as *mut c_void,
            &mut kr as *mut _ as *mut c_void, &mut kh as *mut _ as *mut c_void, &mut ksw as *mut _ as *mut c_void,
            &mut vr as *mut _ as *mut c_void, &mut vh as *mut _ as *mut c_void, &mut vsw as *mut _ as *mut c_void,
            &mut rpt as *mut _ as *mut c_void, &mut sn as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void, &mut ks as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void, &mut vs as *mut _ as *mut c_void,
            &mut qp as *mut _ as *mut c_void, &mut anc as *mut _ as *mut c_void,
            &mut ga as *mut _ as *mut c_void, &mut o as *mut _ as *mut c_void,
            &mut ws as *mut _ as *mut c_void, &mut rcap as *mut _ as *mut c_void, &mut re as *mut _ as *mut c_void,
            &mut qkt as *mut _ as *mut c_void, &mut rt as *mut _ as *mut c_void, &mut ep as *mut _ as *mut c_void,
            &mut ohs as *mut _ as *mut c_void,
        ];
        unsafe {
            self.short_fused_swa_fn.launch_pdl((24, 1, 1), (512, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn router_matvec_w1(
        &self,
        stream: &CudaStream,
        x: u64, f32_src: u64, mg_sum_sq: u64, mlp_norm: u64, xq_out: u64, eps: f32,
        router_w: u64, logits_buf: u64,
    ) -> CudaResult<()> {
        let mut xp = x; let mut fs = f32_src; let mut mss = mg_sum_sq; let mut mn = mlp_norm; let mut xo = xq_out; let mut ep = eps;
        let mut rw = router_w; let mut lb = logits_buf;
        let mut params: [*mut c_void; 8] = [
            &mut xp as *mut _ as *mut c_void, &mut fs as *mut _ as *mut c_void,
            &mut mss as *mut _ as *mut c_void, &mut mn as *mut _ as *mut c_void,
            &mut xo as *mut _ as *mut c_void, &mut ep as *mut _ as *mut c_void,
            &mut rw as *mut _ as *mut c_void, &mut lb as *mut _ as *mut c_void,
        ];
        unsafe {
            // ZERO-SMEM, ZERO-FENCE, ZERO-ATOMIC 64 CTAs x 128 threads (2 experts/CTA, 64 lanes/expert!)
            self.router_matvec_w1_fn.launch_pdl((64, 1, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_router_topk8_w1(
        &self,
        stream: &CudaStream,
        x: u64, f32_src: u64, mg_sum_sq: u64, mlp_norm: u64, xq_out: u64, eps: f32,
        router_w: u64, router_b: u64,
        logits_buf: u64, done_cnt: u64, topk_idx: u64, topk_w: u64, route_scale: f32,
    ) -> CudaResult<()> {
        let mut xp = x; let mut fs = f32_src; let mut mss = mg_sum_sq; let mut mn = mlp_norm; let mut xo = xq_out; let mut ep = eps;
        let mut rw = router_w; let mut rb = router_b;
        let mut lb = logits_buf; let mut dc = done_cnt; let mut ti = topk_idx; let mut tw = topk_w;
        let mut rs = route_scale;
        let mut params: [*mut c_void; 13] = [
            &mut xp as *mut _ as *mut c_void, &mut fs as *mut _ as *mut c_void,
            &mut mss as *mut _ as *mut c_void, &mut mn as *mut _ as *mut c_void,
            &mut xo as *mut _ as *mut c_void, &mut ep as *mut _ as *mut c_void,
            &mut rw as *mut _ as *mut c_void, &mut rb as *mut _ as *mut c_void,
            &mut lb as *mut _ as *mut c_void, &mut dc as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void, &mut tw as *mut _ as *mut c_void,
            &mut rs as *mut _ as *mut c_void,
        ];
        unsafe {
            // 16 CTAs x 256 threads (8 experts/CTA, only 16 atomics!)
            self.fused_router_w1_fn.launch_pdl((16, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn message_gate_multi_rowfp8(
        &self,
        stream: &CudaStream,
        h_ptrs: [u64; 3],
        msg_base: u64,
        down_q: [u64; 3], down_s: [u64; 3],
        forget_q: [u64; 3], forget_s: [u64; 3],
        gain_q: [u64; 3], gain_s: [u64; 3],
        concat_scratch: u64,
        z_scratch: u64,
        out_base: u64,
        mg_sum_sq: u64,
        skip_norm_concat: bool,
        w: usize, hidden_size: usize, rank: usize, num_ctrls: usize, eps: f32,
    ) -> CudaResult<()> {
        let mut h0 = h_ptrs[0]; let mut h1 = h_ptrs[1]; let mut h2 = h_ptrs[2];
        let mut mb = msg_base; let mut cc = concat_scratch;
        let mut wi = w as i32; let mut hs = hidden_size as i32;
        let mut nc = num_ctrls as i32; let mut ep = eps;
        if !skip_norm_concat {
            let mut p1: [*mut c_void; 9] = [
                &mut h0 as *mut _ as *mut c_void, &mut h1 as *mut _ as *mut c_void, &mut h2 as *mut _ as *mut c_void,
                &mut mb as *mut _ as *mut c_void, &mut cc as *mut _ as *mut c_void,
                &mut wi as *mut _ as *mut c_void, &mut hs as *mut _ as *mut c_void,
                &mut nc as *mut _ as *mut c_void, &mut ep as *mut _ as *mut c_void,
            ];
            unsafe {
                self.mg_norm_concat_576_fn.launch_pdl((num_ctrls as u32, w as u32, 1), (576, 1, 1), 0, stream, &mut p1)?;
            }
        }

        let mut d0q = down_q[0]; let mut d0s = down_s[0];
        let mut d1q = down_q[1]; let mut d1s = down_s[1];
        let mut d2q = down_q[2]; let mut d2s = down_s[2];
        let mut zs = z_scratch; let mut mss = mg_sum_sq;
        let mut rk = rank as i32; let mut iph = if skip_norm_concat { 1i32 } else { 0i32 };
        let mut p2: [*mut c_void; 14] = [
            &mut cc as *mut _ as *mut c_void,
            &mut d0q as *mut _ as *mut c_void, &mut d0s as *mut _ as *mut c_void,
            &mut d1q as *mut _ as *mut c_void, &mut d1s as *mut _ as *mut c_void,
            &mut d2q as *mut _ as *mut c_void, &mut d2s as *mut _ as *mut c_void,
            &mut zs as *mut _ as *mut c_void, &mut mss as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void, &mut hs as *mut _ as *mut c_void,
            &mut rk as *mut _ as *mut c_void, &mut nc as *mut _ as *mut c_void,
            &mut iph as *mut _ as *mut c_void,
        ];
        unsafe {
            self.mg_down_rowfp8_fn.launch_pdl((rank as u32, num_ctrls as u32, w as u32), (96, 1, 1), 0, stream, &mut p2)?;
        }

        let mut f0q = forget_q[0]; let mut f0s = forget_s[0];
        let mut f1q = forget_q[1]; let mut f1s = forget_s[1];
        let mut f2q = forget_q[2]; let mut f2s = forget_s[2];
        let mut g0q = gain_q[0]; let mut g0s = gain_s[0];
        let mut g1q = gain_q[1]; let mut g1s = gain_s[1];
        let mut g2q = gain_q[2]; let mut g2s = gain_s[2];
        let mut ob = out_base;
        let mut p3: [*mut c_void; 23] = [
            &mut h0 as *mut _ as *mut c_void, &mut h1 as *mut _ as *mut c_void, &mut h2 as *mut _ as *mut c_void,
            &mut mb as *mut _ as *mut c_void, &mut zs as *mut _ as *mut c_void,
            &mut f0q as *mut _ as *mut c_void, &mut f0s as *mut _ as *mut c_void,
            &mut f1q as *mut _ as *mut c_void, &mut f1s as *mut _ as *mut c_void,
            &mut f2q as *mut _ as *mut c_void, &mut f2s as *mut _ as *mut c_void,
            &mut g0q as *mut _ as *mut c_void, &mut g0s as *mut _ as *mut c_void,
            &mut g1q as *mut _ as *mut c_void, &mut g1s as *mut _ as *mut c_void,
            &mut g2q as *mut _ as *mut c_void, &mut g2s as *mut _ as *mut c_void,
            &mut ob as *mut _ as *mut c_void, &mut mss as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void, &mut hs as *mut _ as *mut c_void,
            &mut rk as *mut _ as *mut c_void, &mut nc as *mut _ as *mut c_void,
        ];
        unsafe {
            self.mg_apply_rowfp8_fn.launch_pdl(
                (hidden_size.div_ceil(32) as u32, num_ctrls as u32, w as u32),
                (128, 1, 1),
                0,
                stream,
                &mut p3,
            )
        }
    }

    pub fn pass_reset_copy_3x(
        &self,
        stream: &CudaStream,
        prev_block: u64, block_src: u64, prev_h: u64, h: u64, pre_loop_h: u64, w: usize,
    ) -> CudaResult<()> {
        let mut pb = prev_block; let mut bs = block_src; let mut ph = prev_h; let mut hv = h; let mut pl = pre_loop_h;
        let mut wi = w as i32;
        let mut params: [*mut c_void; 6] = [
            &mut pb as *mut _ as *mut c_void, &mut bs as *mut _ as *mut c_void,
            &mut ph as *mut _ as *mut c_void, &mut hv as *mut _ as *mut c_void,
            &mut pl as *mut _ as *mut c_void, &mut wi as *mut _ as *mut c_void,
        ];
        unsafe { self.pass_reset_copy_3x_fn.launch_pdl((w as u32, 1, 1), (576, 1, 1), 0, stream, &mut params) }
    }

    // ==================== Phase 2.5 High-BW Batch Decode (W = 2..16) ====================

    #[allow(clippy::too_many_arguments)]
    pub fn fused_attn_proj_rowfp8_h2_batch(
        &self,
        stream: &CudaStream,
        xq: u64, xk: u64, xv: u64,
        wq_q: u64, wq_s: u64, wk_q: u64, wk_s: u64,
        wv_q: u64, wv_s: u64, wg_q: u64, wg_s: u64,
        wr_q: u64, wr_s: u64, ws_bf16: u64,
        k_proj_bf16: u64, v_proj_bf16: u64,
        out_q: u64, out_k: u64, out_v: u64, out_gate: u64,
        out_r: u64, out_sinks: u64, out_dyn_k: u64, out_dyn_v: u64,
        w: usize,
    ) -> CudaResult<()> {
        let mut xqp = xq; let mut xkp = xk; let mut xvp = xv;
        let mut wqq = wq_q; let mut wqs = wq_s; let mut wkq = wk_q; let mut wks = wk_s;
        let mut wvq = wv_q; let mut wvs = wv_s; let mut wgq = wg_q; let mut wgs = wg_s;
        let mut wrq = wr_q; let mut wrs = wr_s; let mut wsb = ws_bf16;
        let mut kpb = k_proj_bf16; let mut vpb = v_proj_bf16;
        let mut oq = out_q; let mut ok = out_k; let mut ov = out_v; let mut og = out_gate;
        let mut or = out_r; let mut os = out_sinks; let mut odk = out_dyn_k; let mut odv = out_dyn_v;
        let mut wi = w as i32;
        let mut params: [*mut c_void; 25] = [
            &mut xqp as *mut _ as *mut c_void, &mut xkp as *mut _ as *mut c_void, &mut xvp as *mut _ as *mut c_void,
            &mut wqq as *mut _ as *mut c_void, &mut wqs as *mut _ as *mut c_void,
            &mut wkq as *mut _ as *mut c_void, &mut wks as *mut _ as *mut c_void,
            &mut wvq as *mut _ as *mut c_void, &mut wvs as *mut _ as *mut c_void,
            &mut wgq as *mut _ as *mut c_void, &mut wgs as *mut _ as *mut c_void,
            &mut wrq as *mut _ as *mut c_void, &mut wrs as *mut _ as *mut c_void,
            &mut wsb as *mut _ as *mut c_void, &mut kpb as *mut _ as *mut c_void, &mut vpb as *mut _ as *mut c_void,
            &mut oq as *mut _ as *mut c_void, &mut ok as *mut _ as *mut c_void, &mut ov as *mut _ as *mut c_void,
            &mut og as *mut _ as *mut c_void, &mut or as *mut _ as *mut c_void, &mut os as *mut _ as *mut c_void,
            &mut odk as *mut _ as *mut c_void, &mut odv as *mut _ as *mut c_void, &mut wi as *mut _ as *mut c_void,
        ];
        let grid_x: u32 = if k_proj_bf16 != 0 { 279 } else { 271 };
        let (f, grid_y, block_x) = if w <= 8 {
            (&self.batch_attn_proj_rowfp8_w8_fn, 1u32, 128u32)
        } else if w <= 16 {
            (&self.batch_attn_proj_rowfp8_w16_fn, 1u32, 128u32)
        } else {
            (&self.batch_attn_proj_rowfp8_w32_fn, w.div_ceil(32) as u32, 128u32)
        };
        unsafe { f.launch_pdl((grid_x, grid_y, 1), (block_x, 1, 1), 0, stream, &mut params) }
    }

    /// Pure FP16 TC RowFP8 `wo` -> BF16 `[W, N]` (`W <= 32`, 1 weight read, 0 spills!).
    #[allow(clippy::too_many_arguments)]
    pub fn wo_rowfp8_h2_batch_bf16(
        &self,
        stream: &CudaStream,
        x_h16: u64,
        w_e4m3: u64,
        row_scales: u64,
        out_bf16: u64,
        w: usize,
        n: usize,
        k: usize,
    ) -> CudaResult<()> {
        let mut x = x_h16;
        let mut wq = w_e4m3;
        let mut rs = row_scales;
        let mut o = out_bf16;
        let mut wi = w as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut params: [*mut c_void; 7] = [
            &mut x as *mut _ as *mut c_void,
            &mut wq as *mut _ as *mut c_void,
            &mut rs as *mut _ as *mut c_void,
            &mut o as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        let (f, grid_y) = if w <= 16 {
            (&self.batch_wo_rowfp8_bf16_w16_fn, 1u32)
        } else {
            (&self.batch_wo_rowfp8_bf16_w32_fn, w.div_ceil(32) as u32)
        };
        unsafe { f.launch_pdl((n.div_ceil(16) as u32, grid_y, 1), (256, 1, 1), 0, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn wo_rowfp8_h2_batch_sconv_resid(
        &self,
        stream: &CudaStream,
        x_h16: u64, w_e4m3: u64, row_scales: u64,
        attn_hist: u64, attn_sconv: u64, ancestors: u64,
        resid_in: u64, block_state_dst: u64, resid_out: u64, ctrl: u64,
        k_raw: u64, k_hist: u64, v_raw: u64, v_hist: u64,
        w: usize, n: usize, k: usize,
    ) -> CudaResult<()> {
        self.wo_rowfp8_h2_batch_sconv_resid_ex(
            stream, x_h16, w_e4m3, row_scales, attn_hist, attn_sconv, ancestors,
            resid_in, block_state_dst, resid_out, ctrl, k_raw, k_hist, v_raw, v_hist,
            0, w, n, k,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn wo_rowfp8_h2_batch_sconv_resid_ex(
        &self,
        stream: &CudaStream,
        x_h16: u64, w_e4m3: u64, row_scales: u64,
        attn_hist: u64, attn_sconv: u64, ancestors: u64,
        resid_in: u64, block_state_dst: u64, resid_out: u64, ctrl: u64,
        k_raw: u64, k_hist: u64, v_raw: u64, v_hist: u64,
        visit_tape: u64,
        w: usize, n: usize, k: usize,
    ) -> CudaResult<()> {
        let mut x = x_h16; let mut wq = w_e4m3; let mut rs = row_scales;
        let mut ah = attn_hist; let mut asc = attn_sconv; let mut anc = ancestors;
        let mut ri = resid_in; let mut bsd = block_state_dst; let mut ro = resid_out; let mut ct = ctrl;
        let mut kr = k_raw; let mut kh = k_hist; let mut vr = v_raw; let mut vh = v_hist;
        let mut vt = visit_tape;
        let mut wi = w as i32; let mut ni = n as i32; let mut ki = k as i32;
        let mut params: [*mut c_void; 18] = [
            &mut x as *mut _ as *mut c_void, &mut wq as *mut _ as *mut c_void, &mut rs as *mut _ as *mut c_void,
            &mut ah as *mut _ as *mut c_void, &mut asc as *mut _ as *mut c_void, &mut anc as *mut _ as *mut c_void,
            &mut ri as *mut _ as *mut c_void, &mut bsd as *mut _ as *mut c_void, &mut ro as *mut _ as *mut c_void,
            &mut ct as *mut _ as *mut c_void, &mut kr as *mut _ as *mut c_void, &mut kh as *mut _ as *mut c_void,
            &mut vr as *mut _ as *mut c_void, &mut vh as *mut _ as *mut c_void, &mut vt as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void, &mut ni as *mut _ as *mut c_void, &mut ki as *mut _ as *mut c_void,
        ];
        let f = if w <= 8 { &self.batch_wo_rowfp8_w8_sconv_fn } else { &self.batch_wo_rowfp8_w16_sconv_fn };
        unsafe { f.launch_pdl((n.div_ceil(16) as u32, 1, 1), (512, 1, 1), 0, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_rowfp8_h2_batch(
        &self,
        stream: &CudaStream,
        x_h16: u64, w_e4m3: u64, row_scales: u64, softcap: f32, out: u64,
        w: usize, n: usize, k: usize,
    ) -> CudaResult<()> {
        if w == 0 || w > 32 {
            return Err(crate::ffi::CudaError::InvalidArgument(format!(
                "lm_head_rowfp8_h2_batch requires w in 1..=32, got {w}"
            )));
        }
        if k == 0 || k % 128 != 0 {
            return Err(crate::ffi::CudaError::InvalidArgument(format!(
                "lm_head_rowfp8_h2_batch requires k > 0 && k % 128 == 0, got {k}"
            )));
        }
        let mut x = x_h16; let mut wq = w_e4m3; let mut rs = row_scales; let mut sc = softcap; let mut o = out;
        let mut wi = w as i32; let mut ni = n as i32; let mut ki = k as i32;
        let mut params: [*mut c_void; 8] = [
            &mut x as *mut _ as *mut c_void, &mut wq as *mut _ as *mut c_void, &mut rs as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void, &mut o as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void, &mut ni as *mut _ as *mut c_void, &mut ki as *mut _ as *mut c_void,
        ];
        let f = if w <= 8 {
            &self.batch_lm_head_rowfp8_w8_fn
        } else if w <= 16 {
            &self.batch_lm_head_rowfp8_w16_fn
        } else {
            &self.batch_lm_head_rowfp8_w32_fn
        };
        unsafe { f.launch_pdl((n.div_ceil(128) as u32, 1, 1), (256, 1, 1), 0, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_nvfp4_h2_batch(
        &self,
        stream: &CudaStream,
        x_h16: u64, w_packed: u64, w_bases: u64, w_offs: u64,
        global_scale: f32, softcap: f32, out: u64,
        w: usize, n: usize, k: usize,
    ) -> CudaResult<()> {
        if w == 0 || w > 64 {
            return Err(crate::ffi::CudaError::InvalidArgument(format!(
                "lm_head_nvfp4_h2_batch requires w in 1..=64, got {w}"
            )));
        }
        if k == 0 || k % 128 != 0 {
            return Err(crate::ffi::CudaError::InvalidArgument(format!(
                "lm_head_nvfp4_h2_batch requires k > 0 && k % 128 == 0, got {k}"
            )));
        }
        let mut x = x_h16; let mut wp = w_packed; let mut wb = w_bases; let mut wo = w_offs;
        let mut gs = global_scale; let mut sc = softcap; let mut o = out;
        let mut wi = w as i32; let mut ni = n as i32; let mut ki = k as i32;
        let mut params: [*mut c_void; 10] = [
            &mut x as *mut _ as *mut c_void, &mut wp as *mut _ as *mut c_void,
            &mut wb as *mut _ as *mut c_void, &mut wo as *mut _ as *mut c_void,
            &mut gs as *mut _ as *mut c_void, &mut sc as *mut _ as *mut c_void, &mut o as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void, &mut ni as *mut _ as *mut c_void, &mut ki as *mut _ as *mut c_void,
        ];
        let f = if w <= 8 {
            &self.batch_lm_head_nvfp4_w8_fn
        } else if w <= 16 {
            &self.batch_lm_head_nvfp4_w16_fn
        } else if w <= 32 {
            &self.batch_lm_head_nvfp4_w32_fn
        } else {
            &self.batch_lm_head_nvfp4_w64_fn
        };
        unsafe { f.launch_pdl((n.div_ceil(128) as u32, 1, 1), (256, 1, 1), 0, stream, &mut params) }
    }

    /// Fused RowFP8 LM-head + coalesced logits write + per-128-row `(tile_max, tile_arg, tile_z)` stats
    /// for single-stage tiled Gumbel/Leviathan sampling (`w in 1..=32`)!
    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_rowfp8_sample_batch(
        &self,
        stream: &CudaStream,
        x_h16: u64, w_e4m3: u64, row_scales: u64, softcap: f32, out: u64,
        tile_max: u64, tile_arg: u64, tile_z: u64, scfg: u64, stream_ids: u64,
        w: usize, n: usize, k: usize,
    ) -> CudaResult<()> {
        if w == 0 || w > 32 {
            return Err(crate::ffi::CudaError::InvalidArgument(format!(
                "lm_head_rowfp8_sample_batch requires w in 1..=32, got {w}"
            )));
        }
        if k == 0 || k % 128 != 0 {
            return Err(crate::ffi::CudaError::InvalidArgument(format!(
                "lm_head_rowfp8_sample_batch requires k > 0 && k % 128 == 0, got {k}"
            )));
        }
        let mut x = x_h16; let mut wq = w_e4m3; let mut rs = row_scales; let mut sc = softcap; let mut o = out;
        let mut tm = tile_max; let mut ta = tile_arg; let mut tz = tile_z;
        let mut cfg = scfg; let mut sids = stream_ids;
        let mut wi = w as i32; let mut ni = n as i32; let mut ki = k as i32;
        let mut params: [*mut c_void; 13] = [
            &mut x as *mut _ as *mut c_void, &mut wq as *mut _ as *mut c_void, &mut rs as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void, &mut o as *mut _ as *mut c_void,
            &mut tm as *mut _ as *mut c_void, &mut ta as *mut _ as *mut c_void, &mut tz as *mut _ as *mut c_void,
            &mut cfg as *mut _ as *mut c_void, &mut sids as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void, &mut ni as *mut _ as *mut c_void, &mut ki as *mut _ as *mut c_void,
        ];
        let f = if w <= 8 {
            &self.batch_lm_head_rowfp8_sample_w8_fn
        } else if w <= 16 {
            &self.batch_lm_head_rowfp8_sample_w16_fn
        } else {
            &self.batch_lm_head_rowfp8_sample_w32_fn
        };
        unsafe { f.launch_pdl((n.div_ceil(128) as u32, 1, 1), (256, 1, 1), 0, stream, &mut params) }
    }

    /// Fused NVFP4 LM-head + coalesced logits write + per-128-row `(tile_max, tile_arg, tile_z)` stats
    /// for single-stage tiled Gumbel/Leviathan sampling (`w in 1..=32`)!
    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_nvfp4_sample_batch(
        &self,
        stream: &CudaStream,
        x_h16: u64, w_packed: u64, w_bases: u64, w_offs: u64,
        global_scale: f32, softcap: f32, out: u64,
        tile_max: u64, tile_arg: u64, tile_z: u64, scfg: u64, stream_ids: u64,
        w: usize, n: usize, k: usize,
    ) -> CudaResult<()> {
        if w == 0 || w > 32 {
            return Err(crate::ffi::CudaError::InvalidArgument(format!(
                "lm_head_nvfp4_sample_batch requires w in 1..=32, got {w}"
            )));
        }
        if k == 0 || k % 128 != 0 {
            return Err(crate::ffi::CudaError::InvalidArgument(format!(
                "lm_head_nvfp4_sample_batch requires k > 0 && k % 128 == 0, got {k}"
            )));
        }
        let mut x = x_h16; let mut wp = w_packed; let mut wb = w_bases; let mut wo = w_offs;
        let mut gs = global_scale; let mut sc = softcap; let mut o = out;
        let mut tm = tile_max; let mut ta = tile_arg; let mut tz = tile_z;
        let mut cfg = scfg; let mut sids = stream_ids;
        let mut wi = w as i32; let mut ni = n as i32; let mut ki = k as i32;
        let mut params: [*mut c_void; 15] = [
            &mut x as *mut _ as *mut c_void, &mut wp as *mut _ as *mut c_void,
            &mut wb as *mut _ as *mut c_void, &mut wo as *mut _ as *mut c_void,
            &mut gs as *mut _ as *mut c_void, &mut sc as *mut _ as *mut c_void, &mut o as *mut _ as *mut c_void,
            &mut tm as *mut _ as *mut c_void, &mut ta as *mut _ as *mut c_void, &mut tz as *mut _ as *mut c_void,
            &mut cfg as *mut _ as *mut c_void, &mut sids as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void, &mut ni as *mut _ as *mut c_void, &mut ki as *mut _ as *mut c_void,
        ];
        let f = if w <= 8 {
            &self.batch_lm_head_nvfp4_sample_w8_fn
        } else if w <= 16 {
            &self.batch_lm_head_nvfp4_sample_w16_fn
        } else {
            &self.batch_lm_head_nvfp4_sample_w32_fn
        };
        unsafe { f.launch_pdl((n.div_ceil(128) as u32, 1, 1), (256, 1, 1), 0, stream, &mut params) }
    }

    /// Fused RowFP8 LM-head + softcap + tile-local `(max_logit, min_id)` argmax for `w in 1..=128`!
    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_rowfp8_argmax_batch(
        &self,
        stream: &CudaStream,
        x_h16: u64, w_e4m3: u64, row_scales: u64,
        softcap: f32, scratch_buf: u64, out_ids: u64,
        w: usize, n: usize, k: usize,
    ) -> CudaResult<()> {
        if w == 0 || w > 128 {
            return Err(crate::ffi::CudaError::InvalidArgument(format!(
                "lm_head_rowfp8_argmax_batch requires w in 1..=128, got {w}"
            )));
        }
        if k == 0 || k % 128 != 0 {
            return Err(crate::ffi::CudaError::InvalidArgument(format!(
                "lm_head_rowfp8_argmax_batch requires k > 0 && k % 128 == 0, got {k}"
            )));
        }
        let grid_v = n.div_ceil(128);
        let pv = scratch_buf;
        let pi = scratch_buf + ((w * grid_v * 4 + 255) & !255) as u64;
        let mut x = x_h16; let mut wq = w_e4m3; let mut rs = row_scales;
        let mut sc = softcap; let mut pvp = pv; let mut pip = pi;
        let mut wi = w as i32; let mut ni = n as i32; let mut ki = k as i32;
        let mut params: [*mut c_void; 9] = [
            &mut x as *mut _ as *mut c_void, &mut wq as *mut _ as *mut c_void, &mut rs as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void, &mut pvp as *mut _ as *mut c_void, &mut pip as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void, &mut ni as *mut _ as *mut c_void, &mut ki as *mut _ as *mut c_void,
        ];
        let f = if w <= 8 {
            &self.batch_lm_head_rowfp8_argmax_w8_fn
        } else if w <= 16 {
            &self.batch_lm_head_rowfp8_argmax_w16_fn
        } else if w <= 32 {
            &self.batch_lm_head_rowfp8_argmax_w32_fn
        } else if w <= 64 {
            &self.batch_lm_head_rowfp8_argmax_w64_fn
        } else {
            &self.batch_lm_head_rowfp8_argmax_w128_fn
        };
        unsafe { f.launch_pdl((grid_v as u32, 1, 1), (256, 1, 1), 0, stream, &mut params)?; }
        self.argmax_vreduce(stream, pv, pi, out_ids, w, grid_v)
    }

    /// Fused NVFP4 LM-head + softcap + tile-local `(max_logit, min_id)` argmax for `w in 1..=64`!
    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_nvfp4_argmax_batch(
        &self,
        stream: &CudaStream,
        x_h16: u64, w_packed: u64, w_bases: u64, w_offs: u64,
        global_scale: f32, softcap: f32, scratch_buf: u64, out_ids: u64,
        w: usize, n: usize, k: usize,
    ) -> CudaResult<()> {
        if w == 0 || w > 64 {
            return Err(crate::ffi::CudaError::InvalidArgument(format!(
                "lm_head_nvfp4_argmax_batch requires w in 1..=64, got {w}"
            )));
        }
        if k == 0 || k % 128 != 0 {
            return Err(crate::ffi::CudaError::InvalidArgument(format!(
                "lm_head_nvfp4_argmax_batch requires k > 0 && k % 128 == 0, got {k}"
            )));
        }
        let grid_v = n.div_ceil(128);
        let pv = scratch_buf;
        let pi = scratch_buf + ((w * grid_v * 4 + 255) & !255) as u64;
        let mut x = x_h16; let mut wp = w_packed; let mut wb = w_bases; let mut wo = w_offs;
        let mut gs = global_scale; let mut sc = softcap; let mut pvp = pv; let mut pip = pi;
        let mut wi = w as i32; let mut ni = n as i32; let mut ki = k as i32;
        let mut params: [*mut c_void; 11] = [
            &mut x as *mut _ as *mut c_void, &mut wp as *mut _ as *mut c_void,
            &mut wb as *mut _ as *mut c_void, &mut wo as *mut _ as *mut c_void,
            &mut gs as *mut _ as *mut c_void, &mut sc as *mut _ as *mut c_void,
            &mut pvp as *mut _ as *mut c_void, &mut pip as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void, &mut ni as *mut _ as *mut c_void, &mut ki as *mut _ as *mut c_void,
        ];
        let f = if w <= 8 {
            &self.batch_lm_head_nvfp4_argmax_w8_fn
        } else if w <= 16 {
            &self.batch_lm_head_nvfp4_argmax_w16_fn
        } else if w <= 32 {
            &self.batch_lm_head_nvfp4_argmax_w32_fn
        } else {
            &self.batch_lm_head_nvfp4_argmax_w64_fn
        };
        unsafe { f.launch_pdl((grid_v as u32, 1, 1), (256, 1, 1), 0, stream, &mut params)?; }
        self.argmax_vreduce(stream, pv, pi, out_ids, w, grid_v)
    }

    pub fn argmax_vreduce(
        &self,
        stream: &CudaStream,
        part_vals: u64, part_ids: u64, out_ids: u64,
        w: usize, grid_v: usize,
    ) -> CudaResult<()> {
        let mut pv = part_vals; let mut pi = part_ids; let mut oi = out_ids;
        let mut wi = w as i32; let mut gv = grid_v as i32;
        let mut params: [*mut c_void; 5] = [
            &mut pv as *mut _ as *mut c_void, &mut pi as *mut _ as *mut c_void,
            &mut oi as *mut _ as *mut c_void, &mut wi as *mut _ as *mut c_void,
            &mut gv as *mut _ as *mut c_void,
        ];
        unsafe { self.argmax_vreduce_fn.launch_pdl((w as u32, 1, 1), (256, 1, 1), 0, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_router_matvec_only_batch(
        &self,
        stream: &CudaStream,
        x: u64, x_is_h16: bool,
        f32_src: u64, mg_sum_sq: u64, mlp_norm: u64, xq_h16_out: u64, eps: f32,
        router_w: u64, logits_buf: u64,
        w: usize,
    ) -> CudaResult<()> {
        if mg_sum_sq != 0 && w > 32 {
            return Err(crate::ffi::CudaError::InvalidArgument(format!(
                "moe_router_matvec_only_batch: mg_sum_sq has only 32 slots, got w={w}"
            )));
        }
        let mut xp = x; let mut fs = f32_src; let mut mss = mg_sum_sq;
        let mut mn = mlp_norm; let mut xo = xq_h16_out; let mut ep = eps;
        let mut rw = router_w; let mut lb = logits_buf;
        let mut wi = w as i32; let mut xh = if x_is_h16 { 1i32 } else { 0i32 };
        let mut p1: [*mut c_void; 10] = [
            &mut xp as *mut _ as *mut c_void,
            &mut fs as *mut _ as *mut c_void, &mut mss as *mut _ as *mut c_void,
            &mut mn as *mut _ as *mut c_void, &mut xo as *mut _ as *mut c_void, &mut ep as *mut _ as *mut c_void,
            &mut rw as *mut _ as *mut c_void, &mut lb as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void, &mut xh as *mut _ as *mut c_void,
        ];
        let f1 = if w <= 8 {
            &self.batch_router_matvec_w8_fn
        } else if w <= 16 {
            &self.batch_router_matvec_w16_fn
        } else {
            &self.batch_router_matvec_w32_fn
        };
        unsafe { f1.launch_pdl((8, 3, 1), (384, 1, 1), 0, stream, &mut p1) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_router_topk8_group_only_batch(
        &self,
        stream: &CudaStream,
        logits_buf: u64, router_b: u64,
        topk_indices: u64, topk_weights: u64,
        unique_experts: u64, expert_offsets: u64,
        sorted_tok: u64, sorted_slot: u64, tok_to_sorted: u64, num_unique: u64,
        w: usize, route_scale: f32,
    ) -> CudaResult<()> {
        let mut lb = logits_buf; let mut rb = router_b; let mut ti = topk_indices; let mut tw = topk_weights;
        let mut ue = unique_experts; let mut eo = expert_offsets;
        let mut st = sorted_tok; let mut ss = sorted_slot; let mut t2s = tok_to_sorted; let mut nu = num_unique;
        let mut wi = w as i32; let mut rs = route_scale;
        let mut p2: [*mut c_void; 12] = [
            &mut lb as *mut _ as *mut c_void, &mut rb as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void, &mut tw as *mut _ as *mut c_void,
            &mut ue as *mut _ as *mut c_void, &mut eo as *mut _ as *mut c_void,
            &mut st as *mut _ as *mut c_void, &mut ss as *mut _ as *mut c_void,
            &mut t2s as *mut _ as *mut c_void, &mut nu as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void, &mut rs as *mut _ as *mut c_void,
        ];
        let topk_threads: u32 = if w <= 8 { 256 } else { 512 };
        unsafe { self.batch_router_topk8_group_fn.launch_pdl((1, 1, 1), (topk_threads, 1, 1), 0, stream, &mut p2) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_router_and_group_batch(
        &self,
        stream: &CudaStream,
        x: u64, x_is_h16: bool,
        f32_src: u64, mg_sum_sq: u64, mlp_norm: u64, xq_h16_out: u64, eps: f32,
        router_w: u64, router_b: u64, logits_buf: u64,
        topk_indices: u64, topk_weights: u64,
        unique_experts: u64, expert_offsets: u64,
        sorted_tok: u64, sorted_slot: u64, tok_to_sorted: u64, num_unique: u64,
        w: usize, route_scale: f32,
    ) -> CudaResult<()> {
        self.moe_router_matvec_only_batch(stream, x, x_is_h16, f32_src, mg_sum_sq, mlp_norm, xq_h16_out, eps, router_w, logits_buf, w)?;
        self.moe_router_topk8_group_only_batch(stream, logits_buf, router_b, topk_indices, topk_weights, unique_experts, expert_offsets, sorted_tok, sorted_slot, tok_to_sorted, num_unique, w, route_scale)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn union_nvfp4_4bit_w13_h2(
        &self,
        stream: &CudaStream,
        x_h16: u64, ue: u64, eo: u64, st: u64, ss: u64, nu: u64,
        w13_packed: u64, w13_bases: u64, w13_offs: u64, w13_gs: u64,
        mid_h16_out: u64, w: usize, hidden_size: usize, inter_size: usize,
    ) -> CudaResult<()> {
        let mut x = x_h16; let mut u = ue; let mut e = eo; let mut t = st; let mut s = ss; let mut n = nu;
        let mut wp = w13_packed; let mut wb = w13_bases; let mut wo = w13_offs; let mut wg = w13_gs;
        let mut mo = mid_h16_out; let mut hs = hidden_size as i32; let mut is = inter_size as i32;
        let mut params: [*mut c_void; 13] = [
            &mut x as *mut _ as *mut c_void, &mut u as *mut _ as *mut c_void, &mut e as *mut _ as *mut c_void,
            &mut t as *mut _ as *mut c_void, &mut s as *mut _ as *mut c_void, &mut n as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void, &mut wb as *mut _ as *mut c_void,
            &mut wo as *mut _ as *mut c_void, &mut wg as *mut _ as *mut c_void,
            &mut mo as *mut _ as *mut c_void, &mut hs as *mut _ as *mut c_void, &mut is as *mut _ as *mut c_void,
        ];
        let n_row_tiles = (2 * inter_size).div_ceil(64);
        let max_tasks = ((w * 8).min(128) * n_row_tiles) as u32;
        let num_ctas: u32 = if w <= 16 { 680 } else { 1020 }.min(max_tasks).max(1);
        let f = if w <= 8 {
            &self.batch_union_nvfp4_w13_w8_fn
        } else if w <= 16 {
            &self.batch_union_nvfp4_w13_w16_fn
        } else {
            &self.batch_union_nvfp4_w13_w32_fn
        };
        unsafe { f.launch_pdl((num_ctas, 1, 1), (128, 1, 1), 0, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn union_nvfp4_4bit_w2_h2(
        &self,
        stream: &CudaStream,
        mid_h16: u64, ue: u64, eo: u64, st: u64, ss: u64, nu: u64,
        w2_packed: u64, w2_bases: u64, w2_offs: u64, w2_gs: u64,
        sorted_w2_out: u64, w: usize, hidden_size: usize, inter_size: usize,
    ) -> CudaResult<()> {
        let mut m = mid_h16; let mut u = ue; let mut e = eo; let mut t = st; let mut s = ss; let mut n = nu;
        let mut wp = w2_packed; let mut wb = w2_bases; let mut wo = w2_offs; let mut wg = w2_gs;
        let mut so = sorted_w2_out; let mut hs = hidden_size as i32; let mut is = inter_size as i32;
        let mut params: [*mut c_void; 13] = [
            &mut m as *mut _ as *mut c_void, &mut u as *mut _ as *mut c_void, &mut e as *mut _ as *mut c_void,
            &mut t as *mut _ as *mut c_void, &mut s as *mut _ as *mut c_void, &mut n as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void, &mut wb as *mut _ as *mut c_void,
            &mut wo as *mut _ as *mut c_void, &mut wg as *mut _ as *mut c_void,
            &mut so as *mut _ as *mut c_void, &mut hs as *mut _ as *mut c_void, &mut is as *mut _ as *mut c_void,
        ];
        let n_row_tiles = hidden_size.div_ceil(64);
        let max_tasks = ((w * 8).min(128) * n_row_tiles) as u32;
        let num_ctas: u32 = if w <= 16 { 680 } else { 1020 }.min(max_tasks).max(1);
        let f = if w <= 8 {
            &self.batch_union_nvfp4_w2_w8_fn
        } else if w <= 16 {
            &self.batch_union_nvfp4_w2_w16_fn
        } else {
            &self.batch_union_nvfp4_w2_w32_fn
        };
        unsafe { f.launch_pdl((num_ctas, 1, 1), (128, 1, 1), 0, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn union_mxfp8_w13_h2(
        &self,
        stream: &CudaStream,
        x_h16: u64, ue: u64, eo: u64, st: u64, ss: u64, nu: u64,
        w13_e4m3: u64, w13_ue8m0: u64, mid_h16_out: u64,
        w: usize, hidden_size: usize, inter_size: usize,
    ) -> CudaResult<()> {
        let mut x = x_h16; let mut u = ue; let mut e = eo; let mut t = st; let mut s = ss; let mut n = nu;
        let mut wq = w13_e4m3; let mut ws = w13_ue8m0; let mut mo = mid_h16_out;
        let mut hs = hidden_size as i32; let mut is = inter_size as i32;
        let mut params: [*mut c_void; 11] = [
            &mut x as *mut _ as *mut c_void, &mut u as *mut _ as *mut c_void, &mut e as *mut _ as *mut c_void,
            &mut t as *mut _ as *mut c_void, &mut s as *mut _ as *mut c_void, &mut n as *mut _ as *mut c_void,
            &mut wq as *mut _ as *mut c_void, &mut ws as *mut _ as *mut c_void,
            &mut mo as *mut _ as *mut c_void, &mut hs as *mut _ as *mut c_void, &mut is as *mut _ as *mut c_void,
        ];
        let n_row_tiles = (2 * inter_size).div_ceil(64);
        let max_tasks = ((w * 8).min(128) * n_row_tiles) as u32;
        let num_ctas: u32 = if w <= 16 { 680 } else { 1020 }.min(max_tasks).max(1);
        let f = if w <= 8 {
            &self.batch_union_mxfp8_w13_w8_fn
        } else if w <= 16 {
            &self.batch_union_mxfp8_w13_w16_fn
        } else {
            &self.batch_union_mxfp8_w13_w32_fn
        };
        unsafe { f.launch_pdl((num_ctas, 1, 1), (128, 1, 1), 0, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn union_mxfp8_w2_h2(
        &self,
        stream: &CudaStream,
        mid_h16: u64, ue: u64, eo: u64, st: u64, ss: u64, nu: u64,
        w2_e4m3: u64, w2_ue8m0: u64, sorted_w2_out: u64,
        w: usize, hidden_size: usize, inter_size: usize,
    ) -> CudaResult<()> {
        let mut m = mid_h16; let mut u = ue; let mut e = eo; let mut t = st; let mut s = ss; let mut n = nu;
        let mut wq = w2_e4m3; let mut ws = w2_ue8m0; let mut so = sorted_w2_out;
        let mut hs = hidden_size as i32; let mut is = inter_size as i32;
        let mut params: [*mut c_void; 11] = [
            &mut m as *mut _ as *mut c_void, &mut u as *mut _ as *mut c_void, &mut e as *mut _ as *mut c_void,
            &mut t as *mut _ as *mut c_void, &mut s as *mut _ as *mut c_void, &mut n as *mut _ as *mut c_void,
            &mut wq as *mut _ as *mut c_void, &mut ws as *mut _ as *mut c_void,
            &mut so as *mut _ as *mut c_void, &mut hs as *mut _ as *mut c_void, &mut is as *mut _ as *mut c_void,
        ];
        let n_row_tiles = hidden_size.div_ceil(64);
        let max_tasks = ((w * 8).min(128) * n_row_tiles) as u32;
        let num_ctas: u32 = if w <= 16 { 680 } else { 1020 }.min(max_tasks).max(1);
        let f = if w <= 8 {
            &self.batch_union_mxfp8_w2_w8_fn
        } else if w <= 16 {
            &self.batch_union_mxfp8_w2_w16_fn
        } else {
            &self.batch_union_mxfp8_w2_w32_fn
        };
        unsafe { f.launch_pdl((num_ctas, 1, 1), (128, 1, 1), 0, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_scatter_sconv4_resid_commit(
        &self,
        stream: &CudaStream,
        sorted_w2_out: u64, tok_to_sorted: u64, topk_weights: u64,
        mlp_hist: u64, mlp_sconv: u64, ancestors: u64,
        resid_in: u64, h_out: u64, ctrl: u64,
        w: usize, hidden_size: usize,
    ) -> CudaResult<()> {
        self.moe_scatter_sconv4_resid_commit_ex(
            stream, sorted_w2_out, tok_to_sorted, topk_weights,
            mlp_hist, mlp_sconv, ancestors, resid_in, h_out, ctrl,
            0, 0, 0, w, hidden_size,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_scatter_sconv4_resid_commit_ex(
        &self,
        stream: &CudaStream,
        sorted_w2_out: u64, tok_to_sorted: u64, topk_weights: u64,
        mlp_hist: u64, mlp_sconv: u64, ancestors: u64,
        resid_in: u64, h_out: u64, ctrl: u64,
        mlp_tape: u64, dflash_tap_dst: u64, dflash_tap_slot: usize,
        w: usize, hidden_size: usize,
    ) -> CudaResult<()> {
        let mut sw = sorted_w2_out; let mut t2s = tok_to_sorted; let mut tw = topk_weights;
        let mut mh = mlp_hist; let mut ms = mlp_sconv; let mut anc = ancestors;
        let mut ri = resid_in; let mut ho = h_out; let mut ct = ctrl;
        let mut mt = mlp_tape; let mut dt = dflash_tap_dst; let mut ds = dflash_tap_slot as i32;
        let mut wi = w as i32; let mut hs = hidden_size as i32;
        let mut params: [*mut c_void; 14] = [
            &mut sw as *mut _ as *mut c_void, &mut t2s as *mut _ as *mut c_void, &mut tw as *mut _ as *mut c_void,
            &mut mh as *mut _ as *mut c_void, &mut ms as *mut _ as *mut c_void, &mut anc as *mut _ as *mut c_void,
            &mut ri as *mut _ as *mut c_void, &mut ho as *mut _ as *mut c_void, &mut ct as *mut _ as *mut c_void,
            &mut mt as *mut _ as *mut c_void, &mut dt as *mut _ as *mut c_void, &mut ds as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void, &mut hs as *mut _ as *mut c_void,
        ];
        unsafe { self.batch_moe_scatter_sconv_commit_fn.launch_pdl((hidden_size.div_ceil(16) as u32, 1, 1), (128, 1, 1), 0, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_decode_qpack_tree_global(
        &self,
        stream: &CudaStream,
        q: u64, r: u64, rel_proj_t: u64, sinks: u64,
        k_pages: u64, k_scales: u64, v_pages: u64, v_scales: u64,
        page_table: u64, q_pos_ids: u64, tree_mask: u64, ctrl_ptr: u64,
        part_m: u64, part_l: u64, part_o: u64,
        gate_attn: u64, out: u64,
        w: usize, num_q_heads: usize, num_kv_heads: usize, num_splits: usize, rel_extent: usize,
        out_h16_scale: f32,
    ) -> CudaResult<()> {
        if w <= 1 || w > 16 {
            return self.flash_decode_tree_global(
                stream, q, r, rel_proj_t, sinks, k_pages, k_scales, v_pages,
                page_table, q_pos_ids, tree_mask, ctrl_ptr, gate_attn, out,
                w, num_q_heads, num_kv_heads, rel_extent, out_h16_scale,
            );
        }
        let mut qp = q; let mut rp = r; let mut rpt = rel_proj_t; let mut sp = sinks;
        let mut kp = k_pages; let mut ks = k_scales; let mut vp = v_pages; let mut vs = v_scales;
        let mut pt = page_table; let mut qpos = q_pos_ids; let mut tm = tree_mask; let mut cp = ctrl_ptr;
        let mut pm = part_m; let mut pl = part_l; let mut po = part_o;
        let mut ga = gate_attn; let mut op = out;
        let mut wi = w as i32;
        let mut nqh = num_q_heads as i32; let mut nkvh = num_kv_heads as i32;
        let mut ns = num_splits as i32; let mut re = rel_extent as i32; let mut ohs = out_h16_scale;
        let mut pq: [*mut c_void; 23] = [
            &mut qp as *mut _ as *mut c_void, &mut rp as *mut _ as *mut c_void,
            &mut rpt as *mut _ as *mut c_void, &mut sp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void, &mut ks as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void, &mut vs as *mut _ as *mut c_void,
            &mut pt as *mut _ as *mut c_void, &mut qpos as *mut _ as *mut c_void,
            &mut tm as *mut _ as *mut c_void, &mut cp as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void, &mut pl as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void, &mut ga as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void, &mut wi as *mut _ as *mut c_void,
            &mut nqh as *mut _ as *mut c_void, &mut nkvh as *mut _ as *mut c_void,
            &mut ns as *mut _ as *mut c_void, &mut re as *mut _ as *mut c_void,
            &mut ohs as *mut _ as *mut c_void,
        ];
        let w_tiles = w.div_ceil(8) as u32;
        unsafe {
            self.qpack_tree_global_fn.launch_pdl(
                (num_kv_heads as u32, num_splits as u32, w_tiles),
                (256, 1, 1),
                0,
                stream,
                &mut pq,
            )?;
        }
        if num_splits > 1 {
            let mut p2: [*mut c_void; 9] = [
                &mut pm as *mut _ as *mut c_void, &mut pl as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void, &mut ga as *mut _ as *mut c_void,
                &mut op as *mut _ as *mut c_void, &mut wi as *mut _ as *mut c_void,
                &mut nqh as *mut _ as *mut c_void, &mut ns as *mut _ as *mut c_void,
                &mut ohs as *mut _ as *mut c_void,
            ];
            unsafe {
                self.splitk_reduce_fn.launch_pdl(
                    (num_q_heads as u32, w as u32, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p2,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_decode_qpack_tree_swa(
        &self,
        stream: &CudaStream,
        q: u64, r: u64, rel_proj_t: u64, sinks: u64,
        k_ring: u64, k_scales: u64, v_ring: u64, v_scales: u64,
        q_pos_ids: u64, tree_mask: u64, ctrl_ptr: u64,
        part_m: u64, part_l: u64, part_o: u64,
        gate_attn: u64, out: u64,
        w: usize, num_q_heads: usize, num_kv_heads: usize, num_splits: usize,
        window_size: usize, ring_cap: usize, rel_extent: usize,
        out_h16_scale: f32,
    ) -> CudaResult<()> {
        if w <= 1 || w > 16 {
            return self.flash_decode_tree_swa(
                stream, q, r, rel_proj_t, sinks, k_ring, k_scales, v_ring,
                q_pos_ids, tree_mask, ctrl_ptr, gate_attn, out,
                w, num_q_heads, num_kv_heads, window_size, ring_cap, rel_extent, out_h16_scale,
            );
        }
        let mut qp = q; let mut rp = r; let mut rpt = rel_proj_t; let mut sp = sinks;
        let mut kr = k_ring; let mut ks = k_scales; let mut vr = v_ring; let mut vs = v_scales;
        let mut qpos = q_pos_ids; let mut tm = tree_mask; let mut cp = ctrl_ptr;
        let mut pm = part_m; let mut pl = part_l; let mut po = part_o;
        let mut ga = gate_attn; let mut op = out;
        let mut wi = w as i32;
        let mut nqh = num_q_heads as i32; let mut nkvh = num_kv_heads as i32;
        let mut ns = num_splits as i32; let mut ws = window_size as i32;
        let mut rc = ring_cap as i32; let mut re = rel_extent as i32; let mut ohs = out_h16_scale;
        let mut pq: [*mut c_void; 24] = [
            &mut qp as *mut _ as *mut c_void, &mut rp as *mut _ as *mut c_void,
            &mut rpt as *mut _ as *mut c_void, &mut sp as *mut _ as *mut c_void,
            &mut kr as *mut _ as *mut c_void, &mut ks as *mut _ as *mut c_void,
            &mut vr as *mut _ as *mut c_void, &mut vs as *mut _ as *mut c_void,
            &mut qpos as *mut _ as *mut c_void, &mut tm as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
            &mut pl as *mut _ as *mut c_void, &mut po as *mut _ as *mut c_void,
            &mut ga as *mut _ as *mut c_void, &mut op as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void, &mut nqh as *mut _ as *mut c_void,
            &mut nkvh as *mut _ as *mut c_void, &mut ns as *mut _ as *mut c_void,
            &mut ws as *mut _ as *mut c_void, &mut rc as *mut _ as *mut c_void,
            &mut re as *mut _ as *mut c_void, &mut ohs as *mut _ as *mut c_void,
        ];
        let w_tiles = w.div_ceil(8) as u32;
        unsafe {
            self.qpack_tree_swa_fn.launch_pdl(
                (num_kv_heads as u32, num_splits as u32, w_tiles),
                (256, 1, 1),
                0,
                stream,
                &mut pq,
            )?;
        }
        if num_splits > 1 {
            let mut p2: [*mut c_void; 9] = [
                &mut pm as *mut _ as *mut c_void, &mut pl as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void, &mut ga as *mut _ as *mut c_void,
                &mut op as *mut _ as *mut c_void, &mut wi as *mut _ as *mut c_void,
                &mut nqh as *mut _ as *mut c_void, &mut ns as *mut _ as *mut c_void,
                &mut ohs as *mut _ as *mut c_void,
            ];
            unsafe {
                self.splitk_reduce_fn.launch_pdl(
                    (num_q_heads as u32, w as u32, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut p2,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_decode_tree_global(
        &self,
        stream: &CudaStream,
        q: u64, r: u64, rel_proj_t: u64, sinks: u64,
        k_pages: u64, k_scales: u64, v_pages: u64,
        page_table: u64, q_pos_ids: u64, tree_mask: u64, ctrl_ptr: u64,
        gate_attn: u64, out: u64,
        w: usize, num_q_heads: usize, num_kv_heads: usize, rel_extent: usize,
        out_h16_scale: f32,
    ) -> CudaResult<()> {
        let mut qp = q; let mut rp = r; let mut rpt = rel_proj_t; let mut sp = sinks;
        let mut kp = k_pages; let mut ks = k_scales; let mut vp = v_pages;
        let mut pt = page_table; let mut qpos = q_pos_ids; let mut tm = tree_mask; let mut cp = ctrl_ptr;
        let mut ga = gate_attn; let mut op = out;
        let mut wi = w as i32;
        let mut nqh = num_q_heads as i32; let mut nkvh = num_kv_heads as i32;
        let mut re = rel_extent as i32; let mut ohs = out_h16_scale;
        let mut params: [*mut c_void; 18] = [
            &mut qp as *mut _ as *mut c_void, &mut rp as *mut _ as *mut c_void,
            &mut rpt as *mut _ as *mut c_void, &mut sp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void, &mut ks as *mut _ as *mut c_void, &mut vp as *mut _ as *mut c_void,
            &mut pt as *mut _ as *mut c_void, &mut qpos as *mut _ as *mut c_void, &mut tm as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void,
            &mut ga as *mut _ as *mut c_void, &mut op as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void,
            &mut nqh as *mut _ as *mut c_void, &mut nkvh as *mut _ as *mut c_void,
            &mut re as *mut _ as *mut c_void, &mut ohs as *mut _ as *mut c_void,
        ];
        unsafe { self.tree_global_fn.launch_pdl((num_kv_heads as u32, w as u32, 1), (768, 1, 1), 0, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flash_decode_tree_swa(
        &self,
        stream: &CudaStream,
        q: u64, r: u64, rel_proj_t: u64, sinks: u64,
        k_ring: u64, k_scales: u64, v_ring: u64,
        q_pos_ids: u64, tree_mask: u64, ctrl_ptr: u64,
        gate_attn: u64, out: u64,
        w: usize, num_q_heads: usize, num_kv_heads: usize,
        window_size: usize, ring_cap: usize, rel_extent: usize,
        out_h16_scale: f32,
    ) -> CudaResult<()> {
        let mut qp = q; let mut rp = r; let mut rpt = rel_proj_t; let mut sp = sinks;
        let mut kp = k_ring; let mut ks = k_scales; let mut vp = v_ring;
        let mut qpos = q_pos_ids; let mut tm = tree_mask; let mut cp = ctrl_ptr;
        let mut ga = gate_attn; let mut op = out;
        let mut wi = w as i32;
        let mut nqh = num_q_heads as i32; let mut nkvh = num_kv_heads as i32;
        let mut ws = window_size as i32; let mut rc = ring_cap as i32;
        let mut re = rel_extent as i32; let mut ohs = out_h16_scale;
        let mut params: [*mut c_void; 19] = [
            &mut qp as *mut _ as *mut c_void, &mut rp as *mut _ as *mut c_void,
            &mut rpt as *mut _ as *mut c_void, &mut sp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void, &mut ks as *mut _ as *mut c_void, &mut vp as *mut _ as *mut c_void,
            &mut qpos as *mut _ as *mut c_void, &mut tm as *mut _ as *mut c_void, &mut cp as *mut _ as *mut c_void,
            &mut ga as *mut _ as *mut c_void, &mut op as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void,
            &mut nqh as *mut _ as *mut c_void, &mut nkvh as *mut _ as *mut c_void,
            &mut ws as *mut _ as *mut c_void, &mut rc as *mut _ as *mut c_void,
            &mut re as *mut _ as *mut c_void, &mut ohs as *mut _ as *mut c_void,
        ];
        unsafe { self.tree_swa_fn.launch_pdl((num_kv_heads as u32, w as u32, 1), (768, 1, 1), 0, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_compact_tree(
        &self,
        stream: &CudaStream,
        k_cache: u64, k_scales: u64, v_cache: u64,
        page_table: u64, src_slots: u64, dst_slots: u64,
        base_pos: usize, num_moves: usize, ring_cap: usize,
    ) -> CudaResult<()> {
        if num_moves == 0 { return Ok(()); }
        let mut kc = k_cache; let mut ks = k_scales; let mut vc = v_cache;
        let mut pt = page_table; let mut ss = src_slots; let mut ds = dst_slots;
        let mut bp = base_pos as i32; let mut nm = num_moves as i32; let mut rc = ring_cap as i32;
        let mut params: [*mut c_void; 9] = [
            &mut kc as *mut _ as *mut c_void, &mut ks as *mut _ as *mut c_void, &mut vc as *mut _ as *mut c_void,
            &mut pt as *mut _ as *mut c_void, &mut ss as *mut _ as *mut c_void, &mut ds as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void, &mut nm as *mut _ as *mut c_void, &mut rc as *mut _ as *mut c_void,
        ];
        unsafe { self.kv_compact_tree_fn.launch((8, 1, 1), (128, 1, 1), 0, stream, &mut params) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mg_weight_reused_rowfp8_batch(
        &self,
        stream: &CudaStream,
        h_ptrs: [u64; 3],
        msg_base: u64,
        mg_concat: u64,
        z_h16: u64,
        down_q: [u64; 3], down_s: [u64; 3],
        forget_q: [u64; 3], forget_s: [u64; 3],
        gain_q: [u64; 3], gain_s: [u64; 3],
        out_base: u64,
        mg_sum_sq: u64,
        w: usize, num_ctrls: usize,
    ) -> CudaResult<()> {
        if mg_sum_sq != 0 && w > 32 {
            return Err(crate::ffi::CudaError::InvalidArgument(format!(
                "mg_weight_reused_rowfp8_batch: mg_sum_sq has only 32 slots per controller, got w={w}"
            )));
        }
        let mut cc = mg_concat; let mut zh = z_h16; let mut mss = mg_sum_sq; let mut wi = w as i32;
        let mut d0q = down_q[0]; let mut d0s = down_s[0];
        let mut d1q = down_q[1]; let mut d1s = down_s[1];
        let mut d2q = down_q[2]; let mut d2s = down_s[2];
        let mut p1: [*mut c_void; 10] = [
            &mut cc as *mut _ as *mut c_void,
            &mut d0q as *mut _ as *mut c_void, &mut d0s as *mut _ as *mut c_void,
            &mut d1q as *mut _ as *mut c_void, &mut d1s as *mut _ as *mut c_void,
            &mut d2q as *mut _ as *mut c_void, &mut d2s as *mut _ as *mut c_void,
            &mut zh as *mut _ as *mut c_void, &mut mss as *mut _ as *mut c_void, &mut wi as *mut _ as *mut c_void,
        ];
        let (f_down, n_strips) = if w <= 8 {
            (&self.batch_mg_down_w8_fn, 1u32)
        } else if w <= 16 {
            (&self.batch_mg_down_w16_fn, 1u32)
        } else {
            (&self.batch_mg_down_w32_fn, w.div_ceil(32) as u32)
        };
        unsafe { f_down.launch_pdl((4 * n_strips, 9, num_ctrls as u32), (128, 1, 1), 0, stream, &mut p1)?; }

        let mut h0 = h_ptrs[0]; let mut h1 = h_ptrs[1]; let mut h2 = h_ptrs[2];
        let mut mb = msg_base; let mut ob = out_base;
        let mut f0q = forget_q[0]; let mut f0s = forget_s[0];
        let mut f1q = forget_q[1]; let mut f1s = forget_s[1];
        let mut f2q = forget_q[2]; let mut f2s = forget_s[2];
        let mut g0q = gain_q[0]; let mut g0s = gain_s[0];
        let mut g1q = gain_q[1]; let mut g1s = gain_s[1];
        let mut g2q = gain_q[2]; let mut g2s = gain_s[2];
        let mut p2: [*mut c_void; 20] = [
            &mut h0 as *mut _ as *mut c_void, &mut h1 as *mut _ as *mut c_void, &mut h2 as *mut _ as *mut c_void,
            &mut mb as *mut _ as *mut c_void, &mut zh as *mut _ as *mut c_void,
            &mut f0q as *mut _ as *mut c_void, &mut f0s as *mut _ as *mut c_void,
            &mut f1q as *mut _ as *mut c_void, &mut f1s as *mut _ as *mut c_void,
            &mut f2q as *mut _ as *mut c_void, &mut f2s as *mut _ as *mut c_void,
            &mut g0q as *mut _ as *mut c_void, &mut g0s as *mut _ as *mut c_void,
            &mut g1q as *mut _ as *mut c_void, &mut g1s as *mut _ as *mut c_void,
            &mut g2q as *mut _ as *mut c_void, &mut g2s as *mut _ as *mut c_void,
            &mut ob as *mut _ as *mut c_void, &mut mss as *mut _ as *mut c_void, &mut wi as *mut _ as *mut c_void,
        ];
        let f_apply = if w <= 8 {
            &self.batch_mg_apply_w8_fn
        } else if w <= 16 {
            &self.batch_mg_apply_w16_fn
        } else {
            &self.batch_mg_apply_w32_fn
        };
        unsafe { f_apply.launch_pdl((72, num_ctrls as u32, n_strips), (64, 1, 1), 0, stream, &mut p2) }
    }

    /// Wave 8D-C: Build per-token Top-12 Layer-0 MoE expert bitmask `[vocab, 2]` (`u64` lo/hi -> `u128`)
    /// in `< 2 ms` once at engine startup (`0` persistent VRAM!).
    #[allow(clippy::too_many_arguments)]
    pub fn build_moe_sketch_u128(
        &self,
        stream: &CudaStream,
        embed_ptr: u64,
        embed_norm_ptr: u64,
        mlp_norm0_ptr: u64,
        router_w0_ptr: u64,
        router_bias0_ptr: u64,
        out_lo_hi_ptr: u64,
        vocab: usize,
        eps: f32,
    ) -> CudaResult<()> {
        let mut ep = embed_ptr;
        let mut en = embed_norm_ptr;
        let mut mn = mlp_norm0_ptr;
        let mut rw = router_w0_ptr;
        let mut rb = router_bias0_ptr;
        let mut op = out_lo_hi_ptr;
        let mut vi = vocab as i32;
        let mut ef = eps;
        let mut params: [*mut c_void; 8] = [
            &mut ep as *mut _ as *mut c_void,
            &mut en as *mut _ as *mut c_void,
            &mut mn as *mut _ as *mut c_void,
            &mut rw as *mut _ as *mut c_void,
            &mut rb as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut vi as *mut _ as *mut c_void,
            &mut ef as *mut _ as *mut c_void,
        ];
        unsafe {
            self.build_moe_sketch_u128_fn.launch(
                (vocab as u32, 1, 1),
                (128, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
    }
}
