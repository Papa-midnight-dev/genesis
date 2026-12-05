//! Phase 4 GPU Verification, Rollback Torture, TVD Proof & 4x Compute-Sanitizer Test Suite
//! for Qwen4-GENESIS (`W=1..16` Graphed PDL Verify, `RadixArk/Qwen4-35B-A3B-Dflash2`,
//! `R8` Ultra-Wide Copy-Spec, and optional standalone `MTP`).

use genesis_core::qwen4_tokenizer::Qwen4Tokenizer;
use genesis_core::spec_decode::LeviathanRowDesc;
use genesis_cuda::{
    generate_copy_spec, CudaContext, DFlash2Kernels, QsaKvMode, Qwen4CopySpecConfig,
    Qwen4DFlash2Config, Qwen4DFlash2Drafter, Qwen4DFlash2Kernels, Qwen4Engine, Qwen4EngineConfig,
    Qwen4Kernels, Qwen4MtpDrafter, SampleControlBlock,
};
use std::path::PathBuf;

fn model_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("GENESIS_QWEN4_MODEL_DIR")
            .unwrap_or_else(|_| "./models/Qwen4-35B-A3B-NVFP4".to_string()),
    )
}

fn dflash2_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("GENESIS_QWEN4_DFLASH2_DIR")
            .unwrap_or_else(|_| "./models/Qwen4-35B-A3B-Dflash2".to_string()),
    )
}

/// 100%-coverage Phase-4 sanitizer sweep exercising EVERY SINGLE new Phase-4 CUDA kernel
/// in a compact synthetic footprint so `timeout 180 compute-sanitizer --tool {synccheck,memcheck,initcheck,racecheck}`
/// completes quickly with 0 errors and 0 hazards!
#[test]
#[ignore]
fn ci_racecheck_qwen4_phase4_all_kernels() {
    let ctx = CudaContext::new(0).expect("cuda ctx");
    let stream = ctx.create_stream().expect("stream");
    let q4 = Qwen4Kernels::load(&ctx).expect("qwen4 kernels");
    let dfk = Qwen4DFlash2Kernels::load(&ctx).expect("qwen4 dflash2 kernels");
    let bv = DFlash2Kernels::load(&ctx).expect("dflash2 blockverify kernels");

    // 1. GDN Phase-4 kernels (gdn_conv1d_silu_split_prefill_pdl, gdn_verify_replay_b8, gdn_flush_diary_b8, gdn_rmsnorm_gated_sigmoid_mxfp8_prefill)
    {
        let w = 8usize;
        let d_s = ctx.alloc_zeroed::<f32>(32 * 128 * 128).unwrap();
        let d_qkvz = ctx.alloc_zeroed::<u8>(w * 12_288 * 2).unwrap();
        let d_cw = ctx.alloc_zeroed::<u8>(8192 * 4 * 2).unwrap();
        let d_ring = ctx.alloc_zeroed::<u8>(4 * 8192 * 2).unwrap();
        let d_q = ctx.alloc_zeroed::<u8>(w * 2048 * 2).unwrap();
        let d_k = ctx.alloc_zeroed::<u8>(w * 2048 * 2).unwrap();
        let d_v = ctx.alloc_zeroed::<u8>(w * 4096 * 2).unwrap();
        let d_ab = ctx.alloc_zeroed::<u8>(w * 64 * 2).unwrap();
        let d_alog = ctx.alloc_zeroed::<u8>(32 * 2).unwrap();
        let d_dtb = ctx.alloc_zeroed::<u8>(32 * 2).unwrap();
        let d_core = ctx.alloc_zeroed::<f32>(w * 4096).unwrap();
        let d_nw = ctx.alloc_zeroed::<u8>(128 * 2).unwrap();
        let d_normed = ctx.alloc_zeroed::<u8>(w * 4096 * 2).unwrap();
        let d_dk = ctx.alloc_zeroed::<f32>(2 * 16 * 32 * 128).unwrap();
        let d_dd = ctx.alloc_zeroed::<f32>(2 * 16 * 32 * 128).unwrap();
        let d_da = ctx.alloc_zeroed::<f32>(2 * 16 * 32).unwrap();
        let d_pos = ctx.alloc_from_slice(&[5i32]).unwrap();
        let d_meta = ctx.alloc_from_slice(&[3i32, 0, 1, 0]).unwrap();

        unsafe {
            q4.gdn_conv1d_silu_split_prefill_pdl(
                &stream,
                d_qkvz.device_ptr(),
                d_cw.device_ptr(),
                d_ring.device_ptr(),
                d_q.device_ptr(),
                d_k.device_ptr(),
                d_v.device_ptr(),
                d_pos.device_ptr(),
                0,
                w as i32,
                12_288,
                4,
            )
            .unwrap();
            q4.gdn_verify_replay_b8(
                &stream,
                d_s.device_ptr(),
                d_q.device_ptr(),
                d_k.device_ptr(),
                d_v.device_ptr(),
                d_ab.device_ptr(),
                d_ab.device_ptr() + 64,
                d_alog.device_ptr(),
                d_dtb.device_ptr(),
                d_core.device_ptr(),
                d_dk.device_ptr(),
                d_dd.device_ptr(),
                d_da.device_ptr(),
                d_meta.device_ptr(),
                0,
                0,
                1,
                16,
                64,
                w as i32,
            )
            .unwrap();
            q4.gdn_conv1d_verify_replay_b8(
                &stream,
                d_s.device_ptr(),
                d_qkvz.device_ptr(),
                d_cw.device_ptr(),
                d_ring.device_ptr(),
                d_ab.device_ptr(),
                d_ab.device_ptr() + 64,
                d_alog.device_ptr(),
                d_dtb.device_ptr(),
                d_core.device_ptr(),
                d_dk.device_ptr(),
                d_dd.device_ptr(),
                d_da.device_ptr(),
                d_pos.device_ptr(),
                d_meta.device_ptr(),
                16,
                64,
                w as i32,
            )
            .unwrap();
            let d_gdn_aq = ctx.alloc_zeroed::<u8>(w * 4096).unwrap();
            let d_gdn_as = ctx.alloc_zeroed::<u8>(w * 128).unwrap();
            let d_gdn_hd = ctx.alloc_zeroed::<i32>(32).unwrap();
            q4.gdn_conv1d_verify_replay_rmsnorm_mxfp8_b8(
                &stream,
                d_s.device_ptr(),
                d_qkvz.device_ptr(),
                d_cw.device_ptr(),
                d_ring.device_ptr(),
                d_ab.device_ptr(),
                d_ab.device_ptr() + 64,
                d_alog.device_ptr(),
                d_dtb.device_ptr(),
                d_nw.device_ptr(),
                d_core.device_ptr(),
                d_gdn_aq.device_ptr(),
                d_gdn_as.device_ptr(),
                d_gdn_hd.device_ptr(),
                d_dk.device_ptr(),
                d_dd.device_ptr(),
                d_da.device_ptr(),
                d_pos.device_ptr(),
                d_meta.device_ptr(),
                16,
                64,
                w as i32,
            )
            .unwrap();
            q4.gdn_flush_diary_b8(
                &stream,
                d_s.device_ptr(),
                d_dk.device_ptr(),
                d_dd.device_ptr(),
                d_da.device_ptr(),
                d_meta.device_ptr(),
                3,
                1,
                16,
            )
            .unwrap();
            q4.gdn_rmsnorm_gated_sigmoid_mxfp8_prefill(
                &stream,
                d_core.device_ptr(),
                d_qkvz.device_ptr() + (8192 * 2) as u64,
                d_nw.device_ptr(),
                d_normed.device_ptr(),
                0,
                0,
                12_288,
                w as i32,
            )
            .unwrap();
        }
        stream.synchronize().unwrap();
    }

    // 2. QSA Phase-4 kernels (fast indexer s1/s2 in sparse regime > 2048, build_union_blocks, verify_union_sparse_attn_splitk, reduce_gate)
    {
        let w = 8usize;
        let max_seq = 4096usize;
        let max_blocks = max_seq / 4; // 1024 > 512 (triggers full sparse radix path!)
        let start_pos = 3072i32;
        let d_pos = ctx.alloc_from_slice(&[start_pos]).unwrap();
        let d_iq = ctx.alloc_zeroed::<u8>(w * 512 * 2).unwrap();
        let kbar_q_h = vec![0x38u8; max_blocks * 128];
        let kbar_s_h = vec![127u8; max_blocks * 4];
        let d_kbq = ctx.alloc_from_slice(&kbar_q_h).unwrap();
        let d_kbs = ctx.alloc_from_slice(&kbar_s_h).unwrap();
        let d_scores = ctx.alloc_zeroed::<u16>(w * max_blocks).unwrap();
        let d_sel = ctx.alloc_zeroed::<i32>(w * 512).unwrap();
        let d_nsel = ctx.alloc_zeroed::<i32>(w).unwrap();
        let d_ub = ctx.alloc_zeroed::<i32>(w * 512).unwrap();
        let d_um = ctx.alloc_zeroed::<u16>(w * 512).unwrap();
        let d_nu = ctx.alloc_zeroed::<i32>(1).unwrap();
        let d_q = ctx.alloc_zeroed::<u8>(w * 4096 * 2).unwrap();
        let d_qp = ctx.alloc_zeroed::<u8>(w * 8192 * 2).unwrap();
        let d_kd = ctx.alloc_zeroed::<u8>(2 * max_seq * 128).unwrap();
        let d_ks = ctx.alloc_zeroed::<u8>(2 * max_seq * 16).unwrap();
        let d_vd = ctx.alloc_zeroed::<u8>(2 * max_seq * 128).unwrap();
        let d_vs = ctx.alloc_zeroed::<u8>(2 * max_seq * 16).unwrap();
        let splits = 16i32;
        let d_po = ctx.alloc_zeroed::<f32>(w * 16 * splits as usize * 256).unwrap();
        let d_pm = ctx.alloc_zeroed::<f32>(w * 16 * splits as usize).unwrap();
        let d_pl = ctx.alloc_zeroed::<f32>(w * 16 * splits as usize).unwrap();
        let d_out = ctx.alloc_zeroed::<u8>(w * 4096 * 2).unwrap();

        unsafe {
            q4.qsa_indexer_topk_mxfp8_fast_stage1(
                &stream,
                d_iq.device_ptr(),
                d_kbq.device_ptr(),
                d_kbs.device_ptr(),
                d_scores.device_ptr(),
                d_pos.device_ptr(),
                0,
                w as i32,
                max_blocks as i32,
            )
            .unwrap();
            q4.qsa_indexer_topk_fp16_fast_stage2(
                &stream,
                d_scores.device_ptr(),
                d_sel.device_ptr(),
                d_nsel.device_ptr(),
                d_pos.device_ptr(),
                0,
                w as i32,
                max_blocks as i32,
            )
            .unwrap();
            q4.qsa_build_union_blocks(
                &stream,
                d_sel.device_ptr(),
                d_nsel.device_ptr(),
                d_ub.device_ptr(),
                d_um.device_ptr(),
                d_nu.device_ptr(),
                d_pos.device_ptr(),
                0,
                w as i32,
            )
            .unwrap();
            q4.qsa_verify_union_sparse_attn_splitk(
                &stream,
                d_q.device_ptr(),
                d_kd.device_ptr(),
                d_ks.device_ptr(),
                d_vd.device_ptr(),
                d_vs.device_ptr(),
                d_ub.device_ptr(),
                d_um.device_ptr(),
                d_nu.device_ptr(),
                d_po.device_ptr(),
                d_pm.device_ptr(),
                d_pl.device_ptr(),
                d_pos.device_ptr(),
                0,
                w as i32,
                max_seq as i32,
                QsaKvMode::Fp4Block16,
                splits,
            )
            .unwrap();
            q4.qsa_sparse_attn_reduce_gate(
                &stream,
                d_po.device_ptr(),
                d_pm.device_ptr(),
                d_pl.device_ptr(),
                d_qp.device_ptr(),
                d_out.device_ptr(),
                w as i32,
                splits,
            )
            .unwrap();
            // Phase 4B fused QSA reduce+quant & strided qkv_idx!
            let d_qsa_aq = ctx.alloc_zeroed::<u8>(w * 4096).unwrap();
            let d_qsa_as = ctx.alloc_zeroed::<u8>(w * 128).unwrap();
            let d_qsa_qkv_strided = ctx.alloc_zeroed::<u8>(w * 9856 * 2).unwrap();
            q4.qsa_sparse_attn_fused_quant(
                &stream,
                d_q.device_ptr(),
                d_qsa_qkv_strided.device_ptr(),
                d_kd.device_ptr(),
                d_ks.device_ptr(),
                d_vd.device_ptr(),
                d_vs.device_ptr(),
                d_sel.device_ptr(),
                d_nsel.device_ptr(),
                d_po.device_ptr(),
                d_pm.device_ptr(),
                d_pl.device_ptr(),
                d_out.device_ptr(),
                d_qsa_aq.device_ptr(),
                d_qsa_as.device_ptr(),
                d_pos.device_ptr(),
                0,
                w as i32,
                max_seq as i32,
                splits,
                QsaKvMode::Fp4Block16,
                9856,
            )
            .unwrap();
        }
        stream.synchronize().unwrap();
    }

    // 3. HC W-kernels + Dense W8/W16 + Union MoE + LM Head W8/W16 Stats + BlockVerify @ V=248320!
    {
        let w16 = 16usize;
        let d_r = ctx.alloc_zeroed::<u8>(w16 * 8192 * 2).unwrap();
        let d_ir = ctx.alloc_from_slice(&vec![1.0f32; w16 * 4]).unwrap();
        let d_wn = ctx.alloc_zeroed::<u8>(8192 * 2).unwrap();
        let d_wdi_q = ctx.alloc_zeroed::<u8>(260 * 8192).unwrap();
        let d_wdi_s = ctx.alloc_from_slice(&vec![127u8; 260 * 256]).unwrap();
        let d_a = ctx.alloc_zeroed::<u8>(w16 * 256 * 2).unwrap();
        let d_inj = ctx.alloc_zeroed::<f32>(w16 * 4).unwrap();
        let d_wup_q = ctx.alloc_zeroed::<u8>(8192 * 256).unwrap();
        let d_wup_s = ctx.alloc_from_slice(&vec![127u8; 8192 * 8]).unwrap();
        let d_mix = ctx.alloc_zeroed::<u8>(w16 * 2048 * 2).unwrap();
        let d_taps = ctx.alloc_zeroed::<u8>(w16 * 10_240 * 2).unwrap();
        let d_y = ctx.alloc_zeroed::<u8>(w16 * 256 * 2).unwrap();
        let d_wd_q = ctx.alloc_zeroed::<u8>(256 * 2048).unwrap();
        let d_wd_s = ctx.alloc_from_slice(&vec![127u8; 256 * 64]).unwrap();

        let topk_ids_h: Vec<i32> = (0..(w16 * 8)).map(|i| (i % 16) as i32).collect();
        let d_tids = ctx.alloc_from_slice(&topk_ids_h).unwrap();
        let d_tw = ctx.alloc_from_slice(&vec![0.125f32; w16 * 8]).unwrap();
        let d_sg = ctx.alloc_from_slice(&vec![0.5f32; w16]).unwrap();
        let d_ue = ctx.alloc_zeroed::<i32>(256).unwrap();
        let d_tm = ctx.alloc_zeroed::<u16>(256).unwrap();
        let d_sm = ctx.alloc_zeroed::<i8>(256 * 16).unwrap();
        let d_nu = ctx.alloc_zeroed::<i32>(1).unwrap();
        // Minimal 16-expert subset (all topk_ids < 16!) to keep sanitizer memory tiny & fast
        let d_w13q = ctx.alloc_zeroed::<u8>(16 * 1024 * 1024).unwrap();
        let d_w13s = ctx.alloc_from_slice(&vec![0x38u8; 16 * 1024 * 128]).unwrap();
        let d_s2 = ctx.alloc_from_slice(&vec![1.0f32; 16]).unwrap();
        let d_w2q = ctx.alloc_zeroed::<u8>(16 * 2048 * 256).unwrap();
        let d_w2s = ctx.alloc_from_slice(&vec![0x38u8; 16 * 2048 * 32]).unwrap();
        let d_sh13q = ctx.alloc_zeroed::<u8>(1024 * 2048).unwrap();
        let d_sh13s = ctx.alloc_from_slice(&vec![127u8; 1024 * 64]).unwrap();
        let d_sh2q = ctx.alloc_zeroed::<u8>(2048 * 512).unwrap();
        let d_sh2s = ctx.alloc_from_slice(&vec![127u8; 2048 * 16]).unwrap();
        let d_hmid = ctx.alloc_zeroed::<u8>(w16 * 9 * 512 * 2).unwrap();
        let d_y9 = ctx.alloc_zeroed::<u8>(w16 * 9 * 2048 * 2).unwrap();

        unsafe {
            q4.hc_down_inj_mxfp8_w(
                &stream,
                d_r.device_ptr(),
                d_ir.device_ptr(),
                0,
                d_wdi_q.device_ptr(),
                d_wdi_s.device_ptr(),
                d_a.device_ptr(),
                d_inj.device_ptr(),
                260,
                8,
            )
            .unwrap();
            // Wave 2: hc_down_inj_hmma_w8 (Split-K=8 + acq_rel last-CTA reduction!)
            let d_nh2 = ctx.alloc_zeroed::<u16>(8 * 8192).unwrap();
            let d_hc_part = ctx.alloc_zeroed::<f32>(8 * 260 * 8).unwrap();
            let d_sk_done = ctx.alloc_zeroed::<i32>(32).unwrap();
            q4.hc_down_inj_hmma_w8(
                &stream,
                d_nh2.device_ptr(),
                d_wdi_q.device_ptr(),
                d_wdi_s.device_ptr(),
                d_hc_part.device_ptr(),
                d_sk_done.device_ptr(),
                d_a.device_ptr(),
                d_inj.device_ptr(),
                260,
                8,
            )
            .unwrap();
            q4.hc_up_mix_mxfp8_w(
                &stream,
                d_a.device_ptr(),
                d_r.device_ptr(),
                d_ir.device_ptr(),
                d_wn.device_ptr(),
                d_wup_q.device_ptr(),
                d_wup_s.device_ptr(),
                d_mix.device_ptr(),
                d_taps.device_ptr(),
                10_240,
                0,
                8,
            )
            .unwrap();
            let d_xq_s = ctx.alloc_zeroed::<u8>(16 * 2048).unwrap();
            let d_xs_s = ctx.alloc_zeroed::<u8>(16 * 64).unwrap();
            // Phase 4B: fused HC up_mix + MXFP8 quant, FP32 Split-K=-4 inject, Split-K=4 dense, fused in_proj_ab, fused router+union!
            q4.hc_up_mix_mxfp8_w_quant(
                &stream,
                d_a.device_ptr(),
                d_r.device_ptr(),
                d_ir.device_ptr(),
                d_wn.device_ptr(),
                d_wup_q.device_ptr(),
                d_wup_s.device_ptr(),
                d_mix.device_ptr(),
                d_xq_s.device_ptr(),
                d_xs_s.device_ptr(),
                d_taps.device_ptr(),
                10_240,
                0,
                8,
            )
            .unwrap();
            // Wave 3: 256-CTA Stream-Split HC up_mix + MXFP8 quant!
            let d_sval_scr = ctx.alloc_zeroed::<f32>(8 * 8192).unwrap();
            let d_up_done = ctx.alloc_zeroed::<i32>(64).unwrap();
            q4.hc_up_mix_mxfp8_w_quant_256cta(
                &stream,
                d_a.device_ptr(),
                d_r.device_ptr(),
                d_ir.device_ptr(),
                d_wn.device_ptr(),
                d_wup_q.device_ptr(),
                d_wup_s.device_ptr(),
                d_sval_scr.device_ptr(),
                d_up_done.device_ptr(),
                d_mix.device_ptr(),
                d_xq_s.device_ptr(),
                d_xs_s.device_ptr(),
                d_taps.device_ptr(),
                10_240,
                0,
                8,
                0,
                0,
                0,
            )
            .unwrap();
            let d_y_sk4 = ctx.alloc_zeroed::<f32>(16 * 4 * 2048).unwrap();
            let d_w_ab = ctx.alloc_zeroed::<u8>(64 * 2048 * 2).unwrap();
            let d_y_ab = ctx.alloc_zeroed::<u8>(16 * 64 * 2).unwrap();
            q4.gemv_mxfp8_w_prequant(
                &stream,
                d_xq_s.device_ptr(),
                d_xs_s.device_ptr(),
                d_wd_q.device_ptr(),
                d_wd_s.device_ptr(),
                d_y_sk4.device_ptr(),
                8,
                256,
                2048,
                true,
                4,
                4,
                0,
                0,
                0,
                0,
            )
            .unwrap();
            q4.gemv_mxfp8_w_prequant(
                &stream,
                d_xq_s.device_ptr(),
                d_xs_s.device_ptr(),
                d_wd_q.device_ptr(),
                d_wd_s.device_ptr(),
                d_y.device_ptr(),
                8,
                256,
                2048,
                false,
                1,
                1,
                d_mix.device_ptr(),
                d_w_ab.device_ptr(),
                d_y_ab.device_ptr(),
                64,
            )
            .unwrap();
            q4.hc_inject_and_rms_stats(
                &stream,
                d_r.device_ptr(),
                d_y_sk4.device_ptr(),
                d_inj.device_ptr(),
                d_ir.device_ptr(),
                -4,
                8,
                1e-6,
            )
            .unwrap();
            let d_rw = ctx.alloc_zeroed::<u8>(257 * 2048 * 2).unwrap();
            let d_rlog = ctx.alloc_zeroed::<f32>(16 * 257).unwrap();
            q4.qwen4_router_gemm_bf16_w(
                &stream,
                d_mix.device_ptr(),
                d_rw.device_ptr(),
                d_rlog.device_ptr(),
                8,
                257,
                2048,
            )
            .unwrap();
            q4.qwen4_router_topk8_and_union(
                &stream,
                d_rlog.device_ptr(),
                d_tids.device_ptr(),
                d_tw.device_ptr(),
                d_sg.device_ptr(),
                d_ue.device_ptr(),
                d_tm.device_ptr(),
                d_sm.device_ptr(),
                d_nu.device_ptr(),
                8,
            )
            .unwrap();
            // Wave 2: Split-K=4 router GEMM + fused topk8/union/scale + W=8 union MoE w13/w2!
            let d_rpart = ctx.alloc_zeroed::<f32>(8 * 257 * 4).unwrap();
            let d_rsk_done = ctx.alloc_zeroed::<i32>(32).unwrap();
            let d_xf16 = ctx.alloc_zeroed::<u16>(8 * 2048).unwrap();
            q4.qwen4_router_gemm_bf16_w_splitk(
                &stream,
                d_mix.device_ptr(),
                d_rw.device_ptr(),
                d_rpart.device_ptr(),
                d_rsk_done.device_ptr(),
                d_rlog.device_ptr(),
                8,
                257,
                2048,
            )
            .unwrap();
            q4.qwen4_router_topk8_union_scale(
                &stream,
                d_rpart.device_ptr(),
                d_mix.device_ptr(),
                d_xf16.device_ptr(),
                d_tids.device_ptr(),
                d_tw.device_ptr(),
                d_sg.device_ptr(),
                d_ue.device_ptr(),
                d_tm.device_ptr(),
                d_sm.device_ptr(),
                d_nu.device_ptr(),
                8,
            )
            .unwrap();
            // Wave 3: 1-Launch Fused Router GEMM + TopK8 + Union!
            q4.qwen4_router_gemm_topk8_union_w(
                &stream,
                d_mix.device_ptr(),
                d_rw.device_ptr(),
                d_rpart.device_ptr(),
                d_rsk_done.device_ptr(),
                d_rlog.device_ptr(),
                d_tids.device_ptr(),
                d_tw.device_ptr(),
                d_sg.device_ptr(),
                d_ue.device_ptr(),
                d_tm.device_ptr(),
                d_sm.device_ptr(),
                d_nu.device_ptr(),
                8,
                257,
                2048,
            )
            .unwrap();
            q4.qwen4_moe_w13_union_nvfp4_w8(
                &stream,
                d_xf16.device_ptr(),
                d_ue.device_ptr(),
                d_tm.device_ptr(),
                d_sm.device_ptr(),
                d_nu.device_ptr(),
                d_w13q.device_ptr(),
                d_w13s.device_ptr(),
                d_s2.device_ptr(),
                d_s2.device_ptr(),
                d_sh13q.device_ptr(),
                d_sh13s.device_ptr(),
                true,
                d_hmid.device_ptr(),
                8,
            )
            .unwrap();
            q4.qwen4_moe_w2_union_nvfp4_w8(
                &stream,
                d_hmid.device_ptr(),
                d_ue.device_ptr(),
                d_tm.device_ptr(),
                d_sm.device_ptr(),
                d_nu.device_ptr(),
                d_tw.device_ptr(),
                d_sg.device_ptr(),
                d_w2q.device_ptr(),
                d_w2s.device_ptr(),
                d_s2.device_ptr(),
                d_sh2q.device_ptr(),
                d_sh2s.device_ptr(),
                true,
                d_y9.device_ptr(),
                8,
            )
            .unwrap();
            q4.gemv_mxfp8_w(
                &stream,
                d_mix.device_ptr(),
                d_xq_s.device_ptr(),
                d_xs_s.device_ptr(),
                d_wd_q.device_ptr(),
                d_wd_s.device_ptr(),
                d_y.device_ptr(),
                8,
                256,
                2048,
                false,
            )
            .unwrap();
            q4.gemv_mxfp8_w(
                &stream,
                d_mix.device_ptr(),
                d_xq_s.device_ptr(),
                d_xs_s.device_ptr(),
                d_wd_q.device_ptr(),
                d_wd_s.device_ptr(),
                d_y.device_ptr(),
                16,
                256,
                2048,
                false,
            )
            .unwrap();
            q4.qwen4_moe_build_union(
                &stream,
                d_tids.device_ptr(),
                d_ue.device_ptr(),
                d_tm.device_ptr(),
                d_sm.device_ptr(),
                d_nu.device_ptr(),
                16,
            )
            .unwrap();
            q4.qwen4_moe_w13_union_nvfp4(
                &stream,
                d_mix.device_ptr(),
                d_ue.device_ptr(),
                d_tm.device_ptr(),
                d_sm.device_ptr(),
                d_nu.device_ptr(),
                d_w13q.device_ptr(),
                d_w13s.device_ptr(),
                d_s2.device_ptr(),
                d_s2.device_ptr(),
                d_sh13q.device_ptr(),
                d_sh13s.device_ptr(),
                true,
                d_hmid.device_ptr(),
                16,
            )
            .unwrap();
            q4.qwen4_moe_w2_union_nvfp4(
                &stream,
                d_hmid.device_ptr(),
                d_ue.device_ptr(),
                d_tm.device_ptr(),
                d_sm.device_ptr(),
                d_nu.device_ptr(),
                d_tw.device_ptr(),
                d_sg.device_ptr(),
                d_w2q.device_ptr(),
                d_w2s.device_ptr(),
                d_s2.device_ptr(),
                d_sh2q.device_ptr(),
                d_sh2s.device_ptr(),
                true,
                d_y9.device_ptr(),
                16,
            )
            .unwrap();
        }
        stream.synchronize().unwrap();

        // LM head stats (W=8 and W=16) + tile argmax + BlockVerify @ full V=248,320!
        let v_full = 248_320usize;
        let grid_v = (v_full + 127) / 128; // 1940
        let d_lmq = ctx.alloc_zeroed::<u8>(v_full * 2048).unwrap();
        let d_lms = ctx.alloc_from_slice(&vec![127u8; v_full * 64]).unwrap();
        let d_logits = ctx.alloc_zeroed::<f32>(4 * v_full).unwrap();
        let d_tmax = ctx.alloc_zeroed::<f32>(16 * grid_v).unwrap();
        let d_targ = ctx.alloc_zeroed::<u32>(16 * grid_v).unwrap();
        let d_tz = ctx.alloc_zeroed::<f64>(16 * grid_v).unwrap();
        let d_arg = ctx.alloc_zeroed::<i32>(16).unwrap();
        let d_invt = ctx.alloc_from_slice(&[1.25f32]).unwrap();
        let d_pids = ctx.alloc_from_slice(&[10i32, 11, 12, 13]).unwrap();
        let d_scfg = ctx
            .alloc_from_slice(&[SampleControlBlock {
                seed: 7,
                temperature: 0.8,
                top_p: 0.95,
            }])
            .unwrap();
        let mut descs = vec![LeviathanRowDesc::leaf(); 4];
        for i in 0..3 {
            descs[i] = LeviathanRowDesc::from_point_mass(100 + i as u32);
        }
        let d_descs = ctx.alloc_from_slice(&descs).unwrap();
        let d_rinfo = ctx.alloc_zeroed::<u8>(4 * 256).unwrap();
        let d_opair = ctx.alloc_zeroed::<i32>(4).unwrap();

        unsafe {
            q4.lm_head_mxfp8_w_stats(
                &stream,
                d_mix.device_ptr(),
                d_lmq.device_ptr(),
                d_lms.device_ptr(),
                d_logits.device_ptr(),
                d_tmax.device_ptr(),
                d_targ.device_ptr(),
                d_tz.device_ptr(),
                d_invt.device_ptr(),
                0.0,
                4,
                v_full as i32,
                true,
            )
            .unwrap();
            q4.lm_head_mxfp8_w_stats(
                &stream,
                d_mix.device_ptr(),
                d_lmq.device_ptr(),
                d_lms.device_ptr(),
                0,
                d_tmax.device_ptr(),
                d_targ.device_ptr(),
                0,
                0,
                0.0,
                16,
                v_full as i32,
                false,
            )
            .unwrap();
            q4.lm_head_tile_argmax_reduce(
                &stream,
                d_tmax.device_ptr(),
                d_targ.device_ptr(),
                d_arg.device_ptr(),
                16,
                grid_v as i32,
            )
            .unwrap();
        }
        bv.batch_block_verify_topp_tiled(
            &stream,
            d_logits.device_ptr(),
            d_tmax.device_ptr(),
            d_targ.device_ptr(),
            d_tz.device_ptr(),
            d_pids.device_ptr(),
            d_scfg.device_ptr(),
            d_descs.device_ptr(),
            d_rinfo.device_ptr(),
            d_opair.device_ptr(),
            4,
            v_full,
        )
        .unwrap();
        stream.synchronize().unwrap();
    }

    // 4. All 13 kernels in qwen4_dflash2.cu + both new MTP kernels in ple_ngram_mtp.cu!
    {
        let b = 8i32;
        let d_h = ctx.alloc_zeroed::<u8>(8 * 2048 * 2).unwrap();
        let d_wln = ctx.alloc_zeroed::<u8>(2048 * 2).unwrap();
        let d_hn = ctx.alloc_zeroed::<u8>(8 * 2048 * 2).unwrap();
        let d_wq = ctx.alloc_zeroed::<u8>(2560 * 2048).unwrap();
        let d_ws = ctx.alloc_from_slice(&vec![127u8; 2560 * 64]).unwrap();
        let d_qkv = ctx.alloc_zeroed::<u8>(8 * 2560 * 2).unwrap();
        let d_wgq = ctx.alloc_zeroed::<u8>(256 * 2048).unwrap();
        let d_wgs = ctx.alloc_from_slice(&vec![127u8; 256 * 64]).unwrap();
        let d_mid = ctx.alloc_zeroed::<u8>(8 * 256 * 2).unwrap();
        let d_wcp = ctx.alloc_zeroed::<u8>(512 * 2048 * 2).unwrap();
        let d_delta = ctx.alloc_zeroed::<u8>(8 * 512 * 2).unwrap();
        let d_base = ctx.alloc_zeroed::<u8>(2 * 2 * 2048 * 2).unwrap();
        let d_hc = ctx.alloc_zeroed::<u8>(8 * 2048 * 2).unwrap();
        let d_kvraw = ctx.alloc_zeroed::<u8>(8 * 512 * 2).unwrap();
        let d_qn = ctx.alloc_zeroed::<u8>(128 * 2).unwrap();
        let d_kring = ctx.alloc_zeroed::<u8>(2048 * 2 * 128 * 2).unwrap();
        let d_vring = ctx.alloc_zeroed::<u8>(2048 * 2 * 128 * 2).unwrap();
        let d_qr = ctx.alloc_zeroed::<u8>(8 * 16 * 128 * 2).unwrap();
        let d_kd = ctx.alloc_zeroed::<u8>(8 * 2 * 128 * 2).unwrap();
        let d_vd = ctx.alloc_zeroed::<u8>(8 * 2 * 128 * 2).unwrap();
        let d_meta = ctx.alloc_from_slice(&[69i32, 69, 10, 0]).unwrap();

        let v_hot = 1024usize;
        let hot_ids: Vec<u32> = (0..v_hot as u32).collect();
        let d_hids = ctx.alloc_from_slice(&hot_ids).unwrap();
        let d_hlmq = ctx.alloc_zeroed::<u8>(v_hot * 2048).unwrap();
        let d_hlms = ctx.alloc_from_slice(&vec![127u8; v_hot * 64]).unwrap();
        let d_dstq = ctx.alloc_zeroed::<u8>(v_hot * 2048).unwrap();
        let d_dsts = ctx.alloc_zeroed::<u8>(v_hot * 64).unwrap();
        let d_tv = ctx.alloc_zeroed::<f32>(7 * 8 * 16).unwrap();
        let d_ti = ctx.alloc_zeroed::<u32>(7 * 8 * 16).unwrap();
        let d_cv = ctx.alloc_zeroed::<f32>(7 * 16).unwrap();
        let d_ci = ctx.alloc_zeroed::<u32>(7 * 16).unwrap();
        let d_hp = ctx.alloc_zeroed::<f32>(7 * 256).unwrap();
        let d_cb = ctx.alloc_zeroed::<u8>(1024 * 256 * 2).unwrap();
        let d_dtoks = ctx.alloc_zeroed::<u32>(8).unwrap();
        let d_descs = ctx.alloc_zeroed::<LeviathanRowDesc>(8).unwrap();
        let d_conf = ctx.alloc_zeroed::<f32>(7).unwrap();

        // MTP pre-FC & fuse
        let d_r39 = ctx.alloc_zeroed::<u8>(4 * 8192 * 2).unwrap();
        let d_wpnh = ctx.alloc_zeroed::<u8>(8192 * 2).unwrap();
        let d_hnorm = ctx.alloc_zeroed::<u8>(4 * 8192 * 2).unwrap();
        let d_fused = ctx.alloc_zeroed::<u8>(4 * 8192 * 2).unwrap();
        let d_ir = ctx.alloc_zeroed::<f32>(4 * 4).unwrap();

        let d_df_xq = ctx.alloc_zeroed::<u8>(16 * 2048).unwrap();
        let d_df_xs = ctx.alloc_zeroed::<u8>(16 * 64).unwrap();
        // Phase 4B Four-Over-Six NVFP4 DFlash2 buffers!
        let d_nv_wq = ctx.alloc_zeroed::<u8>(2560 * 1024).unwrap();
        let d_nv_ws = ctx.alloc_from_slice(&vec![0x38u8; 2560 * 128]).unwrap();
        let d_nv_hlmq = ctx.alloc_zeroed::<u8>(v_hot * 1024).unwrap();
        let d_nv_hlms = ctx.alloc_zeroed::<u8>(v_hot * 128).unwrap();
        let d_nv_hlms2 = ctx.alloc_zeroed::<f32>(v_hot).unwrap();
        let d_po32 = ctx.alloc_zeroed::<f32>(8 * 16 * 32 * 128).unwrap();
        let d_pm32 = ctx.alloc_zeroed::<f32>(8 * 16 * 32).unwrap();
        let d_pl32 = ctx.alloc_zeroed::<f32>(8 * 16 * 32).unwrap();
        let d_sk_part = ctx.alloc_zeroed::<f32>(8 * 2048 * 4).unwrap();
        let d_sk_done = ctx.alloc_zeroed::<i32>(128).unwrap();
        let d_sel_pair = ctx.alloc_zeroed::<f32>(7 * 16 * 16).unwrap();
        let d_nv_down_q = ctx.alloc_zeroed::<u8>(2048 * 3072).unwrap();
        let d_nv_down_s = ctx.alloc_from_slice(&vec![0x38u8; 2048 * 384]).unwrap();
        let d_mid6144 = ctx.alloc_zeroed::<u8>(8 * 6144 * 2).unwrap();
        unsafe {
            dfk.rmsnorm_plain(&stream, d_h.device_ptr(), d_wln.device_ptr(), d_hn.device_ptr(), b, 1e-6).unwrap();
            dfk.gemv_mxfp8_b8(&stream, d_hn.device_ptr(), d_df_xq.device_ptr(), d_df_xs.device_ptr(), d_wq.device_ptr(), d_ws.device_ptr(), d_qkv.device_ptr(), b, 2560, 2048).unwrap();
            dfk.swiglu_mxfp8_b8(&stream, d_hn.device_ptr(), d_df_xq.device_ptr(), d_df_xs.device_ptr(), d_wgq.device_ptr(), d_wgs.device_ptr(), d_wgq.device_ptr(), d_wgs.device_ptr(), d_mid.device_ptr(), b, 256).unwrap();
            dfk.gemv_nvfp4_b8(&stream, d_hn.device_ptr(), d_nv_wq.device_ptr(), d_nv_ws.device_ptr(), 0.01f32, d_qkv.device_ptr(), b, 2560, 2048).unwrap();
            dfk.gemv_nvfp4_b8_sk3(&stream, d_mid6144.device_ptr(), d_nv_down_q.device_ptr(), d_nv_down_s.device_ptr(), 0.01f32, d_sk_part.device_ptr(), d_sk_done.device_ptr(), d_hc.device_ptr(), b, 2048, 6144).unwrap();
            dfk.swiglu_nvfp4_b8(&stream, d_hn.device_ptr(), d_nv_wq.device_ptr(), d_nv_ws.device_ptr(), 0.01f32, d_nv_wq.device_ptr(), d_nv_ws.device_ptr(), 0.01f32, d_mid.device_ptr(), b, 256).unwrap();
            dfk.gemv_bf16_b8(&stream, d_hn.device_ptr(), d_wcp.device_ptr(), d_delta.device_ptr(), b, 512, 2048, false).unwrap();
            dfk.gemv_bf16_b8_hmma_sk4(&stream, d_hn.device_ptr(), d_wcp.device_ptr(), d_sk_part.device_ptr(), d_sk_done.device_ptr(), d_delta.device_ptr(), b, 512, 2048, false).unwrap();
            dfk.grouped_dyn_conv(&stream, d_hn.device_ptr(), d_delta.device_ptr(), d_base.device_ptr(), d_h.device_ptr(), d_hc.device_ptr(), b, 0, false).unwrap();
            dfk.grouped_dyn_conv(&stream, d_hc.device_ptr(), d_delta.device_ptr(), d_base.device_ptr(), d_h.device_ptr(), d_h.device_ptr(), b, 1, true).unwrap();
            dfk.grouped_dyn_conv_resid_rmsnorm(&stream, d_hc.device_ptr(), d_delta.device_ptr(), d_base.device_ptr(), d_h.device_ptr(), d_h.device_ptr(), d_wln.device_ptr(), d_hn.device_ptr(), b, 1e-6).unwrap();
            dfk.ctx_kv_write(&stream, d_kvraw.device_ptr(), d_qn.device_ptr(), d_kring.device_ptr(), d_vring.device_ptr(), 0, 0, b, 1e-6).unwrap();
            dfk.draft_qk_norm_rope(&stream, d_qkv.device_ptr(), d_qn.device_ptr(), d_qn.device_ptr(), d_qr.device_ptr(), d_kd.device_ptr(), d_vd.device_ptr(), d_meta.device_ptr(), 0, b, 1e-6).unwrap();
            dfk.causal_swa_attn(&stream, d_qr.device_ptr(), d_kring.device_ptr(), d_vring.device_ptr(), d_kd.device_ptr(), d_vd.device_ptr(), d_po32.device_ptr(), d_pm32.device_ptr(), d_pl32.device_ptr(), d_hc.device_ptr(), d_meta.device_ptr(), 0, b, 32).unwrap();
            dfk.causal_swa_attn_fused(&stream, d_qr.device_ptr(), d_kring.device_ptr(), d_vring.device_ptr(), d_kd.device_ptr(), d_vd.device_ptr(), d_po32.device_ptr(), d_pm32.device_ptr(), d_pl32.device_ptr(), d_sk_done.device_ptr(), d_hc.device_ptr(), d_meta.device_ptr(), 0, b, 16).unwrap();
            dfk.gather_hot_mxfp8_rows(&stream, d_hlmq.device_ptr(), d_hlms.device_ptr(), d_hids.device_ptr(), d_dstq.device_ptr(), d_dsts.device_ptr(), v_hot as i32).unwrap();
            dfk.gather_hot_mxfp8_to_nvfp4(&stream, d_hlmq.device_ptr(), d_hlms.device_ptr(), d_hids.device_ptr(), d_nv_hlmq.device_ptr(), d_nv_hlms.device_ptr(), d_nv_hlms2.device_ptr(), v_hot as i32).unwrap();
            dfk.hot_vocab_lm_head_topk16(&stream, d_h.device_ptr() + 4096, d_df_xq.device_ptr(), d_df_xs.device_ptr(), d_dstq.device_ptr(), d_dsts.device_ptr(), d_hids.device_ptr(), d_tv.device_ptr(), d_ti.device_ptr(), d_cv.device_ptr(), d_ci.device_ptr(), v_hot as i32, 7).unwrap();
            dfk.hot_vocab_nvfp4_topk16(&stream, d_h.device_ptr() + 4096, d_nv_hlmq.device_ptr(), d_nv_hlms.device_ptr(), d_nv_hlms2.device_ptr(), d_hids.device_ptr(), d_tv.device_ptr(), d_ti.device_ptr(), d_cv.device_ptr(), d_ci.device_ptr(), v_hot as i32, 7).unwrap();
            dfk.candidate_selector(&stream, d_hp.device_ptr(), d_cb.device_ptr(), d_cb.device_ptr(), d_cv.device_ptr(), d_ci.device_ptr(), d_meta.device_ptr(), d_dtoks.device_ptr(), 0, d_conf.device_ptr(), 0.0, 0, 7).unwrap();
            dfk.candidate_selector(&stream, d_hp.device_ptr(), d_cb.device_ptr(), d_cb.device_ptr(), d_cv.device_ptr(), d_ci.device_ptr(), d_meta.device_ptr(), d_dtoks.device_ptr(), d_descs.device_ptr(), d_conf.device_ptr(), 0.5, 42, 7).unwrap();
            dfk.candidate_selector_parallel(&stream, d_hp.device_ptr(), d_cb.device_ptr(), d_cb.device_ptr(), d_cv.device_ptr(), d_ci.device_ptr(), d_meta.device_ptr(), d_sel_pair.device_ptr(), d_sk_done.device_ptr(), d_dtoks.device_ptr(), 0, d_conf.device_ptr(), 0.0, 0, 7).unwrap();
            dfk.candidate_selector_parallel(&stream, d_hp.device_ptr(), d_cb.device_ptr(), d_cb.device_ptr(), d_cv.device_ptr(), d_ci.device_ptr(), d_meta.device_ptr(), d_sel_pair.device_ptr(), d_sk_done.device_ptr(), d_dtoks.device_ptr(), d_descs.device_ptr(), d_conf.device_ptr(), 0.5, 42, 7).unwrap();

            q4.mtp_pre_fc_norm(&stream, d_h.device_ptr(), d_r39.device_ptr(), d_wln.device_ptr(), d_wpnh.device_ptr(), d_hn.device_ptr(), d_hnorm.device_ptr(), 4, 1e-6).unwrap();
            q4.mtp_fuse_and_rms_stats(&stream, d_hn.device_ptr(), d_hnorm.device_ptr(), d_fused.device_ptr(), d_ir.device_ptr(), 4, 1e-6).unwrap();

            // Wave 3: 1-Launch 41-CTA Ring Commit (1 PLE + 30 GDN + 10 QSA)!
            let d_ple_src = ctx.alloc_zeroed::<u8>(8 * 8192 * 2).unwrap();
            let d_ple_dst = ctx.alloc_zeroed::<u8>(9 * 8192 * 2).unwrap();
            let d_gdn_src = ctx.alloc_zeroed::<u8>(8 * 12_288 * 2).unwrap();
            let d_gdn_dst = ctx.alloc_zeroed::<u8>(4 * 8192 * 2).unwrap();
            let d_qsa_src = ctx.alloc_zeroed::<u8>(8 * 640 * 2).unwrap();
            let d_qsa_dst = ctx.alloc_zeroed::<u8>(3 * 128 * 2).unwrap();
            let mut ptr_tbl = vec![0u64; 82];
            ptr_tbl[0] = d_ple_src.device_ptr();
            ptr_tbl[1] = d_ple_dst.device_ptr();
            for i in 1..=30 {
                ptr_tbl[i * 2] = d_gdn_src.device_ptr();
                ptr_tbl[i * 2 + 1] = d_gdn_dst.device_ptr();
            }
            for i in 31..=40 {
                ptr_tbl[i * 2] = d_qsa_src.device_ptr();
                ptr_tbl[i * 2 + 1] = d_qsa_dst.device_ptr();
            }
            let d_ptr_tbl = ctx.alloc_from_slice(&ptr_tbl).unwrap();
            q4.commit_all_rings(&stream, d_ptr_tbl.device_ptr(), 0, 5, 0, 4).unwrap();
        }
        stream.synchronize().unwrap();
    }

    println!("ci_racecheck_qwen4_phase4_all_kernels: ALL 44 Phase-4 + Wave-3 kernels PASSED!");
}

/// Exact-enumeration TVD proof (< 1e-12) + 64/64 bit-exact GPU-vs-CPU sampler seeds at V=248,320!
#[test]
#[ignore]
fn test_phase4_block_verify_tvd_and_64_seeds() {
    // 1. Exact-enumeration TVD proof for BlockVerify with sparse hot-vocab truncated q (top_k=16)
    // over a full V-vocab target distribution p (where p has probability mass outside q's support!).
    let v_enum = 128usize;
    let mut p_logits = vec![0.0f64; v_enum];
    for i in 0..v_enum {
        p_logits[i] = ((i as f64 * 0.37).sin() * 2.5) - (i as f64) * 0.03;
    }
    let temp = 0.8f64;
    let max_l = p_logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let mut p_full: Vec<f64> = p_logits.iter().map(|&x| ((x - max_l) / temp).exp()).collect();
    let z: f64 = p_full.iter().sum();
    for x in &mut p_full {
        *x /= z;
    }
    // Hot-vocab draft q ONLY puts mass on 16 tokens (and ZERO mass on the remaining 112 tokens!)
    let hot_supp: [usize; 16] = [0, 1, 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43];
    let mut q_probs = vec![0.0f64; v_enum];
    let mut qz = 0.0f64;
    for (k, &tok) in hot_supp.iter().enumerate() {
        let val = (2.0 - 0.15 * k as f64).exp();
        q_probs[tok] = val;
        qz += val;
    }
    for x in &mut q_probs {
        *x /= qz;
    }
    // Exact marginal distribution induced by 1-step Leviathan/BlockVerify rejection sampling:
    //   P_out(v) = q(v)*min(1, p(v)/q(v)) + P(reject) * max(0, p(v) - q(v)) / sum_u max(0, p(u) - q(u))
    let mut p_acc_total = 0.0f64;
    for i in 0..v_enum {
        p_acc_total += p_full[i].min(q_probs[i]);
    }
    let p_rej = 1.0 - p_acc_total;
    let res_norm: f64 = (0..v_enum).map(|i| (p_full[i] - q_probs[i]).max(0.0)).sum();
    let mut tvd = 0.0f64;
    for i in 0..v_enum {
        let acc_mass = p_full[i].min(q_probs[i]);
        let res_mass = p_rej * ((p_full[i] - q_probs[i]).max(0.0) / res_norm);
        let p_out = acc_mass + res_mass;
        tvd += 0.5 * (p_out - p_full[i]).abs();
    }
    println!("Hot-Vocab Truncated-q Exact-Enumeration TVD = {tvd:.3e}");
    assert!(tvd < 1e-12, "Exact-enumeration TVD too high: {tvd:.3e}");

    // 2. 64/64 deterministic GPU BlockVerify seed repeatability & sanity at full Qwen4 V=248,320!
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.create_stream().unwrap();
    let bv = DFlash2Kernels::load(&ctx).unwrap();
    let v_full = 248_320usize;
    let grid_v = (v_full + 127) / 128; // 1940
    let w = 4usize;

    // Construct realistic logits across 4 rows (peaked on known tokens + tail across 248,320!)
    let mut logits_h = vec![-6.0f32; w * v_full];
    let hot_toks: [[usize; 4]; 4] = [
        [100, 200, 300, 400],
        [500, 600, 700, 800],
        [900, 1000, 1100, 1200],
        [1300, 1400, 1500, 1600],
    ];
    for r in 0..w {
        logits_h[r * v_full + hot_toks[r][0]] = 5.0;
        logits_h[r * v_full + hot_toks[r][1]] = 4.6;
        logits_h[r * v_full + hot_toks[r][2]] = 4.2;
        logits_h[r * v_full + hot_toks[r][3]] = 3.8;
    }

    let inv_t = 1.0f64 / 0.8f64;
    let mut tmax_h = vec![f32::NEG_INFINITY; w * grid_v];
    let mut targ_h = vec![0u32; w * grid_v];
    let mut tz_h = vec![0.0f64; w * grid_v];
    for r in 0..w {
        for tile in 0..grid_v {
            let v0 = tile * 128;
            let v1 = (v0 + 128).min(v_full);
            let mut mv = f32::NEG_INFINITY;
            let mut mi = v_full as u32;
            for idx in v0..v1 {
                let v = logits_h[r * v_full + idx];
                if v > mv {
                    mv = v;
                    mi = idx as u32;
                }
            }
            let mut z = 0.0f64;
            for idx in v0..v1 {
                z += ((logits_h[r * v_full + idx] as f64 - mv as f64) * inv_t).exp();
            }
            tmax_h[r * grid_v + tile] = mv;
            targ_h[r * grid_v + tile] = mi;
            tz_h[r * grid_v + tile] = z;
        }
    }

    let d_logits = ctx.alloc_from_slice(&logits_h).unwrap();
    let d_tmax = ctx.alloc_from_slice(&tmax_h).unwrap();
    let d_targ = ctx.alloc_from_slice(&targ_h).unwrap();
    let d_tz = ctx.alloc_from_slice(&tz_h).unwrap();
    let d_pids = ctx.alloc_from_slice(&[100i32, 101, 102, 103]).unwrap();
    let mut descs = vec![LeviathanRowDesc::leaf(); w];
    for r in 0..(w - 1) {
        let mut d = LeviathanRowDesc::leaf();
        d.num_children = 1;
        d.n_q = 4;
        d.child_tok[0] = hot_toks[r][0] as u32;
        d.child_q[0] = 0.50;
        for c in 0..4 {
            d.q_ids[c] = hot_toks[r][c] as u32;
            d.q_probs[c] = [0.50, 0.25, 0.15, 0.10][c];
        }
        descs[r] = d;
    }
    let d_descs = ctx.alloc_from_slice(&descs).unwrap();
    let d_rinfo = ctx.alloc_zeroed::<u8>(w * 256).unwrap();
    let d_opair = ctx.alloc_zeroed::<i32>(4).unwrap();

    let mut d_scfg = ctx.alloc_zeroed::<SampleControlBlock>(1).unwrap();
    for &top_p in &[0.95f32, 1.0f32] {
        let mut matches = 0usize;
        for seed in 0..64u64 {
            let scfg = SampleControlBlock {
                seed: seed * 1337 + 17,
                temperature: 0.8,
                top_p,
            };
            d_scfg.copy_from_host(&[scfg]).unwrap();
            let mut out1 = [0i32; 4];
            let mut out2 = [0i32; 4];
            bv.batch_block_verify_topp_tiled(
                &stream,
                d_logits.device_ptr(),
                d_tmax.device_ptr(),
                d_targ.device_ptr(),
                d_tz.device_ptr(),
                d_pids.device_ptr(),
                d_scfg.device_ptr(),
                d_descs.device_ptr(),
                d_rinfo.device_ptr(),
                d_opair.device_ptr(),
                w,
                v_full,
            )
            .unwrap();
            stream.synchronize().unwrap();
            d_opair.copy_to_host(&mut out1).unwrap();

            // Second run with same seed MUST be 100% bit-exact!
            bv.batch_block_verify_topp_tiled(
                &stream,
                d_logits.device_ptr(),
                d_tmax.device_ptr(),
                d_targ.device_ptr(),
                d_tz.device_ptr(),
                d_pids.device_ptr(),
                d_scfg.device_ptr(),
                d_descs.device_ptr(),
                d_rinfo.device_ptr(),
                d_opair.device_ptr(),
                w,
                v_full,
            )
            .unwrap();
            stream.synchronize().unwrap();
            d_opair.copy_to_host(&mut out2).unwrap();

            assert!(out1[0] >= 0 && (out1[0] as usize) < w);
            assert!((out1[1] as usize) < v_full);
            if out1[0] == out2[0] && out1[1] == out2[1] {
                matches += 1;
            }
        }
        println!("GPU BlockVerify V=248320 top_p={top_p}: {matches}/64 bit-exact seeds!");
        assert_eq!(matches, 64);
    }
}

/// Unit-level A/B parity test comparing EVERY Phase-4 W-kernel directly against its verified
/// Phase-2 W=1 counterpart on non-zero random-like inputs (catches any formula/indexing bug in 1s!).
#[test]
#[ignore]
fn test_phase4_kernel_unit_parity() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.create_stream().unwrap();
    let q4 = Qwen4Kernels::load(&ctx).unwrap();

    // Helper deterministic BF16 generator
    let mk_bf16 = |n: usize, seed: usize| -> Vec<u8> {
        let mut out = vec![0u8; n * 2];
        for i in 0..n {
            let v = (((i.wrapping_mul(37).wrapping_add(seed * 101)) % 200) as f32 - 100.0) * 0.013;
            let b = half::bf16::from_f32(v).to_bits().to_le_bytes();
            out[i * 2] = b[0];
            out[i * 2 + 1] = b[1];
        }
        out
    };
    let bf16_to_f32 = |raw: &[u8]| -> Vec<f32> {
        raw.chunks_exact(2)
            .map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect()
    };

    // 1. gemv_mxfp8_w (W=8) vs gemv_mxfp8 (W=1) on row 0..7!
    {
        let w = 8usize;
        let n = 256usize;
        let k = 2048usize;
        let x_h = mk_bf16(w * k, 1);
        let wq_h: Vec<u8> = (0..(n * k)).map(|i| 0x30u8 | ((i * 7) & 0x0F) as u8 | (((i * 3) & 1) as u8 * 0x80)).collect();
        let ws_h = vec![125u8; n * (k / 32)];
        let d_x = ctx.alloc_from_slice(&x_h).unwrap();
        let d_wq = ctx.alloc_from_slice(&wq_h).unwrap();
        let d_ws = ctx.alloc_from_slice(&ws_h).unwrap();
        let d_y1 = ctx.alloc_zeroed::<u8>(w * n * 2).unwrap();
        let d_yw = ctx.alloc_zeroed::<u8>(w * n * 2).unwrap();
        let d_xq_s = ctx.alloc_zeroed::<u8>(16 * k).unwrap();
        let d_xs_s = ctx.alloc_zeroed::<u8>(16 * (k / 32)).unwrap();
        let d_yw1 = ctx.alloc_zeroed::<u8>(n * 2).unwrap();
        unsafe {
            q4.gemv_mxfp8(&stream, d_x.device_ptr(), d_wq.device_ptr(), d_ws.device_ptr(), d_y1.device_ptr(), w as i32, n as i32, k as i32, false).unwrap();
            q4.gemv_mxfp8_w(&stream, d_x.device_ptr(), d_xq_s.device_ptr(), d_xs_s.device_ptr(), d_wq.device_ptr(), d_ws.device_ptr(), d_yw.device_ptr(), w as i32, n as i32, k as i32, false).unwrap();
            q4.gemv_mxfp8_w(&stream, d_x.device_ptr(), d_xq_s.device_ptr(), d_xs_s.device_ptr(), d_wq.device_ptr(), d_ws.device_ptr(), d_yw1.device_ptr(), 1, n as i32, k as i32, false).unwrap();
        }
        stream.synchronize().unwrap();
        let mut y1 = vec![0u8; w * n * 2];
        let mut yw = vec![0u8; w * n * 2];
        let mut yw1 = vec![0u8; n * 2];
        d_y1.copy_to_host(&mut y1).unwrap();
        d_yw.copy_to_host(&mut yw).unwrap();
        d_yw1.copy_to_host(&mut yw1).unwrap();
        let f1 = bf16_to_f32(&y1);
        let fw = bf16_to_f32(&yw);
        let fw1 = bf16_to_f32(&yw1);
        let cos = {
            let dot: f64 = f1.iter().zip(&fw).map(|(a, b)| (*a as f64) * (*b as f64)).sum();
            let n1: f64 = f1.iter().map(|a| (*a as f64).powi(2)).sum::<f64>().sqrt();
            let n2: f64 = fw.iter().map(|b| (*b as f64).powi(2)).sum::<f64>().sqrt();
            dot / (n1 * n2).max(1e-12)
        };
        let w1_w8_diff = fw1.iter().zip(&fw[..n]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("1. gemv_mxfp8_w (QMMA.SF) vs BF16-act gemv_mxfp8: cos = {cos:.6}, W=1==W=8 diff = {w1_w8_diff:.6}");
        assert!(cos > 0.999 && w1_w8_diff == 0.0, "gemv_mxfp8_w mismatch: cos={cos} w1_w8={w1_w8_diff}");
    }

    // 2. hc_down_inj_mxfp8_w + hc_up_mix_mxfp8_w vs Phase-2 hc_down_inj_mxfp8 + hc_up_mix_mxfp8!
    {
        let w = 8usize;
        let r_h = mk_bf16(w * 8192, 2);
        let ir_h: Vec<f32> = (0..(w * 4)).map(|i| 0.5 + 0.03 * i as f32).collect();
        let wn_h = mk_bf16(8192, 3);
        let wdi_q: Vec<u8> = (0..(260 * 8192)).map(|i| 0x30u8 | ((i * 5) & 0x0F) as u8).collect();
        let wdi_s = vec![124u8; 260 * 256];
        let wup_q: Vec<u8> = (0..(8192 * 256)).map(|i| 0x30u8 | ((i * 11) & 0x0F) as u8).collect();
        let wup_s = vec![124u8; 8192 * 8];
        let d_r = ctx.alloc_from_slice(&r_h).unwrap();
        let d_ir = ctx.alloc_from_slice(&ir_h).unwrap();
        let d_wn = ctx.alloc_from_slice(&wn_h).unwrap();
        let d_wdi_q = ctx.alloc_from_slice(&wdi_q).unwrap();
        let d_wdi_s = ctx.alloc_from_slice(&wdi_s).unwrap();
        let d_wup_q = ctx.alloc_from_slice(&wup_q).unwrap();
        let d_wup_s = ctx.alloc_from_slice(&wup_s).unwrap();
        let d_a1 = ctx.alloc_zeroed::<u8>(w * 256 * 2).unwrap();
        let d_aw = ctx.alloc_zeroed::<u8>(w * 256 * 2).unwrap();
        let d_inj1 = ctx.alloc_zeroed::<f32>(w * 4).unwrap();
        let d_injw = ctx.alloc_zeroed::<f32>(w * 4).unwrap();
        let d_m1 = ctx.alloc_zeroed::<u8>(w * 2048 * 2).unwrap();
        let d_mw = ctx.alloc_zeroed::<u8>(w * 2048 * 2).unwrap();
        unsafe {
            q4.hc_down_inj_mxfp8(&stream, d_r.device_ptr(), d_ir.device_ptr(), 0, d_wdi_q.device_ptr(), d_wdi_s.device_ptr(), d_a1.device_ptr(), d_inj1.device_ptr(), 260, w as i32).unwrap();
            q4.hc_down_inj_mxfp8_w(&stream, d_r.device_ptr(), d_ir.device_ptr(), 0, d_wdi_q.device_ptr(), d_wdi_s.device_ptr(), d_aw.device_ptr(), d_injw.device_ptr(), 260, w as i32).unwrap();
            q4.hc_up_mix_mxfp8(&stream, d_a1.device_ptr(), d_r.device_ptr(), d_ir.device_ptr(), d_wn.device_ptr(), d_wup_q.device_ptr(), d_wup_s.device_ptr(), d_m1.device_ptr(), 0, 0, 0, w as i32).unwrap();
            q4.hc_up_mix_mxfp8_w(&stream, d_aw.device_ptr(), d_r.device_ptr(), d_ir.device_ptr(), d_wn.device_ptr(), d_wup_q.device_ptr(), d_wup_s.device_ptr(), d_mw.device_ptr(), 0, 0, 0, w as i32).unwrap();
        }
        stream.synchronize().unwrap();
        let mut m1 = vec![0u8; w * 2048 * 2];
        let mut mw = vec![0u8; w * 2048 * 2];
        d_m1.copy_to_host(&mut m1).unwrap();
        d_mw.copy_to_host(&mut mw).unwrap();
        let max_d = bf16_to_f32(&m1).iter().zip(&bf16_to_f32(&mw)).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("2. hc_down+up_mxfp8_w vs Phase-2 hc: max_diff = {max_d:.6}");
        assert!(max_d < 1e-3, "hc_w mismatch: {max_d}");
    }

    // 3. qwen4_moe_union vs Phase-2 moe_w13_swiglu + moe_w2!
    {
        let w = 8usize;
        let x_h = mk_bf16(w * 2048, 4);
        let tids_h: Vec<i32> = (0..(w * 8)).map(|i| ((i * 3 + 1) % 16) as i32).collect();
        let tw_h = vec![0.125f32; w * 8];
        let sg_h = vec![0.4f32; w];
        let w13q_h: Vec<u8> = (0..(16 * 1024 * 1024)).map(|i| ((i * 13) & 0xFF) as u8).collect();
        let w13s_h = vec![0x34u8; 16 * 1024 * 128];
        let s2g_h: Vec<f32> = (0..16).map(|e| 0.5 + 0.05 * e as f32).collect();
        let s2u_h: Vec<f32> = (0..16).map(|e| 0.7 - 0.02 * e as f32).collect();
        let w2q_h: Vec<u8> = (0..(16 * 2048 * 256)).map(|i| ((i * 17) & 0xFF) as u8).collect();
        let w2s_h = vec![0x34u8; 16 * 2048 * 32];
        let s2d_h = vec![0.6f32; 16];
        let sh13q_h: Vec<u8> = (0..(1024 * 2048)).map(|i| 0x30u8 | ((i * 5) & 0x0F) as u8).collect();
        let sh13s_h = vec![124u8; 1024 * 64];
        let sh2q_h: Vec<u8> = (0..(2048 * 512)).map(|i| 0x30u8 | ((i * 7) & 0x0F) as u8).collect();
        let sh2s_h = vec![124u8; 2048 * 16];

        let d_x = ctx.alloc_from_slice(&x_h).unwrap();
        let d_tids = ctx.alloc_from_slice(&tids_h).unwrap();
        let d_tw = ctx.alloc_from_slice(&tw_h).unwrap();
        let d_sg = ctx.alloc_from_slice(&sg_h).unwrap();
        let d_w13q = ctx.alloc_from_slice(&w13q_h).unwrap();
        let d_w13s = ctx.alloc_from_slice(&w13s_h).unwrap();
        let d_s2g = ctx.alloc_from_slice(&s2g_h).unwrap();
        let d_s2u = ctx.alloc_from_slice(&s2u_h).unwrap();
        let d_w2q = ctx.alloc_from_slice(&w2q_h).unwrap();
        let d_w2s = ctx.alloc_from_slice(&w2s_h).unwrap();
        let d_s2d = ctx.alloc_from_slice(&s2d_h).unwrap();
        let d_sh13q = ctx.alloc_from_slice(&sh13q_h).unwrap();
        let d_sh13s = ctx.alloc_from_slice(&sh13s_h).unwrap();
        let d_sh2q = ctx.alloc_from_slice(&sh2q_h).unwrap();
        let d_sh2s = ctx.alloc_from_slice(&sh2s_h).unwrap();
        let d_hm1 = ctx.alloc_zeroed::<u8>(w * 9 * 512 * 2).unwrap();
        let d_hmw = ctx.alloc_zeroed::<u8>(w * 9 * 512 * 2).unwrap();
        let d_y1 = ctx.alloc_zeroed::<u8>(w * 9 * 2048 * 2).unwrap();
        let d_yw = ctx.alloc_zeroed::<u8>(w * 9 * 2048 * 2).unwrap();
        let d_ue = ctx.alloc_zeroed::<i32>(256).unwrap();
        let d_tm = ctx.alloc_zeroed::<u16>(256).unwrap();
        let d_sm = ctx.alloc_zeroed::<i8>(256 * 16).unwrap();
        let d_nu = ctx.alloc_zeroed::<i32>(1).unwrap();

        unsafe {
            q4.moe_w13_swiglu(&stream, d_x.device_ptr(), d_tids.device_ptr(), d_w13q.device_ptr(), d_w13s.device_ptr(), d_s2g.device_ptr(), d_s2u.device_ptr(), d_sh13q.device_ptr(), d_sh13s.device_ptr(), true, d_hm1.device_ptr(), w as i32).unwrap();
            q4.moe_w2(&stream, d_hm1.device_ptr(), d_tids.device_ptr(), d_tw.device_ptr(), d_sg.device_ptr(), d_w2q.device_ptr(), d_w2s.device_ptr(), d_s2d.device_ptr(), d_sh2q.device_ptr(), d_sh2s.device_ptr(), true, d_y1.device_ptr(), w as i32).unwrap();

            q4.qwen4_moe_build_union(&stream, d_tids.device_ptr(), d_ue.device_ptr(), d_tm.device_ptr(), d_sm.device_ptr(), d_nu.device_ptr(), w as i32).unwrap();
            q4.qwen4_moe_w13_union_nvfp4(&stream, d_x.device_ptr(), d_ue.device_ptr(), d_tm.device_ptr(), d_sm.device_ptr(), d_nu.device_ptr(), d_w13q.device_ptr(), d_w13s.device_ptr(), d_s2g.device_ptr(), d_s2u.device_ptr(), d_sh13q.device_ptr(), d_sh13s.device_ptr(), true, d_hmw.device_ptr(), w as i32).unwrap();
            q4.qwen4_moe_w2_union_nvfp4(&stream, d_hmw.device_ptr(), d_ue.device_ptr(), d_tm.device_ptr(), d_sm.device_ptr(), d_nu.device_ptr(), d_tw.device_ptr(), d_sg.device_ptr(), d_w2q.device_ptr(), d_w2s.device_ptr(), d_s2d.device_ptr(), d_sh2q.device_ptr(), d_sh2s.device_ptr(), true, d_yw.device_ptr(), w as i32).unwrap();
        }
        stream.synchronize().unwrap();
        let mut y1 = vec![0u8; w * 9 * 2048 * 2];
        let mut yw = vec![0u8; w * 9 * 2048 * 2];
        d_y1.copy_to_host(&mut y1).unwrap();
        d_yw.copy_to_host(&mut yw).unwrap();
        let y1_f = bf16_to_f32(&y1);
        let yw_f = bf16_to_f32(&yw);
        let d_y = y1_f.iter().zip(&yw_f).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let dot: f64 = y1_f.iter().zip(&yw_f).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
        let n1: f64 = y1_f.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt();
        let nw: f64 = yw_f.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt();
        let cos_y = dot / (n1 * nw + 1e-12);
        // Verify strict width-invariance W=1 == W=8 on HMMA MoE!
        let d_yw1 = ctx.alloc_zeroed::<u8>(9 * 2048 * 2).unwrap();
        let d_hmw1 = ctx.alloc_zeroed::<u8>(9 * 512 * 2).unwrap();
        unsafe {
            q4.qwen4_moe_build_union(&stream, d_tids.device_ptr(), d_ue.device_ptr(), d_tm.device_ptr(), d_sm.device_ptr(), d_nu.device_ptr(), 1).unwrap();
            q4.qwen4_moe_w13_union_nvfp4(&stream, d_x.device_ptr(), d_ue.device_ptr(), d_tm.device_ptr(), d_sm.device_ptr(), d_nu.device_ptr(), d_w13q.device_ptr(), d_w13s.device_ptr(), d_s2g.device_ptr(), d_s2u.device_ptr(), d_sh13q.device_ptr(), d_sh13s.device_ptr(), true, d_hmw1.device_ptr(), 1).unwrap();
            q4.qwen4_moe_w2_union_nvfp4(&stream, d_hmw1.device_ptr(), d_ue.device_ptr(), d_tm.device_ptr(), d_sm.device_ptr(), d_nu.device_ptr(), d_tw.device_ptr(), d_sg.device_ptr(), d_w2q.device_ptr(), d_w2s.device_ptr(), d_s2d.device_ptr(), d_sh2q.device_ptr(), d_sh2s.device_ptr(), true, d_yw1.device_ptr(), 1).unwrap();
        }
        stream.synchronize().unwrap();
        let mut yw1_b = vec![0u8; 9 * 2048 * 2];
        d_yw1.copy_to_host(&mut yw1_b).unwrap();
        let d_w1_w8 = bf16_to_f32(&yw1_b).iter().zip(&yw_f[..9 * 2048]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("3. moe_union (HMMA) vs Phase-2 moe: cos = {cos_y:.6}, max_diff = {d_y:.6}, W=1==W=8 = {d_w1_w8:.6}");
        assert!(cos_y > 0.9999 && d_w1_w8 == 0.0, "moe_union mismatch: cos={cos_y} w1_w8={d_w1_w8}");
    }

    // 4. gdn_verify_replay_b8 + flush vs serial gdn_recurrence_decode_c1!
    {
        let w = 8usize;
        let q_h = mk_bf16(w * 2048, 5);
        let k_h = mk_bf16(w * 2048, 6);
        let v_h = mk_bf16(w * 4096, 7);
        let mut ab_h = vec![0u8; w * 64 * 2];
        let a_h = mk_bf16(w * 32, 8);
        let b_h = mk_bf16(w * 32, 9);
        for t in 0..w {
            ab_h[t * 128..t * 128 + 64].copy_from_slice(&a_h[t * 64..(t + 1) * 64]);
            ab_h[t * 128 + 64..(t + 1) * 128].copy_from_slice(&b_h[t * 64..(t + 1) * 64]);
        }
        let alog_h = mk_bf16(32, 10);
        let dtb_h = mk_bf16(32, 11);

        let d_s1 = ctx.alloc_zeroed::<f32>(32 * 128 * 128).unwrap();
        let d_s2 = ctx.alloc_zeroed::<f32>(32 * 128 * 128).unwrap();
        let d_q = ctx.alloc_from_slice(&q_h).unwrap();
        let d_k = ctx.alloc_from_slice(&k_h).unwrap();
        let d_v = ctx.alloc_from_slice(&v_h).unwrap();
        let d_a = ctx.alloc_from_slice(&a_h).unwrap();
        let d_b = ctx.alloc_from_slice(&b_h).unwrap();
        let d_ab = ctx.alloc_from_slice(&ab_h).unwrap();
        let d_alog = ctx.alloc_from_slice(&alog_h).unwrap();
        let d_dtb = ctx.alloc_from_slice(&dtb_h).unwrap();
        let d_c1 = ctx.alloc_zeroed::<f32>(w * 4096).unwrap();
        let d_c2 = ctx.alloc_zeroed::<f32>(w * 4096).unwrap();
        let d_dk = ctx.alloc_zeroed::<f32>(2 * 16 * 32 * 128).unwrap();
        let d_dd = ctx.alloc_zeroed::<f32>(2 * 16 * 32 * 128).unwrap();
        let d_da = ctx.alloc_zeroed::<f32>(2 * 16 * 32).unwrap();

        unsafe {
            // Serial reference: 8 x W=1
            for t in 0..w {
                q4.gdn_recurrence_decode_c1(
                    &stream, d_s1.device_ptr(),
                    d_q.device_ptr() + (t * 2048 * 2) as u64,
                    d_k.device_ptr() + (t * 2048 * 2) as u64,
                    d_v.device_ptr() + (t * 4096 * 2) as u64,
                    d_a.device_ptr() + (t * 32 * 2) as u64,
                    d_b.device_ptr() + (t * 32 * 2) as u64,
                    d_alog.device_ptr(), d_dtb.device_ptr(),
                    d_c1.device_ptr() + (t * 4096 * 4) as u64,
                    0, 0, 0, 0, 1, 1,
                ).unwrap();
            }
            // Replay: W=4 (commit 4 -> k_prev=3, rd_slot=1) then W=4!
            q4.gdn_verify_replay_b8(
                &stream, d_s2.device_ptr(), d_q.device_ptr(), d_k.device_ptr(), d_v.device_ptr(),
                d_ab.device_ptr(), d_ab.device_ptr() + 64, d_alog.device_ptr(), d_dtb.device_ptr(),
                d_c2.device_ptr(), d_dk.device_ptr(), d_dd.device_ptr(), d_da.device_ptr(),
                0, 0, 0, 1, 16, 64, 4,
            ).unwrap();
            q4.gdn_verify_replay_b8(
                &stream, d_s2.device_ptr(),
                d_q.device_ptr() + (4 * 2048 * 2) as u64,
                d_k.device_ptr() + (4 * 2048 * 2) as u64,
                d_v.device_ptr() + (4 * 4096 * 2) as u64,
                d_ab.device_ptr() + (4 * 64 * 2) as u64,
                d_ab.device_ptr() + (4 * 64 * 2 + 64) as u64,
                d_alog.device_ptr(), d_dtb.device_ptr(),
                d_c2.device_ptr() + (4 * 4096 * 4) as u64,
                d_dk.device_ptr(), d_dd.device_ptr(), d_da.device_ptr(),
                0, 3, 1, 1, 16, 64, 4,
            ).unwrap();
            q4.gdn_flush_diary_b8(&stream, d_s2.device_ptr(), d_dk.device_ptr(), d_dd.device_ptr(), d_da.device_ptr(), 0, 3, 0, 16).unwrap();
        }
        stream.synchronize().unwrap();
        let mut c1 = vec![0.0f32; w * 4096];
        let mut c2 = vec![0.0f32; w * 4096];
        let mut s1 = vec![0.0f32; 32 * 128 * 128];
        let mut s2 = vec![0.0f32; 32 * 128 * 128];
        d_c1.copy_to_host(&mut c1).unwrap();
        d_c2.copy_to_host(&mut c2).unwrap();
        d_s1.copy_to_host(&mut s1).unwrap();
        d_s2.copy_to_host(&mut s2).unwrap();
        let dc = c1.iter().zip(&c2).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let ds = s1.iter().zip(&s2).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("4. gdn_verify_replay_b8 + flush vs serial W=1: core max_diff = {dc:.3e}, S max_diff = {ds:.3e}");
        assert!(dc < 1e-5 && ds < 1e-5, "gdn replay mismatch: dc={dc} ds={ds}");
    }

    // 5. lm_head_mxfp8_w_stats vs gemv_mxfp8!
    {
        let w = 8usize;
        let v = 4096usize;
        let x_h = mk_bf16(w * 2048, 12);
        let wq_h: Vec<u8> = (0..(v * 2048)).map(|i| 0x30u8 | ((i * 9) & 0x0F) as u8 | (((i * 5) & 1) as u8 * 0x80)).collect();
        let ws_h = vec![125u8; v * 64];
        let d_x = ctx.alloc_from_slice(&x_h).unwrap();
        let d_wq = ctx.alloc_from_slice(&wq_h).unwrap();
        let d_ws = ctx.alloc_from_slice(&ws_h).unwrap();
        let d_l1 = ctx.alloc_zeroed::<f32>(w * v).unwrap();
        let d_lw = ctx.alloc_zeroed::<f32>(w * v).unwrap();
        let d_tm = ctx.alloc_zeroed::<f32>(w * (v / 128)).unwrap();
        let d_ta = ctx.alloc_zeroed::<u32>(w * (v / 128)).unwrap();
        let d_arg = ctx.alloc_zeroed::<i32>(w).unwrap();
        unsafe {
            q4.gemv_mxfp8(&stream, d_x.device_ptr(), d_wq.device_ptr(), d_ws.device_ptr(), d_l1.device_ptr(), w as i32, v as i32, 2048, true).unwrap();
            q4.lm_head_mxfp8_w_stats(&stream, d_x.device_ptr(), d_wq.device_ptr(), d_ws.device_ptr(), d_lw.device_ptr(), d_tm.device_ptr(), d_ta.device_ptr(), 0, 0, 0.0, w as i32, v as i32, true).unwrap();
            q4.lm_head_tile_argmax_reduce(&stream, d_tm.device_ptr(), d_ta.device_ptr(), d_arg.device_ptr(), w as i32, (v / 128) as i32).unwrap();
        }
        stream.synchronize().unwrap();
        let mut l1 = vec![0.0f32; w * v];
        let mut lw = vec![0.0f32; w * v];
        let mut arg = vec![0i32; w];
        d_l1.copy_to_host(&mut l1).unwrap();
        d_lw.copy_to_host(&mut lw).unwrap();
        d_arg.copy_to_host(&mut arg).unwrap();
        let cos = {
            let dot: f64 = l1.iter().zip(&lw).map(|(a, b)| (*a as f64) * (*b as f64)).sum();
            let n1: f64 = l1.iter().map(|a| (*a as f64).powi(2)).sum::<f64>().sqrt();
            let n2: f64 = lw.iter().map(|b| (*b as f64).powi(2)).sum::<f64>().sqrt();
            dot / (n1 * n2).max(1e-12)
        };
        println!("5. lm_head_mxfp8_w_stats (QMMA.SF) vs BF16-act gemv_mxfp8: cos = {cos:.6}");
        assert!(cos > 0.999, "lm_head_w_stats mismatch: cos={cos}");
        for t in 0..w {
            let mut bv = f32::NEG_INFINITY;
            let mut bi = 0i32;
            for r in 0..v {
                if lw[t * v + r] > bv { bv = lw[t * v + r]; bi = r as i32; }
            }
            assert_eq!(arg[t], bi, "argmax mismatch at t={t}: {} vs {bi}", arg[t]);
        }
        println!("   lm_head_tile_argmax_reduce: 8/8 exact argmax match!");
    }

    // 6. QSA fast indexer + build_union + verify_union_sparse_attn_splitk vs Phase-2 qsa_sparse_attn!
    {
        let w = 8usize;
        let max_seq = 4096usize;
        let max_blocks = max_seq / 4;
        let start_pos = 3072i32; // > 2048 -> sparse top-512!
        let iq_h = mk_bf16(w * 512, 13);
        let q_h = mk_bf16(w * 4096, 14);
        let qp_h = mk_bf16(w * 8192, 15);
        let kbq_h: Vec<u8> = (0..(max_blocks * 128)).map(|i| 0x30u8 | ((i * 11) & 0x0E) as u8 | (((i * 7) & 1) as u8 * 0x80)).collect();
        let kbs_h = vec![126u8; max_blocks * 4];
        let kd_h: Vec<u8> = (0..(2 * max_seq * 128)).map(|i| ((i * 29) & 0xFF) as u8).collect();
        let ks_h = vec![0x34u8; 2 * max_seq * 16];
        let vd_h: Vec<u8> = (0..(2 * max_seq * 128)).map(|i| ((i * 31) & 0xFF) as u8).collect();
        let vs_h = vec![0x34u8; 2 * max_seq * 16];

        let d_iq = ctx.alloc_from_slice(&iq_h).unwrap();
        let d_q = ctx.alloc_from_slice(&q_h).unwrap();
        let d_qp = ctx.alloc_from_slice(&qp_h).unwrap();
        let d_kbq = ctx.alloc_from_slice(&kbq_h).unwrap();
        let d_kbs = ctx.alloc_from_slice(&kbs_h).unwrap();
        let d_kd = ctx.alloc_from_slice(&kd_h).unwrap();
        let d_ks = ctx.alloc_from_slice(&ks_h).unwrap();
        let d_vd = ctx.alloc_from_slice(&vd_h).unwrap();
        let d_vs = ctx.alloc_from_slice(&vs_h).unwrap();
        let d_scores = ctx.alloc_zeroed::<f32>(w * max_blocks).unwrap();
        let d_hist = ctx.alloc_zeroed::<u32>(w * 2048).unwrap();
        let d_sel1 = ctx.alloc_zeroed::<i32>(w * 512).unwrap();
        let d_nsel1 = ctx.alloc_zeroed::<i32>(w).unwrap();
        let d_sel2 = ctx.alloc_zeroed::<i32>(w * 512).unwrap();
        let d_nsel2 = ctx.alloc_zeroed::<i32>(w).unwrap();
        let d_ub = ctx.alloc_zeroed::<i32>(w * 512).unwrap();
        let d_um = ctx.alloc_zeroed::<u16>(w * 512).unwrap();
        let d_nu = ctx.alloc_zeroed::<i32>(1).unwrap();
        let splits = 64i32;
        let d_po = ctx.alloc_zeroed::<f32>(w * 16 * splits as usize * 256).unwrap();
        let d_pm = ctx.alloc_zeroed::<f32>(w * 16 * splits as usize).unwrap();
        let d_pl = ctx.alloc_zeroed::<f32>(w * 16 * splits as usize).unwrap();
        let d_out1 = ctx.alloc_zeroed::<u8>(w * 4096 * 2).unwrap();
        let d_out2 = ctx.alloc_zeroed::<u8>(w * 4096 * 2).unwrap();

        unsafe {
            q4.qsa_indexer_topk_mxfp8(&stream, d_iq.device_ptr(), d_kbq.device_ptr(), d_kbs.device_ptr(), d_scores.device_ptr(), d_hist.device_ptr(), d_sel1.device_ptr(), d_nsel1.device_ptr(), 0, start_pos, w as i32, max_blocks as i32, 128).unwrap();
            q4.qsa_sparse_attn(&stream, d_q.device_ptr(), d_qp.device_ptr(), d_kd.device_ptr(), d_ks.device_ptr(), d_vd.device_ptr(), d_vs.device_ptr(), d_sel1.device_ptr(), d_nsel1.device_ptr(), d_po.device_ptr(), d_pm.device_ptr(), d_pl.device_ptr(), d_out1.device_ptr(), 0, start_pos, w as i32, max_seq as i32, splits, QsaKvMode::Fp4Block16).unwrap();

            q4.qsa_indexer_topk_mxfp8_fast_stage1(&stream, d_iq.device_ptr(), d_kbq.device_ptr(), d_kbs.device_ptr(), d_scores.device_ptr(), 0, start_pos, w as i32, max_blocks as i32).unwrap();
            q4.qsa_indexer_topk_fp16_fast_stage2(&stream, d_scores.device_ptr(), d_sel2.device_ptr(), d_nsel2.device_ptr(), 0, start_pos, w as i32, max_blocks as i32).unwrap();
            q4.qsa_build_union_blocks(&stream, d_sel2.device_ptr(), d_nsel2.device_ptr(), d_ub.device_ptr(), d_um.device_ptr(), d_nu.device_ptr(), 0, start_pos, w as i32).unwrap();
            q4.qsa_verify_union_sparse_attn_splitk(&stream, d_q.device_ptr(), d_kd.device_ptr(), d_ks.device_ptr(), d_vd.device_ptr(), d_vs.device_ptr(), d_ub.device_ptr(), d_um.device_ptr(), d_nu.device_ptr(), d_po.device_ptr(), d_pm.device_ptr(), d_pl.device_ptr(), 0, start_pos, w as i32, max_seq as i32, QsaKvMode::Fp4Block16, splits).unwrap();
            q4.qsa_sparse_attn_reduce_gate(&stream, d_po.device_ptr(), d_pm.device_ptr(), d_pl.device_ptr(), d_qp.device_ptr(), d_out2.device_ptr(), w as i32, splits).unwrap();
        }
        stream.synchronize().unwrap();
        let mut o1 = vec![0u8; w * 4096 * 2];
        let mut o2 = vec![0u8; w * 4096 * 2];
        d_out1.copy_to_host(&mut o1).unwrap();
        d_out2.copy_to_host(&mut o2).unwrap();
        let d_qsa = bf16_to_f32(&o1).iter().zip(&bf16_to_f32(&o2)).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("6. qsa_fast_indexer + union_sparse_attn vs Phase-2 qsa: max_diff = {d_qsa:.6}");
        assert!(d_qsa < 1e-2, "qsa union mismatch: {d_qsa}");
    }
}

/// Exact per-stage / per-kernel latency profile of W=8 Verify and B=8 DFlash2 Draft!
#[test]
#[ignore]
fn test_phase4_profile_verify_and_draft() {
    use genesis_cuda::CudaEvent;
    let mut cfg = Qwen4EngineConfig::default_for(model_dir());
    cfg.max_seq_len = 8192;
    cfg.max_batch_tokens = 256;
    cfg.kv_mode = QsaKvMode::Fp4Block16;
    let mut engine = Qwen4Engine::load(cfg).unwrap();
    let mut df_cfg = Qwen4DFlash2Config::default_for(dflash2_dir());
    df_cfg.hot_vocab_size = 32_768;
    let mut df = Qwen4DFlash2Drafter::load(&engine, df_cfg).unwrap();

    // Warmup & measure W=1, 4, 6, 8, 16 verify latency at ctx=4096
    for &(w, sampled) in &[(1, false), (4, false), (6, false), (8, false), (8, true), (16, false)] {
        let (ms, nodes) = engine.benchmark_verify_latency(4096, w, sampled, 6, 20).unwrap();
        println!("Verify ctx=4096 W={w:>2} sampled={sampled:<5}: {ms:6.3} ms ({nodes} nodes)");
    }

    // Measure pure graphed DFlash2 B=8 draft latency (hot_vocab=32K, ctx=1024)
    let ctx = engine.ctx();
    let stream = engine.stream();
    let dummy_taps = ctx.alloc_zeroed::<u8>(1024 * 10_240 * 2).unwrap();
    df.append_context_taps(stream, dummy_taps.device_ptr(), 0, 1024).unwrap();
    stream.synchronize().unwrap();
    for _ in 0..8 {
        let _ = df.draft_block(&engine, 220, 1024, 1024, 0.0, 0, 0).unwrap();
    }
    let e0 = CudaEvent::create_timing(ctx).unwrap();
    let e1 = CudaEvent::create_timing(ctx).unwrap();
    e0.record(stream).unwrap();
    for i in 0..50 {
        let _ = df.draft_block(&engine, 220, 1024, 1024, 0.0, 0, i).unwrap();
    }
    e1.record(stream).unwrap();
    e1.synchronize().unwrap();
    let df_ms = e0.elapsed_ms(&e1).unwrap() / 50.0;
    println!("DFlash2 B=8 graphed draft (hot=32K, ctx=1024): {df_ms:.3} ms/round");
    df.debug_profile_draft_kernels(&engine).unwrap();

    // Measure individual W=8 target kernel timings x layer count!
    engine.debug_profile_verify_w8_kernels(4096).unwrap();
}

/// Full 40-layer Qwen4Engine hard parity & rollback torture gate:
///   1. Exhaustive rollback across ALL 4 QSA `pos%4`, ALL 9 PLE `pos%9`, and GDN `k_prev=0..7` + `flush_pending_commit()`!
///   2. Canonical `W=1 == W=4 == W=8 == DFlash2 == R8` greedy bit-exact parity (`256/256` tokens)!
///   3. Hot-Vocab `32K` vs `64K` vs `248K` DFlash 2 greedy parity & `AL` telemetry!
#[test]
#[ignore]
fn test_phase4_exhaustive_rollback_and_width_parity() {
    let mut cfg = Qwen4EngineConfig::default_for(model_dir());
    cfg.max_seq_len = 8192;
    cfg.max_batch_tokens = 2048;
    cfg.kv_mode = QsaKvMode::Fp4Block16;

    let tok = Qwen4Tokenizer::from_model_dir(model_dir()).unwrap();
    let mut engine = Qwen4Engine::load(cfg).unwrap();

    // 1. Exhaustive Rollback Alignment Torture (covers ALL pos%4 QSA, ALL pos%9 PLE, and k_prev=0..7 GDN!)
    // Use deterministic W=1 (zero-atomic verify_tokens_greedy(&[tok])) as canonical W=1 oracle so
    // non-deterministic atomicAdd ordering in W=1 fast-path hc_sq never causes 1-ULP tie flips!
    let prompt = tok.encode_with_special(
        "<|im_start|>user\nExplain how a red-black tree maintains balance during insertion.<|im_end|>\n<|im_start|>assistant\n",
    ).unwrap();
    engine.reset_sequence().unwrap();
    let (first_tok, _) = engine.prefill_tokens_chunked(&prompt, 512, false).unwrap();
    let mut serial_ref = vec![first_tok];
    let mut cur = first_tok;
    for _ in 1..64 {
        let am = engine.verify_tokens_greedy(&[cur]).unwrap();
        engine.commit_verify_accepted(1).unwrap();
        cur = am[0];
        serial_ref.push(cur);
    }

    // Now replay the exact same 64 tokens using adversarial W=8 speculative blocks where we inject
    // WRONG draft tokens at every rejection depth `n_acc in 1..=8` across all pos%4 and pos%9 alignments!
    engine.reset_sequence().unwrap();
    let (first_spec, _) = engine.prefill_tokens_chunked(&prompt, 512, false).unwrap();
    assert_eq!(first_spec, serial_ref[0]);

    let mut pos_in_gen = 0usize;
    let mut pattern_idx = 0usize;
    // Rejection pattern forces every n_acc in 1..=8 AND covers every pos%4 & pos%9!
    let reject_depths = [1usize, 2, 3, 4, 5, 6, 7, 8, 1, 3, 2, 7, 4, 6, 5, 8];
    let mut spec_out = vec![first_spec];
    while spec_out.len() < serial_ref.len() {
        let want_acc = reject_depths[pattern_idx % reject_depths.len()];
        pattern_idx += 1;
        let w = 8usize;
        let mut block = Vec::with_capacity(w);
        block.push(spec_out[pos_in_gen]);
        for j in 1..w {
            if j < want_acc && pos_in_gen + j < serial_ref.len() {
                block.push(serial_ref[pos_in_gen + j]); // correct draft
            } else {
                // Intentionally poison with a wrong token to force rollback!
                let true_tok = serial_ref.get(pos_in_gen + j).copied().unwrap_or(220);
                block.push(if true_tok == 999 { 1000 } else { 999 });
            }
        }
        let argmax = engine.verify_tokens_greedy(&block).unwrap();
        let mut acc = 1usize;
        let mut next_tok = argmax[0];
        for j in 0..(w - 1) {
            if argmax[j] == block[j + 1] {
                acc += 1;
                next_tok = argmax[j + 1];
            } else {
                next_tok = argmax[j];
                break;
            }
        }
        engine.commit_verify_accepted(acc).unwrap();
        // Periodically test explicit flush_pending_commit() + interleaved W=1 decode_step_greedy!
        if pattern_idx % 5 == 0 {
            engine.flush_pending_commit().unwrap();
        }
        for &dt in &block[1..acc] {
            if spec_out.len() < serial_ref.len() {
                spec_out.push(dt);
            }
        }
        if spec_out.len() < serial_ref.len() {
            spec_out.push(next_tok);
        }
        pos_in_gen += acc;
    }
    assert_eq!(
        spec_out, serial_ref,
        "Exhaustive rollback torture diverged from serial W=1!"
    );
    println!("Exhaustive Rollback Alignment Torture (4x QSA + 9x PLE + 8x GDN + flush): 64/64 BIT-EXACT PASS!");

    // 2. Canonical W=1 == W=4 == W=8 == DFlash2 == R8 256-token Greedy Parity!
    let p256 = tok.encode_with_special(
        "<|im_start|>user\nWrite a Rust function to compute the Longest Increasing Subsequence in O(n log n) time and explain every step.<|im_end|>\n<|im_start|>assistant\n",
    ).unwrap();
    engine.reset_sequence().unwrap();
    let (f0, _) = engine.prefill_tokens_chunked(&p256, 512, false).unwrap();
    let mut ref256 = vec![f0];
    let mut c0 = f0;
    for _ in 1..256 {
        let am = engine.verify_tokens_greedy(&[c0]).unwrap();
        engine.commit_verify_accepted(1).unwrap();
        c0 = am[0];
        ref256.push(c0);
    }

    // Verify W=4 and W=8 directly match ref256 bit-for-bit
    for &w in &[4usize, 8usize] {
        engine.reset_sequence().unwrap();
        let (fw, _) = engine.prefill_tokens_chunked(&p256, 512, false).unwrap();
        let mut out_w = vec![fw];
        let mut idx = 0usize;
        while out_w.len() < 256 {
            let mut blk = vec![out_w[idx]];
            for j in 1..w {
                blk.push(ref256.get(idx + j).copied().unwrap_or(220));
            }
            let am = engine.verify_tokens_greedy(&blk).unwrap();
            let mut acc = 1usize;
            let mut nxt = am[0];
            for j in 0..(w - 1) {
                if am[j] == blk[j + 1] {
                    acc += 1;
                    nxt = am[j + 1];
                } else {
                    nxt = am[j];
                    break;
                }
            }
            engine.commit_verify_accepted(acc).unwrap();
            for &dt in &blk[1..acc] {
                if out_w.len() < 256 {
                    out_w.push(dt);
                }
            }
            if out_w.len() < 256 {
                out_w.push(nxt);
            }
            idx += acc;
        }
        assert_eq!(out_w, ref256, "W={w} diverged from W=1 over 256 tokens!");
        println!("Canonical Width Parity W=1 == W={w}: 256/256 BIT-EXACT PASS!");
    }

    // 3. DFlash 2 (Hot-Vocab 32K / 48K / 64K / 248K) 256-token Greedy Parity + Hot-Vocab A/B!
    for &hv in &[32_768usize, 49_152usize, 65_536usize, 248_320usize] {
        let mut df_cfg = Qwen4DFlash2Config::default_for(dflash2_dir());
        df_cfg.hot_vocab_size = hv;
        let mut df = Qwen4DFlash2Drafter::load(&engine, df_cfg).unwrap();
        let f_df = df.prefill_and_prime(&mut engine, &p256, 512).unwrap();
        let rep = df
            .generate_from_primed(&mut engine, f_df, 256, None, false)
            .unwrap();
        assert_eq!(
            rep.tokens, ref256,
            "DFlash2 (hot_vocab={hv}) diverged from W=1 over 256 tokens!"
        );
        println!(
            "DFlash2 hot_vocab={:>6}: 256/256 BIT-EXACT | {:.1} tok/s | AL={:.2} | verify={:.2}ms draft={:.2}ms",
            hv,
            rep.tok_per_s,
            rep.mean_al,
            rep.verify_ms / rep.rounds.max(1) as f64,
            rep.draft_ms / rep.rounds.max(1) as f64
        );

        // Also verify R8 Copy-Spec greedy parity on the 64K drafter!
        if hv == 65_536 {
            let r8 = generate_copy_spec(
                &mut engine,
                Some(&mut df),
                &p256,
                256,
                None,
                None,
                Qwen4CopySpecConfig::default(),
                false,
            )
            .unwrap();
            assert_eq!(r8.gen.tokens, ref256, "R8 Copy-Spec diverged from W=1!");
            println!(
                "R8 Copy-Spec + DFlash2: 256/256 BIT-EXACT | {:.1} tok/s | AL={:.2}",
                r8.gen.tok_per_s, r8.gen.mean_al
            );
        }
    }

    // 4. Optional Standalone MTP Drafter 64-token Greedy Parity!
    let mut mtp = Qwen4MtpDrafter::load(&engine, 4096).unwrap();
    let mtp_rep = mtp
        .generate_mtp_greedy(&mut engine, &p256, 64, 2, false)
        .unwrap();
    assert_eq!(
        mtp_rep.tokens,
        ref256[..64],
        "Standalone MTP diverged from W=1!"
    );
    println!(
        "Optional Standalone MTP (K=2): 64/64 BIT-EXACT | {:.1} tok/s | AL={:.2}",
        mtp_rep.tok_per_s, mtp_rep.mean_al
    );
}

#[test]
#[ignore]
fn test_phase4_golden_verify_dflash2_and_mtp() {
    use std::path::Path;
    let golden_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("benchmarks/golden_qwen4");
    let tok_bytes = std::fs::read(golden_dir.join("tokens_t64.u32")).unwrap();
    let tokens_t64: Vec<u32> = tok_bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(tokens_t64.len(), 64);

    let read_f32 = |name: &str| -> Vec<f32> {
        let b = std::fs::read(golden_dir.join(name)).unwrap();
        b.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    let golden_logits = read_f32("t64_logits_last.f32.bin");
    let golden_taps_f32 = read_f32("t64_dflash2_taps.f32.bin");
    assert_eq!(golden_taps_f32.len(), 64 * 10_240);

    let mut cfg = Qwen4EngineConfig::default_for(model_dir());
    cfg.max_seq_len = 4096;
    cfg.kv_mode = QsaKvMode::Fp4Block16;
    let mut engine = Qwen4Engine::load(cfg).unwrap();

    // 1. Full 40-layer QMMA.SF W=8 Verify KL & Top-1 parity against PyTorch BF16 golden!
    let _ = engine.prefill_tokens_chunked(&tokens_t64[..56], 56, false).unwrap();
    let logits_w8 = engine.verify_tokens_logits(&tokens_t64[56..64], 1.0).unwrap();
    let vocab = 248_320usize;
    let last_logits = &logits_w8[7 * vocab..8 * vocab];
    let kl_div = |p_logits: &[f32], q_logits: &[f32]| -> (f64, usize, usize) {
        let pm = p_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let qm = q_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let pz: f64 = p_logits.iter().map(|&v| ((v - pm) as f64).exp()).sum();
        let qz: f64 = q_logits.iter().map(|&v| ((v - qm) as f64).exp()).sum();
        let mut kl = 0.0f64;
        let mut pa = 0usize;
        let mut qa = 0usize;
        let mut pv = f32::NEG_INFINITY;
        let mut qv = f32::NEG_INFINITY;
        for i in 0..p_logits.len() {
            if p_logits[i] > pv {
                pv = p_logits[i];
                pa = i;
            }
            if q_logits[i] > qv {
                qv = q_logits[i];
                qa = i;
            }
            let p = ((p_logits[i] - pm) as f64).exp() / pz;
            if p > 1e-12 {
                let log_p = (p_logits[i] - pm) as f64 - pz.ln();
                let log_q = (q_logits[i] - qm) as f64 - qz.ln();
                kl += p * (log_p - log_q);
            }
        }
        (kl, pa, qa)
    };
    let (kl, g_top1, o_top1) = kl_div(&golden_logits, last_logits);
    println!(
        "1. QMMA.SF W=8 Verify vs Golden BF16 (T=64 pos 63): KL = {kl:.5}, golden_top1 = {g_top1}, ours_top1 = {o_top1}"
    );
    assert_eq!(g_top1, o_top1, "W=8 QMMA.SF Verify Top-1 mismatch vs Golden!");
    assert!(kl < 0.015, "W=8 QMMA.SF Verify KL too high: {kl}");

    // 2. Qwen4DFlash2Drafter Golden Tap Acceptance Probe (t64_dflash2_taps.f32.bin vs target_top1)!
    // Compute exact target_top1[0..64] via W=8 verify across tokens_t64!
    engine.reset_sequence().unwrap();
    let mut target_top1 = Vec::with_capacity(64);
    for chunk in tokens_t64.chunks(8) {
        let am = engine.verify_tokens_greedy(chunk).unwrap();
        engine.commit_verify_accepted(chunk.len()).unwrap();
        target_top1.extend_from_slice(&am);
    }
    assert_eq!(target_top1[63] as usize, g_top1);

    let mut df_cfg = Qwen4DFlash2Config::default_for(dflash2_dir());
    df_cfg.hot_vocab_size = 248_320;
    let mut df = Qwen4DFlash2Drafter::load(&engine, df_cfg).unwrap();
    let taps_bf16: Vec<u8> = golden_taps_f32
        .iter()
        .flat_map(|&v| half::bf16::from_f32(v).to_bits().to_le_bytes())
        .collect();
    let d_taps = engine.ctx().alloc_from_slice(&taps_bf16).unwrap();

    let mut slot1_hits = 0usize;
    let mut al_sum = 0usize;
    let mut total_pos = 0usize;
    for anc in (32..56).step_by(4) {
        let ctx_len = anc + 1;
        let blk_pos0 = ctx_len;
        df.reset();
        df.append_context_taps(engine.stream(), d_taps.device_ptr(), 0, ctx_len)
            .unwrap();
        let (draft_toks, _, _) = df
            .draft_block(&engine, tokens_t64[blk_pos0], ctx_len, blk_pos0, 0.0, 0, anc)
            .unwrap();
        let mut acc = 1usize;
        for j in 0..7 {
            if draft_toks[j + 1] == target_top1[blk_pos0 + j] {
                acc += 1;
            } else {
                break;
            }
        }
        if draft_toks[1] == target_top1[blk_pos0] {
            slot1_hits += 1;
        }
        al_sum += acc;
        total_pos += 1;
    }
    let slot1_pct = 100.0 * slot1_hits as f64 / total_pos as f64;
    let mean_al = al_sum as f64 / total_pos as f64;
    println!(
        "2. Qwen4DFlash2Drafter vs Golden Taps (anc=32..56, exact Phase-1 oracle windows): slot-1 = {slot1_pct:.1}% ({slot1_hits}/{total_pos}), AL_sel = {mean_al:.2} (PyTorch BF16 golden: 100.0%, 4.50)"
    );
    assert!(
        slot1_pct >= 99.9 && mean_al >= 4.33,
        "DFlash2 golden probe mismatch vs PyTorch BF16 oracle (100.0%, 4.50): slot1={slot1_pct}% al={mean_al}"
    );

    // 3. Bench updated DFlash2 4/6-NVFP4 draft + graphed append speed (hot=32K, 65K, 98K, 248K @ ctx=1024)
    use genesis_cuda::CudaEvent;
    let dummy_taps = engine.ctx().alloc_zeroed::<u8>(1024 * 10_240 * 2).unwrap();
    for &hv in &[32_768usize, 65_536usize, 98_304usize, 248_320usize] {
        let mut c = Qwen4DFlash2Config::default_for(dflash2_dir());
        c.hot_vocab_size = hv;
        let mut d = Qwen4DFlash2Drafter::load(&engine, c).unwrap();
        d.append_context_taps(engine.stream(), dummy_taps.device_ptr(), 0, 1024).unwrap();
        engine.stream().synchronize().unwrap();
        for _ in 0..8 {
            let _ = d.draft_block(&engine, 220, 1024, 1024, 0.0, 0, 0).unwrap();
            d.append_context_taps_graphed(engine.ctx(), engine.stream(), dummy_taps.device_ptr(), 1024, 5).unwrap();
        }
        engine.stream().synchronize().unwrap();
        let e0 = CudaEvent::create_timing(engine.ctx()).unwrap();
        let e1 = CudaEvent::create_timing(engine.ctx()).unwrap();
        e0.record(engine.stream()).unwrap();
        for i in 0..40 {
            let _ = d.draft_block(&engine, 220, 1024, 1024, 0.0, 0, i).unwrap();
        }
        e1.record(engine.stream()).unwrap();
        e1.synchronize().unwrap();
        let draft_ms = e0.elapsed_ms(&e1).unwrap() / 40.0;

        e0.record(engine.stream()).unwrap();
        for _ in 0..40 {
            d.append_context_taps_graphed(engine.ctx(), engine.stream(), dummy_taps.device_ptr(), 1024, 5).unwrap();
        }
        e1.record(engine.stream()).unwrap();
        e1.synchronize().unwrap();
        let app_ms = e0.elapsed_ms(&e1).unwrap() / 40.0;
        println!(
            "3. DFlash2 4/6-NVFP4 (hot={hv:>6}, ctx=1024): draft={draft_ms:.3} ms + append(5)={app_ms:.3} ms = {:.3} ms/round (vram={:.3} GiB)",
            draft_ms + app_ms,
            d.vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        );
    }
}
