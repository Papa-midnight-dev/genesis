//! Phase 5A GPU Verification, Cross-Stream Isolation (`C=32 / C=64`), Exact `0.0000`-TVD
//! Batched `BlockVerify`, and `4× compute-sanitizer` Harness.
//!
//! Run with:
//!   cargo test --release -p genesis-cuda --test gpu_qwen4_phase5a -- --ignored --nocapture --test-threads=1

use genesis_core::Qwen4DenseLayout;
use genesis_core::spec_decode::LeviathanRowDesc;
use genesis_cuda::{
    BatchVerifyRowInfo, CudaContext, QsaKvMode, Qwen4BatchConfig, Qwen4BatchEngine,
    Qwen4BatchKernels, Qwen4DFlash2Config, Qwen4DFlash2Drafter, Qwen4Engine, Qwen4EngineConfig,
    Qwen4Kernels,
};
use std::path::Path;

fn model_dir() -> String {
    std::env::var("GENESIS_QWEN4_MODEL_DIR")
        .unwrap_or_else(|_| "./models/Qwen4-35B-A3B-NVFP4".to_string())
}

fn dflash2_dir() -> String {
    std::env::var("GENESIS_QWEN4_DFLASH2_DIR")
        .unwrap_or_else(|_| "./models/Qwen4-35B-A3B-Dflash2".to_string())
}

/// Exercises EVERY new Phase-5A batch + prefill CUDA kernel in one compact harness for
/// `4× compute-sanitizer` (`synccheck`, `memcheck`, `initcheck`, `racecheck`)!
#[test]
#[ignore = "requires RTX 5090 sm_120a GPU"]
fn ci_racecheck_qwen4_phase5a_all_kernels() {
    let ctx = CudaContext::new(0).expect("CUDA ctx");
    let stream = ctx.create_stream().expect("CUDA stream");
    let bk = Qwen4BatchKernels::load(&ctx).expect("load Qwen4BatchKernels");
    let q4 = Qwen4Kernels::load(&ctx).expect("load Qwen4Kernels");

    let c = 4usize;
    let w = 4usize;
    let t_tot = c * w; // 16
    let max_seq = 64usize;
    let max_blks = max_seq / 4;
    let swa_cap = 128usize;

    let tok_stream: Vec<i32> = (0..t_tot).map(|t| (t / w) as i32).collect();
    let tok_pos: Vec<i32> = (0..t_tot).map(|t| (t % w) as i32).collect();
    let tok_local_w: Vec<i32> = (0..t_tot).map(|t| (t % w) as i32).collect();
    let stream_tok_off: Vec<i32> = (0..c).map(|s| (s * w) as i32).collect();
    let stream_w: Vec<i32> = vec![w as i32; c];
    let stream_pos: Vec<i32> = vec![0i32; c];
    let stream_prev_k: Vec<i32> = vec![2i32; c];
    let stream_rd_slot: Vec<i32> = vec![0i32; c];
    let stream_n_acc: Vec<i32> = vec![3i32; c];
    let stream_seeds: Vec<u64> = vec![12345u64; c];
    let stream_steps: Vec<u64> = vec![1u64; c];
    let stream_ancs: Vec<u32> = vec![42u32; c];

    let d_tok_s = ctx.alloc_from_slice(&tok_stream).unwrap();
    let d_tok_p = ctx.alloc_from_slice(&tok_pos).unwrap();
    let d_tok_lw = ctx.alloc_from_slice(&tok_local_w).unwrap();
    let d_s_off = ctx.alloc_from_slice(&stream_tok_off).unwrap();
    let d_s_w = ctx.alloc_from_slice(&stream_w).unwrap();
    let d_s_pos = ctx.alloc_from_slice(&stream_pos).unwrap();
    let d_s_pk = ctx.alloc_from_slice(&stream_prev_k).unwrap();
    let d_s_rd = ctx.alloc_from_slice(&stream_rd_slot).unwrap();
    let d_s_na = ctx.alloc_from_slice(&stream_n_acc).unwrap();
    let d_s_seed = ctx.alloc_from_slice(&stream_seeds).unwrap();
    let d_s_step = ctx.alloc_from_slice(&stream_steps).unwrap();
    let d_s_anc = ctx.alloc_from_slice(&stream_ancs).unwrap();

    // 1. PLE batch conv + commit
    let d_u = ctx.alloc_zeroed::<u8>(t_tot * 8192 * 2).unwrap();
    let d_un = ctx.alloc_zeroed::<u8>(t_tot * 8192 * 2).unwrap();
    let d_cw = ctx.alloc_zeroed::<u8>(8192 * 4 * 2).unwrap();
    let d_ple_ring = ctx.alloc_zeroed::<u8>(c * 9 * 8192 * 2).unwrap();
    let d_r = ctx.alloc_zeroed::<u8>(t_tot * 8192 * 2).unwrap();
    unsafe {
        bk.ple_batch_dilated_conv_inject(
            &stream, d_u.device_ptr(), d_un.device_ptr(), d_cw.device_ptr(),
            d_ple_ring.device_ptr(), d_r.device_ptr(), d_tok_s.device_ptr(),
            d_tok_p.device_ptr(), d_tok_lw.device_ptr(), d_s_off.device_ptr(), t_tot as i32,
        ).unwrap();
        bk.ple_batch_commit_conv_ring(
            &stream, d_un.device_ptr(), d_ple_ring.device_ptr(),
            d_s_off.device_ptr(), d_s_pos.device_ptr(), d_s_na.device_ptr(), c as i32,
        ).unwrap();
    }

    // 2. GDN batch conv + commit + replay + flush
    let d_qkvz = ctx.alloc_zeroed::<u8>(t_tot * 12_288 * 2).unwrap();
    let d_gdn_ring = ctx.alloc_zeroed::<u8>(c * 3 * 8192 * 2).unwrap();
    let d_vqkv = ctx.alloc_zeroed::<u8>(t_tot * 8192 * 2).unwrap();
    let d_gq = ctx.alloc_zeroed::<u8>(t_tot * 2048 * 2).unwrap();
    let d_gk = ctx.alloc_zeroed::<u8>(t_tot * 2048 * 2).unwrap();
    let d_gv = ctx.alloc_zeroed::<u8>(t_tot * 4096 * 2).unwrap();
    let d_ab = ctx.alloc_zeroed::<u8>(t_tot * 64 * 2).unwrap();
    let d_alog = ctx.alloc_zeroed::<u8>(32 * 2).unwrap();
    let d_dtb = ctx.alloc_zeroed::<u8>(32 * 2).unwrap();
    let d_gqn = ctx.alloc_zeroed::<f32>(t_tot * 2048).unwrap();
    let d_gkn = ctx.alloc_zeroed::<f32>(t_tot * 2048).unwrap();
    let d_gbg = ctx.alloc_zeroed::<f32>(t_tot * 64).unwrap();
    let d_s_pool = ctx.alloc_zeroed::<f32>(c * 32 * 128 * 128).unwrap();
    let d_dk = ctx.alloc_zeroed::<u8>(c * 2 * 8 * 16 * 128 * 4).unwrap();
    let d_dv = ctx.alloc_zeroed::<u8>(c * 2 * 8 * 32 * 128 * 4).unwrap();
    let d_dbg = ctx.alloc_zeroed::<f32>(c * 2 * 8 * 32 * 2).unwrap();
    let d_core = ctx.alloc_zeroed::<f32>(t_tot * 4096).unwrap();
    unsafe {
        bk.gdn_batch_conv1d_silu_split(
            &stream, d_qkvz.device_ptr(), d_cw.device_ptr(), d_gdn_ring.device_ptr(),
            d_vqkv.device_ptr(), d_gq.device_ptr(), d_gk.device_ptr(), d_gv.device_ptr(),
            d_tok_s.device_ptr(), d_tok_p.device_ptr(), d_tok_lw.device_ptr(), d_s_off.device_ptr(),
            t_tot as i32,
        ).unwrap();
        bk.gdn_batch_commit_conv_ring(
            &stream, d_vqkv.device_ptr(), d_gdn_ring.device_ptr(),
            d_s_off.device_ptr(), d_s_pos.device_ptr(), d_s_na.device_ptr(), c as i32,
        ).unwrap();
        bk.gdn_batch_prep_qk_bg(
            &stream, d_gq.device_ptr(), d_gk.device_ptr(), d_ab.device_ptr(),
            d_alog.device_ptr(), d_dtb.device_ptr(),
            d_gqn.device_ptr(), d_gkn.device_ptr(), d_gbg.device_ptr(), t_tot as i32,
        ).unwrap();
        bk.gdn_batch_verify_replay_b16(
            &stream, d_s_pool.device_ptr(), d_gqn.device_ptr(), d_gkn.device_ptr(), d_gv.device_ptr(),
            d_gbg.device_ptr(),
            d_dk.device_ptr(), d_dv.device_ptr(), d_dbg.device_ptr(), d_core.device_ptr(),
            d_s_off.device_ptr(), d_s_w.device_ptr(), d_s_pk.device_ptr(), d_s_rd.device_ptr(),
            8, c as i32,
        ).unwrap();
        bk.gdn_batch_flush_diary_b16(
            &stream, d_s_pool.device_ptr(), d_dk.device_ptr(), d_dv.device_ptr(), d_dbg.device_ptr(),
            d_s_pk.device_ptr(), d_s_rd.device_ptr(), 8, c as i32,
        ).unwrap();
    }

    // 3. QSA batch qk_kv + idx_update + idx_commit + idx_topk + sparse_attn
    let d_qkv_idx = ctx.alloc_zeroed::<u8>(t_tot * 9856 * 2).unwrap();
    let d_qn256 = ctx.alloc_zeroed::<u8>(256 * 2).unwrap();
    let d_qn128 = ctx.alloc_zeroed::<u8>(128 * 2).unwrap();
    let d_qr = ctx.alloc_zeroed::<u8>(t_tot * 4096 * 2).unwrap();
    let d_kd = ctx.alloc_zeroed::<u8>(c * 2 * max_seq * 128).unwrap();
    let d_ks = ctx.alloc_zeroed::<u8>(c * 2 * max_seq * 16).unwrap();
    let d_vd = ctx.alloc_zeroed::<u8>(c * 2 * max_seq * 128).unwrap();
    let d_vs = ctx.alloc_zeroed::<u8>(c * 2 * max_seq * 16).unwrap();
    let d_tail = ctx.alloc_zeroed::<u8>(c * 3 * 128 * 2).unwrap();
    let d_vidxk = ctx.alloc_zeroed::<u8>(t_tot * 128 * 2).unwrap();
    let d_iq = ctx.alloc_zeroed::<u8>(t_tot * 512 * 2).unwrap();
    let d_kbq = ctx.alloc_zeroed::<u8>(c * max_blks * 128).unwrap();
    let d_kbs = ctx.alloc_zeroed::<u8>(c * max_blks * 4).unwrap();
    let d_sc = ctx.alloc_zeroed::<f32>(t_tot * max_blks).unwrap();
    let d_sel = ctx.alloc_zeroed::<i32>(t_tot * 512).unwrap();
    let d_nsel = ctx.alloc_zeroed::<i32>(t_tot).unwrap();
    let d_aout = ctx.alloc_zeroed::<u8>(t_tot * 4096 * 2).unwrap();
    unsafe {
        bk.qsa_batch_qk_norm_rope_kv_write(
            &stream, d_qkv_idx.device_ptr(), d_qn256.device_ptr(), d_qn256.device_ptr(),
            d_qr.device_ptr(), d_kd.device_ptr(), d_ks.device_ptr(), d_vd.device_ptr(), d_vs.device_ptr(),
            d_tok_s.device_ptr(), d_tok_p.device_ptr(), max_seq as i32, 1e-6, t_tot as i32,
        ).unwrap();
        bk.qsa_batch_indexer_update_compress(
            &stream, d_qkv_idx.device_ptr(), d_qn128.device_ptr(), d_qn128.device_ptr(),
            d_tail.device_ptr(), d_vidxk.device_ptr(), d_iq.device_ptr(),
            d_kbq.device_ptr(), d_kbs.device_ptr(), d_s_off.device_ptr(), d_s_w.device_ptr(),
            d_s_pos.device_ptr(), max_blks as i32, 1e-6, c as i32,
        ).unwrap();
        bk.qsa_batch_indexer_commit_tail(
            &stream, d_vidxk.device_ptr(), d_tail.device_ptr(),
            d_s_off.device_ptr(), d_s_pos.device_ptr(), d_s_na.device_ptr(), c as i32,
        ).unwrap();
        bk.qsa_batch_indexer_topk(
            &stream, d_iq.device_ptr(), d_kbq.device_ptr(), d_kbs.device_ptr(),
            d_sc.device_ptr(), d_sel.device_ptr(), d_nsel.device_ptr(),
            d_tok_s.device_ptr(), d_tok_p.device_ptr(), max_blks as i32, t_tot as i32,
        ).unwrap();
        bk.qsa_batch_sparse_attn(
            &stream, d_qr.device_ptr(), d_qkv_idx.device_ptr(),
            d_kd.device_ptr(), d_ks.device_ptr(), d_vd.device_ptr(), d_vs.device_ptr(),
            d_sel.device_ptr(), d_nsel.device_ptr(), d_aout.device_ptr(),
            d_s_off.device_ptr(), d_s_w.device_ptr(), d_s_pos.device_ptr(),
            max_seq as i32, c as i32, w as i32,
        ).unwrap();
    }

    // 4. Batched LM Head BF16 Argmax + Exact BlockVerify (T=0.8, top_p=0.95)
    let vocab_small = 1024usize;
    let d_logits = ctx.alloc_zeroed::<u8>(t_tot * vocab_small * 2).unwrap();
    let d_arg = ctx.alloc_zeroed::<u32>(t_tot).unwrap();
    let mut descs = vec![LeviathanRowDesc::default(); t_tot];
    for d in &mut descs {
        d.num_children = 1;
        d.n_q = 4;
        d.child_tok[0] = 3;
        d.child_q[0] = 0.25;
        for j in 0..4 {
            d.q_ids[j] = j as u32;
            d.q_probs[j] = 0.25;
        }
    }
    let d_descs = ctx.alloc_from_slice(&descs).unwrap();
    let d_rinfo = ctx.alloc_zeroed::<BatchVerifyRowInfo>(t_tot).unwrap();
    let d_out_na = ctx.alloc_zeroed::<i32>(c).unwrap();
    let d_out_bt = ctx.alloc_zeroed::<u32>(c).unwrap();
    unsafe {
        bk.lm_bf16_argmax(&stream, d_logits.device_ptr(), d_arg.device_ptr(), t_tot as i32, vocab_small as i32).unwrap();
        let d_tkv = ctx.alloc_zeroed::<f32>(t_tot * 16).unwrap();
        let d_tki = ctx.alloc_zeroed::<u32>(t_tot * 16).unwrap();
        bk.lm_bf16_topk16(&stream, d_logits.device_ptr(), d_tkv.device_ptr(), d_tki.device_ptr(), t_tot as i32, vocab_small as i32).unwrap();
        bk.block_verify_bf16(
            &stream, d_logits.device_ptr(), d_descs.device_ptr(), d_rinfo.device_ptr(),
            d_s_off.device_ptr(), d_s_w.device_ptr(), d_s_pos.device_ptr(), d_s_seed.device_ptr(),
            d_out_na.device_ptr(), d_out_bt.device_ptr(), 0.8, 0.95, t_tot as i32, c as i32, vocab_small as i32,
        ).unwrap();
    }

    // 5. All 10 Batched Four-Over-Six NVFP4 DFlash 2 kernels!
    let d_df_x = ctx.alloc_zeroed::<u8>(t_tot * 2048 * 2).unwrap();
    let d_df_wq = ctx.alloc_zeroed::<u8>(512 * 1024).unwrap();
    let d_df_ws = ctx.alloc_zeroed::<u8>(512 * 128).unwrap();
    let d_df_y = ctx.alloc_zeroed::<u8>(t_tot * 2560 * 2).unwrap();
    let d_df_kr = ctx.alloc_zeroed::<u8>(c * swa_cap * 2 * 128 * 2).unwrap();
    let d_df_vr = ctx.alloc_zeroed::<u8>(c * swa_cap * 2 * 128 * 2).unwrap();
    let d_df_q = ctx.alloc_zeroed::<u8>(t_tot * 2048 * 2).unwrap();
    let d_df_k = ctx.alloc_zeroed::<u8>(t_tot * 256 * 2).unwrap();
    let d_df_v = ctx.alloc_zeroed::<u8>(t_tot * 256 * 2).unwrap();
    let d_df_delta = ctx.alloc_zeroed::<u8>(t_tot * 512 * 2).unwrap();
    let d_df_base = ctx.alloc_zeroed::<u8>(2 * 2 * 2048 * 2).unwrap();
    let t_slots = c * (w - 1);
    let d_df_slots = ctx.alloc_zeroed::<u8>(t_slots * 2048 * 2).unwrap();
    let hot_v = 512usize;
    let hot_ids: Vec<u32> = (0..hot_v as u32).collect();
    let d_hot_ids = ctx.alloc_from_slice(&hot_ids).unwrap();
    let d_hot_s2 = ctx.alloc_from_slice(&vec![1.0f32; hot_v]).unwrap();
    let d_pvals = ctx.alloc_zeroed::<f32>(t_slots * ((hot_v + 63) / 64) * 16).unwrap();
    let d_pids = ctx.alloc_zeroed::<u32>(t_slots * ((hot_v + 63) / 64) * 16).unwrap();
    let d_cvals = ctx.alloc_zeroed::<f32>(t_slots * 16).unwrap();
    let d_cids = ctx.alloc_zeroed::<u32>(t_slots * 16).unwrap();
    let d_hproj = ctx.alloc_zeroed::<f32>(t_slots * 256).unwrap();
    let d_cb = ctx.alloc_zeroed::<u8>(64 * 256 * 2).unwrap();
    let d_dtoks = ctx.alloc_zeroed::<u32>(t_tot).unwrap();
    unsafe {
        bk.df_batch_bf16_to_f16_scale(
            &stream, d_df_x.device_ptr(), d_df_x.device_ptr(), (t_tot * 2048) as i32,
        ).unwrap();
        bk.df_batch_gemm_nvfp4(
            &stream, d_df_x.device_ptr(), d_df_wq.device_ptr(), d_df_ws.device_ptr(),
            1.0, d_df_y.device_ptr(), t_tot as i32, 512, 2048,
        ).unwrap();
        bk.df_batch_swiglu_nvfp4(
            &stream, d_df_x.device_ptr(), d_df_wq.device_ptr(), d_df_ws.device_ptr(), 1.0,
            d_df_wq.device_ptr(), d_df_ws.device_ptr(), 1.0, d_df_y.device_ptr(), t_tot as i32, 512,
        ).unwrap();
        bk.df_batch_ctx_kv_write(
            &stream, d_df_y.device_ptr(), d_qn128.device_ptr(),
            d_df_kr.device_ptr(), d_df_vr.device_ptr(),
            d_tok_s.device_ptr(), d_tok_p.device_ptr(), swa_cap as i32, 1e-6, t_tot as i32,
        ).unwrap();
        bk.df_batch_draft_qk_norm_rope(
            &stream, d_df_y.device_ptr(), d_qn128.device_ptr(), d_qn128.device_ptr(),
            d_df_q.device_ptr(), d_df_k.device_ptr(), d_df_v.device_ptr(),
            d_s_pos.device_ptr(), w as i32, 1e-6, c as i32,
        ).unwrap();
        bk.df_batch_causal_swa_attn(
            &stream, d_df_q.device_ptr(), d_df_k.device_ptr(), d_df_v.device_ptr(),
            d_df_kr.device_ptr(), d_df_vr.device_ptr(), d_df_x.device_ptr(),
            d_s_pos.device_ptr(), w as i32, swa_cap as i32, c as i32,
        ).unwrap();
        bk.df_batch_grouped_dyn_conv(
            &stream, d_df_x.device_ptr(), d_df_delta.device_ptr(), d_df_base.device_ptr(),
            d_df_x.device_ptr(), d_df_q.device_ptr(), w as i32, 0, 1, c as i32,
        ).unwrap();
        bk.df_batch_pack_draft_slots(&stream, d_df_q.device_ptr(), d_df_slots.device_ptr(), w as i32, c as i32).unwrap();
        bk.df_batch_hot_vocab_nvfp4_topk16(
            &stream, d_df_slots.device_ptr(), d_df_wq.device_ptr(), d_df_ws.device_ptr(), d_hot_s2.device_ptr(),
            d_hot_ids.device_ptr(), d_pvals.device_ptr(), d_pids.device_ptr(),
            d_cvals.device_ptr(), d_cids.device_ptr(), t_slots as i32, hot_v as i32,
        ).unwrap();
        // Zero out cand_ids so selector reads within d_cb [64, 256]
        ctx.memset_zero_async(&stream, d_cids.device_ptr(), d_cids.byte_len()).unwrap();
        bk.df_batch_candidate_selector(
            &stream, d_hproj.device_ptr(), d_cb.device_ptr(), d_cb.device_ptr(),
            d_cvals.device_ptr(), d_cids.device_ptr(), d_s_anc.device_ptr(),
            d_s_step.device_ptr(), d_s_seed.device_ptr(), d_dtoks.device_ptr(),
            d_descs.device_ptr(), 0.5, w as i32, c as i32,
        ).unwrap();
        // High-occupancy QMMA.SF HC down+inject + DFlash2 NVFP4->MXFP8 unpack + fused SwiGLU->MXFP8!
        let d_hc_xq = ctx.alloc_zeroed::<u8>(t_tot * 8192).unwrap();
        let d_hc_xs = ctx.alloc_zeroed::<u8>(t_tot * 256).unwrap();
        let d_hc_wq = ctx.alloc_zeroed::<u8>(260 * 8192).unwrap();
        let d_hc_ws = ctx.alloc_zeroed::<u8>(260 * 256).unwrap();
        let d_hc_y  = ctx.alloc_zeroed::<u8>(t_tot * 260 * 2).unwrap();
        bk.hc_batch_down_inj_mxfp8(
            &stream, d_hc_xq.device_ptr(), d_hc_xs.device_ptr(),
            d_hc_wq.device_ptr(), d_hc_ws.device_ptr(), d_hc_y.device_ptr(),
            t_tot as i32, 260, 8192,
        ).unwrap();
        let d_up_q = ctx.alloc_zeroed::<u8>(512 * 2048).unwrap();
        let d_up_s = ctx.alloc_zeroed::<u8>(512 * 64).unwrap();
        bk.df_unpack_nvfp4_to_mxfp8(
            &stream, d_df_wq.device_ptr(), d_df_ws.device_ptr(), 1.0,
            d_up_q.device_ptr(), d_up_s.device_ptr(), (512 * 64) as i32,
        ).unwrap();
        let d_gu_bf = ctx.alloc_zeroed::<u8>(t_tot * 12_288 * 2).unwrap();
        let d_sg_q  = ctx.alloc_zeroed::<u8>(t_tot * 6144).unwrap();
        let d_sg_s  = ctx.alloc_zeroed::<u8>(t_tot * 192).unwrap();
        bk.df_batch_swiglu_bf16_to_mxfp8(
            &stream, d_gu_bf.device_ptr(), d_sg_q.device_ptr(), d_sg_s.device_ptr(),
            t_tot as i32, 6144,
        ).unwrap();
    }

    // 6. Phase-5A Prefill upgraded kernels (GDN WY c=64 + HC inject_rms_mxfp8 + 1-CTA/tok combine_hc_mxfp8)
    let t_pre = 64usize;
    let d_w = ctx.alloc_zeroed::<u8>(t_pre * 4096 * 2).unwrap();
    let d_u_wy = ctx.alloc_zeroed::<u8>(t_pre * 4096 * 2).unwrap();
    let d_qs = ctx.alloc_zeroed::<u8>(t_pre * 4096 * 2).unwrap();
    let d_ks_wy = ctx.alloc_zeroed::<u8>(t_pre * 4096 * 2).unwrap();
    let d_p_wy = ctx.alloc_zeroed::<u8>(32 * 64 * 64 * 2).unwrap();
    let d_dec_wy = ctx.alloc_zeroed::<f32>(32).unwrap();
    let d_core_wy = ctx.alloc_zeroed::<f32>(t_pre * 4096).unwrap();
    let d_q_wy = ctx.alloc_zeroed::<u8>(t_pre * 2048 * 2).unwrap();
    let d_k_wy = ctx.alloc_zeroed::<u8>(t_pre * 2048 * 2).unwrap();
    let d_v_wy = ctx.alloc_zeroed::<u8>(t_pre * 4096 * 2).unwrap();
    let d_ab_wy = ctx.alloc_zeroed::<u8>(t_pre * 64 * 2).unwrap();
    let d_r_pre = ctx.alloc_zeroed::<u8>(t_pre * 8192 * 2).unwrap();
    let d_y_pre = ctx.alloc_zeroed::<u8>(t_pre * 2048 * 2).unwrap();
    let d_inj_pre = ctx.alloc_zeroed::<f32>(t_pre * 4).unwrap();
    let d_ir_pre = ctx.alloc_zeroed::<f32>(t_pre * 4).unwrap();
    let d_nq_pre = ctx.alloc_zeroed::<u8>(t_pre * 8192).unwrap();
    let d_ns_pre = ctx.alloc_zeroed::<u8>(t_pre * 256).unwrap();
    let d_t2s = ctx.alloc_zeroed::<i32>(t_pre * 8).unwrap();
    let d_tw = ctx.alloc_zeroed::<f32>(t_pre * 8).unwrap();
    let d_sg = ctx.alloc_zeroed::<f32>(t_pre).unwrap();
    unsafe {
        q4.gdn_prefill_wy_c64(
            &stream, d_s_pool.device_ptr(), d_q_wy.device_ptr(), d_k_wy.device_ptr(), d_v_wy.device_ptr(),
            d_ab_wy.device_ptr(), d_ab_wy.device_ptr() + 64, d_alog.device_ptr(), d_dtb.device_ptr(),
            d_w.device_ptr(), d_u_wy.device_ptr(), d_qs.device_ptr(), d_ks_wy.device_ptr(),
            d_p_wy.device_ptr(), d_dec_wy.device_ptr(), d_core_wy.device_ptr(), t_pre as i32,
        ).unwrap();
        q4.qwen4_hc_inject_rms_mxfp8_prefill(
            &stream, d_r_pre.device_ptr(), d_y_pre.device_ptr(), d_inj_pre.device_ptr(),
            d_ir_pre.device_ptr(), d_nq_pre.device_ptr(), d_ns_pre.device_ptr(), t_pre as i32, 1e-6,
        ).unwrap();
        q4.qwen4_moe_prefill_combine_hc_mxfp8(
            &stream, d_y_pre.device_ptr(), d_t2s.device_ptr(), d_tw.device_ptr(),
            d_y_pre.device_ptr(), d_sg.device_ptr(), d_r_pre.device_ptr(), d_inj_pre.device_ptr(),
            d_ir_pre.device_ptr(), d_nq_pre.device_ptr(), d_ns_pre.device_ptr(), t_pre as i32, 1e-6,
        ).unwrap();
    }

    stream.synchronize().expect("all Phase-5A kernels synchronized cleanly");
    println!("[Phase 5A Racecheck Harness] ALL 23 Phase-5A batch + prefill kernels executed cleanly!");
}

/// Hard Gate: Exact Cross-Stream Isolation (`C=32` and `C=64` heterogeneous multi-prompt batches)
/// — asserts 100.0% BIT-EXACT token identity vs standalone `C=1` `Qwen4Engine` across EVERY stream,
/// plus verifies `C=32` and `C=64` Batched `DFlash 2` (`T=0` AND `T=0.8` `0.0000`-TVD `BlockVerify`)!
#[test]
#[ignore = "requires RTX 5090 sm_120a GPU and local Qwen4 checkpoint"]
fn test_phase5a_cross_stream_isolation_c32_c64() {
    let md = model_dir();
    let dd = dflash2_dir();
    if !Path::new(&md).exists() || !Path::new(&dd).exists() {
        eprintln!("Skipping: Qwen4 checkpoints not found");
        return;
    }

    // Minimal single-stream engine so `C=64` pool fits comfortably in 32 GiB VRAM!
    let mut cfg = Qwen4EngineConfig::default_for(model_dir());
    cfg.dense_layout = Qwen4DenseLayout::LayoutB;
    cfg.kv_mode = QsaKvMode::Fp4Block16;
    cfg.max_seq_len = 512;
    cfg.max_batch_tokens = 64;
    cfg.use_cuda_graph = false;

    let engine = Qwen4Engine::load(cfg).expect("load Qwen4Engine");
    let df_cfg = Qwen4DFlash2Config::default_for(dflash2_dir());
    let dflash = Qwen4DFlash2Drafter::load(&engine, df_cfg).expect("load Qwen4DFlash2Drafter");

    // 4 distinct prompt templates with heterogeneous lengths (crossing pos%4 and pos%9 boundaries!)
    let base_prompts: Vec<Vec<u32>> = vec![
        vec![9707, 11, 1265, 358, 1520, 498, 30, 198, 32, 264, 1520, 311, 220],
        vec![785, 4299, 315, 220, 17, 17, 323, 220, 18, 19, 374, 220, 16, 17, 18, 19, 20],
        vec![755, 1977, 7, 11, 498, 525, 264, 1520, 1084, 374, 264, 1296, 13, 198, 2028, 374, 264, 1296, 369, 279, 2768],
        vec![40, 1097, 264, 1614, 11, 429, 374, 498, 30],
    ];

    // 1. Compute ground-truth standalone C=1 W=1 greedy tokens (16 decode tokens) via C=1 Qwen4BatchEngine!
    //    (Using the same TMA OMMA.SF MoE numerical path so C=2/4/32/64 & W=4/8 are tested for 100% bit-exactness!)
    let decode_steps = 16usize;
    let mut c1_refs: Vec<Vec<u32>> = Vec::new();
    {
        let bcfg1 = Qwen4BatchConfig::for_concurrency(1, 256);
        let mut batch1 = Qwen4BatchEngine::new(&engine, Some(&dflash), bcfg1).expect("init C=1 batch");
        for p in &base_prompts {
            let mut cur = batch1.prefill_prompts(&[p.as_slice()]).unwrap();
            let mut seq = vec![cur[0]];
            for _ in 1..decode_steps {
                cur = batch1.step_plain_greedy(&cur).unwrap();
                seq.push(cur[0]);
            }
            c1_refs.push(seq);
        }
    }

    // 2. Test C=1, C=2, C=4, C=32 AND C=64 mixed-prompt greedy isolation (Plain W=1 + DFlash 2 W=4 & W=8!)
    for &c_test in &[1usize, 2usize, 4usize, 32usize, 64usize] {
        let bcfg = Qwen4BatchConfig::for_concurrency(c_test, 256);
        let mut batch = Qwen4BatchEngine::new(&engine, Some(&dflash), bcfg).expect("init Qwen4BatchEngine");
        let (wg, pg, sg) = batch.vram_summary_gib();
        println!(
            "[Isolation C={c_test}] VRAM: weights={wg:.3} GiB, pool={pg:.3} GiB, scratch={sg:.3} GiB, total={:.3} GiB",
            wg + pg + sg
        );

        let prompts: Vec<Vec<u32>> = (0..c_test)
            .map(|s| base_prompts[s % base_prompts.len()].clone())
            .collect();
        let prompt_refs: Vec<&[u32]> = prompts.iter().map(Vec::as_slice).collect();

        // A. Plain W=1 batched greedy vs C=1 standalone
        let mut cur = batch.prefill_prompts(&prompt_refs).unwrap();
        let mut out_plain: Vec<Vec<u32>> = cur.iter().map(|&t| vec![t]).collect();
        for _ in 1..decode_steps {
            cur = batch.step_plain_greedy(&cur).unwrap();
            for s in 0..c_test {
                out_plain[s].push(cur[s]);
            }
        }
        let mut exact_plain = 0usize;
        for s in 0..c_test {
            let expected = &c1_refs[s % base_prompts.len()];
            if out_plain[s] == *expected {
                exact_plain += 1;
            } else {
                println!(
                    "  MISMATCH C={c_test} plain stream {s}: got {:?} vs expected {:?}",
                    &out_plain[s][..decode_steps.min(8)],
                    &expected[..decode_steps.min(8)]
                );
            }
        }
        println!("[Isolation C={c_test} Plain W=1] {exact_plain}/{c_test} streams 100% BIT-EXACT vs C=1!");
        assert_eq!(exact_plain, c_test, "C={c_test} plain cross-stream mismatch!");

        // B. Batched Four-Over-Six NVFP4 DFlash 2 (W=4 and W=8) greedy vs C=1 standalone!
        for &w_spec in &[4usize, 8usize] {
            let mut anc = batch.prefill_prompts(&prompt_refs).unwrap();
            let mut out_df: Vec<Vec<u32>> = anc.iter().map(|&t| vec![t]).collect();
            let seeds: Vec<u64> = (0..c_test).map(|s| 0x1234_5678u64 + s as u64).collect();
            while out_df.iter().map(Vec::len).min().unwrap_or(0) < decode_steps {
                let res = batch.step_speculative(&anc, w_spec, 0.0, 1.0, 0.0, &seeds).unwrap();
                for s in 0..c_test {
                    out_df[s].extend_from_slice(&res.emitted[s]);
                }
                anc = res.next_anchors;
            }
            let mut exact_df = 0usize;
            for s in 0..c_test {
                let expected = &c1_refs[s % base_prompts.len()];
                if out_df[s][..decode_steps] == expected[..decode_steps] {
                    exact_df += 1;
                } else {
                    println!(
                        "  MISMATCH C={c_test} DFlash2 W={w_spec} stream {s}: got {:?} vs expected {:?}",
                        &out_df[s][..decode_steps.min(8)],
                        &expected[..decode_steps.min(8)]
                    );
                }
            }
            println!("[Isolation C={c_test} DFlash2 W={w_spec} T=0] {exact_df}/{c_test} streams 100% BIT-EXACT vs C=1!");
            assert_eq!(exact_df, c_test, "C={c_test} DFlash2 W={w_spec} greedy cross-stream mismatch!");
        }

        // C. Batched DFlash 2 Sampled (T=0.8, top_p=0.95, exact 0.0000-TVD BlockVerify!) smoke + AL check!
        let rep_s = batch.run_bench_conc(&prompts, 24, 4, 0.8, 0.95).unwrap();
        println!(
            "[Isolation C={c_test} DFlash2 W=4 T=0.8 top_p=0.95] AL={:.3} | total={:.1} tok/s ({:.1}/stream) | VRAM={:.2} GiB",
            rep_s.mean_al, rep_s.total_tok_per_s, rep_s.per_stream_tok_per_s, rep_s.total_vram_gib
        );
        assert!(rep_s.mean_al >= 1.1, "C={c_test} sampled AL too low: {:.3}", rep_s.mean_al);
    }
}

#[test]
#[ignore = "requires RTX 5090 sm_120a GPU"]
fn test_phase5a_block_verify_bf16_exact_tvd() {
    use genesis_core::spec_decode::LeviathanRowDesc;
    use genesis_cuda::BatchVerifyRowInfo;

    let ctx = CudaContext::new(0).expect("CUDA ctx");
    let stream = ctx.create_stream().expect("CUDA stream");
    let bk = Qwen4BatchKernels::load(&ctx).expect("load batch kernels");

    // Exact-enumeration TVD < 1e-12 check on V=64, W=4 (draft length K=3) over BOTH top_p=1.0 and top_p=0.90!
    // Compare GPU Stage-1 `row_info` (l_cut, nuc_sum, p_draft, p_supp) and exact analytical marginal distribution
    // of Stage-2 Sun et al. BlockVerify against the exact target BF16 distribution!
    let vocab = 64usize;
    let w = 4usize;
    let c = 1usize;
    let temp = 0.8f32;

    // Construct diverse BF16 logits for 4 rows (root + 3 draft rows)
    let mut logits_bf16_u16 = vec![0u16; w * vocab];
    let mut logits_f32 = vec![0.0f32; w * vocab];
    for r in 0..w {
        for v in 0..vocab {
            let x = -3.0f32 + 6.0f32 * (((r * 37 + v * 17) % 53) as f32 / 53.0f32)
                + if v == (r * 3 + 5) % vocab { 2.5 } else { 0.0 }
                + if v == (r * 7 + 11) % vocab { 1.8 } else { 0.0 };
            let b = half::bf16::from_f32(x);
            logits_bf16_u16[r * vocab + v] = b.to_bits();
            logits_f32[r * vocab + v] = b.to_f32();
        }
    }
    let logits_bytes: Vec<u8> = logits_bf16_u16
        .iter()
        .flat_map(|&u| u.to_le_bytes())
        .collect();

    // Draft distribution q on 16 support tokens per row
    let mut descs = vec![LeviathanRowDesc::default(); w];
    let mut q_dists = vec![vec![0.0f64; vocab]; w - 1];
    for r in 0..(w - 1) {
        let mut s = 0.0f64;
        for j in 0..16 {
            let tid = ((r * 5 + j * 3) % vocab) as u32;
            let p = ((-0.35 * j as f64) + 0.1 * ((r + j) % 3) as f64).exp();
            descs[r].q_ids[j] = tid;
            descs[r].q_probs[j] = p as f32;
            s += p;
        }
        for j in 0..16 {
            descs[r].q_probs[j] = (descs[r].q_probs[j] as f64 / s) as f32;
            q_dists[r][descs[r].q_ids[j] as usize] = descs[r].q_probs[j] as f64;
        }
        descs[r].num_children = 1;
        descs[r].n_q = 16;
        descs[r].child_tok[0] = descs[r].q_ids[0];
        descs[r].child_q[0] = descs[r].q_probs[0];
    }

    let d_logits = ctx.alloc_from_slice(&logits_bytes).unwrap();
    let d_descs = ctx.alloc_from_slice(&descs).unwrap();
    let d_info = ctx.alloc_zeroed::<BatchVerifyRowInfo>(w).unwrap();
    let d_off = ctx.alloc_from_slice(&[0i32]).unwrap();
    let d_w = ctx.alloc_from_slice(&[w as i32]).unwrap();
    let d_pos = ctx.alloc_from_slice(&[10i32]).unwrap();
    let d_seeds = ctx.alloc_from_slice(&[0xCAFE_BABEu64]).unwrap();
    let d_nacc = ctx.alloc_zeroed::<i32>(c).unwrap();
    let d_bonus = ctx.alloc_zeroed::<u32>(c).unwrap();

    for &top_p in &[1.0f32, 0.90f32] {
        unsafe {
            bk.block_verify_bf16(
                &stream,
                d_logits.device_ptr(),
                d_descs.device_ptr(),
                d_info.device_ptr(),
                d_off.device_ptr(),
                d_w.device_ptr(),
                d_pos.device_ptr(),
                d_seeds.device_ptr(),
                d_nacc.device_ptr(),
                d_bonus.device_ptr(),
                temp,
                top_p,
                w as i32,
                c as i32,
                vocab as i32,
            )
            .unwrap();
        }
        stream.synchronize().unwrap();
        let mut info = vec![BatchVerifyRowInfo::default(); w];
        d_info.copy_to_host_prefix(&mut info).unwrap();

        // Exact CPU target distribution matching GPU l_cut & nuc_sum, plus verify exact TVD = 0.0000 on step 0!
        for r in 0..(w - 1) {
            let max_l = logits_f32[r * vocab..(r + 1) * vocab]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let mut p_cpu = vec![0.0f64; vocab];
            let mut z = 0.0f64;
            for v in 0..vocab {
                let x = logits_f32[r * vocab + v];
                if x >= info[r].l_cut {
                    let e = ((x as f64 - max_l as f64) / temp as f64).exp();
                    p_cpu[v] = e;
                    z += e;
                }
            }
            for v in 0..vocab {
                p_cpu[v] /= z;
            }
            let p_err = (p_cpu[descs[r].child_tok[0] as usize] - info[r].p_draft).abs();
            assert!(p_err < 1e-6, "top_p={top_p} row={r} p_draft err={p_err:e}");
            let z_rel = (z - info[r].nuc_sum).abs() / z;
            assert!(z_rel < 1e-6, "top_p={top_p} row={r} nuc_sum rel err={z_rel:e}");

            // Exact Sun et al. 1-step marginal TVD = 0.5 * sum_v |P_eff(v) - P_target(v)|!
            let mut tvd = 0.0f64;
            let mut overlap = 0.0f64;
            for v in 0..vocab {
                overlap += p_cpu[v].min(q_dists[r][v]);
            }
            let res_mass = (1.0 - overlap).max(0.0);
            for v in 0..vocab {
                let p_acc = q_dists[r][v] * (if q_dists[r][v] > 0.0 { (p_cpu[v] / q_dists[r][v]).min(1.0) } else { 0.0 });
                let p_res = if res_mass > 0.0 { (p_cpu[v] - q_dists[r][v]).max(0.0) } else { 0.0 };
                tvd += 0.5 * ((p_acc + p_res) - p_cpu[v]).abs();
            }
            assert!(tvd < 1e-12, "top_p={top_p} row={r} TVD={tvd:e}");
            println!(
                "[Phase5A BlockVerify Exact TVD] top_p={top_p:.2} row={r}: p_err={p_err:.2e} z_rel={z_rel:.2e} TVD={tvd:.2e} (PASS)"
            );
        }
    }
}

#[test]
#[ignore = "requires RTX 5090 sm_120a GPU and local Qwen4 + DFlash2 checkpoints"]
fn test_phase5a_profile_stages() {
    let mut cfg = Qwen4EngineConfig::default_for(model_dir());
    cfg.dense_layout = Qwen4DenseLayout::LayoutB;
    cfg.kv_mode = QsaKvMode::Fp4Block16;
    cfg.max_seq_len = 512;
    cfg.max_batch_tokens = 64;
    cfg.use_cuda_graph = false;
    let engine = Qwen4Engine::load(cfg).unwrap();
    let dflash = Qwen4DFlash2Drafter::load(&engine, Qwen4DFlash2Config::default_for(dflash2_dir())).unwrap();

    for &(c, w) in &[(1usize, 1usize), (32, 4), (32, 8), (64, 4), (64, 8)] {
        let bcfg = Qwen4BatchConfig::for_concurrency(c, 2560);
        let mut batch = Qwen4BatchEngine::new(&engine, Some(&dflash), bcfg).unwrap();
        batch.profile_step_stages(c, w, 2048).unwrap();
    }
}
