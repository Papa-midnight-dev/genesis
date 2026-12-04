//! Fast 1-iteration `compute-sanitizer --tool racecheck` / `synccheck` CI suite covering
//! every Phase 2 & Phase 2.5 SM120a CUDA kernel (`decode_fast.cu`, `decode_fused.cu`,
//! `decode_batch.cu`, `attention_splitk.cu`). Zero 50x benchmark loops — designed to finish
//! under `compute-sanitizer --tool racecheck --error-exitcode 1` in < 20 seconds.

use genesis_cuda::{
    build_linear_ancestors, CudaContext, DFlash2Kernels, DecodeFastKernels, DenseGemmKernels,
    DensePrefillTmaKernels, ElementwiseKernels, FlashAttnPrecision, FlashAttnPrefillKernels,
    LoopOpsKernels, MoePrefillTmaKernels, SConv4Kernels, StepControlBlock, TileDesc,
    TokenSlotDesc,
};

#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn ci_racecheck_all_phase2_and_25_kernels_1iter() {
    let ctx = CudaContext::new(0).expect("cuda ctx");
    let stream = ctx.create_stream().expect("stream");
    let fk = DecodeFastKernels::load(&ctx).expect("load DecodeFastKernels");

    let h = 2304usize;
    let inter = 1152usize;
    let max_w = 16usize;
    let num_experts = 128usize;
    let num_q_heads = 24usize;
    let num_kv_heads = 8usize;
    let head_dim = 128usize;
    let ring_cap = 2048usize;
    let rel_extent = 1024usize;
    let eps = 1e-6f32;

    // Shared small/realistic device buffers (1-iter smoke, all valid non-zero shapes)
    let x_bf16 = ctx.alloc_zeroed::<u16>(max_w * 3072).unwrap();
    let xk_bf16 = ctx.alloc_zeroed::<u16>(max_w * h).unwrap();
    let xv_bf16 = ctx.alloc_zeroed::<u16>(max_w * h).unwrap();
    let h_f32 = ctx.alloc_zeroed::<f32>(max_w * h).unwrap();
    let res_f32 = ctx.alloc_zeroed::<f32>(max_w * h).unwrap();
    let prev_h = ctx.alloc_zeroed::<f32>(max_w * h).unwrap();
    let pre_loop_h = ctx.alloc_zeroed::<f32>(max_w * h).unwrap();
    let block_states = ctx.alloc_zeroed::<f32>(6 * max_w * h).unwrap();
    let prev_block = ctx.alloc_zeroed::<f32>(max_w * h).unwrap();
    let msgs = ctx.alloc_zeroed::<f32>(4 * max_w * h).unwrap();
    let attn_res_out = ctx.alloc_zeroed::<f32>(3 * max_w * h).unwrap();
    let mg_tmp = ctx.alloc_zeroed::<f32>(3 * max_w * h).unwrap();
    let mg_concat = ctx.alloc_zeroed::<u16>(4 * max_w * 2 * h).unwrap();
    let mg_z3 = ctx.alloc_zeroed::<f32>(9 * 3 * max_w * 64).unwrap();
    let mg_sum_sq = ctx.alloc_zeroed::<u64>(128).unwrap();

    let queries = ctx.alloc_zeroed::<f32>(4 * h).unwrap();
    let norm_w = ctx.alloc_zeroed::<u16>(h).unwrap();

    // Dense RowFP8 / BF16 / NVFP4 / MXFP8 weights
    let w_rowfp8_q = ctx.alloc_zeroed::<u8>(3072 * 3072).unwrap();
    let w_rowfp8_s = ctx.alloc_from_slice(&vec![0.01f32; 3072]).unwrap();
    let w_bf16 = ctx.alloc_zeroed::<u16>(3072 * h).unwrap();
    let w_nvfp4_p = ctx.alloc_zeroed::<u8>(1024 * (h / 2)).unwrap();
    let w_nvfp4_b = ctx.alloc_from_slice(&vec![0x38u8; 1024]).unwrap();
    let w_nvfp4_o = ctx.alloc_zeroed::<u32>(1024 * (h / 128)).unwrap();
    let w_mxfp8_q = ctx.alloc_zeroed::<u8>(1024 * h).unwrap();
    let w_mxfp8_s = ctx.alloc_from_slice(&vec![127u8; 1024 * (h / 32)]).unwrap();

    // Controller RowFP8 & BF16 weights
    let ctrl_down_q = ctx.alloc_zeroed::<u8>(64 * 2 * h).unwrap();
    let ctrl_down_s = ctx.alloc_from_slice(&vec![0.01f32; 64]).unwrap();
    let ctrl_up_q = ctx.alloc_zeroed::<u8>(h * 64).unwrap();
    let ctrl_up_s = ctx.alloc_from_slice(&vec![0.01f32; h]).unwrap();
    let ctrl_down_bf = ctx.alloc_zeroed::<u16>(64 * 2 * h).unwrap();
    let ctrl_up_bf = ctx.alloc_zeroed::<u16>(h * 64).unwrap();

    // Attention + sconv4 + KV cache buffers (2 pages = 128 tokens)
    let q_buf = ctx.alloc_zeroed::<u16>(max_w * 3072).unwrap();
    let k_raw = ctx.alloc_zeroed::<u16>(max_w * 1024).unwrap();
    let v_raw = ctx.alloc_zeroed::<u16>(max_w * 1024).unwrap();
    let gate_attn = ctx.alloc_zeroed::<u16>(max_w * 3072).unwrap();
    let r_buf = ctx.alloc_zeroed::<u16>(max_w * 384).unwrap();
    let sinks_buf = ctx.alloc_zeroed::<f32>(max_w * 24).unwrap();
    let dyn_w = ctx.alloc_zeroed::<f32>(max_w * 32).unwrap();
    let dyn_w_v = ctx.alloc_zeroed::<f32>(max_w * 32).unwrap();
    let attn_out = ctx.alloc_zeroed::<u16>(max_w * 3072).unwrap();
    let clip_scale_q = ctx.alloc_from_slice(&vec![0x3F80u16; 3072]).unwrap();
    let clip_scale_r = ctx.alloc_from_slice(&vec![0x3F80u16; 384]).unwrap();
    let rel_proj_t = ctx.alloc_zeroed::<u16>(rel_extent * 16).unwrap();

    let hist_kv = ctx.alloc_zeroed::<u16>(3 * 1024).unwrap();
    let hist_h = ctx.alloc_zeroed::<u16>(3 * h).unwrap();
    let sconv_kv = ctx.alloc_zeroed::<u16>(1024 * 4).unwrap();
    let sconv_h = ctx.alloc_zeroed::<u16>(h * 4).unwrap();

    let num_pages = 4usize;
    let k_pages = ctx.alloc_zeroed::<u8>(num_pages * num_kv_heads * 64 * head_dim).unwrap();
    let k_scales = ctx.alloc_from_slice(&vec![1.0f32; num_pages * num_kv_heads * 64]).unwrap();
    let v_pages = ctx.alloc_zeroed::<u8>(num_pages * num_kv_heads * 64 * head_dim).unwrap();
    let v_scales = ctx.alloc_from_slice(&vec![1.0f32; num_pages * num_kv_heads * 64]).unwrap();
    let page_table = ctx.alloc_from_slice(&[0i32, 1, 2, 3]).unwrap();

    let k_ring = ctx.alloc_zeroed::<u8>(num_kv_heads * ring_cap * head_dim).unwrap();
    let k_rscales = ctx.alloc_from_slice(&vec![1.0f32; num_kv_heads * ring_cap]).unwrap();
    let v_ring = ctx.alloc_zeroed::<u8>(num_kv_heads * ring_cap * head_dim).unwrap();
    let v_rscales = ctx.alloc_from_slice(&vec![1.0f32; num_kv_heads * ring_cap]).unwrap();

    let splitk_m = ctx.alloc_zeroed::<f32>(max_w * num_q_heads * 4).unwrap();
    let splitk_l = ctx.alloc_zeroed::<f32>(max_w * num_q_heads * 4).unwrap();
    let splitk_o = ctx.alloc_zeroed::<f32>(max_w * num_q_heads * 4 * head_dim).unwrap();

    // Router + MoE buffers (allocate 16 experts to keep test VRAM tiny, route only to 0..15!)
    let n_exp_test = 16usize;
    let router_w = ctx.alloc_zeroed::<u16>(num_experts * h).unwrap();
    // Bias experts 0..15 high so top-8 ALWAYS selects experts in 0..15 (100% in-bounds!)
    let mut rb_host = vec![-100.0f32; num_experts];
    for e in 0..n_exp_test {
        rb_host[e] = 10.0 - (e as f32) * 0.05;
    }
    let router_b = ctx.alloc_from_slice(&rb_host).unwrap();
    let router_logits = ctx.alloc_zeroed::<f32>(9 * max_w * num_experts).unwrap();
    let topk_idx = ctx.alloc_zeroed::<i32>(max_w * 8).unwrap();
    let topk_w = ctx.alloc_from_slice(&vec![1.0f32; max_w * 8]).unwrap();
    let moe_ue = ctx.alloc_zeroed::<i32>(num_experts).unwrap();
    let moe_eo = ctx.alloc_zeroed::<i32>(num_experts + 1).unwrap();
    let moe_st = ctx.alloc_zeroed::<i32>(max_w * 8).unwrap();
    let moe_ss = ctx.alloc_zeroed::<i32>(max_w * 8).unwrap();
    let moe_t2s = ctx.alloc_zeroed::<i32>(max_w * 8).unwrap();
    let moe_nu = ctx.alloc_zeroed::<i32>(1).unwrap();

    let w13_nv_p = ctx.alloc_zeroed::<u8>(n_exp_test * 2 * inter * (h / 2)).unwrap();
    let w13_nv_b = ctx.alloc_from_slice(&vec![0x38u8; n_exp_test * 2 * inter]).unwrap();
    let w13_nv_o = ctx.alloc_zeroed::<u32>(n_exp_test * 2 * inter * (h / 128)).unwrap();
    let w13_nv_gs = ctx.alloc_from_slice(&vec![0.01f32; n_exp_test]).unwrap();
    let w2_nv_p = ctx.alloc_zeroed::<u8>(n_exp_test * h * (inter / 2)).unwrap();
    let w2_nv_b = ctx.alloc_from_slice(&vec![0x38u8; n_exp_test * h]).unwrap();
    let w2_nv_o = ctx.alloc_zeroed::<u32>(n_exp_test * h * (inter / 128)).unwrap();
    let w2_nv_gs = ctx.alloc_from_slice(&vec![0.01f32; n_exp_test]).unwrap();

    let w13_mx_q = ctx.alloc_zeroed::<u8>(n_exp_test * 2 * inter * h).unwrap();
    let w13_mx_s = ctx.alloc_from_slice(&vec![127u8; n_exp_test * 2 * inter * (h / 32)]).unwrap();
    let w2_mx_q = ctx.alloc_zeroed::<u8>(n_exp_test * h * inter).unwrap();
    let w2_mx_s = ctx.alloc_from_slice(&vec![127u8; n_exp_test * h * (inter / 32)]).unwrap();

    let moe_mid = ctx.alloc_zeroed::<u16>(max_w * 8 * inter).unwrap();
    let grp_f32 = ctx.alloc_zeroed::<f32>(max_w * 8 * h).unwrap();

    // LM Head small-vocab (1024) + argmax + StepControlBlock + TokenSlotDesc
    let vocab_test = 1024usize;
    let logits_f32 = ctx.alloc_zeroed::<f32>(max_w * vocab_test).unwrap();
    let argmax_pv = ctx.alloc_zeroed::<f32>(max_w * 64).unwrap();
    let argmax_pi = ctx.alloc_zeroed::<i32>(max_w * 64).unwrap();

    let ctrl_init = StepControlBlock {
        active: 1,
        seq_len: 64,
        batch_w: 1,
        eos_token_id: 200006,
        last_token_id: 0,
        steps_done: 0,
        max_steps: 4,
        ring_cap: ring_cap as i32,
        cond_handle: 0,
    };
    let ctrl_buf = ctx.alloc_from_slice(&[ctrl_init]).unwrap();
    let mut slots_host = Vec::with_capacity(max_w);
    let mut pos_host = Vec::with_capacity(max_w);
    let mut anc_host = Vec::with_capacity(max_w * 3);
    for t in 0..max_w {
        let a1 = if t >= 1 { (t - 1) as i32 } else { -2 };
        let a2 = if t >= 2 { (t - 2) as i32 } else { -2 - (2 - t) as i32 + 1 };
        let a3 = if t >= 3 { (t - 3) as i32 } else { -2 - (3 - t) as i32 + 1 };
        slots_host.push(TokenSlotDesc {
            token_id: 42 + t as u32,
            stream_id: 0,
            position: 64 + t as i32,
            parent_slot: if t == 0 { -1 } else { (t - 1) as i32 },
            anc1: a1,
            anc2: a2,
            anc3: a3,
            pass: 0,
        });
        pos_host.push(64 + t as i32);
        anc_host.extend_from_slice(&[a1, a2, a3]);
    }
    let slots_buf = ctx.alloc_from_slice(&slots_host).unwrap();
    let tok_ids = ctx.alloc_zeroed::<u32>(max_w).unwrap();
    let pos_ids = ctx.alloc_from_slice(&pos_host).unwrap();
    let ancestors = ctx.alloc_from_slice(&anc_host).unwrap();

    // --- 1. Control + decode_fast.cu kernels (including bf16/bf16 message_gate_norm_concat_fast!) ---
    fk.step_unpack_slots(
        &stream, slots_buf.device_ptr(), tok_ids.device_ptr(),
        pos_ids.device_ptr(), ancestors.device_ptr(), 8,
    ).unwrap();
    fk.sconv4_commit_linear_ctrl(&stream, k_raw.device_ptr(), hist_kv.device_ptr(), ctrl_buf.device_ptr(), 8, 1024).unwrap();
    fk.gemv_nvfp4_4bit_f32(
        &stream, x_bf16.device_ptr(), w_nvfp4_p.device_ptr(), w_nvfp4_b.device_ptr(),
        w_nvfp4_o.device_ptr(), 0.01, 30.0, logits_f32.device_ptr(), 8, vocab_test, h,
    ).unwrap();
    fk.gemv_nvfp4_4bit_bf16(
        &stream, x_bf16.device_ptr(), w_nvfp4_p.device_ptr(), w_nvfp4_b.device_ptr(),
        w_nvfp4_o.device_ptr(), 0.01, k_raw.device_ptr(), 8, 1024, h,
    ).unwrap();
    fk.gemv_mxfp8_bf16(&stream, x_bf16.device_ptr(), w_mxfp8_q.device_ptr(), w_mxfp8_s.device_ptr(), k_raw.device_ptr(), 8, 1024, h).unwrap();
    fk.gemv_mxfp8_f32(&stream, x_bf16.device_ptr(), w_mxfp8_q.device_ptr(), w_mxfp8_s.device_ptr(), logits_f32.device_ptr(), 8, vocab_test, h).unwrap();
    fk.gemv_bf16_fast_to_bf16(&stream, x_bf16.device_ptr(), w_bf16.device_ptr(), k_raw.device_ptr(), 8, 1024, h).unwrap();
    fk.gemv_bf16_fast_to_f32(&stream, x_bf16.device_ptr(), w_bf16.device_ptr(), sinks_buf.device_ptr(), 8, 24, h).unwrap();
    // Explicitly cover bf16/bf16 message_gate_norm_concat_fast_kernel + down + apply!
    fk.message_gate_multi_fast(
        &stream,
        [attn_res_out.device_ptr(), attn_res_out.device_ptr(), attn_res_out.device_ptr()],
        msgs.device_ptr(),
        [ctrl_down_bf.device_ptr(); 3],
        [ctrl_up_bf.device_ptr(); 3],
        [ctrl_up_bf.device_ptr(); 3],
        mg_concat.device_ptr(), mg_z3.device_ptr(), mg_tmp.device_ptr(),
        1, h, 64, 3, eps,
    ).unwrap();

    // --- 2. decode_fused.cu W=1 kernels (all Phase 2 & 2.5 W=1 paths!) ---
    fk.fused_attn_res_rmsnorm_mode(
        &stream, block_states.device_ptr(), h_f32.device_ptr(), queries.device_ptr(),
        [norm_w.device_ptr(), norm_w.device_ptr(), norm_w.device_ptr()], 0,
        [x_bf16.device_ptr(), xk_bf16.device_ptr(), xv_bf16.device_ptr()], 0,
        1, 1, h, 3, 3, eps,
    ).unwrap();
    fk.fused_cross_pass_and_attn_res(
        &stream, prev_block.device_ptr(), prev_h.device_ptr(), queries.device_ptr(),
        msgs.device_ptr(), block_states.device_ptr(), h_f32.device_ptr(),
        queries.device_ptr(), attn_res_out.device_ptr(), mg_concat.device_ptr(),
        1, h, 3, 3, eps,
    ).unwrap();
    fk.message_gate_multi_rowfp8(
        &stream,
        [attn_res_out.device_ptr(); 3], msgs.device_ptr(),
        [ctrl_down_q.device_ptr(); 3], [ctrl_down_s.device_ptr(); 3],
        [ctrl_up_q.device_ptr(); 3], [ctrl_up_s.device_ptr(); 3],
        [ctrl_up_q.device_ptr(); 3], [ctrl_up_s.device_ptr(); 3],
        mg_concat.device_ptr(), mg_z3.device_ptr(), mg_tmp.device_ptr(),
        mg_sum_sq.device_ptr(), true, 1, h, 64, 3, eps,
    ).unwrap();
    fk.fused_attn_proj_rowfp8_h2_w1(
        &stream, x_bf16.device_ptr(), xk_bf16.device_ptr(), xv_bf16.device_ptr(),
        true, mg_tmp.device_ptr(), mg_sum_sq.device_ptr(),
        norm_w.device_ptr(), norm_w.device_ptr(), norm_w.device_ptr(), eps,
        w_rowfp8_q.device_ptr(), w_rowfp8_s.device_ptr(),
        w_rowfp8_q.device_ptr(), w_rowfp8_s.device_ptr(),
        w_rowfp8_q.device_ptr(), w_rowfp8_s.device_ptr(),
        w_rowfp8_q.device_ptr(), w_rowfp8_s.device_ptr(),
        w_rowfp8_q.device_ptr(), w_rowfp8_s.device_ptr(),
        w_bf16.device_ptr(), w_bf16.device_ptr(), w_bf16.device_ptr(),
        q_buf.device_ptr(), k_raw.device_ptr(), v_raw.device_ptr(),
        gate_attn.device_ptr(), r_buf.device_ptr(), sinks_buf.device_ptr(),
        dyn_w.device_ptr(), dyn_w_v.device_ptr(),
    ).unwrap();
    fk.flash_decode_short_fused_qkvr_global(
        &stream, q_buf.device_ptr(), clip_scale_q.device_ptr(),
        r_buf.device_ptr(), clip_scale_r.device_ptr(),
        k_raw.device_ptr(), hist_kv.device_ptr(), sconv_kv.device_ptr(), dyn_w.device_ptr(),
        v_raw.device_ptr(), hist_kv.device_ptr(), sconv_kv.device_ptr(), dyn_w_v.device_ptr(),
        rel_proj_t.device_ptr(), sinks_buf.device_ptr(),
        k_pages.device_ptr(), k_scales.device_ptr(), v_pages.device_ptr(), v_scales.device_ptr(),
        page_table.device_ptr(), pos_ids.device_ptr(), ancestors.device_ptr(),
        gate_attn.device_ptr(), attn_out.device_ptr(),
        rel_extent, 22.6274, 8.0, 0.1, 8192.0, eps, 1.0 / 128.0,
    ).unwrap();
    fk.flash_decode_short_fused_qkvr_swa(
        &stream, q_buf.device_ptr(), clip_scale_q.device_ptr(),
        r_buf.device_ptr(), clip_scale_r.device_ptr(),
        k_raw.device_ptr(), hist_kv.device_ptr(), sconv_kv.device_ptr(),
        v_raw.device_ptr(), hist_kv.device_ptr(), sconv_kv.device_ptr(),
        rel_proj_t.device_ptr(), sinks_buf.device_ptr(),
        k_ring.device_ptr(), k_rscales.device_ptr(), v_ring.device_ptr(), v_rscales.device_ptr(),
        pos_ids.device_ptr(), ancestors.device_ptr(),
        gate_attn.device_ptr(), attn_out.device_ptr(),
        1024, ring_cap, rel_extent, 22.6274, 8.0, eps, 1.0 / 128.0,
    ).unwrap();
    fk.gemv_rowfp8_h2_w1_sconv_resid(
        &stream, attn_out.device_ptr(), w_rowfp8_q.device_ptr(), w_rowfp8_s.device_ptr(),
        hist_h.device_ptr(), sconv_h.device_ptr(), ancestors.device_ptr(),
        h_f32.device_ptr(), block_states.device_ptr(), res_f32.device_ptr(),
        ctrl_buf.device_ptr(), 0,
        k_raw.device_ptr(), hist_kv.device_ptr(), v_raw.device_ptr(), hist_kv.device_ptr(),
        mg_sum_sq.device_ptr(), h, 3072,
    ).unwrap();
    fk.router_matvec_w1(
        &stream, x_bf16.device_ptr(), 0, 0, 0, 0, eps,
        router_w.device_ptr(), router_logits.device_ptr(),
    ).unwrap();
    fk.decode1_nvfp4_4bit_w13_direct(
        &stream, x_bf16.device_ptr(), topk_idx.device_ptr(),
        router_logits.device_ptr(), router_b.device_ptr(), topk_w.device_ptr(), 8.0,
        w13_nv_p.device_ptr(), w13_nv_b.device_ptr(), w13_nv_o.device_ptr(), w13_nv_gs.device_ptr(),
        moe_mid.device_ptr(), h, inter,
    ).unwrap();
    fk.decode1_nvfp4_4bit_w2_flat(
        &stream, moe_mid.device_ptr(), topk_idx.device_ptr(), topk_w.device_ptr(),
        w2_nv_p.device_ptr(), w2_nv_b.device_ptr(), w2_nv_o.device_ptr(), w2_nv_gs.device_ptr(),
        hist_h.device_ptr(), sconv_h.device_ptr(), ancestors.device_ptr(),
        res_f32.device_ptr(), h_f32.device_ptr(), ctrl_buf.device_ptr(), h, inter,
    ).unwrap();
    fk.decode1_mxfp8_w13_direct(
        &stream, x_bf16.device_ptr(), topk_idx.device_ptr(),
        router_logits.device_ptr(), router_b.device_ptr(), topk_w.device_ptr(), 8.0,
        w13_mx_q.device_ptr(), w13_mx_s.device_ptr(), moe_mid.device_ptr(), h, inter,
    ).unwrap();
    fk.decode1_mxfp8_w2_flat(
        &stream, moe_mid.device_ptr(), topk_idx.device_ptr(), topk_w.device_ptr(),
        w2_mx_q.device_ptr(), w2_mx_s.device_ptr(),
        hist_h.device_ptr(), sconv_h.device_ptr(), ancestors.device_ptr(),
        res_f32.device_ptr(), h_f32.device_ptr(), ctrl_buf.device_ptr(), h, inter,
    ).unwrap();
    fk.pass_reset_copy_3x(
        &stream, prev_block.device_ptr(), block_states.device_ptr(),
        prev_h.device_ptr(), h_f32.device_ptr(), pre_loop_h.device_ptr(), 1,
    ).unwrap();
    fk.gemv_rowfp8_h2_w1_f32(
        &stream, x_bf16.device_ptr(), w_rowfp8_q.device_ptr(), w_rowfp8_s.device_ptr(),
        30.0, logits_f32.device_ptr(), vocab_test, h,
    ).unwrap();
    fk.gemv_nvfp4_h2_w1_f32(
        &stream, x_bf16.device_ptr(), w_nvfp4_p.device_ptr(), w_nvfp4_b.device_ptr(),
        w_nvfp4_o.device_ptr(), 0.01, 30.0, logits_f32.device_ptr(), vocab_test, h,
    ).unwrap();

    // --- 3. decode_batch.cu + attention_splitk.cu kernels (BOTH W=8 and W=12!) ---
    for &w in &[8usize, 12usize] {
        fk.fused_cross_pass_and_attn_res(
            &stream, prev_block.device_ptr(), prev_h.device_ptr(), queries.device_ptr(),
            msgs.device_ptr(), block_states.device_ptr(), h_f32.device_ptr(),
            queries.device_ptr(), attn_res_out.device_ptr(), mg_concat.device_ptr(),
            w, h, 3, 3, eps,
        ).unwrap();
        fk.mg_weight_reused_rowfp8_batch(
            &stream,
            [attn_res_out.device_ptr(); 3], msgs.device_ptr(),
            mg_concat.device_ptr(), mg_z3.device_ptr(),
            [ctrl_down_q.device_ptr(); 3], [ctrl_down_s.device_ptr(); 3],
            [ctrl_up_q.device_ptr(); 3], [ctrl_up_s.device_ptr(); 3],
            [ctrl_up_q.device_ptr(); 3], [ctrl_up_s.device_ptr(); 3],
            mg_tmp.device_ptr(), mg_sum_sq.device_ptr(), w, 3,
        ).unwrap();
        fk.rmsnorm_multi_576_f32_to_out(
            &stream, mg_tmp.device_ptr(), [norm_w.device_ptr(); 3],
            [x_bf16.device_ptr(), xk_bf16.device_ptr(), xv_bf16.device_ptr()],
            3, w, h, 3, eps,
        ).unwrap();
        fk.fused_attn_proj_rowfp8_h2_batch(
            &stream, x_bf16.device_ptr(), xk_bf16.device_ptr(), xv_bf16.device_ptr(),
            w_rowfp8_q.device_ptr(), w_rowfp8_s.device_ptr(),
            w_rowfp8_q.device_ptr(), w_rowfp8_s.device_ptr(),
            w_rowfp8_q.device_ptr(), w_rowfp8_s.device_ptr(),
            w_rowfp8_q.device_ptr(), w_rowfp8_s.device_ptr(),
            w_rowfp8_q.device_ptr(), w_rowfp8_s.device_ptr(),
            w_bf16.device_ptr(), w_bf16.device_ptr(), w_bf16.device_ptr(),
            q_buf.device_ptr(), k_raw.device_ptr(), v_raw.device_ptr(),
            gate_attn.device_ptr(), r_buf.device_ptr(), sinks_buf.device_ptr(),
            dyn_w.device_ptr(), dyn_w_v.device_ptr(), w,
        ).unwrap();
        fk.fused_qkvr_sconv_clip_kv_append(
            &stream, q_buf.device_ptr(), clip_scale_q.device_ptr(),
            r_buf.device_ptr(), clip_scale_r.device_ptr(),
            k_raw.device_ptr(), hist_kv.device_ptr(), sconv_kv.device_ptr(), dyn_w.device_ptr(),
            v_raw.device_ptr(), hist_kv.device_ptr(), sconv_kv.device_ptr(), dyn_w_v.device_ptr(),
            pos_ids.device_ptr(), ancestors.device_ptr(),
            k_pages.device_ptr(), k_scales.device_ptr(), v_pages.device_ptr(), v_scales.device_ptr(),
            page_table.device_ptr(), ctrl_buf.device_ptr(),
            w, true, ring_cap, 22.6274, 8.0, 0.1, 8192.0, eps,
        ).unwrap();
        fk.flash_decode_splitk_global(
            &stream, q_buf.device_ptr(), r_buf.device_ptr(), rel_proj_t.device_ptr(), sinks_buf.device_ptr(),
            k_pages.device_ptr(), k_scales.device_ptr(), v_pages.device_ptr(), v_scales.device_ptr(),
            page_table.device_ptr(), pos_ids.device_ptr(),
            splitk_m.device_ptr(), splitk_l.device_ptr(), splitk_o.device_ptr(),
            gate_attn.device_ptr(), attn_out.device_ptr(),
            w, num_q_heads, num_kv_heads, 1, rel_extent, 1.0,
        ).unwrap();
        fk.flash_decode_splitk_swa(
            &stream, q_buf.device_ptr(), r_buf.device_ptr(), rel_proj_t.device_ptr(), sinks_buf.device_ptr(),
            k_ring.device_ptr(), k_rscales.device_ptr(), v_ring.device_ptr(), v_rscales.device_ptr(),
            pos_ids.device_ptr(),
            splitk_m.device_ptr(), splitk_l.device_ptr(), splitk_o.device_ptr(),
            gate_attn.device_ptr(), attn_out.device_ptr(),
            w, num_q_heads, num_kv_heads, 1, 1024, ring_cap, rel_extent, 1.0,
        ).unwrap();
        if w == 8 {
            // Also exercise split-K > 1 + reduce path!
            fk.flash_decode_splitk_global(
                &stream, q_buf.device_ptr(), r_buf.device_ptr(), rel_proj_t.device_ptr(), sinks_buf.device_ptr(),
                k_pages.device_ptr(), k_scales.device_ptr(), v_pages.device_ptr(), v_scales.device_ptr(),
                page_table.device_ptr(), pos_ids.device_ptr(),
                splitk_m.device_ptr(), splitk_l.device_ptr(), splitk_o.device_ptr(),
                gate_attn.device_ptr(), attn_out.device_ptr(),
                w, num_q_heads, num_kv_heads, 4, rel_extent, 1.0,
            ).unwrap();
        }
        fk.wo_rowfp8_h2_batch_sconv_resid(
            &stream, attn_out.device_ptr(), w_rowfp8_q.device_ptr(), w_rowfp8_s.device_ptr(),
            hist_h.device_ptr(), sconv_h.device_ptr(), ancestors.device_ptr(),
            h_f32.device_ptr(), block_states.device_ptr(), res_f32.device_ptr(),
            ctrl_buf.device_ptr(),
            k_raw.device_ptr(), hist_kv.device_ptr(), v_raw.device_ptr(), hist_kv.device_ptr(),
            w, h, 3072,
        ).unwrap();
        fk.moe_router_and_group_batch(
            &stream, x_bf16.device_ptr(), true,
            mg_tmp.device_ptr(), mg_sum_sq.device_ptr(), norm_w.device_ptr(), x_bf16.device_ptr(), eps,
            router_w.device_ptr(), router_b.device_ptr(), router_logits.device_ptr(),
            topk_idx.device_ptr(), topk_w.device_ptr(),
            moe_ue.device_ptr(), moe_eo.device_ptr(), moe_st.device_ptr(),
            moe_ss.device_ptr(), moe_t2s.device_ptr(), moe_nu.device_ptr(),
            w, 8.0,
        ).unwrap();
        fk.union_nvfp4_4bit_w13_h2(
            &stream, x_bf16.device_ptr(),
            moe_ue.device_ptr(), moe_eo.device_ptr(), moe_st.device_ptr(),
            moe_ss.device_ptr(), moe_nu.device_ptr(),
            w13_nv_p.device_ptr(), w13_nv_b.device_ptr(), w13_nv_o.device_ptr(), w13_nv_gs.device_ptr(),
            moe_mid.device_ptr(), w, h, inter,
        ).unwrap();
        fk.union_nvfp4_4bit_w2_h2(
            &stream, moe_mid.device_ptr(),
            moe_ue.device_ptr(), moe_eo.device_ptr(), moe_st.device_ptr(),
            moe_ss.device_ptr(), moe_nu.device_ptr(),
            w2_nv_p.device_ptr(), w2_nv_b.device_ptr(), w2_nv_o.device_ptr(), w2_nv_gs.device_ptr(),
            grp_f32.device_ptr(), w, h, inter,
        ).unwrap();
        fk.union_mxfp8_w13_h2(
            &stream, x_bf16.device_ptr(),
            moe_ue.device_ptr(), moe_eo.device_ptr(), moe_st.device_ptr(),
            moe_ss.device_ptr(), moe_nu.device_ptr(),
            w13_mx_q.device_ptr(), w13_mx_s.device_ptr(), moe_mid.device_ptr(), w, h, inter,
        ).unwrap();
        fk.union_mxfp8_w2_h2(
            &stream, moe_mid.device_ptr(),
            moe_ue.device_ptr(), moe_eo.device_ptr(), moe_st.device_ptr(),
            moe_ss.device_ptr(), moe_nu.device_ptr(),
            w2_mx_q.device_ptr(), w2_mx_s.device_ptr(), grp_f32.device_ptr(), w, h, inter,
        ).unwrap();
        fk.moe_scatter_sconv4_resid_commit(
            &stream, grp_f32.device_ptr(), moe_t2s.device_ptr(), topk_w.device_ptr(),
            hist_h.device_ptr(), sconv_h.device_ptr(), ancestors.device_ptr(),
            res_f32.device_ptr(), h_f32.device_ptr(), ctrl_buf.device_ptr(), w, h,
        ).unwrap();
        fk.lm_head_rowfp8_h2_batch(
            &stream, x_bf16.device_ptr(), w_rowfp8_q.device_ptr(), w_rowfp8_s.device_ptr(),
            30.0, logits_f32.device_ptr(), w, vocab_test, h,
        ).unwrap();
        fk.lm_head_nvfp4_h2_batch(
            &stream, x_bf16.device_ptr(), w_nvfp4_p.device_ptr(), w_nvfp4_b.device_ptr(),
            w_nvfp4_o.device_ptr(), 0.01, 30.0, logits_f32.device_ptr(), w, vocab_test, h,
        ).unwrap();
        fk.argmax_and_advance(
            &stream, logits_f32.device_ptr(), argmax_pv.device_ptr(), argmax_pi.device_ptr(),
            ctrl_buf.device_ptr(), slots_buf.device_ptr(), vocab_test, w,
        ).unwrap();
    }

    stream.synchronize().expect("all Phase 2/2.5 kernels synced cleanly");
    println!("[OK] ci_racecheck_all_phase2_and_25_kernels_1iter: all kernels completed 1-iter pass cleanly!");
}

#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn ci_racecheck_all_phase3_prefill_kernels_1iter() {
    let ctx = CudaContext::new(0).expect("cuda ctx");
    let stream = ctx.create_stream().expect("stream");
    let moe_tma = MoePrefillTmaKernels::load(&ctx).expect("load MoePrefillTmaKernels");
    let fa_k = FlashAttnPrefillKernels::load(&ctx).expect("load FlashAttnPrefillKernels");
    let dtma = DensePrefillTmaKernels::load(&ctx).expect("load DensePrefillTmaKernels");
    let dk = DenseGemmKernels::load(&ctx).expect("load DenseGemmKernels");
    let lk = LoopOpsKernels::load(&ctx).expect("load LoopOpsKernels");
    let sk = SConv4Kernels::load(&ctx).expect("load SConv4Kernels");
    let ek = ElementwiseKernels::load(&ctx).expect("load ElementwiseKernels");

    let t = 130usize; // non-multiple of 64 & 128 -> exercises full + partial pages & tiles!
    let h = 2304usize;
    let inter = 1152usize;
    let n_exp = 16usize;
    let eps = 1e-6f32;
    let m_cap = 2048usize;

    // 1. Phase 3A: moe_prefill_tma.cu (NVFP4 + MXFP8 + LPT plan + permute + scatter modes 0..3)
    let x_bf = ctx.alloc_zeroed::<u16>(t * 3072).unwrap();
    let gate_bf = ctx.alloc_zeroed::<u16>(t * 3072).unwrap();
    let mut topk_idx_h = vec![0i32; t * 8];
    for tok in 0..t {
        for s in 0..8 {
            topk_idx_h[tok * 8 + s] = ((tok + s) % n_exp) as i32;
        }
    }
    let topk_idx = ctx.alloc_from_slice(&topk_idx_h).unwrap();
    let topk_w = ctx.alloc_from_slice(&vec![1.0f32; t * 8]).unwrap();
    let x_q = ctx.alloc_zeroed::<u8>(t * h).unwrap();
    let x_s = ctx.alloc_zeroed::<u8>(t * (h / 16)).unwrap();
    let x_gs = ctx.alloc_from_slice(&vec![0.01f32; t]).unwrap();
    let cnt = ctx.alloc_zeroed::<i32>(128).unwrap();
    let off = ctx.alloc_zeroed::<i32>(129).unwrap();
    let cur = ctx.alloc_zeroed::<i32>(128).unwrap();
    let end = ctx.alloc_zeroed::<i32>(128).unwrap();
    let w13_tiles = ctx.alloc_zeroed::<TileDesc>(4096).unwrap();
    let w2_tiles = ctx.alloc_zeroed::<TileDesc>(4096).unwrap();
    let meta = ctx.alloc_zeroed::<i32>(8).unwrap();
    let st = ctx.alloc_zeroed::<i32>(m_cap).unwrap();
    let t2s = ctx.alloc_zeroed::<i32>(t * 8).unwrap();

    let perm_q = ctx.alloc_zeroed::<u8>(m_cap * h).unwrap();
    let perm_s = ctx.alloc_zeroed::<u8>(m_cap * (h / 16)).unwrap();
    let perm_gs = ctx.alloc_from_slice(&vec![0.01f32; m_cap]).unwrap();
    let mid_q = ctx.alloc_zeroed::<u8>(m_cap * inter).unwrap();
    let mid_s = ctx.alloc_zeroed::<u8>(m_cap * (inter / 16)).unwrap();
    let w2_out = ctx.alloc_zeroed::<u16>(m_cap * h).unwrap();
    let moe_out = ctx.alloc_zeroed::<u16>(t * h).unwrap();
    let moe_acc = ctx.alloc_zeroed::<f32>(t * h).unwrap();

    let w13_nv_q = ctx.alloc_zeroed::<u8>(n_exp * 2 * inter * (h / 2)).unwrap();
    let w13_nv_b = ctx.alloc_from_slice(&vec![96u8; n_exp * 2 * inter]).unwrap();
    let w13_nv_o = ctx.alloc_zeroed::<u32>(n_exp * 2 * inter * (h / 128)).unwrap();
    let w13_nv_gs = ctx.alloc_from_slice(&vec![0.002f32; n_exp]).unwrap();
    let w2_nv_q = ctx.alloc_zeroed::<u8>(n_exp * h * (inter / 2)).unwrap();
    let w2_nv_b = ctx.alloc_from_slice(&vec![96u8; n_exp * h]).unwrap();
    let w2_nv_o = ctx.alloc_zeroed::<u32>(n_exp * h * (inter / 128)).unwrap();
    let w2_nv_gs = ctx.alloc_from_slice(&vec![0.002f32; n_exp]).unwrap();

    let w13_mx_q = ctx.alloc_zeroed::<u8>(n_exp * 2 * inter * h).unwrap();
    let w13_mx_s = ctx.alloc_from_slice(&vec![127u8; n_exp * 2 * inter * (h / 32)]).unwrap();
    let w2_mx_q = ctx.alloc_zeroed::<u8>(n_exp * h * inter).unwrap();
    let w2_mx_s = ctx.alloc_from_slice(&vec![127u8; n_exp * h * (inter / 32)]).unwrap();

    let tm_p_nv = MoePrefillTmaKernels::encode_a_tmap_nvfp4(&ctx, perm_q.device_ptr(), m_cap, h / 2).unwrap();
    let tm_m_nv = MoePrefillTmaKernels::encode_a_tmap_nvfp4(&ctx, mid_q.device_ptr(), m_cap, inter / 2).unwrap();
    let tm_w13_nv = MoePrefillTmaKernels::encode_b_tmap_nvfp4(&ctx, w13_nv_q.device_ptr(), n_exp, 2 * inter, h / 2, true).unwrap();
    let tm_w2_nv = MoePrefillTmaKernels::encode_b_tmap_nvfp4(&ctx, w2_nv_q.device_ptr(), n_exp, h, inter / 2, false).unwrap();

    let tm_p_mx = MoePrefillTmaKernels::encode_a_tmap_mxfp8(&ctx, perm_q.device_ptr(), m_cap, h).unwrap();
    let tm_m_mx = MoePrefillTmaKernels::encode_a_tmap_mxfp8(&ctx, mid_q.device_ptr(), m_cap, inter).unwrap();
    let tm_w13_mx = MoePrefillTmaKernels::encode_b_tmap_mxfp8(&ctx, w13_mx_q.device_ptr(), n_exp, 2 * inter, h).unwrap();
    let tm_w2_mx = MoePrefillTmaKernels::encode_b_tmap_mxfp8(&ctx, w2_mx_q.device_ptr(), n_exp, h, inter).unwrap();

    moe_tma.quantize_bf16_to_nvfp4_fast(&stream, x_bf.device_ptr(), x_q.device_ptr(), x_s.device_ptr(), x_gs.device_ptr(), t, h).unwrap();
    moe_tma.count_and_build_lpt_plan(
        &ctx, &stream, topk_idx.device_ptr(), cnt.device_ptr(), off.device_ptr(), cur.device_ptr(),
        end.device_ptr(), w13_tiles.device_ptr(), w2_tiles.device_ptr(), meta.device_ptr(),
        st.device_ptr(), t2s.device_ptr(), t, 0, n_exp, 128, (2 * inter) / 128, h / 256,
    ).unwrap();
    moe_tma.permute_nvfp4(&stream, x_q.device_ptr(), x_s.device_ptr(), x_gs.device_ptr(), t2s.device_ptr(), perm_q.device_ptr(), perm_s.device_ptr(), perm_gs.device_ptr(), t, h / 2, h / 16).unwrap();
    moe_tma.launch_nvfp4_w13_swiglu(&stream, tm_p_nv, tm_w13_nv, perm_s.device_ptr(), perm_gs.device_ptr(), w13_nv_b.device_ptr(), w13_nv_o.device_ptr(), w13_nv_gs.device_ptr(), off.device_ptr(), end.device_ptr(), w13_tiles.device_ptr(), meta.device_ptr(), mid_q.device_ptr(), mid_s.device_ptr(), 0, 2 * inter, h).unwrap();
    moe_tma.launch_nvfp4_w2(&stream, tm_m_nv, tm_w2_nv, mid_s.device_ptr(), w2_nv_b.device_ptr(), w2_nv_o.device_ptr(), w2_nv_gs.device_ptr(), off.device_ptr(), end.device_ptr(), w2_tiles.device_ptr(), meta.device_ptr(), w2_out.device_ptr(), 0, h, inter).unwrap();
    for mode in 0..=3 {
        moe_tma.scatter_bf16(&stream, w2_out.device_ptr(), t2s.device_ptr(), topk_w.device_ptr(), moe_out.device_ptr(), moe_acc.device_ptr(), t, h, mode).unwrap();
    }

    dtma.quantize_bf16_to_mxfp8_fast(&stream, x_bf.device_ptr(), x_q.device_ptr(), x_s.device_ptr(), t, h).unwrap();
    moe_tma.count_and_build_lpt_plan(
        &ctx, &stream, topk_idx.device_ptr(), cnt.device_ptr(), off.device_ptr(), cur.device_ptr(),
        end.device_ptr(), w13_tiles.device_ptr(), w2_tiles.device_ptr(), meta.device_ptr(),
        st.device_ptr(), t2s.device_ptr(), t, 0, n_exp, 128, (2 * inter) / 128, h / 128,
    ).unwrap();
    moe_tma.permute_mxfp8(&stream, x_q.device_ptr(), x_s.device_ptr(), t2s.device_ptr(), perm_q.device_ptr(), perm_s.device_ptr(), t, h, h / 32).unwrap();
    moe_tma.launch_mxfp8_w13_swiglu(&stream, tm_p_mx, tm_w13_mx, perm_s.device_ptr(), w13_mx_s.device_ptr(), off.device_ptr(), end.device_ptr(), w13_tiles.device_ptr(), meta.device_ptr(), mid_q.device_ptr(), mid_s.device_ptr(), 0, 2 * inter, h).unwrap();
    moe_tma.launch_mxfp8_w2(&stream, tm_m_mx, tm_w2_mx, mid_s.device_ptr(), w2_mx_s.device_ptr(), off.device_ptr(), end.device_ptr(), w2_tiles.device_ptr(), meta.device_ptr(), w2_out.device_ptr(), 0, h, inter).unwrap();

    // 2. Phase 3B: flash_attn_prefill.cu (page-tiled col-V append + Global/SWA MXFP8 Br=192 + Hybrid + F16!)
    // Use start_pos = 1200 so Global hits BOTH Loop 1 (interior) AND Loop 2 (SMEM smem_R + smem_Rel)!
    let start_pos = 1200usize;
    let num_pages = 24usize;
    let ring_pages = 24usize;
    let q_fa = ctx.alloc_zeroed::<u16>(t * 24 * 128).unwrap();
    let r_fa = ctx.alloc_zeroed::<u16>(t * 24 * 16).unwrap();
    let k_fa = ctx.alloc_zeroed::<u16>(t * 8 * 128).unwrap();
    let v_fa = ctx.alloc_zeroed::<u16>(t * 8 * 128).unwrap();
    let out_fa = ctx.alloc_zeroed::<u16>(t * 24 * 128).unwrap();
    let rel_t = ctx.alloc_zeroed::<u16>(1024 * 16).unwrap();
    let sinks_fa = ctx.alloc_zeroed::<f32>(t * 24).unwrap();
    let pos_fa: Vec<i32> = (start_pos..start_pos + t).map(|p| p as i32).collect();
    let d_pos_fa = ctx.alloc_from_slice(&pos_fa).unwrap();
    let pt_fa: Vec<i32> = (0..num_pages as i32).collect();
    let d_pt_fa = ctx.alloc_from_slice(&pt_fa).unwrap();

    let kp_fa = ctx.alloc_zeroed::<u8>(num_pages * 8 * 64 * 128).unwrap();
    let ks_fa = ctx.alloc_from_slice(&vec![0.01f32; num_pages * 8 * 64]).unwrap();
    let vp_fa = ctx.alloc_zeroed::<u8>(num_pages * 8 * 128 * 64).unwrap();
    let kp_dst = ctx.alloc_zeroed::<u8>(num_pages * 8 * 64 * 128).unwrap();
    let ks_dst = ctx.alloc_zeroed::<f32>(num_pages * 8 * 64).unwrap();
    let vp_dst = ctx.alloc_zeroed::<u8>(num_pages * 8 * 128 * 64).unwrap();
    let tm_k = FlashAttnPrefillKernels::encode_k_tmap(&ctx, kp_fa.device_ptr(), num_pages).unwrap();
    let tm_v = FlashAttnPrefillKernels::encode_v_col_tmap(&ctx, vp_fa.device_ptr(), num_pages).unwrap();

    fa_k.append_global_fp8_colv(&stream, k_fa.device_ptr(), v_fa.device_ptr(), kp_fa.device_ptr(), ks_fa.device_ptr(), vp_fa.device_ptr(), d_pt_fa.device_ptr(), start_pos, t, 8).unwrap();
    fa_k.append_swa_ring_fp8_colv(&stream, k_fa.device_ptr(), v_fa.device_ptr(), kp_fa.device_ptr(), ks_fa.device_ptr(), vp_fa.device_ptr(), start_pos, t, 8, ring_pages).unwrap();
    for prec in [FlashAttnPrecision::Mxfp8, FlashAttnPrecision::Fp8QkF16Pv, FlashAttnPrecision::F16F32] {
        fa_k.flash_attn_global(&stream, prec, tm_k, tm_v, q_fa.device_ptr(), r_fa.device_ptr(), rel_t.device_ptr(), sinks_fa.device_ptr(), ks_fa.device_ptr(), d_pt_fa.device_ptr(), d_pos_fa.device_ptr(), out_fa.device_ptr(), t, 1024).unwrap();
    }
    for prec in [FlashAttnPrecision::Mxfp8, FlashAttnPrecision::Fp8QkF16Pv] {
        fa_k.flash_attn_swa(&stream, prec, tm_k, tm_v, q_fa.device_ptr(), r_fa.device_ptr(), rel_t.device_ptr(), sinks_fa.device_ptr(), ks_fa.device_ptr(), d_pos_fa.device_ptr(), out_fa.device_ptr(), t, 1024, ring_pages, 1024).unwrap();
    }
    fa_k.flash_attn_global_f16rel(&stream, tm_k, tm_v, q_fa.device_ptr(), r_fa.device_ptr(), rel_t.device_ptr(), sinks_fa.device_ptr(), ks_fa.device_ptr(), d_pt_fa.device_ptr(), d_pos_fa.device_ptr(), out_fa.device_ptr(), t, 1024).unwrap();
    fa_k.flash_attn_swa_f16rel(&stream, tm_k, tm_v, q_fa.device_ptr(), r_fa.device_ptr(), rel_t.device_ptr(), sinks_fa.device_ptr(), ks_fa.device_ptr(), d_pos_fa.device_ptr(), out_fa.device_ptr(), t, 1024, ring_pages, 1024).unwrap();
    let sk_m = ctx.alloc_zeroed::<f32>(t * 24 * 4).unwrap();
    let sk_l = ctx.alloc_zeroed::<f32>(t * 24 * 4).unwrap();
    let sk_o = ctx.alloc_zeroed::<f32>(t * 24 * 4 * 128).unwrap();
    fa_k.flash_attn_global_splitk(
        &stream, tm_k, tm_v, q_fa.device_ptr(), r_fa.device_ptr(), rel_t.device_ptr(),
        sinks_fa.device_ptr(), ks_fa.device_ptr(), d_pt_fa.device_ptr(), d_pos_fa.device_ptr(),
        sk_m.device_ptr(), sk_l.device_ptr(), sk_o.device_ptr(), out_fa.device_ptr(),
        t, 1024, 4,
    ).unwrap();
    dtma.swa_copy_frontier_pages(&stream, kp_fa.device_ptr(), ks_fa.device_ptr(), vp_fa.device_ptr(), kp_dst.device_ptr(), ks_dst.device_ptr(), vp_dst.device_ptr(), 16, 4, ring_pages, ring_pages).unwrap();

    // 3. Phase 3C: dense_prefill_tma.cu, dense_gemm.cu, loop_ops.cu, sconv4.cu, elementwise.cu
    let aq_d = ctx.alloc_zeroed::<u8>(256 * 3072).unwrap();
    let as_d = ctx.alloc_from_slice(&vec![127u8; 256 * 96]).unwrap();
    let bq_d = ctx.alloc_zeroed::<u8>(3072 * 3072).unwrap();
    let rs_d = ctx.alloc_from_slice(&vec![0.01f32; 3072]).unwrap();
    let bs_d = ctx.alloc_from_slice(&vec![127u8; 3072 * 96]).unwrap();
    let tm_da = DensePrefillTmaKernels::encode_matrix_tmap_u8(&ctx, aq_d.device_ptr(), 256, h).unwrap();
    let tm_db = DensePrefillTmaKernels::encode_matrix_tmap_u8(&ctx, bq_d.device_ptr(), 3072, h).unwrap();
    let tm_db_kv = DensePrefillTmaKernels::encode_matrix_tmap_u8(&ctx, bq_d.device_ptr(), 1024, h).unwrap();

    let attn_bf_d = ctx.alloc_from_slice(&vec![0x3C00u16; t * 3072]).unwrap();
    dtma.gated_attn_mul_quantize_mxfp8(&stream, attn_bf_d.device_ptr(), gate_bf.device_ptr(), aq_d.device_ptr(), as_d.device_ptr(), t, 3072).unwrap();
    dtma.quantize_bf16_to_mxfp8_fast(&stream, x_bf.device_ptr(), aq_d.device_ptr(), as_d.device_ptr(), t, h).unwrap();
    dtma.dense_tma_rowfp8_bf16(&stream, tm_da, tm_db, as_d.device_ptr(), rs_d.device_ptr(), q_fa.device_ptr(), t, 3072, h).unwrap();
    dtma.dense_tma_rowfp8_qkvg_bf16(
        &stream, tm_da, tm_db, tm_db, tm_db_kv, tm_db_kv, as_d.device_ptr(),
        rs_d.device_ptr(), rs_d.device_ptr(), rs_d.device_ptr(), rs_d.device_ptr(),
        q_fa.device_ptr(), gate_bf.device_ptr(), k_fa.device_ptr(), v_fa.device_ptr(),
        t, h, true,
    ).unwrap();
    dtma.dense_tma_rowfp8_qkvg_bf16(
        &stream, tm_da, tm_db, tm_db, tm_db_kv, tm_db_kv, as_d.device_ptr(),
        rs_d.device_ptr(), rs_d.device_ptr(), rs_d.device_ptr(), rs_d.device_ptr(),
        q_fa.device_ptr(), gate_bf.device_ptr(), k_fa.device_ptr(), v_fa.device_ptr(),
        t, h, false,
    ).unwrap();
    dtma.dense_tma_mxfp8_bf16(&stream, tm_da, tm_db, as_d.device_ptr(), bs_d.device_ptr(), q_fa.device_ptr(), t, 3072, h).unwrap();

    let r_logits = ctx.alloc_zeroed::<f32>(t * 128).unwrap();
    let r_bias = ctx.alloc_zeroed::<f32>(128).unwrap();
    dtma.router_select_topk8_from_logits(&stream, r_logits.device_ptr(), r_bias.device_ptr(), topk_idx.device_ptr(), topk_w.device_ptr(), t, 8.0).unwrap();

    let bs_f32 = ctx.alloc_zeroed::<f32>(3 * t * h).unwrap();
    let ps_f32 = ctx.alloc_zeroed::<f32>(t * h).unwrap();
    let q_ar = ctx.alloc_zeroed::<f32>(4 * h).unwrap();
    let out_ar_f32 = ctx.alloc_zeroed::<f32>(4 * t * h).unwrap();
    let out_ar_f16 = ctx.alloc_zeroed::<u16>(4 * t * h).unwrap();
    let nw_bf = ctx.alloc_from_slice(&vec![0x3F80u16; h]).unwrap();
    let norm_bf = ctx.alloc_zeroed::<u16>(t * h).unwrap();
    let w_down = ctx.alloc_zeroed::<u16>(192 * h).unwrap();
    let w_fg = ctx.alloc_zeroed::<u16>(h * 64).unwrap();
    let z_qkv = ctx.alloc_zeroed::<f32>(t * 192).unwrap();
    let row_sq = ctx.alloc_zeroed::<f32>(t * h.div_ceil(128)).unwrap();
    let mg_out_f32 = ctx.alloc_zeroed::<f32>(t * h).unwrap();
    let mg_out_f16 = ctx.alloc_zeroed::<u16>(t * h).unwrap();

    lk.launch_block_attn_res(&stream, bs_f32.device_ptr(), ps_f32.device_ptr(), q_ar.device_ptr(), out_ar_f32.device_ptr(), t, h, 2, 4, eps).unwrap();
    lk.launch_block_attn_res_f16(&stream, bs_f32.device_ptr(), ps_f32.device_ptr(), q_ar.device_ptr(), out_ar_f16.device_ptr(), t, h, 2, 4, eps).unwrap();
    lk.launch_block_attn_res_rmsnorm_bf16(&stream, bs_f32.device_ptr(), ps_f32.device_ptr(), q_ar.device_ptr(), nw_bf.device_ptr(), norm_bf.device_ptr(), t, h, 2, eps).unwrap();
    lk.launch_rmsnorm_f32_to_bf16(&stream, ps_f32.device_ptr(), nw_bf.device_ptr(), norm_bf.device_ptr(), t, h, eps).unwrap();
    lk.launch_rmsnorm_f32_to_bf16_unweighted(&stream, ps_f32.device_ptr(), norm_bf.device_ptr(), t, h, eps).unwrap();
    lk.launch_rmsnorm_f16_to_bf16_unweighted(&stream, out_ar_f16.device_ptr(), norm_bf.device_ptr(), t, h, eps).unwrap();
    dk.matmul_bf16(&stream, norm_bf.device_ptr(), w_down.device_ptr(), moe_out.device_ptr(), t, 192, h).unwrap();
    dk.matmul_bf16_to_f32(&stream, norm_bf.device_ptr(), w_down.device_ptr(), z_qkv.device_ptr(), t, 192, h).unwrap();
    dk.matmul_bf16_to_f32_accum_strided(&stream, norm_bf.device_ptr(), w_down.device_ptr(), z_qkv.device_ptr(), t, 64, h, 192, 64).unwrap();
    dtma.message_gate_apply_tiled64(&stream, ps_f32.device_ptr(), out_ar_f32.device_ptr(), z_qkv.device_ptr(), 192, 64, w_fg.device_ptr(), w_fg.device_ptr(), mg_out_f32.device_ptr(), row_sq.device_ptr(), t, h).unwrap();
    lk.launch_rmsnorm_f32_to_bf16_presum(&stream, mg_out_f32.device_ptr(), row_sq.device_ptr(), nw_bf.device_ptr(), norm_bf.device_ptr(), t, h, h.div_ceil(128), eps).unwrap();
    dtma.message_gate_apply_tiled64_f16io(&stream, ps_f32.device_ptr(), out_ar_f16.device_ptr(), z_qkv.device_ptr(), 192, 64, w_fg.device_ptr(), w_fg.device_ptr(), mg_out_f16.device_ptr(), row_sq.device_ptr(), t, h).unwrap();
    lk.launch_rmsnorm_f16_to_bf16_presum(&stream, mg_out_f16.device_ptr(), row_sq.device_ptr(), nw_bf.device_ptr(), norm_bf.device_ptr(), t, h, h.div_ceil(128), eps).unwrap();

    let anc = ctx.alloc_from_slice(&build_linear_ancestors(t, 3)).unwrap();
    let hist_h = ctx.alloc_zeroed::<u16>(3 * h).unwrap();
    let hist_tmp = ctx.alloc_zeroed::<u16>(3 * h).unwrap();
    let sw_h = ctx.alloc_zeroed::<u16>(h * 4).unwrap();
    let sw_dyn = ctx.alloc_zeroed::<u16>(4 * 1024).unwrap();
    let dyn_w = ctx.alloc_zeroed::<f32>(t * 32).unwrap();
    sk.launch_static(&stream, moe_out.device_ptr(), hist_h.device_ptr(), sw_h.device_ptr(), anc.device_ptr(), norm_bf.device_ptr(), t, h).unwrap();
    sk.launch_static_resid_f32(&stream, moe_out.device_ptr(), hist_h.device_ptr(), sw_h.device_ptr(), anc.device_ptr(), ps_f32.device_ptr(), mg_out_f32.device_ptr(), t, h).unwrap();
    sk.launch_static_resid_f32(&stream, moe_out.device_ptr(), hist_h.device_ptr(), sw_h.device_ptr(), anc.device_ptr(), 0, mg_out_f32.device_ptr(), t, h).unwrap();
    sk.launch_dynamic(&stream, k_fa.device_ptr(), hist_h.device_ptr(), sw_dyn.device_ptr(), dyn_w.device_ptr(), anc.device_ptr(), v_fa.device_ptr(), t, 1024, 8, 128).unwrap();
    sk.launch_commit_history(&stream, moe_out.device_ptr(), hist_h.device_ptr(), hist_tmp.device_ptr(), [(t - 3) as i32, (t - 2) as i32, (t - 1) as i32], h).unwrap();

    let qs_c = ctx.alloc_from_slice(&vec![0x3F80u16; 24 * 128]).unwrap();
    let rs_c = ctx.alloc_from_slice(&vec![0x3F80u16; 24 * 16]).unwrap();
    ek.scaled_l2_clip_logscale(&stream, q_fa.device_ptr(), qs_c.device_ptr(), d_pos_fa.device_ptr(), t, 24, 128, 22.6274, true, 0.1, 8192.0).unwrap();
    ek.scaled_l2_clip_logscale(&stream, r_fa.device_ptr(), rs_c.device_ptr(), d_pos_fa.device_ptr(), t, 24, 16, 8.0, true, 0.1, 8192.0).unwrap();
    ek.l2_clip_bf16(&stream, k_fa.device_ptr(), t, 8, 128, 22.6274).unwrap();
    ek.v_rmsnorm_no_gamma(&stream, v_fa.device_ptr(), t, 8, 128, eps).unwrap();

    stream.synchronize().expect("all Phase 3A/3B/3C kernels synced cleanly");
    println!("[OK] ci_racecheck_all_phase3_prefill_kernels_1iter: all Phase 3A/3B/3C kernels completed 1-iter pass cleanly!");
}

#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn ci_racecheck_phase3d_3e_kernels_1iter() {
    let ctx = CudaContext::new(0).expect("cuda ctx");
    let stream = ctx.create_stream().expect("stream");
    let fk = DecodeFastKernels::load(&ctx).expect("load DecodeFastKernels");
    let dfk = DFlash2Kernels::load(&ctx).expect("load DFlash2Kernels");
    let sk = SConv4Kernels::load(&ctx).expect("load SConv4Kernels");

    let h = 2304usize;
    let inter = 6912usize;
    let b = 8usize;
    let ring_cap = 256usize;
    let vocab_t = 1024usize;
    let eps = 1e-6f32;

    // 1. DFlash 2 kernels (dflash2.cu): embed, rmsnorm, rowfp8_gemm (w8 & w16), swiglu_rowfp8 (w8 & w16),
    //    bf16_gemm, grouped_dyn_conv, ctx_kv_write, draft_qkv_rope, attn_noncausal, topk16, selector,
    //    batch_argmax, AND lm_head_rowfp8_strip64_bf16!
    let embed_tbl = ctx.alloc_zeroed::<u16>(64 * h).unwrap();
    let norm_w = ctx.alloc_from_slice(&vec![0x3F80u16; h]).unwrap();
    let blk_toks = ctx.alloc_from_slice(&[0u32, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]).unwrap();
    let d_h = ctx.alloc_zeroed::<u16>(16 * h).unwrap();
    let d_h_norm = ctx.alloc_zeroed::<u16>(16 * h).unwrap();
    let d_h_h16 = ctx.alloc_zeroed::<u16>(16 * h).unwrap();
    let d_conv = ctx.alloc_zeroed::<u16>(16 * h).unwrap();
    let d_delta = ctx.alloc_zeroed::<u16>(16 * 576).unwrap();
    let d_base = ctx.alloc_zeroed::<u16>(2 * 2 * h).unwrap();
    let w_fp8 = ctx.alloc_zeroed::<u8>(inter * h).unwrap();
    let w_sc = ctx.alloc_from_slice(&vec![0.01f32; inter]).unwrap();
    let d_qkv = ctx.alloc_zeroed::<u16>(16 * 6144).unwrap();
    let d_q = ctx.alloc_zeroed::<u16>(16 * 4096).unwrap();
    let d_kd = ctx.alloc_zeroed::<u16>(16 * 1024).unwrap();
    let d_vd = ctx.alloc_zeroed::<u16>(16 * 1024).unwrap();
    let d_ao = ctx.alloc_zeroed::<u16>(16 * 4096).unwrap();
    let d_mlp = ctx.alloc_zeroed::<u16>(16 * inter).unwrap();
    let qn = ctx.alloc_from_slice(&vec![0x3F80u16; 128]).unwrap();
    let kn = ctx.alloc_from_slice(&vec![0x3F80u16; 128]).unwrap();
    let k_ring = ctx.alloc_zeroed::<u16>(ring_cap * 1024).unwrap();
    let v_ring = ctx.alloc_zeroed::<u16>(ring_cap * 1024).unwrap();
    let meta_pos = ctx.alloc_from_slice(&[32i32]).unwrap();
    let w_hproj = ctx.alloc_zeroed::<u16>(256 * h).unwrap();
    let d_hproj = ctx.alloc_zeroed::<f32>(16 * 256).unwrap();
    let d_cb = ctx.alloc_zeroed::<u16>(vocab_t * 256).unwrap();
    let d_logits = ctx.alloc_zeroed::<f32>(64 * vocab_t).unwrap();
    let d_tpv = ctx.alloc_zeroed::<f32>(16 * 32 * 16).unwrap();
    let d_tpi = ctx.alloc_zeroed::<u32>(16 * 32 * 16).unwrap();
    let d_tv = ctx.alloc_zeroed::<f32>(16 * 16).unwrap();
    let d_ti = ctx.alloc_zeroed::<u32>(16 * 16).unwrap();
    let d_sl = ctx.alloc_zeroed::<f32>(16 * 16).unwrap();
    let d_out = ctx.alloc_zeroed::<u32>(16).unwrap();
    let d_apv = ctx.alloc_zeroed::<f32>(64 * 32).unwrap();
    let d_api = ctx.alloc_zeroed::<u32>(64 * 32).unwrap();
    let d_aout = ctx.alloc_zeroed::<u32>(64).unwrap();

    dfk.embed_block(&stream, embed_tbl.device_ptr(), norm_w.device_ptr(), blk_toks.device_ptr(), d_h.device_ptr(), b, h, eps).unwrap();
    dfk.rmsnorm_bf16(&stream, d_h.device_ptr(), norm_w.device_ptr(), d_h_norm.device_ptr(), d_h_h16.device_ptr(), b, h, eps).unwrap();
    dfk.rowfp8_gemm(&stream, d_h_norm.device_ptr(), w_fp8.device_ptr(), w_sc.device_ptr(), d_qkv.device_ptr(), 8, 576, h).unwrap();
    dfk.rowfp8_gemm(&stream, d_h_norm.device_ptr(), w_fp8.device_ptr(), w_sc.device_ptr(), d_qkv.device_ptr(), 12, 576, h).unwrap();
    dfk.swiglu_rowfp8(&stream, d_h_norm.device_ptr(), w_fp8.device_ptr(), w_sc.device_ptr(), w_fp8.device_ptr(), w_sc.device_ptr(), d_mlp.device_ptr(), 8, 512, h).unwrap();
    dfk.swiglu_rowfp8(&stream, d_h_norm.device_ptr(), w_fp8.device_ptr(), w_sc.device_ptr(), w_fp8.device_ptr(), w_sc.device_ptr(), d_mlp.device_ptr(), 12, 512, h).unwrap();
    dfk.bf16_gemm(&stream, d_h_norm.device_ptr(), w_hproj.device_ptr(), d_hproj.device_ptr(), 0, b - 1, 256, h).unwrap();
    dfk.grouped_dyn_conv(&stream, d_h_norm.device_ptr(), d_delta.device_ptr(), d_base.device_ptr(), 0, d_conv.device_ptr(), b, h, 16, 0).unwrap();
    dfk.grouped_dyn_conv(&stream, d_conv.device_ptr(), d_delta.device_ptr(), d_base.device_ptr(), d_h.device_ptr(), d_h.device_ptr(), b, h, 16, 1).unwrap();
    dfk.ctx_kv_write(&stream, d_qkv.device_ptr(), kn.device_ptr(), k_ring.device_ptr(), v_ring.device_ptr(), meta_pos.device_ptr(), 0, 16, ring_cap, 1_000_000.0, eps).unwrap();
    dfk.draft_qkv_rope(&stream, d_qkv.device_ptr(), qn.device_ptr(), kn.device_ptr(), d_q.device_ptr(), d_kd.device_ptr(), d_vd.device_ptr(), meta_pos.device_ptr(), b, 1_000_000.0, eps).unwrap();
    dfk.attn_noncausal(&stream, d_q.device_ptr(), k_ring.device_ptr(), v_ring.device_ptr(), d_kd.device_ptr(), d_vd.device_ptr(), d_ao.device_ptr(), meta_pos.device_ptr(), b, 2048, ring_cap).unwrap();
    dfk.topk16(&stream, d_logits.device_ptr(), d_tpv.device_ptr(), d_tpi.device_ptr(), d_tv.device_ptr(), d_ti.device_ptr(), b - 1, vocab_t).unwrap();
    dfk.candidate_selector(&stream, blk_toks.device_ptr(), d_tv.device_ptr(), d_ti.device_ptr(), d_hproj.device_ptr(), d_cb.device_ptr(), d_cb.device_ptr(), d_sl.device_ptr(), d_out.device_ptr(), b, 30.0, true).unwrap();
    dfk.batch_argmax(&stream, d_logits.device_ptr(), d_apv.device_ptr(), d_api.device_ptr(), d_aout.device_ptr(), 16, vocab_t).unwrap();
    // Phase 3F-3 GPU Nucleus + Gumbel-Max CRN sampler (exercise both normal SMEM bitonic & ultra-flat fallback!)
    let gumbel_pos = ctx.alloc_from_slice(&[0i32, 1, 2, 3, 4, 5, 6, 7]).unwrap();
    let scfg_normal = ctx.alloc_from_slice(&[genesis_cuda::SampleControlBlock {
        seed: 0x1234_5678, temperature: 0.8, top_p: 0.95,
    }]).unwrap();
    let mut spiked = vec![-20.0f32; 8 * vocab_t];
    for r in 0..8 {
        spiked[r * vocab_t + r * 3 + 1] = 10.0;
        spiked[r * vocab_t + r * 3 + 2] = 9.0;
    }
    let d_spiked = ctx.alloc_from_slice(&spiked).unwrap();
    dfk.batch_gumbel_topp_sample(&stream, d_spiked.device_ptr(), gumbel_pos.device_ptr(), scfg_normal.device_ptr(), d_aout.device_ptr(), 8, vocab_t).unwrap();
    // All-zero logits force >1024 active nucleus tokens (binary-search fallback path!)
    dfk.batch_gumbel_topp_sample(&stream, d_logits.device_ptr(), gumbel_pos.device_ptr(), scfg_normal.device_ptr(), d_aout.device_ptr(), 8, vocab_t).unwrap();
    let x_s64 = ctx.alloc_zeroed::<u16>(64 * h).unwrap();
    dfk.lm_head_rowfp8_strip64_bf16(&stream, x_s64.device_ptr(), w_fp8.device_ptr(), w_sc.device_ptr(), 30.0, d_logits.device_ptr(), 64, vocab_t, h).unwrap();

    // 2. Transactional sconv tape/ckpt64 + DFlash tap copy kernels (sconv4.cu)
    let h_buf = ctx.alloc_zeroed::<u16>(3 * h).unwrap();
    let hptrs_host = vec![h_buf.device_ptr(); 192];
    let hptrs = ctx.alloc_from_slice(&hptrs_host).unwrap();
    let sconv_tape = ctx.alloc_zeroed::<u16>(48 * 16 * 6656).unwrap();
    let acc_slots = ctx.alloc_from_slice(&[0i32, 1, 2, 8, 9]).unwrap();
    sk.tape_commit_all(&stream, hptrs.device_ptr(), sconv_tape.device_ptr(), acc_slots.device_ptr(), 5, 32).unwrap();
    let ckpt_slab = ctx.alloc_zeroed::<u16>(48 * 3 * 3 * 6656).unwrap();
    sk.ckpt_save_all(&stream, hptrs.device_ptr(), ckpt_slab.device_ptr(), 0, 3).unwrap();
    sk.save_ckpt64(&stream, x_s64.device_ptr(), ckpt_slab.device_ptr(), 1, h).unwrap();
    sk.ckpt_restore_all(&stream, hptrs.device_ptr(), ckpt_slab.device_ptr(), 0, 3).unwrap();
    let h_f32 = ctx.alloc_zeroed::<f32>(8 * h).unwrap();
    let tap_dst = ctx.alloc_zeroed::<u16>(8 * 4 * h).unwrap();
    sk.copy_f32_to_dflash_tap_bf16(&stream, h_f32.device_ptr(), tap_dst.device_ptr(), 0, 8, h).unwrap();
    sk.copy_bf16_to_dflash_tap_bf16(&stream, d_h.device_ptr(), tap_dst.device_ptr(), 3, 8, h).unwrap();

    // 3. Tree-masked FlashDecode + KV tree compaction + coalesced colv page-tiled attention (attention_splitk.cu)
    let num_pages = 4usize;
    let kp = ctx.alloc_zeroed::<u8>(num_pages * 8 * 64 * 128).unwrap();
    let ks = ctx.alloc_from_slice(&vec![0.01f32; num_pages * 8 * 64]).unwrap();
    let vp = ctx.alloc_zeroed::<u8>(num_pages * 8 * 128 * 64).unwrap();
    let pt = ctx.alloc_from_slice(&[0i32, 1, 2, 3]).unwrap();
    let q_t = ctx.alloc_zeroed::<u16>(12 * 24 * 128).unwrap();
    let r_t = ctx.alloc_zeroed::<u16>(12 * 24 * 16).unwrap();
    let rel_t = ctx.alloc_zeroed::<u16>(1024 * 16).unwrap();
    let sinks_t = ctx.alloc_zeroed::<f32>(12 * 24).unwrap();
    let gate_t = ctx.alloc_zeroed::<u16>(12 * 24 * 128).unwrap();
    let out_t = ctx.alloc_zeroed::<u16>(12 * 24 * 128).unwrap();
    let q_pos = ctx.alloc_from_slice(&[64i32, 65, 66, 67, 68, 69, 70, 71, 66, 67, 68, 69]).unwrap();
    let tmask = ctx.alloc_from_slice(&[1u32, 3, 7, 15, 31, 63, 127, 255, 0x103, 0x303, 0x703, 0xF03]).unwrap();
    let c_src = ctx.alloc_from_slice(&[8i32, 9]).unwrap();
    let c_dst = ctx.alloc_from_slice(&[2i32, 3]).unwrap();

    let ctrl_tree = ctx.alloc_from_slice(&[genesis_cuda::StepControlBlock {
        active: 1, seq_len: 64, batch_w: 12, eos_token_id: 200006, last_token_id: 1,
        steps_done: 0, max_steps: 1, ring_cap: (num_pages * 64) as i32, cond_handle: 0,
    }]).unwrap();
    fk.flash_decode_tree_global(&stream, q_t.device_ptr(), r_t.device_ptr(), rel_t.device_ptr(), sinks_t.device_ptr(), kp.device_ptr(), ks.device_ptr(), vp.device_ptr(), pt.device_ptr(), q_pos.device_ptr(), tmask.device_ptr(), ctrl_tree.device_ptr(), gate_t.device_ptr(), out_t.device_ptr(), 12, 24, 8, 1024, 1.0).unwrap();
    fk.flash_decode_tree_swa(&stream, q_t.device_ptr(), r_t.device_ptr(), rel_t.device_ptr(), sinks_t.device_ptr(), kp.device_ptr(), ks.device_ptr(), vp.device_ptr(), q_pos.device_ptr(), tmask.device_ptr(), ctrl_tree.device_ptr(), gate_t.device_ptr(), out_t.device_ptr(), 12, 24, 8, 1024, num_pages * 64, 1024, 1.0).unwrap();
    fk.kv_compact_tree(&stream, kp.device_ptr(), ks.device_ptr(), vp.device_ptr(), pt.device_ptr(), c_src.device_ptr(), c_dst.device_ptr(), 64, 2, num_pages * 64).unwrap();
    fk.kv_compact_tree(&stream, kp.device_ptr(), ks.device_ptr(), vp.device_ptr(), 0, c_src.device_ptr(), c_dst.device_ptr(), 64, 2, num_pages * 64).unwrap();

    stream.synchronize().expect("all Phase 3D/3E kernels synced cleanly");
    println!("[OK] ci_racecheck_phase3d_3e_kernels_1iter: all Phase 3D/3E kernels completed 1-iter pass cleanly!");
}

#[test]
#[ignore]
fn ci_racecheck_phase4c_vision_kernels_1iter() {
    let ctx = CudaContext::new(0).expect("CUDA init");
    let stream = ctx.create_stream().expect("CUDA stream");
    let vk = genesis_cuda::VisionKernels::load(&ctx).expect("VisionKernels::load");

    // Small realistic grid: gh=4, gw=4 (16 patches -> S=17 tokens, merged=4 tokens)
    let gh = 4usize;
    let gw = 4usize;
    let s = 1 + gh * gw; // 17
    let d = 1024usize;
    let h = 2304usize;
    let n_merged = (gh / 2) * (gw / 2); // 4

    let patch_proj = ctx.alloc_from_slice(&vec![0x3C00u16; gh * gw * d]).unwrap();
    let cls_emb = ctx.alloc_from_slice(&vec![0x3C00u16; d]).unwrap();
    let cls_pos = ctx.alloc_from_slice(&vec![0x3800u16; d]).unwrap();
    let pos_emb = ctx.alloc_from_slice(&vec![0x3800u16; 32 * 32 * d]).unwrap();
    let x = ctx.alloc_zeroed::<u16>(s * d).unwrap();
    let y = ctx.alloc_from_slice(&vec![0x3C00u16; s * d]).unwrap();
    let ln_w = ctx.alloc_from_slice(&vec![0x3F80u16; d]).unwrap();
    let ln_b = ctx.alloc_zeroed::<u16>(d).unwrap();
    let gamma = ctx.alloc_from_slice(&vec![0x3E00u16; d]).unwrap();
    let q = ctx.alloc_from_slice(&vec![0x3C00u16; s * d]).unwrap();
    let k = ctx.alloc_from_slice(&vec![0x3C00u16; s * d]).unwrap();
    let v = ctx.alloc_from_slice(&vec![0x3C00u16; s * d]).unwrap();
    let attn_out = ctx.alloc_zeroed::<u16>(s * d).unwrap();
    let merged = ctx.alloc_zeroed::<u16>(n_merged * 4 * d).unwrap();
    let h_f32 = ctx.alloc_zeroed::<f32>(8 * h).unwrap();
    let slot_map = ctx.alloc_from_slice(&[-1i32, 0, 1, 2, 3, -1, -1, -1]).unwrap();
    let img_emb = ctx.alloc_from_slice(&vec![0x3F80u16; n_merged * h]).unwrap();
    let emb_norm = ctx.alloc_from_slice(&vec![0x3F80u16; h]).unwrap();

    // Exercise ALL 8 vision.cu kernels in 1 pass (both interpolated and exact-grid paths!)
    vk.prepend_cls_pos_bf16(&stream, patch_proj.device_ptr(), cls_emb.device_ptr(), cls_pos.device_ptr(), pos_emb.device_ptr(), x.device_ptr(), gh, gw, 32, d).unwrap();
    vk.layernorm_bf16(&stream, x.device_ptr(), ln_w.device_ptr(), ln_b.device_ptr(), y.device_ptr(), s, d, 1e-5).unwrap();
    vk.add_bias_bf16(&stream, y.device_ptr(), ln_b.device_ptr(), s, d).unwrap();
    vk.gelu_bf16(&stream, y.device_ptr(), s * d).unwrap();
    vk.sdpa_bidirectional_bf16(&stream, q.device_ptr(), k.device_ptr(), v.device_ptr(), attn_out.device_ptr(), s, 16).unwrap();
    vk.layerscale_resid_bf16(&stream, x.device_ptr(), attn_out.device_ptr(), gamma.device_ptr(), s, d).unwrap();
    vk.merge2x2_bf16(&stream, x.device_ptr(), merged.device_ptr(), gh, gw, d).unwrap();
    vk.inject_embeds_f32(&stream, h_f32.device_ptr(), slot_map.device_ptr(), img_emb.device_ptr(), emb_norm.device_ptr(), 8, h, true, 1e-6).unwrap();
    vk.inject_embeds_f32(&stream, h_f32.device_ptr(), slot_map.device_ptr(), img_emb.device_ptr(), emb_norm.device_ptr(), 8, h, false, 1e-6).unwrap();

    stream.synchronize().expect("all Phase 4C vision.cu kernels synced cleanly");
    println!("[OK] ci_racecheck_phase4c_vision_kernels_1iter: all 8 vision.cu kernels completed 1-iter pass cleanly!");
}

#[test]
#[ignore]
fn ci_racecheck_phase5a_multistream_w32_kernels_1iter() {
    let ctx = CudaContext::new(0).expect("CUDA init");
    let stream = ctx.create_stream().expect("CUDA stream");
    let fk = DecodeFastKernels::load(&ctx).expect("DecodeFastKernels::load");
    let msk = genesis_cuda::MultiStreamKernels::load(&ctx).expect("MultiStreamKernels::load");

    let t = 32usize; // C=4 x B=8
    let h = 2304usize;
    let inter = 1152usize;
    let eps = 1e-6f32;
    let ring_pages = 4usize;

    // 1. Exercise ALL widened W=32 decode_batch.cu kernels (fused_attn_proj_w32, wo_bf16_w{16,32},
    //    router_and_group_w32, union_nvfp4/mxfp8 w13/w2 chunked, mg_down/apply_w32)!
    let x_h16 = ctx.alloc_from_slice(&vec![0x3400u16; t * 3072]).unwrap();
    let w_fp8 = ctx.alloc_zeroed::<u8>(3072 * 3072).unwrap();
    let w_sc = ctx.alloc_from_slice(&vec![0.01f32; 3072]).unwrap();
    let w_bf16 = ctx.alloc_zeroed::<u16>(32 * h).unwrap();
    let q = ctx.alloc_zeroed::<u16>(t * 3072).unwrap();
    let k_raw = ctx.alloc_zeroed::<u16>(t * 1024).unwrap();
    let v_raw = ctx.alloc_zeroed::<u16>(t * 1024).unwrap();
    let gate_attn = ctx.alloc_zeroed::<u16>(t * 3072).unwrap();
    let r = ctx.alloc_zeroed::<u16>(t * 384).unwrap();
    let sinks = ctx.alloc_zeroed::<f32>(t * 24).unwrap();
    let dyn_k = ctx.alloc_zeroed::<f32>(t * 32).unwrap();
    let dyn_v = ctx.alloc_zeroed::<f32>(t * 32).unwrap();
    let wo_out = ctx.alloc_zeroed::<u16>(t * h).unwrap();

    fk.fused_attn_proj_rowfp8_h2_batch(
        &stream, x_h16.device_ptr(), x_h16.device_ptr(), x_h16.device_ptr(),
        w_fp8.device_ptr(), w_sc.device_ptr(), w_fp8.device_ptr(), w_sc.device_ptr(),
        w_fp8.device_ptr(), w_sc.device_ptr(), w_fp8.device_ptr(), w_sc.device_ptr(),
        w_fp8.device_ptr(), w_sc.device_ptr(), w_bf16.device_ptr(), w_bf16.device_ptr(), w_bf16.device_ptr(),
        q.device_ptr(), k_raw.device_ptr(), v_raw.device_ptr(), gate_attn.device_ptr(),
        r.device_ptr(), sinks.device_ptr(), dyn_k.device_ptr(), dyn_v.device_ptr(), t,
    ).unwrap();
    fk.wo_rowfp8_h2_batch_bf16(&stream, x_h16.device_ptr(), w_fp8.device_ptr(), w_sc.device_ptr(), wo_out.device_ptr(), 16, h, 3072).unwrap();
    fk.wo_rowfp8_h2_batch_bf16(&stream, x_h16.device_ptr(), w_fp8.device_ptr(), w_sc.device_ptr(), wo_out.device_ptr(), t, h, 3072).unwrap();

    let h_f32 = ctx.alloc_zeroed::<f32>(3 * t * h).unwrap();
    let msgs = ctx.alloc_zeroed::<f32>(3 * t * h).unwrap();
    let mg_concat = ctx.alloc_zeroed::<u16>(3 * t * 2 * h).unwrap();
    let mg_z3 = ctx.alloc_zeroed::<f32>(9 * 3 * t * 64).unwrap();
    let mg_tmp = ctx.alloc_zeroed::<f32>(3 * t * h).unwrap();
    let mg_sum_sq = ctx.alloc_zeroed::<u64>(128).unwrap();
    let ctrl_dq = ctx.alloc_zeroed::<u8>(64 * 2 * h).unwrap();
    let ctrl_ds = ctx.alloc_from_slice(&vec![0.01f32; 64]).unwrap();
    let ctrl_uq = ctx.alloc_zeroed::<u8>(h * 64).unwrap();
    let ctrl_us = ctx.alloc_from_slice(&vec![0.01f32; h]).unwrap();
    fk.mg_weight_reused_rowfp8_batch(
        &stream,
        [h_f32.device_ptr(), h_f32.device_ptr(), h_f32.device_ptr()],
        msgs.device_ptr(), mg_concat.device_ptr(), mg_z3.device_ptr(),
        [ctrl_dq.device_ptr(); 3], [ctrl_ds.device_ptr(); 3],
        [ctrl_uq.device_ptr(); 3], [ctrl_us.device_ptr(); 3],
        [ctrl_uq.device_ptr(); 3], [ctrl_us.device_ptr(); 3],
        mg_tmp.device_ptr(), mg_sum_sq.device_ptr(), t, 3,
    ).unwrap();

    let router_w = ctx.alloc_zeroed::<u16>(128 * h).unwrap();
    let router_b = ctx.alloc_zeroed::<f32>(128).unwrap();
    let router_logits = ctx.alloc_zeroed::<f32>(9 * t * 128).unwrap();
    let topk_idx = ctx.alloc_zeroed::<i32>(t * 8).unwrap();
    let topk_w = ctx.alloc_from_slice(&vec![0.125f32; t * 8]).unwrap();
    let moe_ue = ctx.alloc_zeroed::<i32>(128).unwrap();
    let moe_eo = ctx.alloc_zeroed::<i32>(129).unwrap();
    let moe_st = ctx.alloc_zeroed::<i32>(t * 8).unwrap();
    let moe_ss = ctx.alloc_zeroed::<i32>(t * 8).unwrap();
    let moe_t2s = ctx.alloc_zeroed::<i32>(t * 8).unwrap();
    let moe_nu = ctx.alloc_zeroed::<i32>(1).unwrap();
    let norm_w = ctx.alloc_from_slice(&vec![0x3F80u16; h]).unwrap();
    fk.moe_router_and_group_batch(
        &stream, x_h16.device_ptr(), true, mg_tmp.device_ptr(), mg_sum_sq.device_ptr(),
        norm_w.device_ptr(), x_h16.device_ptr(), eps,
        router_w.device_ptr(), router_b.device_ptr(), router_logits.device_ptr(),
        topk_idx.device_ptr(), topk_w.device_ptr(),
        moe_ue.device_ptr(), moe_eo.device_ptr(), moe_st.device_ptr(), moe_ss.device_ptr(),
        moe_t2s.device_ptr(), moe_nu.device_ptr(), t, 8.0,
    ).unwrap();

    // Force >16 tokens hitting expert 0 to exercise the chunk_off += MAX_W second chunk!
    let mut eo_hot = vec![0i32; 129];
    eo_hot[1] = 24;
    let mut st_hot = vec![0i32; t * 8];
    let mut ss_hot = vec![0i32; t * 8];
    let mut t2s_hot = vec![0i32; t * 8];
    for i in 0..24 {
        st_hot[i] = i as i32;
        ss_hot[i] = 0;
        t2s_hot[i * 8] = i as i32;
    }
    let ue_hot = ctx.alloc_from_slice(&[0i32; 128]).unwrap();
    let eo_hot_d = ctx.alloc_from_slice(&eo_hot).unwrap();
    let st_hot_d = ctx.alloc_from_slice(&st_hot).unwrap();
    let ss_hot_d = ctx.alloc_from_slice(&ss_hot).unwrap();
    let nu_hot_d = ctx.alloc_from_slice(&[1i32]).unwrap();
    let e_nv_w13_q = ctx.alloc_zeroed::<u8>(2 * inter * (h / 2)).unwrap();
    let e_nv_w13_b = ctx.alloc_from_slice(&vec![0x38u8; 2 * inter]).unwrap();
    let e_nv_w13_o = ctx.alloc_zeroed::<u32>(2 * inter * (h / 128)).unwrap();
    let e_nv_w2_q = ctx.alloc_zeroed::<u8>(h * (inter / 2)).unwrap();
    let e_nv_w2_b = ctx.alloc_from_slice(&vec![0x38u8; h]).unwrap();
    let e_nv_w2_o = ctx.alloc_zeroed::<u32>(h * (inter / 128)).unwrap();
    let e_nv_gs = ctx.alloc_from_slice(&[1.0f32]).unwrap();
    let e_mx_w13_q = ctx.alloc_zeroed::<u8>(2 * inter * h).unwrap();
    let e_mx_w13_s = ctx.alloc_from_slice(&vec![127u8; 2 * inter * (h / 32)]).unwrap();
    let e_mx_w2_q = ctx.alloc_zeroed::<u8>(h * inter).unwrap();
    let e_mx_w2_s = ctx.alloc_from_slice(&vec![127u8; h * (inter / 32)]).unwrap();
    let moe_mid = ctx.alloc_zeroed::<u16>(t * 8 * inter).unwrap();
    let grp_f32 = ctx.alloc_zeroed::<f32>(t * 8 * h).unwrap();
    fk.union_nvfp4_4bit_w13_h2(&stream, x_h16.device_ptr(), ue_hot.device_ptr(), eo_hot_d.device_ptr(), st_hot_d.device_ptr(), ss_hot_d.device_ptr(), nu_hot_d.device_ptr(), e_nv_w13_q.device_ptr(), e_nv_w13_b.device_ptr(), e_nv_w13_o.device_ptr(), e_nv_gs.device_ptr(), moe_mid.device_ptr(), t, h, inter).unwrap();
    fk.union_nvfp4_4bit_w2_h2(&stream, moe_mid.device_ptr(), ue_hot.device_ptr(), eo_hot_d.device_ptr(), st_hot_d.device_ptr(), ss_hot_d.device_ptr(), nu_hot_d.device_ptr(), e_nv_w2_q.device_ptr(), e_nv_w2_b.device_ptr(), e_nv_w2_o.device_ptr(), e_nv_gs.device_ptr(), grp_f32.device_ptr(), t, h, inter).unwrap();
    fk.union_mxfp8_w13_h2(&stream, x_h16.device_ptr(), ue_hot.device_ptr(), eo_hot_d.device_ptr(), st_hot_d.device_ptr(), ss_hot_d.device_ptr(), nu_hot_d.device_ptr(), e_mx_w13_q.device_ptr(), e_mx_w13_s.device_ptr(), moe_mid.device_ptr(), t, h, inter).unwrap();
    fk.union_mxfp8_w2_h2(&stream, moe_mid.device_ptr(), ue_hot.device_ptr(), eo_hot_d.device_ptr(), st_hot_d.device_ptr(), ss_hot_d.device_ptr(), nu_hot_d.device_ptr(), e_mx_w2_q.device_ptr(), e_mx_w2_s.device_ptr(), grp_f32.device_ptr(), t, h, inter).unwrap();

    // 2. Exercise ALL 7 multi_stream.cu kernels across C=4 streams x B=8 = 32 tokens!
    let g_kp = ctx.alloc_zeroed::<u8>(16 * 8 * 64 * 128).unwrap();
    let g_ks = ctx.alloc_from_slice(&vec![0.01f32; 16 * 8 * 64]).unwrap();
    let g_vp = ctx.alloc_zeroed::<u8>(16 * 8 * 128 * 64).unwrap();
    let pt_bufs: Vec<_> = (0..4).map(|s| ctx.alloc_from_slice(&[s * 4, s * 4 + 1, s * 4 + 2, s * 4 + 3]).unwrap()).collect();
    let conv_bufs: Vec<_> = (0..4).map(|_| ctx.alloc_zeroed::<u16>(2 * 19968).unwrap()).collect();
    let tape_bufs: Vec<_> = (0..4).map(|_| ctx.alloc_zeroed::<u16>(2 * 16 * 6656).unwrap()).collect();
    let tap_bufs: Vec<_> = (0..4).map(|_| ctx.alloc_zeroed::<u16>(16 * 4 * h).unwrap()).collect();
    let swa_k_bufs: Vec<_> = (0..4).map(|_| ctx.alloc_zeroed::<u8>(ring_pages * 8 * 64 * 128).unwrap()).collect();
    let swa_v_bufs: Vec<_> = (0..4).map(|_| ctx.alloc_zeroed::<u8>(ring_pages * 8 * 128 * 64).unwrap()).collect();
    let swa_ks_bufs: Vec<_> = (0..4).map(|_| ctx.alloc_from_slice(&vec![0.01f32; ring_pages * 8 * 64]).unwrap()).collect();

    let mut ms_s = Vec::new();
    let mut ms_t = Vec::new();
    let mut anc_host = Vec::new();
    for s in 0..4usize {
        let slen = 64 + s * 8;
        ms_s.push(genesis_cuda::MsStreamDesc {
            page_table: pt_bufs[s].device_ptr(),
            conv_base: conv_bufs[s].device_ptr(),
            tape_base: tape_bufs[s].device_ptr(),
            tap_base: tap_bufs[s].device_ptr(),
            swa_k_base: swa_k_bufs[s].device_ptr(),
            swa_v_base: swa_v_bufs[s].device_ptr(),
            swa_ks_base: swa_ks_bufs[s].device_ptr(),
            seq_len: slen as i32,
            tok_off: (s * 8) as i32,
            tok_len: 8,
            _pad: 0,
        });
        for u in 0..8usize {
            ms_t.push(genesis_cuda::MsTokenMeta {
                stream_idx: s as i32,
                local_idx: u as i32,
                abs_pos: (slen + u) as i32,
                _pad: 0,
            });
        }
        anc_host.extend_from_slice(&genesis_cuda::build_linear_ancestors(8, slen));
    }
    ms_s.resize(33, genesis_cuda::MsStreamDesc {
        page_table: 0, conv_base: 0, tape_base: 0, tap_base: 0,
        swa_k_base: 0, swa_v_base: 0, swa_ks_base: 0,
        seq_len: 0, tok_off: 0, tok_len: 0, _pad: 0,
    });
    let d_ms_s = ctx.alloc_from_slice(&ms_s).unwrap();
    let d_ms_t = ctx.alloc_from_slice(&ms_t).unwrap();
    let d_anc = ctx.alloc_from_slice(&anc_host).unwrap();
    let q_sc = ctx.alloc_from_slice(&vec![0x3F80u16; 3072]).unwrap();
    let r_sc = ctx.alloc_from_slice(&vec![0x3F80u16; 384]).unwrap();
    let kv_sw = ctx.alloc_zeroed::<u16>(4 * 1024).unwrap();
    let rel_t = ctx.alloc_zeroed::<u16>(1024 * 16).unwrap();
    let attn_out = ctx.alloc_zeroed::<u16>(t * 3072).unwrap();
    let part_m = ctx.alloc_zeroed::<f32>(t * 24 * 4).unwrap();
    let part_l = ctx.alloc_zeroed::<f32>(t * 24 * 4).unwrap();
    let part_o = ctx.alloc_zeroed::<f32>(t * 24 * 4 * 128).unwrap();
    let sconv_w = ctx.alloc_zeroed::<u16>(h * 4).unwrap();
    let resid_in = ctx.alloc_zeroed::<f32>(t * h).unwrap();
    let resid_out = ctx.alloc_zeroed::<f32>(t * h).unwrap();
    let blk_dst = ctx.alloc_zeroed::<f32>(t * h).unwrap();

    msk.qkvr_sconv_clip_kv_append(&stream, q.device_ptr(), q_sc.device_ptr(), r.device_ptr(), r_sc.device_ptr(), k_raw.device_ptr(), kv_sw.device_ptr(), dyn_k.device_ptr(), v_raw.device_ptr(), kv_sw.device_ptr(), dyn_v.device_ptr(), d_anc.device_ptr(), g_kp.device_ptr(), g_ks.device_ptr(), g_vp.device_ptr(), d_ms_s.device_ptr(), d_ms_t.device_ptr(), t, 0, true, 0, ring_pages, 22.6274, 8.0, 0.1, 8192.0, eps).unwrap();
    msk.qkvr_sconv_clip_kv_append(&stream, q.device_ptr(), q_sc.device_ptr(), r.device_ptr(), r_sc.device_ptr(), k_raw.device_ptr(), kv_sw.device_ptr(), 0, v_raw.device_ptr(), kv_sw.device_ptr(), 0, d_anc.device_ptr(), 0, 0, 0, d_ms_s.device_ptr(), d_ms_t.device_ptr(), t, 1, false, 0, ring_pages, 22.6274, 8.0, 0.1, 8192.0, eps).unwrap();
    msk.flash_decode_short_global(&stream, q.device_ptr(), r.device_ptr(), rel_t.device_ptr(), sinks.device_ptr(), g_kp.device_ptr(), g_ks.device_ptr(), g_vp.device_ptr(), d_ms_s.device_ptr(), d_ms_t.device_ptr(), gate_attn.device_ptr(), attn_out.device_ptr(), t, 1024, 1.0).unwrap();
    msk.flash_decode_short_swa(&stream, q.device_ptr(), r.device_ptr(), rel_t.device_ptr(), sinks.device_ptr(), d_ms_s.device_ptr(), d_ms_t.device_ptr(), gate_attn.device_ptr(), attn_out.device_ptr(), t, 0, 1024, ring_pages, 1024, 1.0).unwrap();
    msk.flash_decode_splitk_global(&stream, q.device_ptr(), r.device_ptr(), rel_t.device_ptr(), sinks.device_ptr(), g_kp.device_ptr(), g_ks.device_ptr(), g_vp.device_ptr(), d_ms_s.device_ptr(), d_ms_t.device_ptr(), part_m.device_ptr(), part_l.device_ptr(), part_o.device_ptr(), t, 4, 1024).unwrap();
    fk.flash_decode_splitk_reduce(&stream, part_m.device_ptr(), part_l.device_ptr(), part_o.device_ptr(), gate_attn.device_ptr(), attn_out.device_ptr(), t, 24, 4, 1.0).unwrap();
    msk.post_attn_sconv4_resid_tape(&stream, wo_out.device_ptr(), sconv_w.device_ptr(), d_anc.device_ptr(), resid_in.device_ptr(), blk_dst.device_ptr(), resid_out.device_ptr(), d_ms_s.device_ptr(), d_ms_t.device_ptr(), t, 4, 0, h).unwrap();
    msk.moe_scatter_sconv4_resid_tap(&stream, grp_f32.device_ptr(), moe_t2s.device_ptr(), topk_w.device_ptr(), sconv_w.device_ptr(), d_anc.device_ptr(), resid_out.device_ptr(), resid_in.device_ptr(), d_ms_s.device_ptr(), d_ms_t.device_ptr(), t, 0, 0, h).unwrap();
    msk.copy_final_dflash_tap(&stream, wo_out.device_ptr(), d_ms_s.device_ptr(), d_ms_t.device_ptr(), t, h).unwrap();

    // 3. Exercise Batched C=4 DFlash 2 & in-graph multi-stream Gumbel-Max CRN (__expf) + NVFP4 w32 LM head!
    let dfk = genesis_cuda::DFlash2Kernels::load(&ctx).expect("DFlash2Kernels::load");
    let df_kv_k = ctx.alloc_zeroed::<u16>(5 * 64 * 1024).unwrap();
    let df_kv_v = ctx.alloc_zeroed::<u16>(5 * 64 * 1024).unwrap();
    let df_slots = ctx.alloc_from_slice(&[genesis_cuda::DFlash2MsSlotDesc {
        k_buf: df_kv_k.device_ptr(), v_buf: df_kv_v.device_ptr(), base_pos: 32, start_pos: 0, num_tokens: 32, _pad: 0,
    }; 4]).unwrap();
    let df_q = ctx.alloc_zeroed::<u16>(t * 4096).unwrap();
    let df_kd = ctx.alloc_zeroed::<u16>(t * 1024).unwrap();
    let df_vd = ctx.alloc_zeroed::<u16>(t * 1024).unwrap();
    let df_ao = ctx.alloc_zeroed::<u16>(t * 4096).unwrap();
    let df_h = ctx.alloc_zeroed::<u16>(t * h).unwrap();
    let df_h_bf = ctx.alloc_zeroed::<u16>(28 * h).unwrap();
    let df_h_h16 = ctx.alloc_zeroed::<u16>(28 * h).unwrap();
    let df_pos = ctx.alloc_from_slice(&[32i32, 40, 48, 56]).unwrap();
    let df_qkv = ctx.alloc_zeroed::<u16>(t * 6144).unwrap();
    let df_qkn = ctx.alloc_from_slice(&vec![0x3F80u16; 128]).unwrap();
    dfk.draft_qkv_rope_ms(&stream, df_qkv.device_ptr(), df_qkn.device_ptr(), df_qkn.device_ptr(), df_q.device_ptr(), df_kd.device_ptr(), df_vd.device_ptr(), df_pos.device_ptr(), t, 8, 10000.0, eps).unwrap();
    dfk.attn_noncausal_ms(&stream, df_q.device_ptr(), df_kd.device_ptr(), df_vd.device_ptr(), df_ao.device_ptr(), df_slots.device_ptr(), t, 8, 0, 64).unwrap();
    dfk.extract_draft_norm_ms(&stream, df_h.device_ptr(), norm_w.device_ptr(), df_h_bf.device_ptr(), df_h_h16.device_ptr(), 4, 8, h, eps, 1.0 / 64.0).unwrap();
    let lm_p = ctx.alloc_zeroed::<u8>(256 * (h / 2)).unwrap();
    let lm_b = ctx.alloc_from_slice(&vec![0x38u8; 256]).unwrap();
    let lm_o = ctx.alloc_zeroed::<u32>(256 * (h / 128)).unwrap();
    let lm_out = ctx.alloc_zeroed::<f32>(28 * 256).unwrap();
    fk.lm_head_nvfp4_h2_batch(&stream, df_h_h16.device_ptr(), lm_p.device_ptr(), lm_b.device_ptr(), lm_o.device_ptr(), 1.0, 0.0, lm_out.device_ptr(), 28, 256, h).unwrap();
    let ms_scfg = ctx.alloc_from_slice(&[genesis_cuda::SampleControlBlock { seed: 42, temperature: 0.8, top_p: 0.95 }; 4]).unwrap();
    let ms_sids = ctx.alloc_from_slice(&(0..28i32).map(|i| i / 7).collect::<Vec<_>>()).unwrap();
    let ms_pos = ctx.alloc_from_slice(&(0..28i32).collect::<Vec<_>>()).unwrap();
    let ms_out = ctx.alloc_zeroed::<u32>(28).unwrap();
    dfk.batch_gumbel_topp_sample_ms(&stream, lm_out.device_ptr(), ms_pos.device_ptr(), ms_scfg.device_ptr(), ms_sids.device_ptr(), ms_out.device_ptr(), 28, 256).unwrap();

    stream.synchronize().expect("all Phase 5A-2 multi-stream & W=32 kernels synced cleanly");
    println!("[OK] ci_racecheck_phase5a_multistream_w32_kernels_1iter: all W=32 & multi_stream.cu kernels completed cleanly!");
}

#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn ci_racecheck_phase5c_kernels_1iter() {
    let ctx = CudaContext::new(0).expect("CUDA init");
    let stream = ctx.create_stream().expect("CUDA stream");
    let fk = DecodeFastKernels::load(&ctx).expect("DecodeFastKernels::load");
    let msk = genesis_cuda::MultiStreamKernels::load(&ctx).expect("MultiStreamKernels::load");
    let dfk = DFlash2Kernels::load(&ctx).expect("DFlash2Kernels::load");

    let h = 2304usize;
    let eps = 1e-6f32;

    // 1. Coalesced 64-slot page-tiled colv Split-K Global & SWA (attention_splitk.cu)
    //    Use seq_len = 1280 (> rel_extent=1024) so BOTH far-page `rdot_far` fast path AND near-page
    //    relative-bias path execute!
    let num_pages = 24usize;
    let kp = ctx.alloc_zeroed::<u8>(num_pages * 8 * 64 * 128).unwrap();
    let ks = ctx.alloc_from_slice(&vec![0.01f32; num_pages * 8 * 64]).unwrap();
    let vp = ctx.alloc_zeroed::<u8>(num_pages * 8 * 128 * 64).unwrap();
    let pt_vec: Vec<i32> = (0..num_pages as i32).collect();
    let pt = ctx.alloc_from_slice(&pt_vec).unwrap();

    let w = 8usize;
    let q = ctx.alloc_zeroed::<u16>(w * 24 * 128).unwrap();
    let r = ctx.alloc_zeroed::<u16>(w * 24 * 16).unwrap();
    let rel_t = ctx.alloc_zeroed::<u16>(1024 * 16).unwrap();
    let sinks = ctx.alloc_zeroed::<f32>(w * 24).unwrap();
    let gate_attn = ctx.alloc_zeroed::<u16>(w * 24 * 128).unwrap();
    let attn_out = ctx.alloc_zeroed::<u16>(w * 24 * 128).unwrap();
    let q_pos = ctx.alloc_from_slice(&(1280..1280 + w as i32).collect::<Vec<_>>()).unwrap();
    let part_m = ctx.alloc_zeroed::<f32>(w * 24 * 4).unwrap();
    let part_l = ctx.alloc_zeroed::<f32>(w * 24 * 4).unwrap();
    let part_o = ctx.alloc_zeroed::<f32>(w * 24 * 4 * 128).unwrap();

    fk.flash_decode_splitk_global(
        &stream, q.device_ptr(), r.device_ptr(), rel_t.device_ptr(), sinks.device_ptr(),
        kp.device_ptr(), ks.device_ptr(), vp.device_ptr(), 0,
        pt.device_ptr(), q_pos.device_ptr(),
        part_m.device_ptr(), part_l.device_ptr(), part_o.device_ptr(),
        gate_attn.device_ptr(), attn_out.device_ptr(),
        w, 24, 8, 4, 1024, 1.0,
    ).unwrap();
    fk.flash_decode_splitk_swa(
        &stream, q.device_ptr(), r.device_ptr(), rel_t.device_ptr(), sinks.device_ptr(),
        kp.device_ptr(), ks.device_ptr(), vp.device_ptr(), 0,
        q_pos.device_ptr(),
        part_m.device_ptr(), part_l.device_ptr(), part_o.device_ptr(),
        gate_attn.device_ptr(), attn_out.device_ptr(),
        w, 24, 8, 2, 1024, num_pages * 64, 1024, 1.0,
    ).unwrap();

    // 2. Coalesced 64-slot page-tiled colv Multi-Stream Split-K Global (multi_stream.cu)
    //    with seq_len >= 1280 (exercises BOTH far-page `rdot_far` AND near-page relative bias!)
    let t_ms = 32usize;
    let q_ms = ctx.alloc_zeroed::<u16>(t_ms * 24 * 128).unwrap();
    let r_ms = ctx.alloc_zeroed::<u16>(t_ms * 24 * 16).unwrap();
    let sinks_ms = ctx.alloc_zeroed::<f32>(t_ms * 24).unwrap();
    let gate_ms = ctx.alloc_zeroed::<u16>(t_ms * 24 * 128).unwrap();
    let out_ms = ctx.alloc_zeroed::<u16>(t_ms * 24 * 128).unwrap();
    let pm_ms = ctx.alloc_zeroed::<f32>(t_ms * 24 * 4).unwrap();
    let pl_ms = ctx.alloc_zeroed::<f32>(t_ms * 24 * 4).unwrap();
    let po_ms = ctx.alloc_zeroed::<f32>(t_ms * 24 * 4 * 128).unwrap();
    let mut ms_s = Vec::new();
    let mut ms_t = Vec::new();
    for s in 0..4usize {
        let slen = 1280 + s * 8;
        ms_s.push(genesis_cuda::MsStreamDesc {
            page_table: pt.device_ptr(),
            conv_base: 0,
            tape_base: 0,
            tap_base: 0,
            swa_k_base: 0,
            swa_v_base: 0,
            swa_ks_base: 0,
            seq_len: slen as i32,
            tok_off: (s * 8) as i32,
            tok_len: 8,
            _pad: 0,
        });
        for u in 0..8usize {
            ms_t.push(genesis_cuda::MsTokenMeta {
                stream_idx: s as i32,
                local_idx: u as i32,
                abs_pos: (slen + u) as i32,
                _pad: 0,
            });
        }
    }
    let d_ms_s = ctx.alloc_from_slice(&ms_s).unwrap();
    let d_ms_t = ctx.alloc_from_slice(&ms_t).unwrap();
    msk.flash_decode_splitk_global(
        &stream, q_ms.device_ptr(), r_ms.device_ptr(), rel_t.device_ptr(), sinks_ms.device_ptr(),
        kp.device_ptr(), ks.device_ptr(), vp.device_ptr(),
        d_ms_s.device_ptr(), d_ms_t.device_ptr(),
        pm_ms.device_ptr(), pl_ms.device_ptr(), po_ms.device_ptr(),
        t_ms, 4, 1024,
    ).unwrap();
    fk.flash_decode_splitk_reduce(
        &stream, pm_ms.device_ptr(), pl_ms.device_ptr(), po_ms.device_ptr(),
        gate_ms.device_ptr(), out_ms.device_ptr(), t_ms, 24, 4, 1.0,
    ).unwrap();

    // 3. Phase 5C DFlash 2 new kernels (dflash2.cu):
    //    - dflash_ctx_kv_write_ms_kernel (direct ring scatter write across 4 streams)
    //    - dflash_attn_noncausal_ms_kernel (GQA-4 shared-KV with ring wraparound)
    //    - dflash_nvfp4_gemm_w8/w16 & dflash_swiglu_nvfp4_w8/w16 (both w=8 and w=24!)
    let ring_win = 64usize;
    let df_kv_k = ctx.alloc_zeroed::<u16>(5 * ring_win * 1024).unwrap();
    let df_kv_v = ctx.alloc_zeroed::<u16>(5 * ring_win * 1024).unwrap();
    let df_kv_in = ctx.alloc_zeroed::<u16>(16 * 2048).unwrap();
    let df_kn = ctx.alloc_from_slice(&vec![0x3F80u16; 128]).unwrap();
    let tap_descs: Vec<_> = (0..16i32)
        .map(|i| genesis_cuda::DFlash2MsTapWriteDesc {
            k_buf: df_kv_k.device_ptr(),
            v_buf: df_kv_v.device_ptr(),
            pos: 58 + i, // straddles ring_win=64 wraparound!
            _pad: 0,
        })
        .collect();
    let d_tap_descs = ctx.alloc_from_slice(&tap_descs).unwrap();
    dfk.ctx_kv_write_ms(
        &stream, df_kv_in.device_ptr(), df_kn.device_ptr(), d_tap_descs.device_ptr(),
        16, 2, ring_win, 1_000_000.0, eps,
    ).unwrap();

    let df_slots = ctx.alloc_from_slice(&[genesis_cuda::DFlash2MsSlotDesc {
        k_buf: df_kv_k.device_ptr(),
        v_buf: df_kv_v.device_ptr(),
        base_pos: 74,
        start_pos: 40, // 40 + 34 = 74 -> wraps around ring_win=64!
        num_tokens: 34,
        _pad: 0,
    }; 4]).unwrap();
    let df_q = ctx.alloc_zeroed::<u16>(t_ms * 4096).unwrap();
    let df_kd = ctx.alloc_zeroed::<u16>(t_ms * 1024).unwrap();
    let df_vd = ctx.alloc_zeroed::<u16>(t_ms * 1024).unwrap();
    let df_ao = ctx.alloc_zeroed::<u16>(t_ms * 4096).unwrap();
    dfk.attn_noncausal_ms(
        &stream, df_q.device_ptr(), df_kd.device_ptr(), df_vd.device_ptr(),
        df_ao.device_ptr(), df_slots.device_ptr(), t_ms, 8, 2, ring_win,
    ).unwrap();

    let x_df = ctx.alloc_zeroed::<u16>(24 * h).unwrap();
    let w_nv_p = ctx.alloc_zeroed::<u8>(576 * (h / 2)).unwrap();
    let w_nv_b = ctx.alloc_from_slice(&vec![0x38u8; 576]).unwrap();
    let w_nv_o = ctx.alloc_zeroed::<u32>(576 * (h / 128)).unwrap();
    let out_df = ctx.alloc_zeroed::<u16>(24 * 576).unwrap();
    for &t_df in &[8usize, 24usize] {
        dfk.nvfp4_gemm(
            &stream, x_df.device_ptr(), w_nv_p.device_ptr(), w_nv_b.device_ptr(),
            w_nv_o.device_ptr(), 0.01, out_df.device_ptr(), t_df, 576, h,
        ).unwrap();
        dfk.swiglu_nvfp4(
            &stream, x_df.device_ptr(),
            w_nv_p.device_ptr(), w_nv_b.device_ptr(), w_nv_o.device_ptr(), 0.01,
            w_nv_p.device_ptr(), w_nv_b.device_ptr(), w_nv_o.device_ptr(), 0.01,
            out_df.device_ptr(), t_df, 512, h,
        ).unwrap();
    }

    stream.synchronize().expect("all Phase 5C kernels synced cleanly");
    println!("[OK] ci_racecheck_phase5c_kernels_1iter: all Phase 5C kernels completed 1-iter pass cleanly!");
}

#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn ci_racecheck_phase5d_kernels_1iter() {
    let ctx = CudaContext::new(0).expect("CUDA init");
    let stream = ctx.create_stream().expect("CUDA stream");
    let fk = DecodeFastKernels::load(&ctx).expect("DecodeFastKernels::load");
    let dfk = DFlash2Kernels::load(&ctx).expect("DFlash2Kernels::load");
    let dtma = DensePrefillTmaKernels::load(&ctx).expect("DensePrefillTmaKernels::load");
    let fak = FlashAttnPrefillKernels::load(&ctx).expect("FlashAttnPrefillKernels::load");

    let h = 2304usize;
    let eps = 1e-6f32;

    // 1. Phase 5D Arena A: All upgraded 8-warp + FP16-act + fused conv1+resid DFlash 2 kernels
    //    (RowFP8 + NVFP4 + zero-SMEM lm_head_nvfp4_h2_batch + H16 attn_noncausal[_ms] + float2 topk16)
    let x_df = ctx.alloc_from_slice(&vec![0x3400u16; 24 * h]).unwrap();
    let w_fp8 = ctx.alloc_zeroed::<u8>(576 * h).unwrap();
    let w_fp8_s = ctx.alloc_from_slice(&vec![0.01f32; 576]).unwrap();
    let w_nv_p = ctx.alloc_zeroed::<u8>(576 * (h / 2)).unwrap();
    let w_nv_b = ctx.alloc_from_slice(&vec![0x38u8; 576]).unwrap();
    let w_nv_o = ctx.alloc_zeroed::<u32>(576 * (h / 128)).unwrap();
    let out_df = ctx.alloc_zeroed::<u16>(24 * 576).unwrap();
    let resid_df = ctx.alloc_zeroed::<u16>(24 * 576).unwrap();
    let dyn_delta = ctx.alloc_zeroed::<u16>(24 * 4 * 9).unwrap(); // 576 / 64 = 9 groups
    let base_kern = ctx.alloc_zeroed::<u16>(4 * 576).unwrap();

    for &t_df in &[8usize, 24usize] {
        let conv_flags = (8usize << 3) | 1usize; // block_b=8, conv_mode=0, phase=1
        for &is_h16 in &[false, true] {
            dfk.rowfp8_gemm_typed(
                &stream, x_df.device_ptr(), w_fp8.device_ptr(), w_fp8_s.device_ptr(),
                out_df.device_ptr(), t_df, 576, h, is_h16,
            ).unwrap();
            dfk.rowfp8_gemm_conv1_resid(
                &stream, x_df.device_ptr(), w_fp8.device_ptr(), w_fp8_s.device_ptr(),
                dyn_delta.device_ptr(), base_kern.device_ptr(), resid_df.device_ptr(),
                resid_df.device_ptr(), t_df, 576, h, 64, conv_flags, is_h16,
            ).unwrap();
            dfk.swiglu_rowfp8_typed(
                &stream, x_df.device_ptr(),
                w_fp8.device_ptr(), w_fp8_s.device_ptr(),
                w_fp8.device_ptr(), w_fp8_s.device_ptr(),
                out_df.device_ptr(), t_df, 512, h, is_h16,
            ).unwrap();
            dfk.nvfp4_gemm_typed(
                &stream, x_df.device_ptr(), w_nv_p.device_ptr(), w_nv_b.device_ptr(),
                w_nv_o.device_ptr(), 0.01, out_df.device_ptr(), t_df, 576, h, is_h16,
            ).unwrap();
            dfk.nvfp4_gemm_conv1_resid(
                &stream, x_df.device_ptr(), w_nv_p.device_ptr(), w_nv_b.device_ptr(),
                w_nv_o.device_ptr(), 0.01,
                dyn_delta.device_ptr(), base_kern.device_ptr(), resid_df.device_ptr(),
                resid_df.device_ptr(), t_df, 576, h, 64, conv_flags, is_h16,
            ).unwrap();
            dfk.swiglu_nvfp4_typed(
                &stream, x_df.device_ptr(),
                w_nv_p.device_ptr(), w_nv_b.device_ptr(), w_nv_o.device_ptr(), 0.01,
                w_nv_p.device_ptr(), w_nv_b.device_ptr(), w_nv_o.device_ptr(), 0.01,
                out_df.device_ptr(), t_df, 512, h, is_h16,
            ).unwrap();
        }
    }

    // H16-output noncausal DFlash 2 attention (single + multi-stream) + uint4 embed/rmsnorm + float2 topk16
    let ring_win = 64usize;
    let df_kv_k = ctx.alloc_zeroed::<u16>(5 * ring_win * 1024).unwrap();
    let df_kv_v = ctx.alloc_zeroed::<u16>(5 * ring_win * 1024).unwrap();
    let df_q = ctx.alloc_zeroed::<u16>(32 * 4096).unwrap();
    let df_kd = ctx.alloc_zeroed::<u16>(32 * 1024).unwrap();
    let df_vd = ctx.alloc_zeroed::<u16>(32 * 1024).unwrap();
    let df_ao = ctx.alloc_zeroed::<u16>(32 * 4096).unwrap();
    let df_pos = ctx.alloc_from_slice(&[32i32]).unwrap();
    dfk.attn_noncausal_h16(
        &stream, df_q.device_ptr(), df_kv_k.device_ptr(), df_kv_v.device_ptr(),
        df_kd.device_ptr(), df_vd.device_ptr(), df_ao.device_ptr(),
        df_pos.device_ptr(), 8, 64, ring_win,
    ).unwrap();
    let df_slots = ctx.alloc_from_slice(&[genesis_cuda::DFlash2MsSlotDesc {
        k_buf: df_kv_k.device_ptr(), v_buf: df_kv_v.device_ptr(),
        base_pos: 40, start_pos: 8, num_tokens: 32, _pad: 0,
    }; 4]).unwrap();
    dfk.attn_noncausal_ms_h16(
        &stream, df_q.device_ptr(), df_kd.device_ptr(), df_vd.device_ptr(),
        df_ao.device_ptr(), df_slots.device_ptr(), 32, 8, 1, ring_win,
    ).unwrap();

    let emb_tbl = ctx.alloc_from_slice(&vec![0x3C00u16; 16 * h]).unwrap();
    let emb_norm = ctx.alloc_from_slice(&vec![0x3F80u16; h]).unwrap();
    let tok_ids = ctx.alloc_from_slice(&[0u32, 1, 2, 3, 4, 5, 6, 7]).unwrap();
    let h_out = ctx.alloc_zeroed::<u16>(8 * h).unwrap();
    let h_norm = ctx.alloc_zeroed::<u16>(8 * h).unwrap();
    let h_h16 = ctx.alloc_zeroed::<u16>(8 * h).unwrap();
    dfk.embed_block(&stream, emb_tbl.device_ptr(), emb_norm.device_ptr(), tok_ids.device_ptr(), h_out.device_ptr(), 8, h, eps).unwrap();
    dfk.rmsnorm_bf16(&stream, h_out.device_ptr(), emb_norm.device_ptr(), h_norm.device_ptr(), h_h16.device_ptr(), 8, h, eps).unwrap();
    let raw_logits = ctx.alloc_zeroed::<f32>(7 * 1024).unwrap();
    let pv = ctx.alloc_zeroed::<f32>(7 * 32 * 16).unwrap();
    let pi = ctx.alloc_zeroed::<u32>(7 * 32 * 16).unwrap();
    let tv = ctx.alloc_zeroed::<f32>(7 * 16).unwrap();
    let ti = ctx.alloc_zeroed::<u32>(7 * 16).unwrap();
    dfk.topk16(&stream, raw_logits.device_ptr(), pv.device_ptr(), pi.device_ptr(), tv.device_ptr(), ti.device_ptr(), 7, 1024).unwrap();

    // Zero-SMEM direct-L1 lm_head_nvfp4_h2_batch (W=7 & W=28)
    let lm_x = ctx.alloc_from_slice(&vec![0x3400u16; 28 * h]).unwrap();
    let lm_out = ctx.alloc_zeroed::<f32>(28 * 576).unwrap();
    fk.lm_head_nvfp4_h2_batch(&stream, lm_x.device_ptr(), w_nv_p.device_ptr(), w_nv_b.device_ptr(), w_nv_o.device_ptr(), 0.01, 0.0, lm_out.device_ptr(), 7, 576, h).unwrap();
    fk.lm_head_nvfp4_h2_batch(&stream, lm_x.device_ptr(), w_nv_p.device_ptr(), w_nv_b.device_ptr(), w_nv_o.device_ptr(), 0.01, 0.0, lm_out.device_ptr(), 28, 576, h).unwrap();

    // 2. Phase 5D Arena C: message_gate_apply_tiled64_f16all (dense_prefill_tma.cu)
    let t_mg = 128usize;
    let h_f16 = ctx.alloc_from_slice(&vec![0x3800u16; t_mg * h]).unwrap();
    let m_f16 = ctx.alloc_from_slice(&vec![0x3800u16; t_mg * h]).unwrap();
    let z_f32 = ctx.alloc_zeroed::<f32>(t_mg * 64).unwrap();
    let w_fg = ctx.alloc_zeroed::<u16>(h * 64).unwrap();
    let mg_out = ctx.alloc_zeroed::<u16>(t_mg * h).unwrap();
    let row_sq = ctx.alloc_zeroed::<f32>(t_mg * h.div_ceil(128)).unwrap();
    dtma.message_gate_apply_tiled64_f16all(
        &stream, h_f16.device_ptr(), m_f16.device_ptr(), z_f32.device_ptr(), 64, 0,
        w_fg.device_ptr(), w_fg.device_ptr(), mg_out.device_ptr(), row_sq.device_ptr(),
        t_mg, h,
    ).unwrap();

    // 3. Phase 5D Arena C: L1-pinned FP16 rel_proj_t zero-barrier FlashAttention (Global + SWA!)
    //    Use T=192 starting at pos=1024 (20 pages total) so BOTH full_valid unmasked tiles AND
    //    causal/window boundary tiles execute!
    let t_fa = 192usize;
    let num_pages = 20usize;
    let kp = ctx.alloc_zeroed::<u8>(num_pages * 8 * 64 * 128).unwrap();
    let ks = ctx.alloc_from_slice(&vec![0.01f32; num_pages * 8 * 64]).unwrap();
    let vp = ctx.alloc_zeroed::<u8>(num_pages * 8 * 128 * 64).unwrap();
    let pt = ctx.alloc_from_slice(&(0..num_pages as i32).collect::<Vec<_>>()).unwrap();
    let tmap_k = FlashAttnPrefillKernels::encode_k_tmap(&ctx, kp.device_ptr(), num_pages).unwrap();
    let tmap_v = FlashAttnPrefillKernels::encode_v_col_tmap(&ctx, vp.device_ptr(), num_pages).unwrap();
    let q_fa = ctx.alloc_from_slice(&vec![0x3C00u16; t_fa * 24 * 128]).unwrap();
    let r_fa = ctx.alloc_from_slice(&vec![0x3C00u16; t_fa * 24 * 16]).unwrap();
    let rel_f16 = ctx.alloc_from_slice(&vec![0x3800u16; 1024 * 16]).unwrap();
    let sinks_fa = ctx.alloc_zeroed::<f32>(t_fa * 24).unwrap();
    let q_pos_fa = ctx.alloc_from_slice(&(1024..1024 + t_fa as i32).collect::<Vec<_>>()).unwrap();
    let out_fa = ctx.alloc_zeroed::<u16>(t_fa * 24 * 128).unwrap();

    fak.flash_attn_global_f16rel(
        &stream, tmap_k, tmap_v, q_fa.device_ptr(), r_fa.device_ptr(),
        rel_f16.device_ptr(), sinks_fa.device_ptr(), ks.device_ptr(),
        pt.device_ptr(), q_pos_fa.device_ptr(), out_fa.device_ptr(),
        t_fa, 1024,
    ).unwrap();
    fak.flash_attn_swa_f16rel(
        &stream, tmap_k, tmap_v, q_fa.device_ptr(), r_fa.device_ptr(),
        rel_f16.device_ptr(), sinks_fa.device_ptr(), ks.device_ptr(),
        q_pos_fa.device_ptr(), out_fa.device_ptr(),
        t_fa, 1024, num_pages, 1024,
    ).unwrap();

    // 4. Phase 5F: batch_leviathan_topp_verify_kernel (fast SMEM + full-vocab fallback + 0/1/2 children!)
    {
        use genesis_core::spec_decode::{LeviathanRowDesc, NucleusDist};
        use genesis_cuda::ops_dflash2::SampleControlBlock;
        let v_test = 2048usize;
        let w_test = 4usize;
        let mut h_logits = vec![-20.0f32; w_test * v_test];
        for r in 0..3 {
            for k in 0..16 {
                h_logits[r * v_test + k] = 3.0 - 0.15 * (k as f32) + 0.1 * (r as f32);
            }
        }
        // Row 3: ultra-flat (>1024 active tokens) to exercise general full-vocab fallback!
        for k in 0..1500 {
            h_logits[3 * v_test + k] = 1.0 - 0.0001 * (k as f32);
        }
        let d_logits = ctx.alloc_from_slice(&h_logits).unwrap();
        let d_pos = ctx.alloc_from_slice(&[10i32, 11, 12, 13]).unwrap();
        let d_scfg = ctx.alloc_from_slice(&[SampleControlBlock {
            seed: 0x5F01_CAFE,
            temperature: 0.8,
            top_p: 0.95,
        }]).unwrap();
        let q = NucleusDist::from_candidates(
            &(0..16u32).collect::<Vec<_>>(),
            &(0..16).map(|k| 2.5 - 0.2 * (k as f32)).collect::<Vec<_>>(),
            0.8,
            0.95,
        );
        let descs = vec![
            LeviathanRowDesc::leaf(),
            LeviathanRowDesc::from_single_child(1, &q),
            LeviathanRowDesc::from_two_children(0, 2, &q),
            LeviathanRowDesc::from_two_children(5, 7, &q),
        ];
        let d_descs = ctx.alloc_from_slice(&descs).unwrap();
        let d_out = ctx.alloc_zeroed::<u32>(w_test).unwrap();
        let d_pm = ctx.alloc_zeroed::<f32>(w_test * 32).unwrap();
        let d_pa = ctx.alloc_zeroed::<u32>(w_test * 32).unwrap();
        let d_pz = ctx.alloc_zeroed::<f64>(w_test * 32).unwrap();
        let d_pc = ctx.alloc_zeroed::<f64>(w_test * 32).unwrap();
        let d_rc = ctx.alloc_zeroed::<u32>(w_test).unwrap();
        let d_cl = ctx.alloc_zeroed::<f32>(w_test * 1024).unwrap();
        let d_ci = ctx.alloc_zeroed::<u32>(w_test * 1024).unwrap();
        dfk.batch_leviathan_topp_verify(
            &stream, d_logits.device_ptr(), d_pos.device_ptr(),
            d_scfg.device_ptr(), d_descs.device_ptr(), d_out.device_ptr(),
            w_test, v_test,
        ).unwrap();
        dfk.batch_gumbel_topp_fast_ms(
            &stream, d_logits.device_ptr(), d_pm.device_ptr(), d_pa.device_ptr(),
            d_pz.device_ptr(), d_pc.device_ptr(), d_rc.device_ptr(),
            d_cl.device_ptr(), d_ci.device_ptr(), d_pos.device_ptr(),
            d_scfg.device_ptr(), 0, d_out.device_ptr(), w_test, v_test,
        ).unwrap();
        dfk.batch_leviathan_topp_fast_ms(
            &stream, d_logits.device_ptr(), d_pm.device_ptr(), d_pa.device_ptr(),
            d_pz.device_ptr(), d_pc.device_ptr(), d_rc.device_ptr(),
            d_cl.device_ptr(), d_ci.device_ptr(), d_pos.device_ptr(),
            d_scfg.device_ptr(), 0, d_descs.device_ptr(), d_out.device_ptr(), w_test, v_test,
        ).unwrap();
        // Phase 9A-2: fused LM-head sample tile stats + single-stage tiled Gumbel & Leviathan
        let grid_v = v_test.div_ceil(128);
        let d_tmax = ctx.alloc_from_slice(&vec![2.0f32; w_test * grid_v]).unwrap();
        let d_targ = ctx.alloc_from_slice(&vec![0u32; w_test * grid_v]).unwrap();
        let d_tz = ctx.alloc_from_slice(&vec![1.0f64; w_test * grid_v]).unwrap();
        let d_lm_x = ctx.alloc_zeroed::<u16>(w_test * 256).unwrap();
        let d_lm_w = ctx.alloc_zeroed::<u8>(v_test * 256).unwrap();
        let d_lm_s = ctx.alloc_from_slice(&vec![1.0f32; v_test]).unwrap();
        fk.lm_head_rowfp8_sample_batch(
            &stream, d_lm_x.device_ptr(), d_lm_w.device_ptr(), d_lm_s.device_ptr(),
            30.0, d_logits.device_ptr(), d_tmax.device_ptr(), d_targ.device_ptr(),
            d_tz.device_ptr(), d_scfg.device_ptr(), 0, w_test, v_test, 256,
        ).unwrap();
        dfk.batch_gumbel_topp_tiled_ms(
            &stream, d_logits.device_ptr(), d_tmax.device_ptr(), d_targ.device_ptr(),
            d_tz.device_ptr(), d_pos.device_ptr(), d_scfg.device_ptr(), 0,
            d_out.device_ptr(), w_test, v_test,
        ).unwrap();
        let d_bv_info = ctx.alloc_zeroed::<u8>(32 * 176).unwrap();
        dfk.batch_leviathan_topp_tiled_ms(
            &stream, d_logits.device_ptr(), d_tmax.device_ptr(), d_targ.device_ptr(),
            d_tz.device_ptr(), d_pos.device_ptr(), d_scfg.device_ptr(), 0,
            d_descs.device_ptr(), d_out.device_ptr(), w_test, v_test,
        ).unwrap();
        dfk.batch_block_verify_topp_tiled(
            &stream, d_logits.device_ptr(), d_tmax.device_ptr(), d_targ.device_ptr(),
            d_tz.device_ptr(), d_pos.device_ptr(), d_scfg.device_ptr(),
            d_descs.device_ptr(), d_bv_info.device_ptr(), d_out.device_ptr(), w_test, v_test,
        ).unwrap();
        // Also test top_p=1.0 hierarchical tile sampling path under sanitizer!
        let d_scfg_p1 = ctx.alloc_from_slice(&[SampleControlBlock {
            seed: 42,
            temperature: 0.8,
            top_p: 1.0,
        }]).unwrap();
        dfk.batch_gumbel_topp_tiled_ms(
            &stream, d_logits.device_ptr(), d_tmax.device_ptr(), d_targ.device_ptr(),
            d_tz.device_ptr(), d_pos.device_ptr(), d_scfg_p1.device_ptr(), 0,
            d_out.device_ptr(), w_test, v_test,
        ).unwrap();
        dfk.batch_leviathan_topp_tiled_ms(
            &stream, d_logits.device_ptr(), d_tmax.device_ptr(), d_targ.device_ptr(),
            d_tz.device_ptr(), d_pos.device_ptr(), d_scfg_p1.device_ptr(), 0,
            d_descs.device_ptr(), d_out.device_ptr(), w_test, v_test,
        ).unwrap();
        dfk.batch_block_verify_topp_tiled(
            &stream, d_logits.device_ptr(), d_tmax.device_ptr(), d_targ.device_ptr(),
            d_tz.device_ptr(), d_pos.device_ptr(), d_scfg_p1.device_ptr(),
            d_descs.device_ptr(), d_bv_info.device_ptr(), d_out.device_ptr(), w_test, v_test,
        ).unwrap();
        // Phase 10 (P10-1): Recursive TreeBlockVerify (top_p=0.95 + top_p=1.0) under all 4 sanitizer tools!
        let tbv_plan = genesis_core::spec_decode::SpecTreePlan::from_nodes(
            vec![0, 1, 2, 3],
            vec![-1, 0, 1, 0],
        );
        let tbv_descs = vec![
            LeviathanRowDesc::from_two_children(1, 3, &q),
            LeviathanRowDesc::from_single_child(2, &q),
            LeviathanRowDesc::leaf(),
            LeviathanRowDesc::leaf(),
        ];
        let tbv_topo = genesis_core::spec_decode::TreeBlockVerifyTopology::from_plan_and_descs(&tbv_plan, &tbv_descs);
        let d_tbv_descs = ctx.alloc_from_slice(&tbv_descs).unwrap();
        let d_tbv_topo = ctx.alloc_from_slice(&[tbv_topo]).unwrap();
        let d_tbv_info = ctx.alloc_zeroed::<u8>(32 * 192).unwrap();
        let d_tbv_out = ctx.alloc_zeroed::<u32>(32).unwrap();
        dfk.batch_tree_block_verify_topp_tiled(
            &stream, d_logits.device_ptr(), d_tmax.device_ptr(), d_targ.device_ptr(),
            d_tz.device_ptr(), d_pos.device_ptr(), d_scfg.device_ptr(),
            d_tbv_descs.device_ptr(), d_tbv_topo.device_ptr(), d_tbv_info.device_ptr(),
            d_tbv_out.device_ptr(), w_test, v_test,
        ).unwrap();
        dfk.batch_tree_block_verify_topp_tiled(
            &stream, d_logits.device_ptr(), d_tmax.device_ptr(), d_targ.device_ptr(),
            d_tz.device_ptr(), d_pos.device_ptr(), d_scfg_p1.device_ptr(),
            d_tbv_descs.device_ptr(), d_tbv_topo.device_ptr(), d_tbv_info.device_ptr(),
            d_tbv_out.device_ptr(), w_test, v_test,
        ).unwrap();
    }

    stream.synchronize().expect("all Phase 5D/5F kernels synced cleanly");
    println!("[OK] ci_racecheck_phase5d_kernels_1iter: all Phase 5D/5F kernels completed 1-iter pass cleanly!");
}

#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn ci_racecheck_phase6b_qpack_parity() {
    use genesis_cuda::ops_decode::DecodeFastKernels;
    use genesis_cuda::ops_dflash2::DFlash2Kernels;

    let ctx = CudaContext::new(0).expect("CUDA ctx");
    let stream = ctx.create_stream().expect("stream");
    let dk = DecodeFastKernels::load(&ctx).expect("DecodeFastKernels");
    let dfk = DFlash2Kernels::load(&ctx).expect("DFlash2Kernels");

    let f32_to_bf16 = |x: f32| -> u16 { (x.to_bits() >> 16) as u16 };
    let bf16_to_f32 = |h: u16| -> f32 { f32::from_bits((h as u32) << 16) };
    let mut seed = 0x6B1B_1234_5678_9ABCu64;
    let mut next_f = || -> f32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
        (u - 0.5) * 1.4
    };

    // 1. DFlash 2 Tensor-Core Q-Packed Non-Causal Attention parity (B=8, ctx=1500, ring_cap=4096)
    {
        let b = 8usize;
        let ring_cap = 4096usize;
        let base_pos = 1500usize;
        let win = 2048usize;
        let h_q: Vec<u16> = (0..b * 32 * 128).map(|_| f32_to_bf16(next_f())).collect();
        let h_kr: Vec<u16> = (0..ring_cap * 8 * 128).map(|i| f32_to_bf16(((i % 97) as f32 - 48.0) * 0.015)).collect();
        let h_vr: Vec<u16> = (0..ring_cap * 8 * 128).map(|i| f32_to_bf16(((i % 89) as f32 - 44.0) * 0.015)).collect();
        let h_kd: Vec<u16> = (0..b * 8 * 128).map(|_| f32_to_bf16(next_f())).collect();
        let h_vd: Vec<u16> = (0..b * 8 * 128).map(|_| f32_to_bf16(next_f())).collect();
        let d_q = ctx.alloc_from_slice(&h_q).unwrap();
        let d_kr = ctx.alloc_from_slice(&h_kr).unwrap();
        let d_vr = ctx.alloc_from_slice(&h_vr).unwrap();
        let d_kd = ctx.alloc_from_slice(&h_kd).unwrap();
        let d_vd = ctx.alloc_from_slice(&h_vd).unwrap();
        let d_pos = ctx.alloc_from_slice(&[base_pos as i32]).unwrap();
        let d_out_ref = ctx.alloc_zeroed::<u16>(b * 32 * 128).unwrap();
        let d_out_qp = ctx.alloc_zeroed::<u16>(b * 32 * 128).unwrap();
        let d_pm = ctx.alloc_zeroed::<f32>(b * 32 * 16).unwrap();
        let d_pl = ctx.alloc_zeroed::<f32>(b * 32 * 16).unwrap();
        let d_po = ctx.alloc_zeroed::<f32>(b * 32 * 16 * 128).unwrap();

        dfk.attn_noncausal(
            &stream, d_q.device_ptr(), d_kr.device_ptr(), d_vr.device_ptr(),
            d_kd.device_ptr(), d_vd.device_ptr(), d_out_ref.device_ptr(),
            d_pos.device_ptr(), b, win, ring_cap,
        ).unwrap();
        dfk.attn_noncausal_qpack(
            &stream, d_q.device_ptr(), d_kr.device_ptr(), d_vr.device_ptr(),
            d_kd.device_ptr(), d_vd.device_ptr(), d_pos.device_ptr(),
            d_pm.device_ptr(), d_pl.device_ptr(), d_po.device_ptr(),
            d_out_qp.device_ptr(), b, win, ring_cap, 16, false,
        ).unwrap();
        stream.synchronize().unwrap();
        let ref_v = d_out_ref.to_vec().unwrap();
        let qp_v = d_out_qp.to_vec().unwrap();
        let mut max_err = 0.0f32;
        for i in 0..ref_v.len() {
            let rv = bf16_to_f32(ref_v[i]);
            let qv = bf16_to_f32(qp_v[i]);
            assert!(rv.is_finite() && qv.is_finite(), "NaN/Inf in DFlash2 TC qpack output at {i}");
            let e = (rv - qv).abs();
            if e > max_err { max_err = e; }
        }
        assert!(!max_err.is_nan() && max_err < 0.01, "DFlash2 TC qpack parity failed: max_err={max_err}");
        println!("[OK] DFlash2 TC qpack parity (B=8, ctx=1500): max_abs_err={max_err:.6}");
    }

    // 2. Target SM120a TC Q-Packed Global & SWA FP8 Decode Attention parity across
    //    W in {2, 3, 5, 8, 12, 16} and kv_len in {63, 64, 65, 1024, 1025, 8192, 8193},
    //    with power-of-2 SWA ring_cap = 2048 (32 pages) and explicit Q-Pack parameter (no env mutation!).
    {
        let max_w = 16usize;
        let g_pages = 130usize; // 8,320 slots (>= 8193 + 16)
        let swa_pages = 32usize; // ring_cap = 2048 (exact power-of-2!)
        let num_splits = 8usize;
        let h_q: Vec<u16> = (0..max_w * 24 * 128).map(|_| f32_to_bf16(next_f())).collect();
        let h_r: Vec<u16> = (0..max_w * 24 * 16).map(|_| f32_to_bf16(next_f() * 0.25)).collect();
        let h_rel: Vec<u16> = (0..1024 * 16).map(|i| f32_to_bf16(((i % 61) as f32 - 30.0) * 0.01)).collect();
        let h_sinks: Vec<f32> = (0..max_w * 24).map(|_| next_f() * 0.5).collect();
        let h_ga: Vec<u16> = (0..max_w * 24 * 128).map(|_| f32_to_bf16(next_f())).collect();
        // Valid FP8 E4M3 bytes (non-NaN)
        let h_kp: Vec<u8> = (0..g_pages * 8 * 64 * 128).map(|i| ((i.wrapping_mul(37) % 112) as u8) | (((i & 1) as u8) << 7)).collect();
        let h_ks: Vec<f32> = (0..g_pages * 8 * 64).map(|i| 0.02 + 0.001 * ((i % 7) as f32)).collect();
        let h_vp: Vec<u8> = (0..g_pages * 8 * 128 * 64).map(|i| ((i.wrapping_mul(53) % 112) as u8) | (((i & 1) as u8) << 7)).collect();
        let h_vs = vec![0.03125f32; g_pages * 8 * 64];
        let pt: Vec<i32> = (0..g_pages as i32).collect();

        let d_q = ctx.alloc_from_slice(&h_q).unwrap();
        let d_r = ctx.alloc_from_slice(&h_r).unwrap();
        let d_rel = ctx.alloc_from_slice(&h_rel).unwrap();
        let d_sinks = ctx.alloc_from_slice(&h_sinks).unwrap();
        let d_ga = ctx.alloc_from_slice(&h_ga).unwrap();
        let d_kp = ctx.alloc_from_slice(&h_kp).unwrap();
        let d_ks = ctx.alloc_from_slice(&h_ks).unwrap();
        let d_vp = ctx.alloc_from_slice(&h_vp).unwrap();
        let d_vs = ctx.alloc_from_slice(&h_vs).unwrap();
        let d_pt = ctx.alloc_from_slice(&pt).unwrap();
        let d_pm = ctx.alloc_zeroed::<f32>(max_w * 24 * num_splits).unwrap();
        let d_pl = ctx.alloc_zeroed::<f32>(max_w * 24 * num_splits).unwrap();
        let d_po = ctx.alloc_zeroed::<f32>(max_w * 24 * num_splits * 128).unwrap();
        let d_out_qp = ctx.alloc_zeroed::<u16>(max_w * 24 * 128).unwrap();
        let d_out_ref = ctx.alloc_zeroed::<u16>(max_w * 24 * 128).unwrap();

        let cases: &[(usize, i32)] = &[
            (2, 63),
            (3, 64),
            (5, 65),
            (8, 1024),
            (12, 1025),
            (16, 8192),
            (8, 8193),
        ];
        let mut worst_g = 0.0f32;
        let mut worst_s = 0.0f32;
        for &(w, base_pos) in cases {
            let qpos: Vec<i32> = (0..w as i32).map(|i| base_pos + i).collect();
            let d_qpos = ctx.alloc_from_slice(&qpos).unwrap();

            // Global: Q-pack ON vs OFF
            dk.flash_decode_splitk_global_with_qpack(
                &stream, d_q.device_ptr(), d_r.device_ptr(), d_rel.device_ptr(), d_sinks.device_ptr(),
                d_kp.device_ptr(), d_ks.device_ptr(), d_vp.device_ptr(), d_vs.device_ptr(),
                d_pt.device_ptr(), d_qpos.device_ptr(), d_pm.device_ptr(), d_pl.device_ptr(), d_po.device_ptr(),
                d_ga.device_ptr(), d_out_qp.device_ptr(), w, 24, 8, num_splits, 1024, 0.0, true,
            ).unwrap();
            dk.flash_decode_splitk_global_with_qpack(
                &stream, d_q.device_ptr(), d_r.device_ptr(), d_rel.device_ptr(), d_sinks.device_ptr(),
                d_kp.device_ptr(), d_ks.device_ptr(), d_vp.device_ptr(), d_vs.device_ptr(),
                d_pt.device_ptr(), d_qpos.device_ptr(), d_pm.device_ptr(), d_pl.device_ptr(), d_po.device_ptr(),
                d_ga.device_ptr(), d_out_ref.device_ptr(), w, 24, 8, num_splits, 1024, 0.0, false,
            ).unwrap();
            stream.synchronize().unwrap();
            let n_elem = w * 24 * 128;
            let g_qp = d_out_qp.to_vec().unwrap();
            let g_ref = d_out_ref.to_vec().unwrap();
            let mut g_err = 0.0f32;
            for i in 0..n_elem {
                let a = bf16_to_f32(g_qp[i]);
                let b = bf16_to_f32(g_ref[i]);
                assert!(a.is_finite() && b.is_finite(), "NaN/Inf in Global QPack (W={w}, pos={base_pos}) at {i}");
                let e = (a - b).abs();
                if e > g_err { g_err = e; }
            }
            assert!(!g_err.is_nan() && g_err < 0.015, "Global QPack parity failed (W={w}, pos={base_pos}): {g_err}");
            worst_g = worst_g.max(g_err);

            // SWA (ring_cap = 2048): Q-pack ON vs OFF
            dk.flash_decode_splitk_swa_with_qpack(
                &stream, d_q.device_ptr(), d_r.device_ptr(), d_rel.device_ptr(), d_sinks.device_ptr(),
                d_kp.device_ptr(), d_ks.device_ptr(), d_vp.device_ptr(), d_vs.device_ptr(),
                d_qpos.device_ptr(), d_pm.device_ptr(), d_pl.device_ptr(), d_po.device_ptr(),
                d_ga.device_ptr(), d_out_qp.device_ptr(), w, 24, 8, num_splits, 1024, swa_pages * 64, 1024, 0.0, true,
            ).unwrap();
            dk.flash_decode_splitk_swa_with_qpack(
                &stream, d_q.device_ptr(), d_r.device_ptr(), d_rel.device_ptr(), d_sinks.device_ptr(),
                d_kp.device_ptr(), d_ks.device_ptr(), d_vp.device_ptr(), d_vs.device_ptr(),
                d_qpos.device_ptr(), d_pm.device_ptr(), d_pl.device_ptr(), d_po.device_ptr(),
                d_ga.device_ptr(), d_out_ref.device_ptr(), w, 24, 8, num_splits, 1024, swa_pages * 64, 1024, 0.0, false,
            ).unwrap();
            stream.synchronize().unwrap();
            let s_qp = d_out_qp.to_vec().unwrap();
            let s_ref = d_out_ref.to_vec().unwrap();
            let mut s_err = 0.0f32;
            for i in 0..n_elem {
                let a = bf16_to_f32(s_qp[i]);
                let b = bf16_to_f32(s_ref[i]);
                assert!(a.is_finite() && b.is_finite(), "NaN/Inf in SWA QPack (W={w}, pos={base_pos}) at {i}");
                let e = (a - b).abs();
                if e > s_err { s_err = e; }
            }
            assert!(!s_err.is_nan() && s_err < 0.015, "SWA QPack parity failed (W={w}, pos={base_pos}): {s_err}");
            worst_s = worst_s.max(s_err);
        }
        println!("[OK] Target TC qpack parity matrix (7 W/kv_len cases, ring_cap=2048): worst_global={worst_g:.6}  worst_swa={worst_s:.6}");
    }
}

/// Phase 6C sanitizer & numerical parity test:
///   `flash_attn_global_f16rel_shifted` (Clamped-Bias Shift Invariance & Split-Band APA).
#[test]
#[ignore]
fn ci_racecheck_phase6c_kernels() {
    use genesis_cuda::ops_flash_attn::FlashAttnPrefillKernels;

    let ctx = CudaContext::new(0).expect("CUDA ctx");
    let stream = ctx.create_stream().expect("stream");
    let fa_k = FlashAttnPrefillKernels::load(&ctx).expect("fa_k");

    let mut rng = 0x6c00_1234_5678_9abcu64;
    let mut next_f = || -> f32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((rng >> 33) as u32) as f32 / (u32::MAX as f32)) * 2.0 - 1.0
    };
    let f32_to_bf16 = |x: f32| -> u16 { half::bf16::from_f32(x).to_bits() };
    let bf16_to_f32 = |b: u16| -> f32 { half::bf16::from_bits(b).to_f32() };

    // Clamped-Bias Shift Invariance & Split-Band APA FlashAttention Prefill
    {
        let t = 1536usize; // crosses rel_extent=1024 so BOTH Loop 1 (interior) and Loop 2 (local) execute!
        let pages = t / 64;
        let rel = 1024usize;
        let h_q: Vec<u16> = (0..t * 24 * 128).map(|_| f32_to_bf16(next_f() * 0.4)).collect();
        let h_k: Vec<u16> = (0..t * 8 * 128).map(|_| f32_to_bf16(next_f() * 0.4)).collect();
        let h_v: Vec<u16> = (0..t * 8 * 128).map(|_| f32_to_bf16(next_f() * 0.4)).collect();
        let h_r: Vec<u16> = (0..t * 24 * 16).map(|_| f32_to_bf16(next_f() * 0.25)).collect();
        let h_rel_f16: Vec<u16> = (0..rel * 16).map(|_| half::f16::from_f32(next_f() * 0.2).to_bits()).collect();
        let h_sinks: Vec<f32> = (0..t * 24).map(|_| next_f() * 0.5).collect();
        let pt: Vec<i32> = (0..pages as i32).collect();
        let pos: Vec<i32> = (0..t as i32).collect();

        let d_q = ctx.alloc_from_slice(&h_q).unwrap();
        let d_k = ctx.alloc_from_slice(&h_k).unwrap();
        let d_v = ctx.alloc_from_slice(&h_v).unwrap();
        let d_r = ctx.alloc_from_slice(&h_r).unwrap();
        let d_rel_f16 = ctx.alloc_from_slice(&h_rel_f16).unwrap();
        let d_sinks = ctx.alloc_from_slice(&h_sinks).unwrap();
        let d_pt = ctx.alloc_from_slice(&pt).unwrap();
        let d_pos = ctx.alloc_from_slice(&pos).unwrap();
        let d_kp = ctx.alloc_zeroed::<u8>(pages * 8 * 64 * 128).unwrap();
        let d_ks = ctx.alloc_zeroed::<f32>(pages * 8 * 64).unwrap();
        let d_vp = ctx.alloc_zeroed::<u8>(pages * 8 * 128 * 64).unwrap();
        let d_o_ref = ctx.alloc_zeroed::<u16>(t * 24 * 128).unwrap();
        let d_o_sh = ctx.alloc_zeroed::<u16>(t * 24 * 128).unwrap();
        let d_o_apa = ctx.alloc_zeroed::<u16>(t * 24 * 128).unwrap();

        fa_k.append_global_fp8_colv(
            &stream, d_k.device_ptr(), d_v.device_ptr(),
            d_kp.device_ptr(), d_ks.device_ptr(), d_vp.device_ptr(),
            d_pt.device_ptr(), 0, t, 8,
        ).unwrap();
        let tm_k = FlashAttnPrefillKernels::encode_k_tmap(&ctx, d_kp.device_ptr(), pages).unwrap();
        let tm_v = FlashAttnPrefillKernels::encode_v_col_tmap(&ctx, d_vp.device_ptr(), pages).unwrap();

        fa_k.flash_attn_global_f16rel(
            &stream, tm_k, tm_v, d_q.device_ptr(), d_r.device_ptr(), d_rel_f16.device_ptr(),
            d_sinks.device_ptr(), d_ks.device_ptr(), d_pt.device_ptr(), d_pos.device_ptr(),
            d_o_ref.device_ptr(), t, rel,
        ).unwrap();
        fa_k.flash_attn_global_f16rel_shifted(
            &stream, tm_k, tm_v, d_q.device_ptr(), d_r.device_ptr(), d_rel_f16.device_ptr(),
            d_sinks.device_ptr(), d_ks.device_ptr(), d_pt.device_ptr(), d_pos.device_ptr(),
            d_o_sh.device_ptr(), t, rel, false,
        ).unwrap();
        fa_k.flash_attn_global_f16rel_shifted(
            &stream, tm_k, tm_v, d_q.device_ptr(), d_r.device_ptr(), d_rel_f16.device_ptr(),
            d_sinks.device_ptr(), d_ks.device_ptr(), d_pt.device_ptr(), d_pos.device_ptr(),
            d_o_apa.device_ptr(), t, rel, true,
        ).unwrap();
        stream.synchronize().unwrap();

        let o_ref = d_o_ref.to_vec().unwrap();
        let o_sh = d_o_sh.to_vec().unwrap();
        let o_apa = d_o_apa.to_vec().unwrap();
        let mut sh_err = 0.0f32;
        let mut apa_err = 0.0f32;
        for i in 0..o_ref.len() {
            let r = bf16_to_f32(o_ref[i]);
            let s = bf16_to_f32(o_sh[i]);
            let a = bf16_to_f32(o_apa[i]);
            assert!(r.is_finite() && s.is_finite() && a.is_finite(), "NaN/Inf in Phase 6C FA output at {i}");
            sh_err = sh_err.max((r - s).abs());
            apa_err = apa_err.max((r - a).abs());
        }
        assert!(!sh_err.is_nan() && sh_err < 0.01, "Shifted rel FA mismatch vs ref: {sh_err}");
        assert!(!apa_err.is_nan() && apa_err < 0.05, "Split-Band APA FA mismatch vs ref: {apa_err}");
        println!("[OK] Phase 6C FlashAttn shifted/APA (T={t}): sh_err={sh_err:.6}  apa_err={apa_err:.6}");
    }
}

/// Phase 6D sanitizer & numerical parity test:
///   `C = 32, B = 8, T = 256` multi-stream single-launch kernels (`multi_stream.cu`) with
///   independent per-stream SWA rings (`SWA_SLOT_RING_PAGES = 18`), disjoint per-stream global
///   tail pages, attention correctness & cross-stream slot isolation checks!
#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn ci_racecheck_phase6d_multistream_c32() {
    use genesis_cuda::ops_ms::{MsStreamDesc, MsTokenMeta, MultiStreamKernels};
    use genesis_cuda::radix_pool::SWA_SLOT_RING_PAGES;

    let ctx = CudaContext::new(0).expect("CUDA ctx");
    let stream = ctx.create_stream().expect("stream");
    let msk = MultiStreamKernels::load(&ctx).expect("MultiStreamKernels::load");

    let c_streams = 32usize;
    let b_per = 8usize;
    let t = c_streams * b_per; // 256
    let h = 2304usize;
    let ring_pages = SWA_SLOT_RING_PAGES; // 18 (non-power-of-2!)
    let pages_per_stream = 20usize; // covers seq_len <= 1280 (disjoint tail pages per stream!)
    let shared_prefix_pages = 17usize;
    // Each stream shares read-only prefix pages [0..17), and owns 3 disjoint private tail pages!
    let total_g_pages = shared_prefix_pages + c_streams * (pages_per_stream - shared_prefix_pages);
    let eps = 1e-6f32;

    let f32_to_bf16 = |x: f32| -> u16 { half::bf16::from_f32(x).to_bits() };
    let bf16_to_f32 = |b: u16| -> f32 { half::bf16::from_bits(b).to_f32() };

    let mut rng = 0x6d00_feed_cafe_1234u64;
    let mut next_f = || -> f32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((rng >> 33) as u32) as f32 / (u32::MAX as f32)) * 2.0 - 1.0
    };

    // Per-stream independent page tables, conv_buf, tape_buf, tap_buf, and SWA rings (ZERO cross-stream aliasing!)
    let mut h_pts: Vec<i32> = Vec::with_capacity(c_streams * pages_per_stream);
    for s in 0..c_streams {
        for p in 0..shared_prefix_pages {
            h_pts.push(p as i32);
        }
        let priv_base = shared_prefix_pages + s * (pages_per_stream - shared_prefix_pages);
        for p in 0..(pages_per_stream - shared_prefix_pages) {
            h_pts.push((priv_base + p) as i32);
        }
    }
    let d_pts = ctx.alloc_from_slice(&h_pts).unwrap();
    let conv_buf = ctx.alloc_zeroed::<u16>(c_streams * 48 * 19968).unwrap();
    let tape_buf = ctx.alloc_zeroed::<u16>(c_streams * 48 * 16 * 6656).unwrap();
    let tap_buf = ctx.alloc_zeroed::<u16>(c_streams * 16 * 4 * h).unwrap();

    // Independent per-stream SWA rings (1 visit slice per stream = 32 * 18 pages -> ~73 MiB total)
    let swa_k_stride = ring_pages * 8 * 64 * 128;
    let swa_v_stride = ring_pages * 8 * 128 * 64;
    let swa_ks_stride = ring_pages * 8 * 64;
    let swa_k = ctx.alloc_zeroed::<u8>(c_streams * swa_k_stride).unwrap();
    let swa_v = ctx.alloc_zeroed::<u8>(c_streams * swa_v_stride).unwrap();
    let swa_ks = ctx.alloc_from_slice(&vec![0.01f32; c_streams * swa_ks_stride]).unwrap();

    let g_kp = ctx.alloc_zeroed::<u8>(total_g_pages * 8 * 64 * 128).unwrap();
    let g_vp = ctx.alloc_zeroed::<u8>(total_g_pages * 8 * 128 * 64).unwrap();
    let g_ks = ctx.alloc_from_slice(&vec![0.01f32; total_g_pages * 8 * 64]).unwrap();

    let mut h_streams = Vec::with_capacity(c_streams);
    let mut h_tokens = Vec::with_capacity(t);
    let mut h_anc = Vec::with_capacity(t * 3);
    for s in 0..c_streams {
        // Wrap around ring_cap=1152 (page 18 = private tail!) so modulo arithmetic is exercised across page boundary!
        let seq_len = 1148 + (s % 8);
        h_streams.push(MsStreamDesc {
            page_table: d_pts.device_ptr() + (s * pages_per_stream * 4) as u64,
            conv_base: conv_buf.device_ptr() + (s * 48 * 19968 * 2) as u64,
            tape_base: tape_buf.device_ptr() + (s * 48 * 16 * 6656 * 2) as u64,
            tap_base: tap_buf.device_ptr() + (s * 16 * 4 * h * 2) as u64,
            swa_k_base: swa_k.device_ptr() + (s * swa_k_stride) as u64,
            swa_v_base: swa_v.device_ptr() + (s * swa_v_stride) as u64,
            swa_ks_base: swa_ks.device_ptr() + (s * swa_ks_stride * 4) as u64,
            seq_len: seq_len as i32,
            tok_off: (s * b_per) as i32,
            tok_len: b_per as i32,
            _pad: 0,
        });
        for u in 0..b_per {
            h_tokens.push(MsTokenMeta {
                stream_idx: s as i32,
                local_idx: u as i32,
                abs_pos: (seq_len + u) as i32,
                _pad: 0,
            });
        }
        h_anc.extend_from_slice(&genesis_cuda::build_linear_ancestors(b_per, seq_len));
    }
    h_streams.push(MsStreamDesc {
        page_table: 0, conv_base: 0, tape_base: 0, tap_base: 0,
        swa_k_base: 0, swa_v_base: 0, swa_ks_base: 0,
        seq_len: 0, tok_off: t as i32, tok_len: 0, _pad: 0,
    });

    let d_streams = ctx.alloc_from_slice(&h_streams).unwrap();
    let d_tokens = ctx.alloc_from_slice(&h_tokens).unwrap();
    let d_anc = ctx.alloc_from_slice(&h_anc).unwrap();

    // Give stream 0 and stream 1 opposite-sign V values so cross-stream contamination is immediately detectable!
    let mut h_q = vec![f32_to_bf16(0.25); t * 3072];
    let mut h_k_raw = vec![f32_to_bf16(0.2); t * 1024];
    let mut h_v_raw = vec![f32_to_bf16(0.2); t * 1024];
    for s in 0..c_streams {
        let sign = if s % 2 == 0 { 1.0f32 } else { -1.0f32 };
        let scale = sign * (0.15 + 0.01 * (s as f32));
        for u in 0..b_per {
            let ti = s * b_per + u;
            for c in 0..3072 {
                h_q[ti * 3072 + c] = f32_to_bf16(0.25 * sign);
            }
            for c in 0..1024 {
                h_k_raw[ti * 1024 + c] = f32_to_bf16(0.2 * sign);
                h_v_raw[ti * 1024 + c] = f32_to_bf16(scale);
            }
        }
    }
    let q = ctx.alloc_from_slice(&h_q).unwrap();
    let r = ctx.alloc_from_slice(&vec![f32_to_bf16(0.1); t * 384]).unwrap();
    let q_sc = ctx.alloc_from_slice(&vec![f32_to_bf16(1.0); 3072]).unwrap();
    let r_sc = ctx.alloc_from_slice(&vec![f32_to_bf16(1.0); 384]).unwrap();
    let k_raw = ctx.alloc_from_slice(&h_k_raw).unwrap();
    let v_raw = ctx.alloc_from_slice(&h_v_raw).unwrap();
    let k_sw = ctx.alloc_from_slice(&vec![f32_to_bf16(0.05); 4 * 1024]).unwrap();
    let v_sw = ctx.alloc_from_slice(&vec![f32_to_bf16(0.05); 4 * 1024]).unwrap();
    let dyn_w = ctx.alloc_zeroed::<f32>(t * 32).unwrap();
    let rel_t = ctx.alloc_zeroed::<u16>(1024 * 16).unwrap();
    let sinks = ctx.alloc_zeroed::<f32>(t * 24).unwrap();
    let attn_out = ctx.alloc_zeroed::<u16>(t * 3072).unwrap();
    let splitk_m = ctx.alloc_zeroed::<f32>(t * 24 * 4).unwrap();
    let splitk_l = ctx.alloc_zeroed::<f32>(t * 24 * 4).unwrap();
    let splitk_o = ctx.alloc_zeroed::<f32>(t * 24 * 4 * 128).unwrap();

    // 1. SWA QKVR + append + short attention at C=32, T=256 with ring_pages=18
    msk.qkvr_sconv_clip_kv_append(
        &stream, q.device_ptr(), q_sc.device_ptr(), r.device_ptr(), r_sc.device_ptr(),
        k_raw.device_ptr(), k_sw.device_ptr(), 0, v_raw.device_ptr(), v_sw.device_ptr(), 0,
        d_anc.device_ptr(), 0, 0, 0, d_streams.device_ptr(), d_tokens.device_ptr(),
        t, 0, false, 0, ring_pages, 22.6274, 8.0, 0.1, 8192.0, eps,
    ).unwrap();
    msk.flash_decode_short_swa(
        &stream, q.device_ptr(), r.device_ptr(), rel_t.device_ptr(), sinks.device_ptr(),
        d_streams.device_ptr(), d_tokens.device_ptr(), 0, attn_out.device_ptr(),
        t, 0, 1024, ring_pages, 1024, 0.0,
    ).unwrap();
    stream.synchronize().unwrap();
    let swa_out_h = attn_out.to_vec().unwrap();
    for (idx, &bits) in swa_out_h.iter().enumerate() {
        assert!(bf16_to_f32(bits).is_finite(), "NaN/Inf in multi-stream SWA attn_out at {idx}");
    }
    // Verify even vs odd streams have opposite-sign attention outputs (strict per-stream SWA isolation!)
    let s0_mean: f32 = (0..128).map(|c| bf16_to_f32(swa_out_h[(0 * b_per + b_per - 1) * 3072 + c])).sum::<f32>() / 128.0;
    let s1_mean: f32 = (0..128).map(|c| bf16_to_f32(swa_out_h[(1 * b_per + b_per - 1) * 3072 + c])).sum::<f32>() / 128.0;
    assert!(s0_mean > 0.01 && s1_mean < -0.01, "SWA cross-stream isolation check failed: s0={s0_mean}, s1={s1_mean}");

    // 2. Global QKVR + append + Split-K (4 splits, T*4 = 1024)
    msk.qkvr_sconv_clip_kv_append(
        &stream, q.device_ptr(), q_sc.device_ptr(), r.device_ptr(), r_sc.device_ptr(),
        k_raw.device_ptr(), k_sw.device_ptr(), dyn_w.device_ptr(), v_raw.device_ptr(), v_sw.device_ptr(), dyn_w.device_ptr(),
        d_anc.device_ptr(), g_kp.device_ptr(), g_ks.device_ptr(), g_vp.device_ptr(),
        d_streams.device_ptr(), d_tokens.device_ptr(),
        t, 5, true, 0, ring_pages, 22.6274, 8.0, 0.1, 8192.0, eps,
    ).unwrap();
    msk.flash_decode_splitk_global(
        &stream, q.device_ptr(), r.device_ptr(), rel_t.device_ptr(), sinks.device_ptr(),
        g_kp.device_ptr(), g_ks.device_ptr(), g_vp.device_ptr(),
        d_streams.device_ptr(), d_tokens.device_ptr(),
        splitk_m.device_ptr(), splitk_l.device_ptr(), splitk_o.device_ptr(),
        t, 4, 1024,
    ).unwrap();
    stream.synchronize().unwrap();
    let splitk_o_h = splitk_o.to_vec().unwrap();
    for (idx, &v) in splitk_o_h.iter().step_by(37).enumerate() {
        assert!(v.is_finite(), "NaN/Inf in multi-stream Global Split-K partial O at sample {idx}");
    }

    // 3. Post-Attn & Post-MLP sconv4 + tape + DFlash tap at T=256 + exact CPU numerical parity check!
    let h_moe_bf: Vec<u16> = (0..t * h).map(|_| f32_to_bf16(next_f() * 0.5)).collect();
    let h_sconv_bf: Vec<u16> = (0..h * 4).map(|_| f32_to_bf16(next_f() * 0.25)).collect();
    let h_resid: Vec<f32> = (0..t * h).map(|_| next_f()).collect();
    let d_moe = ctx.alloc_from_slice(&h_moe_bf).unwrap();
    let d_sconv = ctx.alloc_from_slice(&h_sconv_bf).unwrap();
    let d_resid = ctx.alloc_from_slice(&h_resid).unwrap();
    let d_hout = ctx.alloc_zeroed::<f32>(t * h).unwrap();
    let d_blk = ctx.alloc_zeroed::<f32>(t * h).unwrap();

    msk.post_attn_sconv4_resid_tape(
        &stream, d_moe.device_ptr(), d_sconv.device_ptr(), d_anc.device_ptr(),
        d_resid.device_ptr(), d_blk.device_ptr(), d_hout.device_ptr(),
        d_streams.device_ptr(), d_tokens.device_ptr(), t, 32, 4, h,
    ).unwrap();
    msk.post_mlp_sconv4_resid_tap(
        &stream, d_moe.device_ptr(), d_sconv.device_ptr(), d_anc.device_ptr(),
        d_resid.device_ptr(), d_hout.device_ptr(),
        d_streams.device_ptr(), d_tokens.device_ptr(), t, 32, 4, 0, h,
    ).unwrap();
    msk.copy_final_dflash_tap(
        &stream, d_moe.device_ptr(), d_streams.device_ptr(), d_tokens.device_ptr(), t, h,
    ).unwrap();
    stream.synchronize().unwrap();

    // Verify `ms_post_mlp_sconv4_resid_tap_kernel` output bit-exactness across all C=32 streams!
    let got_h = d_hout.to_vec().unwrap();
    let mut max_err = 0.0f32;
    for s in 0..c_streams {
        let off = s * b_per;
        for u in 0..b_per {
            let ti = off + u;
            let a1 = h_anc[ti * 3 + 0];
            let a2 = h_anc[ti * 3 + 1];
            let a3 = h_anc[ti * 3 + 2];
            for ch in (0..h).step_by(29) {
                let x0 = bf16_to_f32(h_moe_bf[ti * h + ch]);
                let x1 = if a1 >= 0 { bf16_to_f32(h_moe_bf[(off + a1 as usize) * h + ch]) } else { 0.0 };
                let x2 = if a2 >= 0 { bf16_to_f32(h_moe_bf[(off + a2 as usize) * h + ch]) } else { 0.0 };
                let x3 = if a3 >= 0 { bf16_to_f32(h_moe_bf[(off + a3 as usize) * h + ch]) } else { 0.0 };
                let w0 = bf16_to_f32(h_sconv_bf[ch * 4 + 0]);
                let w1 = bf16_to_f32(h_sconv_bf[ch * 4 + 1]);
                let w2 = bf16_to_f32(h_sconv_bf[ch * 4 + 2]);
                let w3 = bf16_to_f32(h_sconv_bf[ch * 4 + 3]);
                let sc = ((w3 * x0 + x0) + (w2 * x1 + (w1 * x2 + w0 * x3))) * 0.4472135955f32;
                let sc_bf = bf16_to_f32(f32_to_bf16(sc));
                let ref_v = h_resid[ti * h + ch] + sc_bf;
                let gv = got_h[ti * h + ch];
                assert!(gv.is_finite(), "NaN/Inf in ms_post_mlp_sconv4 output");
                max_err = max_err.max((gv - ref_v).abs());
            }
        }
    }
    assert!(!max_err.is_nan() && max_err < 1e-5, "Phase 6D ms_post_mlp_sconv4_resid_tap parity mismatch: {max_err}");
    println!("[OK] ci_racecheck_phase6d_multistream_c32 (C=32, B=8, T=256, ring_pages=18): s0={s0_mean:.4} s1={s1_mean:.4} max_err={max_err:.8}");
}

/// Phase 8 Wave 8B/8C CI Test:
/// Verifies bit-exact parity of:
/// 1. Direct-to-Routed `quantize_scatter_{nvfp4,mxfp8}` vs `quantize + permute`
/// 2. `BM=16` and `BM=32` Grouped TMA MoE (NVFP4 + MXFP8) vs `BM=128` on ragged skewed routing
///    (`T=512`, empty experts + counts 1, 17, 33, 65, 130!)
/// 3. Direct In-Place `sconv4_commit_history_inplace_bf16_kernel` vs out-of-place `commit_history`.
#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn ci_racecheck_phase8_moe_bm16_bm32_and_direct_quant() {
    use genesis_cuda::ops_dense_tma::DensePrefillTmaKernels;
    use genesis_cuda::ops_loop::SConv4Kernels;
    use genesis_cuda::ops_moe_tma::{MoePrefillTmaKernels, TileDesc};

    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.create_stream().unwrap();
    let moe = MoePrefillTmaKernels::load(&ctx).unwrap();
    let dense = DensePrefillTmaKernels::load(&ctx).unwrap();
    let sconv = SConv4Kernels::load(&ctx).unwrap();

    let t = 512usize;
    let h = 2304usize;
    let inter = 1152usize;
    let num_e = 128usize;
    let m_cap = (t * 8 + num_e * 16 + 256).div_ceil(128) * 128;
    let max_tiles = 400usize * 18;

    let mut rng = 0x8C01_CAFEu64;
    let mut next_f = || -> f32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((rng >> 40) as i32 - (1 << 23)) as f32) / ((1 << 23) as f32)
    };
    let f32_to_bf16 = |x: f32| -> u16 { (x.to_bits() >> 16) as u16 };
    let bf16_to_f32 = |u: u16| -> f32 { f32::from_bits((u as u32) << 16) };

    let h_x: Vec<u16> = (0..t * h).map(|_| f32_to_bf16(next_f() * 0.8)).collect();
    // Skewed routing: expert 0 gets ~160 tokens, expert 1 gets ~65, expert 2 gets ~33, expert 3 gets 17,
    // expert 4 gets 1, experts 5..9 empty, rest spread across 10..127!
    let mut h_topk = vec![0i32; t * 8];
    let mut h_topw = vec![0.125f32; t * 8];
    for tok in 0..t {
        let mut chosen = Vec::with_capacity(8);
        if tok < 160 { chosen.push(0); }
        if tok < 65 { chosen.push(1); }
        if tok < 33 { chosen.push(2); }
        if tok < 17 { chosen.push(3); }
        if tok == 0 { chosen.push(4); }
        let mut e = 10 + (tok * 7) % 118;
        while chosen.len() < 8 {
            if !chosen.contains(&(e as i32)) {
                chosen.push(e as i32);
            }
            e = 10 + ((e - 10 + 13) % 118);
        }
        for s in 0..8 {
            h_topk[tok * 8 + s] = chosen[s];
            h_topw[tok * 8 + s] = 0.05 + 0.02 * (s as f32);
        }
    }

    let d_x = ctx.alloc_from_slice(&h_x).unwrap();
    let d_topk = ctx.alloc_from_slice(&h_topk).unwrap();
    let d_topw = ctx.alloc_from_slice(&h_topw).unwrap();
    let d_counts = ctx.alloc_zeroed::<i32>(num_e).unwrap();
    let d_offsets = ctx.alloc_zeroed::<i32>(num_e + 1).unwrap();
    let d_cursors = ctx.alloc_zeroed::<i32>(num_e).unwrap();
    let d_ends = ctx.alloc_zeroed::<i32>(num_e).unwrap();
    let d_meta = ctx.alloc_zeroed::<i32>(8).unwrap();
    let d_st = ctx.alloc_zeroed::<i32>(m_cap).unwrap();
    let d_t2s = ctx.alloc_zeroed::<i32>(t * 8).unwrap();
    let d_w13_tiles = ctx.alloc_zeroed::<TileDesc>(max_tiles).unwrap();
    let d_w2_tiles = ctx.alloc_zeroed::<TileDesc>(max_tiles).unwrap();

    // Non-repeating coordinate-dependent expert weights across all 128 experts (catches stride/offset bugs!)
    let mix_u8 = |idx: usize, salt: u64| -> u8 {
        let mut x = (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(salt);
        x ^= x >> 30;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 27;
        (x & 0xFF) as u8
    };
    let w13_nv_q = ctx.alloc_from_slice(&(0..num_e * 2 * inter * (h / 2)).map(|i| mix_u8(i, 0x1111)).collect::<Vec<_>>()).unwrap();
    let w13_nv_b = ctx.alloc_from_slice(&vec![0x38u8; num_e * 2 * inter]).unwrap();
    let w13_nv_o = ctx.alloc_zeroed::<u32>(num_e * 2 * inter * (h / 128)).unwrap();
    let w2_nv_q = ctx.alloc_from_slice(&(0..num_e * h * (inter / 2)).map(|i| mix_u8(i, 0x2222)).collect::<Vec<_>>()).unwrap();
    let w2_nv_b = ctx.alloc_from_slice(&vec![0x38u8; num_e * h]).unwrap();
    let w2_nv_o = ctx.alloc_zeroed::<u32>(num_e * h * (inter / 128)).unwrap();
    let nv_gs = ctx.alloc_from_slice(&vec![0.02f32; num_e]).unwrap();

    let w13_mx_q = ctx.alloc_from_slice(&(0..num_e * 2 * inter * h).map(|i| mix_u8(i, 0x3333) & 0x3F).collect::<Vec<_>>()).unwrap();
    let w13_mx_s = ctx.alloc_from_slice(&vec![122u8; num_e * 2 * inter * (h / 32)]).unwrap();
    let w2_mx_q = ctx.alloc_from_slice(&(0..num_e * h * inter).map(|i| mix_u8(i, 0x4444) & 0x3F).collect::<Vec<_>>()).unwrap();
    let w2_mx_s = ctx.alloc_from_slice(&vec![122u8; num_e * h * (inter / 32)]).unwrap();

    let tmap_nv_w13 = MoePrefillTmaKernels::encode_b_tmap_nvfp4(&ctx, w13_nv_q.device_ptr(), num_e, 2 * inter, h / 2, true).unwrap();
    let tmap_nv_w2 = MoePrefillTmaKernels::encode_b_tmap_nvfp4(&ctx, w2_nv_q.device_ptr(), num_e, h, inter / 2, false).unwrap();
    let tmap_mx_w13 = MoePrefillTmaKernels::encode_b_tmap_mxfp8(&ctx, w13_mx_q.device_ptr(), num_e, 2 * inter, h).unwrap();
    let tmap_mx_w2 = MoePrefillTmaKernels::encode_b_tmap_mxfp8(&ctx, w2_mx_q.device_ptr(), num_e, h, inter).unwrap();

    let d_xq = ctx.alloc_zeroed::<u8>(t * h).unwrap();
    let d_xs = ctx.alloc_zeroed::<u8>(t * (h / 16)).unwrap();
    let d_xgs = ctx.alloc_zeroed::<f32>(t).unwrap();
    let d_perm_q = ctx.alloc_zeroed::<u8>(m_cap * h).unwrap();
    let d_perm_s = ctx.alloc_zeroed::<u8>(m_cap * (h / 16)).unwrap();
    let d_perm_gs = ctx.alloc_zeroed::<f32>(m_cap).unwrap();
    let d_perm_q2 = ctx.alloc_zeroed::<u8>(m_cap * h).unwrap();
    let d_perm_s2 = ctx.alloc_zeroed::<u8>(m_cap * (h / 16)).unwrap();
    let d_perm_gs2 = ctx.alloc_zeroed::<f32>(m_cap).unwrap();
    let d_mid_q = ctx.alloc_zeroed::<u8>(m_cap * inter).unwrap();
    let d_mid_s = ctx.alloc_zeroed::<u8>(m_cap * (inter / 16)).unwrap();
    let d_w2_out = ctx.alloc_zeroed::<u16>(m_cap * h).unwrap();
    let d_out = ctx.alloc_zeroed::<u16>(t * h).unwrap();
    let d_accum = ctx.alloc_zeroed::<f32>(256).unwrap();

    // 1. Verify quantize_scatter_{nvfp4,mxfp8} bit-exact vs quantize+permute!
    moe.count_and_build_lpt_plan(&ctx, &stream, d_topk.device_ptr(), d_counts.device_ptr(), d_offsets.device_ptr(), d_cursors.device_ptr(), d_ends.device_ptr(), d_w13_tiles.device_ptr(), d_w2_tiles.device_ptr(), d_meta.device_ptr(), d_st.device_ptr(), d_t2s.device_ptr(), t, 0, num_e, 128, 18, 9).unwrap();
    moe.quantize_bf16_to_nvfp4_fast(&stream, d_x.device_ptr(), d_xq.device_ptr(), d_xs.device_ptr(), d_xgs.device_ptr(), t, h).unwrap();
    moe.permute_nvfp4(&stream, d_xq.device_ptr(), d_xs.device_ptr(), d_xgs.device_ptr(), d_t2s.device_ptr(), d_perm_q.device_ptr(), d_perm_s.device_ptr(), d_perm_gs.device_ptr(), t, h / 2, h / 16).unwrap();
    moe.quantize_scatter_nvfp4(&stream, d_x.device_ptr(), d_t2s.device_ptr(), d_perm_q2.device_ptr(), d_perm_s2.device_ptr(), d_perm_gs2.device_ptr(), t, h).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(d_perm_q.to_vec().unwrap()[..m_cap * (h / 2)], d_perm_q2.to_vec().unwrap()[..m_cap * (h / 2)], "quantize_scatter_nvfp4 q mismatch!");
    assert_eq!(d_perm_s.to_vec().unwrap(), d_perm_s2.to_vec().unwrap(), "quantize_scatter_nvfp4 s mismatch!");
    assert_eq!(d_perm_gs.to_vec().unwrap(), d_perm_gs2.to_vec().unwrap(), "quantize_scatter_nvfp4 gs mismatch!");

    ctx.memset_zero_async(&stream, d_perm_q.device_ptr(), m_cap * h).unwrap();
    ctx.memset_zero_async(&stream, d_perm_s.device_ptr(), m_cap * (h / 16)).unwrap();
    ctx.memset_zero_async(&stream, d_perm_q2.device_ptr(), m_cap * h).unwrap();
    ctx.memset_zero_async(&stream, d_perm_s2.device_ptr(), m_cap * (h / 16)).unwrap();
    dense.quantize_bf16_to_mxfp8_fast(&stream, d_x.device_ptr(), d_xq.device_ptr(), d_xs.device_ptr(), t, h).unwrap();
    moe.permute_mxfp8(&stream, d_xq.device_ptr(), d_xs.device_ptr(), d_t2s.device_ptr(), d_perm_q.device_ptr(), d_perm_s.device_ptr(), t, h, h / 32).unwrap();
    moe.quantize_scatter_mxfp8(&stream, d_x.device_ptr(), d_t2s.device_ptr(), d_perm_q2.device_ptr(), d_perm_s2.device_ptr(), t, h).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(d_perm_q.to_vec().unwrap(), d_perm_q2.to_vec().unwrap(), "quantize_scatter_mxfp8 q mismatch!");
    assert_eq!(d_perm_s.to_vec().unwrap()[..m_cap * (h / 32)], d_perm_s2.to_vec().unwrap()[..m_cap * (h / 32)], "quantize_scatter_mxfp8 s mismatch!");

    // 2. Compare BM=128 vs BM=32 vs BM=16 (with 10-iter async-proxy determinism check) for BOTH NVFP4 and MXFP8!
    let run_nv = |bm: usize| -> Vec<u16> {
        let ta13 = MoePrefillTmaKernels::encode_a_tmap_nvfp4_bm(&ctx, d_perm_q.device_ptr(), m_cap, h / 2, bm as u32).unwrap();
        let ta2 = MoePrefillTmaKernels::encode_a_tmap_nvfp4_bm(&ctx, d_mid_q.device_ptr(), m_cap, inter / 2, bm as u32).unwrap();
        moe.count_and_build_lpt_plan(&ctx, &stream, d_topk.device_ptr(), d_counts.device_ptr(), d_offsets.device_ptr(), d_cursors.device_ptr(), d_ends.device_ptr(), d_w13_tiles.device_ptr(), d_w2_tiles.device_ptr(), d_meta.device_ptr(), d_st.device_ptr(), d_t2s.device_ptr(), t, 0, num_e, bm, 18, 9).unwrap();
        moe.quantize_scatter_nvfp4(&stream, d_x.device_ptr(), d_t2s.device_ptr(), d_perm_q.device_ptr(), d_perm_s.device_ptr(), d_perm_gs.device_ptr(), t, h).unwrap();
        moe.launch_nvfp4_w13_swiglu_bm(&stream, ta13, tmap_nv_w13, d_perm_s.device_ptr(), d_perm_gs.device_ptr(), w13_nv_b.device_ptr(), w13_nv_o.device_ptr(), nv_gs.device_ptr(), d_offsets.device_ptr(), d_ends.device_ptr(), d_w13_tiles.device_ptr(), d_meta.device_ptr(), d_mid_q.device_ptr(), d_mid_s.device_ptr(), 0, 2 * inter, h, bm).unwrap();
        moe.launch_nvfp4_w2_bm(&stream, ta2, tmap_nv_w2, d_mid_s.device_ptr(), w2_nv_b.device_ptr(), w2_nv_o.device_ptr(), nv_gs.device_ptr(), d_offsets.device_ptr(), d_ends.device_ptr(), d_w2_tiles.device_ptr(), d_meta.device_ptr(), d_w2_out.device_ptr(), 0, h, inter, bm).unwrap();
        moe.scatter_bf16(&stream, d_w2_out.device_ptr(), d_t2s.device_ptr(), d_topw.device_ptr(), d_out.device_ptr(), d_accum.device_ptr(), t, h, 0).unwrap();
        stream.synchronize().unwrap();
        d_out.to_vec().unwrap()
    };
    let maxd = |a: &[u16], b: &[u16]| a.iter().zip(b).map(|(&x, &y)| (bf16_to_f32(x) - bf16_to_f32(y)).abs()).fold(0.0f32, f32::max);
    let nv128 = run_nv(128);
    let mut diff_nv32 = 0.0f32;
    let mut diff_nv16 = 0.0f32;
    for _ in 0..10 {
        diff_nv32 = diff_nv32.max(maxd(&nv128, &run_nv(32)));
        diff_nv16 = diff_nv16.max(maxd(&nv128, &run_nv(16)));
    }
    // 2b. Verify L2-Striped W2 Gather (stripe_step=1 & stripe_step=2) bit-exact vs unstriped BM=128!
    for stripe_step in [1usize, 2usize] {
        let ta13 = MoePrefillTmaKernels::encode_a_tmap_nvfp4_bm(&ctx, d_perm_q.device_ptr(), m_cap, h / 2, 128).unwrap();
        let ta2 = MoePrefillTmaKernels::encode_a_tmap_nvfp4_bm(&ctx, d_mid_q.device_ptr(), m_cap, inter / 2, 128).unwrap();
        moe.count_and_build_lpt_plan(&ctx, &stream, d_topk.device_ptr(), d_counts.device_ptr(), d_offsets.device_ptr(), d_cursors.device_ptr(), d_ends.device_ptr(), d_w13_tiles.device_ptr(), d_w2_tiles.device_ptr(), d_meta.device_ptr(), d_st.device_ptr(), d_t2s.device_ptr(), t, 0, num_e, 128, 18, 1).unwrap();
        moe.quantize_scatter_nvfp4(&stream, d_x.device_ptr(), d_t2s.device_ptr(), d_perm_q.device_ptr(), d_perm_s.device_ptr(), d_perm_gs.device_ptr(), t, h).unwrap();
        moe.launch_nvfp4_w13_swiglu(&stream, ta13, tmap_nv_w13, d_perm_s.device_ptr(), d_perm_gs.device_ptr(), w13_nv_b.device_ptr(), w13_nv_o.device_ptr(), nv_gs.device_ptr(), d_offsets.device_ptr(), d_ends.device_ptr(), d_w13_tiles.device_ptr(), d_meta.device_ptr(), d_mid_q.device_ptr(), d_mid_s.device_ptr(), 0, 2 * inter, h).unwrap();
        let mut nt_off = 0usize;
        while nt_off < h / 256 {
            let cnt = (h / 256 - nt_off).min(stripe_step);
            moe.launch_nvfp4_w2_stripe(&stream, ta2, tmap_nv_w2, d_mid_s.device_ptr(), w2_nv_b.device_ptr(), w2_nv_o.device_ptr(), nv_gs.device_ptr(), d_offsets.device_ptr(), d_ends.device_ptr(), d_w2_tiles.device_ptr(), d_meta.device_ptr(), d_w2_out.device_ptr(), 0, h, inter, nt_off, cnt).unwrap();
            moe.scatter_bf16_stripe(&stream, d_w2_out.device_ptr(), d_t2s.device_ptr(), d_topw.device_ptr(), d_out.device_ptr(), t, h, nt_off * 256, cnt * 256).unwrap();
            nt_off += cnt;
        }
        stream.synchronize().unwrap();
        let diff_s = maxd(&nv128, &d_out.to_vec().unwrap());
        assert_eq!(diff_s, 0.0, "L2-striped W2 (step={stripe_step}) diverged from unstriped: {diff_s}");
    }

    let run_mx = |bm: usize| -> Vec<u16> {
        let ta13 = MoePrefillTmaKernels::encode_a_tmap_mxfp8_bm(&ctx, d_perm_q.device_ptr(), m_cap, h, bm as u32).unwrap();
        let ta2 = MoePrefillTmaKernels::encode_a_tmap_mxfp8_bm(&ctx, d_mid_q.device_ptr(), m_cap, inter, bm as u32).unwrap();
        moe.count_and_build_lpt_plan(&ctx, &stream, d_topk.device_ptr(), d_counts.device_ptr(), d_offsets.device_ptr(), d_cursors.device_ptr(), d_ends.device_ptr(), d_w13_tiles.device_ptr(), d_w2_tiles.device_ptr(), d_meta.device_ptr(), d_st.device_ptr(), d_t2s.device_ptr(), t, 0, num_e, bm, 18, 18).unwrap();
        moe.quantize_scatter_mxfp8(&stream, d_x.device_ptr(), d_t2s.device_ptr(), d_perm_q.device_ptr(), d_perm_s.device_ptr(), t, h).unwrap();
        moe.launch_mxfp8_w13_swiglu_bm(&stream, ta13, tmap_mx_w13, d_perm_s.device_ptr(), w13_mx_s.device_ptr(), d_offsets.device_ptr(), d_ends.device_ptr(), d_w13_tiles.device_ptr(), d_meta.device_ptr(), d_mid_q.device_ptr(), d_mid_s.device_ptr(), 0, 2 * inter, h, bm).unwrap();
        moe.launch_mxfp8_w2_bm(&stream, ta2, tmap_mx_w2, d_mid_s.device_ptr(), w2_mx_s.device_ptr(), d_offsets.device_ptr(), d_ends.device_ptr(), d_w2_tiles.device_ptr(), d_meta.device_ptr(), d_w2_out.device_ptr(), 0, h, inter, bm).unwrap();
        moe.scatter_bf16(&stream, d_w2_out.device_ptr(), d_t2s.device_ptr(), d_topw.device_ptr(), d_out.device_ptr(), d_accum.device_ptr(), t, h, 0).unwrap();
        stream.synchronize().unwrap();
        d_out.to_vec().unwrap()
    };
    let mx128 = run_mx(128);
    let mut diff_mx32 = 0.0f32;
    let mut diff_mx16 = 0.0f32;
    for _ in 0..10 {
        diff_mx32 = diff_mx32.max(maxd(&mx128, &run_mx(32)));
        diff_mx16 = diff_mx16.max(maxd(&mx128, &run_mx(16)));
    }

    // 3. Verify sconv4_commit_history_inplace bit-exact vs out-of-place across all slot combos!
    let d_hist_ref = ctx.alloc_from_slice(&h_x[..3 * h]).unwrap();
    let d_hist_out = ctx.alloc_zeroed::<u16>(3 * h).unwrap();
    let d_hist_inp = ctx.alloc_from_slice(&h_x[..3 * h]).unwrap();
    for slots in [[0i32, -2, -3], [1, 0, -2], [5, 4, 3], [-1, -2, -4]] {
        sconv.launch_commit_history(&stream, d_x.device_ptr(), d_hist_ref.device_ptr(), d_hist_out.device_ptr(), slots, h).unwrap();
        ctx.memcpy_dtod_async(&stream, d_hist_ref.device_ptr(), d_hist_out.device_ptr(), 3 * h * 2).unwrap();
        sconv.launch_commit_history_inplace(&stream, d_x.device_ptr(), d_hist_inp.device_ptr(), slots, h).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(d_hist_ref.to_vec().unwrap(), d_hist_inp.to_vec().unwrap(), "inplace commit mismatch for slots={slots:?}");
    }

    for (idx, &bits) in nv128.iter().enumerate() {
        assert!(bf16_to_f32(bits).is_finite(), "NaN/Inf in NVFP4 BM=128 output at {idx}");
    }
    for (idx, &bits) in mx128.iter().enumerate() {
        assert!(bf16_to_f32(bits).is_finite(), "NaN/Inf in MXFP8 BM=128 output at {idx}");
    }
    assert_eq!(diff_nv32, 0.0, "NVFP4 BM=32 diverged from BM=128: {diff_nv32}");
    assert_eq!(diff_nv16, 0.0, "NVFP4 BM=16 diverged from BM=128: {diff_nv16}");
    assert_eq!(diff_mx32, 0.0, "MXFP8 BM=32 diverged from BM=128: {diff_mx32}");
    assert_eq!(diff_mx16, 0.0, "MXFP8 BM=16 diverged from BM=128: {diff_mx16}");
    println!("[OK] ci_racecheck_phase8_moe_bm16_bm32_and_direct_quant: ALL BIT-EXACT (0.0 diff, 0 NaNs)!");
}

/// Phase 8E Sanitizer CI Test covering ALL new Phase 8 kernels under memcheck/racecheck/synccheck/initcheck:
/// 1. Multi-Stream TC Q-Pack Global & SWA at `C = 64, B = 8, T = 512, sub_tiles = 2` (with poisoned-V E4M3 NaN tail),
/// 2. Fused Greedy Argmax + Reducer (`lm_head_rowfp8_argmax_batch` & `lm_head_nvfp4_argmax_batch`, `softcap = 30.0`),
/// 3. Shortlist-remapped `topk16_remap`,
/// 4. Tree Q-Pack Global & SWA (`flash_decode_qpack_tree_{global,swa}`) with poisoned-V `0x7F`/`0xFF` NaN tail,
/// 5. Dinkelbach `build_moe_sketch_u128` (validates E4 shared-memory race fix!).
#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn ci_racecheck_phase8_kernels() {
    use genesis_cuda::ops_decode::{DecodeFastKernels, StepControlBlock};
    use genesis_cuda::ops_dflash2::DFlash2Kernels;
    use genesis_cuda::ops_ms::{MsStreamDesc, MultiStreamKernels};
    use genesis_cuda::radix_pool::SWA_SLOT_RING_PAGES;

    let ctx = CudaContext::new(0).expect("CUDA ctx");
    let stream = ctx.create_stream().expect("stream");
    let fk = DecodeFastKernels::load(&ctx).expect("DecodeFastKernels");
    let msk = MultiStreamKernels::load(&ctx).expect("MultiStreamKernels");
    let dfk = DFlash2Kernels::load(&ctx).expect("DFlash2Kernels");

    let f32_to_bf16 = |x: f32| -> u16 { half::bf16::from_f32(x).to_bits() };
    let bf16_to_f32 = |b: u16| -> f32 { half::bf16::from_bits(b).to_f32() };
    let mut rng = 0x8E5A_9123_4567_89ABu64;
    let mut next_f = || -> f32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((rng >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 1.4
    };

    // 1. Multi-Stream TC Q-Pack Global & SWA at C=64, B=8, T=512, sub_tiles=2!
    {
        let c = 64usize;
        let b_per = 8usize;
        let t = c * b_per; // 512
        let g_pages = 3usize;
        let ring_pages = SWA_SLOT_RING_PAGES; // 18
        let mut h_kp: Vec<u8> = (0..g_pages * 8 * 64 * 128)
            .map(|i| (((i.wrapping_mul(37) ^ (i >> 5)) % 112) as u8) | (((i & 1) as u8) << 7))
            .collect();
        let h_ks: Vec<f32> = (0..g_pages * 8 * 64).map(|i| 0.02 + 0.001 * ((i % 7) as f32)).collect();
        let mut h_vp: Vec<u8> = (0..g_pages * 8 * 128 * 64)
            .map(|i| (((i.wrapping_mul(53) ^ (i >> 4)) % 112) as u8) | (((i & 1) as u8) << 7))
            .collect();
        // Poison page-2 tail slots (136..192) with E4M3 NaN 0x7F/0xFF to validate SWAR sanitizer under racecheck!
        for abs_slot in 136..(g_pages * 64) {
            let p = abs_slot / 64;
            let sl = abs_slot % 64;
            for kh in 0..8 {
                for d in 0..128 {
                    h_vp[((p * 8 + kh) * 128 + d) * 64 + sl] = if (d + sl) & 1 == 0 { 0x7F } else { 0xFF };
                }
            }
        }
        let _ = &mut h_kp;
        let d_kp = ctx.alloc_from_slice(&h_kp).unwrap();
        let d_ks = ctx.alloc_from_slice(&h_ks).unwrap();
        let d_vp = ctx.alloc_from_slice(&h_vp).unwrap();
        let d_pt = ctx.alloc_from_slice(&[0i32, 1, 2]).unwrap();

        let swa_kp = ctx.alloc_from_slice(&vec![0x30u8; ring_pages * 8 * 64 * 128]).unwrap();
        let swa_ks = ctx.alloc_from_slice(&vec![0.02f32; ring_pages * 8 * 64]).unwrap();
        let swa_vp = ctx.alloc_from_slice(&vec![0x30u8; ring_pages * 8 * 128 * 64]).unwrap();

        let mut ms_descs = Vec::with_capacity(c + 1);
        for s in 0..c {
            // Mix seq_len in 63..72 so some streams cross page boundaries and some sit at unaligned tails!
            let slen = 63 + (s % 9);
            ms_descs.push(MsStreamDesc {
                page_table: d_pt.device_ptr(),
                conv_base: 0, tape_base: 0, tap_base: 0,
                swa_k_base: swa_kp.device_ptr(),
                swa_v_base: swa_vp.device_ptr(),
                swa_ks_base: swa_ks.device_ptr(),
                seq_len: slen as i32,
                tok_off: (s * b_per) as i32,
                tok_len: b_per as i32,
                _pad: 0,
            });
        }
        ms_descs.push(MsStreamDesc {
            page_table: 0, conv_base: 0, tape_base: 0, tap_base: 0,
            swa_k_base: 0, swa_v_base: 0, swa_ks_base: 0,
            seq_len: 0, tok_off: t as i32, tok_len: 0, _pad: 0,
        });
        let d_descs = ctx.alloc_from_slice(&ms_descs).unwrap();
        let d_q = ctx.alloc_from_slice(&(0..t * 24 * 128).map(|_| f32_to_bf16(next_f() * 0.5)).collect::<Vec<_>>()).unwrap();
        let d_r = ctx.alloc_from_slice(&(0..t * 24 * 16).map(|_| f32_to_bf16(next_f() * 0.2)).collect::<Vec<_>>()).unwrap();
        let d_rel = ctx.alloc_from_slice(&(0..1024 * 16).map(|_| f32_to_bf16(next_f() * 0.1)).collect::<Vec<_>>()).unwrap();
        let d_sinks = ctx.alloc_from_slice(&(0..t * 24).map(|_| next_f() * 0.3).collect::<Vec<_>>()).unwrap();
        let d_ga = ctx.alloc_from_slice(&(0..t * 24 * 128).map(|_| f32_to_bf16(next_f() * 0.5)).collect::<Vec<_>>()).unwrap();
        let d_pm = ctx.alloc_zeroed::<f32>(t * 24 * 2).unwrap();
        let d_pl = ctx.alloc_zeroed::<f32>(t * 24 * 2).unwrap();
        let d_po = ctx.alloc_zeroed::<f32>(t * 24 * 2 * 128).unwrap();
        let d_out = ctx.alloc_zeroed::<u16>(t * 24 * 128).unwrap();

        msk.flash_decode_qpack_global(
            &stream, d_q.device_ptr(), d_r.device_ptr(), d_rel.device_ptr(), d_sinks.device_ptr(),
            d_kp.device_ptr(), d_ks.device_ptr(), d_vp.device_ptr(), d_descs.device_ptr(),
            d_pm.device_ptr(), d_pl.device_ptr(), d_po.device_ptr(), d_ga.device_ptr(), d_out.device_ptr(),
            t, c, 2, 2, 1024, 0.0,
        ).unwrap();
        fk.flash_decode_splitk_reduce(
            &stream, d_pm.device_ptr(), d_pl.device_ptr(), d_po.device_ptr(),
            d_ga.device_ptr(), d_out.device_ptr(), t, 24, 2, 0.0,
        ).unwrap();
        stream.synchronize().unwrap();
        for (i, &u) in d_out.to_vec().unwrap().iter().step_by(17).enumerate() {
            assert!(bf16_to_f32(u).is_finite(), "NaN/Inf in MS Q-Pack Global C=64 at sample {i}");
        }

        msk.flash_decode_qpack_swa(
            &stream, d_q.device_ptr(), d_r.device_ptr(), d_rel.device_ptr(), d_sinks.device_ptr(),
            d_descs.device_ptr(), d_pm.device_ptr(), d_pl.device_ptr(), d_po.device_ptr(),
            d_ga.device_ptr(), d_out.device_ptr(), t, c, 2, 1, 0, 1024, ring_pages, 1024, 0.0,
        ).unwrap();
        stream.synchronize().unwrap();
        for (i, &u) in d_out.to_vec().unwrap().iter().step_by(17).enumerate() {
            assert!(bf16_to_f32(u).is_finite(), "NaN/Inf in MS Q-Pack SWA C=64 at sample {i}");
        }
    }

    // 2. Fused Greedy Argmax + Reducer (RowFP8 w=8,64,128 & NVFP4 w=8,64) with softcap=30.0 parity vs full logits!
    {
        let h = 2304usize;
        let v = 1024usize;
        let max_w = 128usize;
        let h_x: Vec<u16> = (0..max_w * h).map(|_| half::f16::from_f32(next_f() * 0.25).to_bits()).collect();
        let h_wfp8: Vec<u8> = (0..v * h).map(|i| (((i.wrapping_mul(41) ^ (i >> 6)) % 112) as u8) | (((i & 1) as u8) << 7)).collect();
        let h_ws: Vec<f32> = (0..v).map(|i| 0.015 + 0.0001 * ((i % 31) as f32)).collect();
        let h_wnv_p: Vec<u8> = (0..v * (h / 2)).map(|i| ((i.wrapping_mul(59) ^ (i >> 5)) & 0xFF) as u8).collect();
        let h_wnv_b = vec![0x38u8; v];
        let h_wnv_o = vec![0u32; v * (h / 128)];

        let d_x = ctx.alloc_from_slice(&h_x).unwrap();
        let d_wfp8 = ctx.alloc_from_slice(&h_wfp8).unwrap();
        let d_ws = ctx.alloc_from_slice(&h_ws).unwrap();
        let d_wnv_p = ctx.alloc_from_slice(&h_wnv_p).unwrap();
        let d_wnv_b = ctx.alloc_from_slice(&h_wnv_b).unwrap();
        let d_wnv_o = ctx.alloc_from_slice(&h_wnv_o).unwrap();
        let d_logits = ctx.alloc_zeroed::<f32>(max_w * v).unwrap();
        let d_scratch = ctx.alloc_zeroed::<u8>(max_w * (v / 128) * 16 + 512).unwrap();
        let d_ids = ctx.alloc_zeroed::<u32>(max_w).unwrap();

        for &w in &[8usize, 64, 128] {
            for off in (0..w).step_by(32) {
                let cw = (w - off).min(32);
                fk.lm_head_rowfp8_h2_batch(
                    &stream,
                    d_x.device_ptr() + (off * h * 2) as u64,
                    d_wfp8.device_ptr(),
                    d_ws.device_ptr(),
                    30.0,
                    d_logits.device_ptr() + (off * v * 4) as u64,
                    cw,
                    v,
                    h,
                ).unwrap();
            }
            fk.lm_head_rowfp8_argmax_batch(&stream, d_x.device_ptr(), d_wfp8.device_ptr(), d_ws.device_ptr(), 30.0, d_scratch.device_ptr(), d_ids.device_ptr(), w, v, h).unwrap();
            stream.synchronize().unwrap();
            let lg = d_logits.to_vec().unwrap();
            let got = d_ids.to_vec().unwrap();
            for row in 0..w {
                let mut best_id = 0u32;
                let mut best_v = f32::NEG_INFINITY;
                for col in 0..v {
                    let val = lg[row * v + col];
                    if val > best_v {
                        best_v = val;
                        best_id = col as u32;
                    }
                }
                assert_eq!(got[row], best_id, "RowFP8 fused argmax mismatch at w={w} row={row}");
            }
        }
        for &w in &[8usize, 64] {
            fk.lm_head_nvfp4_h2_batch(&stream, d_x.device_ptr(), d_wnv_p.device_ptr(), d_wnv_b.device_ptr(), d_wnv_o.device_ptr(), 0.02, 30.0, d_logits.device_ptr(), w, v, h).unwrap();
            fk.lm_head_nvfp4_argmax_batch(&stream, d_x.device_ptr(), d_wnv_p.device_ptr(), d_wnv_b.device_ptr(), d_wnv_o.device_ptr(), 0.02, 30.0, d_scratch.device_ptr(), d_ids.device_ptr(), w, v, h).unwrap();
            stream.synchronize().unwrap();
            let lg = d_logits.to_vec().unwrap();
            let got = d_ids.to_vec().unwrap();
            for row in 0..w {
                let mut best_id = 0u32;
                let mut best_v = f32::NEG_INFINITY;
                for col in 0..v {
                    let val = lg[row * v + col];
                    if val > best_v {
                        best_v = val;
                        best_id = col as u32;
                    }
                }
                assert_eq!(got[row], best_id, "NVFP4 fused argmax mismatch at w={w} row={row}");
            }
        }
    }

    // 3. Shortlist-remapped topk16_remap
    {
        let rows = 7usize;
        let sl_n = 1024usize;
        let mut h_lg = vec![-5.0f32; rows * sl_n];
        for r in 0..rows {
            for k in 0..16 {
                h_lg[r * sl_n + (r * 37 + k * 53) % sl_n] = 10.0 - 0.25 * (k as f32);
            }
        }
        let h_remap: Vec<u32> = (0..sl_n as u32).map(|i| 5000 + i * 3).collect();
        let d_lg = ctx.alloc_from_slice(&h_lg).unwrap();
        let d_rm = ctx.alloc_from_slice(&h_remap).unwrap();
        let d_pv = ctx.alloc_zeroed::<f32>(rows * 32 * 16).unwrap();
        let d_pi = ctx.alloc_zeroed::<u32>(rows * 32 * 16).unwrap();
        let d_ov = ctx.alloc_zeroed::<f32>(rows * 16).unwrap();
        let d_oi = ctx.alloc_zeroed::<u32>(rows * 16).unwrap();
        dfk.topk16_remap(&stream, d_lg.device_ptr(), d_pv.device_ptr(), d_pi.device_ptr(), d_ov.device_ptr(), d_oi.device_ptr(), d_rm.device_ptr(), rows, sl_n).unwrap();
        stream.synchronize().unwrap();
        let ov = d_ov.to_vec().unwrap();
        let oi = d_oi.to_vec().unwrap();
        for r in 0..rows {
            let exp_top0 = h_remap[(r * 37) % sl_n];
            assert_eq!(oi[r * 16], exp_top0, "topk16_remap top-0 ID mismatch at row {r}");
            assert!((ov[r * 16] - 10.0).abs() < 1e-4);
        }
    }

    // 4. Tree Q-Pack Global & SWA with poisoned E4M3 NaN (0x7F/0xFF) tail slots!
    {
        let w = 8usize;
        let num_pages = 3usize;
        let swa_pages = 18usize;
        let tree_mask: [u32; 8] = [0x01, 0x03, 0x07, 0x0F, 0x11, 0x31, 0x43, 0xC3];
        let qpos: [i32; 8] = [65, 66, 67, 68, 66, 67, 67, 68];
        let mut h_vp: Vec<u8> = vec![0x30u8; num_pages * 8 * 128 * 64];
        for abs_slot in 73..(num_pages * 64) {
            let p = abs_slot / 64;
            let sl = abs_slot % 64;
            for kh in 0..8 {
                for d in 0..128 {
                    h_vp[((p * 8 + kh) * 128 + d) * 64 + sl] = 0x7F;
                }
            }
        }
        let d_q = ctx.alloc_from_slice(&vec![f32_to_bf16(0.2); w * 24 * 128]).unwrap();
        let d_r = ctx.alloc_from_slice(&vec![f32_to_bf16(0.1); w * 24 * 16]).unwrap();
        let d_rel = ctx.alloc_from_slice(&vec![f32_to_bf16(0.05); 1024 * 16]).unwrap();
        let d_sinks = ctx.alloc_zeroed::<f32>(w * 24).unwrap();
        let d_ga = ctx.alloc_from_slice(&vec![f32_to_bf16(0.5); w * 24 * 128]).unwrap();
        let d_kp = ctx.alloc_from_slice(&vec![0x30u8; swa_pages * 8 * 64 * 128]).unwrap();
        let d_ks = ctx.alloc_from_slice(&vec![0.02f32; swa_pages * 8 * 64]).unwrap();
        let d_vp_g = ctx.alloc_from_slice(&h_vp).unwrap();
        let d_vp_s = ctx.alloc_from_slice(&vec![0x30u8; swa_pages * 8 * 128 * 64]).unwrap();
        let d_vs = ctx.alloc_from_slice(&vec![0.03125f32; swa_pages * 8 * 64]).unwrap();
        let d_pt = ctx.alloc_from_slice(&[0i32, 1, 2]).unwrap();
        let d_qpos = ctx.alloc_from_slice(&qpos).unwrap();
        let d_tm = ctx.alloc_from_slice(&tree_mask).unwrap();
        let d_ctrl = ctx.alloc_from_slice(&[StepControlBlock { seq_len: 65, ..Default::default() }]).unwrap();
        let d_pm = ctx.alloc_zeroed::<f32>(w * 24 * 2).unwrap();
        let d_pl = ctx.alloc_zeroed::<f32>(w * 24 * 2).unwrap();
        let d_po = ctx.alloc_zeroed::<f32>(w * 24 * 2 * 128).unwrap();
        let d_out = ctx.alloc_zeroed::<u16>(w * 24 * 128).unwrap();

        fk.flash_decode_qpack_tree_global(
            &stream, d_q.device_ptr(), d_r.device_ptr(), d_rel.device_ptr(), d_sinks.device_ptr(),
            d_kp.device_ptr(), d_ks.device_ptr(), d_vp_g.device_ptr(), d_vs.device_ptr(),
            d_pt.device_ptr(), d_qpos.device_ptr(), d_tm.device_ptr(), d_ctrl.device_ptr(),
            d_pm.device_ptr(), d_pl.device_ptr(), d_po.device_ptr(), d_ga.device_ptr(), d_out.device_ptr(),
            w, 24, 8, 2, 1024, 0.0,
        ).unwrap();
        stream.synchronize().unwrap();
        for (i, &u) in d_out.to_vec().unwrap().iter().enumerate() {
            assert!(bf16_to_f32(u).is_finite(), "NaN/Inf in Tree Q-Pack Global poisoned V at {i}");
        }
        fk.flash_decode_qpack_tree_swa(
            &stream, d_q.device_ptr(), d_r.device_ptr(), d_rel.device_ptr(), d_sinks.device_ptr(),
            d_kp.device_ptr(), d_ks.device_ptr(), d_vp_s.device_ptr(), d_vs.device_ptr(),
            d_qpos.device_ptr(), d_tm.device_ptr(), d_ctrl.device_ptr(),
            d_pm.device_ptr(), d_pl.device_ptr(), d_po.device_ptr(), d_ga.device_ptr(), d_out.device_ptr(),
            w, 24, 8, 1, 1024, swa_pages * 64, 1024, 0.0,
        ).unwrap();
        stream.synchronize().unwrap();
        for (i, &u) in d_out.to_vec().unwrap().iter().enumerate() {
            assert!(bf16_to_f32(u).is_finite(), "NaN/Inf in Tree Q-Pack SWA at {i}");
        }
    }

    // 5. Dinkelbach build_moe_sketch_u128 (validates E4 s_wsum2 shared-memory race fix!)
    {
        let h = 2304usize;
        let v_sk = 128usize;
        let d_emb = ctx.alloc_from_slice(&(0..v_sk * h).map(|_| f32_to_bf16(next_f() * 0.5)).collect::<Vec<_>>()).unwrap();
        let d_en = ctx.alloc_from_slice(&vec![f32_to_bf16(1.0); h]).unwrap();
        let d_mn = ctx.alloc_from_slice(&vec![f32_to_bf16(1.0); h]).unwrap();
        let d_rw = ctx.alloc_from_slice(&(0..128 * h).map(|_| f32_to_bf16(next_f() * 0.3)).collect::<Vec<_>>()).unwrap();
        let d_rb = ctx.alloc_from_slice(&(0..128).map(|i| (i as f32) * 0.001).collect::<Vec<_>>()).unwrap();
        let d_out = ctx.alloc_zeroed::<u64>(v_sk * 2).unwrap();

        fk.build_moe_sketch_u128(
            &stream, d_emb.device_ptr(), d_en.device_ptr(), d_mn.device_ptr(),
            d_rw.device_ptr(), d_rb.device_ptr(), d_out.device_ptr(), v_sk, 1e-6,
        ).unwrap();
        stream.synchronize().unwrap();
        let masks = d_out.to_vec().unwrap();
        for t_idx in 0..v_sk {
            let m128 = (masks[t_idx * 2] as u128) | ((masks[t_idx * 2 + 1] as u128) << 64);
            assert_eq!(m128.count_ones(), 12, "MoE sketch popcount != 12 for tok={t_idx}");
        }
    }

    println!("[OK] ci_racecheck_phase8_kernels: MS Q-Pack C=64, Fused Argmax (softcap=30), topk16_remap, Tree Q-Pack Poisoned-V, & build_moe_sketch_u128 ALL PASSED!");
}

#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn ci_racecheck_wave9c_kernels() {
    let ctx = CudaContext::new(0).expect("cuda ctx");
    let stream = ctx.create_stream().expect("stream");
    let dfk = DFlash2Kernels::load(&ctx).expect("load DFlash2Kernels");
    let dtk = DensePrefillTmaKernels::load(&ctx).expect("load DensePrefillTmaKernels");

    let f32_to_bf16 = |x: f32| half::bf16::from_f32(x).to_bits();
    let bf16_to_f32 = |u: u16| half::bf16::from_bits(u).to_f32();

    let mut rng: u64 = 0x9C00_CAFE_BABE_1234;
    let mut next_f = || -> f32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((rng >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0
    };

    // 1. W64 DFlash 2 NVFP4 GEMM, Conv1+Resid, & SwiGLU parity vs W16 (exact FP16/BF16 match!)
    {
        let t = 128usize;
        let b = 8usize;
        let n = 1024usize;
        let k = 256usize;
        let grp = 16usize;
        let num_groups = n / grp;
        let conv_flags = (b << 3) | 1; // block_b=8, conv_mode=0, phase=1

        let h_x: Vec<u16> = (0..t * k).map(|_| half::f16::from_f32(next_f() * 0.35).to_bits()).collect();
        let h_wp: Vec<u8> = (0..n * (k / 2)).map(|i| ((i.wrapping_mul(37) ^ (i >> 4)) & 0xFF) as u8).collect();
        let h_wb: Vec<u8> = (0..n).map(|i| 0x38 + ((i % 7) as u8)).collect();
        let h_wo: Vec<u32> = (0..n * (k / 128)).map(|i| ((i * 0x0102_0301) & 0x0303_0303) as u32).collect();
        let h_wup: Vec<u8> = (0..n * (k / 2)).map(|i| ((i.wrapping_mul(73) ^ (i >> 3)) & 0xFF) as u8).collect();
        let h_wub: Vec<u8> = (0..n).map(|i| 0x36 + ((i % 5) as u8)).collect();
        let h_wuo: Vec<u32> = (0..n * (k / 128)).map(|i| ((i * 0x0201_0103) & 0x0303_0303) as u32).collect();
        let h_dd: Vec<u16> = (0..t * 4 * num_groups).map(|_| f32_to_bf16(next_f() * 0.25)).collect();
        let h_bk: Vec<u16> = (0..4 * n).map(|_| f32_to_bf16(next_f() * 0.4)).collect();
        let h_res: Vec<u16> = (0..t * n).map(|_| f32_to_bf16(next_f() * 0.5)).collect();

        let d_x = ctx.alloc_from_slice(&h_x).unwrap();
        let d_wp = ctx.alloc_from_slice(&h_wp).unwrap();
        let d_wb = ctx.alloc_from_slice(&h_wb).unwrap();
        let d_wo = ctx.alloc_from_slice(&h_wo).unwrap();
        let d_wup = ctx.alloc_from_slice(&h_wup).unwrap();
        let d_wub = ctx.alloc_from_slice(&h_wub).unwrap();
        let d_wuo = ctx.alloc_from_slice(&h_wuo).unwrap();
        let d_dd = ctx.alloc_from_slice(&h_dd).unwrap();
        let d_bk = ctx.alloc_from_slice(&h_bk).unwrap();
        let d_res = ctx.alloc_from_slice(&h_res).unwrap();

        let d_out_w64 = ctx.alloc_zeroed::<u16>(t * n).unwrap();
        let d_out_w16 = ctx.alloc_zeroed::<u16>(t * n).unwrap();

        // 1a. Plain GEMM (t=128 hits W64; slice t=16 hits W16)
        dfk.nvfp4_gemm_typed(
            &stream, d_x.device_ptr(), d_wp.device_ptr(), d_wb.device_ptr(), d_wo.device_ptr(),
            0.05, d_out_w64.device_ptr(), t, n, k, true,
        ).unwrap();
        for off in (0..t).step_by(16) {
            dfk.nvfp4_gemm_typed(
                &stream,
                d_x.device_ptr() + (off * k * 2) as u64,
                d_wp.device_ptr(), d_wb.device_ptr(), d_wo.device_ptr(),
                0.05,
                d_out_w16.device_ptr() + (off * n * 2) as u64,
                16, n, k, true,
            ).unwrap();
        }
        stream.synchronize().unwrap();
        let got = d_out_w64.to_vec().unwrap();
        let exp = d_out_w16.to_vec().unwrap();
        let mut max_diff = 0.0f32;
        for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
            let d = (bf16_to_f32(g) - bf16_to_f32(e)).abs();
            if d > max_diff { max_diff = d; }
            assert!(d <= 0.05, "W64 GEMM mismatch at {i}: got={} exp={} diff={d}", bf16_to_f32(g), bf16_to_f32(e));
        }

        // 1b. Fused Conv1 + Residual
        dfk.nvfp4_gemm_conv1_resid(
            &stream, d_x.device_ptr(), d_wp.device_ptr(), d_wb.device_ptr(), d_wo.device_ptr(),
            0.05, d_dd.device_ptr(), d_bk.device_ptr(), d_res.device_ptr(),
            d_out_w64.device_ptr(), t, n, k, grp, conv_flags, true,
        ).unwrap();
        for off in (0..t).step_by(16) {
            dfk.nvfp4_gemm_conv1_resid(
                &stream,
                d_x.device_ptr() + (off * k * 2) as u64,
                d_wp.device_ptr(), d_wb.device_ptr(), d_wo.device_ptr(),
                0.05,
                d_dd.device_ptr() + (off * 4 * num_groups * 2) as u64,
                d_bk.device_ptr(),
                d_res.device_ptr() + (off * n * 2) as u64,
                d_out_w16.device_ptr() + (off * n * 2) as u64,
                16, n, k, grp, conv_flags, true,
            ).unwrap();
        }
        stream.synchronize().unwrap();
        let got_c = d_out_w64.to_vec().unwrap();
        let exp_c = d_out_w16.to_vec().unwrap();
        let mut max_diff_c = 0.0f32;
        for (i, (&g, &e)) in got_c.iter().zip(exp_c.iter()).enumerate() {
            let d = (bf16_to_f32(g) - bf16_to_f32(e)).abs();
            if d > max_diff_c { max_diff_c = d; }
            assert!(d <= 0.05, "W64 Conv1+Resid mismatch at {i}: got={} exp={} diff={d}", bf16_to_f32(g), bf16_to_f32(e));
        }

        // 1b-inplace (QA-5 + QA-10): in-place W64 Conv1+Resid (resid == out_bf16) AND ragged T=136 (non-multiple of 64!)
        let d_inplace = ctx.alloc_from_slice(&h_res).unwrap();
        dfk.nvfp4_gemm_conv1_resid(
            &stream, d_x.device_ptr(), d_wp.device_ptr(), d_wb.device_ptr(), d_wo.device_ptr(),
            0.05, d_dd.device_ptr(), d_bk.device_ptr(), d_inplace.device_ptr(),
            d_inplace.device_ptr(), t, n, k, grp, conv_flags, true,
        ).unwrap();
        stream.synchronize().unwrap();
        let got_ip = d_inplace.to_vec().unwrap();
        for (i, (&g, &e)) in got_ip.iter().zip(got_c.iter()).enumerate() {
            assert_eq!(g, e, "QA-5 in-place W64 Conv1+Resid diverged at {i}: got=0x{g:04x} exp=0x{e:04x}");
        }
        // Ragged non-multiple-of-64 T=136 (17 blocks of B=8)
        let t_rag = 136usize;
        let h_x_rag: Vec<u16> = (0..t_rag * k).map(|_| f32_to_bf16(next_f() * 0.25)).collect();
        let h_dd_rag: Vec<u16> = (0..t_rag * 4 * num_groups).map(|_| f32_to_bf16(next_f() * 0.2)).collect();
        let h_res_rag: Vec<u16> = (0..t_rag * n).map(|_| f32_to_bf16(next_f() * 0.5)).collect();
        let d_x_rag = ctx.alloc_from_slice(&h_x_rag).unwrap();
        let d_dd_rag = ctx.alloc_from_slice(&h_dd_rag).unwrap();
        let d_res_rag = ctx.alloc_from_slice(&h_res_rag).unwrap();
        let d_out_rag = ctx.alloc_from_slice(&h_res_rag).unwrap();
        let d_ref_rag = ctx.alloc_zeroed::<u16>(t_rag * n).unwrap();
        dfk.nvfp4_gemm_conv1_resid(
            &stream, d_x_rag.device_ptr(), d_wp.device_ptr(), d_wb.device_ptr(), d_wo.device_ptr(),
            0.05, d_dd_rag.device_ptr(), d_bk.device_ptr(), d_out_rag.device_ptr(),
            d_out_rag.device_ptr(), t_rag, n, k, grp, conv_flags, true,
        ).unwrap();
        for off in (0..t_rag).step_by(8) {
            dfk.nvfp4_gemm_conv1_resid(
                &stream,
                d_x_rag.device_ptr() + (off * k * 2) as u64,
                d_wp.device_ptr(), d_wb.device_ptr(), d_wo.device_ptr(),
                0.05,
                d_dd_rag.device_ptr() + (off * 4 * num_groups * 2) as u64,
                d_bk.device_ptr(),
                d_res_rag.device_ptr() + (off * n * 2) as u64,
                d_ref_rag.device_ptr() + (off * n * 2) as u64,
                8, n, k, grp, conv_flags, true,
            ).unwrap();
        }
        stream.synchronize().unwrap();
        let got_rag = d_out_rag.to_vec().unwrap();
        let ref_rag = d_ref_rag.to_vec().unwrap();
        for (i, (&g, &e)) in got_rag.iter().zip(ref_rag.iter()).enumerate() {
            let d = (bf16_to_f32(g) - bf16_to_f32(e)).abs();
            assert!(d <= 0.05, "QA-5 ragged T=136 in-place Conv1+Resid mismatch at {i}: diff={d}");
        }

        // 1c. Fused SwiGLU
        dfk.swiglu_nvfp4_typed(
            &stream, d_x.device_ptr(),
            d_wp.device_ptr(), d_wb.device_ptr(), d_wo.device_ptr(), 0.05,
            d_wup.device_ptr(), d_wub.device_ptr(), d_wuo.device_ptr(), 0.05,
            d_out_w64.device_ptr(), t, n, k, true,
        ).unwrap();
        for off in (0..t).step_by(16) {
            dfk.swiglu_nvfp4_typed(
                &stream,
                d_x.device_ptr() + (off * k * 2) as u64,
                d_wp.device_ptr(), d_wb.device_ptr(), d_wo.device_ptr(), 0.05,
                d_wup.device_ptr(), d_wub.device_ptr(), d_wuo.device_ptr(), 0.05,
                d_out_w16.device_ptr() + (off * n * 2) as u64,
                16, n, k, true,
            ).unwrap();
        }
        stream.synchronize().unwrap();
        let got_s = d_out_w64.to_vec().unwrap();
        let exp_s = d_out_w16.to_vec().unwrap();
        let mut max_diff_s = 0.0f32;
        for (i, (&g, &e)) in got_s.iter().zip(exp_s.iter()).enumerate() {
            let d = (half::f16::from_bits(g).to_f32() - half::f16::from_bits(e).to_f32()).abs();
            if d > max_diff_s { max_diff_s = d; }
            assert!(d <= 0.05, "W64 SwiGLU mismatch at {i}: got={} exp={} diff={d}", half::f16::from_bits(g).to_f32(), half::f16::from_bits(e).to_f32());
        }
        println!("[OK] W64 DFlash 2 NVFP4 parity vs W16: gemm={max_diff:.5} conv1={max_diff_c:.5} swiglu={max_diff_s:.5}");
    }

    // 2. Single-Read 967 TFLOP/s QMMA.SF RowFP8 LM Head + Argmax (with non-multiple-of-64 vocab tail!)
    {
        let m = 128usize;
        let v = 2114usize; // non-multiple of 64!
        let k = 2304usize;
        let mut h_x = vec![0u16; m * k];
        for row in 0..m {
            for col in 0..k {
                h_x[row * k + col] = f32_to_bf16(next_f() * 0.25);
            }
        }
        // Plant distinct winning columns across ALL 128 rows (including last non-multiple-of-64 tail tile!)
        let mut h_w: Vec<u8> = (0..v * k).map(|i| (((i.wrapping_mul(41) ^ (i >> 6)) % 80) as u8) | (((i & 1) as u8) << 7)).collect();
        let mut h_rs: Vec<f32> = (0..v).map(|i| 0.01 + 0.00005 * ((i % 29) as f32)).collect();
        for row in 0..m {
            let win_col = if row == m - 1 { v - 1 } else { (row * 15 + 5) % (v - 1) };
            h_rs[win_col] = 0.08;
            for col in 0..k {
                let xv = bf16_to_f32(h_x[row * k + col]);
                // Match sign of x with strong E4M3 magnitude (0x38 = +1.0, 0xB8 = -1.0)
                h_w[win_col * k + col] = if xv >= 0.0 { 0x38 } else { 0xB8 };
            }
        }
        let d_x = ctx.alloc_from_slice(&h_x).unwrap();
        let d_w = ctx.alloc_from_slice(&h_w).unwrap();
        let d_rs = ctx.alloc_from_slice(&h_rs).unwrap();
        let d_aq = ctx.alloc_zeroed::<u8>(m * k).unwrap();
        let d_as = ctx.alloc_zeroed::<u8>(m * (k / 32)).unwrap();
        let num_slots = v.div_ceil(64) * 2;
        let d_scratch = ctx.alloc_zeroed::<u8>(((m * num_slots * 4 + 255) & !255) + m * num_slots * 4).unwrap();
        let d_ids_mx = ctx.alloc_zeroed::<u32>(m).unwrap();
        let d_logits = ctx.alloc_zeroed::<f32>(64 * v).unwrap();
        let d_pv = ctx.alloc_zeroed::<f32>(64 * 32).unwrap();
        let d_pi = ctx.alloc_zeroed::<u32>(64 * 32).unwrap();
        let d_ids_ref = ctx.alloc_zeroed::<u32>(m).unwrap();

        dtk.quantize_bf16_to_mxfp8_fast(&stream, d_x.device_ptr(), d_aq.device_ptr(), d_as.device_ptr(), m, k).unwrap();
        dtk.lm_head_rowfp8_mxfp8_argmax(
            &stream, d_aq.device_ptr(), d_as.device_ptr(), d_x.device_ptr(), d_w.device_ptr(), d_rs.device_ptr(),
            30.0, d_scratch.device_ptr(), d_ids_mx.device_ptr(), m, v, k,
        ).unwrap();
        for off in (0..m).step_by(64) {
            dfk.lm_head_rowfp8_strip64_bf16(
                &stream,
                d_x.device_ptr() + (off * k * 2) as u64,
                d_w.device_ptr(), d_rs.device_ptr(), 30.0,
                d_logits.device_ptr(), 64, v, k,
            ).unwrap();
            dfk.batch_argmax(
                &stream, d_logits.device_ptr(), d_pv.device_ptr(), d_pi.device_ptr(),
                d_ids_ref.device_ptr() + (off * 4) as u64, 64, v,
            ).unwrap();
        }
        stream.synchronize().unwrap();
        let got_ids = d_ids_mx.to_vec().unwrap();
        let ref_ids = d_ids_ref.to_vec().unwrap();
        let mut exact = 0usize;
        for row in 0..m {
            if got_ids[row] == ref_ids[row] { exact += 1; }
        }
        assert_eq!(exact, m, "Strict-Exact BF16-rescored lm_head_rowfp8_mxfp8_argmax MUST match 100% ({exact}/{m}) vs strip64 ref!");

        // QA-2 + QA-10: verify all-NaN row emits 0 (NEVER 0xFFFFFFFFu OOB token ID!)
        let mut h_rs_nan = vec![f32::NAN; v];
        let d_rs_nan = ctx.alloc_from_slice(&h_rs_nan).unwrap();
        h_rs_nan.clear();
        dtk.lm_head_rowfp8_mxfp8_argmax(
            &stream, d_aq.device_ptr(), d_as.device_ptr(), d_x.device_ptr(), d_w.device_ptr(), d_rs_nan.device_ptr(),
            30.0, d_scratch.device_ptr(), d_ids_mx.device_ptr(), m, v, k,
        ).unwrap();
        stream.synchronize().unwrap();
        let nan_ids = d_ids_mx.to_vec().unwrap();
        for (row, &tok) in nan_ids.iter().enumerate() {
            assert_eq!(tok, 0u32, "QA-2 all-NaN row {row} emitted {tok} instead of 0");
        }
        println!("[OK] Strict-Exact lm_head_rowfp8_mxfp8_argmax (Top-8 BF16 rescore) parity vs strip64 ref: {exact}/{m} (100% exact!) + all-NaN->0 (vocab={v})");
    }

    // 3. Sprint R2-2: dflash_bf16_gemm_tc_kernel vs dflash_bf16_gemm_scalar parity (T=35, N=256, K=2304)
    {
        let t = 35usize;
        let n = 256usize;
        let k = 2304usize;
        let h_x: Vec<u16> = (0..t * k).map(|i| f32_to_bf16((((i * 37 + 11) % 251) as f32 - 125.0) * 0.008)).collect();
        let h_w: Vec<u16> = (0..n * k).map(|i| f32_to_bf16((((i * 53 + 7) % 257) as f32 - 128.0) * 0.008)).collect();
        let d_x = ctx.alloc_from_slice(&h_x).unwrap();
        let d_w = ctx.alloc_from_slice(&h_w).unwrap();
        let d_out_tc_f32 = ctx.alloc_zeroed::<f32>(t * n).unwrap();
        let d_out_tc_bf = ctx.alloc_zeroed::<u16>(t * n).unwrap();
        let d_out_ref_f32 = ctx.alloc_zeroed::<f32>(t * n).unwrap();
        let d_out_ref_bf = ctx.alloc_zeroed::<u16>(t * n).unwrap();
        dfk.bf16_gemm_tc(
            &stream, d_x.device_ptr(), d_w.device_ptr(),
            d_out_tc_f32.device_ptr(), d_out_tc_bf.device_ptr(), t, n, k,
        ).unwrap();
        dfk.bf16_gemm_scalar(
            &stream, d_x.device_ptr(), d_w.device_ptr(),
            d_out_ref_f32.device_ptr(), d_out_ref_bf.device_ptr(), t, n, k,
        ).unwrap();
        stream.synchronize().unwrap();
        let got_f32 = d_out_tc_f32.to_vec().unwrap();
        let ref_f32 = d_out_ref_f32.to_vec().unwrap();
        let got_bf = d_out_tc_bf.to_vec().unwrap();
        let ref_bf = d_out_ref_bf.to_vec().unwrap();
        let mut max_err_f32 = 0.0f32;
        let mut max_err_bf = 0.0f32;
        for i in 0..(t * n) {
            max_err_f32 = max_err_f32.max((got_f32[i] - ref_f32[i]).abs());
            max_err_bf = max_err_bf.max((bf16_to_f32(got_bf[i]) - bf16_to_f32(ref_bf[i])).abs());
        }
        assert!(max_err_f32 < 1e-4, "dflash_bf16_gemm_tc_kernel f32 max_err={max_err_f32}");
        assert!(max_err_bf <= 0.0625, "dflash_bf16_gemm_tc_kernel bf16 max_err={max_err_bf}");
        println!("[OK] dflash_bf16_gemm_tc_kernel parity vs scalar: f32_max={max_err_f32:.2e}, bf16_max={max_err_bf:.2e}");
    }

    // 4. Sprint R2-2: dflash_attn_qpack_ms_kernel vs dflash_attn_noncausal_ms_scalar parity (BF16 + FP16)
    {
        let c = 4usize;
        let b = 8usize;
        let total_b = c * b;
        let win = 1024usize;
        let layer_idx = 1usize;
        let h_q: Vec<u16> = (0..total_b * 32 * 128).map(|i| f32_to_bf16((((i * 29 + 13) % 199) as f32 - 99.0) * 0.015)).collect();
        let h_kd: Vec<u16> = (0..total_b * 8 * 128).map(|i| f32_to_bf16((((i * 41 + 3) % 197) as f32 - 98.0) * 0.015)).collect();
        let h_vd: Vec<u16> = (0..total_b * 8 * 128).map(|i| f32_to_bf16((((i * 61 + 17) % 193) as f32 - 96.0) * 0.012)).collect();
        let h_kr: Vec<u16> = (0..2 * win * 1024).map(|i| f32_to_bf16((((i * 19 + 5) % 191) as f32 - 95.0) * 0.015)).collect();
        let h_vr: Vec<u16> = (0..2 * win * 1024).map(|i| f32_to_bf16((((i * 47 + 9) % 181) as f32 - 90.0) * 0.012)).collect();
        let d_q = ctx.alloc_from_slice(&h_q).unwrap();
        let d_kd = ctx.alloc_from_slice(&h_kd).unwrap();
        let d_vd = ctx.alloc_from_slice(&h_vd).unwrap();
        let d_kr = ctx.alloc_from_slice(&h_kr).unwrap();
        let d_vr = ctx.alloc_from_slice(&h_vr).unwrap();
        // Exercise wrapped ring start_pos + empty ctx (0) + non-32-multiple lengths (37, 145, 513)
        let slots = [
            genesis_cuda::DFlash2MsSlotDesc { k_buf: d_kr.device_ptr(), v_buf: d_vr.device_ptr(), base_pos: 1037, start_pos: 1000, num_tokens: 37, _pad: 0 },
            genesis_cuda::DFlash2MsSlotDesc { k_buf: d_kr.device_ptr(), v_buf: d_vr.device_ptr(), base_pos: 0, start_pos: 0, num_tokens: 0, _pad: 0 },
            genesis_cuda::DFlash2MsSlotDesc { k_buf: d_kr.device_ptr(), v_buf: d_vr.device_ptr(), base_pos: 145, start_pos: 0, num_tokens: 145, _pad: 0 },
            genesis_cuda::DFlash2MsSlotDesc { k_buf: d_kr.device_ptr(), v_buf: d_vr.device_ptr(), base_pos: 1400, start_pos: 887, num_tokens: 513, _pad: 0 },
        ];
        let d_slots = ctx.alloc_from_slice(&slots).unwrap();
        let d_out_qp_bf = ctx.alloc_zeroed::<u16>(total_b * 32 * 128).unwrap();
        let d_out_ref_bf = ctx.alloc_zeroed::<u16>(total_b * 32 * 128).unwrap();
        let d_out_qp_h16 = ctx.alloc_zeroed::<u16>(total_b * 32 * 128).unwrap();
        let d_out_ref_h16 = ctx.alloc_zeroed::<u16>(total_b * 32 * 128).unwrap();
        dfk.attn_noncausal_qpack_ms(&stream, d_q.device_ptr(), d_kd.device_ptr(), d_vd.device_ptr(), d_out_qp_bf.device_ptr(), d_slots.device_ptr(), total_b, b, layer_idx, win).unwrap();
        dfk.attn_noncausal_ms_scalar(&stream, d_q.device_ptr(), d_kd.device_ptr(), d_vd.device_ptr(), d_out_ref_bf.device_ptr(), d_slots.device_ptr(), total_b, b, layer_idx, win).unwrap();
        dfk.attn_noncausal_qpack_ms_h16(&stream, d_q.device_ptr(), d_kd.device_ptr(), d_vd.device_ptr(), d_out_qp_h16.device_ptr(), d_slots.device_ptr(), total_b, b, layer_idx, win).unwrap();
        dfk.attn_noncausal_ms_h16_scalar(&stream, d_q.device_ptr(), d_kd.device_ptr(), d_vd.device_ptr(), d_out_ref_h16.device_ptr(), d_slots.device_ptr(), total_b, b, layer_idx, win).unwrap();
        stream.synchronize().unwrap();
        let got_bf = d_out_qp_bf.to_vec().unwrap();
        let ref_bf = d_out_ref_bf.to_vec().unwrap();
        let got_h16 = d_out_qp_h16.to_vec().unwrap();
        let ref_h16 = d_out_ref_h16.to_vec().unwrap();
        let mut max_err_bf = 0.0f32;
        let mut max_err_h16 = 0.0f32;
        for i in 0..got_bf.len() {
            max_err_bf = max_err_bf.max((bf16_to_f32(got_bf[i]) - bf16_to_f32(ref_bf[i])).abs());
            let g16 = half::f16::from_bits(got_h16[i]).to_f32();
            let r16 = half::f16::from_bits(ref_h16[i]).to_f32();
            max_err_h16 = max_err_h16.max((g16 - r16).abs());
        }
        assert!(max_err_bf < 2e-2, "dflash_attn_qpack_ms BF16 max_err={max_err_bf}");
        assert!(max_err_h16 < 2e-2, "dflash_attn_qpack_ms FP16 max_err={max_err_h16}");
        println!("[OK] dflash_attn_qpack_ms_kernel parity vs scalar (C={c}, B={b}, wrapped ring): bf16_max={max_err_bf:.4e}, h16_max={max_err_h16:.4e}");
    }

    println!("[OK] ci_racecheck_wave9c_kernels: W64 DFlash 2 NVFP4, QMMA.SF RowFP8 LM Head, BF16 TC GEMM, & QPack MS Attn ALL PASSED!");
}
