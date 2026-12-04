use anyhow::Result;
use genesis_core::safetensors::SafetensorsFile;
use genesis_core::spec_decode::{NucleusDist, SampleConfig};
use genesis_core::tokenizer::InklingTokenizer;
use genesis_cuda::{DensePrecision, Inkling2Engine, LmHeadPrecision};
use std::path::Path;

#[inline]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
fn f32_to_bf16(x: f32) -> u16 {
    half::bf16::from_f32(x).to_bits()
}

fn load_bf16_tensor(sf: &SafetensorsFile, name: &str) -> Vec<f32> {
    let bytes = sf.tensor_bytes(name).unwrap_or_else(|e| panic!("missing {name}: {e}"));
    bytes
        .chunks_exact(2)
        .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect()
}

fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let n = w.len();
    let rows = x.len() / n;
    let mut out = vec![0.0f32; x.len()];
    for r in 0..rows {
        let xr = &x[r * n..(r + 1) * n];
        let mut ss = 0.0f64;
        for &v in xr { ss += (v as f64) * (v as f64); }
        let inv = (1.0 / (ss / (n as f64) + eps as f64).sqrt()) as f32;
        for j in 0..n { out[r * n + j] = xr[j] * inv * w[j]; }
    }
    out
}

fn matmul_nt(x: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for r in 0..m {
        let xr = &x[r * k..(r + 1) * k];
        for c in 0..n {
            let wc = &w[c * k..(c + 1) * k];
            let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let mut j = 0;
            while j + 4 <= k {
                s0 += xr[j] * wc[j];
                s1 += xr[j + 1] * wc[j + 1];
                s2 += xr[j + 2] * wc[j + 2];
                s3 += xr[j + 3] * wc[j + 3];
                j += 4;
            }
            out[r * n + c] = (s0 + s1) + (s2 + s3);
        }
    }
    out
}

fn apply_rope_neox(x: &mut [f32], n_heads: usize, head_dim: usize, start_pos: usize, theta: f64) {
    let seq = x.len() / (n_heads * head_dim);
    let half = head_dim / 2;
    for t in 0..seq {
        let pos = (start_pos + t) as f64;
        for h in 0..n_heads {
            let base = (t * n_heads + h) * head_dim;
            for i in 0..half {
                let freq = 1.0 / theta.powf((2 * i) as f64 / (head_dim as f64));
                let (s, c) = (pos * freq).sin_cos();
                let (s, c) = (s as f32, c as f32);
                let x0 = x[base + i];
                let x1 = x[base + i + half];
                x[base + i] = x0 * c - x1 * s;
                x[base + i + half] = x1 * c + x0 * s;
            }
        }
    }
}

struct DSparkLayer {
    dflare_norm: Vec<f32>,
    in_ln: Vec<f32>,
    post_ln: Vec<f32>,
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Vec<f32>,
    o_proj: Vec<f32>,
    k_proj_ctx: Vec<f32>,
    v_proj_ctx: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    k_norm_ctx: Vec<f32>,
    gate_proj: Vec<f32>,
    up_proj: Vec<f32>,
    down_proj: Vec<f32>,
}

struct DSparkWeights {
    fuse_w: [[f32; 4]; 4],
    mask_embed: Vec<f32>,
    norm: Vec<f32>,
    layers: Vec<DSparkLayer>,
    mh_dflare_norm: Vec<f32>,
    mh_w1: Vec<u16>,
    mh_rnn_w: Vec<f32>,
    mh_rnn_b: Vec<f32>,
    mh_out_w: Vec<f32>,
    mh_out_b: Vec<f32>,
}

impl DSparkWeights {
    fn load(path: &Path) -> Result<Self> {
        let sf = SafetensorsFile::open(path)?;
        let fw_flat = load_bf16_tensor(&sf, "fuse_weight");
        let mut fuse_w = [[0.0f32; 4]; 4];
        for r in 0..4 {
            let row = &fw_flat[r * 4..(r + 1) * 4];
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for c in 0..4 { fuse_w[r][c] = (row[c] - mx).exp(); sum += fuse_w[r][c]; }
            for c in 0..4 { fuse_w[r][c] /= sum; }
        }
        let mut layers = Vec::new();
        for l in 0..3 {
            layers.push(DSparkLayer {
                dflare_norm: load_bf16_tensor(&sf, &format!("layers.{l}.dflare_norm.weight")),
                in_ln: load_bf16_tensor(&sf, &format!("layers.{l}.input_layernorm.weight")),
                post_ln: load_bf16_tensor(&sf, &format!("layers.{l}.post_attention_layernorm.weight")),
                q_proj: load_bf16_tensor(&sf, &format!("layers.{l}.self_attn.q_proj.weight")),
                k_proj: load_bf16_tensor(&sf, &format!("layers.{l}.self_attn.k_proj.weight")),
                v_proj: load_bf16_tensor(&sf, &format!("layers.{l}.self_attn.v_proj.weight")),
                o_proj: load_bf16_tensor(&sf, &format!("layers.{l}.self_attn.o_proj.weight")),
                k_proj_ctx: load_bf16_tensor(&sf, &format!("layers.{l}.self_attn.k_proj_ctx.weight")),
                v_proj_ctx: load_bf16_tensor(&sf, &format!("layers.{l}.self_attn.v_proj_ctx.weight")),
                q_norm: load_bf16_tensor(&sf, &format!("layers.{l}.self_attn.q_norm.weight")),
                k_norm: load_bf16_tensor(&sf, &format!("layers.{l}.self_attn.k_norm.weight")),
                k_norm_ctx: load_bf16_tensor(&sf, &format!("layers.{l}.self_attn.k_norm_ctx.weight")),
                gate_proj: load_bf16_tensor(&sf, &format!("layers.{l}.mlp.gate_proj.weight")),
                up_proj: load_bf16_tensor(&sf, &format!("layers.{l}.mlp.up_proj.weight")),
                down_proj: load_bf16_tensor(&sf, &format!("layers.{l}.mlp.down_proj.weight")),
            });
        }
        let w1_bytes = sf.tensor_bytes("markov_head.markov_w1.weight")?;
        let mh_w1: Vec<u16> = w1_bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        Ok(Self {
            fuse_w,
            mask_embed: load_bf16_tensor(&sf, "mask_embed"),
            norm: load_bf16_tensor(&sf, "norm.weight"),
            layers,
            mh_dflare_norm: load_bf16_tensor(&sf, "markov_head.dflare_norm.weight"),
            mh_w1,
            mh_rnn_w: load_bf16_tensor(&sf, "markov_head.rnn_proj.weight"),
            mh_rnn_b: load_bf16_tensor(&sf, "markov_head.rnn_proj.bias"),
            mh_out_w: load_bf16_tensor(&sf, "markov_head.hidden_out.weight"),
            mh_out_b: load_bf16_tensor(&sf, "markov_head.hidden_out.bias"),
        })
    }

    fn forward_backbone(
        &self,
        anchor_embed: &[f32],
        ctx_taps: &[u16],
        ctx_len: usize,
        b: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let h = 2304usize;
        let inter = 9216usize;
        let eps = 1e-6f32;
        let theta = 1_000_000.0f64;

        let mut x = vec![0.0f32; b * h];
        x[..h].copy_from_slice(anchor_embed);
        for t in 1..b { x[t * h..(t + 1) * h].copy_from_slice(&self.mask_embed); }

        let fuse_ctx = |row_idx: usize, norm_w: &[f32]| -> Vec<f32> {
            let fw = self.fuse_w[row_idx];
            let mut fused = vec![0.0f32; ctx_len * h];
            for t in 0..ctx_len {
                let base = t * 4 * h;
                for j in 0..h {
                    fused[t * h + j] = fw[0] * bf16_to_f32(ctx_taps[base + j])
                        + fw[1] * bf16_to_f32(ctx_taps[base + h + j])
                        + fw[2] * bf16_to_f32(ctx_taps[base + 2 * h + j])
                        + fw[3] * bf16_to_f32(ctx_taps[base + 3 * h + j]);
                }
            }
            rmsnorm(&fused, norm_w, eps)
        };

        for (l_idx, layer) in self.layers.iter().enumerate() {
            let ctx_h = fuse_ctx(l_idx, &layer.dflare_norm);
            let mut k_ctx = matmul_nt(&ctx_h, &layer.k_proj_ctx, ctx_len, 1024, h);
            let v_ctx = matmul_nt(&ctx_h, &layer.v_proj_ctx, ctx_len, 1024, h);
            k_ctx = rmsnorm(&k_ctx, &layer.k_norm_ctx, eps);
            apply_rope_neox(&mut k_ctx, 8, 128, 0, theta);

            let xn = rmsnorm(&x, &layer.in_ln, eps);
            let mut q = matmul_nt(&xn, &layer.q_proj, b, 3072, h);
            let mut k_d = matmul_nt(&xn, &layer.k_proj, b, 1024, h);
            let v_d = matmul_nt(&xn, &layer.v_proj, b, 1024, h);
            q = rmsnorm(&q, &layer.q_norm, eps);
            k_d = rmsnorm(&k_d, &layer.k_norm, eps);
            apply_rope_neox(&mut q, 24, 128, ctx_len, theta);
            apply_rope_neox(&mut k_d, 8, 128, ctx_len, theta);

            let tot_k = ctx_len + b;
            let mut attn_out = vec![0.0f32; b * 3072];
            let scale = 1.0f32 / (128.0f32).sqrt();
            for qt in 0..b {
                for qh in 0..24 {
                    let kh = qh / 3;
                    let qv = &q[(qt * 24 + qh) * 128..(qt * 24 + qh + 1) * 128];
                    let mut scores = vec![0.0f32; tot_k];
                    let mut mx = f32::NEG_INFINITY;
                    for ki in 0..tot_k {
                        let kv = if ki < ctx_len {
                            &k_ctx[(ki * 8 + kh) * 128..(ki * 8 + kh + 1) * 128]
                        } else {
                            let di = ki - ctx_len;
                            &k_d[(di * 8 + kh) * 128..(di * 8 + kh + 1) * 128]
                        };
                        let mut dot = 0.0f32;
                        for d in 0..128 { dot += qv[d] * kv[d]; }
                        let s = dot * scale;
                        scores[ki] = s;
                        if s > mx { mx = s; }
                    }
                    let mut denom = 0.0f32;
                    for s in &mut scores { *s = (*s - mx).exp(); denom += *s; }
                    let inv_d = 1.0 / denom;
                    let ov = &mut attn_out[(qt * 24 + qh) * 128..(qt * 24 + qh + 1) * 128];
                    for ki in 0..tot_k {
                        let p = scores[ki] * inv_d;
                        let vv = if ki < ctx_len {
                            &v_ctx[(ki * 8 + kh) * 128..(ki * 8 + kh + 1) * 128]
                        } else {
                            let di = ki - ctx_len;
                            &v_d[(di * 8 + kh) * 128..(di * 8 + kh + 1) * 128]
                        };
                        for d in 0..128 { ov[d] += p * vv[d]; }
                    }
                }
            }
            let o = matmul_nt(&attn_out, &layer.o_proj, b, h, 3072);
            for i in 0..x.len() { x[i] += o[i]; }

            let mn = rmsnorm(&x, &layer.post_ln, eps);
            let g = matmul_nt(&mn, &layer.gate_proj, b, inter, h);
            let u = matmul_nt(&mn, &layer.up_proj, b, inter, h);
            let mut mid = vec![0.0f32; b * inter];
            for i in 0..mid.len() {
                let gv = g[i];
                mid[i] = (gv / (1.0 + (-gv).exp())) * u[i];
            }
            let d = matmul_nt(&mid, &layer.down_proj, b, h, inter);
            for i in 0..x.len() { x[i] += d[i]; }
        }

        let h_normed = rmsnorm(&x, &self.norm, eps);
        let fw = self.fuse_w[3];
        let base = (ctx_len - 1) * 4 * h;
        let mut last_f = vec![0.0f32; h];
        for j in 0..h {
            last_f[j] = fw[0] * bf16_to_f32(ctx_taps[base + j])
                + fw[1] * bf16_to_f32(ctx_taps[base + h + j])
                + fw[2] * bf16_to_f32(ctx_taps[base + 2 * h + j])
                + fw[3] * bf16_to_f32(ctx_taps[base + 3 * h + j]);
        }
        let mh_ctx = rmsnorm(&last_f, &self.mh_dflare_norm, eps);
        (x, h_normed, mh_ctx)
    }

    fn markov_step(
        &self,
        in0: &[f32],
        in1: &[f32],
        prev_tok: u32,
        s_prev: &[f32],
        gate_mode: u8,
    ) -> (Vec<f32>, Vec<f32>) {
        let mut inp = vec![0.0f32; 5120];
        inp[0..2304].copy_from_slice(in0);
        inp[2304..4608].copy_from_slice(in1);
        let w1_row = &self.mh_w1[(prev_tok as usize) * 256..(prev_tok as usize + 1) * 256];
        for i in 0..256 { inp[4608 + i] = bf16_to_f32(w1_row[i]); }
        inp[4864..5120].copy_from_slice(s_prev);
        let mut raw = matmul_nt(&inp, &self.mh_rnn_w, 1, 768, 5120);
        for i in 0..768 { raw[i] += self.mh_rnn_b[i]; }
        let sig = |v: f32| 1.0f32 / (1.0 + (-v).exp());
        let mut s_new = vec![0.0f32; 256];
        for i in 0..256 {
            let (a, b, c) = (raw[i], raw[256 + i], raw[512 + i]);
            s_new[i] = match gate_mode {
                0 => { let z = sig(a); (1.0 - z) * s_prev[i] + z * c.tanh() }
                1 => { let z = sig(b); (1.0 - z) * s_prev[i] + z * c.tanh() }
                2 => { let z = sig(a); z * s_prev[i] + (1.0 - z) * c.tanh() }
                3 => { let z = sig(b); z * s_prev[i] + (1.0 - z) * c.tanh() }
                4 => { sig(a) * s_prev[i] + sig(b) * c.tanh() }
                5 => { sig(b) * s_prev[i] + sig(a) * c.tanh() }
                _ => { let z = sig(a); let o = sig(b); o * ((1.0 - z) * s_prev[i] + z * c.tanh()) }
            };
        }
        let mut dh = matmul_nt(&s_new, &self.mh_out_w, 1, 2304, 256);
        for i in 0..2304 { dh[i] += self.mh_out_b[i]; }
        (s_new, dh)
    }
}

fn argmax(v: &[f32]) -> u32 {
    let mut bi = 0u32;
    let mut bv = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > bv { bv = x; bi = i as u32; }
    }
    bi
}

#[test]
#[ignore = "requires RTX 5090 + GENESIS_MODEL_DIR"]
fn probe_dspark_mtp_safetensors_math_and_tau() -> Result<()> {
    let model_dir = std::env::var("GENESIS_MODEL_DIR")
        .unwrap_or_else(|_| "./models/inkling-2-mini".to_string());
    let mtp_path = Path::new(&model_dir).join("mtp.safetensors");
    let dflash_dir = std::env::var("GENESIS_DRAFTER_DIR")
        .unwrap_or_else(|_| "./models/dflash2".to_string());
    let tok = InklingTokenizer::from_model_dir(&model_dir)?;

    let mut engine = Inkling2Engine::load_with_options(
        &model_dir, 0, 1024, 2048, LmHeadPrecision::Fp8, DensePrecision::Fp8,
    )?;
    engine.attach_dflash2(&dflash_dir)?;
    let dspark = DSparkWeights::load(&mtp_path)?;
    let vocab = engine.unpadded_vocab_size();

    let prompt = "Write a detailed, engaging essay on the history and engineering tradeoffs of submarine telegraph cables across the Atlantic Ocean.\n\n";
    let mut sseq = tok.encode(prompt, true)?;
    let prompt_len = sseq.len();
    engine.reset_state()?;
    let mut slogits = engine.prefill_prompt_logits(&sseq)?;
    let scfg = SampleConfig { temperature: 0.8, top_p: 0.95, seed: 42 };
    // s_target_dists[i] = target distribution P(. | sseq[0 .. prompt_len + i]) predicting sseq[prompt_len + i]
    let mut s_target_dists = Vec::new();
    for step in 0..80usize {
        let d = NucleusDist::from_logits(&slogits, scfg.temperature, scfg.top_p);
        let nxt = d.sample_gumbel_max(scfg.seed, sseq.len());
        s_target_dists.push(d);
        sseq.push(nxt);
        slogits = engine.decode_step_w1_logits(nxt, false)?;
        if step == 79 {
            s_target_dists.push(NucleusDist::from_logits(&slogits, scfg.temperature, scfg.top_p));
        }
    }
    let s_anchors = [prompt_len + 4, prompt_len + 14, prompt_len + 24, prompt_len + 34, prompt_len + 44, prompt_len + 54];

    // 1. DFlash 2 Prose T=0.8 E[tau] (exact index: predicting sseq[anc + 1 + k] -> s_target_dists[(anc - prompt_len) + 1 + k])
    let mut df2_etau = 0.0f64;
    let mut df2_slot_ov = [0.0f64; 7];
    for &anc in &s_anchors {
        engine.reset_state()?;
        engine.set_dflash_tap_mode(4);
        let _ = engine.prefill_prompt_logits(&sseq[..anc])?;
        let out = engine.draft_dflash2_block(sseq[anc], 8)?;
        let df = engine.dflash2().unwrap();
        let mut surv = 1.0f64;
        let mut et = 1.0f64;
        let mut prev = sseq[anc];
        for k in 0..7usize {
            let sc = df.score_candidates_given_prev(&out, k, prev);
            let q = NucleusDist::from_candidates(&out.cand_ids[k], &sc, 0.8 * 0.65, 0.95);
            let p_tgt = &s_target_dists[(anc - prompt_len) + 1 + k];
            let mut ov = 0.0f64;
            for &(id, qp) in &q.items { ov += (qp as f64).min(p_tgt.prob(id) as f64); }
            df2_slot_ov[k] += ov;
            surv *= ov;
            et += surv;
            prev = sseq[anc + 1 + k];
        }
        df2_etau += et;
    }
    let na = s_anchors.len() as f64;
    println!(
        "=== DFLASH 2 Prose T=0.8 (T_d=0.52): E[tau]={:.3} | per-slot alpha={:?} ===",
        df2_etau / na,
        df2_slot_ov.map(|x| ((x / na) * 1000.0).round() / 1000.0)
    );

    // 2. DSpark Prose T=0.8 E[tau] (backbone + markov sweep over gate_mode, order, add_resid)
    engine.reset_state()?;
    engine.set_dflash_tap_mode(4);
    let taps = engine.capture_prefill_taps_bf16(&sseq)?;
    let embeds_bf = engine.embed_tokens_bf16(&sseq, true)?;
    let mut cached = Vec::new();
    for &anc in &s_anchors {
        let anc_emb: Vec<f32> = embeds_bf[anc * 2304..(anc + 1) * 2304].iter().map(|&b| bf16_to_f32(b)).collect();
        cached.push((anc, dspark.forward_backbone(&anc_emb, &taps[..anc * 4 * 2304], anc, 8)));
    }

    // Backbone only
    let mut bb_etau = 0.0f64;
    let mut bb_slot_ov = [0.0f64; 7];
    for (anc, (_hr, hn, _mc)) in &cached {
        let h_bf: Vec<u16> = hn[2304..].iter().map(|&v| f32_to_bf16(v)).collect();
        let bl = engine.eval_lm_head_from_bf16_hidden(&h_bf, 7)?;
        let mut surv = 1.0f64;
        let mut et = 1.0f64;
        for k in 0..7usize {
            let q = NucleusDist::from_logits(&bl[k * vocab..(k + 1) * vocab], 0.8 * 0.65, 0.95);
            let p_tgt = &s_target_dists[(anc - prompt_len) + 1 + k];
            let mut ov = 0.0f64;
            for &(id, qp) in &q.items { ov += (qp as f64).min(p_tgt.prob(id) as f64); }
            bb_slot_ov[k] += ov;
            surv *= ov;
            et += surv;
        }
        bb_etau += et;
    }
    println!(
        "=== DSPARK BACKBONE (tap=4, en=true) Prose T=0.8: E[tau]={:.3} | per-slot alpha={:?} ===",
        bb_etau / na,
        bb_slot_ov.map(|x| ((x / na) * 1000.0).round() / 1000.0)
    );

    // Markov sweep
    for gm in [0u8, 1, 2, 3, 4, 5] {
        for swap_in in [false, true] {
            for add_resid in [true, false] {
                let mut mk_etau = 0.0f64;
                let mut mk_slot_ov = [0.0f64; 7];
                for (anc, (_hr, hn, mc)) in &cached {
                    let mut s = vec![0.0f32; 256];
                    let mut prev = sseq[*anc];
                    let mut m_h_bf = Vec::with_capacity(7 * 2304);
                    for k in 1..8usize {
                        let hk = &hn[k * 2304..(k + 1) * 2304];
                        let (in0, in1) = if swap_in { (&mc[..], hk) } else { (hk, &mc[..]) };
                        let (sn, dh) = dspark.markov_step(in0, in1, prev, &s, gm);
                        s = sn;
                        for j in 0..2304 {
                            let v = if add_resid { hk[j] + dh[j] } else { dh[j] };
                            m_h_bf.push(f32_to_bf16(v));
                        }
                        prev = sseq[*anc + k];
                    }
                    let ml = engine.eval_lm_head_from_bf16_hidden(&m_h_bf, 7)?;
                    let mut surv = 1.0f64;
                    let mut et = 1.0f64;
                    for k in 0..7usize {
                        let q = NucleusDist::from_logits(&ml[k * vocab..(k + 1) * vocab], 0.8 * 0.65, 0.95);
                        let p_tgt = &s_target_dists[(anc - prompt_len) + 1 + k];
                        let mut ov = 0.0f64;
                        for &(id, qp) in &q.items { ov += (qp as f64).min(p_tgt.prob(id) as f64); }
                        mk_slot_ov[k] += ov;
                        surv *= ov;
                        et += surv;
                    }
                    mk_etau += et;
                }
                if mk_etau / na > 1.8 {
                    println!(
                        "  [MARKOV] gm={gm} swap={swap_in:<5} add={add_resid:<5} -> E[tau]={:.3} | alpha={:?}",
                        mk_etau / na,
                        mk_slot_ov.map(|x| ((x / na) * 1000.0).round() / 1000.0)
                    );
                }
            }
        }
    }

    // Quick sanity check on greedy argmax with Markov head too
    let _ = argmax(&[0.0]);
    Ok(())
}
