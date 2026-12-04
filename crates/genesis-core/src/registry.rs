use crate::config::{
    DFlash2Config, HfQuantConfig, Inkling2Config, MtpConfig, Qwen4Config, Qwen4HfQuantConfig,
    Qwen4LayerKind, Qwen4Variant,
};
use crate::dtype::DType;
use crate::safetensors::{SafetensorsStore, TensorInfo};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// High-level functional component grouping for memory & coverage reporting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ComponentGroup {
    LlmEmbedUnembed,
    LlmAttnResAndCrossPass,
    LlmAttention,
    LlmControllers,
    LlmMoeRouterAndNorms,
    LlmMoeExpertsNvfp4,
    LlmMoeExpertsMxfp8,
    VisionBackboneAndProjector,
    MtpDrafter,
    DFlash2Drafter,
    // --- Qwen4 Component Groups ---
    Qwen4EmbedUnembed,
    Qwen4HyperConnections,
    Qwen4PleEmbedding,
    Qwen4PleProjections,
    Qwen4GatedDeltaNet,
    Qwen4QsaAttention,
    Qwen4MoeRouterAndShared,
    Qwen4MoeExpertsNvfp4,
    Qwen4MoeExpertsBf16,
    Qwen4DenseMlp,
    Qwen4Vision,
    Qwen4Mtp,
}

impl ComponentGroup {
    pub const fn label(self) -> &'static str {
        match self {
            Self::LlmEmbedUnembed => "LLM Embed / Unembed / Norms",
            Self::LlmAttnResAndCrossPass => "LLM AttnRes & Cross-Pass Queries",
            Self::LlmAttention => "LLM Attention (QKV/O/Rel/Sink/Gate/SConv)",
            Self::LlmControllers => "LLM Recurrent Core Controllers (L6..17)",
            Self::LlmMoeRouterAndNorms => "LLM MoE Router, Norms & MLP SConv",
            Self::LlmMoeExpertsNvfp4 => "LLM MoE Experts NVFP4 (L0..19)",
            Self::LlmMoeExpertsMxfp8 => "LLM MoE Experts MXFP8 (L20..23)",
            Self::VisionBackboneAndProjector => "Vision Backbone (23L ViT) & Projector",
            Self::MtpDrafter => "Built-in MTP (DSpark) Drafter",
            Self::DFlash2Drafter => "External DFlash 2 Drafter",
            Self::Qwen4EmbedUnembed => "Qwen4 Embed / LM Head / Final HC Mixer",
            Self::Qwen4HyperConnections => "Qwen4 Hyper-Connections (Attn & MLP)",
            Self::Qwen4PleEmbedding => "Qwen4 PLE N-gram Table (Host-Pinned FP8)",
            Self::Qwen4PleProjections => "Qwen4 PLE Projections / Norms / Dilated Conv",
            Self::Qwen4GatedDeltaNet => "Qwen4 Gated DeltaNet (Linear Attention)",
            Self::Qwen4QsaAttention => "Qwen4 QSA Sparse Attention & Indexer",
            Self::Qwen4MoeRouterAndShared => "Qwen4 MoE Router & Shared Expert",
            Self::Qwen4MoeExpertsNvfp4 => "Qwen4 MoE Routed Experts (ModelOpt NVFP4)",
            Self::Qwen4MoeExpertsBf16 => "Qwen4 MoE Routed Experts (BF16)",
            Self::Qwen4DenseMlp => "Qwen4 Dense SwiGLU MLP",
            Self::Qwen4Vision => "Qwen4 Vision Encoder (27L ViT) & Merger",
            Self::Qwen4Mtp => "Qwen4 Built-in MTP Layer 0",
        }
    }
}

impl fmt::Display for ComponentGroup {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpectedSpec {
    pub component: ComponentGroup,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub quant_group: Option<String>,
}

#[derive(Debug, Clone)]
pub struct TensorVerification {
    pub name: String,
    pub component: ComponentGroup,
    pub actual_dtype: DType,
    pub actual_shape: Vec<usize>,
    pub nbytes: usize,
    pub quant_group: String,
}

#[derive(Debug, Clone)]
pub struct RegistryValidation {
    pub verified: Vec<TensorVerification>,
    pub unmapped: Vec<String>,
    pub missing: Vec<String>,
    pub mismatches: Vec<String>,
    pub quant_config_issues: Vec<String>,
}

impl RegistryValidation {
    pub fn is_clean(&self) -> bool {
        self.unmapped.is_empty()
            && self.missing.is_empty()
            && self.mismatches.is_empty()
            && self.quant_config_issues.is_empty()
    }
}

/// Build the exhaustive expected tensor schema for Inkling 2 Mini (`model-00001-of-00001.safetensors`).
pub fn expected_inkling2_main_schema(
    cfg: &Inkling2Config,
    quant: Option<&HfQuantConfig>,
) -> BTreeMap<String, ExpectedSpec> {
    let tc = &cfg.text_config;
    let h = tc.hidden_size; // 2304
    let v = tc.vocab_size; // 201024
    let n_q = tc.num_attention_heads; // 24
    let n_kv = tc.num_key_value_heads; // 8
    let hd = tc.head_dim; // 128
    let q_dim = n_q * hd; // 3072
    let kv_dim = n_kv * hd; // 1024
    let r_dim = n_q * tc.d_rel; // 384
    let k_sconv = tc.sconv_kernel_size; // 4
    let n_exp = tc.n_routed_experts; // 128
    let inter = tc.intermediate_size; // 1152
    let gate_rank = tc.loop_config.gate_rank; // 64
    let core_len = tc.loop_config.core_end - tc.loop_config.core_start; // 12
    let cross_pass_rows = core_len * (tc.loop_config.num_passes - 1); // 24

    // Determine which layers use NVFP4 vs MXFP8 from hf_quant_config if present,
    // otherwise fall back to standard Inkling 2 Mini split (0..20 NVFP4, 20..24 MXFP8).
    let mut mxfp8_layers: BTreeSet<usize> = BTreeSet::new();
    let mut quant_map: BTreeMap<String, String> = BTreeMap::new();
    if let Some(qcfg) = quant {
        for grp in &qcfg.model.parameter_groups {
            let label = match &grp.fwd_output_dtype {
                Some(fwd) => format!("{}(fwd:{})", grp.compute_dtype, fwd),
                None => grp.compute_dtype.clone(),
            };
            for t in &grp.tensors {
                quant_map.insert(t.clone(), label.clone());
                if grp.compute_dtype == "mxfp8" {
                    if let Some(layer_idx) = parse_llm_layer_index(t) {
                        mxfp8_layers.insert(layer_idx);
                    }
                }
            }
        }
    } else {
        for l in 20..tc.num_hidden_layers {
            mxfp8_layers.insert(l);
        }
    }

    let mut schema = BTreeMap::new();
    let mut add = |name: String, component: ComponentGroup, dtype: DType, shape: Vec<usize>, fallback_q: &str| {
        let qg = quant_map
            .get(&name)
            .cloned()
            .unwrap_or_else(|| fallback_q.to_string());
        schema.insert(
            name,
            ExpectedSpec {
                component,
                dtype,
                shape,
                quant_group: Some(qg),
            },
        );
    };

    // --- Embeddings & Final Norm & Unembed ---
    add("model.llm.embed.weight".into(), ComponentGroup::LlmEmbedUnembed, DType::BF16, vec![v, h], "bfloat16");
    add("model.llm.embed_norm.weight".into(), ComponentGroup::LlmEmbedUnembed, DType::BF16, vec![h], "bfloat16");
    add("model.llm.norm.weight".into(), ComponentGroup::LlmEmbedUnembed, DType::BF16, vec![h], "bfloat16");
    add("model.llm.unembed.weight".into(), ComponentGroup::LlmEmbedUnembed, DType::BF16, vec![v, h], "bfloat16(fwd:float32)");

    // --- AttnRes & Cross-Pass Queries ---
    // attn_queries.{L-1} exists for layers L = 1..num_hidden_layers (23 tensors: indices 0..22).
    // Global layers L in {5, 11, 17, 23} have index L-1 in {4, 10, 16, 22} and shape [3, H] (separate Q/K/V queries).
    for l in 1..tc.num_hidden_layers {
        let idx = l - 1;
        let shape = if tc.is_global_layer(l) {
            vec![3, h]
        } else {
            vec![h]
        };
        add(
            format!("model.llm.attn_res.attn_queries.{idx}"),
            ComponentGroup::LlmAttnResAndCrossPass,
            DType::F32,
            shape,
            "float32",
        );
    }
    for l in 0..tc.num_hidden_layers {
        add(
            format!("model.llm.attn_res.mlp_queries.{l}"),
            ComponentGroup::LlmAttnResAndCrossPass,
            DType::F32,
            vec![h],
            "float32",
        );
    }
    add(
        "model.llm.attn_res.output_query".into(),
        ComponentGroup::LlmAttnResAndCrossPass,
        DType::F32,
        vec![h],
        "float32",
    );
    add(
        "model.llm.middle_cycle_cross_pass_queries".into(),
        ComponentGroup::LlmAttnResAndCrossPass,
        DType::F32,
        vec![cross_pass_rows, h],
        "float32",
    );
    add(
        "model.llm.middle_cycle_cross_pass_kv_queries".into(),
        ComponentGroup::LlmAttnResAndCrossPass,
        DType::F32,
        vec![cross_pass_rows, h],
        "float32",
    );

    // --- 24 LLM Transformer Layers ---
    for l in 0..tc.num_hidden_layers {
        let p = format!("model.llm.layers.{l}");
        let is_global = tc.is_global_layer(l);

        // Input norms
        if is_global {
            add(format!("{p}.q_input_norm.weight"), ComponentGroup::LlmAttention, DType::BF16, vec![h], "bfloat16");
            add(format!("{p}.k_input_norm.weight"), ComponentGroup::LlmAttention, DType::BF16, vec![h], "bfloat16");
            add(format!("{p}.v_input_norm.weight"), ComponentGroup::LlmAttention, DType::BF16, vec![h], "bfloat16");
        } else {
            add(format!("{p}.attn_norm.weight"), ComponentGroup::LlmAttention, DType::BF16, vec![h], "bfloat16");
        }

        // Attention projections & short convs & relative position / sink / gate
        add(format!("{p}.attn_sconv.weight"), ComponentGroup::LlmAttention, DType::BF16, vec![h, 1, k_sconv], "bfloat16");
        add(format!("{p}.attn.wq_du.weight"), ComponentGroup::LlmAttention, DType::BF16, vec![q_dim, h], "bfloat16");
        add(format!("{p}.attn.wk_dv.weight"), ComponentGroup::LlmAttention, DType::BF16, vec![kv_dim, h], "bfloat16");
        add(format!("{p}.attn.wv_dv.weight"), ComponentGroup::LlmAttention, DType::BF16, vec![kv_dim, h], "bfloat16");
        add(format!("{p}.attn.wo_ud.weight"), ComponentGroup::LlmAttention, DType::BF16, vec![h, q_dim], "bfloat16");
        add(format!("{p}.attn.wr_du.weight"), ComponentGroup::LlmAttention, DType::BF16, vec![r_dim, h], "bfloat16");
        add(format!("{p}.attn.gate_attn.weight"), ComponentGroup::LlmAttention, DType::BF16, vec![q_dim, h], "bfloat16");
        add(format!("{p}.attn.attn_sink_proj.weight"), ComponentGroup::LlmAttention, DType::BF16, vec![n_q, h], "bfloat16");
        add(format!("{p}.attn.q_l2_clip.scale"), ComponentGroup::LlmAttention, DType::BF16, vec![n_q, hd], "bfloat16");
        add(format!("{p}.attn.rel_l2_clip.scale"), ComponentGroup::LlmAttention, DType::BF16, vec![n_q, tc.d_rel], "bfloat16");
        add(format!("{p}.attn.rel_logits_proj.proj"), ComponentGroup::LlmAttention, DType::BF16, vec![tc.d_rel, tc.rel_extent], "bfloat16");

        if is_global {
            // Dynamic input-dependent short convolutions on K and V: static_w [4, 1024], weight_proj [32, 2304] (8 kv heads * 4 taps)
            add(format!("{p}.attn.k_sconv.static_w"), ComponentGroup::LlmAttention, DType::BF16, vec![k_sconv, kv_dim], "bfloat16");
            add(format!("{p}.attn.k_sconv.weight_proj"), ComponentGroup::LlmAttention, DType::BF16, vec![n_kv * k_sconv, h], "bfloat16");
            add(format!("{p}.attn.v_sconv.static_w"), ComponentGroup::LlmAttention, DType::BF16, vec![k_sconv, kv_dim], "bfloat16");
            add(format!("{p}.attn.v_sconv.weight_proj"), ComponentGroup::LlmAttention, DType::BF16, vec![n_kv * k_sconv, h], "bfloat16");
        } else {
            add(format!("{p}.attn.k_sconv.weight"), ComponentGroup::LlmAttention, DType::BF16, vec![kv_dim, 1, k_sconv], "bfloat16");
            add(format!("{p}.attn.v_sconv.weight"), ComponentGroup::LlmAttention, DType::BF16, vec![kv_dim, 1, k_sconv], "bfloat16");
        }

        // Recurrent Core Controllers (layers 6..17)
        if tc.is_core_layer(l) {
            for sub in ["attn", "k", "v", "mlp"] {
                add(format!("{p}.controllers.{sub}.down_weight"), ComponentGroup::LlmControllers, DType::BF16, vec![gate_rank, 2 * h], "bfloat16");
                add(format!("{p}.controllers.{sub}.forget_weight"), ComponentGroup::LlmControllers, DType::BF16, vec![h, gate_rank], "bfloat16");
                add(format!("{p}.controllers.{sub}.gain_weight"), ComponentGroup::LlmControllers, DType::BF16, vec![h, gate_rank], "bfloat16");
            }
        }

        // MoE Router, MLP Norm, MLP SConv
        add(format!("{p}.mlp_norm.weight"), ComponentGroup::LlmMoeRouterAndNorms, DType::BF16, vec![h], "bfloat16");
        add(format!("{p}.mlp_sconv.weight"), ComponentGroup::LlmMoeRouterAndNorms, DType::BF16, vec![h, 1, k_sconv], "bfloat16");
        add(format!("{p}.mlp.gate.weight"), ComponentGroup::LlmMoeRouterAndNorms, DType::BF16, vec![n_exp, h], "bfloat16");
        if tc.use_gate_bias {
            add(format!("{p}.mlp.gate.bias"), ComponentGroup::LlmMoeRouterAndNorms, DType::F32, vec![n_exp], "float32");
        }

        // MoE Experts (NVFP4 on L0..19, MXFP8 on L20..23)
        if mxfp8_layers.contains(&l) {
            let c = ComponentGroup::LlmMoeExpertsMxfp8;
            add(format!("{p}.mlp.experts.w13_weight"), c, DType::F8E4M3, vec![n_exp, 2 * inter, h], "mxfp8");
            add(format!("{p}.mlp.experts.w13_weight_scale"), c, DType::U8, vec![n_exp, 2 * inter, h / 32], "mxfp8_scale");
            add(format!("{p}.mlp.experts.w2_weight"), c, DType::F8E4M3, vec![n_exp, h, inter], "mxfp8");
            add(format!("{p}.mlp.experts.w2_weight_scale"), c, DType::U8, vec![n_exp, h, inter / 32], "mxfp8_scale");
        } else {
            let c = ComponentGroup::LlmMoeExpertsNvfp4;
            add(format!("{p}.mlp.experts.w13_weight"), c, DType::U8, vec![n_exp, 2 * inter, h / 2], "nvfp4");
            add(format!("{p}.mlp.experts.w13_weight_scale"), c, DType::F8E4M3, vec![n_exp, 2 * inter, h / 16], "nvfp4_scale");
            add(format!("{p}.mlp.experts.w13_weight_amax"), c, DType::F32, vec![n_exp], "nvfp4_amax");
            add(format!("{p}.mlp.experts.w13_weight_outer_scale_denominator"), c, DType::F32, vec![1], "nvfp4_outer_denom");
            add(format!("{p}.mlp.experts.w2_weight"), c, DType::U8, vec![n_exp, h, inter / 2], "nvfp4");
            add(format!("{p}.mlp.experts.w2_weight_scale"), c, DType::F8E4M3, vec![n_exp, h, inter / 16], "nvfp4_scale");
            add(format!("{p}.mlp.experts.w2_weight_amax"), c, DType::F32, vec![n_exp], "nvfp4_amax");
            add(format!("{p}.mlp.experts.w2_weight_outer_scale_denominator"), c, DType::F32, vec![1], "nvfp4_outer_denom");
        }
    }

    // --- Vision Backbone (23-layer ViT) & Projector ---
    if let Some(vc) = &cfg.vision_config {
        let vh = vc.hidden_size; // 1024
        let v_mlp = (vh as f64 * vc.mlp_ratio).round() as usize; // 4096
        let patch_in = 3 * vc.native_patch_size * vc.native_patch_size; // 3 * 20 * 20 = 1200
        let pos_grid = vc.posemb_grid_size * vc.posemb_grid_size; // 1024
        let merge_dim = vh * vc.adapter_merge_size * vc.adapter_merge_size; // 4096
        let c = ComponentGroup::VisionBackboneAndProjector;

        add("model.visual.backbone.embeddings.class_embedding".into(), c, DType::BF16, vec![vh], "bfloat16");
        add("model.visual.backbone.embeddings.cls_position_embedding".into(), c, DType::BF16, vec![vh], "bfloat16");
        add("model.visual.backbone.embeddings.patch_embedding.weight".into(), c, DType::BF16, vec![vh, patch_in], "bfloat16");
        add("model.visual.backbone.embeddings.position_embedding".into(), c, DType::BF16, vec![pos_grid, vh], "bfloat16");
        add("model.visual.backbone.ln_pre.weight".into(), c, DType::BF16, vec![vh], "bfloat16");
        add("model.visual.backbone.ln_pre.bias".into(), c, DType::BF16, vec![vh], "bfloat16");

        for l in 0..vc.num_hidden_layers {
            let p = format!("model.visual.backbone.layers.{l}");
            add(format!("{p}.ln_1.weight"), c, DType::BF16, vec![vh], "bfloat16");
            add(format!("{p}.ln_1.bias"), c, DType::BF16, vec![vh], "bfloat16");
            add(format!("{p}.ln_2.weight"), c, DType::BF16, vec![vh], "bfloat16");
            add(format!("{p}.ln_2.bias"), c, DType::BF16, vec![vh], "bfloat16");
            add(format!("{p}.ls_1.gamma"), c, DType::BF16, vec![vh], "bfloat16");
            add(format!("{p}.ls_2.gamma"), c, DType::BF16, vec![vh], "bfloat16");
            add(format!("{p}.self_attn.q_proj.weight"), c, DType::BF16, vec![vh, vh], "bfloat16");
            add(format!("{p}.self_attn.q_proj.bias"), c, DType::BF16, vec![vh], "bfloat16");
            add(format!("{p}.self_attn.k_proj.weight"), c, DType::BF16, vec![vh, vh], "bfloat16");
            add(format!("{p}.self_attn.k_proj.bias"), c, DType::BF16, vec![vh], "bfloat16");
            add(format!("{p}.self_attn.v_proj.weight"), c, DType::BF16, vec![vh, vh], "bfloat16");
            add(format!("{p}.self_attn.v_proj.bias"), c, DType::BF16, vec![vh], "bfloat16");
            add(format!("{p}.self_attn.out_proj.weight"), c, DType::BF16, vec![vh, vh], "bfloat16");
            add(format!("{p}.self_attn.out_proj.bias"), c, DType::BF16, vec![vh], "bfloat16");
            add(format!("{p}.mlp.c_fc.weight"), c, DType::BF16, vec![v_mlp, vh], "bfloat16");
            add(format!("{p}.mlp.c_fc.bias"), c, DType::BF16, vec![v_mlp], "bfloat16");
            add(format!("{p}.mlp.c_proj.weight"), c, DType::BF16, vec![vh, v_mlp], "bfloat16");
            add(format!("{p}.mlp.c_proj.bias"), c, DType::BF16, vec![vh], "bfloat16");
        }

        add("model.visual.proj_in.weight".into(), c, DType::BF16, vec![vc.projection_hidden_dim, merge_dim], "bfloat16");
        add("model.visual.proj_out.weight".into(), c, DType::BF16, vec![vc.text_hidden_size, vc.projection_hidden_dim], "bfloat16");
    }

    schema
}

/// Build the exhaustive expected tensor schema for Inkling 2 Mini built-in MTP (`mtp.safetensors`).
pub fn expected_mtp_schema(cfg: &Inkling2Config, mtp: &MtpConfig) -> BTreeMap<String, ExpectedSpec> {
    let h = mtp.hidden_size; // 2304
    let q_dim = mtp.num_attention_heads * mtp.head_dim; // 3072
    let kv_dim = mtp.num_key_value_heads * mtp.head_dim; // 1024
    let hd = mtp.head_dim; // 128
    let inter = mtp.intermediate_size; // 9216
    let rank = mtp.markov_rank; // 256
    let v = cfg.text_config.vocab_size; // 201024
    let n_targets = mtp.target_layer_ids.len(); // 4
    let c = ComponentGroup::MtpDrafter;

    let mut schema = BTreeMap::new();
    let mut add = |name: String, dtype: DType, shape: Vec<usize>| {
        schema.insert(
            name,
            ExpectedSpec {
                component: c,
                dtype,
                shape,
                quant_group: Some("bfloat16".to_string()),
            },
        );
    };

    add("fuse_weight".into(), DType::BF16, vec![n_targets, n_targets]);
    add("mask_embed".into(), DType::BF16, vec![h]);
    add("norm.weight".into(), DType::BF16, vec![h]);

    for l in 0..mtp.num_hidden_layers {
        let p = format!("layers.{l}");
        add(format!("{p}.dflare_norm.weight"), DType::BF16, vec![h]);
        add(format!("{p}.input_layernorm.weight"), DType::BF16, vec![h]);
        add(format!("{p}.post_attention_layernorm.weight"), DType::BF16, vec![h]);
        add(format!("{p}.self_attn.q_proj.weight"), DType::BF16, vec![q_dim, h]);
        add(format!("{p}.self_attn.k_proj.weight"), DType::BF16, vec![kv_dim, h]);
        add(format!("{p}.self_attn.v_proj.weight"), DType::BF16, vec![kv_dim, h]);
        add(format!("{p}.self_attn.k_proj_ctx.weight"), DType::BF16, vec![kv_dim, h]);
        add(format!("{p}.self_attn.v_proj_ctx.weight"), DType::BF16, vec![kv_dim, h]);
        add(format!("{p}.self_attn.o_proj.weight"), DType::BF16, vec![h, q_dim]);
        add(format!("{p}.self_attn.q_norm.weight"), DType::BF16, vec![hd]);
        add(format!("{p}.self_attn.k_norm.weight"), DType::BF16, vec![hd]);
        add(format!("{p}.self_attn.k_norm_ctx.weight"), DType::BF16, vec![hd]);
        add(format!("{p}.mlp.gate_proj.weight"), DType::BF16, vec![inter, h]);
        add(format!("{p}.mlp.up_proj.weight"), DType::BF16, vec![inter, h]);
        add(format!("{p}.mlp.down_proj.weight"), DType::BF16, vec![h, inter]);
    }

    // Markov RNN head: input is [h_prev (2304) || hidden (2304) || tok_embed_rank (256) || prev_rnn (256)] = 5120 -> 3 * 256 = 768 (GRU gates)
    add("markov_head.dflare_norm.weight".into(), DType::BF16, vec![h]);
    add("markov_head.markov_w1.weight".into(), DType::BF16, vec![v, rank]);
    add("markov_head.rnn_proj.weight".into(), DType::BF16, vec![3 * rank, 2 * h + 2 * rank]);
    add("markov_head.rnn_proj.bias".into(), DType::BF16, vec![3 * rank]);
    add("markov_head.hidden_out.weight".into(), DType::BF16, vec![h, rank]);
    add("markov_head.hidden_out.bias".into(), DType::BF16, vec![h]);

    schema
}

/// Build the exhaustive expected tensor schema for external DFlash 2 drafter (`model.safetensors`).
pub fn expected_dflash2_schema(cfg: &DFlash2Config) -> BTreeMap<String, ExpectedSpec> {
    let h = cfg.hidden_size; // 2304
    let q_dim = cfg.num_attention_heads * cfg.head_dim; // 4096
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim; // 1024
    let hd = cfg.head_dim; // 128
    let inter = cfg.intermediate_size; // 6912
    let v = cfg.vocab_size; // 201024
    let dc = &cfg.dflash_config;
    let rank = dc.selector_rank; // 256
    let n_targets = dc.target_layer_ids.len(); // 4
    let conv_k = dc.conv_kernel_size; // 2
    // kernel_projection projects H -> (H / conv_group_size) * conv_k * conv_k = (2304 / 16) * 2 * 2 = 576
    let conv_proj_out = (h / dc.conv_group_size) * conv_k * conv_k;
    let c = ComponentGroup::DFlash2Drafter;

    let mut schema = BTreeMap::new();
    let mut add = |name: String, dtype: DType, shape: Vec<usize>| {
        schema.insert(
            name,
            ExpectedSpec {
                component: c,
                dtype,
                shape,
                quant_group: Some("bfloat16".to_string()),
            },
        );
    };

    add("fc.weight".into(), DType::BF16, vec![h, n_targets * h]);
    add("hidden_norm.weight".into(), DType::BF16, vec![h]);
    add("norm.weight".into(), DType::BF16, vec![h]);
    add("candidate_selector.hidden_projection.weight".into(), DType::BF16, vec![rank, h]);
    add("candidate_selector.predecessor_codebook".into(), DType::BF16, vec![v, rank]);
    add("candidate_selector.successor_codebook".into(), DType::BF16, vec![v, rank]);

    for l in 0..cfg.num_hidden_layers {
        let p = format!("layers.{l}");
        add(format!("{p}.input_layernorm.weight"), DType::BF16, vec![h]);
        add(format!("{p}.post_attention_layernorm.weight"), DType::BF16, vec![h]);
        add(format!("{p}.attention_conv.base_kernel"), DType::BF16, vec![conv_k, conv_k, h]);
        add(format!("{p}.attention_conv.kernel_projection.weight"), DType::BF16, vec![conv_proj_out, h]);
        add(format!("{p}.mlp_conv.base_kernel"), DType::BF16, vec![conv_k, conv_k, h]);
        add(format!("{p}.mlp_conv.kernel_projection.weight"), DType::BF16, vec![conv_proj_out, h]);
        add(format!("{p}.self_attn.q_proj.weight"), DType::BF16, vec![q_dim, h]);
        add(format!("{p}.self_attn.k_proj.weight"), DType::BF16, vec![kv_dim, h]);
        add(format!("{p}.self_attn.v_proj.weight"), DType::BF16, vec![kv_dim, h]);
        add(format!("{p}.self_attn.o_proj.weight"), DType::BF16, vec![h, q_dim]);
        add(format!("{p}.self_attn.q_norm.weight"), DType::BF16, vec![hd]);
        add(format!("{p}.self_attn.k_norm.weight"), DType::BF16, vec![hd]);
        add(format!("{p}.mlp.gate_proj.weight"), DType::BF16, vec![inter, h]);
        add(format!("{p}.mlp.up_proj.weight"), DType::BF16, vec![inter, h]);
        add(format!("{p}.mlp.down_proj.weight"), DType::BF16, vec![h, inter]);
    }

    schema
}

// ============================================================================
// Qwen4 Registry (MoE 35B-A3B NVFP4/BF16 + Dense 27B)
// ============================================================================

fn is_prime_u64(v: u64) -> bool {
    if v < 2 {
        return false;
    }
    if v.is_multiple_of(2) {
        return v == 2;
    }
    let mut d = 3u64;
    while d * d <= v {
        if v.is_multiple_of(d) {
            return false;
        }
        d += 2;
    }
    true
}

/// Find the `count`-th prime strictly greater than `start` (matches `modeling_qwen4_moe.py`).
pub fn find_nth_prime_after(start: u64, count: usize) -> u64 {
    let mut p = start;
    for _ in 0..count {
        p += 1;
        while !is_prime_u64(p) {
            p += 1;
        }
    }
    p
}

/// Compute the padded PLE n-gram vocabulary size and per-shard row count for a PLE layer.
pub fn qwen4_ple_vocab_geometry(
    ngram_vocab_size_base: usize,
    ngram_heads: usize,
    ple_layer_index: usize,
    make_divisible_by: usize,
    split_ngram_parts: usize,
) -> (usize, usize) {
    let mut total_vocab = 0usize;
    for head_idx in 0..ngram_heads {
        let global_head_idx = ple_layer_index * ngram_heads + head_idx;
        let size =
            find_nth_prime_after((ngram_vocab_size_base - 1) as u64, global_head_idx + 1) as usize;
        total_vocab += size;
    }
    let div = make_divisible_by.max(1);
    let padded = total_vocab.div_ceil(div) * div;
    let shard_rows = if split_ngram_parts > 0 {
        padded / split_ngram_parts
    } else {
        padded
    };
    (padded, shard_rows)
}

/// Canonical Qwen4 tensor registry covering 100% of tensors in both `Qwen4-35B-A3B` (MoE + PLE +
/// ModelOpt NVFP4 + Vision + MTP) and `Qwen4-27B` (Dense SwiGLU + Vision).
pub struct Qwen4Registry;

impl Qwen4Registry {
    /// Build the exhaustive expected tensor schema for a Qwen4 checkpoint.
    pub fn expected_schema(
        cfg: &Qwen4Config,
        has_mtp_in_store: bool,
        has_vision_in_store: bool,
    ) -> BTreeMap<String, ExpectedSpec> {
        let tc = &cfg.text_config;
        let h = tc.hidden_size;
        let hc = tc.hc_count;
        let hc_dim = tc.hc_dim();
        let hc_lr = tc.hc_lowrank;
        let v = tc.vocab_size;

        let lm_prefix = if cfg.language_model_only {
            "model"
        } else {
            "model.language_model"
        };

        let is_nvfp4_experts = cfg.has_modelopt_nvfp4_experts();
        let is_fp8_ple = cfg.has_fp8_ple();

        let mut schema = BTreeMap::new();
        let mut add =
            |name: String, component: ComponentGroup, dtype: DType, shape: Vec<usize>, qg: &str| {
                schema.insert(
                    name,
                    ExpectedSpec {
                        component,
                        dtype,
                        shape,
                        quant_group: Some(qg.to_string()),
                    },
                );
            };

        // --- Embed / LM Head / Final Hyper-Connection Mixer ---
        add(
            format!("{lm_prefix}.embed_tokens.weight"),
            ComponentGroup::Qwen4EmbedUnembed,
            DType::BF16,
            vec![v, h],
            "bfloat16(host)",
        );
        if !cfg.tie_word_embeddings && !tc.tie_word_embeddings {
            add(
                "lm_head.weight".into(),
                ComponentGroup::Qwen4EmbedUnembed,
                DType::BF16,
                vec![v, h],
                "bfloat16",
            );
        }
        add(
            format!("{lm_prefix}.hyper_connection_mixer.hc_norm.weight"),
            ComponentGroup::Qwen4EmbedUnembed,
            DType::BF16,
            vec![hc_dim],
            "bfloat16",
        );
        add(
            format!("{lm_prefix}.hyper_connection_mixer.input_mix_weight_down.weight"),
            ComponentGroup::Qwen4EmbedUnembed,
            DType::BF16,
            vec![hc_lr, hc_dim],
            "bfloat16",
        );
        add(
            format!("{lm_prefix}.hyper_connection_mixer.input_mix_weight_up.weight"),
            ComponentGroup::Qwen4EmbedUnembed,
            DType::BF16,
            vec![hc_dim, hc_lr],
            "bfloat16",
        );

        let layer_kinds = tc.resolved_layer_kinds().unwrap_or_default();
        let key_dim = tc.linear_num_key_heads * tc.linear_key_head_dim;
        let val_dim = tc.linear_num_value_heads * tc.linear_value_head_dim;
        let conv_dim = 2 * key_dim + val_dim;
        let q_proj_out = tc.num_attention_heads * tc.head_dim * 2;
        let kv_proj_out = tc.num_key_value_heads * tc.head_dim;
        let o_proj_in = tc.num_attention_heads * tc.head_dim;
        let idx_qk_out = (tc.indexer_n_heads + tc.indexer_kv_heads) * tc.indexer_head_dim;

        // --- Decoder Layers ---
        for (l, &kind) in layer_kinds.iter().enumerate() {
            let p = format!("{lm_prefix}.layers.{l}");

            // PLE (e.g. layer 1 for ple_layer_ids = [2])
            if let Some(ple_idx) = tc.ple_layer_ids.iter().position(|&id| id == l + 1) {
                let ple_dim = tc.effective_ple_embed_dim();
                let ngram_heads = tc.ple_ngram_heads();
                let ple_hd = tc.ple_head_dim();
                let parts = tc.split_ngram_parts;
                let (padded_vocab, shard_rows) = qwen4_ple_vocab_geometry(
                    tc.ngram_vocab_size_base,
                    ngram_heads,
                    ple_idx,
                    tc.make_ngram_vocab_size_divisible_by,
                    parts,
                );

                // PLE projections, norms, dilated conv1d
                add(format!("{p}.ple.key_proj.weight"), ComponentGroup::Qwen4PleProjections, DType::BF16, vec![hc_dim, ple_dim], "bfloat16");
                add(format!("{p}.ple.value_proj.weight"), ComponentGroup::Qwen4PleProjections, DType::BF16, vec![h, ple_dim], "bfloat16");
                add(format!("{p}.ple.norm_key.weight"), ComponentGroup::Qwen4PleProjections, DType::BF16, vec![hc_dim], "bfloat16");
                add(format!("{p}.ple.norm_query.weight"), ComponentGroup::Qwen4PleProjections, DType::BF16, vec![hc_dim], "bfloat16");
                add(format!("{p}.ple.norm_conv.weight"), ComponentGroup::Qwen4PleProjections, DType::BF16, vec![hc_dim], "bfloat16");
                add(format!("{p}.ple.conv1d.weight"), ComponentGroup::Qwen4PleProjections, DType::BF16, vec![hc_dim, 1, tc.ple_conv_kernel_size], "bfloat16");

                // PLE metadata buffers
                add(format!("{p}.ple.ple_embedding.layer_multipliers"), ComponentGroup::Qwen4PleEmbedding, DType::I64, vec![tc.ngram_size], "int64");
                add(format!("{p}.ple.ple_embedding.ngram_heads_vocab_sizes"), ComponentGroup::Qwen4PleEmbedding, DType::I64, vec![ngram_heads], "int64");
                add(format!("{p}.ple.ple_embedding.ngram_heads_offsets"), ComponentGroup::Qwen4PleEmbedding, DType::I64, vec![ngram_heads], "int64");

                let emb_dt = if is_fp8_ple { DType::F8E4M3 } else { DType::BF16 };
                let emb_qg = if is_fp8_ple { "fp8(host)" } else { "bfloat16(host)" };
                if parts > 0 {
                    for s in 0..parts {
                        add(
                            format!("{p}.ple.ple_embedding.ngram_embedding.shard_{s}.weight"),
                            ComponentGroup::Qwen4PleEmbedding,
                            emb_dt,
                            vec![shard_rows, ple_hd],
                            emb_qg,
                        );
                    }
                } else {
                    add(
                        format!("{p}.ple.ple_embedding.ngram_embedding.weight"),
                        ComponentGroup::Qwen4PleEmbedding,
                        emb_dt,
                        vec![padded_vocab, ple_hd],
                        emb_qg,
                    );
                }
                if is_fp8_ple {
                    add(
                        format!("{p}.ple.ple_embedding.ngram_embedding.weight_scale"),
                        ComponentGroup::Qwen4PleEmbedding,
                        DType::F32,
                        vec![1],
                        "fp8_scale",
                    );
                }
            }

            // Attention & MLP Hyper-Connections
            for hc_name in ["attn_hyper_connection", "mlp_hyper_connection"] {
                add(format!("{p}.{hc_name}.hc_norm.weight"), ComponentGroup::Qwen4HyperConnections, DType::BF16, vec![hc_dim], "bfloat16");
                add(format!("{p}.{hc_name}.input_mix_weight_down.weight"), ComponentGroup::Qwen4HyperConnections, DType::BF16, vec![hc_lr, hc_dim], "bfloat16");
                add(format!("{p}.{hc_name}.input_mix_weight_up.weight"), ComponentGroup::Qwen4HyperConnections, DType::BF16, vec![hc_dim, hc_lr], "bfloat16");
                add(format!("{p}.{hc_name}.block_inject_weight.weight"), ComponentGroup::Qwen4HyperConnections, DType::BF16, vec![hc, hc_dim], "bfloat16");
            }

            // Attention / Gated DeltaNet block
            match kind {
                Qwen4LayerKind::LinearAttention => {
                    let c = ComponentGroup::Qwen4GatedDeltaNet;
                    add(format!("{p}.linear_attn.A_log"), c, DType::BF16, vec![tc.linear_num_value_heads], "bfloat16");
                    add(format!("{p}.linear_attn.dt_bias"), c, DType::BF16, vec![tc.linear_num_value_heads], "bfloat16");
                    add(format!("{p}.linear_attn.conv1d.weight"), c, DType::BF16, vec![conv_dim, 1, tc.linear_conv_kernel_dim], "bfloat16");
                    add(format!("{p}.linear_attn.in_proj_a.weight"), c, DType::BF16, vec![tc.linear_num_value_heads, h], "bfloat16");
                    add(format!("{p}.linear_attn.in_proj_b.weight"), c, DType::BF16, vec![tc.linear_num_value_heads, h], "bfloat16");
                    add(format!("{p}.linear_attn.in_proj_qkv.weight"), c, DType::BF16, vec![conv_dim, h], "bfloat16");
                    add(format!("{p}.linear_attn.in_proj_z.weight"), c, DType::BF16, vec![val_dim, h], "bfloat16");
                    add(format!("{p}.linear_attn.norm.weight"), c, DType::BF16, vec![tc.linear_value_head_dim], "bfloat16");
                    add(format!("{p}.linear_attn.out_proj.weight"), c, DType::BF16, vec![h, val_dim], "bfloat16");
                }
                Qwen4LayerKind::QsaAttention => {
                    let c = ComponentGroup::Qwen4QsaAttention;
                    add(format!("{p}.self_attn.q_proj.weight"), c, DType::BF16, vec![q_proj_out, h], "bfloat16");
                    add(format!("{p}.self_attn.k_proj.weight"), c, DType::BF16, vec![kv_proj_out, h], "bfloat16");
                    add(format!("{p}.self_attn.v_proj.weight"), c, DType::BF16, vec![kv_proj_out, h], "bfloat16");
                    add(format!("{p}.self_attn.o_proj.weight"), c, DType::BF16, vec![h, o_proj_in], "bfloat16");
                    add(format!("{p}.self_attn.q_norm.weight"), c, DType::BF16, vec![tc.head_dim], "bfloat16");
                    add(format!("{p}.self_attn.k_norm.weight"), c, DType::BF16, vec![tc.head_dim], "bfloat16");
                    add(format!("{p}.self_attn.indexer.index_qk_proj.weight"), c, DType::BF16, vec![idx_qk_out, h], "bfloat16");
                    add(format!("{p}.self_attn.indexer.q_layernorm.weight"), c, DType::BF16, vec![tc.indexer_head_dim], "bfloat16");
                    add(format!("{p}.self_attn.indexer.k_layernorm.weight"), c, DType::BF16, vec![tc.indexer_head_dim], "bfloat16");
                }
            }

            // MLP (MoE or Dense)
            match tc.variant() {
                Qwen4Variant::Moe => {
                    let n_exp = tc.num_experts.unwrap_or(256);
                    let inter = tc.moe_intermediate_size.unwrap_or(512);
                    let shared_inter = tc.shared_expert_intermediate_size.unwrap_or(512);

                    let cs = ComponentGroup::Qwen4MoeRouterAndShared;
                    add(format!("{p}.mlp.gate.weight"), cs, DType::BF16, vec![n_exp, h], "bfloat16");
                    add(format!("{p}.mlp.shared_expert.gate_proj.weight"), cs, DType::BF16, vec![shared_inter, h], "bfloat16");
                    add(format!("{p}.mlp.shared_expert.up_proj.weight"), cs, DType::BF16, vec![shared_inter, h], "bfloat16");
                    add(format!("{p}.mlp.shared_expert.down_proj.weight"), cs, DType::BF16, vec![h, shared_inter], "bfloat16");
                    add(format!("{p}.mlp.shared_expert_gate.weight"), cs, DType::BF16, vec![1, h], "bfloat16");

                    if is_nvfp4_experts {
                        let ce = ComponentGroup::Qwen4MoeExpertsNvfp4;
                        for e in 0..n_exp {
                            let ep = format!("{p}.mlp.experts.{e}");
                            for proj in ["gate_proj", "up_proj"] {
                                add(format!("{ep}.{proj}.weight"), ce, DType::U8, vec![inter, h / 2], "nvfp4");
                                add(format!("{ep}.{proj}.weight_scale"), ce, DType::F8E4M3, vec![inter, h / 16], "nvfp4_scale");
                                add(format!("{ep}.{proj}.weight_scale_2"), ce, DType::F32, vec![], "nvfp4_scale_2");
                                add(format!("{ep}.{proj}.input_scale"), ce, DType::F32, vec![], "nvfp4_input_scale");
                            }
                            add(format!("{ep}.down_proj.weight"), ce, DType::U8, vec![h, inter / 2], "nvfp4");
                            add(format!("{ep}.down_proj.weight_scale"), ce, DType::F8E4M3, vec![h, inter / 16], "nvfp4_scale");
                            add(format!("{ep}.down_proj.weight_scale_2"), ce, DType::F32, vec![], "nvfp4_scale_2");
                            add(format!("{ep}.down_proj.input_scale"), ce, DType::F32, vec![], "nvfp4_input_scale");
                        }
                    } else {
                        let ce = ComponentGroup::Qwen4MoeExpertsBf16;
                        add(format!("{p}.mlp.experts.gate_up_proj"), ce, DType::BF16, vec![n_exp, 2 * inter, h], "bfloat16");
                        add(format!("{p}.mlp.experts.down_proj"), ce, DType::BF16, vec![n_exp, h, inter], "bfloat16");
                    }
                }
                Qwen4Variant::Dense => {
                    let inter = tc.intermediate_size.unwrap_or(12288);
                    let cd = ComponentGroup::Qwen4DenseMlp;
                    add(format!("{p}.mlp.gate_proj.weight"), cd, DType::BF16, vec![inter, h], "bfloat16");
                    add(format!("{p}.mlp.up_proj.weight"), cd, DType::BF16, vec![inter, h], "bfloat16");
                    add(format!("{p}.mlp.down_proj.weight"), cd, DType::BF16, vec![h, inter], "bfloat16");
                }
            }
        }

        // --- Vision Encoder (27L ViT + PatchEmbed + PosEmbed + Merger) ---
        if has_vision_in_store {
            if let Some(vc) = &cfg.vision_config {
                let cv = ComponentGroup::Qwen4Vision;
                let vh = vc.hidden_size;
                let v_inter = vc.intermediate_size;
                let merge_dim = vh * vc.spatial_merge_size * vc.spatial_merge_size;

                add(
                    "model.visual.patch_embed.proj.weight".into(),
                    cv,
                    DType::BF16,
                    vec![vh, vc.in_channels, vc.temporal_patch_size, vc.patch_size, vc.patch_size],
                    "bfloat16",
                );
                add("model.visual.patch_embed.proj.bias".into(), cv, DType::BF16, vec![vh], "bfloat16");
                add("model.visual.pos_embed.weight".into(), cv, DType::BF16, vec![vc.num_position_embeddings, vh], "bfloat16");

                for b in 0..vc.depth {
                    let bp = format!("model.visual.blocks.{b}");
                    add(format!("{bp}.norm1.weight"), cv, DType::BF16, vec![vh], "bfloat16");
                    add(format!("{bp}.norm1.bias"), cv, DType::BF16, vec![vh], "bfloat16");
                    add(format!("{bp}.norm2.weight"), cv, DType::BF16, vec![vh], "bfloat16");
                    add(format!("{bp}.norm2.bias"), cv, DType::BF16, vec![vh], "bfloat16");
                    add(format!("{bp}.attn.qkv.weight"), cv, DType::BF16, vec![3 * vh, vh], "bfloat16");
                    add(format!("{bp}.attn.qkv.bias"), cv, DType::BF16, vec![3 * vh], "bfloat16");
                    add(format!("{bp}.attn.proj.weight"), cv, DType::BF16, vec![vh, vh], "bfloat16");
                    add(format!("{bp}.attn.proj.bias"), cv, DType::BF16, vec![vh], "bfloat16");
                    add(format!("{bp}.mlp.linear_fc1.weight"), cv, DType::BF16, vec![v_inter, vh], "bfloat16");
                    add(format!("{bp}.mlp.linear_fc1.bias"), cv, DType::BF16, vec![v_inter], "bfloat16");
                    add(format!("{bp}.mlp.linear_fc2.weight"), cv, DType::BF16, vec![vh, v_inter], "bfloat16");
                    add(format!("{bp}.mlp.linear_fc2.bias"), cv, DType::BF16, vec![vh], "bfloat16");
                }

                add("model.visual.merger.norm.weight".into(), cv, DType::BF16, vec![vh], "bfloat16");
                add("model.visual.merger.norm.bias".into(), cv, DType::BF16, vec![vh], "bfloat16");
                add("model.visual.merger.linear_fc1.weight".into(), cv, DType::BF16, vec![merge_dim, merge_dim], "bfloat16");
                add("model.visual.merger.linear_fc1.bias".into(), cv, DType::BF16, vec![merge_dim], "bfloat16");
                add("model.visual.merger.linear_fc2.weight".into(), cv, DType::BF16, vec![vc.out_hidden_size, merge_dim], "bfloat16");
                add("model.visual.merger.linear_fc2.bias".into(), cv, DType::BF16, vec![vc.out_hidden_size], "bfloat16");
            }
        }

        // --- Built-in MTP (Layer 0) ---
        if has_mtp_in_store && tc.mtp_layers() > 0 {
            let cm = ComponentGroup::Qwen4Mtp;
            add("mtp.pre_fc_norm_embedding.weight".into(), cm, DType::BF16, vec![h], "bfloat16");
            add("mtp.pre_fc_norm_hidden.weight".into(), cm, DType::BF16, vec![hc_dim], "bfloat16");
            add("mtp.fc_embedding.weight".into(), cm, DType::BF16, vec![h, h], "bfloat16");
            add("mtp.fc_hidden.weight".into(), cm, DType::BF16, vec![h, h], "bfloat16");
            add("mtp.hyper_connection_mixer.hc_norm.weight".into(), cm, DType::BF16, vec![hc_dim], "bfloat16");
            add("mtp.hyper_connection_mixer.input_mix_weight_down.weight".into(), cm, DType::BF16, vec![hc_lr, hc_dim], "bfloat16");
            add("mtp.hyper_connection_mixer.input_mix_weight_up.weight".into(), cm, DType::BF16, vec![hc_dim, hc_lr], "bfloat16");

            for ml in 0..tc.mtp_layers() {
                let mp = format!("mtp.layers.{ml}");
                for hc_name in ["attn_hyper_connection", "mlp_hyper_connection"] {
                    add(format!("{mp}.{hc_name}.hc_norm.weight"), cm, DType::BF16, vec![hc_dim], "bfloat16");
                    add(format!("{mp}.{hc_name}.input_mix_weight_down.weight"), cm, DType::BF16, vec![hc_lr, hc_dim], "bfloat16");
                    add(format!("{mp}.{hc_name}.input_mix_weight_up.weight"), cm, DType::BF16, vec![hc_dim, hc_lr], "bfloat16");
                    add(format!("{mp}.{hc_name}.block_inject_weight.weight"), cm, DType::BF16, vec![hc, hc_dim], "bfloat16");
                }
                add(format!("{mp}.self_attn.q_proj.weight"), cm, DType::BF16, vec![q_proj_out, h], "bfloat16");
                add(format!("{mp}.self_attn.k_proj.weight"), cm, DType::BF16, vec![kv_proj_out, h], "bfloat16");
                add(format!("{mp}.self_attn.v_proj.weight"), cm, DType::BF16, vec![kv_proj_out, h], "bfloat16");
                add(format!("{mp}.self_attn.o_proj.weight"), cm, DType::BF16, vec![h, o_proj_in], "bfloat16");
                add(format!("{mp}.self_attn.q_norm.weight"), cm, DType::BF16, vec![tc.head_dim], "bfloat16");
                add(format!("{mp}.self_attn.k_norm.weight"), cm, DType::BF16, vec![tc.head_dim], "bfloat16");
                add(format!("{mp}.self_attn.indexer.index_qk_proj.weight"), cm, DType::BF16, vec![idx_qk_out, h], "bfloat16");
                add(format!("{mp}.self_attn.indexer.q_layernorm.weight"), cm, DType::BF16, vec![tc.indexer_head_dim], "bfloat16");
                add(format!("{mp}.self_attn.indexer.k_layernorm.weight"), cm, DType::BF16, vec![tc.indexer_head_dim], "bfloat16");

                match tc.variant() {
                    Qwen4Variant::Moe => {
                        let n_exp = tc.num_experts.unwrap_or(256);
                        let inter = tc.moe_intermediate_size.unwrap_or(512);
                        let shared_inter = tc.shared_expert_intermediate_size.unwrap_or(512);
                        add(format!("{mp}.mlp.gate.weight"), cm, DType::BF16, vec![n_exp, h], "bfloat16");
                        add(format!("{mp}.mlp.shared_expert.gate_proj.weight"), cm, DType::BF16, vec![shared_inter, h], "bfloat16");
                        add(format!("{mp}.mlp.shared_expert.up_proj.weight"), cm, DType::BF16, vec![shared_inter, h], "bfloat16");
                        add(format!("{mp}.mlp.shared_expert.down_proj.weight"), cm, DType::BF16, vec![h, shared_inter], "bfloat16");
                        add(format!("{mp}.mlp.shared_expert_gate.weight"), cm, DType::BF16, vec![1, h], "bfloat16");
                        add(format!("{mp}.mlp.experts.gate_up_proj"), cm, DType::BF16, vec![n_exp, 2 * inter, h], "bfloat16");
                        add(format!("{mp}.mlp.experts.down_proj"), cm, DType::BF16, vec![n_exp, h, inter], "bfloat16");
                    }
                    Qwen4Variant::Dense => {
                        let inter = tc.intermediate_size.unwrap_or(12288);
                        add(format!("{mp}.mlp.gate_proj.weight"), cm, DType::BF16, vec![inter, h], "bfloat16");
                        add(format!("{mp}.mlp.up_proj.weight"), cm, DType::BF16, vec![inter, h], "bfloat16");
                        add(format!("{mp}.mlp.down_proj.weight"), cm, DType::BF16, vec![h, inter], "bfloat16");
                    }
                }
            }
        }

        schema
    }

    /// Validate a loaded Qwen4 `SafetensorsStore` + optional ModelOpt `hf_quant_config.json`.
    pub fn validate(
        store: &SafetensorsStore,
        cfg: &Qwen4Config,
        hf_quant: Option<&Qwen4HfQuantConfig>,
    ) -> RegistryValidation {
        let has_mtp = store.tensors().keys().any(|k| k.starts_with("mtp."));
        let has_vision = store.tensors().keys().any(|k| k.starts_with("model.visual."));
        let expected = Self::expected_schema(cfg, has_mtp, has_vision);
        let mut val = validate_store(store, &expected, None);

        // Cross-check ModelOpt hf_quant_config.json quantized_layers against actual store.
        if let Some(hq) = hf_quant {
            for (prefix, entry) in &hq.quantization.quantized_layers {
                if entry.quant_algo.eq_ignore_ascii_case("NVFP4") {
                    let probe = format!("{prefix}.0.gate_proj.weight");
                    match store.tensor_info(&probe) {
                        Some(info) if info.dtype == DType::U8 => {}
                        Some(info) => val.quant_config_issues.push(format!(
                            "hf_quant_config marks {prefix} as NVFP4 but {probe} has dtype {}",
                            info.dtype
                        )),
                        None => val.quant_config_issues.push(format!(
                            "hf_quant_config marks {prefix} as NVFP4 but {probe} is missing"
                        )),
                    }
                } else if entry.quant_algo.eq_ignore_ascii_case("FP8") {
                    let probe_scale = format!("{prefix}.weight_scale");
                    if store.tensor_info(&probe_scale).is_none() {
                        val.quant_config_issues.push(format!(
                            "hf_quant_config marks {prefix} as FP8 but {probe_scale} is missing"
                        ));
                    }
                }
            }
        }

        val
    }
}

/// Predicate classifying whether a Qwen4 BF16 dense tensor stays in BF16/FP32 under Layout B
/// (small sensitive weights: conv1d, in_proj_a/b, A_log, dt_bias, mlp.gate, shared_expert_gate,
/// block_inject_weight, ple.*, all RMSNorms, or any tensor with `< 256*2048` elements).
pub fn qwen4_is_sensitive_bf16_tensor(name: &str, shape: &[usize]) -> bool {
    if shape.len() != 2 {
        return true;
    }
    const KEEP_KEYWORDS: &[&str] = &[
        "conv1d",
        "in_proj_a",
        "in_proj_b",
        "A_log",
        "dt_bias",
        "mlp.gate",
        "shared_expert_gate",
        "block_inject_weight",
        ".ple.",
        "norm",
        "layernorm",
    ];
    if KEEP_KEYWORDS.iter().any(|kw| name.contains(kw)) {
        return true;
    }
    let rows = shape[0];
    let cols = shape[1];
    rows.saturating_mul(cols) < 256 * 2048 || !cols.is_multiple_of(32)
}

/// Exact Qwen4 GPU & Host VRAM budgets across Layout A, Layout B, and Layout B-Strict.
#[derive(Debug, Clone, Default)]
pub struct Qwen4VramBudgets {
    pub host_embed_bytes: usize,
    pub host_ple_bytes: usize,
    pub vision_lazy_bytes: usize,
    pub moe_nvfp4_bytes: usize,
    pub dense_large_bf16_bytes: usize,
    pub dense_large_mxfp8_bytes: usize,
    pub dense_sensitive_bf16_bytes: usize,
    pub lm_head_bf16_bytes: usize,
    pub lm_head_mxfp8_bytes: usize,
    pub mtp_dense_bf16_bytes: usize,
    pub mtp_dense_mxfp8_bytes: usize,
    pub mtp_sensitive_bytes: usize,
    pub mtp_experts_bf16_bytes: usize,
    pub mtp_experts_nvfp4_bytes: usize,
}

impl Qwen4VramBudgets {
    pub fn from_verified(verified: &[TensorVerification]) -> Self {
        let mut b = Self::default();
        for tv in verified {
            let k = tv.name.as_str();
            let sh = tv.actual_shape.as_slice();
            let nb = tv.nbytes;
            if k.ends_with(".embed_tokens.weight") {
                b.host_embed_bytes += nb;
            } else if k.contains(".ple.ple_embedding.") {
                b.host_ple_bytes += nb;
            } else if k.starts_with("model.visual.") {
                b.vision_lazy_bytes += nb;
            } else if k.starts_with("mtp.") {
                if k.contains(".mlp.experts.") {
                    b.mtp_experts_bf16_bytes += nb;
                    let numel: usize = sh.iter().copied().product();
                    let n_exp = sh.first().copied().unwrap_or(256);
                    b.mtp_experts_nvfp4_bytes += numel / 2 + numel / 16 + n_exp * 8;
                } else if qwen4_is_sensitive_bf16_tensor(k, sh) {
                    b.mtp_sensitive_bytes += nb;
                } else {
                    b.mtp_dense_bf16_bytes += nb;
                    b.mtp_dense_mxfp8_bytes += sh[0] * sh[1] + sh[0] * (sh[1] / 32);
                }
            } else if k.contains(".mlp.experts.") {
                if !k.ends_with(".input_scale") {
                    if tv.actual_dtype == DType::BF16 {
                        let numel: usize = sh.iter().copied().product();
                        b.moe_nvfp4_bytes += numel / 2 + numel / 16;
                    } else {
                        b.moe_nvfp4_bytes += nb;
                    }
                }
            } else if k == "lm_head.weight" {
                b.lm_head_bf16_bytes += nb;
                if sh.len() == 2 && sh[1].is_multiple_of(32) {
                    b.lm_head_mxfp8_bytes += sh[0] * sh[1] + sh[0] * (sh[1] / 32);
                } else {
                    b.lm_head_mxfp8_bytes += nb;
                }
            } else if qwen4_is_sensitive_bf16_tensor(k, sh) {
                b.dense_sensitive_bf16_bytes += nb;
            } else {
                b.dense_large_bf16_bytes += nb;
                b.dense_large_mxfp8_bytes += sh[0] * sh[1] + sh[0] * (sh[1] / 32);
            }
        }
        b
    }

    pub fn layout_a_core_bytes(&self) -> usize {
        self.moe_nvfp4_bytes
            + self.dense_large_bf16_bytes
            + self.dense_sensitive_bf16_bytes
            + self.lm_head_bf16_bytes
    }

    pub fn layout_a_with_mtp_bytes(&self) -> usize {
        self.layout_a_core_bytes()
            + self.mtp_dense_bf16_bytes
            + self.mtp_sensitive_bytes
            + self.mtp_experts_nvfp4_bytes
    }

    pub fn layout_b_core_bytes(&self) -> usize {
        self.moe_nvfp4_bytes
            + self.dense_large_mxfp8_bytes
            + self.dense_sensitive_bf16_bytes
            + self.lm_head_mxfp8_bytes
    }

    pub fn layout_b_with_mtp_bytes(&self) -> usize {
        self.layout_b_core_bytes()
            + self.mtp_dense_mxfp8_bytes
            + self.mtp_sensitive_bytes
            + self.mtp_experts_nvfp4_bytes
    }

    pub fn layout_b_strict_core_bytes(&self) -> usize {
        self.layout_b_core_bytes() + self.lm_head_bf16_bytes
    }

    pub fn layout_b_strict_with_mtp_bytes(&self) -> usize {
        self.layout_b_with_mtp_bytes() + self.lm_head_bf16_bytes
    }

    pub fn host_pinned_total_bytes(&self) -> usize {
        self.host_embed_bytes + self.host_ple_bytes
    }
}

/// Validate a loaded `SafetensorsStore` against an expected schema (100% bijection + exact dtype/shape).
pub fn validate_store(
    store: &SafetensorsStore,
    expected: &BTreeMap<String, ExpectedSpec>,
    quant_section_tensors: Option<&BTreeSet<String>>,
) -> RegistryValidation {
    let mut verified = Vec::with_capacity(store.len());
    let mut unmapped = Vec::new();
    let mut missing = Vec::new();
    let mut mismatches = Vec::new();
    let mut quant_config_issues = Vec::new();

    for (name, info) in store.tensors() {
        match expected.get(name) {
            None => unmapped.push(format!(
                "{name} (dtype={}, shape={:?})",
                info.dtype, info.shape
            )),
            Some(spec) => {
                if info.dtype != spec.dtype || info.shape != spec.shape {
                    mismatches.push(format!(
                        "{name}: expected ({}, {:?}), actual ({}, {:?})",
                        spec.dtype, spec.shape, info.dtype, info.shape
                    ));
                }
                verified.push(TensorVerification {
                    name: name.clone(),
                    component: spec.component,
                    actual_dtype: info.dtype,
                    actual_shape: info.shape.clone(),
                    nbytes: info.nbytes(),
                    quant_group: spec
                        .quant_group
                        .clone()
                        .unwrap_or_else(|| "unknown".to_string()),
                });
            }
        }
    }

    for (name, spec) in expected {
        if store.tensor_info(name).is_none() {
            missing.push(format!(
                "{name} (expected {}, {:?})",
                spec.dtype, spec.shape
            ));
        }
    }

    if let Some(qset) = quant_section_tensors {
        for qname in qset {
            if store.tensor_info(qname).is_none() {
                quant_config_issues.push(format!(
                    "hf_quant_config.json references missing tensor: {qname}"
                ));
            }
        }
        // Every non-companion tensor in store should be explicitly listed in hf_quant_config.json.
        for (name, _info) in store.tensors() {
            let is_companion = name.ends_with("_weight_scale")
                || name.ends_with("_weight_amax")
                || name.ends_with("_weight_outer_scale_denominator");
            if !is_companion && !qset.contains(name) {
                quant_config_issues.push(format!(
                    "tensor {name} is missing from hf_quant_config.json parameter_groups"
                ));
            }
        }
    }

    RegistryValidation {
        verified,
        unmapped,
        missing,
        mismatches,
        quant_config_issues,
    }
}

fn parse_llm_layer_index(tensor_name: &str) -> Option<usize> {
    let rest = tensor_name.strip_prefix("model.llm.layers.")?;
    let idx_str = rest.split('.').next()?;
    idx_str.parse::<usize>().ok()
}

/// Helper to summarize a list of verified tensors by a key.
pub fn summarize_bytes_by<F, K>(verified: &[TensorVerification], key_fn: F) -> BTreeMap<K, (usize, usize)>
where
    F: Fn(&TensorVerification) -> K,
    K: Ord,
{
    let mut map: BTreeMap<K, (usize, usize)> = BTreeMap::new();
    for tv in verified {
        let entry = map.entry(key_fn(tv)).or_insert((0, 0));
        entry.0 += 1;
        entry.1 += tv.nbytes;
    }
    map
}

#[allow(dead_code)]
fn _assert_info_send_sync(_: &TensorInfo) {}
