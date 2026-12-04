use crate::config::{CheckpointConfig, ConfigError, Qwen4Variant};
use crate::dtype::DType;
use crate::registry::{
    expected_dflash2_schema, expected_inkling2_main_schema, expected_mtp_schema,
    summarize_bytes_by, validate_store, ComponentGroup, Qwen4Registry, Qwen4VramBudgets,
    RegistryValidation,
};
use crate::safetensors::{SafetensorsError, SafetensorsStore};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Path, PathBuf};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum InspectError {
    #[error(transparent)]
    Config(#[from] ConfigError),
    #[error(transparent)]
    Safetensors(#[from] SafetensorsError),
}

#[derive(Debug)]
pub struct StoreInspection {
    pub label: String,
    pub total_tensors: usize,
    pub total_tensor_bytes: usize,
    pub total_file_bytes: usize,
    pub validation: RegistryValidation,
    pub by_component: BTreeMap<ComponentGroup, (usize, usize)>,
    pub by_dtype: BTreeMap<DType, (usize, usize)>,
    pub by_quant_group: BTreeMap<String, (usize, usize)>,
}

#[derive(Debug)]
pub struct CheckpointInspection {
    pub model_dir: PathBuf,
    pub kind_summary: String,
    pub arch_notes: Vec<String>,
    pub stores: Vec<StoreInspection>,
    pub qwen4_budgets: Option<Qwen4VramBudgets>,
}

impl CheckpointInspection {
    pub fn is_clean(&self) -> bool {
        self.stores.iter().all(|s| s.validation.is_clean())
    }

    pub fn total_tensors(&self) -> usize {
        self.stores.iter().map(|s| s.total_tensors).sum()
    }

    pub fn total_tensor_bytes(&self) -> usize {
        self.stores.iter().map(|s| s.total_tensor_bytes).sum()
    }
}

pub fn inspect_checkpoint(model_dir: impl AsRef<Path>) -> Result<CheckpointInspection, InspectError> {
    let model_dir = model_dir.as_ref().to_path_buf();
    let cfg = CheckpointConfig::load_from_dir(&model_dir)?;

    match cfg {
        CheckpointConfig::Inkling2Mini { config, quant } => {
            let tc = &config.text_config;
            let main_store = SafetensorsStore::open_from_dir(&model_dir)?;
            let main_schema = expected_inkling2_main_schema(&config, quant.as_ref());
            let main_qset: Option<BTreeSet<String>> = quant.as_ref().map(|q| {
                q.model
                    .parameter_groups
                    .iter()
                    .flat_map(|g| g.tensors.iter().cloned())
                    .collect()
            });
            let main_val = validate_store(&main_store, &main_schema, main_qset.as_ref());

            let mut stores = vec![build_store_inspection(
                "Main Model (model-00001-of-00001.safetensors)",
                &main_store,
                main_val,
            )];

            // Also inspect built-in mtp.safetensors if present.
            let mtp_path = model_dir.join("mtp.safetensors");
            if mtp_path.exists() {
                if let Some(mtp_cfg) = &config.mtp_config {
                    let mtp_store = SafetensorsStore::open_single(&mtp_path)?;
                    let mtp_schema = expected_mtp_schema(&config, mtp_cfg);
                    let mtp_qset: Option<BTreeSet<String>> = quant.as_ref().and_then(|q| {
                        q.mtp.as_ref().map(|m| {
                            m.parameter_groups
                                .iter()
                                .flat_map(|g| g.tensors.iter().cloned())
                                .collect()
                        })
                    });
                    let mtp_val = validate_store(&mtp_store, &mtp_schema, mtp_qset.as_ref());
                    stores.push(build_store_inspection(
                        "Built-in MTP Drafter (mtp.safetensors)",
                        &mtp_store,
                        mtp_val,
                    ));
                }
            }

            let global_ids = tc.global_layer_ids();
            let arch_notes = vec![
                format!(
                    "LLM: hidden={}, layers={} ({} total visits: prelude 0..{}, core {}..{} x{} passes, postlude {}..{}), vocab={} (unpadded={})",
                    tc.hidden_size,
                    tc.num_hidden_layers,
                    tc.total_layer_visits(),
                    tc.loop_config.core_start,
                    tc.loop_config.core_start,
                    tc.loop_config.core_end,
                    tc.loop_config.num_passes,
                    tc.loop_config.core_end,
                    tc.num_hidden_layers,
                    tc.vocab_size,
                    tc.unpadded_vocab_size,
                ),
                format!(
                    "Attention: {} Q heads / {} KV heads (GQA {}:1), head_dim={}, d_rel={}, rel_extent={}, SWA={}, global_layers={:?}",
                    tc.num_attention_heads,
                    tc.num_key_value_heads,
                    tc.num_attention_heads / tc.num_key_value_heads,
                    tc.head_dim,
                    tc.d_rel,
                    tc.rel_extent,
                    tc.sliding_window_size,
                    global_ids,
                ),
                format!(
                    "MoE: {} routed experts, top-{}, intermediate={}, route_scale={}, gate_softcap={}, up_softcap={}, final_softcap={}",
                    tc.n_routed_experts,
                    tc.num_experts_per_tok,
                    tc.intermediate_size,
                    tc.route_scale,
                    tc.mlp_gate_softcap,
                    tc.mlp_up_softcap,
                    tc.final_logit_softcapping,
                ),
                format!(
                    "AttnRes: n_layers_per_block={}, normalize_values={}, controller_rank={}, sconv_k={}",
                    tc.n_layers_per_attn_res_block,
                    tc.attn_res_normalize_values,
                    tc.loop_config.gate_rank,
                    tc.sconv_kernel_size,
                ),
            ];

            Ok(CheckpointInspection {
                model_dir,
                kind_summary: "Inkling2LoopForConditionalGeneration (Inkling 2 Mini)".to_string(),
                arch_notes,
                stores,
                qwen4_budgets: None,
            })
        }
        CheckpointConfig::Qwen4 { config, hf_quant } => {
            let tc = &config.text_config;
            let main_store = SafetensorsStore::open_from_dir(&model_dir)?;
            let val = Qwen4Registry::validate(&main_store, &config, hf_quant.as_ref());
            let budgets = Qwen4VramBudgets::from_verified(&val.verified);
            let linear_ids = tc.linear_layer_ids();
            let qsa_ids = tc.qsa_layer_ids();
            let variant_str = match tc.variant() {
                Qwen4Variant::Moe => format!(
                    "MoE ({} routed experts, top-{}, inter={}, shared_inter={})",
                    tc.num_experts.unwrap_or(0),
                    tc.num_experts_per_tok.unwrap_or(0),
                    tc.moe_intermediate_size.unwrap_or(0),
                    tc.shared_expert_intermediate_size.unwrap_or(0),
                ),
                Qwen4Variant::Dense => {
                    format!("Dense (SwiGLU inter={})", tc.intermediate_size.unwrap_or(0))
                }
            };
            let quant_note = if let Some(hq) = &hf_quant {
                format!(
                    "Quant: {} v{} ({}, {} quantized_layers, {} excluded)",
                    hq.producer.name,
                    hq.producer.version,
                    hq.quantization.quant_algo,
                    hq.quantization.quantized_layers.len(),
                    hq.quantization.exclude_modules.len(),
                )
            } else if let Some(qc) = &config.quantization_config {
                format!(
                    "Quant: {} / {} ({} quantized_layers)",
                    qc.quant_method,
                    qc.quant_algo,
                    qc.quantized_layers.len(),
                )
            } else {
                "Quant: Unquantized BF16".to_string()
            };

            let arch_notes = vec![
                format!(
                    "LLM: hidden={}, hc={}x{} (lowrank={}), layers={} ({} GDN + {} QSA {:?}), vocab={}, max_ctx={}",
                    tc.hidden_size,
                    tc.hc_count,
                    tc.hidden_size,
                    tc.hc_lowrank,
                    tc.num_hidden_layers,
                    linear_ids.len(),
                    qsa_ids.len(),
                    qsa_ids,
                    tc.vocab_size,
                    tc.max_position_embeddings,
                ),
                format!(
                    "GDN: {}K/{}V heads (d={}), conv_k={}, output_gate={} | QSA: {}Q/{}KV (d={}, rope={}, theta={:.0e}), indexer {}Q/{}K (d={}, compress={}, budget={})",
                    tc.linear_num_key_heads,
                    tc.linear_num_value_heads,
                    tc.linear_value_head_dim,
                    tc.linear_conv_kernel_dim,
                    tc.effective_output_gate_type(),
                    tc.num_attention_heads,
                    tc.num_key_value_heads,
                    tc.head_dim,
                    tc.rotary_dim(),
                    tc.rope_parameters.rope_theta,
                    tc.indexer_n_heads,
                    tc.indexer_kv_heads,
                    tc.indexer_head_dim,
                    tc.indexer_compress_ratio,
                    tc.indexer_budget,
                ),
                format!(
                    "MLP: {variant_str} | PLE: layers={:?} (ngram={}, heads={}, conv_k={}, state_frames={}) | MTP: {} layer(s)",
                    tc.ple_layer_ids,
                    tc.ngram_size,
                    tc.ple_ngram_heads(),
                    tc.ple_conv_kernel_size,
                    tc.ple_conv_state_len(),
                    tc.mtp_layers(),
                ),
                quant_note,
            ];

            let label = format!(
                "Qwen4 Sharded Store ({} shards)",
                main_store.shards().len()
            );
            let kind_summary = format!(
                "{} (Qwen4 {})",
                config
                    .architectures
                    .first()
                    .map(String::as_str)
                    .unwrap_or("Qwen4"),
                match tc.variant() {
                    Qwen4Variant::Moe => "MoE",
                    Qwen4Variant::Dense => "Dense",
                }
            );
            Ok(CheckpointInspection {
                model_dir,
                kind_summary,
                arch_notes,
                stores: vec![build_store_inspection(&label, &main_store, val)],
                qwen4_budgets: Some(budgets),
            })
        }
        CheckpointConfig::DFlash2(config) => {
            let store = SafetensorsStore::open_from_dir(&model_dir)?;
            let schema = expected_dflash2_schema(&config);
            let val = validate_store(&store, &schema, None);
            let dc = &config.dflash_config;
            let arch_notes = vec![
                format!(
                    "DFlash 2: hidden={}, layers={}, {} Q heads / {} KV heads, head_dim={}, intermediate={}, vocab={}",
                    config.hidden_size,
                    config.num_hidden_layers,
                    config.num_attention_heads,
                    config.num_key_value_heads,
                    config.head_dim,
                    config.intermediate_size,
                    config.vocab_size,
                ),
                format!(
                    "Block Diffusion: block_size={}, mask_token_id={}, target_layer_ids={:?}, conv_k={}, conv_group={}, selector_rank={}, top_k={}, softcap={:?}",
                    dc.block_size,
                    dc.mask_token_id,
                    dc.target_layer_ids,
                    dc.conv_kernel_size,
                    dc.conv_group_size,
                    dc.selector_rank,
                    dc.selector_top_k,
                    dc.final_logit_softcapping,
                ),
            ];

            Ok(CheckpointInspection {
                model_dir,
                kind_summary: "DFlash2DraftModel (External Block-Diffusion Drafter)".to_string(),
                arch_notes,
                stores: vec![build_store_inspection(
                    "DFlash 2 Weights (model.safetensors)",
                    &store,
                    val,
                )],
                qwen4_budgets: None,
            })
        }
    }
}

fn build_store_inspection(
    label: &str,
    store: &SafetensorsStore,
    validation: RegistryValidation,
) -> StoreInspection {
    let by_component = summarize_bytes_by(&validation.verified, |t| t.component);
    let by_dtype = summarize_bytes_by(&validation.verified, |t| t.actual_dtype);
    let by_quant_group = summarize_bytes_by(&validation.verified, |t| t.quant_group.clone());

    StoreInspection {
        label: label.to_string(),
        total_tensors: store.len(),
        total_tensor_bytes: store.total_tensor_bytes(),
        total_file_bytes: store.total_file_bytes(),
        validation,
        by_component,
        by_dtype,
        by_quant_group,
    }
}

pub fn format_bytes(bytes: usize) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const KIB: f64 = 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.3} GiB ({} B)", b / GIB, bytes)
    } else if b >= MIB {
        format!("{:.2} MiB ({} B)", b / MIB, bytes)
    } else if b >= KIB {
        format!("{:.2} KiB ({} B)", b / KIB, bytes)
    } else {
        format!("{} B", bytes)
    }
}

impl fmt::Display for CheckpointInspection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "================================================================================")?;
        writeln!(f, "GENESIS Checkpoint Inspection")?;
        writeln!(f, "  Path: {}", self.model_dir.display())?;
        writeln!(f, "  Kind: {}", self.kind_summary)?;
        for note in &self.arch_notes {
            writeln!(f, "  {note}")?;
        }

        for store in &self.stores {
            writeln!(f, "--------------------------------------------------------------------------------")?;
            writeln!(f, "Store: {}", store.label)?;
            writeln!(
                f,
                "  Tensors: {} total | {} verified | {} unmapped | {} missing | {} mismatches | {} quant issues",
                store.total_tensors,
                store.validation.verified.len(),
                store.validation.unmapped.len(),
                store.validation.missing.len(),
                store.validation.mismatches.len(),
                store.validation.quant_config_issues.len(),
            )?;
            writeln!(
                f,
                "  Footprint: payload {} | on-disk {}",
                format_bytes(store.total_tensor_bytes),
                format_bytes(store.total_file_bytes),
            )?;

            writeln!(f, "\n  By Component:")?;
            for (comp, (cnt, bytes)) in &store.by_component {
                writeln!(f, "    {:<44} {:>4} tensors  {:>24}", comp.label(), cnt, format_bytes(*bytes))?;
            }

            writeln!(f, "\n  By DType:")?;
            for (dt, (cnt, bytes)) in &store.by_dtype {
                writeln!(f, "    {:<12} {:>4} tensors  {:>24}", dt.as_str(), cnt, format_bytes(*bytes))?;
            }

            writeln!(f, "\n  By Quantization Group:")?;
            for (qg, (cnt, bytes)) in &store.by_quant_group {
                writeln!(f, "    {:<24} {:>4} tensors  {:>24}", qg, cnt, format_bytes(*bytes))?;
            }

            if !store.validation.unmapped.is_empty() {
                writeln!(f, "\n  UNMAPPED TENSORS:")?;
                for u in &store.validation.unmapped {
                    writeln!(f, "    - {u}")?;
                }
            }
            if !store.validation.missing.is_empty() {
                writeln!(f, "\n  MISSING EXPECTED TENSORS:")?;
                for m in &store.validation.missing {
                    writeln!(f, "    - {m}")?;
                }
            }
            if !store.validation.mismatches.is_empty() {
                writeln!(f, "\n  SHAPE/DTYPE MISMATCHES:")?;
                for m in &store.validation.mismatches {
                    writeln!(f, "    - {m}")?;
                }
            }
            if !store.validation.quant_config_issues.is_empty() {
                writeln!(f, "\n  HF_QUANT_CONFIG ISSUES:")?;
                for q in &store.validation.quant_config_issues {
                    writeln!(f, "    - {q}")?;
                }
            }
        }

        if let Some(b) = &self.qwen4_budgets {
            const USABLE_32G: f64 = 30.80 * 1024.0 * 1024.0 * 1024.0;
            const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
            writeln!(f, "--------------------------------------------------------------------------------")?;
            writeln!(f, "Qwen4 RTX 5090 (32 GiB GDDR7, ~30.80 GiB usable) Exact VRAM & Host Budgets:")?;
            writeln!(
                f,
                "  Pinned Host DDR5 (0 GiB VRAM):  embed={} + PLE={} => {}",
                format_bytes(b.host_embed_bytes),
                format_bytes(b.host_ple_bytes),
                format_bytes(b.host_pinned_total_bytes()),
            )?;
            if b.vision_lazy_bytes > 0 {
                writeln!(
                    f,
                    "  Vision Encoder (lazy on-demand): {}",
                    format_bytes(b.vision_lazy_bytes)
                )?;
            }
            writeln!(
                f,
                "  GPU Breakdown:  MoE-NVFP4={} | Dense-Large(BF16->MXFP8)={} -> {} | Dense-Sensitive(BF16)={} | LM-Head(BF16->MXFP8)={} -> {}",
                format_bytes(b.moe_nvfp4_bytes),
                format_bytes(b.dense_large_bf16_bytes),
                format_bytes(b.dense_large_mxfp8_bytes),
                format_bytes(b.dense_sensitive_bf16_bytes),
                format_bytes(b.lm_head_bf16_bytes),
                format_bytes(b.lm_head_mxfp8_bytes),
            )?;
            let rows = [
                ("Layout A        (NVFP4 MoE + BF16 Dense/LM)", b.layout_a_core_bytes(), b.layout_a_with_mtp_bytes()),
                ("Layout B        (NVFP4 MoE + MXFP8 Dense/LM)", b.layout_b_core_bytes(), b.layout_b_with_mtp_bytes()),
                ("Layout B-Strict (Layout B + BF16 LM Rescore)", b.layout_b_strict_core_bytes(), b.layout_b_strict_with_mtp_bytes()),
            ];
            for (label, core, with_mtp) in rows {
                let free_core = (USABLE_32G - core as f64) / GIB;
                let free_mtp = (USABLE_32G - with_mtp as f64) / GIB;
                writeln!(
                    f,
                    "  {label}: core={:.3} GiB (free {free_core:.2} GiB) | +MTP-NVFP4={:.3} GiB (free {free_mtp:.2} GiB)",
                    core as f64 / GIB,
                    with_mtp as f64 / GIB,
                )?;
            }
        }

        writeln!(f, "================================================================================")?;
        writeln!(
            f,
            "Coverage Verdict: {} ({} tensors, {} total payload)",
            if self.is_clean() {
                "PASS (100% mapped, 0 unmapped, 0 mismatches)"
            } else {
                "FAIL (schema discrepancies detected)"
            },
            self.total_tensors(),
            format_bytes(self.total_tensor_bytes()),
        )?;
        Ok(())
    }
}
