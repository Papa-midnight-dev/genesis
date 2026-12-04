use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("I/O error reading {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("JSON parse error in {path}: {source}")]
    Json {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("unrecognized checkpoint architecture in {path}: {architectures:?}")]
    UnsupportedArchitecture {
        path: PathBuf,
        architectures: Vec<String>,
    },
    #[error("invalid Qwen4 configuration in {path}: {reason}")]
    InvalidQwen4Config { path: PathBuf, reason: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Inkling2Config {
    pub architectures: Vec<String>,
    pub model_type: String,
    pub eos_token_id: u32,
    pub text_config: TextConfig,
    pub vision_config: Option<VisionConfig>,
    pub mtp_config: Option<MtpConfig>,
    pub quantization_config: Option<QuantizationSummary>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextConfig {
    pub model_type: String,
    pub model_max_length: usize,
    pub torch_dtype: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    pub unpadded_vocab_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub q_bias: bool,
    pub o_bias: bool,
    pub log_scaling_n_floor: usize,
    pub log_scaling_alpha: f64,
    pub rms_norm_eps: f64,
    pub use_value_norm_no_gamma: bool,
    pub qk_l2_clip_threshold: f64,
    pub rel_l2_clip_threshold: f64,
    pub local_layer_ids: Vec<usize>,
    pub sconv_kernel_size: usize,
    pub final_logit_softcapping: f64,
    pub swa_head_dim: usize,
    pub swa_num_attention_heads: usize,
    pub swa_num_key_value_heads: usize,
    pub sliding_window_size: usize,
    pub n_layers_per_attn_res_block: usize,
    pub attn_res_normalize_values: bool,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub n_shared_experts: usize,
    pub intermediate_size: usize,
    pub mlp_gate_softcap: f64,
    pub mlp_up_softcap: f64,
    pub route_scale: f64,
    pub use_gate_bias: bool,
    pub loop_config: LoopConfig,
}

impl TextConfig {
    pub fn is_local_layer(&self, layer: usize) -> bool {
        self.local_layer_ids.contains(&layer)
    }

    pub fn is_global_layer(&self, layer: usize) -> bool {
        layer < self.num_hidden_layers && !self.is_local_layer(layer)
    }

    pub fn is_core_layer(&self, layer: usize) -> bool {
        layer >= self.loop_config.core_start && layer < self.loop_config.core_end
    }

    pub fn global_layer_ids(&self) -> Vec<usize> {
        let local: BTreeSet<usize> = self.local_layer_ids.iter().copied().collect();
        (0..self.num_hidden_layers)
            .filter(|l| !local.contains(l))
            .collect()
    }

    /// Total logical layer visits across prelude + recurrent core * num_passes + postlude.
    pub fn total_layer_visits(&self) -> usize {
        let prelude = self.loop_config.core_start;
        let core = self.loop_config.core_end - self.loop_config.core_start;
        let postlude = self.num_hidden_layers - self.loop_config.core_end;
        prelude + core * self.loop_config.num_passes + postlude
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoopConfig {
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub gate_rank: usize,
    pub is_varloop: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisionConfig {
    pub model_type: String,
    pub text_hidden_size: usize,
    pub temporal_patch_size: usize,
    pub native_patch_size: usize,
    pub adapter_merge_size: usize,
    pub projection_hidden_dim: usize,
    pub projector_bias: bool,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub mlp_ratio: f64,
    pub posemb_grid_size: usize,
    pub layer_norm_eps: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MtpConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub torch_dtype: String,
    pub q_bias: bool,
    pub o_bias: bool,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub local_layer_ids: Vec<usize>,
    pub sliding_window_size: usize,
    pub block_size: usize,
    pub markov_rank: usize,
    pub markov_head_type: String,
    pub target_layer_ids: Vec<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantizationSummary {
    pub quant_method: String,
    pub quant_algo: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HfQuantConfig {
    pub quant_method: String,
    pub model: QuantSection,
    pub mtp: Option<QuantSection>,
}

impl HfQuantConfig {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, ConfigError> {
        let path = path.as_ref();
        let data = std::fs::read(path).map_err(|source| ConfigError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        serde_json::from_slice(&data).map_err(|source| ConfigError::Json {
            path: path.to_path_buf(),
            source,
        })
    }

    /// Map each tensor name in `model` to its parameter group index.
    pub fn model_tensor_group_map(&self) -> BTreeMap<&str, usize> {
        let mut map = BTreeMap::new();
        for (idx, grp) in self.model.parameter_groups.iter().enumerate() {
            for t in &grp.tensors {
                map.insert(t.as_str(), idx);
            }
        }
        map
    }

    pub fn mtp_tensor_group_map(&self) -> BTreeMap<&str, usize> {
        let mut map = BTreeMap::new();
        if let Some(mtp) = &self.mtp {
            for (idx, grp) in mtp.parameter_groups.iter().enumerate() {
                for t in &grp.tensors {
                    map.insert(t.as_str(), idx);
                }
            }
        }
        map
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantSection {
    pub parameter_groups: Vec<ParameterGroup>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParameterGroup {
    pub compute_dtype: String,
    pub output_dtype: String,
    #[serde(default)]
    pub fwd_output_dtype: Option<String>,
    pub required_activation_quantization: Option<ActivationQuantConfig>,
    pub tensors: Vec<String>,
    #[serde(default)]
    pub weight_block_shape: Vec<usize>,
    #[serde(default)]
    pub weight_scale_format: Option<String>,
    pub weight_transform: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActivationQuantConfig {
    #[serde(default)]
    pub amax_type: Option<String>,
    pub block_size: usize,
    pub format: String,
    pub rounding: String,
    pub scale_dtype: String,
    #[serde(default)]
    pub scale_selection_rule: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DFlash2Config {
    pub architectures: Vec<String>,
    pub model_type: String,
    pub dtype: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub hidden_act: String,
    pub is_causal: bool,
    pub layer_types: Vec<String>,
    pub max_position_embeddings: usize,
    pub max_window_layers: usize,
    #[serde(default)]
    pub num_target_layers: Option<usize>,
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub use_gemma_norm: bool,
    pub rope_parameters: RopeParameters,
    pub sliding_window: usize,
    pub tie_word_embeddings: bool,
    pub vocab_size: usize,
    #[serde(default)]
    pub has_embed_tokens: Option<bool>,
    pub dflash_config: DFlashInnerConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RopeParameters {
    pub rope_theta: f64,
    pub rope_type: String,
    #[serde(default)]
    pub partial_rotary_factor: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DFlashInnerConfig {
    pub block_size: usize,
    pub conv_group_size: usize,
    pub conv_kernel_size: usize,
    #[serde(default)]
    pub final_logit_softcapping: Option<f64>,
    pub mask_token_id: u32,
    pub selector_rank: usize,
    #[serde(default)]
    pub selector_softcap_mode: Option<String>,
    pub selector_top_k: usize,
    pub target_layer_ids: Vec<usize>,
    #[serde(default)]
    pub output_multiplier: Option<f64>,
}

impl DFlashInnerConfig {
    pub fn final_logit_softcapping_f32(&self) -> f32 {
        self.final_logit_softcapping.unwrap_or(0.0) as f32
    }
}

// ============================================================================
// Qwen4 Configuration (MoE 35B-A3B & Dense 27B) + ModelOpt 0.48.0 Quant Config
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Qwen4Variant {
    /// Sparse MoE with optional PLE (`Qwen4MoeForConditionalGeneration` / `Qwen4-35B-A3B`).
    Moe,
    /// Dense SwiGLU sibling without PLE (`Qwen4ForConditionalGeneration` / `Qwen4-27B`).
    Dense,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Qwen4LayerKind {
    LinearAttention,
    QsaAttention,
}

fn deserialize_opt_u32_or_vec<'de, D>(deserializer: D) -> Result<Option<Vec<u32>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let val = Option::<serde_json::Value>::deserialize(deserializer)?;
    match val {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::Number(n)) => n
            .as_u64()
            .map(|x| Some(vec![x as u32]))
            .ok_or_else(|| serde::de::Error::custom("expected unsigned integer token id")),
        Some(serde_json::Value::Array(arr)) => {
            let mut out = Vec::with_capacity(arr.len());
            for v in arr {
                let x = v
                    .as_u64()
                    .ok_or_else(|| serde::de::Error::custom("expected unsigned integer in token id array"))?;
                out.push(x as u32);
            }
            Ok(Some(out))
        }
        Some(other) => Err(serde::de::Error::custom(format!(
            "expected integer or array of integers for token id, got {other}"
        ))),
    }
}

fn default_true() -> bool {
    true
}
fn default_hc_count() -> usize {
    4
}
fn default_hc_lowrank() -> usize {
    256
}
fn default_head_dim() -> usize {
    256
}
fn default_linear_conv_kernel_dim() -> usize {
    4
}
fn default_linear_head_dim() -> usize {
    128
}
fn default_linear_num_key_heads() -> usize {
    16
}
fn default_linear_num_value_heads() -> usize {
    32
}
fn default_rms_norm_eps() -> f64 {
    1e-6
}
fn default_hidden_act() -> String {
    "silu".to_string()
}
fn default_ple_conv_kernel_size() -> usize {
    4
}
fn default_ngram_size() -> usize {
    3
}
fn default_heads_per_ngram() -> usize {
    8
}
fn default_ngram_vocab_size_base() -> usize {
    10_000_000
}
fn default_make_ngram_div() -> usize {
    512
}
fn default_split_ngram_parts() -> usize {
    128
}
fn default_seed() -> u64 {
    1234
}
fn default_full_attention_interval() -> usize {
    4
}
fn default_partial_rotary_factor() -> f64 {
    0.25
}
fn default_rope_theta() -> f64 {
    10_000_000.0
}
fn default_rope_type() -> String {
    "default".to_string()
}
fn default_mrope_section() -> Vec<usize> {
    vec![11, 11, 10]
}
fn default_indexer_n_heads() -> usize {
    4
}
fn default_indexer_kv_heads() -> usize {
    1
}
fn default_indexer_head_dim() -> usize {
    128
}
fn default_indexer_budget() -> usize {
    2048
}
fn default_indexer_compress_ratio() -> usize {
    4
}
fn default_mamba_ssm_dtype() -> String {
    "float32".to_string()
}
fn default_vision_in_channels() -> usize {
    3
}
fn default_vision_patch_size() -> usize {
    16
}
fn default_vision_spatial_merge_size() -> usize {
    2
}
fn default_vision_temporal_patch_size() -> usize {
    2
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen4RopeParameters {
    #[serde(default = "default_true")]
    pub mrope_interleaved: bool,
    #[serde(default = "default_mrope_section")]
    pub mrope_section: Vec<usize>,
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_rope_type")]
    pub rope_type: String,
}

impl Default for Qwen4RopeParameters {
    fn default() -> Self {
        Self {
            mrope_interleaved: true,
            mrope_section: default_mrope_section(),
            partial_rotary_factor: default_partial_rotary_factor(),
            rope_theta: default_rope_theta(),
            rope_type: default_rope_type(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen4MtpConfig {
    #[serde(default)]
    pub hybrid: bool,
    #[serde(default)]
    pub layer_types: Vec<String>,
    #[serde(default)]
    pub mtp_use_hidden_state_from_layer: Option<usize>,
    #[serde(default)]
    pub num_hidden_layers: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen4VisionConfig {
    #[serde(default)]
    pub model_type: String,
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    #[serde(default = "default_vision_in_channels")]
    pub in_channels: usize,
    #[serde(default = "default_vision_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_vision_spatial_merge_size")]
    pub spatial_merge_size: usize,
    #[serde(default = "default_vision_temporal_patch_size")]
    pub temporal_patch_size: usize,
    pub out_hidden_size: usize,
    pub num_position_embeddings: usize,
    #[serde(default)]
    pub hidden_act: String,
    #[serde(default)]
    pub deepstack_visual_indexes: Vec<usize>,
}

/// Unified Qwen4 text configuration covering BOTH `Qwen4-35B-A3B` (MoE + PLE) and
/// `Qwen4-27B` (Dense SwiGLU without PLE).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen4TextConfig {
    #[serde(default)]
    pub model_type: String,
    #[serde(default)]
    pub dtype: Option<String>,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    #[serde(default)]
    pub output_gate_type: Option<String>,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub bos_token_id: Option<u32>,
    #[serde(default, deserialize_with = "deserialize_opt_u32_or_vec")]
    pub eos_token_id: Option<Vec<u32>>,
    #[serde(default)]
    pub pad_token_id: Option<u32>,

    // Hyper-Connections
    #[serde(default = "default_hc_count")]
    pub hc_count: usize,
    #[serde(default = "default_hc_lowrank")]
    pub hc_lowrank: usize,

    // Hybrid layer layout (3:1 Gated DeltaNet / QSA)
    #[serde(default = "default_full_attention_interval")]
    pub full_attention_interval: usize,
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,

    // Gated DeltaNet (linear_attention)
    #[serde(default = "default_linear_conv_kernel_dim")]
    pub linear_conv_kernel_dim: usize,
    #[serde(default = "default_linear_head_dim")]
    pub linear_key_head_dim: usize,
    #[serde(default = "default_linear_head_dim")]
    pub linear_value_head_dim: usize,
    #[serde(default = "default_linear_num_key_heads")]
    pub linear_num_key_heads: usize,
    #[serde(default = "default_linear_num_value_heads")]
    pub linear_num_value_heads: usize,
    #[serde(default = "default_mamba_ssm_dtype")]
    pub mamba_ssm_dtype: String,

    // QSA Indexer
    #[serde(default = "default_indexer_n_heads")]
    pub indexer_n_heads: usize,
    #[serde(default = "default_indexer_kv_heads")]
    pub indexer_kv_heads: usize,
    #[serde(default = "default_indexer_head_dim")]
    pub indexer_head_dim: usize,
    #[serde(default = "default_indexer_budget")]
    pub indexer_budget: usize,
    #[serde(default = "default_indexer_compress_ratio")]
    pub indexer_compress_ratio: usize,

    // RoPE
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f64,
    #[serde(default)]
    pub rope_parameters: Qwen4RopeParameters,

    // MoE fields (present on Qwen4-35B-A3B; absent on Qwen4-27B Dense)
    #[serde(default)]
    pub num_experts: Option<usize>,
    #[serde(default)]
    pub num_experts_per_tok: Option<usize>,
    #[serde(default)]
    pub moe_intermediate_size: Option<usize>,
    #[serde(default)]
    pub shared_expert_intermediate_size: Option<usize>,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,

    // Dense MLP field (present on Qwen4-27B Dense; absent on Qwen4-35B-A3B MoE)
    #[serde(default)]
    pub intermediate_size: Option<usize>,

    // PLE fields (1-indexed layer IDs; empty on Qwen4-27B Dense)
    #[serde(default)]
    pub ple_layer_ids: Vec<usize>,
    #[serde(default)]
    pub ple_embed_dim: Option<usize>,
    #[serde(default = "default_ple_conv_kernel_size")]
    pub ple_conv_kernel_size: usize,
    #[serde(default = "default_ngram_size")]
    pub ngram_size: usize,
    #[serde(default = "default_heads_per_ngram")]
    pub heads_per_ngram: usize,
    #[serde(default = "default_ngram_vocab_size_base")]
    pub ngram_vocab_size_base: usize,
    #[serde(default = "default_make_ngram_div")]
    pub make_ngram_vocab_size_divisible_by: usize,
    #[serde(default = "default_split_ngram_parts")]
    pub split_ngram_parts: usize,
    #[serde(default = "default_seed")]
    pub seed: u64,

    // Built-in MTP
    #[serde(default)]
    pub mtp: Option<Qwen4MtpConfig>,
    #[serde(default)]
    pub mtp_num_hidden_layers: Option<usize>,
    #[serde(default)]
    pub mtp_use_dedicated_embeddings: bool,
}

impl Qwen4TextConfig {
    pub fn variant(&self) -> Qwen4Variant {
        if self.num_experts.unwrap_or(0) > 0 || self.model_type.contains("moe") {
            Qwen4Variant::Moe
        } else {
            Qwen4Variant::Dense
        }
    }

    pub fn is_moe(&self) -> bool {
        self.variant() == Qwen4Variant::Moe
    }

    pub fn hc_dim(&self) -> usize {
        self.hc_count * self.hidden_size
    }

    pub fn rotary_dim(&self) -> usize {
        let factor = if self.rope_parameters.partial_rotary_factor > 0.0 {
            self.rope_parameters.partial_rotary_factor
        } else {
            self.partial_rotary_factor
        };
        ((self.head_dim as f64) * factor).round() as usize
    }

    pub fn primary_eos_token_id(&self) -> Option<u32> {
        self.eos_token_id.as_ref().and_then(|v| v.first().copied())
    }

    pub fn effective_output_gate_type(&self) -> &str {
        self.output_gate_type
            .as_deref()
            .unwrap_or(self.hidden_act.as_str())
    }

    pub fn effective_ple_embed_dim(&self) -> usize {
        self.ple_embed_dim.unwrap_or(self.hidden_size)
    }

    pub fn ple_ngram_heads(&self) -> usize {
        self.ngram_size.saturating_sub(1) * self.heads_per_ngram
    }

    pub fn ple_head_dim(&self) -> usize {
        let heads = self.ple_ngram_heads();
        if heads == 0 {
            0
        } else {
            self.effective_ple_embed_dim() / heads
        }
    }

    pub fn ple_conv_state_len(&self) -> usize {
        // Gotcha #1: PLE conv1d is dilated (dilation = ngram_size = 3, kernel = 4 -> 9 frames).
        self.ple_conv_kernel_size.saturating_sub(1) * self.ngram_size
    }

    pub fn is_ple_layer(&self, layer_idx_0: usize) -> bool {
        self.ple_layer_ids.contains(&(layer_idx_0 + 1))
    }

    pub fn resolved_layer_kinds(&self) -> Result<Vec<Qwen4LayerKind>, String> {
        if let Some(ref types) = self.layer_types {
            if types.len() != self.num_hidden_layers {
                return Err(format!(
                    "layer_types len {} != num_hidden_layers {}",
                    types.len(),
                    self.num_hidden_layers
                ));
            }
            let mut out = Vec::with_capacity(types.len());
            for t in types {
                match t.as_str() {
                    "linear_attention" => out.push(Qwen4LayerKind::LinearAttention),
                    "full_attention" | "indexed_attention" => {
                        out.push(Qwen4LayerKind::QsaAttention)
                    }
                    other => return Err(format!("unsupported Qwen4 layer type: {other}")),
                }
            }
            Ok(out)
        } else {
            let interval = self.full_attention_interval.max(1);
            Ok((0..self.num_hidden_layers)
                .map(|i| {
                    if (i + 1) % interval == 0 {
                        Qwen4LayerKind::QsaAttention
                    } else {
                        Qwen4LayerKind::LinearAttention
                    }
                })
                .collect())
        }
    }

    pub fn linear_layer_ids(&self) -> Vec<usize> {
        self.resolved_layer_kinds()
            .unwrap_or_default()
            .into_iter()
            .enumerate()
            .filter_map(|(i, k)| (k == Qwen4LayerKind::LinearAttention).then_some(i))
            .collect()
    }

    pub fn qsa_layer_ids(&self) -> Vec<usize> {
        self.resolved_layer_kinds()
            .unwrap_or_default()
            .into_iter()
            .enumerate()
            .filter_map(|(i, k)| (k == Qwen4LayerKind::QsaAttention).then_some(i))
            .collect()
    }

    pub fn mtp_layers(&self) -> usize {
        self.mtp
            .as_ref()
            .map(|m| m.num_hidden_layers)
            .or(self.mtp_num_hidden_layers)
            .unwrap_or(0)
    }

    pub fn validate(&self) -> Result<(), String> {
        let kinds = self.resolved_layer_kinds()?;
        let gate = self.effective_output_gate_type();
        if gate != "sigmoid" && gate != "silu" {
            return Err(format!("unsupported output_gate_type: {gate}"));
        }
        if self.hc_count <= 1 {
            return Err(format!("Qwen4 requires hc_count > 1, got {}", self.hc_count));
        }
        if self.indexer_kv_heads != 1 {
            return Err(format!(
                "Qwen4 QSA requires indexer_kv_heads == 1, got {}",
                self.indexer_kv_heads
            ));
        }
        if self.indexer_compress_ratio == 0 || self.indexer_budget % self.indexer_compress_ratio != 0 {
            return Err(format!(
                "indexer_budget ({}) must be divisible by indexer_compress_ratio ({})",
                self.indexer_budget, self.indexer_compress_ratio
            ));
        }
        if self.rotary_dim() > self.indexer_head_dim {
            return Err(format!(
                "rotary_dim ({}) exceeds indexer_head_dim ({})",
                self.rotary_dim(),
                self.indexer_head_dim
            ));
        }
        match self.variant() {
            Qwen4Variant::Moe => {
                let ne = self.num_experts.unwrap_or(0);
                let topk = self.num_experts_per_tok.unwrap_or(0);
                if ne == 0 || topk == 0 || topk > ne {
                    return Err(format!("invalid MoE config: num_experts={ne}, top_k={topk}"));
                }
                if self.moe_intermediate_size.unwrap_or(0) == 0
                    || self.shared_expert_intermediate_size.unwrap_or(0) == 0
                {
                    return Err("moe_intermediate_size and shared_expert_intermediate_size must be > 0".into());
                }
            }
            Qwen4Variant::Dense => {
                if self.intermediate_size.unwrap_or(0) == 0 {
                    return Err("Qwen4 Dense requires intermediate_size > 0".into());
                }
            }
        }
        if !self.ple_layer_ids.is_empty() {
            let heads = self.ple_ngram_heads();
            let dim = self.effective_ple_embed_dim();
            if heads == 0 || dim == 0 || dim % heads != 0 {
                return Err(format!(
                    "ple_embed_dim ({dim}) must be positive and divisible by ngram_heads ({heads})"
                ));
            }
            for &lid in &self.ple_layer_ids {
                if lid == 0 || lid > self.num_hidden_layers {
                    return Err(format!(
                        "ple_layer_id {lid} out of 1..={}",
                        self.num_hidden_layers
                    ));
                }
                if kinds[lid - 1] != Qwen4LayerKind::LinearAttention {
                    return Err(format!(
                        "PLE layer {lid} must be a linear_attention layer"
                    ));
                }
            }
            if self.primary_eos_token_id().is_none() {
                return Err("eos_token_id must be set when ple_layer_ids is non-empty".into());
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen4Producer {
    pub name: String,
    pub version: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen4QuantLayerEntry {
    pub quant_algo: String,
    #[serde(default)]
    pub group_size: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen4QuantParamSpec {
    #[serde(default)]
    pub dynamic: bool,
    pub num_bits: usize,
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub group_size: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen4QuantGroup {
    #[serde(default)]
    pub input_activations: Option<Qwen4QuantParamSpec>,
    #[serde(default)]
    pub weights: Option<Qwen4QuantParamSpec>,
    #[serde(default)]
    pub targets: Vec<String>,
}

/// Inline `quantization_config` in `config.json` (ModelOpt 0.48.0 NVFP4 + FP8 PLE).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen4QuantConfig {
    pub quant_method: String,
    pub quant_algo: String,
    #[serde(default)]
    pub producer: Option<Qwen4Producer>,
    #[serde(default)]
    pub config_groups: BTreeMap<String, Qwen4QuantGroup>,
    #[serde(default)]
    pub quantized_layers: BTreeMap<String, Qwen4QuantLayerEntry>,
    #[serde(default)]
    pub ignore: Vec<String>,
}

/// Standalone `hf_quant_config.json` emitted by NVIDIA ModelOpt 0.48.0.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen4HfQuantConfig {
    pub producer: Qwen4Producer,
    pub quantization: Qwen4HfQuantInner,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen4HfQuantInner {
    pub quant_algo: String,
    #[serde(default)]
    pub kv_cache_quant_algo: Option<String>,
    #[serde(default)]
    pub quantized_layers: BTreeMap<String, Qwen4QuantLayerEntry>,
    #[serde(default)]
    pub exclude_modules: Vec<String>,
}

impl Qwen4HfQuantConfig {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, ConfigError> {
        let path = path.as_ref();
        let data = std::fs::read(path).map_err(|source| ConfigError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        serde_json::from_slice(&data).map_err(|source| ConfigError::Json {
            path: path.to_path_buf(),
            source,
        })
    }
}

/// Top-level Qwen4 checkpoint configuration supporting both `Qwen4-35B-A3B` (MoE + Vision + MTP)
/// and `Qwen4-27B` (Dense + optional Vision).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen4Config {
    pub architectures: Vec<String>,
    pub model_type: String,
    pub text_config: Qwen4TextConfig,
    #[serde(default)]
    pub vision_config: Option<Qwen4VisionConfig>,
    #[serde(default)]
    pub quantization_config: Option<Qwen4QuantConfig>,
    #[serde(default)]
    pub image_token_id: Option<u32>,
    #[serde(default)]
    pub video_token_id: Option<u32>,
    #[serde(default)]
    pub vision_start_token_id: Option<u32>,
    #[serde(default)]
    pub vision_end_token_id: Option<u32>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub language_model_only: bool,
}

impl Qwen4Config {
    pub fn variant(&self) -> Qwen4Variant {
        self.text_config.variant()
    }

    pub fn is_moe(&self) -> bool {
        self.text_config.is_moe()
    }

    /// True if routed experts are ModelOpt NVFP4 split per-expert tensors.
    pub fn has_modelopt_nvfp4_experts(&self) -> bool {
        self.quantization_config.as_ref().is_some_and(|q| {
            q.quantized_layers
                .values()
                .any(|entry| entry.quant_algo.eq_ignore_ascii_case("NVFP4"))
        })
    }

    /// True if PLE n-gram embedding table is FP8 E4M3 quantized (`weight_scale` scalar present).
    pub fn has_fp8_ple(&self) -> bool {
        self.quantization_config.as_ref().is_some_and(|q| {
            q.quantized_layers.iter().any(|(k, entry)| {
                k.contains("ngram_embedding") && entry.quant_algo.eq_ignore_ascii_case("FP8")
            })
        })
    }

    /// Parse a top-level `Qwen4Config` (either multimodal `{text_config, vision_config}` or
    /// standalone text-only `Qwen4ForCausalLM` / `Qwen4MoeForCausalLM`).
    pub fn from_json_slice(raw: &[u8], path: &Path) -> Result<Self, ConfigError> {
        let probe: serde_json::Value =
            serde_json::from_slice(raw).map_err(|source| ConfigError::Json {
                path: path.to_path_buf(),
                source,
            })?;
        let cfg: Self = if probe.get("text_config").is_some() {
            serde_json::from_slice(raw).map_err(|source| ConfigError::Json {
                path: path.to_path_buf(),
                source,
            })?
        } else {
            // Standalone causal LM checkpoint where text fields sit at the root.
            let text_config: Qwen4TextConfig =
                serde_json::from_slice(raw).map_err(|source| ConfigError::Json {
                    path: path.to_path_buf(),
                    source,
                })?;
            let architectures = probe
                .get("architectures")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|s| s.as_str().map(ToOwned::to_owned))
                        .collect()
                })
                .unwrap_or_default();
            let model_type = probe
                .get("model_type")
                .and_then(|v| v.as_str())
                .unwrap_or("qwen4")
                .to_string();
            let quantization_config = probe
                .get("quantization_config")
                .cloned()
                .map(serde_json::from_value)
                .transpose()
                .map_err(|source| ConfigError::Json {
                    path: path.to_path_buf(),
                    source,
                })?;
            let tie_word_embeddings = text_config.tie_word_embeddings;
            Self {
                architectures,
                model_type,
                text_config,
                vision_config: None,
                quantization_config,
                image_token_id: None,
                video_token_id: None,
                vision_start_token_id: None,
                vision_end_token_id: None,
                tie_word_embeddings,
                language_model_only: true,
            }
        };
        cfg.text_config
            .validate()
            .map_err(|reason| ConfigError::InvalidQwen4Config {
                path: path.to_path_buf(),
                reason,
            })?;
        Ok(cfg)
    }
}

#[derive(Debug, Clone)]
pub enum CheckpointConfig {
    Inkling2Mini {
        config: Box<Inkling2Config>,
        quant: Option<HfQuantConfig>,
    },
    Qwen4 {
        config: Box<Qwen4Config>,
        hf_quant: Option<Qwen4HfQuantConfig>,
    },
    DFlash2(Box<DFlash2Config>),
}

impl CheckpointConfig {
    pub fn load_from_dir(dir: impl AsRef<Path>) -> Result<Self, ConfigError> {
        let dir = dir.as_ref();
        let config_path = dir.join("config.json");
        let raw = std::fs::read(&config_path).map_err(|source| ConfigError::Io {
            path: config_path.clone(),
            source,
        })?;
        let probe: serde_json::Value =
            serde_json::from_slice(&raw).map_err(|source| ConfigError::Json {
                path: config_path.clone(),
                source,
            })?;

        let architectures: Vec<String> = probe
            .get("architectures")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|s| s.as_str().map(ToOwned::to_owned))
                    .collect()
            })
            .unwrap_or_default();

        if architectures
            .iter()
            .any(|a| a == "Inkling2LoopForConditionalGeneration")
        {
            let config: Inkling2Config =
                serde_json::from_slice(&raw).map_err(|source| ConfigError::Json {
                    path: config_path,
                    source,
                })?;
            let quant_path = dir.join("hf_quant_config.json");
            let quant = if quant_path.exists() {
                Some(HfQuantConfig::load(&quant_path)?)
            } else {
                None
            };
            return Ok(Self::Inkling2Mini {
                config: Box::new(config),
                quant,
            });
        }

        if architectures.iter().any(|a| {
            matches!(
                a.as_str(),
                "Qwen4MoeForConditionalGeneration"
                    | "Qwen4MoeForCausalLM"
                    | "Qwen4ForConditionalGeneration"
                    | "Qwen4ForCausalLM"
            )
        }) {
            let config = Qwen4Config::from_json_slice(&raw, &config_path)?;
            let quant_path = dir.join("hf_quant_config.json");
            let hf_quant = if quant_path.exists() {
                Some(Qwen4HfQuantConfig::load(&quant_path)?)
            } else {
                None
            };
            return Ok(Self::Qwen4 {
                config: Box::new(config),
                hf_quant,
            });
        }

        if architectures.iter().any(|a| a == "DFlash2DraftModel") {
            let config: DFlash2Config =
                serde_json::from_slice(&raw).map_err(|source| ConfigError::Json {
                    path: config_path,
                    source,
                })?;
            return Ok(Self::DFlash2(Box::new(config)));
        }

        Err(ConfigError::UnsupportedArchitecture {
            path: config_path,
            architectures,
        })
    }
}
