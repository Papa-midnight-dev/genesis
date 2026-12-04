//! Clean-Sheet PEFT LoRA Adapter Loader & FP32 Merge (`ARCHITECTURE-DECISIONS-v2.md` §5).
//!
//! Loads `adapter_config.json` + `adapter_model.safetensors` (e.g., `adapters/pi-adapted`:
//! 192 F32 tensors across physical layers `0..23` targeting `q_proj, k_proj, v_proj, o_proj`,
//! `r = 32`, `lora_alpha = 64`, `scale = 2.0`), verifies 100% tensor coverage (zero unmapped),
//! computes deterministic namespace isolation hashes for Global-8 Radix KV, and merges
//! `W_merged = W_base_f32 + scale * (B @ A)` directly in FP32 before fresh Per-Row FP8 quantization!

use crate::dtype::DType;
use crate::quant::{quantize_f32_matrix_to_rowfp8, QuantizedRowFp8Matrix};
use crate::safetensors::SafetensorsFile;
use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::collections::HashSet;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct LoraAdapterConfig {
    pub r: usize,
    pub lora_alpha: f32,
    #[serde(default)]
    pub use_rslora: bool,
    #[serde(default)]
    pub peft_type: String,
    #[serde(default)]
    pub base_model_name_or_path: String,
    #[serde(default)]
    pub target_modules: serde_json::Value,
}

impl LoraAdapterConfig {
    pub fn scale(&self) -> f32 {
        if self.use_rslora {
            self.lora_alpha / (self.r as f32).sqrt()
        } else {
            self.lora_alpha / (self.r as f32)
        }
    }
}

/// Low-rank LoRA factors for one linear projection `[out_dim, in_dim]`:
/// `delta W = scale * (B @ A)` where `A` is `[r, in_dim]` and `B` is `[out_dim, r]` in FP32.
#[derive(Debug, Clone)]
pub struct LoraProjPair {
    pub a: Vec<f32>, // [r, in_dim]
    pub b: Vec<f32>, // [out_dim, r]
    pub r: usize,
    pub out_dim: usize,
    pub in_dim: usize,
}

impl LoraProjPair {
    /// Merge `W_base_bf16 [out_dim, in_dim]` + `scale * (B @ A)` in FP32 (`std::thread::scope` parallel!).
    pub fn merge_into_f32(&self, base_bf16: &[u16], scale: f32) -> Vec<f32> {
        let rows = self.out_dim;
        let cols = self.in_dim;
        let rank = self.r;
        assert_eq!(base_bf16.len(), rows * cols);
        assert_eq!(self.a.len(), rank * cols);
        assert_eq!(self.b.len(), rows * rank);

        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(16)
            .min(rows.max(1));
        let rows_per_chunk = rows.div_ceil(n_threads);
        let mut out = vec![0.0f32; rows * cols];
        let a_ref = &self.a;
        let b_ref = &self.b;

        std::thread::scope(|s| {
            let base_chunks = base_bf16.chunks(rows_per_chunk * cols);
            let b_chunks = b_ref.chunks(rows_per_chunk * rank);
            let out_chunks = out.chunks_mut(rows_per_chunk * cols);
            for ((base_ch, b_ch), out_ch) in base_chunks.zip(b_chunks).zip(out_chunks) {
                let chunk_rows = out_ch.len() / cols;
                s.spawn(move || {
                    for m in 0..chunk_rows {
                        let base_row = &base_ch[m * cols..(m + 1) * cols];
                        let out_row = &mut out_ch[m * cols..(m + 1) * cols];
                        for k in 0..cols {
                            out_row[k] = half::bf16::from_bits(base_row[k]).to_f32();
                        }
                        let b_row = &b_ch[m * rank..(m + 1) * rank];
                        for j in 0..rank {
                            let sb = scale * b_row[j];
                            if sb == 0.0 {
                                continue;
                            }
                            let a_row = &a_ref[j * cols..(j + 1) * cols];
                            for k in 0..cols {
                                out_row[k] += sb * a_row[k];
                            }
                        }
                    }
                });
            }
        });
        out
    }

    /// Merge directly in FP32 and quantize freshly to Per-Row FP8 E4M3 + FP32 row scales!
    pub fn merge_to_rowfp8(&self, base_bf16: &[u16], scale: f32) -> QuantizedRowFp8Matrix {
        let merged = self.merge_into_f32(base_bf16, scale);
        quantize_f32_matrix_to_rowfp8(&merged, self.out_dim, self.in_dim)
    }

    /// Merge in FP32 and round to BF16 (exact BF16/FP32-merged reference for parity verification!).
    pub fn merge_to_bf16(&self, base_bf16: &[u16], scale: f32) -> Vec<u16> {
        let merged = self.merge_into_f32(base_bf16, scale);
        merged
            .into_iter()
            .map(|v| half::bf16::from_f32(v).to_bits())
            .collect()
    }
}

/// All 4 attention LoRA deltas for one physical layer `l in 0..24`.
#[derive(Debug, Clone)]
pub struct LoraAttnLayer {
    pub q_proj: LoraProjPair, // [3072, 2304]
    pub k_proj: LoraProjPair, // [1024, 2304]
    pub v_proj: LoraProjPair, // [1024, 2304]
    pub o_proj: LoraProjPair, // [2304, 3072]
}

/// Complete verified LoRA attention adapter across all 24 physical layers of Inkling 2 Mini.
#[derive(Debug, Clone)]
pub struct LoraAttnAdapter {
    pub config: LoraAdapterConfig,
    pub scale: f32,
    /// Deterministic 64-bit content hash over `(adapter_model.safetensors bytes, scale)` for Radix KV isolation.
    pub content_hash: u64,
    pub layers: Vec<LoraAttnLayer>, // len == 24
    pub total_tensors: usize,
}

fn read_f32_tensor(store: &SafetensorsFile, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
    let info = store
        .tensor_info(name)
        .with_context(|| format!("missing LoRA tensor {name}"))?;
    let bytes = store.tensor_bytes(name)?;
    let vals: Vec<f32> = match info.dtype {
        DType::F32 => bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect(),
        DType::BF16 => bytes
            .chunks_exact(2)
            .map(|c| half::bf16::from_bits(u16::from_le_bytes(c.try_into().unwrap())).to_f32())
            .collect(),
        DType::F16 => bytes
            .chunks_exact(2)
            .map(|c| half::f16::from_bits(u16::from_le_bytes(c.try_into().unwrap())).to_f32())
            .collect(),
        other => bail!("unsupported LoRA tensor dtype {other:?} for {name}"),
    };
    Ok((vals, info.shape.clone()))
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

impl LoraAttnAdapter {
    /// Load and validate a PEFT LoRA attention adapter directory (`adapter_config.json` + `adapter_model.safetensors`).
    /// Verifies **100% tensor coverage** (every tensor in `adapter_model.safetensors` accounted for, zero MoE touched).
    pub fn load_from_dir(dir: impl AsRef<Path>, num_layers: usize) -> Result<Self> {
        let dir = dir.as_ref();
        let cfg_path = dir.join("adapter_config.json");
        let cfg_text = std::fs::read_to_string(&cfg_path)
            .with_context(|| format!("failed to read {}", cfg_path.display()))?;
        let config: LoraAdapterConfig = serde_json::from_str(&cfg_text)
            .with_context(|| format!("failed to parse {}", cfg_path.display()))?;
        let scale = config.scale();
        let rank = config.r;

        let st_path = dir.join("adapter_model.safetensors");
        let raw_st = std::fs::read(&st_path)
            .with_context(|| format!("failed to read {}", st_path.display()))?;
        let content_hash = fnv1a64(&raw_st) ^ (scale.to_bits() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        drop(raw_st);

        let store = SafetensorsFile::open(&st_path)
            .with_context(|| format!("failed to open {}", st_path.display()))?;
        let mut consumed: HashSet<String> = HashSet::new();

        let load_pair = |consumed: &mut HashSet<String>,
                         layer: usize,
                         proj: &str,
                         expected_out: usize,
                         expected_in: usize|
         -> Result<LoraProjPair> {
            let candidates_a = [
                format!("base_model.model.model.language_model.layers.{layer}.self_attn.{proj}.linear.lora_A.weight"),
                format!("base_model.model.model.language_model.layers.{layer}.self_attn.{proj}.lora_A.weight"),
                format!("model.language_model.layers.{layer}.self_attn.{proj}.linear.lora_A.weight"),
            ];
            let candidates_b = [
                format!("base_model.model.model.language_model.layers.{layer}.self_attn.{proj}.linear.lora_B.weight"),
                format!("base_model.model.model.language_model.layers.{layer}.self_attn.{proj}.lora_B.weight"),
                format!("model.language_model.layers.{layer}.self_attn.{proj}.linear.lora_B.weight"),
            ];
            let ka = candidates_a
                .iter()
                .find(|k| store.tensor_info(k).is_some())
                .with_context(|| format!("missing LoRA A tensor for layer {layer} {proj}"))?
                .clone();
            let kb = candidates_b
                .iter()
                .find(|k| store.tensor_info(k).is_some())
                .with_context(|| format!("missing LoRA B tensor for layer {layer} {proj}"))?
                .clone();
            let (a, sa) = read_f32_tensor(&store, &ka)?;
            let (b, sb) = read_f32_tensor(&store, &kb)?;
            if sa != vec![rank, expected_in] {
                bail!("{ka}: expected shape [{rank}, {expected_in}], got {sa:?}");
            }
            if sb != vec![expected_out, rank] {
                bail!("{kb}: expected shape [{expected_out}, {rank}], got {sb:?}");
            }
            consumed.insert(ka);
            consumed.insert(kb);
            Ok(LoraProjPair {
                a,
                b,
                r: rank,
                out_dim: expected_out,
                in_dim: expected_in,
            })
        };

        let mut layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let q_proj = load_pair(&mut consumed, l, "q_proj", 3072, 2304)?;
            let k_proj = load_pair(&mut consumed, l, "k_proj", 1024, 2304)?;
            let v_proj = load_pair(&mut consumed, l, "v_proj", 1024, 2304)?;
            let o_proj = load_pair(&mut consumed, l, "o_proj", 2304, 3072)?;
            layers.push(LoraAttnLayer {
                q_proj,
                k_proj,
                v_proj,
                o_proj,
            });
        }

        // Strict 100% tensor coverage check: fail if ANY unknown/MoE tensor exists in adapter!
        let mut unmapped = Vec::new();
        for (name, _) in store.tensors() {
            if !consumed.contains(name) {
                unmapped.push(name.to_string());
            }
        }
        if !unmapped.is_empty() {
            bail!(
                "LoRA adapter {} has {} unmapped tensors (first 5: {:?})",
                dir.display(),
                unmapped.len(),
                &unmapped[..unmapped.len().min(5)]
            );
        }

        Ok(Self {
            config,
            scale,
            content_hash,
            layers,
            total_tensors: consumed.len(),
        })
    }

    /// Compute Global-8 Radix KV namespace hash for `(base_quant_rev, adapter_hash, scale)`.
    pub fn radix_namespace_id(&self, base_quant_rev: &str) -> u64 {
        fnv1a64(base_quant_rev.as_bytes())
            ^ self.content_hash.wrapping_mul(0xD1B5_4A32_D192_ED03)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lora_fp32_merge_exact() {
        // 2x3 base matrix + scale=2.0 * B[2,2] @ A[2,3]
        let base_f32 = [1.0f32, -0.5, 2.0, 0.25, 0.75, -1.5];
        let base_bf16: Vec<u16> = base_f32.iter().map(|&v| half::bf16::from_f32(v).to_bits()).collect();
        let pair = LoraProjPair {
            a: vec![1.0, 2.0, 3.0, -1.0, 0.5, 0.25], // [2, 3]
            b: vec![0.5, -0.5, 1.0, 2.0],            // [2, 2]
            r: 2,
            out_dim: 2,
            in_dim: 3,
        };
        let merged = pair.merge_into_f32(&base_bf16, 2.0);
        // Row 0: base + 2*(0.5*[1,2,3] - 0.5*[-1,0.5,0.25]) = [1,-0.5,2] + [2,1.5,2.75] = [3.0, 1.0, 4.75]
        // Row 1: base + 2*(1.0*[1,2,3] + 2.0*[-1,0.5,0.25]) = [0.25,0.75,-1.5] + [-2,6,7] = [-1.75, 6.75, 5.5]
        let expected = [3.0f32, 1.0, 4.75, -1.75, 6.75, 5.5];
        for (got, exp) in merged.iter().zip(expected.iter()) {
            assert!((got - exp).abs() < 1e-6, "got={got} vs exp={exp}");
        }
        let q = pair.merge_to_rowfp8(&base_bf16, 2.0);
        assert_eq!(q.rows, 2);
        assert_eq!(q.cols, 3);
    }

    #[test]
    fn test_load_real_pi_adapted_192_tensors() {
        let dir = std::env::var_os("GENESIS_ADAPTER_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from("adapters/pi-adapted"));
        if !dir.join("adapter_model.safetensors").exists() {
            return;
        }
        let adapter = LoraAttnAdapter::load_from_dir(&dir, 24).expect("load pi-adapted");
        assert_eq!(adapter.total_tensors, 192);
        assert_eq!(adapter.config.r, 32);
        assert!((adapter.scale - 2.0).abs() < 1e-6);
        assert_eq!(adapter.layers.len(), 24);
        assert_ne!(adapter.radix_namespace_id("fp8-v1"), 0);
    }
}
