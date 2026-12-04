use genesis_core::{
    inspect_checkpoint, load_tokens_u32, KvDiffFile, Qwen4Config, Qwen4Registry, Qwen4Variant,
};
use std::path::{Path, PathBuf};

#[test]
fn inspect_inkling2_mini_100_percent_coverage() {
    let Some(dir) = std::env::var_os("GENESIS_MODEL_DIR").map(PathBuf::from) else {
        return;
    };
    if !dir.exists() {
        return;
    }
    let report = inspect_checkpoint(&dir).expect("failed to inspect Inkling 2 Mini checkpoint");
    assert!(
        report.is_clean(),
        "Inkling 2 Mini inspection failed:\n{report}"
    );
    assert_eq!(report.stores.len(), 2);
    assert_eq!(report.stores[0].total_tensors, 1244);
    assert_eq!(report.stores[1].total_tensors, 54);
    assert_eq!(report.total_tensors(), 1298);
}

#[test]
fn inspect_dflash2_100_percent_coverage() {
    let Some(dir) = std::env::var_os("GENESIS_DRAFTER_DIR").map(PathBuf::from) else {
        return;
    };
    if !dir.exists() {
        return;
    }
    let report = inspect_checkpoint(&dir).expect("failed to inspect DFlash 2 checkpoint");
    assert!(report.is_clean(), "DFlash 2 inspection failed:\n{report}");
    assert_eq!(report.stores.len(), 1);
    assert_eq!(report.stores[0].total_tensors, 81);
}

#[test]
fn inspect_qwen4_35b_a3b_nvfp4_and_dflash2_100_percent_coverage() {
    let model_dir = PathBuf::from(
        std::env::var("QWEN4_MODEL_DIR")
            .unwrap_or_else(|_| "./models/Qwen4-35B-A3B-NVFP4".to_string()),
    );
    if !model_dir.exists() {
        return;
    }
    let report = inspect_checkpoint(&model_dir).expect("failed to inspect Qwen4-35B-A3B-NVFP4");
    assert!(
        report.is_clean(),
        "Qwen4-35B-A3B-NVFP4 inspection failed:\n{report}"
    );
    assert_eq!(report.stores.len(), 1);
    assert_eq!(report.stores[0].total_tensors, 124_267);
    assert_eq!(report.total_tensor_bytes(), 46_861_194_748);
    let budgets = report
        .qwen4_budgets
        .as_ref()
        .expect("Qwen4 budgets must be populated");
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    assert!(
        (budgets.layout_b_core_bytes() as f64 / GIB) <= 19.6,
        "Layout B core exceeded 19.6 GiB: {:.4}",
        budgets.layout_b_core_bytes() as f64 / GIB
    );
    assert!(
        (budgets.layout_b_strict_core_bytes() as f64 / GIB) <= 20.6,
        "Layout B-Strict core exceeded 20.6 GiB: {:.4}",
        budgets.layout_b_strict_core_bytes() as f64 / GIB
    );
    assert!(
        (budgets.layout_b_strict_with_mtp_bytes() as f64 / GIB) <= 20.6,
        "Layout B-Strict + MTP exceeded 20.6 GiB: {:.4}",
        budgets.layout_b_strict_with_mtp_bytes() as f64 / GIB
    );

    let dflash_dir = PathBuf::from(
        std::env::var("QWEN4_DFLASH2_DIR")
            .unwrap_or_else(|_| "./models/Qwen4-35B-A3B-Dflash2".to_string()),
    );
    if dflash_dir.exists() {
        let df_report =
            inspect_checkpoint(&dflash_dir).expect("failed to inspect Qwen4-35B-A3B-Dflash2");
        assert!(
            df_report.is_clean(),
            "Qwen4 DFlash2 inspection failed:\n{df_report}"
        );
        assert_eq!(df_report.total_tensors(), 81);
    }
}

#[test]
fn qwen4_27b_dense_config_and_registry_schema() {
    let dense_json = r#"{
        "architectures": ["Qwen4ForConditionalGeneration"],
        "model_type": "qwen4",
        "tie_word_embeddings": false,
        "text_config": {
            "model_type": "qwen4_text",
            "vocab_size": 248320,
            "hidden_size": 4096,
            "intermediate_size": 12288,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "hc_count": 4,
            "hc_lowrank": 320,
            "full_attention_interval": 4,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "indexer_n_heads": 16,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 256,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "max_position_embeddings": 1048576,
            "output_gate_type": "sigmoid",
            "rope_parameters": {
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25,
                "rope_type": "default"
            }
        }
    }"#;
    let cfg = Qwen4Config::from_json_slice(dense_json.as_bytes(), Path::new("qwen4_27b.json"))
        .expect("Qwen4-27B Dense config should parse");
    assert_eq!(cfg.variant(), Qwen4Variant::Dense);
    assert!(!cfg.is_moe());
    assert_eq!(cfg.text_config.linear_layer_ids().len(), 30);
    assert_eq!(cfg.text_config.qsa_layer_ids().len(), 10);
    let schema = Qwen4Registry::expected_schema(&cfg, false, false);
    // 5 (embed/lm/final_hc) + 40 * (8 hc + 9 attn/gdn + 3 dense mlp) = 5 + 800 = 805
    assert_eq!(schema.len(), 805);
    assert!(schema.contains_key("model.language_model.layers.0.mlp.gate_proj.weight"));
    assert!(!schema.contains_key("model.language_model.layers.1.ple.key_proj.weight"));
}

#[test]
fn qwen4_golden_kvdiff_files_load_cleanly() {
    let golden_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("benchmarks/golden_qwen4");
    if !golden_dir.exists() {
        return;
    }
    let toks64 = load_tokens_u32(golden_dir.join("tokens_t64.u32"), None).unwrap();
    assert_eq!(toks64.len(), 64);

    let kvd1 = KvDiffFile::load(golden_dir.join("golden_t1.kvd")).unwrap();
    assert_eq!(kvd1.records.len(), 1);
    assert_eq!(kvd1.top_k, 32);

    let kvd64 = KvDiffFile::load(golden_dir.join("golden_t64.kvd")).unwrap();
    assert_eq!(kvd64.records.len(), 64);
    assert_eq!(kvd64.top_k, 32);
    for rec in &kvd64.records {
        assert!(rec.next_tok_logp.is_finite());
        assert_eq!(rec.topk.len(), 32);
    }

    let kvd_mtp = KvDiffFile::load(golden_dir.join("golden_mtp_t64.kvd")).unwrap();
    assert_eq!(kvd_mtp.records.len(), 64);
    assert_eq!(kvd_mtp.top_k, 32);
}
