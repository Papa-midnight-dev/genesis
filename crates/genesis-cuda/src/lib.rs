pub mod context;
pub mod dflash2;
pub mod engine;
pub mod ffi;
pub mod graph;
pub mod kernels;
pub mod ops_attn;
pub mod ops_decode;
pub mod ops_dense;
pub mod ops_dense_tma;
pub mod ops_dflash2;
pub mod ops_flash_attn;
pub mod ops_loop;
pub mod ops_moe;
pub mod ops_moe_tma;
pub mod ops_ms;
pub mod ops_qwen4;
pub mod qwen4_batch;
pub mod qwen4_dflash2;
pub mod qwen4_engine;
pub mod qwen4_spec;
pub mod qwen4_vision;
pub mod radix_pool;
pub mod vision;

pub mod cubins {
    include!(concat!(env!("OUT_DIR"), "/cubins.rs"));
}

pub use context::{
    pdl_enabled, set_pdl_enabled, CudaContext, CudaEvent, CudaFunction, CudaModule, CudaStream,
    DeviceBuffer, DeviceInfo, DevicePod,
};
pub use dflash2::{DFlash2Drafter, DFlash2KvFrontier, DFlash2Options, DraftBlockOutput};
pub use engine::{
    AdapterBankInfo, DensePrecision, ExpertPrecision, Inkling2Engine, LmHeadPrecision,
    PrefillBenchResult, PrefillPipelineMode,
};
pub use radix_pool::{FrontierCheckpoint, HostSpillPage, RadixPrefillJob, RadixPrefillStats};
pub use vision::{VisionEncoder, VisionImageInput, VisionKernels};
pub use ops_dflash2::{DFlash2Kernels, DFlash2MsSlotDesc, DFlash2MsTapWriteDesc, SampleControlBlock};
pub use ffi::{CudaError, CudaResult};
pub use graph::GuardedStepGraph;
pub use ops_decode::{DecodeFastKernels, StepControlBlock, TokenSlotDesc};
pub use kernels::{
    rmsnorm_bf16_cpu_ref, verify_rmsnorm_bf16, RmsNormKernel, RmsNormVerificationReport,
};
pub use ops_attn::{hybrid_attn_cpu_ref, AttentionKernels};
pub use ops_flash_attn::{FlashAttnPrecision, FlashAttnPrefillKernels};
pub use ops_dense::{matmul_bf16_cpu_ref, DenseGemmKernels, ElementwiseKernels};
pub use ops_dense_tma::DensePrefillTmaKernels;
pub use ops_loop::{
    block_attn_res_cpu_ref, build_linear_ancestors, linear_commit_slots, message_gate_cpu_ref,
    sconv4_dynamic_cpu_ref, sconv4_static_cpu_ref, LoopOpsKernels, SConv4Kernels,
};
pub use ops_moe::{build_expert_group_plan, ExpertGroupPlan, MoeKernels};
pub use ops_moe_tma::{MoePrefillTmaKernels, TileDesc};
pub use ops_ms::{MsStreamDesc, MsTokenMeta, MultiStreamKernels};
pub use ops_qwen4::{
    fold_hc_down_inj_bf16, interleave_hc_up_bf16, pack_pair_interleaved_8row, GpuLinearWeight,
    QsaKvMode, Qwen4Kernels,
};
pub use qwen4_batch::{
    BatchSpecStepResult, BatchVerifyRowInfo, Qwen4BatchConfig, Qwen4BatchEngine,
    Qwen4BatchKernels, Qwen4ConcBenchReport,
};
pub use qwen4_dflash2::{
    Qwen4DFlash2Config, Qwen4DFlash2Drafter, Qwen4DFlash2Kernels, Qwen4SpecGenReport,
};
pub use qwen4_engine::{
    Qwen4DecodeBenchReport, Qwen4Engine, Qwen4EngineConfig, Qwen4GoldenCapture,
    Qwen4PrefillBenchReport, Qwen4PrefixSnapshot,
};
pub use qwen4_spec::{
    generate_copy_spec, Qwen4CopySpecConfig, Qwen4CopySpecReport, Qwen4MtpDrafter,
};
pub use qwen4_vision::{
    Qwen4VisionEncoder, Qwen4VisionImageInput, Qwen4VisionKernels, QWEN4_IMAGE_TOKEN_ID,
    QWEN4_VISION_END_TOKEN_ID, QWEN4_VISION_START_TOKEN_ID, QWEN4_VIS_OUT_DIM,
};
