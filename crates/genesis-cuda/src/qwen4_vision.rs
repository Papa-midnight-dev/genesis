//! Clean-Sheet Lazy 27-Layer Qwen 4 Vision Encoder (`Qwen4MoeVisionModel`) on Blackwell `sm_120a`.
//!
//! Architecture:
//! - `depth = 27`, `hidden_size = 1152`, `intermediate_size = 4304`, `num_heads = 16`, `head_dim = 72`
//! - `patch_size = 16`, `temporal_patch_size = 2`, `spatial_merge_size = 2`, `out_hidden_size = 2048`
//! - `num_position_embeddings = 2304` (48x48 bilinear `align_corners = true`), 2D Axial RoPE (`theta = 10000`)
//! - Lazy opt-in: `0 B` VRAM until `Qwen4VisionEncoder::load()` is explicitly called (`--vision`).

use anyhow::{bail, ensure, Context, Result};
use genesis_core::safetensors::SafetensorsStore;
use half::bf16;
use std::ffi::c_void;
use std::path::Path;

use crate::context::{CudaContext, CudaFunction, CudaModule, CudaStream, DeviceBuffer};
use crate::cubins::QWEN4_VISION_CUBIN;
use crate::ffi::{CUdeviceptr, CudaResult};

pub const QWEN4_VIS_DEPTH: usize = 27;
pub const QWEN4_VIS_DIM: usize = 1152;
pub const QWEN4_VIS_INTER: usize = 4304;
pub const QWEN4_VIS_HEADS: usize = 16;
pub const QWEN4_VIS_HEAD_DIM: usize = 72;
pub const QWEN4_VIS_PATCH: usize = 16;
pub const QWEN4_VIS_TPATCH: usize = 2;
pub const QWEN4_VIS_MERGE: usize = 2;
pub const QWEN4_VIS_PATCH_DIM: usize = 3 * QWEN4_VIS_TPATCH * QWEN4_VIS_PATCH * QWEN4_VIS_PATCH; // 1536
pub const QWEN4_VIS_MERGER_DIM: usize = QWEN4_VIS_DIM * QWEN4_VIS_MERGE * QWEN4_VIS_MERGE; // 4608
pub const QWEN4_VIS_OUT_DIM: usize = 2048;
pub const QWEN4_VIS_POS_EMBED_N: usize = 2304;
pub const QWEN4_VIS_GRID_SIDE: usize = 48;
pub const QWEN4_VIS_LN_EPS: f32 = 1e-6;
pub const QWEN4_IMAGE_TOKEN_ID: u32 = 248_056;
pub const QWEN4_VISION_START_TOKEN_ID: u32 = 248_053;
pub const QWEN4_VISION_END_TOKEN_ID: u32 = 248_054;

/// Preprocessed RGB image input for `Qwen4VisionEncoder`.
/// `width` and `height` MUST be positive multiples of `32` (`patch_size=16 * spatial_merge_size=2`).
/// `pixels_hwc_f32` is `[height, width, 3]` normalized via `(u8 / 255.0 - 0.5) / 0.5` into `[-1, +1]`.
#[derive(Debug, Clone)]
pub struct Qwen4VisionImageInput {
    pub width: usize,
    pub height: usize,
    pub pixels_hwc_f32: Vec<f32>,
}

impl Qwen4VisionImageInput {
    pub fn grid_hw(&self) -> (usize, usize) {
        (self.height / QWEN4_VIS_PATCH, self.width / QWEN4_VIS_PATCH)
    }

    pub fn num_patches(&self) -> usize {
        let (gh, gw) = self.grid_hw();
        gh * gw
    }

    pub fn num_merged_tokens(&self) -> usize {
        self.num_patches() / (QWEN4_VIS_MERGE * QWEN4_VIS_MERGE)
    }

    /// Pack normalized `[H, W, 3]` pixels into exact Qwen2/4-VL `2x2` merge-block patch layout
    /// `[N_patches, 1536]` BF16 (`3 * 2 * 16 * 16`, duplicating frame across `temporal_patch_size = 2`).
    pub fn pack_patches_bf16(&self) -> Result<Vec<u16>> {
        ensure!(
            self.width > 0 && self.height > 0 && self.width % 32 == 0 && self.height % 32 == 0,
            "Qwen4VisionImageInput dimensions {}x{} must be positive multiples of 32",
            self.width,
            self.height
        );
        ensure!(
            self.pixels_hwc_f32.len() == self.width * self.height * 3,
            "Qwen4VisionImageInput pixel buffer len {} != {}*{}*3",
            self.pixels_hwc_f32.len(),
            self.height,
            self.width
        );
        let gh = self.height / QWEN4_VIS_PATCH;
        let gw = self.width / QWEN4_VIS_PATCH;
        let n_patches = gh * gw;
        let mut out = vec![0u16; n_patches * QWEN4_VIS_PATCH_DIM];
        let mut patch_idx = 0usize;
        for bh in 0..(gh / QWEN4_VIS_MERGE) {
            for bw in 0..(gw / QWEN4_VIS_MERGE) {
                for mh in 0..QWEN4_VIS_MERGE {
                    for mw in 0..QWEN4_VIS_MERGE {
                        let y0 = (bh * QWEN4_VIS_MERGE + mh) * QWEN4_VIS_PATCH;
                        let x0 = (bw * QWEN4_VIS_MERGE + mw) * QWEN4_VIS_PATCH;
                        let dst = &mut out[patch_idx * QWEN4_VIS_PATCH_DIM..(patch_idx + 1) * QWEN4_VIS_PATCH_DIM];
                        // Inner order matches PyTorch: [C=3, T=2, py=16, px=16]
                        let mut k = 0usize;
                        for c in 0..3 {
                            for _t in 0..QWEN4_VIS_TPATCH {
                                for py in 0..QWEN4_VIS_PATCH {
                                    let row_base = ((y0 + py) * self.width + x0) * 3;
                                    for px in 0..QWEN4_VIS_PATCH {
                                        let v = self.pixels_hwc_f32[row_base + px * 3 + c];
                                        dst[k] = bf16::from_f32(v).to_bits();
                                        k += 1;
                                    }
                                }
                            }
                        }
                        patch_idx += 1;
                    }
                }
            }
        }
        Ok(out)
    }
}

pub struct Qwen4VisionKernels {
    _module: CudaModule,
    fn_gemm_bias_act: CudaFunction,
    fn_add_pos_embed: CudaFunction,
    fn_layernorm: CudaFunction,
    fn_rope2d_qkv_split: CudaFunction,
    fn_bidir_attn: CudaFunction,
}

impl Qwen4VisionKernels {
    pub fn load(ctx: &CudaContext) -> CudaResult<Self> {
        let module = ctx.load_module(QWEN4_VISION_CUBIN)?;
        Ok(Self {
            fn_gemm_bias_act: module.function("qwen4_vis_gemm_bias_act_bf16_kernel")?,
            fn_add_pos_embed: module.function("qwen4_vis_add_pos_embed_kernel")?,
            fn_layernorm: module.function("qwen4_vis_layernorm_bf16_kernel")?,
            fn_rope2d_qkv_split: module.function("qwen4_vis_rope2d_qkv_split_kernel")?,
            fn_bidir_attn: module.function("qwen4_vis_bidir_attn_bf16_kernel")?,
            _module: module,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_bias_act_bf16(
        &self,
        stream: &CudaStream,
        a: CUdeviceptr,
        b: CUdeviceptr,
        bias_opt: CUdeviceptr,
        res_opt: CUdeviceptr,
        c: CUdeviceptr,
        m: i32,
        n: i32,
        k: i32,
        act_mode: i32,
    ) -> CudaResult<()> {
        let mut a0 = a;
        let mut a1 = b;
        let mut a2 = bias_opt;
        let mut a3 = res_opt;
        let mut a4 = c;
        let mut a5 = m;
        let mut a6 = n;
        let mut a7 = k;
        let mut a8 = act_mode;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
            &mut a6 as *mut _ as *mut c_void,
            &mut a7 as *mut _ as *mut c_void,
            &mut a8 as *mut _ as *mut c_void,
        ];
        let gx = ((n + 63) / 64) as u32;
        let gy = ((m + 63) / 64) as u32;
        self.fn_gemm_bias_act
            .launch((gx, gy, 1), (128, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn add_pos_embed(
        &self,
        stream: &CudaStream,
        hidden: CUdeviceptr,
        pos_table: CUdeviceptr,
        n_patches: i32,
        gh: i32,
        gw: i32,
        dim: i32,
        num_grid_side: i32,
    ) -> CudaResult<()> {
        let mut a0 = hidden;
        let mut a1 = pos_table;
        let mut a2 = gh;
        let mut a3 = gw;
        let mut a4 = dim;
        let mut a5 = num_grid_side;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
        ];
        self.fn_add_pos_embed
            .launch((n_patches as u32, 1, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn layernorm_bf16(
        &self,
        stream: &CudaStream,
        x_in: CUdeviceptr,
        weight: CUdeviceptr,
        bias: CUdeviceptr,
        y_out: CUdeviceptr,
        n_rows: i32,
        dim: i32,
        eps: f32,
    ) -> CudaResult<()> {
        let mut a0 = x_in;
        let mut a1 = weight;
        let mut a2 = bias;
        let mut a3 = y_out;
        let mut a4 = dim;
        let mut a5 = eps;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
        ];
        self.fn_layernorm
            .launch((n_rows as u32, 1, 1), (256, 1, 1), 0, stream, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rope2d_qkv_split(
        &self,
        stream: &CudaStream,
        qkv: CUdeviceptr,
        q_out: CUdeviceptr,
        k_out: CUdeviceptr,
        v_out: CUdeviceptr,
        n_patches: i32,
        gw: i32,
    ) -> CudaResult<()> {
        let mut a0 = qkv;
        let mut a1 = q_out;
        let mut a2 = k_out;
        let mut a3 = v_out;
        let mut a4 = n_patches;
        let mut a5 = gw;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
            &mut a5 as *mut _ as *mut c_void,
        ];
        self.fn_rope2d_qkv_split.launch(
            (n_patches as u32, QWEN4_VIS_HEADS as u32, 1),
            (64, 1, 1),
            0,
            stream,
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn bidir_attn_bf16(
        &self,
        stream: &CudaStream,
        q: CUdeviceptr,
        k: CUdeviceptr,
        v: CUdeviceptr,
        attn_out: CUdeviceptr,
        n_patches: i32,
    ) -> CudaResult<()> {
        let mut a0 = q;
        let mut a1 = k;
        let mut a2 = v;
        let mut a3 = attn_out;
        let mut a4 = n_patches;
        let mut params = [
            &mut a0 as *mut _ as *mut c_void,
            &mut a1 as *mut _ as *mut c_void,
            &mut a2 as *mut _ as *mut c_void,
            &mut a3 as *mut _ as *mut c_void,
            &mut a4 as *mut _ as *mut c_void,
        ];
        self.fn_bidir_attn.launch(
            (n_patches as u32, QWEN4_VIS_HEADS as u32, 1),
            (128, 1, 1),
            0,
            stream,
            &mut params,
        )
    }
}

struct VisionBlockWeights {
    norm1_w: DeviceBuffer<u16>,
    norm1_b: DeviceBuffer<u16>,
    qkv_w: DeviceBuffer<u16>,
    qkv_b: DeviceBuffer<u16>,
    proj_w: DeviceBuffer<u16>,
    proj_b: DeviceBuffer<u16>,
    norm2_w: DeviceBuffer<u16>,
    norm2_b: DeviceBuffer<u16>,
    fc1_w: DeviceBuffer<u16>,
    fc1_b: DeviceBuffer<u16>,
    fc2_w: DeviceBuffer<u16>,
    fc2_b: DeviceBuffer<u16>,
}

/// GPU-resident 27-layer Qwen 4 Vision Encoder (`~851.8 MiB` BF16 weights).
pub struct Qwen4VisionEncoder {
    kernels: Qwen4VisionKernels,
    patch_w: DeviceBuffer<u16>,       // [1152, 1536]
    patch_b: DeviceBuffer<u16>,       // [1152]
    pos_embed: DeviceBuffer<u16>,     // [2304, 1152]
    blocks: Vec<VisionBlockWeights>,  // 27 layers
    merger_norm_w: DeviceBuffer<u16>, // [1152]
    merger_norm_b: DeviceBuffer<u16>, // [1152]
    merger_fc1_w: DeviceBuffer<u16>,  // [4608, 4608]
    merger_fc1_b: DeviceBuffer<u16>,  // [4608]
    merger_fc2_w: DeviceBuffer<u16>,  // [2048, 4608]
    merger_fc2_b: DeviceBuffer<u16>,  // [2048]
    weight_bytes: usize,
}

fn upload_bf16_tensor(
    ctx: &CudaContext,
    store: &SafetensorsStore,
    name: &str,
    expected_elems: usize,
) -> Result<DeviceBuffer<u16>> {
    let bytes = store
        .tensor_bytes(name)
        .with_context(|| format!("missing vision tensor '{name}'"))?;
    ensure!(
        bytes.len() == expected_elems * 2,
        "vision tensor '{name}' byte len {} != expected {}",
        bytes.len(),
        expected_elems * 2
    );
    let mut u16_buf = vec![0u16; expected_elems];
    for (i, ch) in bytes.chunks_exact(2).enumerate() {
        u16_buf[i] = u16::from_le_bytes([ch[0], ch[1]]);
    }
    Ok(ctx.alloc_from_slice(&u16_buf)?)
}

impl Qwen4VisionEncoder {
    /// Lazily load all 333 `model.visual.*` BF16 tensors (`~851.8 MiB`) onto the GPU.
    pub fn load(ctx: &CudaContext, model_dir: impl AsRef<Path>) -> Result<Self> {
        let t0 = std::time::Instant::now();
        let store = SafetensorsStore::open_from_dir(model_dir.as_ref())
            .context("failed to open safetensors store for Qwen4 Vision")?;
        if store.tensor_bytes("model.visual.patch_embed.proj.weight").is_err() {
            bail!(
                "checkpoint '{}' does not contain Qwen4 visual tensors (model.visual.*)",
                model_dir.as_ref().display()
            );
        }
        let kernels = Qwen4VisionKernels::load(ctx)?;
        let mut total_bytes = 0usize;
        let mut up = |name: &str, elems: usize| -> Result<DeviceBuffer<u16>> {
            total_bytes += elems * 2;
            upload_bf16_tensor(ctx, &store, name, elems)
        };

        let patch_w = up(
            "model.visual.patch_embed.proj.weight",
            QWEN4_VIS_DIM * QWEN4_VIS_PATCH_DIM,
        )?;
        let patch_b = up("model.visual.patch_embed.proj.bias", QWEN4_VIS_DIM)?;
        let pos_embed = up(
            "model.visual.pos_embed.weight",
            QWEN4_VIS_POS_EMBED_N * QWEN4_VIS_DIM,
        )?;

        let mut blocks = Vec::with_capacity(QWEN4_VIS_DEPTH);
        for l in 0..QWEN4_VIS_DEPTH {
            let p = format!("model.visual.blocks.{l}");
            blocks.push(VisionBlockWeights {
                norm1_w: up(&format!("{p}.norm1.weight"), QWEN4_VIS_DIM)?,
                norm1_b: up(&format!("{p}.norm1.bias"), QWEN4_VIS_DIM)?,
                qkv_w: up(&format!("{p}.attn.qkv.weight"), QWEN4_VIS_DIM * 3 * QWEN4_VIS_DIM)?,
                qkv_b: up(&format!("{p}.attn.qkv.bias"), QWEN4_VIS_DIM * 3)?,
                proj_w: up(&format!("{p}.attn.proj.weight"), QWEN4_VIS_DIM * QWEN4_VIS_DIM)?,
                proj_b: up(&format!("{p}.attn.proj.bias"), QWEN4_VIS_DIM)?,
                norm2_w: up(&format!("{p}.norm2.weight"), QWEN4_VIS_DIM)?,
                norm2_b: up(&format!("{p}.norm2.bias"), QWEN4_VIS_DIM)?,
                fc1_w: up(&format!("{p}.mlp.linear_fc1.weight"), QWEN4_VIS_INTER * QWEN4_VIS_DIM)?,
                fc1_b: up(&format!("{p}.mlp.linear_fc1.bias"), QWEN4_VIS_INTER)?,
                fc2_w: up(&format!("{p}.mlp.linear_fc2.weight"), QWEN4_VIS_DIM * QWEN4_VIS_INTER)?,
                fc2_b: up(&format!("{p}.mlp.linear_fc2.bias"), QWEN4_VIS_DIM)?,
            });
        }

        let merger_norm_w = up("model.visual.merger.norm.weight", QWEN4_VIS_DIM)?;
        let merger_norm_b = up("model.visual.merger.norm.bias", QWEN4_VIS_DIM)?;
        let merger_fc1_w = up(
            "model.visual.merger.linear_fc1.weight",
            QWEN4_VIS_MERGER_DIM * QWEN4_VIS_MERGER_DIM,
        )?;
        let merger_fc1_b = up("model.visual.merger.linear_fc1.bias", QWEN4_VIS_MERGER_DIM)?;
        let merger_fc2_w = up(
            "model.visual.merger.linear_fc2.weight",
            QWEN4_VIS_OUT_DIM * QWEN4_VIS_MERGER_DIM,
        )?;
        let merger_fc2_b = up("model.visual.merger.linear_fc2.bias", QWEN4_VIS_OUT_DIM)?;

        tracing::info!(
            "Qwen4VisionEncoder (27L ViT) loaded in {:.2}s: weights={:.3} GiB",
            t0.elapsed().as_secs_f64(),
            total_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        );
        Ok(Self {
            kernels,
            patch_w,
            patch_b,
            pos_embed,
            blocks,
            merger_norm_w,
            merger_norm_b,
            merger_fc1_w,
            merger_fc1_b,
            merger_fc2_w,
            merger_fc2_b,
            weight_bytes: total_bytes,
        })
    }

    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    /// Encode a single preprocessed image into `[num_merged_tokens, 2048]` BF16 embeddings on GPU,
    /// returning the host `Vec<u16>` (BF16 bits) ready to splice into `d_embed_in`.
    pub fn encode_image(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        img: &Qwen4VisionImageInput,
    ) -> Result<Vec<u16>> {
        let (gh, gw) = img.grid_hw();
        let n_patches = img.num_patches();
        let n_merged = img.num_merged_tokens();
        ensure!(n_patches > 0 && n_merged > 0, "empty image grid");

        let patches_bf16 = img.pack_patches_bf16()?;
        let d_patches = ctx.alloc_from_slice(&patches_bf16)?;
        let d_hidden = ctx.alloc_zeroed::<u16>(n_patches * QWEN4_VIS_DIM)?;
        let d_norm = ctx.alloc_zeroed::<u16>(n_patches * QWEN4_VIS_DIM)?;
        let d_qkv = ctx.alloc_zeroed::<u16>(n_patches * QWEN4_VIS_DIM * 3)?;
        let d_q = ctx.alloc_zeroed::<u16>(n_patches * QWEN4_VIS_DIM)?;
        let d_k = ctx.alloc_zeroed::<u16>(n_patches * QWEN4_VIS_DIM)?;
        let d_v = ctx.alloc_zeroed::<u16>(n_patches * QWEN4_VIS_DIM)?;
        let d_attn = ctx.alloc_zeroed::<u16>(n_patches * QWEN4_VIS_DIM)?;
        let d_mlp = ctx.alloc_zeroed::<u16>(n_patches * QWEN4_VIS_INTER)?;
        let d_m1 = ctx.alloc_zeroed::<u16>(n_merged * QWEN4_VIS_MERGER_DIM)?;
        let d_out = ctx.alloc_zeroed::<u16>(n_merged * QWEN4_VIS_OUT_DIM)?;

        let n_i32 = n_patches as i32;
        let m_i32 = n_merged as i32;
        let dim_i32 = QWEN4_VIS_DIM as i32;
        let inter_i32 = QWEN4_VIS_INTER as i32;

        unsafe {
            // 1. Patch Embed [N, 1536] -> [N, 1152] + Bilinear Pos Embed
            self.kernels.gemm_bias_act_bf16(
                stream,
                d_patches.device_ptr(),
                self.patch_w.device_ptr(),
                self.patch_b.device_ptr(),
                0,
                d_hidden.device_ptr(),
                n_i32,
                dim_i32,
                QWEN4_VIS_PATCH_DIM as i32,
                0,
            )?;
            self.kernels.add_pos_embed(
                stream,
                d_hidden.device_ptr(),
                self.pos_embed.device_ptr(),
                n_i32,
                gh as i32,
                gw as i32,
                dim_i32,
                QWEN4_VIS_GRID_SIDE as i32,
            )?;

            // 2. 27 Transformer Blocks
            for blk in &self.blocks {
                // Attn sub-block
                self.kernels.layernorm_bf16(
                    stream,
                    d_hidden.device_ptr(),
                    blk.norm1_w.device_ptr(),
                    blk.norm1_b.device_ptr(),
                    d_norm.device_ptr(),
                    n_i32,
                    dim_i32,
                    QWEN4_VIS_LN_EPS,
                )?;
                self.kernels.gemm_bias_act_bf16(
                    stream,
                    d_norm.device_ptr(),
                    blk.qkv_w.device_ptr(),
                    blk.qkv_b.device_ptr(),
                    0,
                    d_qkv.device_ptr(),
                    n_i32,
                    dim_i32 * 3,
                    dim_i32,
                    0,
                )?;
                self.kernels.rope2d_qkv_split(
                    stream,
                    d_qkv.device_ptr(),
                    d_q.device_ptr(),
                    d_k.device_ptr(),
                    d_v.device_ptr(),
                    n_i32,
                    gw as i32,
                )?;
                self.kernels.bidir_attn_bf16(
                    stream,
                    d_q.device_ptr(),
                    d_k.device_ptr(),
                    d_v.device_ptr(),
                    d_attn.device_ptr(),
                    n_i32,
                )?;
                self.kernels.gemm_bias_act_bf16(
                    stream,
                    d_attn.device_ptr(),
                    blk.proj_w.device_ptr(),
                    blk.proj_b.device_ptr(),
                    d_hidden.device_ptr(),
                    d_hidden.device_ptr(),
                    n_i32,
                    dim_i32,
                    dim_i32,
                    0,
                )?;

                // MLP sub-block (gelu_pytorch_tanh!)
                self.kernels.layernorm_bf16(
                    stream,
                    d_hidden.device_ptr(),
                    blk.norm2_w.device_ptr(),
                    blk.norm2_b.device_ptr(),
                    d_norm.device_ptr(),
                    n_i32,
                    dim_i32,
                    QWEN4_VIS_LN_EPS,
                )?;
                self.kernels.gemm_bias_act_bf16(
                    stream,
                    d_norm.device_ptr(),
                    blk.fc1_w.device_ptr(),
                    blk.fc1_b.device_ptr(),
                    0,
                    d_mlp.device_ptr(),
                    n_i32,
                    inter_i32,
                    dim_i32,
                    1, // gelu_pytorch_tanh
                )?;
                self.kernels.gemm_bias_act_bf16(
                    stream,
                    d_mlp.device_ptr(),
                    blk.fc2_w.device_ptr(),
                    blk.fc2_b.device_ptr(),
                    d_hidden.device_ptr(),
                    d_hidden.device_ptr(),
                    n_i32,
                    dim_i32,
                    inter_i32,
                    0,
                )?;
            }

            // 3. Spatial Patch Merger (use_postshuffle_norm=False -> norm on [N, 1152], then view as [N/4, 4608]!)
            self.kernels.layernorm_bf16(
                stream,
                d_hidden.device_ptr(),
                self.merger_norm_w.device_ptr(),
                self.merger_norm_b.device_ptr(),
                d_norm.device_ptr(),
                n_i32,
                dim_i32,
                QWEN4_VIS_LN_EPS,
            )?;
            self.kernels.gemm_bias_act_bf16(
                stream,
                d_norm.device_ptr(),
                self.merger_fc1_w.device_ptr(),
                self.merger_fc1_b.device_ptr(),
                0,
                d_m1.device_ptr(),
                m_i32,
                QWEN4_VIS_MERGER_DIM as i32,
                QWEN4_VIS_MERGER_DIM as i32,
                2, // exact GELU
            )?;
            self.kernels.gemm_bias_act_bf16(
                stream,
                d_m1.device_ptr(),
                self.merger_fc2_w.device_ptr(),
                self.merger_fc2_b.device_ptr(),
                0,
                d_out.device_ptr(),
                m_i32,
                QWEN4_VIS_OUT_DIM as i32,
                QWEN4_VIS_MERGER_DIM as i32,
                0,
            )?;
        }

        stream.synchronize()?;
        let mut host_out = vec![0u16; n_merged * QWEN4_VIS_OUT_DIM];
        d_out.copy_to_host(&mut host_out)?;
        Ok(host_out)
    }
}
