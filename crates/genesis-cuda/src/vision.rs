//! Clean-Sheet Lazy Vision Encoder (`inkling2_vision`, `0.59 GiB` BF16) on Blackwell SM120a.
//!
//! Zero idle VRAM cost for text-only serving — `VisionEncoder::load(...)` is invoked lazily
//! on the first multimodal request containing an image!

use crate::context::{CudaContext, CudaFunction, CudaModule, CudaStream, DeviceBuffer};
use crate::ffi::CudaResult;
use crate::ops_dense::DenseGemmKernels;
use anyhow::{bail, Context, Result};
use genesis_core::config::VisionConfig;
use genesis_core::SafetensorsStore;
use half::bf16;
use std::ffi::c_void;
use std::path::Path;
use std::time::Instant;

/// Preprocessed RGB image ready for SM120a Vision encoding:
/// - `width` and `height` are positive multiples of `40` (`native_patch_size * adapter_merge_size = 20 * 2`).
/// - `pixels_hwc_f32` has length `height * width * 3`, normalized to `[-1.0, +1.0]` (`(u8 / 255.0 - 0.5) / 0.5`).
#[derive(Debug, Clone)]
pub struct VisionImageInput {
    pub width: usize,
    pub height: usize,
    pub pixels_hwc_f32: Vec<f32>,
}

impl VisionImageInput {
    /// Number of merged visual tokens `(height / 40) * (width / 40)` injected into the LLM.
    pub fn num_merged_tokens(&self) -> usize {
        (self.height / 40) * (self.width / 40)
    }

    /// Pack normalized RGB HWC pixels into `[gh * gw, 20 * 20 * 3]` BF16 patches matching
    /// `model.visual.backbone.embeddings.patch_embedding.weight [1024, 1200]` (HWC row-major!).
    pub fn extract_patches_bf16(&self, patch_size: usize) -> Result<(Vec<u16>, usize, usize)> {
        if self.height == 0
            || self.width == 0
            || self.height % (patch_size * 2) != 0
            || self.width % (patch_size * 2) != 0
        {
            bail!(
                "VisionImageInput dimensions ({}x{}) must be positive multiples of {}",
                self.width,
                self.height,
                patch_size * 2
            );
        }
        let expected = self.height * self.width * 3;
        if self.pixels_hwc_f32.len() != expected {
            bail!(
                "VisionImageInput pixel count mismatch: got {}, expected {}",
                self.pixels_hwc_f32.len(),
                expected
            );
        }
        let gh = self.height / patch_size;
        let gw = self.width / patch_size;
        let patch_dim = patch_size * patch_size * 3;
        let mut out = vec![0u16; gh * gw * patch_dim];
        for pr in 0..gh {
            for pc in 0..gw {
                let p_base = (pr * gw + pc) * patch_dim;
                for dy in 0..patch_size {
                    let y = pr * patch_size + dy;
                    let src_row = (y * self.width + pc * patch_size) * 3;
                    let dst_row = p_base + dy * patch_size * 3;
                    for j in 0..(patch_size * 3) {
                        out[dst_row + j] = bf16::from_f32(self.pixels_hwc_f32[src_row + j]).to_bits();
                    }
                }
            }
        }
        Ok((out, gh, gw))
    }
}

pub struct VisionKernels {
    _module: CudaModule,
    layernorm_fn: CudaFunction,
    add_bias_fn: CudaFunction,
    gelu_fn: CudaFunction,
    layerscale_resid_fn: CudaFunction,
    prepend_cls_pos_fn: CudaFunction,
    sdpa_fn: CudaFunction,
    merge2x2_fn: CudaFunction,
    inject_embeds_fn: CudaFunction,
}

impl VisionKernels {
    pub fn load(ctx: &CudaContext) -> CudaResult<Self> {
        let module = ctx.load_module(crate::cubins::VISION_CUBIN)?;
        let layernorm_fn = module.function("vision_layernorm_bf16_kernel")?;
        let add_bias_fn = module.function("vision_add_bias_bf16_kernel")?;
        let gelu_fn = module.function("vision_gelu_bf16_kernel")?;
        let layerscale_resid_fn = module.function("vision_layerscale_resid_bf16_kernel")?;
        let prepend_cls_pos_fn = module.function("vision_prepend_cls_pos_bf16_kernel")?;
        let sdpa_fn = module.function("vision_sdpa_bidirectional_bf16_kernel")?;
        let merge2x2_fn = module.function("vision_merge2x2_bf16_kernel")?;
        let inject_embeds_fn = module.function("vision_inject_embeds_f32_kernel")?;
        Ok(Self {
            _module: module,
            layernorm_fn,
            add_bias_fn,
            gelu_fn,
            layerscale_resid_fn,
            prepend_cls_pos_fn,
            sdpa_fn,
            merge2x2_fn,
            inject_embeds_fn,
        })
    }

    pub fn layernorm_bf16(
        &self,
        stream: &CudaStream,
        x: u64,
        weight: u64,
        bias: u64,
        out: u64,
        n: usize,
        d: usize,
        eps: f32,
    ) -> CudaResult<()> {
        let mut xp = x;
        let mut wp = weight;
        let mut bp = bias;
        let mut op = out;
        let mut ni = n as i32;
        let mut di = d as i32;
        let mut ep = eps;
        let mut params: [*mut c_void; 7] = [
            &mut xp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
        ];
        unsafe { self.layernorm_fn.launch((n as u32, 1, 1), (256, 1, 1), 0, stream, &mut params) }
    }

    pub fn add_bias_bf16(
        &self,
        stream: &CudaStream,
        y: u64,
        bias: u64,
        m: usize,
        n_out: usize,
    ) -> CudaResult<()> {
        let mut yp = y;
        let mut bp = bias;
        let mut mi = m as i32;
        let mut ni = n_out as i32;
        let mut params: [*mut c_void; 4] = [
            &mut yp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
        ];
        let grid = (m * n_out).div_ceil(256) as u32;
        unsafe { self.add_bias_fn.launch((grid, 1, 1), (256, 1, 1), 0, stream, &mut params) }
    }

    pub fn gelu_bf16(&self, stream: &CudaStream, x: u64, total: usize) -> CudaResult<()> {
        let mut xp = x;
        let mut ti = total as i32;
        let mut params: [*mut c_void; 2] = [
            &mut xp as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
        ];
        let grid = total.div_ceil(256) as u32;
        unsafe { self.gelu_fn.launch((grid, 1, 1), (256, 1, 1), 0, stream, &mut params) }
    }

    pub fn layerscale_resid_bf16(
        &self,
        stream: &CudaStream,
        x: u64,
        y: u64,
        gamma: u64,
        m: usize,
        d: usize,
    ) -> CudaResult<()> {
        let mut xp = x;
        let mut yp = y;
        let mut gp = gamma;
        let mut mi = m as i32;
        let mut di = d as i32;
        let mut params: [*mut c_void; 5] = [
            &mut xp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
        ];
        let grid = (m * d).div_ceil(256) as u32;
        unsafe {
            self.layerscale_resid_fn
                .launch((grid, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prepend_cls_pos_bf16(
        &self,
        stream: &CudaStream,
        patch_proj: u64,
        cls_emb: u64,
        cls_pos: u64,
        pos_emb: u64,
        out: u64,
        gh: usize,
        gw: usize,
        base_grid: usize,
        d: usize,
    ) -> CudaResult<()> {
        let mut pp = patch_proj;
        let mut ce = cls_emb;
        let mut cp = cls_pos;
        let mut pe = pos_emb;
        let mut op = out;
        let mut ghi = gh as i32;
        let mut gwi = gw as i32;
        let mut bgi = base_grid as i32;
        let mut di = d as i32;
        let mut params: [*mut c_void; 9] = [
            &mut pp as *mut _ as *mut c_void,
            &mut ce as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void,
            &mut pe as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut ghi as *mut _ as *mut c_void,
            &mut gwi as *mut _ as *mut c_void,
            &mut bgi as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
        ];
        unsafe {
            self.prepend_cls_pos_fn
                .launch(((1 + gh * gw) as u32, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn sdpa_bidirectional_bf16(
        &self,
        stream: &CudaStream,
        q: u64,
        k: u64,
        v: u64,
        out: u64,
        s: usize,
        num_heads: usize,
    ) -> CudaResult<()> {
        let mut qp = q;
        let mut kp = k;
        let mut vp = v;
        let mut op = out;
        let mut si = s as i32;
        let mut nhi = num_heads as i32;
        let mut params: [*mut c_void; 6] = [
            &mut qp as *mut _ as *mut c_void,
            &mut kp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
            &mut nhi as *mut _ as *mut c_void,
        ];
        unsafe {
            self.sdpa_fn
                .launch((s as u32, num_heads as u32, 1), (128, 1, 1), 0, stream, &mut params)
        }
    }

    pub fn merge2x2_bf16(
        &self,
        stream: &CudaStream,
        vit_out: u64,
        merged: u64,
        gh: usize,
        gw: usize,
        d: usize,
    ) -> CudaResult<()> {
        let mut vp = vit_out;
        let mut mp = merged;
        let mut ghi = gh as i32;
        let mut gwi = gw as i32;
        let mut di = d as i32;
        let mut params: [*mut c_void; 5] = [
            &mut vp as *mut _ as *mut c_void,
            &mut mp as *mut _ as *mut c_void,
            &mut ghi as *mut _ as *mut c_void,
            &mut gwi as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
        ];
        let nm = (gh / 2) * (gw / 2);
        unsafe {
            self.merge2x2_fn
                .launch((nm as u32, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn inject_embeds_f32(
        &self,
        stream: &CudaStream,
        h_f32: u64,
        img_slot_map: u64,
        img_embeds: u64,
        embed_norm: u64,
        t: usize,
        h: usize,
        apply_embed_norm: bool,
        eps: f32,
    ) -> CudaResult<()> {
        let mut hp = h_f32;
        let mut sp = img_slot_map;
        let mut ip = img_embeds;
        let mut np = embed_norm;
        let mut ti = t as i32;
        let mut hi = h as i32;
        let mut an = if apply_embed_norm { 1i32 } else { 0i32 };
        let mut ep = eps;
        let mut params: [*mut c_void; 8] = [
            &mut hp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut np as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut hi as *mut _ as *mut c_void,
            &mut an as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
        ];
        unsafe {
            self.inject_embeds_fn
                .launch((t as u32, 1, 1), (256, 1, 1), 0, stream, &mut params)
        }
    }
}

struct VisionLayerWeights {
    ln1_w: DeviceBuffer<u16>,
    ln1_b: DeviceBuffer<u16>,
    q_w: DeviceBuffer<u16>,
    q_b: DeviceBuffer<u16>,
    k_w: DeviceBuffer<u16>,
    k_b: DeviceBuffer<u16>,
    v_w: DeviceBuffer<u16>,
    v_b: DeviceBuffer<u16>,
    out_w: DeviceBuffer<u16>,
    out_b: DeviceBuffer<u16>,
    ls1_g: DeviceBuffer<u16>,
    ln2_w: DeviceBuffer<u16>,
    ln2_b: DeviceBuffer<u16>,
    fc_w: DeviceBuffer<u16>,
    fc_b: DeviceBuffer<u16>,
    proj_w: DeviceBuffer<u16>,
    proj_b: DeviceBuffer<u16>,
    ls2_g: DeviceBuffer<u16>,
}

/// Lazily-loaded Inkling 2 Mini Vision Encoder (`0.59 GiB` BF16).
pub struct VisionEncoder {
    pub cfg: VisionConfig,
    pub kernels: VisionKernels,
    pub vram_bytes: usize,
    cls_emb: DeviceBuffer<u16>,
    cls_pos: DeviceBuffer<u16>,
    patch_w: DeviceBuffer<u16>,
    pos_emb: DeviceBuffer<u16>,
    ln_pre_w: DeviceBuffer<u16>,
    ln_pre_b: DeviceBuffer<u16>,
    layers: Vec<VisionLayerWeights>,
    proj_in_w: DeviceBuffer<u16>,
    proj_out_w: DeviceBuffer<u16>,
}

fn upload_bf16_vis(
    ctx: &CudaContext,
    store: &SafetensorsStore,
    name: &str,
    acc_bytes: &mut usize,
) -> Result<DeviceBuffer<u16>> {
    let raw = store
        .tensor_bytes(name)
        .with_context(|| format!("missing vision tensor {name}"))?;
    if raw.len() % 2 != 0 {
        anyhow::bail!("vision tensor {name} has odd byte length {}", raw.len());
    }
    let buf = if (raw.as_ptr() as usize) % std::mem::align_of::<u16>() == 0 {
        let u16_slice: &[u16] =
            unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const u16, raw.len() / 2) };
        ctx.alloc_from_slice(u16_slice)?
    } else {
        let aligned: Vec<u16> = raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        ctx.alloc_from_slice(&aligned)?
    };
    *acc_bytes += buf.byte_len();
    Ok(buf)
}

impl VisionEncoder {
    /// Lazily load all 422 `model.visual.*` BF16 tensors (~607 MiB) from `model_dir`.
    pub fn load(ctx: &CudaContext, model_dir: impl AsRef<Path>, cfg: VisionConfig) -> Result<Self> {
        let t0 = Instant::now();
        let kernels = VisionKernels::load(ctx)?;
        let store = SafetensorsStore::open_from_dir(model_dir)?;
        let mut bytes = 0usize;

        let cls_emb = upload_bf16_vis(ctx, &store, "model.visual.backbone.embeddings.class_embedding", &mut bytes)?;
        let cls_pos = upload_bf16_vis(ctx, &store, "model.visual.backbone.embeddings.cls_position_embedding", &mut bytes)?;
        let patch_w = upload_bf16_vis(ctx, &store, "model.visual.backbone.embeddings.patch_embedding.weight", &mut bytes)?;
        let pos_emb = upload_bf16_vis(ctx, &store, "model.visual.backbone.embeddings.position_embedding", &mut bytes)?;
        let ln_pre_w = upload_bf16_vis(ctx, &store, "model.visual.backbone.ln_pre.weight", &mut bytes)?;
        let ln_pre_b = upload_bf16_vis(ctx, &store, "model.visual.backbone.ln_pre.bias", &mut bytes)?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("model.visual.backbone.layers.{l}");
            layers.push(VisionLayerWeights {
                ln1_w: upload_bf16_vis(ctx, &store, &format!("{p}.ln_1.weight"), &mut bytes)?,
                ln1_b: upload_bf16_vis(ctx, &store, &format!("{p}.ln_1.bias"), &mut bytes)?,
                q_w: upload_bf16_vis(ctx, &store, &format!("{p}.self_attn.q_proj.weight"), &mut bytes)?,
                q_b: upload_bf16_vis(ctx, &store, &format!("{p}.self_attn.q_proj.bias"), &mut bytes)?,
                k_w: upload_bf16_vis(ctx, &store, &format!("{p}.self_attn.k_proj.weight"), &mut bytes)?,
                k_b: upload_bf16_vis(ctx, &store, &format!("{p}.self_attn.k_proj.bias"), &mut bytes)?,
                v_w: upload_bf16_vis(ctx, &store, &format!("{p}.self_attn.v_proj.weight"), &mut bytes)?,
                v_b: upload_bf16_vis(ctx, &store, &format!("{p}.self_attn.v_proj.bias"), &mut bytes)?,
                out_w: upload_bf16_vis(ctx, &store, &format!("{p}.self_attn.out_proj.weight"), &mut bytes)?,
                out_b: upload_bf16_vis(ctx, &store, &format!("{p}.self_attn.out_proj.bias"), &mut bytes)?,
                ls1_g: upload_bf16_vis(ctx, &store, &format!("{p}.ls_1.gamma"), &mut bytes)?,
                ln2_w: upload_bf16_vis(ctx, &store, &format!("{p}.ln_2.weight"), &mut bytes)?,
                ln2_b: upload_bf16_vis(ctx, &store, &format!("{p}.ln_2.bias"), &mut bytes)?,
                fc_w: upload_bf16_vis(ctx, &store, &format!("{p}.mlp.c_fc.weight"), &mut bytes)?,
                fc_b: upload_bf16_vis(ctx, &store, &format!("{p}.mlp.c_fc.bias"), &mut bytes)?,
                proj_w: upload_bf16_vis(ctx, &store, &format!("{p}.mlp.c_proj.weight"), &mut bytes)?,
                proj_b: upload_bf16_vis(ctx, &store, &format!("{p}.mlp.c_proj.bias"), &mut bytes)?,
                ls2_g: upload_bf16_vis(ctx, &store, &format!("{p}.ls_2.gamma"), &mut bytes)?,
            });
        }
        let proj_in_w = upload_bf16_vis(ctx, &store, "model.visual.proj_in.weight", &mut bytes)?;
        let proj_out_w = upload_bf16_vis(ctx, &store, "model.visual.proj_out.weight", &mut bytes)?;

        tracing::info!(
            layers = cfg.num_hidden_layers,
            elapsed_s = format_args!("{:.2}", t0.elapsed().as_secs_f64()),
            vram_mib = format_args!("{:.1}", bytes as f64 / (1024.0 * 1024.0)),
            "VisionEncoder lazily loaded"
        );
        Ok(Self {
            cfg,
            kernels,
            vram_bytes: bytes,
            cls_emb,
            cls_pos,
            patch_w,
            pos_emb,
            ln_pre_w,
            ln_pre_b,
            layers,
            proj_in_w,
            proj_out_w,
        })
    }

    /// Encode ONE preprocessed image -> `[N_merged, text_hidden_size]` BF16 embeddings on GPU!
    pub fn encode_image(
        &self,
        ctx: &CudaContext,
        stream: &CudaStream,
        dense_k: &DenseGemmKernels,
        img: &VisionImageInput,
    ) -> Result<(DeviceBuffer<u16>, usize)> {
        let ps = self.cfg.native_patch_size; // 20
        let d = self.cfg.hidden_size; // 1024
        let mlp_dim = (d as f64 * self.cfg.mlp_ratio).round() as usize; // 4096
        let proj_dim = self.cfg.projection_hidden_dim; // 4096
        let text_h = self.cfg.text_hidden_size; // 2304
        let n_heads = self.cfg.num_attention_heads; // 16
        let eps = self.cfg.layer_norm_eps as f32;
        let patch_dim = ps * ps * 3; // 1200

        let (patches_host, gh, gw) = img.extract_patches_bf16(ps)?;
        let n_p = gh * gw;
        let s = 1 + n_p;
        let n_merged = (gh / 2) * (gw / 2);

        // Transient per-image activation scratch (freed automatically on return -> 0 steady-state bloat!)
        let d_patches = ctx.alloc_from_slice(&patches_host)?;
        let d_patch_proj = ctx.alloc::<u16>(n_p * d)?;
        let d_x = ctx.alloc::<u16>(s * d)?;
        let d_norm = ctx.alloc::<u16>(s * d)?;
        let d_q = ctx.alloc::<u16>(s * d)?;
        let d_k = ctx.alloc::<u16>(s * d)?;
        let d_v = ctx.alloc::<u16>(s * d)?;
        let d_attn = ctx.alloc::<u16>(s * d)?;
        let d_proj = ctx.alloc::<u16>(s * d)?;
        let d_mlp = ctx.alloc::<u16>(s * mlp_dim)?;

        // 1. Patch projection: [N_p, 1200] @ [1024, 1200]^T -> [N_p, 1024]
        dense_k.matmul_bf16(
            stream,
            d_patches.device_ptr(),
            self.patch_w.device_ptr(),
            d_patch_proj.device_ptr(),
            n_p,
            d,
            patch_dim,
        )?;

        // 2. Prepend CLS + add 2D bilinear-interpolated pos_embed -> d_x [S, 1024]
        self.kernels.prepend_cls_pos_bf16(
            stream,
            d_patch_proj.device_ptr(),
            self.cls_emb.device_ptr(),
            self.cls_pos.device_ptr(),
            self.pos_emb.device_ptr(),
            d_x.device_ptr(),
            gh,
            gw,
            self.cfg.posemb_grid_size,
            d,
        )?;

        // 3. ln_pre (in-place via d_norm -> d_x)
        self.kernels.layernorm_bf16(
            stream,
            d_x.device_ptr(),
            self.ln_pre_w.device_ptr(),
            self.ln_pre_b.device_ptr(),
            d_norm.device_ptr(),
            s,
            d,
            eps,
        )?;
        ctx.memcpy_dtod_async(stream, d_x.device_ptr(), d_norm.device_ptr(), s * d * 2)?;

        // 4. 23 ViT transformer blocks
        for lw in &self.layers {
            self.kernels.layernorm_bf16(
                stream, d_x.device_ptr(), lw.ln1_w.device_ptr(), lw.ln1_b.device_ptr(),
                d_norm.device_ptr(), s, d, eps,
            )?;
            dense_k.matmul_bf16(stream, d_norm.device_ptr(), lw.q_w.device_ptr(), d_q.device_ptr(), s, d, d)?;
            self.kernels.add_bias_bf16(stream, d_q.device_ptr(), lw.q_b.device_ptr(), s, d)?;
            dense_k.matmul_bf16(stream, d_norm.device_ptr(), lw.k_w.device_ptr(), d_k.device_ptr(), s, d, d)?;
            self.kernels.add_bias_bf16(stream, d_k.device_ptr(), lw.k_b.device_ptr(), s, d)?;
            dense_k.matmul_bf16(stream, d_norm.device_ptr(), lw.v_w.device_ptr(), d_v.device_ptr(), s, d, d)?;
            self.kernels.add_bias_bf16(stream, d_v.device_ptr(), lw.v_b.device_ptr(), s, d)?;

            self.kernels.sdpa_bidirectional_bf16(
                stream, d_q.device_ptr(), d_k.device_ptr(), d_v.device_ptr(),
                d_attn.device_ptr(), s, n_heads,
            )?;
            dense_k.matmul_bf16(stream, d_attn.device_ptr(), lw.out_w.device_ptr(), d_proj.device_ptr(), s, d, d)?;
            self.kernels.add_bias_bf16(stream, d_proj.device_ptr(), lw.out_b.device_ptr(), s, d)?;
            self.kernels.layerscale_resid_bf16(stream, d_x.device_ptr(), d_proj.device_ptr(), lw.ls1_g.device_ptr(), s, d)?;

            self.kernels.layernorm_bf16(
                stream, d_x.device_ptr(), lw.ln2_w.device_ptr(), lw.ln2_b.device_ptr(),
                d_norm.device_ptr(), s, d, eps,
            )?;
            dense_k.matmul_bf16(stream, d_norm.device_ptr(), lw.fc_w.device_ptr(), d_mlp.device_ptr(), s, mlp_dim, d)?;
            self.kernels.add_bias_bf16(stream, d_mlp.device_ptr(), lw.fc_b.device_ptr(), s, mlp_dim)?;
            self.kernels.gelu_bf16(stream, d_mlp.device_ptr(), s * mlp_dim)?;
            dense_k.matmul_bf16(stream, d_mlp.device_ptr(), lw.proj_w.device_ptr(), d_proj.device_ptr(), s, d, mlp_dim)?;
            self.kernels.add_bias_bf16(stream, d_proj.device_ptr(), lw.proj_b.device_ptr(), s, d)?;
            self.kernels.layerscale_resid_bf16(stream, d_x.device_ptr(), d_proj.device_ptr(), lw.ls2_g.device_ptr(), s, d)?;
        }

        // 5. Drop CLS + 2x2 Spatial Merger -> [N_merged, 4096]
        let d_merged = ctx.alloc::<u16>(n_merged * proj_dim)?;
        let d_proj_mid = ctx.alloc::<u16>(n_merged * proj_dim)?;
        let d_out = ctx.alloc::<u16>(n_merged * text_h)?;

        self.kernels.merge2x2_bf16(stream, d_x.device_ptr(), d_merged.device_ptr(), gh, gw, d)?;
        dense_k.matmul_bf16(stream, d_merged.device_ptr(), self.proj_in_w.device_ptr(), d_proj_mid.device_ptr(), n_merged, proj_dim, proj_dim)?;
        self.kernels.gelu_bf16(stream, d_proj_mid.device_ptr(), n_merged * proj_dim)?;
        dense_k.matmul_bf16(stream, d_proj_mid.device_ptr(), self.proj_out_w.device_ptr(), d_out.device_ptr(), n_merged, text_h, proj_dim)?;

        stream.synchronize()?;
        Ok((d_out, n_merged))
    }
}
