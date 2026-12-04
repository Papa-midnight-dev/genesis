//! Pure-Rust image decoder and Inkling 2 Vision preprocessor (`data:image/...;base64,...` & opt-in local root).

use anyhow::{bail, Context, Result};
use base64::Engine as _;
use genesis_cuda::{Qwen4VisionImageInput, VisionImageInput};
use image::imageops::FilterType;
use image::{ImageReader, Limits};
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};

/// Maximum image side length for Inkling 2 (multiples of 40 -> up to 640x640 = 16x16 = 256 visual tokens).
const MAX_SIDE_PX: usize = 640;
const PATCH_ALIGN: usize = 40; // native_patch_size (20) * adapter_merge_size (2)

/// Maximum image side length for Qwen 4 Vision (multiples of 32 = patch 16 * merge 2 -> up to 512x512 = 256 tokens).
const QWEN4_MAX_SIDE_PX: usize = 512;
const QWEN4_PATCH_ALIGN: usize = 32;

/// Security caps enforced BEFORE full decode / pixel buffer allocation (QA-5 D15).
pub const MAX_IMAGE_RAW_BYTES: usize = 16 * 1024 * 1024; // 16 MiB compressed payload
const MAX_IMAGE_BASE64_LEN: usize = 24 * 1024 * 1024; // 24 MiB base64 text
pub const MAX_IMAGE_DIM: u32 = 4096;
pub const MAX_IMAGE_PIXELS: u64 = 16_777_216; // 16.8M pixels (4096x4096)

/// Decode an OpenAI `image_url` into a preprocessed `VisionImageInput` resized to exact multiples of 40
/// and normalized to `[-1, +1]`.
///
/// Security policy:
/// - Accepts bounded `data:image/(png|jpeg|jpg|webp);base64,...` URIs by default.
/// - Rejects `file://` and local filesystem paths UNLESS `allowed_root` (`--image-root <dir>`)
///   is explicitly configured, in which case the resolved canonical path MUST lie inside
///   `allowed_root`, be a regular file, and fit within `MAX_IMAGE_RAW_BYTES`.
pub fn decode_image_url(url: &str, allowed_root: Option<&Path>) -> Result<VisionImageInput> {
    let raw_bytes = load_image_url_bytes(url, allowed_root)?;
    decode_image_bytes(&raw_bytes)
}

/// Decode an OpenAI `image_url` into a preprocessed `Qwen4VisionImageInput` resized to exact
/// multiples of `32` (`patch_size=16 * spatial_merge_size=2`) and normalized to `[-1, +1]`.
pub fn decode_qwen4_image_url(
    url: &str,
    allowed_root: Option<&Path>,
) -> Result<Qwen4VisionImageInput> {
    let raw_bytes = load_image_url_bytes(url, allowed_root)?;
    decode_qwen4_image_bytes(&raw_bytes)
}

fn load_image_url_bytes(url: &str, allowed_root: Option<&Path>) -> Result<Vec<u8>> {
    let raw_bytes = if let Some(rest) = url.strip_prefix("data:") {
        let (meta, b64) = rest
            .split_once(";base64,")
            .context("data URI must contain ';base64,'")?;
        let mime = meta
            .split(';')
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        match mime.as_str() {
            "image/png" | "image/jpeg" | "image/jpg" | "image/webp" => {}
            other => bail!(
                "unsupported image data URI MIME type '{other}' (expected image/png, image/jpeg, or image/webp)"
            ),
        }
        if b64.len() > MAX_IMAGE_BASE64_LEN {
            bail!(
                "base64 image payload length {} exceeds limit of {} bytes",
                b64.len(),
                MAX_IMAGE_BASE64_LEN
            );
        }
        let cleaned: String = b64.chars().filter(|c| !c.is_whitespace()).collect();
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(cleaned)
            .context("invalid base64 image payload")?;
        if bytes.len() > MAX_IMAGE_RAW_BYTES {
            bail!(
                "decoded image payload {} bytes exceeds limit of {} bytes",
                bytes.len(),
                MAX_IMAGE_RAW_BYTES
            );
        }
        bytes
    } else if url.starts_with("http://") || url.starts_with("https://") {
        bail!("remote HTTP(S) image_url fetching is disabled; pass a data:image/(png|jpeg|webp);base64,... URI");
    } else {
        let Some(root) = allowed_root else {
            bail!(
                "local file image_url is disabled by default; pass a data:image/(png|jpeg|webp);base64,... URI or configure --image-root"
            );
        };
        let raw_path = if let Some(file_rest) = url.strip_prefix("file://") {
            if let Some(local_p) = file_rest.strip_prefix("localhost/") {
                format!("/{local_p}")
            } else if file_rest.starts_with('/') {
                file_rest.to_string()
            } else {
                bail!("invalid file:// URI (only local file:/// paths are permitted under --image-root)");
            }
        } else {
            url.to_string()
        };
        read_bounded_image_under_root(root, Path::new(&raw_path))?
    };

    Ok(raw_bytes)
}

fn read_bounded_image_under_root(root: &Path, requested: &Path) -> Result<Vec<u8>> {
    let canon_root = std::fs::canonicalize(root)
        .with_context(|| format!("failed to canonicalize --image-root '{}'", root.display()))?;
    if !canon_root.is_dir() {
        bail!("--image-root '{}' is not a directory", canon_root.display());
    }
    let candidate: PathBuf = if requested.is_absolute() {
        requested.to_path_buf()
    } else {
        canon_root.join(requested)
    };
    let canon_path = std::fs::canonicalize(&candidate)
        .with_context(|| format!("image path '{}' does not exist or cannot be resolved", requested.display()))?;
    if !canon_path.starts_with(&canon_root) {
        bail!(
            "image path '{}' escapes configured --image-root",
            requested.display()
        );
    }
    let meta = std::fs::symlink_metadata(&canon_path)
        .with_context(|| format!("failed to stat image file '{}'", canon_path.display()))?;
    if !meta.file_type().is_file() {
        bail!("image path '{}' is not a regular file", canon_path.display());
    }
    if meta.len() > MAX_IMAGE_RAW_BYTES as u64 {
        bail!(
            "image file '{}' size {} exceeds limit of {} bytes",
            canon_path.display(),
            meta.len(),
            MAX_IMAGE_RAW_BYTES
        );
    }
    #[cfg(unix)]
    let file = {
        use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
        const LINUX_O_NOFOLLOW: i32 = 0o400000;
        let f = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(LINUX_O_NOFOLLOW)
            .open(&canon_path)
            .with_context(|| format!("failed to open image file '{}'", canon_path.display()))?;
        let fmeta = f
            .metadata()
            .with_context(|| format!("failed to fstat opened image file '{}'", canon_path.display()))?;
        if !fmeta.is_file()
            || fmeta.dev() != meta.dev()
            || fmeta.ino() != meta.ino()
            || fmeta.len() > MAX_IMAGE_RAW_BYTES as u64
        {
            bail!(
                "image file '{}' failed post-open regular-file / size verification",
                canon_path.display()
            );
        }
        f
    };
    #[cfg(not(unix))]
    let file = std::fs::File::open(&canon_path)
        .with_context(|| format!("failed to open image file '{}'", canon_path.display()))?;
    let mut buf = Vec::with_capacity((meta.len() as usize).min(MAX_IMAGE_RAW_BYTES));
    file.take((MAX_IMAGE_RAW_BYTES as u64) + 1)
        .read_to_end(&mut buf)
        .with_context(|| format!("failed to read image file '{}'", canon_path.display()))?;
    if buf.len() > MAX_IMAGE_RAW_BYTES {
        bail!(
            "image file '{}' exceeded limit of {} bytes while reading",
            canon_path.display(),
            MAX_IMAGE_RAW_BYTES
        );
    }
    Ok(buf)
}

/// Decode raw PNG/JPEG bytes into a normalized `VisionImageInput`, enforcing header dimension
/// and pixel-count caps BEFORE allocating decoded pixel buffers!
pub fn decode_image_bytes(bytes: &[u8]) -> Result<VisionImageInput> {
    if bytes.is_empty() {
        bail!("empty image payload");
    }
    if bytes.len() > MAX_IMAGE_RAW_BYTES {
        bail!(
            "image payload {} bytes exceeds limit of {} bytes",
            bytes.len(),
            MAX_IMAGE_RAW_BYTES
        );
    }

    // 1. Inspect header dimensions BEFORE allocating full decoded RGBA/RGB buffers (prevents decompression bombs!).
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .context("failed to inspect image header")?;
    let (hdr_w, hdr_h) = reader
        .into_dimensions()
        .context("failed to read image dimensions from header")?;
    if hdr_w == 0 || hdr_h == 0 {
        bail!("image has zero dimensions");
    }
    if hdr_w > MAX_IMAGE_DIM || hdr_h > MAX_IMAGE_DIM {
        bail!(
            "image dimensions {}x{} exceed maximum side length {}",
            hdr_w,
            hdr_h,
            MAX_IMAGE_DIM
        );
    }
    let total_px = (hdr_w as u64).saturating_mul(hdr_h as u64);
    if total_px > MAX_IMAGE_PIXELS {
        bail!(
            "image pixel count {} ({}x{}) exceeds maximum of {} pixels",
            total_px,
            hdr_w,
            hdr_h,
            MAX_IMAGE_PIXELS
        );
    }

    // 2. Decode with explicit `image::Limits` enforcement.
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_IMAGE_DIM);
    limits.max_image_height = Some(MAX_IMAGE_DIM);
    limits.max_alloc = Some(256 * 1024 * 1024);
    let mut dec_reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .context("failed to guess image format")?;
    dec_reader.limits(limits);
    let dyn_img = dec_reader
        .decode()
        .context("failed to decode PNG/JPEG image")?;
    let (orig_w, orig_h) = (dyn_img.width() as usize, dyn_img.height() as usize);
    if orig_w == 0 || orig_h == 0 {
        bail!("image has zero dimensions");
    }

    // Preserve aspect ratio while clamping longest edge to MAX_SIDE_PX and snapping to multiples of 40!
    let scale = if orig_w.max(orig_h) > MAX_SIDE_PX {
        MAX_SIDE_PX as f64 / (orig_w.max(orig_h) as f64)
    } else {
        1.0
    };
    let round40 = |v: f64| -> usize {
        let r = ((v / PATCH_ALIGN as f64).round() as usize).max(1) * PATCH_ALIGN;
        r.min(MAX_SIDE_PX)
    };
    let target_w = round40(orig_w as f64 * scale);
    let target_h = round40(orig_h as f64 * scale);

    let rgb = if target_w != orig_w || target_h != orig_h {
        dyn_img
            .resize_exact(target_w as u32, target_h as u32, FilterType::Triangle)
            .to_rgb8()
    } else {
        dyn_img.to_rgb8()
    };

    // Inkling2ImageProcessor: (u8 / 255.0 - 0.5) / 0.5 = u8 * (2/255) - 1.0
    let mut pixels = Vec::with_capacity(target_w * target_h * 3);
    for &b in rgb.as_raw() {
        pixels.push((b as f32) * (2.0 / 255.0) - 1.0);
    }

    Ok(VisionImageInput {
        width: target_w,
        height: target_h,
        pixels_hwc_f32: pixels,
    })
}

/// Decode raw PNG/JPEG/WEBP bytes into a normalized `Qwen4VisionImageInput` resized to exact
/// multiples of `32` (`patch_size=16 * spatial_merge_size=2`) and normalized to `[-1, +1]`.
pub fn decode_qwen4_image_bytes(bytes: &[u8]) -> Result<Qwen4VisionImageInput> {
    if bytes.is_empty() {
        bail!("empty image payload");
    }
    if bytes.len() > MAX_IMAGE_RAW_BYTES {
        bail!(
            "image payload {} bytes exceeds limit of {} bytes",
            bytes.len(),
            MAX_IMAGE_RAW_BYTES
        );
    }

    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .context("failed to inspect image header")?;
    let (hdr_w, hdr_h) = reader
        .into_dimensions()
        .context("failed to read image dimensions from header")?;
    if hdr_w == 0 || hdr_h == 0 {
        bail!("image has zero dimensions");
    }
    if hdr_w > MAX_IMAGE_DIM || hdr_h > MAX_IMAGE_DIM {
        bail!(
            "image dimensions {}x{} exceed maximum side length {}",
            hdr_w,
            hdr_h,
            MAX_IMAGE_DIM
        );
    }
    let total_px = (hdr_w as u64).saturating_mul(hdr_h as u64);
    if total_px > MAX_IMAGE_PIXELS {
        bail!(
            "image pixel count {} ({}x{}) exceeds maximum of {} pixels",
            total_px,
            hdr_w,
            hdr_h,
            MAX_IMAGE_PIXELS
        );
    }

    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_IMAGE_DIM);
    limits.max_image_height = Some(MAX_IMAGE_DIM);
    limits.max_alloc = Some(256 * 1024 * 1024);
    let mut dec_reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .context("failed to guess image format")?;
    dec_reader.limits(limits);
    let dyn_img = dec_reader
        .decode()
        .context("failed to decode PNG/JPEG image")?;
    let (orig_w, orig_h) = (dyn_img.width() as usize, dyn_img.height() as usize);
    if orig_w == 0 || orig_h == 0 {
        bail!("image has zero dimensions");
    }

    let scale = if orig_w.max(orig_h) > QWEN4_MAX_SIDE_PX {
        QWEN4_MAX_SIDE_PX as f64 / (orig_w.max(orig_h) as f64)
    } else {
        1.0
    };
    let round32 = |v: f64| -> usize {
        let r = ((v / QWEN4_PATCH_ALIGN as f64).round() as usize).max(1) * QWEN4_PATCH_ALIGN;
        r.min(QWEN4_MAX_SIDE_PX)
    };
    let target_w = round32(orig_w as f64 * scale);
    let target_h = round32(orig_h as f64 * scale);

    let rgb = if target_w != orig_w || target_h != orig_h {
        dyn_img
            .resize_exact(target_w as u32, target_h as u32, FilterType::Triangle)
            .to_rgb8()
    } else {
        dyn_img.to_rgb8()
    };

    let mut pixels = Vec::with_capacity(target_w * target_h * 3);
    for &b in rgb.as_raw() {
        pixels.push((b as f32) * (2.0 / 255.0) - 1.0);
    }

    Ok(Qwen4VisionImageInput {
        width: target_w,
        height: target_h,
        pixels_hwc_f32: pixels,
    })
}

/// Helper to generate a crisp synthetic PNG data URI for tests (e.g. solid/patterned RGB image).
pub fn encode_rgb_to_png_data_uri(width: u32, height: u32, rgb: &[u8]) -> Result<String> {
    use image::{ImageBuffer, Rgb};
    let img: ImageBuffer<Rgb<u8>, Vec<u8>> =
        ImageBuffer::from_raw(width, height, rgb.to_vec()).context("invalid RGB buffer size")?;
    let mut png_bytes = std::io::Cursor::new(Vec::new());
    img.write_to(&mut png_bytes, image::ImageFormat::Png)?;
    let b64 = base64::engine::general_purpose::STANDARD.encode(png_bytes.into_inner());
    Ok(format!("data:image/png;base64,{b64}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vision_decode_security_policy() {
        // 1. Valid small PNG data URI succeeds
        let rgb = vec![128u8; 40 * 40 * 3];
        let uri = encode_rgb_to_png_data_uri(40, 40, &rgb).unwrap();
        let img = decode_image_url(&uri, None).unwrap();
        assert_eq!((img.width, img.height), (40, 40));

        // 2. Reject local paths & file:// by default (no --image-root)
        assert!(decode_image_url("/etc/passwd", None).is_err());
        assert!(decode_image_url("file:///etc/passwd", None).is_err());
        assert!(decode_image_url("https://example.com/x.png", None).is_err());

        // 3. Reject non-image data URI MIME type
        assert!(decode_image_url("data:text/plain;base64,SGVsbG8=", None).is_err());

        // 4. Reject path traversal even when --image-root is configured
        let tmp_dir = std::env::temp_dir().join("genesis_vision_sec_test");
        let _ = std::fs::create_dir_all(&tmp_dir);
        assert!(decode_image_url("../etc/passwd", Some(&tmp_dir)).is_err());
        assert!(decode_image_url("file:///etc/passwd", Some(&tmp_dir)).is_err());
        let _ = std::fs::remove_dir_all(&tmp_dir);

        // 5. Reject oversized PNG header dimensions BEFORE decoding pixels (decompression bomb)
        let mut fake_png = Vec::new();
        fake_png.extend_from_slice(b"\x89PNG\r\n\x1a\n"); // PNG signature
        fake_png.extend_from_slice(&13u32.to_be_bytes()); // IHDR length
        fake_png.extend_from_slice(b"IHDR");
        fake_png.extend_from_slice(&20000u32.to_be_bytes()); // width = 20000 > MAX_IMAGE_DIM
        fake_png.extend_from_slice(&20000u32.to_be_bytes()); // height = 20000 > MAX_IMAGE_DIM
        fake_png.extend_from_slice(&[8, 2, 0, 0, 0]); // bit depth, color type, etc.
        fake_png.extend_from_slice(&0u32.to_be_bytes()); // dummy CRC
        let err = decode_image_bytes(&fake_png).unwrap_err();
        assert!(
            err.to_string().contains("exceed maximum") || err.to_string().contains("dimensions"),
            "unexpected error for bomb PNG: {err}"
        );

        // 6. QA-5 (D15): Enforce tightened 4096x4096 (16.8 MP) header cap BEFORE decode!
        let mut fake_4097 = Vec::new();
        fake_4097.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        fake_4097.extend_from_slice(&13u32.to_be_bytes());
        fake_4097.extend_from_slice(b"IHDR");
        fake_4097.extend_from_slice(&4097u32.to_be_bytes());
        fake_4097.extend_from_slice(&4097u32.to_be_bytes());
        fake_4097.extend_from_slice(&[8, 2, 0, 0, 0]);
        fake_4097.extend_from_slice(&0u32.to_be_bytes());
        assert!(decode_qwen4_image_bytes(&fake_4097).is_err());
    }
}
